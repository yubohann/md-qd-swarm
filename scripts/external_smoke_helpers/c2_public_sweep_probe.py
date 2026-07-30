#!/usr/bin/env python3
"""Execute a fixed public-geometry C2 sweep through MARSIM's native PID.

This is a control-level development diagnostic.  It deliberately does not
trigger or modify C2's frontier planner, and it receives neither target truth
nor any evaluator-side score.
"""

# ruff: noqa: B905

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

import rospy
from c2_public_sweep_metrics import C2PublicGeometrySweep, PublicSweepConfig
from c2_target_search_observation_metrics import C2EvaluationWindow, C2TargetSearchObservationLedger
from geometry_msgs.msg import PoseStamped
from quadrotor_msgs.msg import PositionCommand
from sensor_msgs.msg import PointCloud2


def _write_json_atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _stamp_seconds(message):
    stamp = message.header.stamp
    return float(stamp.secs) + float(stamp.nsecs) * 1e-9


def _finite(values):
    return all(math.isfinite(value) for value in values)


class _ObservationProbe:
    def __init__(self, agent_id, ledger, evaluation_window):
        self.agent_id = agent_id
        self.ledger = ledger
        self.evaluation_window = evaluation_window
        self.lock = threading.Lock()

    def on_sensor_pose(self, message):
        position = message.pose.position
        orientation = message.pose.orientation
        absolute_timestamp = _stamp_seconds(message)
        if not _finite((
            position.x, position.y, position.z, orientation.x, orientation.y, orientation.z,
            orientation.w, absolute_timestamp,
        )):
            with self.lock:
                self.ledger.record_input_error("SENSOR_POSE_NONFINITE")
            return
        try:
            with self.lock:
                timestamp = self.evaluation_window.relative_timestamp(absolute_timestamp)
                if timestamp is None:
                    return
                self.ledger.record_sensor_pose(
                    self.agent_id, timestamp, (position.x, position.y, position.z),
                    (orientation.x, orientation.y, orientation.z, orientation.w),
                )
        except ValueError:
            with self.lock:
                self.ledger.record_input_error("SENSOR_POSE_INVALID")

    def on_geometry_cloud(self, message):
        if not {"x", "y", "z"}.issubset({field.name for field in message.fields}):
            with self.lock:
                self.ledger.record_input_error("GEOMETRY_CLOUD_XYZ_MISSING")
            return
        point_count = int(message.width) * int(message.height)
        if point_count < 0:
            with self.lock:
                self.ledger.record_input_error("GEOMETRY_CLOUD_POINT_COUNT_INVALID")
            return
        stamp = message.header.stamp
        try:
            with self.lock:
                timestamp = self.evaluation_window.relative_timestamp(_stamp_seconds(message))
                if timestamp is None:
                    return
                self.ledger.record_geometry_cloud(
                    self.agent_id, timestamp, int(stamp.secs), int(stamp.nsecs),
                    int(message.header.seq), point_count,
                )
        except ValueError:
            with self.lock:
                self.ledger.record_input_error("GEOMETRY_CLOUD_INVALID")


def _command(position, next_position, segment_seconds, trajectory_id):
    message = PositionCommand()
    message.header.stamp = rospy.Time.now()
    message.header.frame_id = "world"
    message.position.x, message.position.y, message.position.z = position
    message.velocity.x = (next_position[0] - position[0]) / segment_seconds
    message.velocity.y = (next_position[1] - position[1]) / segment_seconds
    message.velocity.z = (next_position[2] - position[2]) / segment_seconds
    message.acceleration.x = 0.0
    message.acceleration.y = 0.0
    message.acceleration.z = 0.0
    message.yaw = math.atan2(message.velocity.y, message.velocity.x) if (
        abs(message.velocity.x) + abs(message.velocity.y) > 1e-9
    ) else 0.0
    message.yaw_dot = 0.0
    message.kx = [7.0, 7.0, 6.2]
    message.kv = [4.0, 4.0, 4.0]
    message.trajectory_id = trajectory_id
    message.trajectory_flag = PositionCommand.TRAJECTORY_STATUS_READY
    return message


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--episode-id", required=True)
    parser.add_argument("--agents", required=True, type=int, choices=(2,))
    parser.add_argument("--warmup-seconds", type=float, default=12.0)
    parser.add_argument("--observe-seconds", type=float, default=30.0)
    parser.add_argument("--max-sync-delta-seconds", type=float, default=0.05)
    parser.add_argument("--init-1-x", type=float, required=True)
    parser.add_argument("--init-1-y", type=float, required=True)
    parser.add_argument("--init-1-z", type=float, required=True)
    parser.add_argument("--init-2-x", type=float, required=True)
    parser.add_argument("--init-2-y", type=float, required=True)
    parser.add_argument("--init-2-z", type=float, required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--pcd", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.warmup_seconds < 0.0 or args.observe_seconds <= 0.0:
        raise ValueError("warmup_seconds must be non-negative and observe_seconds must be positive")
    if args.max_sync_delta_seconds <= 0.0:
        raise ValueError("max_sync_delta_seconds must be positive")

    config = PublicSweepConfig.load(str(args.config))
    if args.map != config.scene_id:
        raise ValueError("public sweep map differs from frozen route configuration")
    actual_starts = (
        (args.init_1_x, args.init_1_y, args.init_1_z),
        (args.init_2_x, args.init_2_y, args.init_2_z),
    )
    if any(
        any(abs(actual[axis] - expected[axis]) > 1e-9 for axis in range(3))
        for actual, expected in zip(actual_starts, config.initial_positions)
    ):
        raise ValueError("public sweep starts differ from frozen route configuration")
    sweep = C2PublicGeometrySweep(config, args.pcd)
    routes = sweep.plan()
    summary = sweep.public_summary(routes)

    rospy.init_node("c2_public_geometry_sweep_probe", anonymous=True, disable_signals=True)
    ledger = C2TargetSearchObservationLedger(
        args.episode_id, tuple(range(1, args.agents + 1)), args.max_sync_delta_seconds
    )
    evaluation_window = C2EvaluationWindow()
    probes = [_ObservationProbe(agent_id, ledger, evaluation_window) for agent_id in (1, 2)]
    subscriptions = []
    for probe in probes:
        prefix = f"/quad_{probe.agent_id}/pcl_render_node"
        subscriptions.extend((
            rospy.Subscriber(
                prefix + "/sensor_pose", PoseStamped, probe.on_sensor_pose, queue_size=30
            ),
            rospy.Subscriber(
                prefix + "/cloud", PointCloud2, probe.on_geometry_cloud, queue_size=10
            ),
        ))
    publishers = [
        rospy.Publisher(
            f"/quad_{agent_id}/planning/pos_cmd_{agent_id}", PositionCommand, queue_size=5
        )
        for agent_id in (1, 2)
    ]
    rate = rospy.Rate(config.command_rate_hz)
    warmup_deadline = time.monotonic() + args.warmup_seconds
    while not rospy.is_shutdown() and time.monotonic() < warmup_deadline:
        rate.sleep()
    evaluation_window.begin(rospy.Time.now().to_sec())
    started = time.monotonic()
    trajectory_ids = [1, 1]
    while not rospy.is_shutdown() and time.monotonic() - started < args.observe_seconds:
        elapsed = time.monotonic() - started
        for index, route in enumerate(routes):
            segment_index = min(int(elapsed / config.segment_duration_seconds), len(route) - 1)
            next_index = min(segment_index + 1, len(route) - 1)
            publishers[index].publish(
                _command(
                    route[segment_index],
                    route[next_index],
                    config.segment_duration_seconds,
                    trajectory_ids[index],
                )
            )
        rate.sleep()

    payload = ledger.finalize()
    payload.update({
        "case_id": args.case_id,
        "map": args.map,
        "renderer": "upstream-pcl-cpu-compatibility",
        "warmup_seconds": args.warmup_seconds,
        "observe_seconds": args.observe_seconds,
        "native_planner_triggered": False,
        "native_trigger_time_monotonic_s": None,
        "evaluation_timestamp_semantics": "seconds_since_post_warmup_window_start",
        "evaluation_window_start_timestamp_seconds": evaluation_window.start_timestamp_seconds,
        "public_sweep_summary": summary,
        "public_topics": {
            "sensor_pose": "/quad_<agent_id>/pcl_render_node/sensor_pose",
            "geometry_cloud": "/quad_<agent_id>/pcl_render_node/cloud",
            "position_command": "/quad_<agent_id>/planning/pos_cmd_<agent_id>",
        },
        "source_observation_id_scheme": (
            "c2-cloud-a{agent}-{stamp_secs}-{stamp_nsecs}-{header_seq}-{local_ordinal}"
        ),
    })
    _write_json_atomic(args.output, payload)
    print(json.dumps({
        "case_id": args.case_id,
        "status": payload["status"],
        "accepted_witness_count": len(payload["witnesses"]),
        "route_waypoint_counts": summary["route_waypoint_counts"],
    }, sort_keys=True))
    return 0 if payload["status"] == "PASS" else 8


if __name__ == "__main__":
    sys.exit(main())
