#!/usr/bin/env python3
"""Record evaluator-private C2 observation witnesses for one development episode.

The probe subscribes only to C2's public sensor-pose and point-cloud topics.
It does not read target truth, add target assets, inspect C2 internals, or send
method actions.  The optional fixed native-planner trigger is the same public
startup trigger used by the existing C2 task-progress qualification probe.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import rospy
from c2_target_search_observation_metrics import C2EvaluationWindow, C2TargetSearchObservationLedger
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import PointCloud2


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _stamp_seconds(message) -> float:
    stamp = message.header.stamp
    return float(stamp.secs) + float(stamp.nsecs) * 1e-9


class TargetSearchObservationProbe:
    def __init__(
        self,
        agent_id: int,
        recorder: C2TargetSearchObservationLedger,
        evaluation_window: C2EvaluationWindow,
    ) -> None:
        self.agent_id = agent_id
        self.recorder = recorder
        self.evaluation_window = evaluation_window
        self._lock = threading.Lock()

    def on_sensor_pose(self, message: PoseStamped) -> None:
        position = message.pose.position
        orientation = message.pose.orientation
        absolute_timestamp = _stamp_seconds(message)
        values = (
            position.x,
            position.y,
            position.z,
            orientation.x,
            orientation.y,
            orientation.z,
            orientation.w,
            absolute_timestamp,
        )
        if not all(math.isfinite(value) for value in values):
            with self._lock:
                self.recorder.record_input_error("SENSOR_POSE_NONFINITE")
            return
        try:
            with self._lock:
                timestamp = self.evaluation_window.relative_timestamp(absolute_timestamp)
                if timestamp is None:
                    return
                self.recorder.record_sensor_pose(
                    self.agent_id,
                    timestamp,
                    (position.x, position.y, position.z),
                    (
                        orientation.x,
                        orientation.y,
                        orientation.z,
                        orientation.w,
                    ),
                )
        except ValueError:
            with self._lock:
                self.recorder.record_input_error("SENSOR_POSE_INVALID")

    def on_geometry_cloud(self, message: PointCloud2) -> None:
        field_names = {field.name for field in message.fields}
        if not {"x", "y", "z"}.issubset(field_names):
            with self._lock:
                self.recorder.record_input_error("GEOMETRY_CLOUD_XYZ_MISSING")
            return
        point_count = int(message.width) * int(message.height)
        if point_count < 0:
            with self._lock:
                self.recorder.record_input_error("GEOMETRY_CLOUD_POINT_COUNT_INVALID")
            return
        stamp = message.header.stamp
        absolute_timestamp = _stamp_seconds(message)
        try:
            with self._lock:
                timestamp = self.evaluation_window.relative_timestamp(absolute_timestamp)
                if timestamp is None:
                    return
                self.recorder.record_geometry_cloud(
                    self.agent_id,
                    timestamp,
                    int(stamp.secs),
                    int(stamp.nsecs),
                    int(message.header.seq),
                    point_count,
                )
        except ValueError:
            with self._lock:
                self.recorder.record_input_error("GEOMETRY_CLOUD_INVALID")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--episode-id", required=True)
    parser.add_argument("--agents", required=True, type=int, choices=(1, 2))
    parser.add_argument("--warmup-seconds", type=float, default=12.0)
    parser.add_argument("--observe-seconds", type=float, default=30.0)
    parser.add_argument("--max-sync-delta-seconds", type=float, default=0.05)
    # Accepted for the common C2 qualification launcher; the upstream launch owns starts.
    parser.add_argument("--init-1-x", type=float, required=True)
    parser.add_argument("--init-1-y", type=float, required=True)
    parser.add_argument("--init-1-z", type=float, required=True)
    parser.add_argument("--init-2-x", type=float, required=True)
    parser.add_argument("--init-2-y", type=float, required=True)
    parser.add_argument("--init-2-z", type=float, required=True)
    parser.add_argument("--trigger-native-planner", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.warmup_seconds < 0.0 or args.observe_seconds <= 0.0:
        raise ValueError("warmup_seconds must be non-negative and observe_seconds must be positive")
    if args.max_sync_delta_seconds <= 0.0 or not math.isfinite(args.max_sync_delta_seconds):
        raise ValueError("max_sync_delta_seconds must be finite and positive")

    rospy.init_node("c2_target_search_observation_probe", anonymous=True, disable_signals=True)
    recorder = C2TargetSearchObservationLedger(
        args.episode_id,
        tuple(range(1, args.agents + 1)),
        args.max_sync_delta_seconds,
    )
    evaluation_window = C2EvaluationWindow()
    probes = [
        TargetSearchObservationProbe(agent_id, recorder, evaluation_window)
        for agent_id in range(1, args.agents + 1)
    ]
    subscriptions = []
    for probe in probes:
        prefix = f"/quad_{probe.agent_id}/pcl_render_node"
        subscriptions.extend(
            (
                rospy.Subscriber(
                    f"{prefix}/sensor_pose", PoseStamped, probe.on_sensor_pose, queue_size=30
                ),
                rospy.Subscriber(
                    f"{prefix}/cloud", PointCloud2, probe.on_geometry_cloud, queue_size=10
                ),
            )
        )

    native_trigger_time_monotonic_s = None
    trigger = rospy.Publisher("/move_base_simple/goal", PoseStamped, queue_size=1, latch=True)
    rate = rospy.Rate(20)
    warmup_deadline = time.monotonic() + args.warmup_seconds
    while not rospy.is_shutdown() and time.monotonic() < warmup_deadline:
        rate.sleep()
    evaluation_window.begin(rospy.Time.now().to_sec())
    if args.trigger_native_planner and not rospy.is_shutdown():
        message = PoseStamped()
        message.header.stamp = rospy.Time.now()
        message.header.frame_id = "world"
        message.pose.position.z = 1.0
        message.pose.orientation.w = 1.0
        trigger.publish(message)
        native_trigger_time_monotonic_s = time.monotonic()
    observe_deadline = time.monotonic() + args.observe_seconds
    while not rospy.is_shutdown() and time.monotonic() < observe_deadline:
        rate.sleep()

    private_payload = recorder.finalize()
    private_payload.update(
        {
            "case_id": args.case_id,
            "map": args.map,
            "renderer": "upstream-pcl-cpu-compatibility",
            "warmup_seconds": args.warmup_seconds,
            "observe_seconds": args.observe_seconds,
            "native_planner_triggered": args.trigger_native_planner,
            "native_trigger_time_monotonic_s": native_trigger_time_monotonic_s,
            "evaluation_timestamp_semantics": "seconds_since_post_warmup_window_start",
            "evaluation_window_start_timestamp_seconds": evaluation_window.start_timestamp_seconds,
            "public_topics": {
                "sensor_pose": "/quad_<agent_id>/pcl_render_node/sensor_pose",
                "geometry_cloud": "/quad_<agent_id>/pcl_render_node/cloud",
            },
            "source_observation_id_scheme": (
                "c2-cloud-a{agent}-{stamp_secs}-{stamp_nsecs}-{header_seq}-{local_ordinal}"
            ),
        }
    )
    _write_json_atomic(args.output, private_payload)
    print(
        json.dumps(
            {
                "case_id": args.case_id,
                "status": private_payload["status"],
                "accepted_witness_count": len(private_payload["witnesses"]),
                "rejection_counts": private_payload["rejection_counts"],
            },
            sort_keys=True,
        )
    )
    return 0 if private_payload["status"] == "PASS" else 8


if __name__ == "__main__":
    sys.exit(main())
