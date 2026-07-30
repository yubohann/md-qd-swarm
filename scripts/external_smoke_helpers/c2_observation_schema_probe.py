#!/usr/bin/env python3
"""Witness public C2 sensor streams without injecting targets or commands."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import rospy
from c2_observation_schema_metrics import TeamObservationLedger
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class ObservationSchemaProbe:
    def __init__(self, agent_id: int, ledger: TeamObservationLedger) -> None:
        self.agent_id = agent_id
        self.ledger = ledger
        self.invalid_messages: list[str] = []
        self._cloud_ordinal = 0

    def on_odometry(self, message: Odometry) -> None:
        values = (
            message.pose.pose.position.x,
            message.pose.pose.position.y,
            message.pose.pose.position.z,
            message.twist.twist.linear.x,
            message.twist.twist.linear.y,
            message.twist.twist.linear.z,
        )
        if all(math.isfinite(value) for value in values):
            self.ledger.record_odometry(self.agent_id)
        else:
            self.invalid_messages.append("ODOMETRY_NONFINITE")

    def on_sensor_pose(self, message: PoseStamped) -> None:
        position = message.pose.position
        orientation = message.pose.orientation
        values = (
            position.x,
            position.y,
            position.z,
            orientation.x,
            orientation.y,
            orientation.z,
            orientation.w,
        )
        if all(math.isfinite(value) for value in values):
            self.ledger.record_sensor_pose(self.agent_id)
        else:
            self.invalid_messages.append("SENSOR_POSE_NONFINITE")

    def on_geometry_cloud(self, message: PointCloud2) -> None:
        field_names = {field.name for field in message.fields}
        point_count = int(message.width) * int(message.height)
        if not {"x", "y", "z"}.issubset(field_names):
            self.invalid_messages.append("GEOMETRY_CLOUD_XYZ_MISSING")
            return
        if point_count < 0:
            self.invalid_messages.append("GEOMETRY_CLOUD_POINT_COUNT_INVALID")
            return
        self._cloud_ordinal += 1
        stamp = message.header.stamp
        source_observation_id = (
            f"c2-cloud-a{self.agent_id}-{stamp.secs}-{stamp.nsecs}-{message.header.seq}-"
            f"{self._cloud_ordinal}"
        )
        self.ledger.record_geometry_cloud(self.agent_id, source_observation_id, point_count)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--agents", required=True, type=int, choices=(1, 2))
    parser.add_argument("--warmup-seconds", type=float, default=12.0)
    parser.add_argument("--observe-seconds", type=float, default=30.0)
    parser.add_argument("--init-1-x", type=float, required=True)
    parser.add_argument("--init-1-y", type=float, required=True)
    parser.add_argument("--init-1-z", type=float, required=True)
    parser.add_argument("--init-2-x", type=float, required=True)
    parser.add_argument("--init-2-y", type=float, required=True)
    parser.add_argument("--init-2-z", type=float, required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.warmup_seconds < 0.0 or args.observe_seconds <= 0.0:
        raise ValueError("warmup_seconds must be non-negative and observe_seconds must be positive")

    rospy.init_node("c2_observation_schema_probe", anonymous=True, disable_signals=True)
    ledger = TeamObservationLedger(range(1, args.agents + 1))
    probes = [ObservationSchemaProbe(agent_id, ledger) for agent_id in range(1, args.agents + 1)]
    subscriptions = []
    for probe in probes:
        prefix = f"/quad_{probe.agent_id}/pcl_render_node"
        subscriptions.extend(
            (
                rospy.Subscriber(
                    f"/lidar_slam/odom_{probe.agent_id}",
                    Odometry,
                    probe.on_odometry,
                    queue_size=20,
                ),
                rospy.Subscriber(
                    f"{prefix}/sensor_pose",
                    PoseStamped,
                    probe.on_sensor_pose,
                    queue_size=20,
                ),
                rospy.Subscriber(
                    f"{prefix}/cloud",
                    PointCloud2,
                    probe.on_geometry_cloud,
                    queue_size=5,
                ),
            )
        )

    rate = rospy.Rate(20)
    warmup_deadline = time.monotonic() + args.warmup_seconds
    while not rospy.is_shutdown() and time.monotonic() < warmup_deadline:
        rate.sleep()
    observe_deadline = time.monotonic() + args.observe_seconds
    while not rospy.is_shutdown() and time.monotonic() < observe_deadline:
        rate.sleep()

    stream_summary = ledger.summary()
    invalid_messages = {
        str(probe.agent_id): probe.invalid_messages for probe in probes if probe.invalid_messages
    }
    failures: list[str] = []
    if not stream_summary["all_agents_ready"]:
        failures.append("PUBLIC_OBSERVATION_STREAM_NOT_READY")
    if invalid_messages:
        failures.append("PUBLIC_OBSERVATION_SCHEMA_INVALID")
    payload: dict[str, object] = {
        "schema_version": "c2-observation-schema-v1",
        "case_id": args.case_id,
        "map": args.map,
        "agents": args.agents,
        "renderer": "upstream-pcl-cpu-compatibility",
        "warmup_seconds": args.warmup_seconds,
        "observe_seconds": args.observe_seconds,
        "public_topics": {
            "odometry": "/lidar_slam/odom_<agent_id>",
            "sensor_pose": "/quad_<agent_id>/pcl_render_node/sensor_pose",
            "geometry_cloud": "/quad_<agent_id>/pcl_render_node/cloud",
        },
        "source_observation_id_scheme": (
            "c2-cloud-a{agent}-{stamp_secs}-{stamp_nsecs}-{header_seq}-{local_ordinal}"
        ),
        "stream_summary": stream_summary,
        "invalid_messages": invalid_messages,
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "claim_limit": (
            "Public stream-schema witness only. It proves neither target visibility, "
            "line-of-sight, dwell, detector accuracy, task validity nor method performance."
        ),
    }
    _write_json_atomic(args.output, payload)
    print(json.dumps(payload, sort_keys=True))
    return 0 if not failures else 8


if __name__ == "__main__":
    raise SystemExit(main())
