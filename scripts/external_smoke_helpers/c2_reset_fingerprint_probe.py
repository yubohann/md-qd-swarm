#!/usr/bin/env python3
# ruff: noqa: E402, I001
"""Read public C2 startup state without publishing targets or control commands."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import rospy
from c2_reset_fingerprint_metrics import TeamResetLedger
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry


PUBLIC_TOPICS = {
    "odometry": "/lidar_slam/odom_<agent_id>",
    "sensor_pose": "/quad_<agent_id>/pcl_render_node/sensor_pose",
}


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class ResetProbe:
    def __init__(self, agent_id: int, ledger: TeamResetLedger) -> None:
        self.agent_id = agent_id
        self.ledger = ledger
        self.invalid_messages: list[str] = []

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
            self.ledger.record_odometry(self.agent_id, values)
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
            self.ledger.record_sensor_pose(self.agent_id, values)
        else:
            self.invalid_messages.append("SENSOR_POSE_NONFINITE")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--agents", required=True, type=int, choices=(1, 2))
    parser.add_argument("--observe-seconds", type=float, default=8.0)
    parser.add_argument("--position-tolerance-m", type=float, default=0.5)
    parser.add_argument("--quantization-m", type=float, default=0.1)
    parser.add_argument("--init-1-x", type=float, required=True)
    parser.add_argument("--init-1-y", type=float, required=True)
    parser.add_argument("--init-1-z", type=float, required=True)
    parser.add_argument("--init-2-x", type=float, required=True)
    parser.add_argument("--init-2-y", type=float, required=True)
    parser.add_argument("--init-2-z", type=float, required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.observe_seconds <= 0.0:
        raise ValueError("observe_seconds must be positive")

    expected_positions = [
        (args.init_1_x, args.init_1_y, args.init_1_z),
        (args.init_2_x, args.init_2_y, args.init_2_z),
    ][: args.agents]
    rospy.init_node("c2_reset_fingerprint_probe", anonymous=True, disable_signals=True)
    ledger = TeamResetLedger(
        expected_positions,
        args.position_tolerance_m,
        args.quantization_m,
    )
    probes = [ResetProbe(agent_id, ledger) for agent_id in range(1, args.agents + 1)]
    subscriptions = []
    for probe in probes:
        subscriptions.extend(
            (
                rospy.Subscriber(
                    f"/lidar_slam/odom_{probe.agent_id}",
                    Odometry,
                    probe.on_odometry,
                    queue_size=20,
                ),
                rospy.Subscriber(
                    f"/quad_{probe.agent_id}/pcl_render_node/sensor_pose",
                    PoseStamped,
                    probe.on_sensor_pose,
                    queue_size=20,
                ),
            )
        )

    rate = rospy.Rate(20)
    deadline = time.monotonic() + args.observe_seconds
    while not rospy.is_shutdown() and time.monotonic() < deadline:
        rate.sleep()
    summary = ledger.summary()
    invalid_messages = {
        str(probe.agent_id): probe.invalid_messages for probe in probes if probe.invalid_messages
    }
    failures: list[str] = []
    if not summary["all_agents_ready"]:
        failures.append("INITIAL_PUBLIC_STATE_NOT_WITNESSED")
    if invalid_messages:
        failures.append("PUBLIC_RESET_STREAM_NONFINITE")
    payload: dict[str, object] = {
        "schema_version": "c2-reset-fingerprint-v1",
        "case_id": args.case_id,
        "map": args.map,
        "agents": args.agents,
        "renderer": "upstream-pcl-cpu-compatibility",
        "observe_seconds": args.observe_seconds,
        "position_tolerance_m": args.position_tolerance_m,
        "initial_positions": {
            f"agent_{index}": list(position)
            for index, position in enumerate(expected_positions, 1)
        },
        "public_topics": PUBLIC_TOPICS,
        "stream_summary": summary,
        "invalid_messages": invalid_messages,
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "claim_limit": (
            "Cold-start public-state witness only. It does not control C2, prove target-search "
            "validity, establish physical-contact collider semantics or evaluate a method."
        ),
    }
    _write_json_atomic(args.output, payload)
    print(json.dumps(payload, sort_keys=True))
    return 0 if not failures else 8


if __name__ == "__main__":
    raise SystemExit(main())
