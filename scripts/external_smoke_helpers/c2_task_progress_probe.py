#!/usr/bin/env python3
"""Measure public team-map progress in a running C2/MARSIM episode."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import rospy
from c2_progress_metrics import TeamOccupiedSurfaceVoxelLedger, voxelize_points
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs import point_cloud2
from sensor_msgs.msg import PointCloud2


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _decode_voxels(
    message: PointCloud2, voxel_size_m: float
) -> tuple[set[tuple[int, int, int]], int]:
    points = list(
        point_cloud2.read_points(
            message,
            field_names=("x", "y", "z"),
            skip_nans=True,
        )
    )
    return voxelize_points(points, voxel_size_m), len(points)


class ProgressProbe:
    def __init__(
        self,
        agent_id: int,
        ledger: TeamOccupiedSurfaceVoxelLedger,
        voxel_size_m: float,
    ) -> None:
        self.agent_id = agent_id
        self.ledger = ledger
        self.voxel_size_m = voxel_size_m
        self.odom_messages = 0
        self.decode_failures: list[str] = []

    def on_odom(self, message: Odometry) -> None:
        values = (
            message.pose.pose.position.x,
            message.pose.pose.position.y,
            message.pose.pose.position.z,
            message.twist.twist.linear.x,
            message.twist.twist.linear.y,
            message.twist.twist.linear.z,
        )
        if all(math.isfinite(value) for value in values):
            self.odom_messages += 1

    def on_occupied(self, message: PointCloud2) -> None:
        self._record("occupied_surface", message)

    def _record(self, stream: str, message: PointCloud2) -> None:
        try:
            voxels, raw_points = _decode_voxels(message, self.voxel_size_m)
        except (TypeError, ValueError) as exc:
            self.decode_failures.append(f"{stream}:{type(exc).__name__}")
            return
        self.ledger.record(self.agent_id, stream, voxels, raw_points)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--agents", required=True, type=int, choices=(1, 2))
    parser.add_argument("--warmup-seconds", type=float, default=12.0)
    parser.add_argument("--observe-seconds", type=float, default=30.0)
    parser.add_argument("--voxel-size-m", type=float, default=0.1)
    parser.add_argument("--minimum-growth-voxels", type=int, default=1000)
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
    if args.voxel_size_m <= 0.0 or args.minimum_growth_voxels < 1:
        raise ValueError("voxel size and minimum growth must be positive")

    initial_positions = {
        "agent_1": [args.init_1_x, args.init_1_y, args.init_1_z],
        "agent_2": [args.init_2_x, args.init_2_y, args.init_2_z],
    }
    initial_positions = dict(list(initial_positions.items())[: args.agents])
    if not all(
        math.isfinite(value) for position in initial_positions.values() for value in position
    ):
        raise ValueError("initial positions must be finite")

    rospy.init_node("c2_task_progress_probe", anonymous=True, disable_signals=True)
    ledger = TeamOccupiedSurfaceVoxelLedger(range(1, args.agents + 1))
    probes = [
        ProgressProbe(agent_id, ledger, args.voxel_size_m)
        for agent_id in range(1, args.agents + 1)
    ]
    subscriptions = []
    for probe in probes:
        subscriptions.extend(
            (
                rospy.Subscriber(
                    f"/lidar_slam/odom_{probe.agent_id}",
                    Odometry,
                    probe.on_odom,
                    queue_size=20,
                ),
                rospy.Subscriber(
                    f"/sdf_map/occupancy_all_{probe.agent_id}",
                    PointCloud2,
                    probe.on_occupied,
                    queue_size=1,
                ),
            )
        )

    publisher = rospy.Publisher("/move_base_simple/goal", PoseStamped, queue_size=1, latch=True)
    rate = rospy.Rate(20)
    warmup_deadline = time.monotonic() + args.warmup_seconds
    while not rospy.is_shutdown() and time.monotonic() < warmup_deadline:
        rate.sleep()

    readiness = all(probe.odom_messages > 0 for probe in probes)
    trigger_time_s: float | None = None
    if readiness:
        message = PoseStamped()
        message.header.stamp = rospy.Time.now()
        message.header.frame_id = "world"
        message.pose.position.z = 1.0
        message.pose.orientation.w = 1.0
        publisher.publish(message)
        trigger_time_s = time.monotonic()

    observe_deadline = time.monotonic() + args.observe_seconds
    while not rospy.is_shutdown() and time.monotonic() < observe_deadline:
        rate.sleep()

    map_summary = ledger.summary()
    growth = map_summary["team_occupied_surface_voxel_union_growth"]
    failures: list[str] = []
    if not readiness:
        failures.append("ODOMETRY_NOT_READY")
    if not map_summary["all_streams_ready"]:
        failures.append("PUBLIC_OCCUPIED_SURFACE_STREAM_NOT_READY")
    if any(probe.decode_failures for probe in probes):
        failures.append("PUBLIC_MAP_DECODE_FAILURE")
    if growth is None or growth < args.minimum_growth_voxels:
        failures.append("INSUFFICIENT_TEAM_OCCUPIED_SURFACE_GROWTH")

    payload = {
        "schema_version": "c2-task-progress-v1",
        "case_id": args.case_id,
        "map": args.map,
        "agents": args.agents,
        "initial_positions": initial_positions,
        "renderer": "upstream-pcl-cpu-compatibility",
        "warmup_seconds": args.warmup_seconds,
        "observe_seconds": args.observe_seconds,
        "voxel_size_m": args.voxel_size_m,
        "minimum_growth_voxels": args.minimum_growth_voxels,
        "trigger_time_monotonic_s": trigger_time_s,
        "public_topics": {
            "occupied_surface": "/sdf_map/occupancy_all_<agent_id>",
        },
        "agent_odometry_messages": {str(probe.agent_id): probe.odom_messages for probe in probes},
        "decode_failures": {str(probe.agent_id): probe.decode_failures for probe in probes},
        "team_map_progress": map_summary,
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "claim_limit": (
            "Public occupied-surface progress proxy only: the union counts current occupied "
            "map voxels after quantization. It is neither explored free volume, truth-normalized "
            "coverage, target "
            "confirmation, nor evidence of a multi-UAV or QD+RL advantage."
        ),
    }
    _write_json_atomic(args.output, payload)
    print(json.dumps(payload, sort_keys=True))
    return 0 if not failures else 8


if __name__ == "__main__":
    raise SystemExit(main())
