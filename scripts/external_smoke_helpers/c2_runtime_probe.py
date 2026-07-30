#!/usr/bin/env python3
"""Collect machine-readable C2 runtime evidence without touching planner code."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import rospy
from c2_velocity_evidence import TrackingEvidence, VelocityEvidence
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from quadrotor_msgs.msg import PositionCommand
from sensor_msgs.msg import PointCloud2


def _finite(values: tuple[float, ...]) -> bool:
    return all(math.isfinite(value) for value in values)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class AgentProbe:
    def __init__(
        self,
        agent_id: int,
        started_at: float,
        max_velocity_mps: float,
        speed_tolerance_ratio: float,
    ) -> None:
        self.agent_id = agent_id
        self.started_at = started_at
        self.odom_messages = 0
        self.command_messages = 0
        self.cloud_messages = 0
        self.max_cloud_points = 0
        self.occupancy_messages = 0
        self.first_occupancy_points: int | None = None
        self.last_occupancy_points: int | None = None
        self.max_occupancy_points = 0
        self.first_position: tuple[float, float, float] | None = None
        self.last_position: tuple[float, float, float] | None = None
        self.max_displacement_m = 0.0
        self.minimum_z_m: float | None = None
        self.maximum_z_m: float | None = None
        self.velocity_evidence = VelocityEvidence(
            configured_max_component_mps=max_velocity_mps,
            hard_tolerance_ratio=speed_tolerance_ratio,
        )
        self.tracking_evidence = TrackingEvidence(
            configured_max_component_mps=max_velocity_mps,
            hard_tolerance_ratio=speed_tolerance_ratio,
        )
        self.first_nonfinite_odom_s: float | None = None
        self.first_nonfinite_command_s: float | None = None

    def begin_measurement_window(self) -> None:
        """Discard simulator warmup transients before the exploration trigger."""
        anchor = self.last_position
        self.odom_messages = 0
        self.command_messages = 0
        self.cloud_messages = 0
        self.max_cloud_points = 0
        self.occupancy_messages = 0
        self.first_occupancy_points = None
        self.last_occupancy_points = None
        self.max_occupancy_points = 0
        self.first_position = anchor
        self.max_displacement_m = 0.0
        self.velocity_evidence.reset()
        self.tracking_evidence.reset()
        self.first_nonfinite_odom_s = None
        self.first_nonfinite_command_s = None
        if anchor is None:
            self.minimum_z_m = None
            self.maximum_z_m = None
        else:
            self.minimum_z_m = anchor[2]
            self.maximum_z_m = anchor[2]

    def on_odom(self, message: Odometry) -> None:
        self.odom_messages += 1
        position = message.pose.pose.position
        velocity = message.twist.twist.linear
        values = (
            position.x,
            position.y,
            position.z,
            velocity.x,
            velocity.y,
            velocity.z,
        )
        if not _finite(values):
            if self.first_nonfinite_odom_s is None:
                self.first_nonfinite_odom_s = time.monotonic() - self.started_at
            return
        current = (position.x, position.y, position.z)
        if self.first_position is None:
            self.first_position = current
        self.last_position = current
        self.minimum_z_m = (
            position.z if self.minimum_z_m is None else min(self.minimum_z_m, position.z)
        )
        self.maximum_z_m = (
            position.z if self.maximum_z_m is None else max(self.maximum_z_m, position.z)
        )
        timestamp_s = message.header.stamp.to_sec()
        if timestamp_s <= 0.0:
            timestamp_s = time.monotonic()
        self.velocity_evidence.add(velocity.x, velocity.y, velocity.z, timestamp_s)
        self.tracking_evidence.add_odometry(
            current,
            (velocity.x, velocity.y, velocity.z),
            timestamp_s,
            time.monotonic(),
        )
        self.max_displacement_m = max(
            self.max_displacement_m,
            math.dist(self.first_position, current),
        )

    def on_command(self, message: PositionCommand) -> None:
        self.command_messages += 1
        position = message.position
        velocity = message.velocity
        acceleration = message.acceleration
        values = (
            position.x,
            position.y,
            position.z,
            velocity.x,
            velocity.y,
            velocity.z,
            acceleration.x,
            acceleration.y,
            acceleration.z,
            message.yaw,
            message.yaw_dot,
        )
        if not _finite(values) and self.first_nonfinite_command_s is None:
            self.first_nonfinite_command_s = time.monotonic() - self.started_at
        if _finite(values):
            timestamp_s = message.header.stamp.to_sec()
            if timestamp_s <= 0.0:
                timestamp_s = time.monotonic()
            self.tracking_evidence.add_command(
                (position.x, position.y, position.z),
                (velocity.x, velocity.y, velocity.z),
                (acceleration.x, acceleration.y, acceleration.z),
                timestamp_s,
            )

    def on_cloud(self, message: PointCloud2) -> None:
        self.cloud_messages += 1
        self.max_cloud_points = max(self.max_cloud_points, message.width * message.height)

    def on_occupancy(self, message: PointCloud2) -> None:
        """Track the published explored occupancy view without decoding private map state."""
        points = message.width * message.height
        self.occupancy_messages += 1
        if self.first_occupancy_points is None:
            self.first_occupancy_points = points
        self.last_occupancy_points = points
        self.max_occupancy_points = max(self.max_occupancy_points, points)

    def row(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "odom_messages": self.odom_messages,
            "command_messages": self.command_messages,
            "cloud_messages": self.cloud_messages,
            "max_cloud_points": self.max_cloud_points,
            "occupancy_messages": self.occupancy_messages,
            "first_occupancy_points": self.first_occupancy_points,
            "last_occupancy_points": self.last_occupancy_points,
            "max_occupancy_points": self.max_occupancy_points,
            "occupancy_point_growth": (
                None
                if self.first_occupancy_points is None or self.last_occupancy_points is None
                else self.last_occupancy_points - self.first_occupancy_points
            ),
            "first_position": self.first_position,
            "last_position": self.last_position,
            "max_displacement_m": round(self.max_displacement_m, 6),
            "minimum_z_m": self.minimum_z_m,
            "maximum_z_m": self.maximum_z_m,
            "first_nonfinite_odom_s": self.first_nonfinite_odom_s,
            "first_nonfinite_command_s": self.first_nonfinite_command_s,
            **self.velocity_evidence.summary(),
            "tracking_evidence": self.tracking_evidence.summary(),
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--agents", required=True, type=int, choices=(1, 2))
    parser.add_argument("--warmup-seconds", type=float, default=12.0)
    parser.add_argument("--observe-seconds", type=float, default=30.0)
    parser.add_argument("--max-velocity-mps", type=float, default=2.0)
    parser.add_argument("--speed-tolerance-ratio", type=float, default=1.5)
    parser.add_argument("--init-1-x", type=float, required=True)
    parser.add_argument("--init-1-y", type=float, required=True)
    parser.add_argument("--init-1-z", type=float, required=True)
    parser.add_argument("--init-2-x", type=float, required=True)
    parser.add_argument("--init-2-y", type=float, required=True)
    parser.add_argument("--init-2-z", type=float, required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    initial_positions = {
        "agent_1": [args.init_1_x, args.init_1_y, args.init_1_z],
        "agent_2": [args.init_2_x, args.init_2_y, args.init_2_z],
    }
    initial_positions = dict(list(initial_positions.items())[: args.agents])
    if not all(
        math.isfinite(value) for position in initial_positions.values() for value in position
    ):
        raise ValueError("initial positions must be finite")
    if args.max_velocity_mps <= 0.0 or args.speed_tolerance_ratio < 1.0:
        raise ValueError("velocity limit must be positive and tolerance ratio must be at least one")

    rospy.init_node("c2_qualification_probe", anonymous=True, disable_signals=True)
    started_at = time.monotonic()
    probes = [
        AgentProbe(
            agent_id,
            started_at,
            args.max_velocity_mps,
            args.speed_tolerance_ratio,
        )
        for agent_id in range(1, args.agents + 1)
    ]
    subscriptions = []
    for probe in probes:
        subscriptions.extend(
            (
                rospy.Subscriber(
                    f"/lidar_slam/odom_{probe.agent_id}", Odometry, probe.on_odom, queue_size=20
                ),
                rospy.Subscriber(
                    f"/quad_{probe.agent_id}/planning/pos_cmd_{probe.agent_id}",
                    PositionCommand,
                    probe.on_command,
                    queue_size=20,
                ),
                rospy.Subscriber(
                    f"/quad_{probe.agent_id}/pcl_render_node/cloud",
                    PointCloud2,
                    probe.on_cloud,
                    queue_size=2,
                ),
                rospy.Subscriber(
                    f"/sdf_map/occupancy_all_{probe.agent_id}",
                    PointCloud2,
                    probe.on_occupancy,
                    queue_size=2,
                ),
            )
        )

    publisher = rospy.Publisher("/move_base_simple/goal", PoseStamped, queue_size=1, latch=True)
    warmup_deadline = time.monotonic() + args.warmup_seconds
    rate = rospy.Rate(20)
    while not rospy.is_shutdown() and time.monotonic() < warmup_deadline:
        rate.sleep()

    readiness = all(probe.odom_messages > 0 and probe.cloud_messages > 0 for probe in probes)
    trigger_time_s: float | None = None
    if readiness:
        for probe in probes:
            probe.begin_measurement_window()
        message = PoseStamped()
        message.header.stamp = rospy.Time.now()
        message.header.frame_id = "world"
        message.pose.position.z = 1.0
        message.pose.orientation.w = 1.0
        publisher.publish(message)
        trigger_time_s = time.monotonic() - started_at

    observe_deadline = time.monotonic() + args.observe_seconds
    while not rospy.is_shutdown() and time.monotonic() < observe_deadline:
        rate.sleep()

    rows = [probe.row() for probe in probes]
    failures: list[str] = []
    maximum_reasonable_displacement_m = 2.0 * args.observe_seconds + 5.0
    if not readiness:
        failures.append("ODOMETRY_OR_CLOUD_NOT_READY")
    for row in rows:
        agent_id = row["agent_id"]
        if row["first_nonfinite_odom_s"] is not None:
            failures.append(f"AGENT_{agent_id}_NONFINITE_ODOMETRY")
        if row["first_nonfinite_command_s"] is not None:
            failures.append(f"AGENT_{agent_id}_NONFINITE_POSITION_COMMAND")
        if row["command_messages"] == 0:
            failures.append(f"AGENT_{agent_id}_NO_POSITION_COMMAND")
        if row["max_displacement_m"] < 0.05:
            failures.append(f"AGENT_{agent_id}_NO_MEASURABLE_MOTION")
        if row["max_displacement_m"] > maximum_reasonable_displacement_m:
            failures.append(f"AGENT_{agent_id}_IMPLAUSIBLE_DISPLACEMENT")
        if row["minimum_z_m"] is not None and row["minimum_z_m"] < -0.5:
            failures.append(f"AGENT_{agent_id}_BELOW_SCENE_FLOOR")
        if row["maximum_z_m"] is not None and row["maximum_z_m"] > 20.0:
            failures.append(f"AGENT_{agent_id}_ABOVE_SCENE_CEILING")
        if row["emergency_vector_speed"]:
            failures.append(f"AGENT_{agent_id}_EMERGENCY_VECTOR_SPEED")
        if row["sustained_component_overspeed"]:
            failures.append(f"AGENT_{agent_id}_SUSTAINED_COMPONENT_OVERSPEED")

    payload = {
        "schema_version": "c2-runtime-qualification-v4",
        "case_id": args.case_id,
        "map": args.map,
        "agents": args.agents,
        "initial_positions": initial_positions,
        "renderer": "upstream-pcl-cpu-compatibility",
        "warmup_seconds": args.warmup_seconds,
        "observe_seconds": args.observe_seconds,
        "maximum_reasonable_displacement_m": maximum_reasonable_displacement_m,
        "configured_max_velocity_mps": args.max_velocity_mps,
        "speed_tolerance_ratio": args.speed_tolerance_ratio,
        "velocity_limit_semantics": "component_wise_upstream_bspline_limit",
        "trigger_time_s": trigger_time_s,
        "agents_evidence": rows,
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "claim_limit": (
            "Headless CPU compatibility run: upstream planner, controller equations, and "
            "dynamics equations unchanged; OpenGL renderer replaced by the upstream CPU PCL "
            "renderer; 200 Hz simulator/controller hot-path logging disabled"
        ),
    }
    _write_json_atomic(args.output, payload)
    print(json.dumps(payload, sort_keys=True))
    return 0 if not failures else 8


if __name__ == "__main__":
    raise SystemExit(main())
