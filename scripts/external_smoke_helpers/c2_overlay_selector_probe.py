#!/usr/bin/env python3
"""Run a deterministic, high-level-only C2 overlay admission selector.

The selector can publish only ``/c2_overlay/select_candidate``.  It chooses
the first legal candidate in each native C2 snapshot and records whether the
native C2 planner subsequently produced a route receipt and MARSIM emitted
commands and measured motion.  It never reads target truth and cannot publish
trajectory geometry.
"""

# ruff: noqa: B905, I001

from __future__ import annotations

import argparse
import json
import math
import os
import re
import threading
import time
from pathlib import Path

import rospy

from c2_overlay_wire import (
    encode_first_legal_action,
    parse_event,
    parse_receipt,
    parse_snapshot,
)
from nav_msgs.msg import Odometry
from quadrotor_msgs.msg import PositionCommand
from std_msgs.msg import String


_SNAPSHOT_AGENT = re.compile(r"-a([1-9][0-9]*)-d([1-9][0-9]*)$")


def _write_json_atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(str(temporary), str(path))


def _snapshot_agent(snapshot_id):
    match = _SNAPSHOT_AGENT.search(snapshot_id)
    if match is None:
        raise ValueError("snapshot ID does not carry an agent and decision suffix")
    return int(match.group(1))


class _AgentExecutionEvidence:
    def __init__(self, agent_id):
        self.agent_id = agent_id
        self.odom_messages = 0
        self.command_messages = 0
        self.first_position = None
        self.last_position = None
        self.max_displacement_m = 0.0
        self.invalid_messages = []

    def on_odometry(self, message):
        point = message.pose.pose.position
        velocity = message.twist.twist.linear
        values = (point.x, point.y, point.z, velocity.x, velocity.y, velocity.z)
        if not all(math.isfinite(value) for value in values):
            self.invalid_messages.append("ODOMETRY_NONFINITE")
            return
        self.odom_messages += 1
        current = (point.x, point.y, point.z)
        if self.first_position is None:
            self.first_position = current
        self.last_position = current
        self.max_displacement_m = max(
            self.max_displacement_m,
            math.sqrt(
                sum(
                    (current[index] - self.first_position[index]) ** 2
                    for index in range(3)
                )
            ),
        )

    def on_command(self, message):
        values = (
            message.position.x, message.position.y, message.position.z,
            message.velocity.x, message.velocity.y, message.velocity.z,
            message.acceleration.x, message.acceleration.y, message.acceleration.z,
            message.yaw, message.yaw_dot,
        )
        if not all(math.isfinite(value) for value in values):
            self.invalid_messages.append("POSITION_COMMAND_NONFINITE")
            return
        self.command_messages += 1

    def summary(self):
        return {
            "agent_id": self.agent_id,
            "odom_messages": self.odom_messages,
            "position_command_messages": self.command_messages,
            "first_position": self.first_position,
            "last_position": self.last_position,
            "max_displacement_m": round(self.max_displacement_m, 6),
            "invalid_messages": sorted(set(self.invalid_messages)),
        }


class OverlaySelectorProbe:
    def __init__(self, case_id, agents):
        self.case_id = case_id
        self.agents = agents
        self.lock = threading.Lock()
        self.publisher = rospy.Publisher(
            "/c2_overlay/select_candidate", String, queue_size=20, latch=False
        )
        self.snapshots = {}
        self.actions = {}
        self.receipts = []
        self.events = []
        self.parse_errors = []
        self.action_counter = 0
        self.execution = {agent_id: _AgentExecutionEvidence(agent_id) for agent_id in agents}

    def on_snapshot(self, message):
        try:
            snapshot = parse_snapshot(message.data)
            if snapshot.case_id != self.case_id:
                return
            if snapshot.candidate_kind != "frontier":
                raise ValueError("snapshot candidate kind is not frontier")
            agent_id = _snapshot_agent(snapshot.snapshot_id)
            if agent_id not in self.execution:
                raise ValueError("snapshot agent is outside the configured team")
            with self.lock:
                if snapshot.snapshot_id in self.actions:
                    return
                self.action_counter += 1
                action_id = "c2-selector-action-" + str(self.action_counter)
                token_id = "c2-selector-token-" + str(self.action_counter)
                payload = encode_first_legal_action(
                    snapshot,
                    action_id=action_id,
                    token_id=token_id,
                    requested_at=time.monotonic(),
                )
                self.snapshots[snapshot.snapshot_id] = snapshot
                self.actions[snapshot.snapshot_id] = {
                    "action_id": action_id,
                    "token_id": token_id,
                    "candidate_id": next(
                        candidate
                        # Snapshot parsing checks alignment; Noetic uses Python 3.8.
                        for candidate, is_legal in zip(  # noqa: B905
                            snapshot.candidate_ids, snapshot.legal_mask
                        )
                        if is_legal
                    ),
                    "wire_payload": payload,
                }
            self.publisher.publish(String(data=payload))
        except ValueError as exc:
            with self.lock:
                self.parse_errors.append("SNAPSHOT:" + type(exc).__name__)

    def on_receipt(self, message):
        try:
            receipt = parse_receipt(message.data)
            with self.lock:
                snapshot = self.snapshots.get(receipt["snapshot_id"])
                action = self.actions.get(receipt["snapshot_id"])
                if snapshot is None or action is None:
                    raise ValueError("receipt does not bind a local selector action")
                bindings = {
                    "action_id": action["action_id"],
                    "token_id": action["token_id"],
                    "candidate_id": action["candidate_id"],
                    "candidate_manifest_hash": snapshot.candidate_manifest_hash,
                }
                if any(receipt[key] != expected for key, expected in bindings.items()):
                    raise ValueError("receipt binding mismatch")
                self.receipts.append(dict(receipt))
        except ValueError as exc:
            with self.lock:
                self.parse_errors.append("RECEIPT:" + type(exc).__name__)

    def on_event(self, message):
        try:
            event = parse_event(message.data)
            with self.lock:
                self.events.append(dict(event))
        except ValueError as exc:
            with self.lock:
                self.parse_errors.append("EVENT:" + type(exc).__name__)

    def on_odometry(self, agent_id, message):
        with self.lock:
            self.execution[agent_id].on_odometry(message)

    def on_command(self, agent_id, message):
        with self.lock:
            self.execution[agent_id].on_command(message)

    def report(self):
        with self.lock:
            snapshots = {
                snapshot_id: {
                    "agent_id": _snapshot_agent(snapshot_id),
                    "decision_index": snapshot.decision_index,
                    "source_observation_ids": list(snapshot.source_observation_ids),
                    "candidate_ids": list(snapshot.candidate_ids),
                    "legal_mask": list(snapshot.legal_mask),
                    "candidate_manifest_hash": snapshot.candidate_manifest_hash,
                    "public_state_hash": snapshot.public_state_hash,
                    "budget_seconds": snapshot.budget_seconds,
                }
                for snapshot_id, snapshot in self.snapshots.items()
            }
            actions = {
                snapshot_id: {
                    key: value for key, value in action.items() if key != "wire_payload"
                }
                for snapshot_id, action in self.actions.items()
            }
            receipts = list(self.receipts)
            events = list(self.events)
            parse_errors = sorted(set(self.parse_errors))
            execution = {
                str(agent): evidence.summary() for agent, evidence in self.execution.items()
            }

        snapshot_agents = {_snapshot_agent(snapshot_id) for snapshot_id in snapshots}
        applied_agents = {
            _snapshot_agent(receipt["snapshot_id"])
            for receipt in receipts
            if receipt["status"] == "APPLIED"
        }
        failures = []
        if snapshot_agents != set(self.agents):
            failures.append("NOT_ALL_AGENTS_PUBLISHED_NATIVE_FRONTIER_SNAPSHOTS")
        if not receipts or not applied_agents:
            failures.append("NO_NATIVE_PLANNER_APPLIED_RECEIPT")
        for agent_id in applied_agents:
            row = execution[str(agent_id)]
            if row["position_command_messages"] == 0:
                failures.append("APPLIED_AGENT_NO_MARSIM_COMMAND_" + str(agent_id))
            if row["max_displacement_m"] < 0.05:
                failures.append("APPLIED_AGENT_NO_MEASURED_MOTION_" + str(agent_id))
        if parse_errors:
            failures.append("WIRE_PARSE_OR_BINDING_FAILURE")
        if any(row["invalid_messages"] for row in execution.values()):
            failures.append("NONFINITE_EXECUTION_MESSAGE")
        return {
            "schema_version": "c2-overlay-runtime-selector-v1",
            "case_id": self.case_id,
            "agents": list(self.agents),
            "selector": "deterministic-first-legal-native-frontier",
            "published_topics": ["/c2_overlay/select_candidate"],
            "subscribed_topics": [
                "/c2_overlay/decision_snapshot",
                "/c2_overlay/applied_route_receipt",
                "/c2_overlay/audit_event",
                "/lidar_slam/odom_<agent_id>",
                "/quad_<agent_id>/planning/pos_cmd_<agent_id>",
            ],
            "snapshots": snapshots,
            "actions": actions,
            "receipts": receipts,
            "events": events,
            "execution_evidence": execution,
            "parse_errors": parse_errors,
            "status": "PASS" if not failures else "FAIL",
            "failures": sorted(set(failures)),
            "claim_limit": (
                "Runtime admission witness only. The selector reads public C2 snapshots and "
                "can choose only an existing legal frontier ID. It does not read targets, "
                "does not publish B-splines, and is neither a QD, RL, RFG nor search-score result."
            ),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--agents", required=True, type=int, choices=(2,))
    parser.add_argument("--observe-seconds", type=float, default=35.0)
    parser.add_argument("--ready", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.observe_seconds <= 0.0 or not math.isfinite(args.observe_seconds):
        raise ValueError("observe_seconds must be finite and positive")

    rospy.init_node("c2_overlay_selector_probe", anonymous=True, disable_signals=True)
    probe = OverlaySelectorProbe(args.case_id, tuple(range(1, args.agents + 1)))
    subscriptions = [
        rospy.Subscriber(
            "/c2_overlay/decision_snapshot", String, probe.on_snapshot, queue_size=20
        ),
        rospy.Subscriber(
            "/c2_overlay/applied_route_receipt", String, probe.on_receipt, queue_size=20
        ),
        rospy.Subscriber("/c2_overlay/audit_event", String, probe.on_event, queue_size=20),
    ]
    for agent_id in range(1, args.agents + 1):
        subscriptions.append(rospy.Subscriber(
            "/lidar_slam/odom_" + str(agent_id),
            Odometry,
            lambda message, current=agent_id: probe.on_odometry(current, message),
            queue_size=50,
        ))
        subscriptions.append(rospy.Subscriber(
            "/quad_" + str(agent_id) + "/planning/pos_cmd_" + str(agent_id),
            PositionCommand,
            lambda message, current=agent_id: probe.on_command(current, message),
            queue_size=50,
        ))

    # Give ROS master one short scheduling window to register subscriptions
    # before the runner is allowed to publish the native C2 start trigger.
    rospy.sleep(0.5)
    _write_json_atomic(args.ready, {
        "schema_version": "c2-overlay-selector-ready-v1",
        "case_id": args.case_id,
        "published_topics": ["/c2_overlay/select_candidate"],
        "status": "READY",
    })
    deadline = time.monotonic() + args.observe_seconds
    rate = rospy.Rate(30)
    while not rospy.is_shutdown() and time.monotonic() < deadline:
        rate.sleep()

    report = probe.report()
    _write_json_atomic(args.output, report)
    print(json.dumps({
        "status": report["status"],
        "snapshot_count": len(report["snapshots"]),
        "receipt_count": len(report["receipts"]),
    }, sort_keys=True))
    return 0 if report["status"] == "PASS" else 8


if __name__ == "__main__":
    raise SystemExit(main())
