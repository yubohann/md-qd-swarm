"""Pure, Python-3.8-compatible accounting for C2 cold-start reset witnesses."""

from __future__ import annotations

import hashlib
import json
import math


def _finite_tuple(values, name):
    row = tuple(float(value) for value in values)
    if not row or not all(math.isfinite(value) for value in row):
        raise ValueError(name + " must contain finite values")
    return row


def _grid(values, quantization_m):
    return [int(round(value / quantization_m)) for value in values]


class AgentResetLedger:
    def __init__(self, expected_position, position_tolerance_m, quantization_m):
        self.expected_position = _finite_tuple(expected_position, "expected_position")
        if len(self.expected_position) != 3:
            raise ValueError("expected_position must be xyz")
        if position_tolerance_m <= 0.0 or quantization_m <= 0.0:
            raise ValueError("reset tolerances must be positive")
        self.position_tolerance_m = float(position_tolerance_m)
        self.quantization_m = float(quantization_m)
        self.odometry_messages = 0
        self.sensor_pose_messages = 0
        self._best_odometry = None
        self._best_sensor_pose = None

    def _candidate(self, position, values, ordinal):
        if len(position) != len(self.expected_position):
            raise ValueError("position and expected_position dimensions differ")
        distance = math.sqrt(
            sum(
                (position[index] - self.expected_position[index]) ** 2
                for index in range(len(self.expected_position))
            )
        )
        return (distance, ordinal, tuple(values))

    def record_odometry(self, values):
        row = _finite_tuple(values, "odometry")
        if len(row) != 6:
            raise ValueError("odometry must contain xyz and linear velocity")
        self.odometry_messages += 1
        candidate = self._candidate(row[:3], row, self.odometry_messages)
        if self._best_odometry is None or candidate[:2] < self._best_odometry[:2]:
            self._best_odometry = candidate

    def record_sensor_pose(self, values):
        row = _finite_tuple(values, "sensor_pose")
        if len(row) != 7:
            raise ValueError("sensor_pose must contain xyz and quaternion")
        self.sensor_pose_messages += 1
        candidate = self._candidate(row[:3], row, self.sensor_pose_messages)
        if self._best_sensor_pose is None or candidate[:2] < self._best_sensor_pose[:2]:
            self._best_sensor_pose = candidate

    @property
    def ready(self):
        return (
            self._best_odometry is not None
            and self._best_sensor_pose is not None
            and self._best_odometry[0] <= self.position_tolerance_m
            and self._best_sensor_pose[0] <= self.position_tolerance_m
        )

    def summary(self):
        odometry = self._best_odometry
        sensor_pose = self._best_sensor_pose
        return {
            "expected_position": list(self.expected_position),
            "odometry_messages": self.odometry_messages,
            "sensor_pose_messages": self.sensor_pose_messages,
            "nearest_odometry_distance_m": odometry[0] if odometry is not None else None,
            "nearest_sensor_pose_distance_m": sensor_pose[0] if sensor_pose is not None else None,
            "odometry_position_grid": (
                _grid(odometry[2][:3], self.quantization_m) if odometry is not None else None
            ),
            "sensor_pose_position_grid": (
                _grid(sensor_pose[2][:3], self.quantization_m)
                if sensor_pose is not None
                else None
            ),
            "ready": self.ready,
        }


class TeamResetLedger:
    def __init__(self, expected_positions, position_tolerance_m, quantization_m):
        positions = tuple(expected_positions)
        if not positions:
            raise ValueError("expected_positions must be non-empty")
        self._agents = {
            index: AgentResetLedger(position, position_tolerance_m, quantization_m)
            for index, position in enumerate(positions, 1)
        }
        self.quantization_m = float(quantization_m)

    def _agent(self, agent_id):
        if agent_id not in self._agents:
            raise ValueError("unknown agent_id " + str(agent_id))
        return self._agents[agent_id]

    def record_odometry(self, agent_id, values):
        self._agent(agent_id).record_odometry(values)

    def record_sensor_pose(self, agent_id, values):
        self._agent(agent_id).record_sensor_pose(values)

    def summary(self):
        agents = {str(agent_id): ledger.summary() for agent_id, ledger in self._agents.items()}
        payload = {
            "quantization_m": self.quantization_m,
            "agents": agents,
        }
        payload["all_agents_ready"] = all(row["ready"] for row in agents.values())
        payload["reset_fingerprint"] = (
            self._fingerprint(payload) if payload["all_agents_ready"] else None
        )
        return payload

    @staticmethod
    def _fingerprint(payload):
        canonical = {
            "quantization_m": payload["quantization_m"],
            "agents": {
                agent_id: {
                    "expected_position": row["expected_position"],
                    "odometry_position_grid": row["odometry_position_grid"],
                    "sensor_pose_position_grid": row["sensor_pose_position_grid"],
                }
                for agent_id, row in payload["agents"].items()
            },
        }
        encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
