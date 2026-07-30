"""Python 3.8-compatible recorder core for the C2 ROS Noetic container.

The owned evaluator validates this artifact after the container exits. This
dependency-free helper exists because ROS Noetic uses Python 3.8 while the
research package requires Python 3.11. Keep it schema-compatible with the
evaluator implementation in ``c2_runtime_observation``.
"""

# ruff: noqa: I001, UP031

from __future__ import annotations

import math
from collections import Counter, defaultdict


SCHEMA_VERSION = "c2-runtime-observation-witness-v1"


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("%s must be numeric" % name)
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("%s must be finite" % name)
    return value


def _point3(values, name):
    if len(values) != 3:
        raise ValueError("%s must be an xyz triple" % name)
    return tuple(
        _finite(value, "%s[%d]" % (name, index)) for index, value in enumerate(values)
    )


def _normalized_quaternion(values):
    if len(values) != 4:
        raise ValueError("sensor orientation must contain four values")
    values = tuple(
        _finite(value, "sensor_orientation_xyzw[%d]" % index)
        for index, value in enumerate(values)
    )
    norm = math.sqrt(sum(value * value for value in values))
    if norm <= 1e-12:
        raise ValueError("sensor orientation must have non-zero norm")
    return tuple(value / norm for value in values)


def _axes(orientation):
    x, y, z, w = orientation
    return (
        (
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + z * w),
            2.0 * (x * z - y * w),
        ),
        (
            2.0 * (x * z + y * w),
            2.0 * (y * z - x * w),
            1.0 - 2.0 * (x * x + y * y),
        ),
    )


class C2EvaluationWindow:
    """Convert ROS wall-clock stamps into evaluator-horizon-relative seconds."""

    def __init__(self):
        self.start_timestamp_seconds = None

    def begin(self, timestamp_seconds):
        timestamp = _finite(timestamp_seconds, "evaluation_window_start_timestamp_seconds")
        if timestamp < 0.0:
            raise ValueError("evaluation_window_start_timestamp_seconds must be non-negative")
        if self.start_timestamp_seconds is not None:
            raise ValueError("evaluation window may begin only once")
        self.start_timestamp_seconds = timestamp

    def relative_timestamp(self, timestamp_seconds):
        timestamp = _finite(timestamp_seconds, "timestamp_seconds")
        if self.start_timestamp_seconds is None or timestamp < self.start_timestamp_seconds:
            return None
        return timestamp - self.start_timestamp_seconds


class C2TargetSearchObservationLedger:
    """Collect callbacks, then match clouds to nearest same-agent pose."""

    def __init__(self, episode_id, agent_ids, max_sync_delta_seconds):
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("episode_id must be non-empty")
        agent_ids = tuple(agent_ids)
        if not agent_ids or any(not isinstance(value, int) or value < 1 for value in agent_ids):
            raise ValueError("agent IDs must be positive integers")
        if len(agent_ids) != len(set(agent_ids)):
            raise ValueError("agent IDs must be unique")
        maximum = _finite(max_sync_delta_seconds, "max_sync_delta_seconds")
        if maximum <= 0.0:
            raise ValueError("max_sync_delta_seconds must be positive")
        self.episode_id = episode_id
        self.agent_ids = tuple(sorted(agent_ids))
        self.max_sync_delta_seconds = maximum
        self.poses = defaultdict(list)
        self.clouds = []
        self.cloud_ordinals = {agent_id: 0 for agent_id in self.agent_ids}
        self.received_sensor_pose_count = 0
        self.received_geometry_cloud_count = 0
        self.rejected_empty_cloud_count = 0
        self.input_errors = []

    def _agent(self, agent_id):
        if agent_id not in self.agent_ids:
            raise ValueError("unknown agent ID")

    def record_sensor_pose(self, agent_id, timestamp_seconds, position, orientation_xyzw):
        self._agent(agent_id)
        timestamp = _finite(timestamp_seconds, "timestamp_seconds")
        if timestamp < 0.0:
            raise ValueError("timestamp_seconds must be non-negative")
        self.poses[agent_id].append(
            (
                timestamp,
                _point3(position, "sensor_position"),
                _normalized_quaternion(orientation_xyzw),
            )
        )
        self.received_sensor_pose_count += 1

    def record_geometry_cloud(
        self,
        agent_id,
        timestamp_seconds,
        stamp_seconds,
        stamp_nanoseconds,
        header_sequence,
        point_count,
    ):
        self._agent(agent_id)
        timestamp = _finite(timestamp_seconds, "timestamp_seconds")
        if timestamp < 0.0:
            raise ValueError("timestamp_seconds must be non-negative")
        if not isinstance(point_count, int) or point_count < 0:
            raise ValueError("point_count must be a non-negative integer")
        if (
            not isinstance(stamp_seconds, int)
            or stamp_seconds < 0
            or not isinstance(stamp_nanoseconds, int)
            or not 0 <= stamp_nanoseconds < 1000000000
            or not isinstance(header_sequence, int)
            or header_sequence < 0
        ):
            raise ValueError("invalid ROS header")
        self.received_geometry_cloud_count += 1
        if point_count == 0:
            self.rejected_empty_cloud_count += 1
            return
        self.cloud_ordinals[agent_id] += 1
        source_id = "c2-cloud-a%d-%d-%d-%d-%d" % (
            agent_id,
            stamp_seconds,
            stamp_nanoseconds,
            header_sequence,
            self.cloud_ordinals[agent_id],
        )
        self.clouds.append((timestamp, agent_id, source_id))

    def record_input_error(self, code):
        if not isinstance(code, str) or not code.strip():
            raise ValueError("input error must be non-empty")
        self.input_errors.append(code)

    def finalize(self):
        rejections = Counter()
        witnesses = []
        seen_source_ids = set()
        poses_by_agent = {
            agent_id: tuple(sorted(rows, key=lambda row: row[0]))
            for agent_id, rows in self.poses.items()
        }
        for timestamp, agent_id, source_id in sorted(
            self.clouds, key=lambda row: (row[0], row[1], row[2])
        ):
            if source_id in seen_source_ids:
                self.input_errors.append("DUPLICATE_SOURCE_OBSERVATION_ID")
                continue
            seen_source_ids.add(source_id)
            poses = poses_by_agent.get(agent_id, ())
            if not poses:
                rejections["POSE_STREAM_MISSING"] += 1
                continue
            pose = min(poses, key=lambda row: (abs(row[0] - timestamp), row[0]))
            if abs(pose[0] - timestamp) > self.max_sync_delta_seconds:
                rejections["POSE_CLOUD_SYNC_EXCEEDED"] += 1
                continue
            forward_axis, up_axis = _axes(pose[2])
            witnesses.append(
                {
                    "source_observation_id": source_id,
                    "episode_id": self.episode_id,
                    "agent_id": "c2-uav-%d" % agent_id,
                    "timestamp_seconds": timestamp,
                    "sensor_position": list(pose[1]),
                    "forward_axis": list(forward_axis),
                    "up_axis": list(up_axis),
                }
            )
        if self.rejected_empty_cloud_count:
            rejections["EMPTY_GEOMETRY_CLOUD"] += self.rejected_empty_cloud_count
        counts = Counter(int(row["agent_id"].replace("c2-uav-", "")) for row in witnesses)
        per_agent = {str(agent_id): counts[agent_id] for agent_id in self.agent_ids}
        status = "PASS"
        if self.input_errors or any(count < 2 for count in per_agent.values()):
            status = "FAIL"
        return {
            "schema_version": SCHEMA_VERSION,
            "episode_id": self.episode_id,
            "expected_agent_ids": list(self.agent_ids),
            "max_sync_delta_seconds": self.max_sync_delta_seconds,
            "received_sensor_pose_count": self.received_sensor_pose_count,
            "received_geometry_cloud_count": self.received_geometry_cloud_count,
            "rejected_empty_cloud_count": self.rejected_empty_cloud_count,
            "rejection_counts": dict(sorted(rejections.items())),
            "input_errors": sorted(set(self.input_errors)),
            "per_agent_witness_counts": per_agent,
            "witnesses": sorted(
                witnesses, key=lambda row: (row["timestamp_seconds"], row["source_observation_id"])
            ),
            "status": status,
            "claim_limit": (
                "Evaluator-private public-sensor witness artifact only. It contains no target "
                "truth and does not by itself establish legal target opportunities or method "
                "performance."
            ),
        }
