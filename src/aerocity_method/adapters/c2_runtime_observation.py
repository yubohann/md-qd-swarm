"""Strict evaluator-side synchronization of public C2 sensor observations.

This module deliberately knows nothing about targets, target assets, policies
or planner internals.  It turns C2's public ``sensor_pose`` and ``cloud``
streams into public observation witnesses only after a bounded timestamp
match.  The resulting detailed artifact is evaluator-private; its aggregate
contains no pose, observation lineage, or target information.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from aerocity_method.contracts.io import finite_number, require_identifier
from aerocity_method.evaluation.target_search import ObservationWitness

C2_RUNTIME_OBSERVATION_SCHEMA_VERSION = "c2-runtime-observation-witness-v1"
Point3 = tuple[float, float, float]
QuaternionXyzw = tuple[float, float, float, float]


def _point3(raw: tuple[float, float, float], name: str) -> Point3:
    if len(raw) != 3:
        raise ValueError(f"{name} must be an xyz triple")
    return tuple(finite_number(value, f"{name}[{index}]") for index, value in enumerate(raw))  # type: ignore[return-value]


def _quaternion_xyzw(raw: tuple[float, float, float, float]) -> QuaternionXyzw:
    if len(raw) != 4:
        raise ValueError("sensor_orientation_xyzw must contain four values")
    values = tuple(
        finite_number(value, f"sensor_orientation_xyzw[{index}]")
        for index, value in enumerate(raw)
    )
    norm = math.sqrt(sum(value * value for value in values))
    if norm <= 1e-12:
        raise ValueError("sensor_orientation_xyzw must have non-zero norm")
    return tuple(value / norm for value in values)  # type: ignore[return-value]


def _sensor_axes(orientation_xyzw: QuaternionXyzw) -> tuple[Point3, Point3]:
    """Return the C2 sensor-frame +X forward and +Z up axes in world frame."""

    x, y, z, w = orientation_xyzw
    forward = (
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y + z * w),
        2.0 * (x * z - y * w),
    )
    up = (
        2.0 * (x * z + y * w),
        2.0 * (y * z - x * w),
        1.0 - 2.0 * (x * x + y * y),
    )
    return forward, up


def _c2_agent_number(agent_id: str) -> int:
    prefix = "c2-uav-"
    if not agent_id.startswith(prefix):
        raise ValueError("runtime observation witness has an invalid C2 agent ID")
    try:
        number = int(agent_id.removeprefix(prefix))
    except ValueError as exc:
        raise ValueError("runtime observation witness has an invalid C2 agent ID") from exc
    if number < 1:
        raise ValueError("runtime observation witness has an invalid C2 agent ID")
    return number


@dataclass(frozen=True, slots=True)
class C2StampedSensorPose:
    agent_id: int
    timestamp_seconds: float
    sensor_position: Point3
    sensor_orientation_xyzw: QuaternionXyzw

    def __post_init__(self) -> None:
        if (
            not isinstance(self.agent_id, int)
            or isinstance(self.agent_id, bool)
            or self.agent_id < 1
        ):
            raise ValueError("agent_id must be a positive integer")
        timestamp = finite_number(self.timestamp_seconds, "timestamp_seconds")
        if timestamp < 0.0:
            raise ValueError("timestamp_seconds must be non-negative")
        object.__setattr__(self, "timestamp_seconds", timestamp)
        object.__setattr__(
            self,
            "sensor_position",
            _point3(self.sensor_position, "sensor_position"),
        )
        object.__setattr__(
            self,
            "sensor_orientation_xyzw",
            _quaternion_xyzw(self.sensor_orientation_xyzw),
        )

    @property
    def forward_axis(self) -> Point3:
        return _sensor_axes(self.sensor_orientation_xyzw)[0]

    @property
    def up_axis(self) -> Point3:
        return _sensor_axes(self.sensor_orientation_xyzw)[1]


@dataclass(frozen=True, slots=True)
class C2CloudObservation:
    source_observation_id: str
    agent_id: int
    timestamp_seconds: float
    point_count: int

    def __post_init__(self) -> None:
        require_identifier(self.source_observation_id, "source_observation_id")
        if (
            not isinstance(self.agent_id, int)
            or isinstance(self.agent_id, bool)
            or self.agent_id < 1
        ):
            raise ValueError("agent_id must be a positive integer")
        timestamp = finite_number(self.timestamp_seconds, "timestamp_seconds")
        if timestamp < 0.0:
            raise ValueError("timestamp_seconds must be non-negative")
        if not isinstance(self.point_count, int) or isinstance(self.point_count, bool):
            raise ValueError("point_count must be an integer")
        if self.point_count < 1:
            raise ValueError("point_count must be positive")
        object.__setattr__(self, "timestamp_seconds", timestamp)


@dataclass(frozen=True, slots=True)
class C2RuntimeObservationArtifact:
    """Detailed evaluator-side output from a single C2 episode recorder."""

    episode_id: str
    expected_agent_ids: tuple[int, ...]
    max_sync_delta_seconds: float
    witnesses: tuple[ObservationWitness, ...] = field(repr=False)
    received_sensor_pose_count: int = 0
    received_geometry_cloud_count: int = 0
    rejected_empty_cloud_count: int = 0
    rejection_counts: tuple[tuple[str, int], ...] = ()
    input_errors: tuple[str, ...] = ()
    schema_version: str = C2_RUNTIME_OBSERVATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != C2_RUNTIME_OBSERVATION_SCHEMA_VERSION:
            raise ValueError("C2 runtime observation schema version mismatch")
        require_identifier(self.episode_id, "episode_id")
        identifiers = tuple(self.expected_agent_ids)
        if not identifiers or any(
            not isinstance(agent_id, int) or isinstance(agent_id, bool) or agent_id < 1
            for agent_id in identifiers
        ):
            raise ValueError("expected_agent_ids must be non-empty positive integers")
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("expected_agent_ids must be unique")
        maximum = finite_number(self.max_sync_delta_seconds, "max_sync_delta_seconds")
        if maximum <= 0.0:
            raise ValueError("max_sync_delta_seconds must be positive")
        witnesses = tuple(self.witnesses)
        source_ids = [row.source_observation_id for row in witnesses]
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("runtime observation witnesses must have unique source IDs")
        if any(
            row.episode_id != self.episode_id or _c2_agent_number(row.agent_id) not in identifiers
            for row in witnesses
        ):
            raise ValueError("runtime observation witness does not belong to the episode agents")
        for name in (
            "received_sensor_pose_count",
            "received_geometry_cloud_count",
            "rejected_empty_cloud_count",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        counts = tuple(sorted(self.rejection_counts))
        if any(not reason or count < 1 for reason, count in counts):
            raise ValueError("rejection_counts must contain non-empty positive pairs")
        object.__setattr__(self, "expected_agent_ids", tuple(sorted(identifiers)))
        object.__setattr__(self, "max_sync_delta_seconds", maximum)
        object.__setattr__(
            self,
            "witnesses",
            tuple(
                sorted(
                    witnesses,
                    key=lambda row: (row.timestamp_seconds, row.source_observation_id),
                )
            ),
        )
        object.__setattr__(self, "rejection_counts", counts)
        object.__setattr__(self, "input_errors", tuple(sorted(set(self.input_errors))))

    @property
    def per_agent_witness_counts(self) -> dict[int, int]:
        counts = Counter(_c2_agent_number(row.agent_id) for row in self.witnesses)
        return {agent_id: counts[agent_id] for agent_id in self.expected_agent_ids}

    @property
    def status(self) -> str:
        if self.input_errors:
            return "FAIL"
        if any(count < 2 for count in self.per_agent_witness_counts.values()):
            return "FAIL"
        return "PASS"

    def to_evaluator_private_dict(self) -> dict[str, Any]:
        """Serialize raw public poses only to the evaluator-controlled artifact."""

        return {
            "schema_version": self.schema_version,
            "episode_id": self.episode_id,
            "expected_agent_ids": list(self.expected_agent_ids),
            "max_sync_delta_seconds": self.max_sync_delta_seconds,
            "received_sensor_pose_count": self.received_sensor_pose_count,
            "received_geometry_cloud_count": self.received_geometry_cloud_count,
            "rejected_empty_cloud_count": self.rejected_empty_cloud_count,
            "rejection_counts": dict(self.rejection_counts),
            "input_errors": list(self.input_errors),
            "per_agent_witness_counts": {
                str(agent_id): count for agent_id, count in self.per_agent_witness_counts.items()
            },
            "witnesses": [
                {
                    "source_observation_id": row.source_observation_id,
                    "episode_id": row.episode_id,
                    "agent_id": row.agent_id,
                    "timestamp_seconds": row.timestamp_seconds,
                    "sensor_position": list(row.sensor_position),
                    "forward_axis": list(row.forward_axis),
                    "up_axis": list(row.up_axis),
                }
                for row in self.witnesses
            ],
            "status": self.status,
            "claim_limit": (
                "Evaluator-private public-sensor witness artifact only. It contains no target "
                "truth and does not by itself establish legal target opportunities or method "
                "performance."
            ),
        }

    def to_evaluator_aggregate(self) -> dict[str, Any]:
        """Return a reportable aggregate without poses or observation lineage."""

        return {
            "schema_version": self.schema_version,
            "episode_id": self.episode_id,
            "expected_agent_count": len(self.expected_agent_ids),
            "max_sync_delta_seconds": self.max_sync_delta_seconds,
            "received_sensor_pose_count": self.received_sensor_pose_count,
            "received_geometry_cloud_count": self.received_geometry_cloud_count,
            "rejected_empty_cloud_count": self.rejected_empty_cloud_count,
            "accepted_witness_count": len(self.witnesses),
            "per_agent_witness_counts": {
                str(agent_id): count for agent_id, count in self.per_agent_witness_counts.items()
            },
            "rejection_counts": dict(self.rejection_counts),
            "input_errors": list(self.input_errors),
            "status": self.status,
            "claim_limit": (
                "Timestamp-synchronized public sensor evidence aggregate only. It exposes no "
                "target truth, pose, source-observation ID or target-search score."
            ),
        }


def artifact_from_evaluator_private_dict(payload: dict[str, Any]) -> C2RuntimeObservationArtifact:
    """Load a recorder artifact without allowing schema drift to become a score.

    This is evaluator-side code.  Callers must keep the source payload in an
    evaluator-private directory because it contains public poses and lineage.
    """

    required = {
        "schema_version",
        "episode_id",
        "expected_agent_ids",
        "max_sync_delta_seconds",
        "received_sensor_pose_count",
        "received_geometry_cloud_count",
        "rejected_empty_cloud_count",
        "rejection_counts",
        "input_errors",
        "per_agent_witness_counts",
        "witnesses",
        "status",
        "claim_limit",
    }
    optional_probe_fields = {
        "case_id",
        "map",
        "renderer",
        "warmup_seconds",
        "observe_seconds",
        "native_planner_triggered",
        "native_trigger_time_monotonic_s",
        "evaluation_timestamp_semantics",
        "evaluation_window_start_timestamp_seconds",
        "public_sweep_summary",
        "evaluator_oracle_summary",
        "public_topics",
        "source_observation_id_scheme",
    }
    if not required.issubset(payload) or set(payload).difference(required | optional_probe_fields):
        raise ValueError("C2 private observation artifact fields mismatch")
    raw_witnesses = payload["witnesses"]
    if not isinstance(raw_witnesses, list):
        raise ValueError("C2 private observation witnesses must be a list")
    witnesses: list[ObservationWitness] = []
    for raw in raw_witnesses:
        if not isinstance(raw, dict) or set(raw) != {
            "source_observation_id",
            "episode_id",
            "agent_id",
            "timestamp_seconds",
            "sensor_position",
            "forward_axis",
            "up_axis",
        }:
            raise ValueError("C2 private observation witness fields mismatch")
        witnesses.append(
            ObservationWitness(
                source_observation_id=str(raw["source_observation_id"]),
                episode_id=str(raw["episode_id"]),
                agent_id=str(raw["agent_id"]),
                timestamp_seconds=float(raw["timestamp_seconds"]),
                sensor_position=tuple(raw["sensor_position"]),
                forward_axis=tuple(raw["forward_axis"]),
                up_axis=tuple(raw["up_axis"]),
            )
        )
    raw_rejections = payload["rejection_counts"]
    if not isinstance(raw_rejections, dict):
        raise ValueError("C2 private observation rejection_counts must be an object")
    raw_errors = payload["input_errors"]
    if not isinstance(raw_errors, list):
        raise ValueError("C2 private observation input_errors must be a list")
    artifact = C2RuntimeObservationArtifact(
        episode_id=str(payload["episode_id"]),
        expected_agent_ids=tuple(payload["expected_agent_ids"]),
        max_sync_delta_seconds=float(payload["max_sync_delta_seconds"]),
        witnesses=tuple(witnesses),
        received_sensor_pose_count=int(payload["received_sensor_pose_count"]),
        received_geometry_cloud_count=int(payload["received_geometry_cloud_count"]),
        rejected_empty_cloud_count=int(payload["rejected_empty_cloud_count"]),
        rejection_counts=tuple((str(key), int(value)) for key, value in raw_rejections.items()),
        input_errors=tuple(str(value) for value in raw_errors),
    )
    if payload["status"] != artifact.status:
        raise ValueError("C2 private observation artifact status mismatch")
    return artifact


class C2RuntimeObservationRecorder:
    """Accumulate C2 samples, then match by timestamp after collection ends.

    Matching after collection, rather than from callback arrival order, ensures
    that a later-arriving pose can be selected when it is temporally closer to
    a cloud.  A cloud outside the frozen tolerance is rejected, not matched to
    the last pose seen by the subscriber.
    """

    def __init__(
        self,
        *,
        episode_id: str,
        agent_ids: tuple[int, ...],
        max_sync_delta_seconds: float,
    ) -> None:
        require_identifier(episode_id, "episode_id")
        if not agent_ids or any(
            not isinstance(agent_id, int) or isinstance(agent_id, bool) or agent_id < 1
            for agent_id in agent_ids
        ):
            raise ValueError("agent_ids must be non-empty positive integers")
        if len(agent_ids) != len(set(agent_ids)):
            raise ValueError("agent_ids must be unique")
        maximum = finite_number(max_sync_delta_seconds, "max_sync_delta_seconds")
        if maximum <= 0.0:
            raise ValueError("max_sync_delta_seconds must be positive")
        self._episode_id = episode_id
        self._agent_ids = tuple(sorted(agent_ids))
        self._max_sync_delta_seconds = maximum
        self._poses: dict[int, list[C2StampedSensorPose]] = defaultdict(list)
        self._clouds: list[C2CloudObservation] = []
        self._cloud_ordinals = {agent_id: 0 for agent_id in self._agent_ids}
        self._received_sensor_pose_count = 0
        self._received_geometry_cloud_count = 0
        self._rejected_empty_cloud_count = 0
        self._input_errors: list[str] = []

    def _check_agent(self, agent_id: int) -> None:
        if agent_id not in self._agent_ids:
            raise ValueError(f"unknown agent_id {agent_id}")

    def record_sensor_pose(
        self,
        *,
        agent_id: int,
        timestamp_seconds: float,
        sensor_position: tuple[float, float, float],
        sensor_orientation_xyzw: tuple[float, float, float, float],
    ) -> None:
        self._check_agent(agent_id)
        pose = C2StampedSensorPose(
            agent_id=agent_id,
            timestamp_seconds=timestamp_seconds,
            sensor_position=sensor_position,
            sensor_orientation_xyzw=sensor_orientation_xyzw,
        )
        self._poses[agent_id].append(pose)
        self._received_sensor_pose_count += 1

    def record_geometry_cloud(
        self,
        *,
        agent_id: int,
        timestamp_seconds: float,
        stamp_seconds: int,
        stamp_nanoseconds: int,
        header_sequence: int,
        point_count: int,
    ) -> None:
        self._check_agent(agent_id)
        if (
            not isinstance(stamp_seconds, int)
            or isinstance(stamp_seconds, bool)
            or stamp_seconds < 0
        ):
            raise ValueError("stamp_seconds must be a non-negative integer")
        if (
            not isinstance(stamp_nanoseconds, int)
            or isinstance(stamp_nanoseconds, bool)
            or not 0 <= stamp_nanoseconds < 1_000_000_000
        ):
            raise ValueError("stamp_nanoseconds must lie in [0, 1e9)")
        if (
            not isinstance(header_sequence, int)
            or isinstance(header_sequence, bool)
            or header_sequence < 0
        ):
            raise ValueError("header_sequence must be a non-negative integer")
        self._received_geometry_cloud_count += 1
        if not isinstance(point_count, int) or isinstance(point_count, bool) or point_count < 0:
            raise ValueError("point_count must be a non-negative integer")
        if point_count == 0:
            self._rejected_empty_cloud_count += 1
            return
        self._cloud_ordinals[agent_id] += 1
        observation = C2CloudObservation(
            source_observation_id=(
                f"c2-cloud-a{agent_id}-{stamp_seconds}-{stamp_nanoseconds}-"
                f"{header_sequence}-{self._cloud_ordinals[agent_id]}"
            ),
            agent_id=agent_id,
            timestamp_seconds=timestamp_seconds,
            point_count=point_count,
        )
        self._clouds.append(observation)

    def record_input_error(self, code: str) -> None:
        require_identifier(code, "input error code")
        self._input_errors.append(code)

    def finalize(self) -> C2RuntimeObservationArtifact:
        """Build witnesses using nearest same-agent poses within the fixed tolerance."""

        rejections: Counter[str] = Counter()
        source_ids: set[str] = set()
        witnesses: list[ObservationWitness] = []
        pose_by_agent = {
            agent_id: tuple(sorted(rows, key=lambda row: row.timestamp_seconds))
            for agent_id, rows in self._poses.items()
        }
        for cloud in sorted(
            self._clouds,
            key=lambda row: (row.timestamp_seconds, row.agent_id, row.source_observation_id),
        ):
            if cloud.source_observation_id in source_ids:
                self._input_errors.append("DUPLICATE_SOURCE_OBSERVATION_ID")
                continue
            source_ids.add(cloud.source_observation_id)
            poses = pose_by_agent.get(cloud.agent_id, ())
            if not poses:
                rejections["POSE_STREAM_MISSING"] += 1
                continue
            pose = min(
                poses,
                key=lambda row: (
                    abs(row.timestamp_seconds - cloud.timestamp_seconds),
                    row.timestamp_seconds,
                ),
            )
            if abs(pose.timestamp_seconds - cloud.timestamp_seconds) > self._max_sync_delta_seconds:
                rejections["POSE_CLOUD_SYNC_EXCEEDED"] += 1
                continue
            witnesses.append(
                ObservationWitness(
                    source_observation_id=cloud.source_observation_id,
                    episode_id=self._episode_id,
                    agent_id=f"c2-uav-{cloud.agent_id}",
                    timestamp_seconds=cloud.timestamp_seconds,
                    sensor_position=pose.sensor_position,
                    forward_axis=pose.forward_axis,
                    up_axis=pose.up_axis,
                )
            )
        if self._rejected_empty_cloud_count:
            rejections["EMPTY_GEOMETRY_CLOUD"] += self._rejected_empty_cloud_count
        return C2RuntimeObservationArtifact(
            episode_id=self._episode_id,
            expected_agent_ids=self._agent_ids,
            max_sync_delta_seconds=self._max_sync_delta_seconds,
            witnesses=tuple(witnesses),
            received_sensor_pose_count=self._received_sensor_pose_count,
            received_geometry_cloud_count=self._received_geometry_cloud_count,
            rejected_empty_cloud_count=self._rejected_empty_cloud_count,
            rejection_counts=tuple(rejections.items()),
            input_errors=tuple(self._input_errors),
        )
