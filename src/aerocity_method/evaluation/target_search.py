"""Evaluator-private 3D target-search and observation-opportunity contracts.

The method must never receive target truth.  This module is evaluator-side only:
it validates private targets and decides whether recorded public observations
satisfy range, FoV, LOS, surface-facing and dwell requirements.  It does not
place targets in HM3D, infer LOS from a point cloud, or control a vehicle.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from aerocity_method.contracts.io import canonical_sha256, finite_number, require_identifier
from aerocity_method.contracts.privacy import walk_public_payload

TARGET_SEARCH_SCHEMA_VERSION = "target-search-evaluator-v1"
Point3 = tuple[float, float, float]
LineOfSightChecker = Callable[[Point3, Point3], bool]
SampleEligibilityChecker = Callable[["PrivateTargetTruth", "ObservationWitness"], tuple[str, ...]]


def _point3(raw: Any, name: str) -> Point3:
    values = tuple(raw)
    if len(values) != 3:
        raise ValueError(f"{name} must contain exactly three coordinates")
    return tuple(finite_number(value, f"{name}[{index}]") for index, value in enumerate(values))  # type: ignore[return-value]


def _subtract(left: Point3, right: Point3) -> Point3:
    return tuple(left[index] - right[index] for index in range(3))  # type: ignore[return-value]


def _dot(left: Point3, right: Point3) -> float:
    return sum(left[index] * right[index] for index in range(3))


def _cross(left: Point3, right: Point3) -> Point3:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _length(vector: Point3) -> float:
    return math.sqrt(_dot(vector, vector))


def _unit(raw: Any, name: str) -> Point3:
    vector = _point3(raw, name)
    length = _length(vector)
    if length <= 1e-12:
        raise ValueError(f"{name} must have non-zero length")
    return tuple(value / length for value in vector)  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class SearchSensorContract:
    """Frozen legality conditions for one geometry-search observation channel."""

    min_range_m: float
    max_range_m: float
    horizontal_fov_degrees: float
    vertical_fov_degrees: float
    min_surface_facing_cosine: float
    dwell_seconds: float
    max_sample_gap_seconds: float
    schema_version: str = TARGET_SEARCH_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != TARGET_SEARCH_SCHEMA_VERSION:
            raise ValueError("target-search sensor schema version mismatch")
        for name in (
            "min_range_m",
            "max_range_m",
            "horizontal_fov_degrees",
            "vertical_fov_degrees",
            "min_surface_facing_cosine",
            "dwell_seconds",
            "max_sample_gap_seconds",
        ):
            object.__setattr__(self, name, finite_number(getattr(self, name), name))
        if self.min_range_m < 0.0 or self.max_range_m <= self.min_range_m:
            raise ValueError("sensor range must satisfy 0 <= min_range_m < max_range_m")
        if not 0.0 < self.horizontal_fov_degrees <= 360.0:
            raise ValueError("horizontal_fov_degrees must be in (0, 360]")
        if not 0.0 < self.vertical_fov_degrees <= 180.0:
            raise ValueError("vertical_fov_degrees must be in (0, 180]")
        if not -1.0 <= self.min_surface_facing_cosine <= 1.0:
            raise ValueError("min_surface_facing_cosine must be in [-1, 1]")
        if self.dwell_seconds <= 0.0:
            raise ValueError("dwell_seconds must be positive")
        if not 0.0 < self.max_sample_gap_seconds <= self.dwell_seconds:
            raise ValueError("max_sample_gap_seconds must be in (0, dwell_seconds]")

    def to_method_contract(self) -> dict[str, float | str]:
        """Expose sensing rules but no target truth to a method process."""

        payload: dict[str, float | str] = {
            "schema_version": self.schema_version,
            "min_range_m": self.min_range_m,
            "max_range_m": self.max_range_m,
            "horizontal_fov_degrees": self.horizontal_fov_degrees,
            "vertical_fov_degrees": self.vertical_fov_degrees,
            "min_surface_facing_cosine": self.min_surface_facing_cosine,
            "dwell_seconds": self.dwell_seconds,
            "max_sample_gap_seconds": self.max_sample_gap_seconds,
        }
        walk_public_payload(payload)
        return payload


@dataclass(frozen=True, slots=True)
class PrivateTargetTruth:
    """Private evaluator record; it deliberately has no public serializer."""

    target_id: str
    episode_id: str
    scene_id: str
    position: Point3 = field(repr=False)
    surface_normal: Point3 = field(repr=False)
    supporting_surface_id: str = field(repr=False)
    target_kind: str = field(repr=False)
    schema_version: str = TARGET_SEARCH_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != TARGET_SEARCH_SCHEMA_VERSION:
            raise ValueError("private target schema version mismatch")
        for name in (
            "target_id",
            "episode_id",
            "scene_id",
            "supporting_surface_id",
            "target_kind",
        ):
            require_identifier(getattr(self, name), name)
        object.__setattr__(self, "position", _point3(self.position, "target position"))
        object.__setattr__(
            self,
            "surface_normal",
            _unit(self.surface_normal, "target surface_normal"),
        )

    def to_evaluator_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "target_id": self.target_id,
            "episode_id": self.episode_id,
            "scene_id": self.scene_id,
            "position": self.position,
            "surface_normal": self.surface_normal,
            "supporting_surface_id": self.supporting_surface_id,
            "target_kind": self.target_kind,
        }


@dataclass(frozen=True, slots=True)
class PrivateSearchTask:
    """One evaluator-owned episode definition with structurally valid targets."""

    task_instance_id: str
    episode_id: str
    scene_id: str
    world_min: Point3 = field(repr=False)
    world_max: Point3 = field(repr=False)
    sensor_contract: SearchSensorContract
    targets: tuple[PrivateTargetTruth, ...] = field(repr=False)
    schema_version: str = TARGET_SEARCH_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != TARGET_SEARCH_SCHEMA_VERSION:
            raise ValueError("private search task schema version mismatch")
        for name in ("task_instance_id", "episode_id", "scene_id"):
            require_identifier(getattr(self, name), name)
        minimum = _point3(self.world_min, "world_min")
        maximum = _point3(self.world_max, "world_max")
        if any(minimum[index] >= maximum[index] for index in range(3)):
            raise ValueError("world bounds must have strictly positive extent")
        object.__setattr__(self, "world_min", minimum)
        object.__setattr__(self, "world_max", maximum)
        targets = tuple(self.targets)
        if not targets:
            raise ValueError("private search task requires at least one target")
        identifiers = [target.target_id for target in targets]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("private target IDs must be unique")
        for target in targets:
            if target.episode_id != self.episode_id or target.scene_id != self.scene_id:
                raise ValueError("private targets must belong to the task episode and scene")
            if any(
                not minimum[index] <= target.position[index] <= maximum[index]
                for index in range(3)
            ):
                raise ValueError("private target position lies outside task world bounds")
        object.__setattr__(self, "targets", tuple(sorted(targets, key=lambda row: row.target_id)))

    def to_method_view(self) -> dict[str, Any]:
        """The only task object permitted to cross into method code."""

        payload = {
            "schema_version": self.schema_version,
            "task_instance_id": self.task_instance_id,
            "episode_id": self.episode_id,
            "scene_id": self.scene_id,
            "task_interface": "geometry-search-3d",
            "observation_contract": self.sensor_contract.to_method_contract(),
        }
        walk_public_payload(payload)
        return payload

    @property
    def evaluator_manifest_hash(self) -> str:
        return canonical_sha256(
            {
                "schema_version": self.schema_version,
                "task_instance_id": self.task_instance_id,
                "episode_id": self.episode_id,
                "scene_id": self.scene_id,
                "world_min": self.world_min,
                "world_max": self.world_max,
                "sensor_contract": self.sensor_contract.to_method_contract(),
                "target_truth": [target.to_evaluator_dict() for target in self.targets],
            }
        )


@dataclass(frozen=True, slots=True)
class ObservationWitness:
    """A public sensor-pose sample later bound to an evaluator-side decision."""

    source_observation_id: str
    episode_id: str
    agent_id: str
    timestamp_seconds: float
    sensor_position: Point3
    forward_axis: Point3
    up_axis: Point3
    schema_version: str = TARGET_SEARCH_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != TARGET_SEARCH_SCHEMA_VERSION:
            raise ValueError("observation witness schema version mismatch")
        for name in ("source_observation_id", "episode_id", "agent_id"):
            require_identifier(getattr(self, name), name)
        timestamp = finite_number(self.timestamp_seconds, "timestamp_seconds")
        if timestamp < 0.0:
            raise ValueError("timestamp_seconds must be non-negative")
        object.__setattr__(self, "timestamp_seconds", timestamp)
        object.__setattr__(
            self, "sensor_position", _point3(self.sensor_position, "sensor_position")
        )
        forward = _unit(self.forward_axis, "forward_axis")
        up = _unit(self.up_axis, "up_axis")
        if abs(_dot(forward, up)) > 1e-6:
            raise ValueError("forward_axis and up_axis must be orthogonal")
        object.__setattr__(self, "forward_axis", forward)
        object.__setattr__(self, "up_axis", up)


@dataclass(frozen=True, slots=True)
class OpportunityWitness:
    """Private proof that one continuous public observation segment is legal."""

    target_id: str
    agent_id: str
    start_seconds: float
    end_seconds: float
    source_observation_ids: tuple[str, ...]
    schema_version: str = TARGET_SEARCH_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != TARGET_SEARCH_SCHEMA_VERSION:
            raise ValueError("opportunity witness schema version mismatch")
        require_identifier(self.target_id, "target_id")
        require_identifier(self.agent_id, "agent_id")
        start = finite_number(self.start_seconds, "start_seconds")
        end = finite_number(self.end_seconds, "end_seconds")
        if start < 0.0 or end < start:
            raise ValueError("opportunity time interval is invalid")
        identifiers = tuple(self.source_observation_ids)
        if len(identifiers) < 2 or len(identifiers) != len(set(identifiers)):
            raise ValueError("opportunity requires at least two unique source observations")
        for identifier in identifiers:
            require_identifier(identifier, "source_observation_id")
        object.__setattr__(self, "start_seconds", start)
        object.__setattr__(self, "end_seconds", end)
        object.__setattr__(self, "source_observation_ids", identifiers)

    @property
    def dwell_seconds(self) -> float:
        return self.end_seconds - self.start_seconds


@dataclass(frozen=True, slots=True)
class OpportunityAudit:
    """Evaluator aggregate; never pass this object to a method process."""

    status: str
    evaluator_manifest_hash: str
    structurally_legal_targets: int
    observable_targets: int
    opportunities: tuple[OpportunityWitness, ...] = field(default_factory=tuple, repr=False)
    rejection_counts: tuple[tuple[str, int], ...] = ()
    input_errors: tuple[str, ...] = ()
    schema_version: str = TARGET_SEARCH_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != TARGET_SEARCH_SCHEMA_VERSION:
            raise ValueError("opportunity audit schema version mismatch")
        if self.status not in {"PASS", "NOT_READY"}:
            raise ValueError("opportunity audit has unsupported status")
        if self.structurally_legal_targets < 0 or self.observable_targets < 0:
            raise ValueError("opportunity audit counts must be non-negative")
        if self.observable_targets > self.structurally_legal_targets:
            raise ValueError("observable targets cannot exceed legal targets")
        counts = tuple(sorted(self.rejection_counts))
        if any(not reason or count < 1 for reason, count in counts):
            raise ValueError("rejection counts must be non-empty positive pairs")
        object.__setattr__(self, "rejection_counts", counts)
        object.__setattr__(self, "input_errors", tuple(sorted(set(self.input_errors))))

    def to_evaluator_aggregate(self) -> dict[str, Any]:
        """Aggregate only: target IDs, positions and source IDs stay private."""

        return {
            "schema_version": self.schema_version,
            "status": self.status,
            "evaluator_manifest_hash": self.evaluator_manifest_hash,
            "structurally_legal_targets": self.structurally_legal_targets,
            "observable_targets": self.observable_targets,
            "opportunities_total": len(self.opportunities),
            "rejection_counts": dict(self.rejection_counts),
            "input_errors": list(self.input_errors),
            "claim_limit": (
                "Evaluator-side geometry audit only. It requires a separately admitted HM3D "
                "target generator and collision/LOS adapter before it can close a benchmark gate."
            ),
        }


@dataclass(frozen=True, slots=True)
class ConfirmedRecallSummary:
    """Evaluator-only target-search score for one fixed-horizon episode.

    A target contributes only from its first legal confirmation onward.  The
    private target identifiers are retained solely so the evaluator can audit
    the calculation; they are deliberately omitted from the public aggregate.
    """

    evaluation_horizon_seconds: float
    evaluator_manifest_hash: str
    valid_target_count: int
    confirmation_times: tuple[tuple[str, float], ...] = field(repr=False)
    late_opportunity_count: int = 0
    schema_version: str = TARGET_SEARCH_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != TARGET_SEARCH_SCHEMA_VERSION:
            raise ValueError("confirmed recall schema version mismatch")
        horizon = finite_number(self.evaluation_horizon_seconds, "evaluation_horizon_seconds")
        if horizon <= 0.0:
            raise ValueError("evaluation_horizon_seconds must be positive")
        if not isinstance(self.valid_target_count, int) or isinstance(
            self.valid_target_count, bool
        ):
            raise ValueError("valid_target_count must be an integer")
        if self.valid_target_count < 1:
            raise ValueError("valid_target_count must be positive")
        if (
            not isinstance(self.late_opportunity_count, int)
            or isinstance(self.late_opportunity_count, bool)
            or self.late_opportunity_count < 0
        ):
            raise ValueError("late_opportunity_count must be a non-negative integer")
        require_identifier(self.evaluator_manifest_hash, "evaluator_manifest_hash")

        confirmations = tuple(
            (
                require_identifier(target_id, "confirmed target_id"),
                finite_number(time_s, "confirmation time"),
            )
            for target_id, time_s in self.confirmation_times
        )
        target_ids = [target_id for target_id, _ in confirmations]
        if len(target_ids) != len(set(target_ids)):
            raise ValueError("each target may be confirmed at most once")
        if len(confirmations) > self.valid_target_count:
            raise ValueError("confirmed targets cannot exceed valid targets")
        if any(time_s < 0.0 or time_s > horizon for _, time_s in confirmations):
            raise ValueError("confirmation time must lie within the evaluation horizon")
        object.__setattr__(self, "evaluation_horizon_seconds", horizon)
        object.__setattr__(self, "confirmation_times", tuple(sorted(confirmations)))

    @property
    def confirmed_target_count(self) -> int:
        return len(self.confirmation_times)

    @property
    def final_confirmed_recall(self) -> float:
        return self.confirmed_target_count / self.valid_target_count

    @property
    def confirmed_recall_auc(self) -> float:
        """Normalized integral of confirmed recall over the fixed time budget."""

        credited_seconds = sum(
            self.evaluation_horizon_seconds - time_s for _, time_s in self.confirmation_times
        )
        return credited_seconds / (self.valid_target_count * self.evaluation_horizon_seconds)

    @property
    def first_confirmation_seconds(self) -> float | None:
        if not self.confirmation_times:
            return None
        return min(time_s for _, time_s in self.confirmation_times)

    @property
    def all_targets_confirmation_seconds(self) -> float | None:
        if self.confirmed_target_count != self.valid_target_count:
            return None
        return max(time_s for _, time_s in self.confirmation_times)

    def to_evaluator_aggregate(self) -> dict[str, Any]:
        """Return reportable task metrics without private target or observation IDs."""

        return {
            "schema_version": self.schema_version,
            "metric": "confirmed-recall-auc",
            "evaluator_manifest_hash": self.evaluator_manifest_hash,
            "evaluation_horizon_seconds": self.evaluation_horizon_seconds,
            "valid_target_count": self.valid_target_count,
            "confirmed_target_count": self.confirmed_target_count,
            "final_confirmed_recall": self.final_confirmed_recall,
            "confirmed_recall_auc": self.confirmed_recall_auc,
            "first_confirmation_seconds": self.first_confirmation_seconds,
            "all_targets_confirmation_seconds": self.all_targets_confirmation_seconds,
            "late_opportunity_count": self.late_opportunity_count,
            "claim_limit": (
                "Evaluator-side geometry-search metric. Every counted confirmation must "
                "come from a separately validated range/FoV/LOS/surface-facing/dwell "
                "opportunity with source-observation lineage."
            ),
        }


def summarize_confirmed_recall(
    task: PrivateSearchTask,
    audit: OpportunityAudit,
    *,
    evaluation_horizon_seconds: float,
) -> ConfirmedRecallSummary:
    """Score first legal target confirmations from one evaluator-side audit.

    An incomplete search is a valid low-scoring episode.  Invalid observation
    lineage is different: it fails closed and must enter the experiment's
    failure denominator rather than quietly becoming a zero-recall episode.
    """

    if audit.evaluator_manifest_hash != task.evaluator_manifest_hash:
        raise ValueError("opportunity audit does not belong to the supplied private task")
    if audit.input_errors:
        raise ValueError("cannot score an opportunity audit with invalid observation lineage")
    horizon = finite_number(evaluation_horizon_seconds, "evaluation_horizon_seconds")
    if horizon <= 0.0:
        raise ValueError("evaluation_horizon_seconds must be positive")

    target_ids = {target.target_id for target in task.targets}
    earliest_confirmation: dict[str, float] = {}
    late_opportunity_count = 0
    for opportunity in audit.opportunities:
        if opportunity.target_id not in target_ids:
            raise ValueError("opportunity references a target outside the private task")
        if opportunity.end_seconds > horizon:
            late_opportunity_count += 1
            continue
        current = earliest_confirmation.get(opportunity.target_id)
        if current is None or opportunity.end_seconds < current:
            earliest_confirmation[opportunity.target_id] = opportunity.end_seconds

    return ConfirmedRecallSummary(
        evaluation_horizon_seconds=horizon,
        evaluator_manifest_hash=task.evaluator_manifest_hash,
        valid_target_count=len(task.targets),
        confirmation_times=tuple(earliest_confirmation.items()),
        late_opportunity_count=late_opportunity_count,
    )


def sample_legality_reasons(
    target: PrivateTargetTruth,
    witness: ObservationWitness,
    contract: SearchSensorContract,
    line_of_sight: LineOfSightChecker,
) -> tuple[str, ...]:
    relative = _subtract(target.position, witness.sensor_position)
    distance = _length(relative)
    reasons: list[str] = []
    if distance <= 1e-12:
        return ("TARGET_AT_SENSOR_ORIGIN",)
    if not contract.min_range_m <= distance <= contract.max_range_m:
        reasons.append("RANGE_VIOLATION")
    direction = tuple(value / distance for value in relative)  # type: ignore[assignment]
    right = _cross(witness.forward_axis, witness.up_axis)
    horizontal_angle = math.degrees(
        math.atan2(_dot(direction, right), _dot(direction, witness.forward_axis))
    )
    forward_horizontal = math.sqrt(
        _dot(direction, right) ** 2 + _dot(direction, witness.forward_axis) ** 2
    )
    vertical_angle = math.degrees(math.atan2(_dot(direction, witness.up_axis), forward_horizontal))
    if (
        abs(horizontal_angle) > contract.horizontal_fov_degrees / 2.0
        or abs(vertical_angle) > contract.vertical_fov_degrees / 2.0
    ):
        reasons.append("FOV_VIOLATION")
    target_to_sensor = tuple(-value for value in direction)
    if _dot(target.surface_normal, target_to_sensor) < contract.min_surface_facing_cosine:
        reasons.append("SURFACE_FACING_VIOLATION")
    try:
        if not bool(line_of_sight(witness.sensor_position, target.position)):
            reasons.append("LOS_BLOCKED")
    except Exception:
        reasons.append("LOS_CHECK_FAILED")
    return tuple(reasons)


def _opportunities_for_target(
    target: PrivateTargetTruth,
    witnesses: Iterable[ObservationWitness],
    contract: SearchSensorContract,
    sample_reasons: SampleEligibilityChecker,
    rejections: Counter[str],
) -> tuple[OpportunityWitness, ...]:
    opportunities: list[OpportunityWitness] = []
    by_agent: dict[str, list[ObservationWitness]] = defaultdict(list)
    for witness in witnesses:
        by_agent[witness.agent_id].append(witness)

    def flush(streak: list[ObservationWitness]) -> None:
        if not streak:
            return
        duration = streak[-1].timestamp_seconds - streak[0].timestamp_seconds
        # Scheduled sensor timestamps are binary floating-point values.  A
        # mathematically exact dwell interval can otherwise compare a few ulps
        # below the frozen contract and reject a legal observation receipt.
        tolerance = max(1.0e-12, contract.dwell_seconds * 1.0e-9)
        if duration + tolerance < contract.dwell_seconds:
            rejections["DWELL_TOO_SHORT"] += 1
            return
        opportunities.append(
            OpportunityWitness(
                target_id=target.target_id,
                agent_id=streak[0].agent_id,
                start_seconds=streak[0].timestamp_seconds,
                end_seconds=streak[-1].timestamp_seconds,
                source_observation_ids=tuple(row.source_observation_id for row in streak),
            )
        )

    for agent_id in sorted(by_agent):
        streak: list[ObservationWitness] = []
        for witness in sorted(
            by_agent[agent_id], key=lambda row: (row.timestamp_seconds, row.source_observation_id)
        ):
            reasons = sample_reasons(target, witness)
            if reasons:
                flush(streak)
                streak = []
                rejections.update(reasons)
                continue
            if (
                streak
                and witness.timestamp_seconds - streak[-1].timestamp_seconds
                > contract.max_sample_gap_seconds
                + max(1.0e-12, contract.max_sample_gap_seconds * 1.0e-9)
            ):
                flush(streak)
                streak = []
                rejections["DWELL_GAP_EXCEEDED"] += 1
            streak.append(witness)
        flush(streak)
    return tuple(opportunities)


def compile_opportunities_with_sample_checker(
    task: PrivateSearchTask,
    witnesses: Iterable[ObservationWitness],
    sample_reasons: SampleEligibilityChecker,
) -> OpportunityAudit:
    """Compile opportunities using an evaluator-owned per-sample legality checker.

    This extension keeps source-observation binding in one place while letting an
    external runtime adapter supply a stronger LOS proof than an approximate
    point-cloud ray march.  The checker remains evaluator-side and receives the
    private target plus the public observation only for this one audit.
    """

    observations = tuple(witnesses)
    input_errors: list[str] = []
    source_ids = [row.source_observation_id for row in observations]
    if len(source_ids) != len(set(source_ids)):
        input_errors.append("DUPLICATE_SOURCE_OBSERVATION_ID")
    if any(row.episode_id != task.episode_id for row in observations):
        input_errors.append("OBSERVATION_EPISODE_MISMATCH")
    if input_errors:
        return OpportunityAudit(
            status="NOT_READY",
            evaluator_manifest_hash=task.evaluator_manifest_hash,
            structurally_legal_targets=len(task.targets),
            observable_targets=0,
            input_errors=tuple(input_errors),
        )

    rejections: Counter[str] = Counter()
    opportunities = tuple(
        opportunity
        for target in task.targets
        for opportunity in _opportunities_for_target(
            target,
            observations,
            task.sensor_contract,
            sample_reasons,
            rejections,
        )
    )
    observable_targets = len({opportunity.target_id for opportunity in opportunities})
    return OpportunityAudit(
        status="PASS" if observable_targets == len(task.targets) else "NOT_READY",
        evaluator_manifest_hash=task.evaluator_manifest_hash,
        structurally_legal_targets=len(task.targets),
        observable_targets=observable_targets,
        opportunities=opportunities,
        rejection_counts=tuple(rejections.items()),
    )


def compile_opportunities(
    task: PrivateSearchTask,
    witnesses: Iterable[ObservationWitness],
    line_of_sight: LineOfSightChecker,
) -> OpportunityAudit:
    """Compile legal opportunity witnesses from public poses and private target truth.

    Any duplicate source ID or cross-episode sample invalidates the complete
    audit.  This is intentionally fail-closed: a partial report cannot be used
    to admit an evaluation task.
    """

    return compile_opportunities_with_sample_checker(
        task,
        witnesses,
        lambda target, witness: sample_legality_reasons(
            target, witness, task.sensor_contract, line_of_sight
        ),
    )
