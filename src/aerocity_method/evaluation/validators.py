"""Method-independent builders for aggregate M0-V evidence."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from aerocity_method.contracts.io import finite_number, require_identifier
from aerocity_method.evaluation.validity import EvaluationValidityEvidence


@dataclass(frozen=True, slots=True)
class SceneValidationProbe:
    scene_id: str
    schema_valid: bool
    asset_references: int
    resolved_assets: int
    collider_count: int
    sensor_count: int
    reset_hash_before: str
    reset_hash_after: str

    def __post_init__(self) -> None:
        require_identifier(self.scene_id, "scene_id")
        if not isinstance(self.schema_valid, bool):
            raise ValueError("schema_valid must be boolean")
        for name in ("asset_references", "resolved_assets", "collider_count", "sensor_count"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.resolved_assets > self.asset_references:
            raise ValueError("resolved_assets cannot exceed asset_references")
        require_identifier(self.reset_hash_before, "reset_hash_before")
        require_identifier(self.reset_hash_after, "reset_hash_after")

    @property
    def asset_closure_passed(self) -> bool:
        return self.asset_references == self.resolved_assets

    @property
    def reset_stable(self) -> bool:
        return bool(self.reset_hash_before) and self.reset_hash_before == self.reset_hash_after


@dataclass(frozen=True, slots=True)
class TargetOpportunityProbe:
    evaluator_target_ref: str
    legal_surface: bool
    reachable: bool
    opportunity_count: int
    invalid_reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        require_identifier(self.evaluator_target_ref, "evaluator_target_ref")
        if not isinstance(self.legal_surface, bool) or not isinstance(self.reachable, bool):
            raise ValueError("target legal_surface and reachable fields must be boolean")
        if not isinstance(self.opportunity_count, int) or self.opportunity_count < 0:
            raise ValueError("opportunity_count must be a non-negative integer")
        reasons = tuple(sorted(set(self.invalid_reasons)))
        for reason in reasons:
            require_identifier(reason, "invalid target reason")
        object.__setattr__(self, "invalid_reasons", reasons)
        if self.reachable and not self.legal_surface:
            raise ValueError("an illegal target cannot be marked reachable")
        if self.opportunity_count > 0 and (not self.legal_surface or not self.reachable):
            raise ValueError("observation opportunities require a legal reachable target")
        if self.invalid_reasons and self.legal_surface:
            raise ValueError("a legal target cannot carry invalid reasons")

    @property
    def observable(self) -> bool:
        return self.opportunity_count > 0


@dataclass(frozen=True, slots=True)
class MetricScenario:
    confirmed: float
    violations: float
    elapsed: float
    score: float

    def __post_init__(self) -> None:
        for name in ("confirmed", "violations", "elapsed", "score"):
            object.__setattr__(self, name, finite_number(getattr(self, name), name))


def metric_is_monotonic(scenarios: Sequence[MetricScenario]) -> bool:
    rows = tuple(scenarios)
    if len(rows) < 2:
        raise ValueError("metric monotonicity requires at least two scenarios")
    for left in rows:
        for right in rows:
            dominates = (
                left.confirmed >= right.confirmed
                and left.violations <= right.violations
                and left.elapsed <= right.elapsed
                and (
                    left.confirmed > right.confirmed
                    or left.violations < right.violations
                    or left.elapsed < right.elapsed
                )
            )
            if dominates and left.score < right.score:
                return False
    return True


def build_validity_evidence(
    scenes: Sequence[SceneValidationProbe],
    targets: Sequence[TargetOpportunityProbe],
    *,
    oracle_feasible_instances: int,
    oracle_total_instances: int,
    random_score: float,
    strong_baseline_score: float,
    oracle_score: float,
    score_floor: float,
    score_ceiling: float,
    richness_ranges: Sequence[tuple[str, float]],
    metric_scenarios: Sequence[MetricScenario],
    split_registered: bool,
    budget_registered: bool,
    privileges_equal: bool,
    failure_denominator_complete: bool,
    independent_units: int,
) -> EvaluationValidityEvidence:
    scene_rows = tuple(scenes)
    target_rows = tuple(targets)
    if not scene_rows or not target_rows:
        raise ValueError("validity evidence requires scenes and targets")
    return EvaluationValidityEvidence(
        scene_validator_passed=all(
            scene.schema_valid and scene.collider_count > 0 and scene.sensor_count > 0
            for scene in scene_rows
        ),
        reset_stable=all(scene.reset_stable for scene in scene_rows),
        asset_closure_passed=all(scene.asset_closure_passed for scene in scene_rows),
        targets_total=len(target_rows),
        legal_targets=sum(target.legal_surface for target in target_rows),
        reachable_targets=sum(target.reachable for target in target_rows),
        observable_targets=sum(target.observable for target in target_rows),
        opportunities_total=sum(target.opportunity_count for target in target_rows),
        oracle_feasible_instances=oracle_feasible_instances,
        oracle_total_instances=oracle_total_instances,
        random_score=random_score,
        strong_baseline_score=strong_baseline_score,
        oracle_score=oracle_score,
        score_floor=score_floor,
        score_ceiling=score_ceiling,
        richness_ranges=tuple(richness_ranges),
        metric_monotonic=metric_is_monotonic(metric_scenarios),
        split_registered=split_registered,
        budget_registered=budget_registered,
        privileges_equal=privileges_equal,
        failure_denominator_complete=failure_denominator_complete,
        independent_units=independent_units,
    )
