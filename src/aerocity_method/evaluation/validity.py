"""Aggregate-only M0-V task and evaluation validity gate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from aerocity_method.contracts.io import finite_number
from aerocity_method.contracts.models import ABI_VERSION


@dataclass(frozen=True, slots=True)
class ValidityThresholds:
    minimum_legal_fraction: float = 0.95
    minimum_reachable_fraction: float = 0.90
    minimum_observable_fraction: float = 0.75
    minimum_independent_units: int = 4
    minimum_bracket_gap: float = 0.05
    minimum_rich_dimensions: int = 2

    def __post_init__(self) -> None:
        for name in (
            "minimum_legal_fraction",
            "minimum_reachable_fraction",
            "minimum_observable_fraction",
            "minimum_bracket_gap",
        ):
            value = finite_number(getattr(self, name), name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("minimum_independent_units", "minimum_rich_dimensions"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class EvaluationValidityEvidence:
    scene_validator_passed: bool
    reset_stable: bool
    asset_closure_passed: bool
    targets_total: int
    legal_targets: int
    reachable_targets: int
    observable_targets: int
    opportunities_total: int
    oracle_feasible_instances: int
    oracle_total_instances: int
    random_score: float
    strong_baseline_score: float
    oracle_score: float
    score_floor: float
    score_ceiling: float
    richness_ranges: tuple[tuple[str, float], ...]
    metric_monotonic: bool
    split_registered: bool
    budget_registered: bool
    privileges_equal: bool
    failure_denominator_complete: bool
    independent_units: int
    unresolved_contradictions: tuple[str, ...] = ()
    schema_version: str = ABI_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != ABI_VERSION:
            raise ValueError("validity evidence schema version mismatch")
        counts = (
            self.targets_total,
            self.legal_targets,
            self.reachable_targets,
            self.observable_targets,
            self.opportunities_total,
            self.oracle_feasible_instances,
            self.oracle_total_instances,
            self.independent_units,
        )
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in counts
        ):
            raise ValueError("validity counts must be non-negative integers")
        if self.targets_total < max(
            self.legal_targets, self.reachable_targets, self.observable_targets
        ):
            raise ValueError("target audit counts cannot exceed targets_total")
        if self.oracle_feasible_instances > self.oracle_total_instances:
            raise ValueError("oracle feasible count cannot exceed oracle total")
        for name in (
            "random_score",
            "strong_baseline_score",
            "oracle_score",
            "score_floor",
            "score_ceiling",
        ):
            object.__setattr__(self, name, finite_number(getattr(self, name), name))
        if self.score_ceiling <= self.score_floor:
            raise ValueError("score ceiling must exceed floor")
        ranges: list[tuple[str, float]] = []
        seen: set[str] = set()
        for name, raw in self.richness_ranges:
            if name in seen or not name:
                raise ValueError("richness dimensions must be unique and non-empty")
            value = finite_number(raw, f"richness.{name}")
            if value < 0.0:
                raise ValueError("richness ranges must be non-negative")
            seen.add(name)
            ranges.append((name, value))
        object.__setattr__(self, "richness_ranges", tuple(sorted(ranges)))

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "scene_validator_passed": self.scene_validator_passed,
            "reset_stable": self.reset_stable,
            "asset_closure_passed": self.asset_closure_passed,
            "target_audit": {
                "targets_total": self.targets_total,
                "legal_targets": self.legal_targets,
                "reachable_targets": self.reachable_targets,
                "observable_targets": self.observable_targets,
                "opportunities_total": self.opportunities_total,
            },
            "oracle_audit": {
                "feasible_instances": self.oracle_feasible_instances,
                "total_instances": self.oracle_total_instances,
            },
            "difficulty_bracket": {
                "random_score": self.random_score,
                "strong_baseline_score": self.strong_baseline_score,
                "oracle_score": self.oracle_score,
                "score_floor": self.score_floor,
                "score_ceiling": self.score_ceiling,
            },
            "richness_ranges": dict(self.richness_ranges),
            "metric_monotonic": self.metric_monotonic,
            "split_registered": self.split_registered,
            "budget_registered": self.budget_registered,
            "privileges_equal": self.privileges_equal,
            "failure_denominator_complete": self.failure_denominator_complete,
            "independent_units": self.independent_units,
            "unresolved_contradictions": self.unresolved_contradictions,
        }


@dataclass(frozen=True, slots=True)
class EvaluationValidityReport:
    status: str
    reasons: tuple[str, ...]
    aggregates: dict[str, Any]

    def __post_init__(self) -> None:
        if self.status not in {"PASS", "VALIDITY_NOT_READY", "ATTRIBUTION_UNRESOLVED"}:
            raise ValueError("invalid validity status")

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "reasons": self.reasons, "aggregates": self.aggregates}


def evaluate_validity(
    evidence: EvaluationValidityEvidence,
    thresholds: ValidityThresholds | None = None,
) -> EvaluationValidityReport:
    if thresholds is None:
        thresholds = ValidityThresholds()
    unresolved = tuple(evidence.unresolved_contradictions)
    if unresolved:
        return EvaluationValidityReport(
            "ATTRIBUTION_UNRESOLVED", unresolved, evidence.to_public_dict()
        )
    reasons: list[str] = []
    if not evidence.scene_validator_passed:
        reasons.append("SCENE_VALIDATOR_FAILED")
    if not evidence.reset_stable:
        reasons.append("RESET_NOT_STABLE")
    if not evidence.asset_closure_passed:
        reasons.append("ASSET_CLOSURE_FAILED")
    if evidence.targets_total <= 0:
        reasons.append("NO_TARGETS")
    else:
        if evidence.legal_targets / evidence.targets_total < thresholds.minimum_legal_fraction:
            reasons.append("LEGAL_TARGET_FRACTION_LOW")
        if (
            evidence.reachable_targets / evidence.targets_total
            < thresholds.minimum_reachable_fraction
        ):
            reasons.append("REACHABLE_TARGET_FRACTION_LOW")
        if (
            evidence.observable_targets / evidence.targets_total
            < thresholds.minimum_observable_fraction
        ):
            reasons.append("OBSERVABLE_TARGET_FRACTION_LOW")
    if evidence.opportunities_total <= 0:
        reasons.append("NO_LEGAL_OBSERVATION_OPPORTUNITIES")
    if evidence.oracle_total_instances <= 0 or evidence.oracle_feasible_instances <= 0:
        reasons.append("NO_FEASIBLE_ORACLE_WITNESS")
    gap = thresholds.minimum_bracket_gap * (evidence.score_ceiling - evidence.score_floor)
    if evidence.strong_baseline_score - evidence.random_score < gap:
        reasons.append("RANDOM_TO_BASELINE_GAP_TOO_SMALL")
    if evidence.oracle_score - evidence.strong_baseline_score < gap:
        reasons.append("BASELINE_TO_ORACLE_GAP_TOO_SMALL")
    rich_dimensions = sum(value > 0.0 for _, value in evidence.richness_ranges)
    if rich_dimensions < thresholds.minimum_rich_dimensions:
        reasons.append("SCENE_RICHNESS_DEGENERATE")
    if not evidence.metric_monotonic:
        reasons.append("METRIC_MONOTONICITY_FAILED")
    if not evidence.split_registered:
        reasons.append("SPLIT_NOT_REGISTERED")
    if not evidence.budget_registered:
        reasons.append("BUDGET_NOT_REGISTERED")
    if not evidence.privileges_equal:
        reasons.append("OBSERVATION_PRIVILEGES_UNFAIR")
    if not evidence.failure_denominator_complete:
        reasons.append("FAILURE_DENOMINATOR_INCOMPLETE")
    if evidence.independent_units < thresholds.minimum_independent_units:
        reasons.append("INDEPENDENT_UNITS_INSUFFICIENT")
    status = "PASS" if not reasons else "VALIDITY_NOT_READY"
    return EvaluationValidityReport(status, tuple(reasons), evidence.to_public_dict())
