"""Priority-ordered G0 decision engine."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from aerocity_method.evaluation.history_gate import HistoryGateReport
from aerocity_method.evaluation.validity import EvaluationValidityReport

G0_STATUSES = frozenset(
    {"GO_TO_M1", "VALIDITY_NOT_READY", "ATTRIBUTION_UNRESOLVED", "PAUSE_CURRENT_RUN"}
)


@dataclass(frozen=True, slots=True)
class G0Evidence:
    history: HistoryGateReport
    validity: EvaluationValidityReport
    artifact_complete: bool
    correctness_errors: int
    provenance_errors: int
    leakage_errors: int
    illegal_probability_mass: float
    feasible_cells: int
    duplicate_ratio: float
    rl_interface_ready: bool
    rl_dependency_ready: bool
    signal_metric: str
    signal_direction: str
    baseline_signal: float
    method_signal: float
    signal_tolerance: float
    compute_within_budget: bool
    memory_within_budget: bool
    novelty_search_complete: bool
    unresolved_factors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "artifact_complete",
            "rl_interface_ready",
            "rl_dependency_ready",
            "compute_within_budget",
            "memory_within_budget",
            "novelty_search_complete",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean")
        for name in ("correctness_errors", "provenance_errors", "leakage_errors", "feasible_cells"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in (
            "illegal_probability_mass",
            "duplicate_ratio",
            "baseline_signal",
            "method_signal",
            "signal_tolerance",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.illegal_probability_mass < 0.0 or not 0.0 <= self.duplicate_ratio <= 1.0:
            raise ValueError("invalid probability or duplicate metric")
        if self.signal_tolerance < 0.0:
            raise ValueError("signal_tolerance must be non-negative")
        if self.signal_direction not in {"lower", "higher"}:
            raise ValueError("signal_direction must be lower or higher")
        if not self.signal_metric:
            raise ValueError("signal_metric must be named")


@dataclass(frozen=True, slots=True)
class G0Report:
    status: str
    reasons: tuple[str, ...]
    summary: dict[str, Any]

    def __post_init__(self) -> None:
        if self.status not in G0_STATUSES:
            raise ValueError("invalid G0 status")

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "reasons": self.reasons, "summary": self.summary}


def evaluate_g0(evidence: G0Evidence) -> G0Report:
    summary = {
        "history_status": evidence.history.status,
        "validity_status": evidence.validity.status,
        "correctness_errors": evidence.correctness_errors,
        "provenance_errors": evidence.provenance_errors,
        "leakage_errors": evidence.leakage_errors,
        "illegal_probability_mass": evidence.illegal_probability_mass,
        "feasible_cells": evidence.feasible_cells,
        "duplicate_ratio": evidence.duplicate_ratio,
        "signal_metric": evidence.signal_metric,
        "baseline_signal": evidence.baseline_signal,
        "method_signal": evidence.method_signal,
        "signal_direction": evidence.signal_direction,
        "signal_tolerance": evidence.signal_tolerance,
    }
    hard_reasons: list[str] = []
    if evidence.history.status in {"OPEN", "FAIL"}:
        hard_reasons.append(f"HISTORY_GATE_{evidence.history.status}")
    if not evidence.artifact_complete:
        hard_reasons.append("ARTIFACT_INCOMPLETE")
    if evidence.correctness_errors:
        hard_reasons.append("CORRECTNESS_ERRORS")
    if evidence.provenance_errors:
        hard_reasons.append("PROVENANCE_ERRORS")
    if evidence.leakage_errors:
        hard_reasons.append("LEAKAGE_ERRORS")
    if evidence.illegal_probability_mass > 1e-9:
        hard_reasons.append("ILLEGAL_ACTION_PROBABILITY")
    if hard_reasons:
        return G0Report("PAUSE_CURRENT_RUN", tuple(hard_reasons), summary)
    if evidence.validity.status == "VALIDITY_NOT_READY":
        return G0Report("VALIDITY_NOT_READY", evidence.validity.reasons, summary)
    if evidence.validity.status == "ATTRIBUTION_UNRESOLVED" or evidence.unresolved_factors:
        reasons = evidence.validity.reasons + tuple(evidence.unresolved_factors)
        return G0Report("ATTRIBUTION_UNRESOLVED", reasons, summary)
    readiness_reasons: list[str] = []
    if evidence.feasible_cells < 2:
        readiness_reasons.append("INSUFFICIENT_FEASIBLE_CELLS")
    if evidence.duplicate_ratio > 0.0:
        readiness_reasons.append("DUPLICATE_ARCHIVE_BEHAVIOR")
    if not evidence.rl_interface_ready:
        readiness_reasons.append("RL_INTERFACE_NOT_READY")
    if not evidence.rl_dependency_ready:
        readiness_reasons.append("RL_DEPENDENCY_UNAVAILABLE")
    if not evidence.compute_within_budget:
        readiness_reasons.append("COMPUTE_BUDGET_EXCEEDED")
    if not evidence.memory_within_budget:
        readiness_reasons.append("MEMORY_BUDGET_EXCEEDED")
    if not evidence.novelty_search_complete:
        readiness_reasons.append("NOVELTY_SEARCH_INCOMPLETE")
    signal_ok = (
        evidence.method_signal <= evidence.baseline_signal + evidence.signal_tolerance
        if evidence.signal_direction == "lower"
        else evidence.method_signal >= evidence.baseline_signal - evidence.signal_tolerance
    )
    if not signal_ok:
        readiness_reasons.append("PRE_REGISTERED_SIGNAL_NOT_NONINFERIOR")
    if readiness_reasons:
        return G0Report("ATTRIBUTION_UNRESOLVED", tuple(readiness_reasons), summary)
    return G0Report("GO_TO_M1", ("ALL_M0_G0_GATES_PASSED",), summary)
