"""Safety accounting utilities shared by paper-facing adapters."""

from __future__ import annotations

import math
from typing import Any

from .adapter_contract import SafetyReport


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(out) or math.isinf(out):
        return default
    return out


def safety_report_from_record(record: dict[str, Any]) -> SafetyReport:
    """Build a SafetyReport from a realized S4 archive record.

    The current S4 low-level safety layer is not a true action-level CBF.  We
    still expose a certify/filter-compatible report by converting hard gate
    margins into correction/fallback accounting:

    * positive margins mean the final hard gate passed;
    * negative margins become soft violation magnitudes;
    * correction_norm_mean is a proxy based on realized hard-gate violation;
    * fallback_used is true when any hard gate was violated.
    """

    constraint = record.get("constraint_report") or {}
    feasible = bool(record.get("feasible"))
    min_sep = _as_float(
        constraint.get("min_pairwise_distance_3d_m"),
        _as_float(constraint.get("min_pairwise_distance_xy_m"), 0.0),
    )
    max_xy = _as_float(constraint.get("max_xy_error_m"), 0.0)
    max_z = _as_float(constraint.get("max_z_error_m"), 0.0)
    min_sep_gate = _as_float(constraint.get("min_separation_feasible_m"), 0.32)
    max_xy_gate = _as_float(constraint.get("max_xy_error_feasible_m"), 1.25)
    max_z_gate = _as_float(constraint.get("max_z_error_feasible_m"), 1.05)
    margins = {
        "min_separation_margin_m": min_sep - min_sep_gate,
        "max_xy_error_margin_m": max_xy_gate - max_xy,
        "max_z_error_margin_m": max_z_gate - max_z,
    }
    violations = {key: max(0.0, -float(value)) for key, value in margins.items()}
    violation_sum = sum(violations.values())
    hard_gate_pass = feasible and violation_sum <= 1.0e-9
    return SafetyReport(
        feasible=hard_gate_pass,
        min_separation_m=min_sep,
        max_xy_error_m=max_xy,
        max_z_error_m=max_z,
        correction_norm_mean=violation_sum,
        correction_norm_max=max(violations.values()) if violations else 0.0,
        fallback_used=violation_sum > 1.0e-9,
        hard_gate_pass=hard_gate_pass,
        details={
            **constraint,
            "safety_margins": margins,
            "soft_violations": violations,
            "soft_violation_sum": violation_sum,
            "accounting_schema": "md_qd_swarm_safety_accounting_v1",
        },
    )


def archive_quality_with_safety_penalty(
    *,
    base_quality: float,
    safety: SafetyReport,
    repeated_eval_count: int = 1,
    lambda_correction: float = 0.05,
    lambda_uncertainty: float = 0.05,
) -> float:
    """Quality used by realized archive replacement."""

    uncertainty_penalty = 0.0 if int(repeated_eval_count) > 1 else 1.0
    return (
        float(base_quality)
        - float(lambda_correction) * float(safety.correction_norm_mean)
        - float(lambda_uncertainty) * float(uncertainty_penalty)
    )

