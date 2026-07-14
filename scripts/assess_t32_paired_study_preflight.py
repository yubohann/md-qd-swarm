"""Fail-closed paired-study power and precision preflight for T32 studies.

This tool is deliberately a planning artifact, not a result auditor.  It uses
explicit train-side pilot paired deltas to estimate conditional precision and
power for registered C2b/validation block counts.  A missing pilot may be
declared, but it cannot produce an effect estimate or authorize promotion.

The statistical unit is one paired base-block.  Callers must aggregate any
within-block action/decision outcomes before supplying ``paired_deltas``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
INPUT_SCHEMA = "md_qd_swarm_t32_paired_study_preflight_input_v1"
REPORT_SCHEMA = "md_qd_swarm_t32_paired_study_preflight_report_v1"
MISSING_PILOT_STATUSES = {"declared_missing", "declared_null"}


def _reject_nonfinite(value: str) -> None:
    raise ValueError(f"non-finite JSON number is forbidden: {value}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key is forbidden: {key!r}")
        result[key] = value
    return result


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        value = json.load(
            handle,
            parse_constant=_reject_nonfinite,
            object_pairs_hook=_reject_duplicate_keys,
        )
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 and parsed == value else None


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    location = (len(ordered) - 1) * quantile
    lower, upper = math.floor(location), math.ceil(location)
    if lower == upper:
        return ordered[lower]
    fraction = location - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def sample_stdev(values: list[float]) -> float | None:
    return statistics.stdev(values) if len(values) >= 2 else None


def bootstrap_mean_ci(
    values: list[float], *, confidence_level: float, samples: int, seed: int
) -> tuple[float | None, float | None]:
    if not values or samples <= 0:
        return None, None
    rng = random.Random(seed)
    means = [statistics.fmean(rng.choice(values) for _ in values) for _ in range(samples)]
    alpha = (1.0 - confidence_level) / 2.0
    return percentile(means, alpha), percentile(means, 1.0 - alpha)


def as_text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def validation_errors(payload: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    """Validate the minimal preregistration needed for effect planning."""

    errors: list[str] = []
    normalized: dict[str, Any] = {
        "estimand": {},
        "multiplicity": {},
        "precision": {},
        "pilot": {},
        "planned_block_counts": {},
    }
    if payload.get("schema") != INPUT_SCHEMA:
        errors.append(f"schema must be {INPUT_SCHEMA}")
    if not as_text(payload.get("study_id")):
        errors.append("study_id is required")
    if not as_text(payload.get("evidence_scope")):
        errors.append("evidence_scope is required")

    estimand = payload.get("estimand")
    if not isinstance(estimand, dict):
        errors.append("estimand object is required")
    else:
        normalized["estimand"] = estimand
        for field in ("id", "unit", "analysis_unit", "direction"):
            if not as_text(estimand.get(field)):
                errors.append(f"estimand.{field} is required")
        if as_text(estimand.get("analysis_unit")) != "paired_base_block":
            errors.append("estimand.analysis_unit must be paired_base_block")
        if as_text(estimand.get("direction")) != "greater":
            errors.append("estimand.direction must be greater for this one-sided preflight")
        for field in ("null_value", "minimum_practical_effect", "promotion_ci_lower_bound"):
            if finite_float(estimand.get(field)) is None:
                errors.append(f"estimand.{field} must be a finite number")
        null_value = finite_float(estimand.get("null_value"))
        practical_effect = finite_float(estimand.get("minimum_practical_effect"))
        if null_value is not None and practical_effect is not None and practical_effect <= null_value:
            errors.append("estimand.minimum_practical_effect must be greater than estimand.null_value")

    multiplicity = payload.get("multiplicity")
    if not isinstance(multiplicity, dict):
        errors.append("multiplicity object is required")
    else:
        normalized["multiplicity"] = multiplicity
        for field in ("family_id", "family_scope"):
            if not as_text(multiplicity.get(field)):
                errors.append(f"multiplicity.{field} is required")
        count = positive_int(multiplicity.get("planned_primary_hypothesis_count"))
        if count is None:
            errors.append("multiplicity.planned_primary_hypothesis_count must be a positive integer")
        if as_text(multiplicity.get("adjustment")).lower() != "holm":
            errors.append("multiplicity.adjustment must be holm")
        alpha = finite_float(multiplicity.get("alpha"))
        if alpha is None or not 0.0 < alpha < 1.0:
            errors.append("multiplicity.alpha must be in (0, 1)")

    precision = payload.get("precision")
    if not isinstance(precision, dict):
        errors.append("precision object is required")
    else:
        normalized["precision"] = precision
        confidence = finite_float(precision.get("confidence_level"))
        target_power = finite_float(precision.get("target_power"))
        half_width = finite_float(precision.get("target_ci_half_width"))
        bootstrap_samples = positive_int(precision.get("bootstrap_samples"))
        simulation_draws = positive_int(precision.get("simulation_draws"))
        random_seed = positive_int(precision.get("random_seed"))
        if confidence is None or not 0.0 < confidence < 1.0:
            errors.append("precision.confidence_level must be in (0, 1)")
        if target_power is None or not 0.0 < target_power < 1.0:
            errors.append("precision.target_power must be in (0, 1)")
        if half_width is None or half_width <= 0.0:
            errors.append("precision.target_ci_half_width must be positive")
        if bootstrap_samples is None or bootstrap_samples < 1000:
            errors.append("precision.bootstrap_samples must be an integer >= 1000")
        if simulation_draws is None or simulation_draws < 1000:
            errors.append("precision.simulation_draws must be an integer >= 1000")
        if random_seed is None:
            errors.append("precision.random_seed must be a positive integer")

    planned_counts = payload.get("planned_block_counts")
    if not isinstance(planned_counts, dict) or not planned_counts:
        errors.append("planned_block_counts must be a non-empty object")
    else:
        normalized_counts: dict[str, int] = {}
        for name, value in planned_counts.items():
            count = positive_int(value)
            if not as_text(name) or count is None:
                errors.append(f"planned_block_counts.{name} must be a positive integer")
            else:
                normalized_counts[str(name)] = count
        normalized["planned_block_counts"] = normalized_counts
    promotion_plan_id = as_text(payload.get("promotion_plan_id"))
    if not promotion_plan_id:
        errors.append("promotion_plan_id is required")
    elif promotion_plan_id not in normalized["planned_block_counts"]:
        errors.append("promotion_plan_id must name an entry in planned_block_counts")

    pilot = payload.get("pilot")
    if not isinstance(pilot, dict):
        errors.append("pilot object is required")
    else:
        normalized["pilot"] = pilot
        status = as_text(pilot.get("status"))
        if status not in {"available", *MISSING_PILOT_STATUSES}:
            errors.append("pilot.status must be available, declared_missing, or declared_null")
        if status == "available":
            if not as_text(pilot.get("source_id")):
                errors.append("pilot.source_id is required when pilot.status is available")
            source_scope = as_text(pilot.get("source_scope"))
            if not source_scope:
                errors.append("pilot.source_scope is required when pilot.status is available")
            elif any(token in source_scope.lower() for token in ("validation64", "blind128", "blind64")):
                errors.append("pilot.source_scope must not use validation64 or blind128")
            deltas = pilot.get("paired_deltas")
            if not isinstance(deltas, list) or len(deltas) < 2:
                errors.append("pilot.paired_deltas must contain at least two paired base-block deltas")
            elif any(finite_float(value) is None for value in deltas):
                errors.append("pilot.paired_deltas must contain only finite numbers")
        elif status in MISSING_PILOT_STATUSES:
            if not as_text(pilot.get("missing_reason")):
                errors.append("pilot.missing_reason is required for declared missing/null pilot")
            if pilot.get("paired_deltas") not in (None, []):
                errors.append("declared missing/null pilot must not include paired_deltas")
    return errors, normalized


def estimate_for_count(
    values: list[float],
    *,
    count: int,
    null_value: float,
    practical_effect: float,
    promotion_bound: float,
    adjusted_alpha: float,
    confidence_level: float,
    target_power: float,
    target_half_width: float,
    simulation_draws: int,
    seed: int,
) -> dict[str, Any]:
    mean_delta = statistics.fmean(values)
    sd_delta = sample_stdev(values)
    if sd_delta is None or sd_delta <= 0.0:
        return {
            "paired_base_block_count": count,
            "recommendation": "blocked_zero_or_missing_pilot_variance",
            "power": None,
            "precision": None,
        }
    normal = NormalDist()
    conservative_z = normal.inv_cdf(1.0 - adjusted_alpha)
    nominal_z = normal.inv_cdf((1.0 + confidence_level) / 2.0)
    standard_error = sd_delta / math.sqrt(count)
    normal_power_vs_null = 1.0 - normal.cdf(conservative_z - (mean_delta - null_value) / standard_error)
    normal_power_clear_lcb = 1.0 - normal.cdf(
        conservative_z - (mean_delta - promotion_bound) / standard_error
    )
    normal_power_meet_practical = 1.0 - normal.cdf(
        (practical_effect - mean_delta) / standard_error
    )
    nominal_half_width = nominal_z * standard_error
    conservative_half_width = conservative_z * standard_error

    # Empirical plug-in simulation preserves the observed pilot distribution,
    # while making its limited and conditional nature explicit in the report.
    rng = random.Random(seed + count * 1009)
    lcb_passes = 0
    practical_passes = 0
    combined_passes = 0
    half_widths: list[float] = []
    for _ in range(simulation_draws):
        draw = [rng.choice(values) for _ in range(count)]
        draw_mean = statistics.fmean(draw)
        draw_sd = sample_stdev(draw)
        if draw_sd is None or draw_sd <= 0.0:
            # A zero-variance future draw cannot establish a valid
            # within-draw standard-error bound. Treating it as width zero
            # would create artificial small-n promotion power.
            draw_half_width = None
            lcb_pass = False
        else:
            draw_half_width = conservative_z * draw_sd / math.sqrt(count)
            lcb_pass = draw_mean - draw_half_width >= promotion_bound
        practical_pass = draw_mean >= practical_effect
        lcb_passes += int(lcb_pass)
        practical_passes += int(practical_pass)
        combined_passes += int(lcb_pass and practical_pass)
        if draw_half_width is not None:
            half_widths.append(draw_half_width)
    empirical_power = combined_passes / simulation_draws
    needed_for_power = math.ceil(
        ((conservative_z + normal.inv_cdf(target_power)) * sd_delta / (mean_delta - promotion_bound)) ** 2
    ) if mean_delta > promotion_bound else None
    needed_for_practical_effect = math.ceil(
        (normal.inv_cdf(target_power) * sd_delta / (mean_delta - practical_effect)) ** 2
    ) if mean_delta > practical_effect else None
    needed_for_precision = math.ceil((conservative_z * sd_delta / target_half_width) ** 2)
    meets_power = empirical_power >= target_power
    meets_precision = conservative_half_width <= target_half_width
    return {
        "paired_base_block_count": count,
        "normal_approximation": {
            "conservative_holm_marginal_alpha": adjusted_alpha,
            "one_sided_critical_z": conservative_z,
            "power_reject_null": normal_power_vs_null,
            "power_clear_promotion_lcb": normal_power_clear_lcb,
            "probability_meet_practical_effect": normal_power_meet_practical,
        },
        "empirical_pilot_resampling": {
            "simulation_draws": simulation_draws,
            "probability_clear_promotion_lcb": lcb_passes / simulation_draws,
            "probability_meet_practical_effect": practical_passes / simulation_draws,
            "probability_meet_both": empirical_power,
            "median_conservative_ci_half_width": percentile(half_widths, 0.5),
            "p90_conservative_ci_half_width": percentile(half_widths, 0.9),
        },
        "precision": {
            "conditional_standard_error": standard_error,
            "nominal_ci_half_width": nominal_half_width,
            "holm_conservative_ci_half_width": conservative_half_width,
            "target_ci_half_width": target_half_width,
            "meets_target": meets_precision,
        },
        "conditional_recommendation": {
            "meets_target_power": meets_power,
            "meets_target_precision": meets_precision,
            "minimum_blocks_for_normal_lcb_power": needed_for_power,
            "minimum_blocks_for_practical_effect_probability": needed_for_practical_effect,
            "minimum_blocks_for_conservative_precision": needed_for_precision,
            "status": "adequate_by_pilot_plug_in" if meets_power and meets_precision else "increase_or_reconsider_before_promotion",
        },
    }


def build_report(payload: dict[str, Any], *, input_path: Path) -> dict[str, Any]:
    errors, normalized = validation_errors(payload)
    pilot = normalized["pilot"] if isinstance(normalized.get("pilot"), dict) else {}
    pilot_status = as_text(pilot.get("status"))
    input_complete = not errors
    pilot_available = input_complete and pilot_status == "available"
    block_reasons = list(errors)
    if input_complete and pilot_status in MISSING_PILOT_STATUSES:
        block_reasons.append("pilot is explicitly declared missing/null; effect size, precision, and power are unavailable")

    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "tool": str(Path(__file__).resolve()),
        "tool_sha256": sha256(Path(__file__).resolve()),
        "input": str(input_path.resolve()),
        "input_sha256": sha256(input_path),
        "study_id": payload.get("study_id"),
        "evidence_scope": payload.get("evidence_scope"),
        "statistical_unit": "paired_base_block",
        "validation_errors": errors,
        "estimand": normalized["estimand"],
        "multiplicity": normalized["multiplicity"],
        "precision_specification": normalized["precision"],
        "pilot": {
            "status": pilot_status or None,
            "source_id": pilot.get("source_id"),
            "source_scope": pilot.get("source_scope"),
            "missing_reason": pilot.get("missing_reason"),
            "paired_delta_count": len(pilot.get("paired_deltas") or []) if isinstance(pilot.get("paired_deltas"), list) else 0,
        },
        "planned_block_counts": normalized["planned_block_counts"],
        "promotion_plan_id": payload.get("promotion_plan_id"),
        "recommendations": {},
        "planning_method": {
            "pilot_ci": "percentile bootstrap of the pilot mean at the registered nominal confidence level",
            "multiplicity": "Holm family planning uses alpha / m as a conservative marginal bound; it is not an outcome-level Holm test.",
            "power": "normal approximation plus empirical pilot-resampling plug-in simulation; both are conditional on the pilot distribution.",
            "precision": "half widths are planning estimates for paired base-block means, not guarantees.",
        },
        "promotion_preflight": {
            "inputs_complete": input_complete,
            "pilot_available": pilot_available,
            "blocked": bool(block_reasons),
            "block_reasons": block_reasons,
            "preflight_status": "blocked" if block_reasons else "pending_estimation",
            "promotion_authorized": False,
            "authorization_boundary": "This planning artifact never authorizes C2b, C3, validation64, blind128, training, or a paper claim. A later outcome gate must independently pass.",
        },
        "formal_qd_score_allowed": False,
        "paper_main_table_permission": False,
    }
    if not pilot_available:
        report["gate_status"] = "blocked_paired_study_preflight"
        return report

    values = [float(value) for value in list(pilot["paired_deltas"])]
    sd_delta = sample_stdev(values)
    if sd_delta is None or sd_delta <= 0.0:
        report["validation_errors"].append("pilot paired deltas have zero variance; variance-based power/precision is not identifiable")
        report["promotion_preflight"]["blocked"] = True
        report["promotion_preflight"]["block_reasons"].append(
            "pilot paired deltas have zero variance; variance-based power/precision is not identifiable"
        )
        report["promotion_preflight"]["preflight_status"] = "blocked"
        report["gate_status"] = "blocked_paired_study_preflight"
        return report

    estimand = normalized["estimand"]
    multiplicity = normalized["multiplicity"]
    precision = normalized["precision"]
    hypothesis_count = int(multiplicity["planned_primary_hypothesis_count"])
    adjusted_alpha = float(multiplicity["alpha"]) / hypothesis_count
    boot_low, boot_high = bootstrap_mean_ci(
        values,
        confidence_level=float(precision["confidence_level"]),
        samples=int(precision["bootstrap_samples"]),
        seed=int(precision["random_seed"]),
    )
    report["pilot_effect_estimate"] = {
        "mean_paired_delta": statistics.fmean(values),
        "median_paired_delta": statistics.median(values),
        "sample_standard_deviation": sd_delta,
        "cohen_dz_vs_null": (statistics.fmean(values) - float(estimand["null_value"])) / sd_delta,
        "nominal_bootstrap_mean_ci": {
            "confidence_level": float(precision["confidence_level"]),
            "samples": int(precision["bootstrap_samples"]),
            "lower": boot_low,
            "upper": boot_high,
        },
        "caveat": "Pilot-derived quantities are conditional planning estimates, not confirmatory evidence and not an authorization to inspect held-out outcomes.",
    }
    for plan_id, count in normalized["planned_block_counts"].items():
        report["recommendations"][plan_id] = estimate_for_count(
            values,
            count=count,
            null_value=float(estimand["null_value"]),
            practical_effect=float(estimand["minimum_practical_effect"]),
            promotion_bound=float(estimand["promotion_ci_lower_bound"]),
            adjusted_alpha=adjusted_alpha,
            confidence_level=float(precision["confidence_level"]),
            target_power=float(precision["target_power"]),
            target_half_width=float(precision["target_ci_half_width"]),
            simulation_draws=int(precision["simulation_draws"]),
            seed=int(precision["random_seed"]),
        )
    promotion = report["recommendations"].get(str(payload.get("promotion_plan_id")))
    if not isinstance(promotion, dict):
        report["promotion_preflight"]["blocked"] = True
        report["promotion_preflight"]["block_reasons"].append("promotion plan could not be estimated")
        report["promotion_preflight"]["preflight_status"] = "blocked"
        report["gate_status"] = "blocked_paired_study_preflight"
        return report
    recommendation = dict(promotion.get("conditional_recommendation") or {})
    if recommendation.get("status") != "adequate_by_pilot_plug_in":
        report["promotion_preflight"]["blocked"] = True
        report["promotion_preflight"]["block_reasons"].append(
            "selected promotion plan does not meet the explicitly requested pilot-based power and precision targets"
        )
        report["promotion_preflight"]["preflight_status"] = "blocked_insufficient_pilot_precision_or_power"
        report["gate_status"] = "blocked_paired_study_preflight"
        return report
    report["promotion_preflight"]["preflight_status"] = "pass_inputs_and_pilot_plug_in_targets"
    report["gate_status"] = "pass_paired_study_preflight"
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="registered paired-study preflight JSON")
    parser.add_argument("--output", required=True, help="machine-readable preflight report JSON")
    args = parser.parse_args()
    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    try:
        payload = read_json(input_path)
        report = build_report(payload, input_path=input_path)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        report = {
            "schema": REPORT_SCHEMA,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "tool": str(Path(__file__).resolve()),
            "tool_sha256": sha256(Path(__file__).resolve()),
            "input": str(input_path),
            "input_sha256": sha256(input_path) if input_path.is_file() else None,
            "validation_errors": [f"input_read_error: {type(exc).__name__}: {exc}"],
            "promotion_preflight": {
                "inputs_complete": False,
                "pilot_available": False,
                "blocked": True,
                "block_reasons": ["input could not be read as strict JSON"],
                "preflight_status": "blocked",
                "promotion_authorized": False,
                "authorization_boundary": "This planning artifact never authorizes C2b, C3, validation64, blind128, training, or a paper claim.",
            },
            "gate_status": "blocked_paired_study_preflight",
            "formal_qd_score_allowed": False,
            "paper_main_table_permission": False,
        }
    write_json_atomic(output_path, report)
    print(
        json.dumps(
            {
                "gate_status": report["gate_status"],
                "promotion_preflight_status": report["promotion_preflight"]["preflight_status"],
                "validation_error_count": len(report.get("validation_errors") or []),
            },
            sort_keys=True,
        )
    )
    return 0 if report["gate_status"] == "pass_paired_study_preflight" else 1


if __name__ == "__main__":
    raise SystemExit(main())
