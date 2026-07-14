"""Cheap official-benchmark alignment priors for candidate selection.

These scores do not replace official SAREnv/MARVEL evaluation. They provide a
low-cost prior for deciding which candidates deserve promotion when the local
adapter quality is known to be imperfectly aligned with official metrics.
"""

from __future__ import annotations

import math
from typing import Any


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def normalize(value: Any, low: float, high: float) -> float:
    return clamp((float(value) - low) / max(1e-9, high - low), 0.0, 1.0)


def sarenv_official_prior_params(values: dict[str, Any]) -> dict[str, Any]:
    """Map candidate genes to the official SAREnv control parameters."""

    coverage = normalize(values.get("coverage_weight", 1.0), 0.2, 2.5)
    formation = normalize(values.get("formation_weight", 1.0), 0.2, 2.5)
    deadline = clamp(values.get("deadline_pressure", 0.3), 0.0, 1.0)
    obstacle = clamp(values.get("obstacle_density", 0.25), 0.0, 1.0)
    dropout = clamp(values.get("dropout_rate", 0.1), 0.0, 0.8)
    scout = clamp(values.get("scout_ratio", 0.2), 0.0, 1.0)
    relay = clamp(values.get("relay_ratio", 0.1), 0.0, 1.0)
    top_k = int(round(float(values.get("neighbor_top_k", 4))))

    return {
        "num_drones": int(clamp(top_k + 1 + round(2.0 * scout), 2, 8)),
        "fov_deg": clamp(55.0 + 28.0 * coverage + 8.0 * scout - 10.0 * dropout, 45.0, 100.0),
        "altitude": clamp(35.0 + 38.0 * (1.0 - obstacle) + 8.0 * relay, 30.0, 95.0),
        "overlap": clamp(0.10 + 0.22 * coverage + 0.08 * formation - 0.12 * deadline, 0.05, 0.50),
        "path_spacing_m": clamp(16.0 + 28.0 * deadline + 12.0 * (1.0 - coverage), 10.0, 60.0),
        "transition_distance_m": clamp(25.0 + 55.0 * formation, 20.0, 90.0),
        "border_gap_m": clamp(15.0 + 38.0 * obstacle, 10.0, 70.0),
        "budget_m": clamp(1200.0 + 1500.0 * coverage + 650.0 * (1.0 - deadline), 900.0, 3600.0),
        "gene_selected_generator": {
            "reinflow": "greedy",
            "fpo": "spiral",
            "dppo": "concentric_circles",
            "mappo": "pizza_zigzag",
        }.get(str(values.get("policy_head_type", "unknown")), "greedy"),
    }


def sarenv_official_prior_score(values: dict[str, Any]) -> float:
    """Estimate SAREnv official coverage potential from candidate genes."""

    params = sarenv_official_prior_params(values)
    footprint_width_m = 2.0 * float(params["altitude"]) * math.tan(math.radians(float(params["fov_deg"])) / 2.0)
    swept_area_km2 = (
        int(params["num_drones"])
        * float(params["budget_m"])
        * footprint_width_m
        * (1.0 - 0.35 * float(params["overlap"]))
        / 1_000_000.0
    )
    deadline = clamp(values.get("deadline_pressure", 0.3), 0.0, 1.0)
    dropout = clamp(values.get("dropout_rate", 0.1), 0.0, 0.8)
    obstacle = clamp(values.get("obstacle_density", 0.25), 0.0, 1.0)
    reliability = 1.0 - 0.20 * dropout - 0.10 * obstacle - 0.05 * deadline
    sweet_spot = _sarenv_gene_sweet_spot_score(values)
    return max(0.0, swept_area_km2 * reliability * (0.75 + 0.25 * sweet_spot))


def _rate01(value: Any) -> float:
    """Normalize official victim rates that may be stored as fractions or percents."""

    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    if numeric > 1.5:
        numeric /= 100.0
    return clamp(numeric, 0.0, 1.0)


def sarenv_official_metric_score(record: dict[str, Any]) -> float | None:
    """Score an already evaluated official-driver candidate.

    This is only used when the current evaluator has actually produced official
    SAREnv metrics. Without those metrics callers should fall back to the prior
    or local quality, so high-fidelity feedback does not silently masquerade as
    available evidence in local-only matrices.
    """

    metrics = record.get("metrics", {})
    if not isinstance(metrics, dict) or "official_likelihood" not in metrics:
        return None
    likelihood = clamp(float(metrics.get("official_likelihood", 0.0)) / 0.022, 0.0, 1.0)
    victim_rate = _rate01(metrics.get("official_victim_found_rate", 0.0))
    area = clamp(float(metrics.get("official_area_km2", 0.0)) / 0.34, 0.0, 1.0)
    return 0.55 * likelihood + 0.25 * victim_rate + 0.20 * area


def _range_membership(value: Any, low: float, high: float, *, soft: float) -> float:
    """Return 1 inside [low, high], then decay linearly over `soft`."""

    value = float(value)
    if low <= value <= high:
        return 1.0
    if value < low:
        return clamp(1.0 - (low - value) / max(1e-9, soft), 0.0, 1.0)
    return clamp(1.0 - (value - high) / max(1e-9, soft), 0.0, 1.0)


def _sarenv_gene_sweet_spot_score(values: dict[str, Any]) -> float:
    """Score how close a candidate is to the empirically useful SAREnv band.

    This prior is used for expensive promotion/official bridge selection, not as
    proof that the local evaluator is correct.
    """

    pieces = [
        _range_membership(values.get("coverage_weight", 1.0), 2.15, 2.30, soft=0.45),
        _range_membership(values.get("scout_ratio", 0.2), 0.54, 0.60, soft=0.18),
        _range_membership(values.get("neighbor_top_k", 4), 6.0, 7.0, soft=1.6),
        _range_membership(values.get("communication_radius", 12.0), 18.0, 21.0, soft=5.0),
        _range_membership(values.get("dropout_rate", 0.1), 0.0, 0.16, soft=0.18),
        _range_membership(values.get("message_delay", 0.02), 0.04, 0.10, soft=0.08),
        _range_membership(values.get("obstacle_density", 0.25), 0.34, 0.43, soft=0.18),
        _range_membership(values.get("target_density", 0.30), 0.57, 0.64, soft=0.20),
    ]
    return sum(pieces) / len(pieces)


def official_alignment_score(record: dict[str, Any], mode: str) -> float:
    """Score a record for parent/promotion selection.

    `quality` preserves the historical behavior. `sarenv_official_prior`
    favors candidates whose genes imply high official SAREnv search coverage.
    `hybrid` balances local quality and the official prior.
    `region_stagnation*` and `scout_refine*` modes are handled by the MD-QD offspring generator;
    this scorer returns the base parent ranking used inside that mode.
    """

    quality = float(record.get("quality", 0.0))
    values = dict(record.get("values") or {})
    prior = sarenv_official_prior_score(values)
    if mode in {"", "quality", "none", "local_quality"}:
        return quality
    if mode == "sarenv_official_prior":
        return prior
    if mode == "hybrid":
        return 0.55 * quality + 0.45 * clamp(prior / 1.5, 0.0, 1.0)
    if mode in {"region_stagnation", "region_stagnation_quality"}:
        return quality
    if mode == "region_stagnation_prior":
        return prior
    if mode == "region_stagnation_hybrid":
        return 0.55 * quality + 0.45 * clamp(prior / 1.5, 0.0, 1.0)
    if mode in {"scout_refine", "scout_refine_quality", "scout_refine_balanced"}:
        return quality
    if mode in {"scout_refine_e1_local", "scout_refine_e1_local_broad", "scout_refine_e1_local_refine"}:
        archive_bonus = 1.0 if bool(record.get("archive_updated", False)) else 0.0
        return 0.92 * quality + 0.08 * archive_bonus
    if mode in {
        "scout_refine_marvel_reachable",
        "scout_refine_marvel_balanced",
        "scout_refine_marvel_direct_executor",
    }:
        metrics = record.get("metrics", {}) if isinstance(record.get("metrics"), dict) else {}

        def metric(name: str, default: float = 0.0) -> float:
            try:
                return clamp(float(metrics.get(name, default)), 0.0, 1.0)
            except (TypeError, ValueError):
                return clamp(float(default), 0.0, 1.0)

        archive_bonus = 1.0 if bool(record.get("archive_updated", False)) else 0.0
        return (
            0.34 * quality
            + 0.20 * metric("coverage_rate")
            + 0.18 * metric("success_rate")
            + 0.16 * metric("constrained_fov_score", metric("search_efficiency"))
            + 0.07 * (1.0 - metric("constraint_violation"))
            + 0.03 * (1.0 - metric("duplicate_coverage"))
            + 0.02 * archive_bonus
        )
    if mode in {"scout_refine_city_rule_local", "scout_refine_city_rule_frontier"}:
        metrics = record.get("metrics", {}) if isinstance(record.get("metrics"), dict) else {}

        def metric(name: str, default: float = 0.0) -> float:
            try:
                return clamp(float(metrics.get(name, default)), 0.0, 1.0)
            except (TypeError, ValueError):
                return clamp(float(default), 0.0, 1.0)

        constraint = record.get("constraint_report") or {}
        feasible = 1.0 if constraint.get("feasible") else 0.0
        compliance = (
            metric("entry_route_compliance")
            + metric("indoor_search_coverage")
            + metric("floor_transition_compliance")
            + metric("anti_exploit_score", 1.0 - metric("shortcut_risk_score"))
        ) / 4.0
        risk = (
            0.24 * metric("shortcut_risk_score")
            + 0.15 * metric("boundary_bypass_risk")
            + 0.14 * metric("window_hover_exploit_proxy")
            + 0.13 * metric("floor_band_violation_proxy")
            + 0.12 * metric("altitude_ceiling_violation_proxy")
            + 0.10 * metric("overflight_violation_proxy")
            + 0.12 * metric("collision_proxy")
        )
        return 0.32 * quality + 0.30 * compliance + 0.20 * (1.0 - risk) + 0.18 * feasible
    if mode == "scout_refine_prior":
        return prior
    if mode == "scout_refine_hybrid":
        return 0.55 * quality + 0.45 * clamp(prior / 1.5, 0.0, 1.0)
    if mode == "scout_refine_pvoi":
        high_fidelity = sarenv_official_metric_score(record)
        official_signal = high_fidelity if high_fidelity is not None else clamp(prior / 1.5, 0.0, 1.0)
        archive_bonus = 1.0 if bool(record.get("archive_updated", False)) else 0.0
        return 0.40 * quality + 0.40 * official_signal + 0.12 * clamp(prior / 1.5, 0.0, 1.0) + 0.08 * archive_bonus
    if mode == "scout_refine_pvoi_gated":
        high_fidelity = sarenv_official_metric_score(record)
        official_signal = high_fidelity if high_fidelity is not None else clamp(prior / 1.5, 0.0, 1.0)
        archive_bonus = 1.0 if bool(record.get("archive_updated", False)) else 0.0
        return 0.48 * quality + 0.28 * official_signal + 0.16 * clamp(prior / 1.5, 0.0, 1.0) + 0.08 * archive_bonus
    if mode == "high_random_immigrant":
        return quality
    if mode in {"cf2x_stratified_target", "cf2x_stratified_target_calibrated"}:
        return quality
    if mode in {"croc", "croc_quality", "croc_staged", "croc_staged_quality"}:
        return quality
    if mode == "croc_hybrid":
        return 0.55 * quality + 0.45 * clamp(prior / 1.5, 0.0, 1.0)
    raise ValueError(f"Unsupported official alignment mode: {mode}")
