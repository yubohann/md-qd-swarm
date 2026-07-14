"""Objective and quality helpers."""

from __future__ import annotations

from typing import Any


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def compute_quality(metrics: dict[str, float]) -> float:
    """Higher is better; paper-facing SAR/swarm scoring.

    The previous smoke score over-penalized communication and overweighted
    generalization. For the paper experiments we keep communication as a mild
    cost and make task success plus coverage dominate the local quality signal.
    """

    base_quality = (
        0.40 * clamp01(metrics.get("success_rate", 0.0))
        + 0.25 * clamp01(metrics.get("coverage_rate", 0.0))
        + 0.15 * (1.0 - clamp01(metrics.get("constraint_violation", 0.0)))
        + 0.15 * clamp01(metrics.get("generalization_score", 0.0))
        + 0.05 * (1.0 - clamp01(metrics.get("communication_load", 0.0)))
    )
    if not _is_rule_hardened_scene_task(metrics):
        return base_quality

    return compute_rule_aware_quality(metrics)


def _is_rule_hardened_scene_task(metrics: dict[str, float]) -> bool:
    """Detect manifest-conditioned urban/indoor tasks with anti-shortcut metrics."""

    return any(
        key in metrics
        for key in (
            "requires_building_entry",
            "rule_geometry_integrity",
            "shortcut_risk_score",
            "entry_route_compliance",
            "indoor_search_coverage",
        )
    )


def compute_rule_aware_quality(metrics: dict[str, float]) -> float:
    """Quality for high-fidelity urban/indoor SAR tasks.

    The score deliberately treats a discovered victim as invalid evidence when
    the candidate reaches it through an unscored route such as overflying the
    tower, crossing the formal search boundary, hovering at a cutaway/window, or
    skipping the entry/floor sequence. This keeps QD pressure on legitimate
    repertoire diversity rather than on loophole exploitation.
    """

    success = clamp01(metrics.get("success_rate", 0.0))
    coverage = clamp01(metrics.get("coverage_rate", metrics.get("route_coverage", 0.0)))
    targets = clamp01(metrics.get("targets_detected_rate", success))
    generalization = clamp01(metrics.get("generalization_score", 0.0))
    communication = clamp01(metrics.get("communication_load", 0.0))

    requires_entry = clamp01(metrics.get("requires_building_entry", 0.0))
    entry = clamp01(metrics.get("entry_route_compliance", 1.0 - requires_entry))
    indoor = clamp01(metrics.get("indoor_search_coverage", 1.0 - requires_entry))
    floor_transition = clamp01(metrics.get("floor_transition_compliance", 1.0 - requires_entry))
    rule_geometry = clamp01(metrics.get("rule_geometry_integrity", 1.0))
    physical_ground = clamp01(metrics.get("physical_grounding_present", rule_geometry))
    closed_indoor = clamp01(metrics.get("closed_indoor_volume_proxy_present", rule_geometry))
    search_bounds = clamp01(metrics.get("search_volume_bounds_present", rule_geometry))
    entry_sequence = clamp01(metrics.get("entry_sequence_enforced", 1.0 - requires_entry))
    debug_marker_guard = clamp01(metrics.get("debug_marker_sensor_guard_present", rule_geometry))
    anti_exploit = clamp01(metrics.get("anti_exploit_score", 1.0 - clamp01(metrics.get("shortcut_risk_score", 0.0))))

    missing_entry = clamp01(metrics.get("missing_entry_compliance", requires_entry * (1.0 - entry)))
    missing_indoor = clamp01(metrics.get("missing_indoor_coverage", requires_entry * (1.0 - indoor)))
    missing_floor = clamp01(metrics.get("missing_floor_transition", requires_entry * (1.0 - floor_transition)))
    shortcut = clamp01(metrics.get("shortcut_risk_score", 0.0))
    overflight = clamp01(metrics.get("overflight_violation_proxy", 0.0))
    altitude = clamp01(metrics.get("altitude_ceiling_violation_proxy", 0.0))
    boundary = clamp01(metrics.get("boundary_bypass_risk", 0.0))
    window_hover = clamp01(metrics.get("window_hover_exploit_proxy", 0.0))
    floor_band = clamp01(metrics.get("floor_band_violation_proxy", 0.0))
    debug_marker_leak = clamp01(metrics.get("debug_marker_leak_risk", 0.0))
    collision = clamp01(metrics.get("collision_proxy", 0.0))

    task_value = (
        0.24 * success
        + 0.18 * coverage
        + 0.14 * targets
        + 0.08 * generalization
        + 0.04 * (1.0 - communication)
    )
    rule_credit = (
        0.08 * entry
        + 0.08 * indoor
        + 0.06 * floor_transition
        + 0.06 * anti_exploit
        + 0.04 * rule_geometry
        + 0.03 * physical_ground
        + 0.02 * closed_indoor
        + 0.02 * search_bounds
        + 0.01 * entry_sequence
        + 0.01 * debug_marker_guard
    )
    exploit_penalty = (
        0.16 * shortcut
        + 0.10 * boundary
        + 0.08 * missing_entry
        + 0.06 * window_hover
        + 0.06 * floor_band
        + 0.05 * altitude
        + 0.05 * overflight
        + 0.05 * debug_marker_leak
        + 0.04 * missing_indoor
        + 0.03 * missing_floor
        + 0.05 * collision
        + 0.08 * (1.0 - rule_geometry)
        + 0.04 * (1.0 - physical_ground)
        + 0.04 * (1.0 - closed_indoor)
        + 0.03 * (1.0 - search_bounds)
        + 0.03 * requires_entry * (1.0 - entry_sequence)
    )
    return clamp01(task_value + rule_credit - exploit_penalty)


def objective_vector(metrics: dict[str, float]) -> dict[str, Any]:
    """Minimization objectives for Pareto baselines."""

    names = [
        "failure_rate",
        "evaluation_cost",
        "communication_load",
        "constraint_violation",
        "generalization_gap",
    ]
    values = [
        1.0 - clamp01(metrics.get("success_rate", 0.0)),
        float(metrics.get("evaluation_cost", 1.0)),
        clamp01(metrics.get("communication_load", 0.0)),
        clamp01(metrics.get("constraint_violation", 0.0)),
        1.0 - clamp01(metrics.get("generalization_score", 0.0)),
    ]
    if _is_rule_hardened_scene_task(metrics):
        names.extend(
            [
                "shortcut_risk",
                "entry_noncompliance",
                "boundary_bypass_risk",
                "window_or_cutaway_exploit",
                "floor_band_violation",
                "debug_marker_leak_risk",
                "collision_proxy",
            ]
        )
        values.extend(
            [
                clamp01(metrics.get("shortcut_risk_score", 0.0)),
                clamp01(metrics.get("missing_entry_compliance", 0.0)),
                clamp01(metrics.get("boundary_bypass_risk", 0.0)),
                clamp01(metrics.get("window_hover_exploit_proxy", 0.0)),
                clamp01(metrics.get("floor_band_violation_proxy", 0.0)),
                clamp01(metrics.get("debug_marker_leak_risk", 0.0)),
                clamp01(metrics.get("collision_proxy", 0.0)),
            ]
        )
    return {"names": names, "values": values}


def constraint_report(metrics: dict[str, float], *, max_violation: float = 0.15) -> dict[str, Any]:
    violation = clamp01(metrics.get("constraint_violation", 0.0))
    rule_checks: dict[str, bool] = {}
    if _is_rule_hardened_scene_task(metrics):
        requires_entry = clamp01(metrics.get("requires_building_entry", 0.0))
        rule_checks = {
            "rule_geometry_integrity": clamp01(metrics.get("rule_geometry_integrity", 0.0)) >= 0.99,
            "physical_grounding_present": clamp01(metrics.get("physical_grounding_present", 0.0)) >= 0.99,
            "search_volume_bounds_present": clamp01(metrics.get("search_volume_bounds_present", 0.0)) >= 0.99,
            "closed_indoor_volume_proxy_present": clamp01(metrics.get("closed_indoor_volume_proxy_present", 0.0)) >= 0.99,
            "entry_sequence_enforced": clamp01(metrics.get("entry_sequence_enforced", 1.0 - requires_entry)) >= 0.99,
            "debug_marker_sensor_guard_present": clamp01(metrics.get("debug_marker_sensor_guard_present", 1.0)) >= 0.99,
            "entry_route_compliance_min": clamp01(metrics.get("entry_route_compliance", 1.0 - requires_entry)) >= 0.45,
            "indoor_search_coverage_min": clamp01(metrics.get("indoor_search_coverage", 1.0 - requires_entry)) >= 0.55,
            "floor_transition_compliance_min": clamp01(metrics.get("floor_transition_compliance", 1.0 - requires_entry)) >= 0.50,
            "shortcut_risk_max": clamp01(metrics.get("shortcut_risk_score", 0.0)) <= 0.55,
            "boundary_bypass_risk_max": clamp01(metrics.get("boundary_bypass_risk", 0.0)) <= 0.45,
            "window_hover_exploit_max": clamp01(metrics.get("window_hover_exploit_proxy", 0.0)) <= 0.60,
            "floor_band_violation_max": clamp01(metrics.get("floor_band_violation_proxy", 0.0)) <= 0.55,
            "debug_marker_leak_risk_max": clamp01(metrics.get("debug_marker_leak_risk", 0.0)) <= 0.05,
            "altitude_ceiling_violation_max": clamp01(metrics.get("altitude_ceiling_violation_proxy", 0.0)) <= 0.60,
            "overflight_violation_max": clamp01(metrics.get("overflight_violation_proxy", 0.0)) <= 0.60,
            "collision_proxy_max": clamp01(metrics.get("collision_proxy", 0.0)) <= 0.50,
        }
    failed_rule_checks = sorted(name for name, passed in rule_checks.items() if not passed)
    feasible = violation <= max_violation and not failed_rule_checks
    return {
        "feasible": feasible,
        "violation_count": (0 if violation <= max_violation else 1) + len(failed_rule_checks),
        "constraint_violation": violation,
        "max_allowed_violation": max_violation,
        "rule_hardened_scene_task": bool(rule_checks),
        "rule_checks": rule_checks,
        "failed_rule_checks": failed_rule_checks,
    }
