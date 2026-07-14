"""Aggregate plan-02 T32 target-manifest generation and audit gates."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "t32_target_manifest_plan02_audit_20260707"
DEFAULT_MANIFEST_INDEX = (
    ROOT
    / "paper_notes"
    / "s4_s5_e10_target_density_T32_selected_f1_f3_f6_openingaware_route_los_20260707"
    / "manifest_index.json"
)
DEFAULT_OBSTACLE_GATE = (
    ROOT
    / "paper_notes"
    / "s4_s5_e10_target_obstacle_T32_selected_f1_f3_f6_openingaware_route_los_indexaudit_20260707"
    / "gate_decision.json"
)
DEFAULT_VISIBILITY_GATE = (
    ROOT
    / "paper_notes"
    / "s4_s5_e10_target_visibility_T32_selected_f1_f3_f6_openingaware_route_los_indexaudit_20260707"
    / "gate_decision.json"
)
DEFAULT_LEAKAGE_GATE = (
    ROOT
    / "paper_notes"
    / "s4_s5_e10_target_leakage_T32_selected_f1_f3_f6_openingaware_route_los_indexaudit_20260707"
    / "gate_decision.json"
)

DEFAULT_SELECTED_FAMILY_COMPONENTS = (
    "f1_altitude_decoupled",
    "f3_far_sector_tail",
    "f6_decoy_coverage",
)
DEFAULT_DIAGNOSTIC_FAMILY_COMPONENTS = (
    "f2_opening_los",
    "f4_chain_continuity",
    "f5_post_confirm_debt",
)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, ensure_ascii=False)


def _string_list(value: Any, fallback: tuple[str, ...]) -> list[str]:
    items = value if isinstance(value, list) else fallback
    cleaned = [str(item).strip() for item in items if str(item).strip()]
    return cleaned or list(fallback)


def _layout_metric_summary(manifest_index: dict[str, Any]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for row in manifest_index.get("manifests") or []:
        metrics = row.get("metrics") or {}
        summaries.append(
            {
                "layout_id": row.get("layout_id"),
                "seed": row.get("seed"),
                "target_count": metrics.get("target_count") or row.get("target_count"),
                "component_counts": metrics.get("challenge_family_component_counts"),
                "missing_family_components": metrics.get("missing_family_components"),
                "sector_counts": metrics.get("sector_counts"),
                "target_unique_z_count": metrics.get("target_unique_z_count"),
                "target_z_span_m": metrics.get("target_z_span_m"),
                "target_unique_offset_values_m": metrics.get("target_unique_offset_values_m"),
                "nearest_challenge_min_reachable_visible_count": metrics.get(
                    "nearest_challenge_min_reachable_visible_count"
                ),
                "nearest_challenge_only_one_visible_target_count": metrics.get(
                    "nearest_challenge_only_one_visible_target_count"
                ),
                "nearest_challenge_mean_best_path_cost_m": metrics.get("nearest_challenge_mean_best_path_cost_m"),
            }
        )
    return summaries


def _visibility_layout_summary(visibility_gate: dict[str, Any]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for row in visibility_gate.get("layouts") or []:
        target_reports = list(row.get("target_reports") or [])
        reachable_counts = [int(report.get("reachable_visible_cell_count") or 0) for report in target_reports]
        best_costs = []
        for report in target_reports:
            best = report.get("best_reachable_visible_cell") or {}
            if best.get("reachable_path_cost_m") is not None:
                best_costs.append(float(best.get("reachable_path_cost_m")))
        summaries.append(
            {
                "layout_id": row.get("layout_id"),
                "target_count": row.get("target_count"),
                "layout_pass": row.get("layout_pass"),
                "public_frontier_executor_contract_pass": row.get("public_frontier_executor_contract_pass"),
                "zero_reachable_visible_public_frontier_target_count": sum(1 for count in reachable_counts if count <= 0),
                "min_reachable_visible_public_frontier_cells": min(reachable_counts) if reachable_counts else None,
                "only_one_reachable_visible_public_frontier_target_count": sum(
                    1 for count in reachable_counts if count == 1
                ),
                "mean_best_reachable_path_cost_m": (
                    sum(best_costs) / len(best_costs) if best_costs else None
                ),
                "initial_start_visible_target_count": row.get("initial_start_visible_target_count"),
                "blocked_start_target_pair_fraction": row.get("blocked_start_target_pair_fraction"),
                "public_frontier_cell_count": row.get("public_frontier_cell_count"),
                "reachable_public_cell_count": row.get("reachable_public_cell_count"),
            }
        )
    return summaries


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-index", default=str(DEFAULT_MANIFEST_INDEX))
    parser.add_argument("--obstacle-gate", default=str(DEFAULT_OBSTACLE_GATE))
    parser.add_argument("--visibility-gate", default=str(DEFAULT_VISIBILITY_GATE))
    parser.add_argument("--leakage-gate", default=str(DEFAULT_LEAKAGE_GATE))
    parser.add_argument("--diversity-gate", default="")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    return parser


def audit(args: argparse.Namespace) -> dict[str, Any]:
    manifest_index_path = Path(args.manifest_index)
    obstacle_gate_path = Path(args.obstacle_gate)
    visibility_gate_path = Path(args.visibility_gate)
    leakage_gate_path = Path(args.leakage_gate)
    diversity_gate_path = Path(args.diversity_gate) if str(args.diversity_gate).strip() else None
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir

    manifest_index = _read_json(manifest_index_path)
    obstacle_gate = _read_json(obstacle_gate_path)
    visibility_gate = _read_json(visibility_gate_path)
    leakage_gate = _read_json(leakage_gate_path)
    diversity_gate = _read_json(diversity_gate_path) if diversity_gate_path is not None else {}
    constraints = manifest_index.get("constraints") or {}
    component_totals = constraints.get("challenge_family_component_totals") or {}
    selected_family_version = str(constraints.get("f1_f6_composite_version") or "").strip()
    selected_composite_profile = str(constraints.get("selected_composite_profile") or "").strip()
    selected_family_components = _string_list(
        constraints.get("selected_family_components"),
        DEFAULT_SELECTED_FAMILY_COMPONENTS,
    )
    diagnostic_family_components = _string_list(
        constraints.get("diagnostic_family_components"),
        DEFAULT_DIAGNOSTIC_FAMILY_COMPONENTS,
    )
    layout_metrics = [(row.get("metrics") or {}) for row in (manifest_index.get("manifests") or [])]
    selected_layout_gates = [
        bool(metrics.get("challenge_family_gate_pass"))
        and bool(metrics.get("formal_selected_family_composite"))
        and all(
            (metrics.get("challenge_family_component_counts") or {}).get(component, 0) > 0
            for component in selected_family_components
        )
        for metrics in layout_metrics
    ]

    checks = {
        "target_count_is_32": manifest_index.get("target_counts") == [32],
        "generation_gate_passed": manifest_index.get("gate_status") == "pass_static_generation",
        "opening_aware_generation_used": constraints.get("geometry_source") == "opening_aware",
        "selected_family_version_recorded": bool(selected_family_version),
        "selected_composite_profile_recorded": bool(selected_composite_profile),
        "selected_family_not_claimed_as_formal_f1_f6": constraints.get("formal_f1_f6_composite") is False,
        "selected_components_present": all(component_totals.get(component, 0) > 0 for component in selected_family_components),
        "diagnostic_components_recorded": all(component in component_totals for component in diagnostic_family_components),
        "f2_f4_f5_not_required_for_selected_family": set(constraints.get("missing_family_components") or []) == set(),
        "all_layouts_pass_selected_family_gate": bool(selected_layout_gates) and all(selected_layout_gates),
        "obstacle_gate_passed": obstacle_gate.get("gate_status") == "pass",
        "obstacle_overlap_zero": int(obstacle_gate.get("obstacle_overlap_failure_count") or 0) == 0,
        "visual_obstacle_overlap_zero": int(obstacle_gate.get("visual_obstacle_overlap_failure_count") or 0) == 0,
        "ground_alignment_failure_zero": int(obstacle_gate.get("ground_alignment_failure_count") or 0) == 0,
        "recommended_clearance_warning_zero": int(obstacle_gate.get("recommended_clearance_warning_count") or 0) == 0,
        "visibility_gate_passed": visibility_gate.get("gate_status") == "pass",
        "public_frontier_contract_failures_zero": int(
            visibility_gate.get("public_frontier_contract_failure_count") or 0
        )
        == 0,
        "public_frontier_contract_required": bool(visibility_gate.get("public_frontier_executor_contract_required")),
        "leakage_gate_passed": leakage_gate.get("gate_status") == "pass",
        "forbidden_key_hits_zero": int(leakage_gate.get("forbidden_key_hit_count") or 0) == 0,
        "forbidden_policy_field_hits_zero": int(leakage_gate.get("forbidden_policy_field_hit_count") or 0) == 0,
        "hidden_coordinate_hits_zero": int(leakage_gate.get("hidden_target_coordinate_hit_count") or 0) == 0,
    }
    if diversity_gate_path is not None:
        checks.update(
            {
                "diversity_gate_passed": diversity_gate.get("gate_status") == "pass",
                "duplicate_target_set_hashes_zero": int(diversity_gate.get("duplicate_target_set_hash_count") or 0)
                == 0,
                "max_pairwise_jaccard_ok": float(diversity_gate.get("max_pairwise_jaccard") or 0.0)
                <= float(diversity_gate.get("max_pairwise_jaccard_threshold") or 1.0),
                "mean_pairwise_jaccard_ok": float(diversity_gate.get("mean_pairwise_jaccard") or 0.0)
                <= float(diversity_gate.get("mean_pairwise_jaccard_threshold") or 1.0),
            }
        )
    legacy_missing_profile_metadata = bool(selected_family_version) and not bool(selected_composite_profile)
    legacy_missing_component_metadata = (
        constraints.get("selected_family_components") is None or constraints.get("diagnostic_family_components") is None
    )
    hard_failures = [
        key
        for key, value in checks.items()
        if not bool(value)
        and not (key == "selected_composite_profile_recorded" and legacy_missing_profile_metadata)
    ]
    plan02_selected_family_static_audits_complete = not hard_failures
    soft_warnings: list[str] = []
    if legacy_missing_profile_metadata:
        soft_warnings.append("legacy_selected_family_metadata_missing_selected_composite_profile")
    if legacy_missing_component_metadata:
        soft_warnings.append("legacy_selected_family_metadata_missing_component_lists")

    report = {
        "schema": "md_qd_swarm_t32_target_manifest_plan02_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": (
            "pass_selected_family_static_audits" if plan02_selected_family_static_audits_complete else "fail"
        ),
        "plan02_selected_family_static_audits_complete": bool(plan02_selected_family_static_audits_complete),
        "soft_warnings": soft_warnings,
        "phase_lock_contract": {
            "static_gate_is_not_stage_unlock": True,
            "next_stage_runner_may_start": False,
            "reason": (
                "Plan 02 only certifies selected-family static target/audit artifacts; "
                "stage transition is controlled by the split-plan md files."
            ),
        },
        "formal_f1_f6_composite_complete": False,
        "checks": checks,
        "hard_failures": hard_failures,
        "manifest_index": str(manifest_index_path),
        "obstacle_gate": str(obstacle_gate_path),
        "visibility_gate": str(visibility_gate_path),
        "leakage_gate": str(leakage_gate_path),
        "diversity_gate": str(diversity_gate_path) if diversity_gate_path is not None else None,
        "target_family_status": {
            "challenge_family": constraints.get("challenge_family"),
            "challenge_family_implementation_status": constraints.get("challenge_family_implementation_status"),
            "f1_f6_composite_version": selected_family_version or None,
            "selected_composite_profile": selected_composite_profile or None,
            "formal_f1_f6_composite": constraints.get("formal_f1_f6_composite"),
            "selected_family_components": list(selected_family_components),
            "diagnostic_family_components": list(diagnostic_family_components),
            "component_totals": component_totals,
            "missing_family_components": constraints.get("missing_family_components"),
        },
        "layout_metric_summary": _layout_metric_summary(manifest_index),
        "visibility_layout_summary": _visibility_layout_summary(visibility_gate),
        "obstacle_summary": {
            "layout_count": obstacle_gate.get("layout_count"),
            "layout_count_by_target_count": obstacle_gate.get("layout_count_by_target_count"),
            "obstacle_overlap_failure_count": obstacle_gate.get("obstacle_overlap_failure_count"),
            "visual_obstacle_overlap_failure_count": obstacle_gate.get("visual_obstacle_overlap_failure_count"),
            "ground_alignment_failure_count": obstacle_gate.get("ground_alignment_failure_count"),
            "recommended_clearance_warning_count": obstacle_gate.get("recommended_clearance_warning_count"),
        },
        "leakage_summary": {
            "layout_count": leakage_gate.get("layout_count"),
            "layout_count_by_target_count": leakage_gate.get("layout_count_by_target_count"),
            "forbidden_key_hit_count": leakage_gate.get("forbidden_key_hit_count"),
            "forbidden_policy_field_hit_count": leakage_gate.get("forbidden_policy_field_hit_count"),
            "hidden_target_coordinate_hit_count": leakage_gate.get("hidden_target_coordinate_hit_count"),
        },
        "diversity_summary": None
        if diversity_gate_path is None
        else {
            "layout_count": diversity_gate.get("layout_count"),
            "duplicate_target_set_hash_count": diversity_gate.get("duplicate_target_set_hash_count"),
            "max_pairwise_jaccard": diversity_gate.get("max_pairwise_jaccard"),
            "mean_pairwise_jaccard": diversity_gate.get("mean_pairwise_jaccard"),
            "max_pairwise_intersection_count": diversity_gate.get("max_pairwise_intersection_count"),
        },
        "next_required_actions": [
            "Use this only as the recorded selected-family version in manifest constraints; do not overclaim all-six F1-F6.",
            "Keep only the manifest-recorded diagnostic components as diagnostics until each has independent audit evidence and live value.",
            "Do not start later-stage runners from this static gate.",
            "When Plan 03/04 are eventually unlocked, run all methods on this exact manifest before claiming advantage.",
        ],
    }
    _write_json(output_dir / "gate_decision.json", report)
    return report


def main() -> int:
    args = build_argparser().parse_args()
    report = audit(args)
    print(
        json.dumps(
            {
                "gate_status": report["gate_status"],
                "plan02_selected_family_static_audits_complete": report[
                    "plan02_selected_family_static_audits_complete"
                ],
                "formal_f1_f6_composite_complete": report["formal_f1_f6_composite_complete"],
            },
            indent=2,
        )
    )
    return 0 if report["plan02_selected_family_static_audits_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
