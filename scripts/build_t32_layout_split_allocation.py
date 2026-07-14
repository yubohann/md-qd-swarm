"""Build the map-disjoint T32 layout and evidence-budget contract.

This contract allocates existing split sizes across layouts. It does not open
validation/blind seeds, generate outcomes, or increase the formal row budget.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
LAYOUT_ROOT = ROOT / "paper_notes" / "t32_rivermark_layout_family_20260712"
DEFAULT_OUTPUT = (
    ROOT
    / "T32_SPLIT_PLANS_2026-07-07"
    / "T32_LAYOUT_SPLIT_AND_BUDGET_CONTRACT_2026-07-12.json"
)

PARTITIONS = {
    "train_fit224": {
        "layout_ids": ["L0", "L1", "L2", "L3"],
        "base_block_count": 224,
        "gradient_allowed": True,
        "role": "uniform_multi_layout_gradient_fit",
    },
    "train_innerdev32": {
        "layout_ids": ["L4", "L5"],
        "base_block_count": 32,
        "gradient_allowed": False,
        "role": "map_disjoint_train_side_selection",
    },
    "validation64": {
        "layout_ids": ["L6", "L7"],
        "base_block_count": 16,
        "scenario_cell_row_count_per_method": 64,
        "gradient_allowed": False,
        "role": "one_shot_map_disjoint_promotion_gate",
    },
    "blind128": {
        "layout_ids": ["L8", "L9"],
        "base_block_count": 32,
        "scenario_cell_row_count_per_method": 128,
        "gradient_allowed": False,
        "role": "sealed_final_map_disjoint_test",
    },
}


def _canonical_sha256(payload: Any) -> str:
    body = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def _allocation(layout_ids: list[str], block_count: int) -> list[dict[str, Any]]:
    rows = []
    for block_ordinal in range(int(block_count)):
        rows.append(
            {
                "base_block_ordinal": block_ordinal,
                "layout_id": layout_ids[block_ordinal % len(layout_ids)],
            }
        )
    return rows


def build_contract(layout_summary_path: Path) -> dict[str, Any]:
    summary = json.loads(layout_summary_path.read_text(encoding="utf-8"))
    if str(summary.get("layout_version")) != "t32_rivermark_layout_family_v3_20260712":
        raise ValueError("layout family v3 must be built before allocating split budgets")
    available = {str(row["layout_id"]): str(row["split_role"]) for row in summary.get("layouts") or []}
    expected_roles = {
        "L0": "train",
        "L1": "train",
        "L2": "train",
        "L3": "train",
        "L4": "map_disjoint_inner_dev",
        "L5": "map_disjoint_inner_dev",
        "L6": "one_shot_validation",
        "L7": "one_shot_validation",
        "L8": "final_blind_holdout",
        "L9": "final_blind_holdout",
    }
    errors = []
    if available != expected_roles:
        errors.append("layout IDs or split roles differ from the frozen L0-L9 registry")

    partition_rows: dict[str, Any] = {}
    all_layouts: list[str] = []
    for partition, config in PARTITIONS.items():
        layout_ids = list(config["layout_ids"])
        block_count = int(config["base_block_count"])
        allocation = _allocation(layout_ids, block_count)
        counts = {
            layout_id: sum(1 for row in allocation if row["layout_id"] == layout_id)
            for layout_id in layout_ids
        }
        if max(counts.values()) - min(counts.values()) > 1:
            errors.append(f"{partition}: layout allocation differs by more than one block")
        partition_rows[partition] = {
            **config,
            "allocation_rule": "round_robin_by_preregistered_base_block_ordinal",
            "layout_block_counts": counts,
            "base_block_layout_allocation": allocation,
        }
        all_layouts.extend(layout_ids)
    if len(all_layouts) != len(set(all_layouts)):
        errors.append("a layout is reused across train, inner-dev, validation, or blind partitions")

    payload = {
        "schema": "md_qd_swarm_t32_layout_split_and_budget_contract_v1",
        "layout_version": str(summary["layout_version"]),
        "layout_summary": str(layout_summary_path.relative_to(ROOT)),
        "layout_summary_sha256": hashlib.sha256(layout_summary_path.read_bytes()).hexdigest(),
        "partitions": partition_rows,
        "training_sampler_contract": {
            "layout_probability": {
                "L0": 0.25,
                "L1": 0.25,
                "L2": 0.25,
                "L3": 0.25,
            },
            "scenario_cell_probability_within_layout": {
                "G0T0": 0.25,
                "G0T1": 0.25,
                "G1T0": 0.25,
                "G1T1": 0.25,
            },
            "batching_rule": "group short rollout batches by layout to amortize USD loading, then shuffle replay across layouts",
            "forbidden": [
                "adaptive_layout_weighting_from_validation_or_blind_outcomes",
                "layout_specific_reward_or_checkpoint_selection",
                "using_L4_to_L9_for_gradient_updates",
            ],
        },
        "paired_evaluation_contract": {
            "block_unit": "layout_id_plus_base_seed",
            "same_layout_seed_manifest_for_all_methods": True,
            "target_manifest_pairing_within_geometry_cell": {
                "G0T0_equals_G0T1": True,
                "G1T0_equals_G1T1": True,
                "G0_manifest_may_differ_from_G1_manifest": True,
            },
            "map_macro_average_is_primary": True,
            "worst_layout_effect_is_required": True,
            "pooled_row_micro_average_is_diagnostic_only": True,
            "required_method_advantage_evidence": [
                "positive_map_macro_QxR_interaction_with_cluster_bootstrap_CI",
                "positive_effect_direction_on_each_formal_layout_or_explicit_heterogeneity_report",
                "worst_layout_effect_not_below_preregistered_harm_margin",
                "paired_advantage_over_all_weak_baselines_and_most_formal_ready_strong_baselines",
                "no_safety_or_leakage_regression_on_any_layout",
            ],
        },
        "efficiency_contract": {
            "formal_base_block_counts_unchanged": True,
            "single_layout_repetition_reduced_by_balanced_allocation": True,
            "maximum_parallel_isaac_processes": 4,
            "maximum_parallel_rtx_capture_processes": 3,
            "rtx_capture_cap_basis": "four_way_capture_caused_one_renderer_startup_crash_on_RTX4090; three_way_or_lower_required",
            "scene_load_amortization_allowed_within_layout_only": True,
            "retained_row_retry_cap": 1,
        },
        "seed_boundary": {
            "train_fit_and_innerdev_seed_lists_must_be_bound_by_C3_JobManifest": True,
            "validation_and_blind_seed_values_remain_sealed_until_their_registered_gate": True,
            "layout_allocation_uses_block_ordinal_and_does_not_reveal_sealed_seed_values": True,
        },
        "errors": errors,
        "gate_status": "pass_layout_split_budget_contract" if not errors else "fail_layout_split_budget_contract",
    }
    payload["payload_sha256"] = _canonical_sha256(payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-summary", type=Path, default=LAYOUT_ROOT / "rivermark_layout_family.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    payload = build_contract(args.layout_summary.resolve())
    _write_json(args.output.resolve(), payload)
    print(json.dumps({"gate_status": payload["gate_status"], "errors": payload["errors"]}, indent=2))
    return 0 if not payload["errors"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
