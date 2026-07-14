"""Build the immutable authorization for the old-Rivermark-city C3 recovery."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
CITY = ROOT / "isaaclab_high_fidelity_scenes" / "hi_fi_search_rescue_rivermark_city"
CANONICAL_PILOT = ROOT / "paper_notes" / "t32_c3_collection_pilot_l0_seed2026079400_20260713_r15"
DEFAULT_OUTPUT = PLAN / "T32_RIVERMARK_CITY_RECOVERY_AUTHORIZATION_V4_2026-07-13.json"
OPENING_AWARE = ROOT / "paper_notes" / "opening_aware_city_geometry_20260704_seed0108_liveartifact_v2"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, object]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise ValueError(f"required recovery input is missing: {resolved}")
    return {
        "path": str(resolved),
        "sha256": _sha256(resolved),
        "size_bytes": resolved.stat().st_size,
    }


def _atomic_write_new(path: Path, payload: dict[str, object]) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite recovery authorization: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", delete=False, dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp",
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def build(output: Path, *, seed: int) -> dict[str, object]:
    if int(seed) in {2026079241, 2026079247, 2026079400}:
        raise ValueError("recovery seed overlaps a historical C2d or failed L0 C3 seed")
    if int(seed) < 2026079600:
        raise ValueError("recovery seed must be a fresh train-side allocation at or above 2026079600")

    canonical = {
        "dispatch_manifest": _binding(CANONICAL_PILOT / "c3_collection_dispatch_manifest.json"),
        "paired_pilot_audit": _binding(CANONICAL_PILOT / "c3_bounded_paired_pilot_audit.json"),
        "headroom_audit": _binding(CANONICAL_PILOT / "c3_runtime_opportunity_headroom_audit.json"),
        "classification": "fail_bounded_c3_paired_pilot_runtime_opportunity_failure",
        "boundary": (
            "Historical self-built-L0 pilot only: preserve its execution-valid zero-return "
            "negative; do not rerun, mutate, or claim it executed this recovery code."
        ),
    }
    city_inputs = {
        "city_usd": _binding(CITY / "hi_fi_search_rescue_rivermark_city.usda"),
        "city_scene_manifest": _binding(CITY / "hi_fi_search_rescue_rivermark_city_manifest.json"),
        "public_mission_manifest": _binding(CITY / "hi_fi_search_rescue_rivermark_city_public_mission_manifest.json"),
        "base_hidden_targets": _binding(CITY / "hi_fi_search_rescue_rivermark_city_evaluator_hidden_targets.json"),
        "target_density_generator": _binding(ROOT / "scripts" / "generate_s4_s5_city_target_density_manifolds.py"),
        "opening_aware_route_graph": _binding(OPENING_AWARE / "opening_aware_route_graph_costs.json"),
        "opening_aware_los_boxes": _binding(OPENING_AWARE / "opening_aware_los_boxes.json"),
        "opening_aware_gate": _binding(OPENING_AWARE / "gate_decision.json"),
    }
    runtime = {
        "dispatch_builder": _binding(ROOT / "scripts" / "build_t32_c3_collection_dispatch_manifest.py"),
        "candidate_discovery_runner": _binding(ROOT / "scripts" / "run_t32_c3_candidate_discovery.py"),
        "forced_return_runner": _binding(ROOT / "scripts" / "run_t32_c3_forced_return_label.py"),
        "e8g_runner": _binding(ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"),
        "c1b_checkpoint": _binding(
            ROOT / "paper_notes" / "t32_descriptor_candidate_actor_c1b_actoroff_fixedslate_balanced_g1t1_h384_e60_b16_20260711" / "t32_descriptor_candidate_actor.pt"
        ),
    }
    return {
        "schema": "md_qd_swarm_t32_rivermark_city_recovery_authorization_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "decision": "restore_original_rivermark_city_as_active_c3_recovery_scene",
        "fresh_train_side_seed": int(seed),
        "scenario_cells": ["G0T1", "G1T1"],
        "budget": {
            "policy_updates": 120,
            "steps_per_update": 80,
            "initial_parallel_isaac_processes": 1,
            "maximum_parallel_isaac_processes": 2,
            "maximum_forced_actions_per_discovery": 4,
        },
        "target_generation": {
            "target_count": 32,
            "target_altitude_mode": "density_bins",
            "target_candidate_grid_mode": "dense",
            "target_candidate_xy_step_m": 4.0,
            "target_distribution_mode": "nearest_challenge",
            "challenge_family": "f1_f6_composite",
            "selected_composite_profile": "v4_g0_generator_neutral_base_diag_f1_f2_f3_f4_f5_f6",
            "geometry_owner_profiles": {
                "G0": "v4_g0_generator_neutral_base_diag_f1_f2_f3_f4_f5_f6",
                "G1": "v4_qd_hypothesis_f1_f3_diag_f2_f6"
            },
            "target_ground_mode": "local_drivable_surface",
            "z_values_m": [9.0, 11.0, 13.0, 15.0],
            "geometry_source": "opening_aware",
            "enforce_target_placement_audit_filter": True,
            "allow_repeated_target_altitudes": True,
            "max_selection_attempts": 8,
            "nearest_challenge_selection_pool_size": 6,
            "nearest_challenge_selection_score_window": 0.12,
            "historical_headroom_contract": (
                "C2D seed 2026079241 confirmed 7 targets by U120 under this method-neutral "
                "generator family; historical rows remain headroom-only and are not rerun."
            ),
        },
        "runtime_control": {
            "low_level_controller": "legacy_hover_pd",
            "selection_reason": (
                "The current source-bound E8g runner documents legacy_hover_pd as the legacy "
                "coverage-preserving path. V9 Phase-0 reached only the southwest city quadrant by U120."
            ),
            "historical_runner_fallback": False,
            "current_e8g_runner_required": True,
        },
        "city_inputs": city_inputs,
        "runtime_inputs": runtime,
        "historical_l0_pilot": canonical,
        "permissions": {
            "static_target_generation": True,
            "static_target_audit": True,
            "command_only_smoke": True,
            "single_lane_g0t1_discovery_after_static_gate": True,
            "forced_actions_after_strict_discovery": True,
            "full_c3_collection": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
            "validation64": False,
            "blind128": False,
        },
        "runtime_preconditions": [
            "pass_rivermark_city_recovery_target_pair_static_support",
            "recovery dispatch manifest source/split/schema/output-isolation validation",
            "same-contract candidate-discovery and forced-return command-only smoke",
            "smoke-field audit and long-budget preflight",
        ],
        "stop_rule": (
            "If the first G0T1 U120 discovery has zero target discovery, stop this recovery version and "
            "classify the result before any seed, horizon, target, reward, or overlay change."
        ),
        "claim_boundary": (
            "This is a new bounded environment-recovery intervention, not a rerun of canonical L0 and not "
            "C3 training, actor-critic RL, online QD, map-disjoint evidence, validation, or blind evidence."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=2026079601)
    args = parser.parse_args()
    payload = build(args.output.resolve(), seed=int(args.seed))
    _atomic_write_new(args.output.resolve(), payload)
    print(json.dumps({"output": str(args.output.resolve()), "seed": args.seed, "schema": payload["schema"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
