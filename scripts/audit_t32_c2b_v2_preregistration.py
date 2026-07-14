"""Validate the final-round C2b-v2 preregistration before any fresh rollout."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREREG = ROOT / "T32_SPLIT_PLANS_2026-07-07" / "T32_C2B_V2_PREREGISTRATION_2026-07-11.json"
FROZEN_E8G = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
FROZEN_E8G_SHA256 = "c0c2bc5b5fa2eb9e7a44cc326c47a89ea44c288025f46a962b2958c251509dd5"


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve(value: str) -> Path:
    path = Path(str(value))
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def _historical_seed_hits(seeds: set[int], prereg_path: Path) -> list[str]:
    hits: list[str] = []
    for path in (ROOT / "paper_notes").rglob("*.json"):
        if prereg_path.resolve() == path.resolve():
            continue
        lowered = str(path).lower()
        if not any(token in lowered for token in ("c2a", "c2b", "forced_oracle")):
            continue
        if "validation64" in lowered or "blind128" in lowered:
            continue
        try:
            text = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError):
            continue
        for seed in sorted(seeds):
            if str(seed) in text:
                hits.append(f"seed{seed}:{path.relative_to(ROOT)}")
                break
    return hits


def audit(prereg_path: Path) -> dict[str, Any]:
    prereg = _read(prereg_path)
    checks: dict[str, bool] = {}
    diagnostics: dict[str, Any] = {}

    checks["schema"] = prereg.get("schema") == "md_qd_swarm_t32_c2b_v2_preregistration_v1"
    checks["final_codesign_round"] = int(prereg.get("codesign_round_index", -1)) == 2 and int(
        prereg.get("maximum_codesign_rounds", -1)
    ) == 2
    seeds = [int(value) for value in prereg.get("base_seed_block") or []]
    checks["four_unique_train_seeds"] = len(seeds) == 4 and len(set(seeds)) == 4 and all(
        2026079000 <= seed <= 2026079271 for seed in seeds
    )
    checks["protected_splits_forbidden"] = prereg.get("freshness", {}).get("validation64_allowed") is False and prereg.get(
        "freshness", {}
    ).get("blind128_allowed") is False

    for name, binding in (prereg.get("parent_contracts") or {}).items():
        path = _resolve(str(binding.get("path") or ""))
        checks[f"parent_{name}_exists"] = path.is_file()
        checks[f"parent_{name}_hash"] = path.is_file() and _sha(path) == str(binding.get("sha256") or "")

    target = prereg.get("target_generation") or {}
    generator_path = _resolve(str(target.get("generator") or ""))
    checks["generator_hash"] = generator_path.is_file() and _sha(generator_path) == str(
        target.get("generator_sha256") or ""
    )
    checks["target_count_32"] = int(target.get("target_count", -1)) == 32
    checks["same_manifest_within_g"] = target.get("same_manifest_required_within_each_g_level") is True
    checks["static_does_not_select_profile"] = target.get("profile_selection_from_static_results_allowed") is False

    cells = prereg.get("scenario_cells") or {}
    checks["exact_scenario_cells"] = set(cells) == {"G0T1", "G1T1"}
    checks["g0_combination"] = (cells.get("G0T1") or {}).get("combination_id") == "rl_hypothesis"
    checks["g1_combination"] = (cells.get("G1T1") or {}).get("combination_id") == "hybrid_hypothesis"

    actoroff = prereg.get("actoroff_collection") or {}
    checks["u24_fixed_decision"] = int(actoroff.get("oracle_decision_update_index", -1)) == 24
    checks["four_way_actoroff"] = int(actoroff.get("parallel_isaac_processes", -1)) == 4
    checks["single_retry"] = int(actoroff.get("maximum_retries_per_row", -1)) == 1
    forced = prereg.get("forced_slate_oracle") or {}
    checks["four_action_slate"] = len(forced.get("action_roles") or []) == 4
    checks["u440_outcome"] = int(forced.get("outcome_horizon_updates", -1)) == 440
    checks["hard_negative_not_headroom"] = forced.get("hard_negative_counts_as_headroom") is False

    safety = prereg.get("safety_measurement_v2") or {}
    checks["contact_threshold_unchanged"] = float(safety.get("external_collider_hard_fail_threshold_n", -1.0)) == 0.2
    checks["physics_step_contact_sampling"] = safety.get("sample_every_physics_step") is True
    checks["all_collider_classes"] = set(safety.get("required_counterpart_classes") or []) == {
        "StaticScene",
        "other_world",
        "robot_collider",
    }
    checks["aggregate_not_sole_collision_gate"] = (
        safety.get("unfiltered_aggregate_force_role") == "diagnostic_telemetry_not_sole_collision_predicate"
    )

    visual = prereg.get("visual_integrity") or {}
    visual_runner = _resolve(str(visual.get("runtime_runner") or ""))
    checks["visual_runner_hash"] = visual_runner.is_file() and _sha(visual_runner) == str(
        visual.get("runtime_runner_sha256") or ""
    )
    checks["visual_clearance_075"] = float(visual.get("rendered_root_pairwise_min_3d_m", -1.0)) == 0.75
    checks["zero_visual_penetration"] = int(visual.get("accepted_city_penetration_count", -1)) == 0 and int(
        visual.get("post_guard_visual_violation_count", -1)
    ) == 0
    checks["video_gate_required"] = visual.get("video_export_requires_visual_gate") is True
    checks["frozen_e8g_unchanged"] = _sha(FROZEN_E8G) == FROZEN_E8G_SHA256

    historical_hits = _historical_seed_hits(set(seeds), prereg_path)
    diagnostics["historical_seed_hits"] = historical_hits
    checks["fresh_seed_block_absent_from_prior_c2"] = not historical_hits

    micro = prereg.get("micro_gate") or {}
    checks["effect_thresholds_preserved"] = (
        float(micro.get("minimum_positive_seed_fraction", -1.0)) == 0.75
        and float(micro.get("minimum_median_best_executed_useful_delta_confirmed_u440", -1.0)) == 1.0
        and micro.get("require_safety_noninferiority") is True
        and micro.get("require_visual_integrity") is True
    )
    checks["permanent_stop_rule_present"] = "permanently downgrade" in str(
        (prereg.get("stop_rules") or {}).get("oracle_micro_failure") or ""
    )

    failed = [name for name, passed in checks.items() if not passed]
    return {
        "schema": "md_qd_swarm_t32_c2b_v2_preregistration_audit_v1",
        "preregistration": str(prereg_path),
        "preregistration_sha256": _sha(prereg_path),
        "passed": not failed,
        "gate_status": "pass_c2b_v2_preregistration" if not failed else "blocked_c2b_v2_preregistration",
        "check_count": len(checks),
        "error_count": len(failed),
        "failed_checks": failed,
        "checks": checks,
        "diagnostics": diagnostics,
        "execution_permission": "fresh_target_generation_and_actoroff_only" if not failed else None,
        "forced_oracle_permission": False,
        "training_permission": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preregistration", default=str(DEFAULT_PREREG))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    payload = audit(Path(args.preregistration).resolve())
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
