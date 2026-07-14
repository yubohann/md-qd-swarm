"""Build the immutable C2d short-horizon-screened forced-oracle preregistration."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
MACHINE = PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"
BEHAVIOR = PLAN / "T32_BEHAVIOR_PRESSURE_CONTRACT_2026-07-11.json"
C2C_PREREG = PLAN / "T32_C2C_VALUE_STUDY_PREREGISTRATION_2026-07-11.json"
C2C_CALIBRATION = ROOT / "paper_notes/t32_c2c_development_u440_9264_9265_20260711/c2c_value_calibration.json"
C2C_U440 = ROOT / "paper_notes/t32_c2c_development_u440_9264_9265_20260711/runs/c2c_value_long_parallel_summary.json"
SUPERSEDED_V1 = PLAN / "T32_C2D_RACING_ORACLE_PREREGISTRATION_2026-07-11.json"
OUTPUT = PLAN / "T32_C2D_RACING_ORACLE_PREREGISTRATION_V2_2026-07-11.json"
SCHEMA = "md_qd_swarm_t32_c2d_racing_oracle_preregistration_v2"


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def source(path: Path) -> dict[str, Any]:
    return {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(path)}


def build() -> dict[str, Any]:
    for path in (MACHINE, BEHAVIOR, C2C_PREREG, C2C_CALIBRATION, C2C_U440):
        if not path.is_file():
            raise ValueError(f"required source missing: {path}")
    calibration = read(C2C_CALIBRATION)
    u440 = read(C2C_U440)
    if calibration.get("gate_status") != "fail_candidate_long_horizon_value_calibration":
        raise ValueError("C2d requires the frozen C2c value-calibration failure")
    if u440.get("gate_status") != "pass_c2c_development_u440_execution":
        raise ValueError("C2d requires complete C2c development labels")
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "study_id": "t32_c2d_short_horizon_screened_forced_oracle_g0t1_train_innerdev_20260711",
        "scenario_cell_id": "G0T1",
        "combination_id": "rl_hypothesis",
        "split": "train256/train_innerdev32",
        "motivation": {
            "c2c_value_calibration_failed": True,
            "c2c_oof_mae_u440": calibration["metrics"]["oof_mae_u440"],
            "c2c_oof_spearman": calibration["metrics"]["oof_spearman"],
            "c2c_interval_coverage_90": calibration["metrics"]["interval_coverage_90"],
            "c2c_positive_precision_delta_u220": calibration["metrics"]["positive_precision_for_delta_u220_gt_zero"],
            "scientific_pivot": "separate forced-oracle headroom proof from learned selector/value-model calibration",
        },
        "seed_allocation": {
            "fresh_c2d_confirmation": [2026079241, 2026079242, 2026079245, 2026079247],
            "disjoint_from_c2b_c2c": True,
            "no_prior_live_outcomes": True,
            "validation64_allowed": False,
            "blind128_allowed": False,
        },
        "u220_screen": {
            "actions_per_seed": 7,
            "composition": "same_state_default_plus_six_source_public_feature_diverse_candidates",
            "selection_forbidden_inputs": ["candidate_rank", "f9_proxy_role", "hidden_target_coordinates", "validation64", "blind128"],
            "outcome_horizon_updates": 220,
            "row_timeout_sec": 4200,
            "row_cap": 28,
            "role": "bounded_counterfactual_screen_only_not_deployable_selector_not_rl",
        },
        "u440_confirm": {
            "actions_per_seed": 4,
            "composition": ["same_state_default", "top_delta_u220_1", "top_delta_u220_2", "source_diverse_third"],
            "top_order": ["delta_confirmed_u220_desc", "delta_confirmed_u120_desc", "action_id_asc"],
            "source_diverse_third_rule": "among remaining candidates maximize new source count then public-feature distance then delta-U220 then action-id",
            "outcome_horizon_updates": 440,
            "row_timeout_sec": 7200,
            "row_cap": 16,
            "primary_outcome": "best_nondefault_minus_default_confirmed_u440",
            "required_positive_seed_count": 3,
            "minimum_positive_seed_fraction": 0.75,
            "minimum_median_best_delta_u440": 0.0,
            "visual_integrity_required": True,
            "external_collider_max_force_n": 0.2,
            "safety_noninferiority_required": True,
            "execution_order": "one_complete_four-row_seed_slate_at_a_time_with_four_way_parallelism",
            "early_futility": {
                "mandatory_after_complete_seed_count": 2,
                "stop_when_maximum_achievable_positive_seed_count_below_required": True,
            },
        },
        "permissions": {
            "fresh_static": True,
            "actoroff_candidate_set_collection": True,
            "u220_screen": True,
            "u440_confirm": False,
            "u440_confirm_unlock": "pass_c2d_u220_screen_execution_and_manifest_construction",
            "c3_training": False,
            "c3_training_unlock": "pass_c2d_forced_oracle_headroom",
            "c4_training": False,
            "c5_archive": False,
            "paper_main_table": False,
        },
        "stop_rules": [
            "Never reopen the failed C2c value-model confirmation seeds 2026079266-2026079269 for C2c.",
            "Do not call U220 racing a learned selector, RL policy, deployable planner or paper method.",
            "Do not change candidate sources, seed block, U440 gate or selection order after any C2d outcome is observed.",
            "After two complete U440 seed slates, terminate when 3-of-4 becomes mathematically unreachable.",
            "If C2d fails, do not start C3/C4; diagnose CandidateSet and long-horizon opportunity again.",
        ],
        "sources": {
            "machine_contract": source(MACHINE),
            "behavior_pressure_contract": source(BEHAVIOR),
            "c2c_preregistration": source(C2C_PREREG),
            "c2c_value_calibration": {**source(C2C_CALIBRATION), "payload_sha256": calibration["payload_sha256"]},
            "c2c_u440_execution": source(C2C_U440),
            "superseded_c2d_v1": {
                **source(SUPERSEDED_V1),
                "status": "invalidated_pre_runtime_two_seeds_outside_train256",
                "invalid_seeds": [2026079272, 2026079273],
                "runtime_outcomes_observed": False,
            },
        },
        "claim_boundary": "C2d is a fresh train-innerdev forced-candidate oracle. A pass proves bounded CandidateSet headroom and permits a separately registered C3 return-supervised study; it is not RL, QD closure, synergy, validation64, blind128 or main-table evidence.",
    }
    payload["payload_sha256"] = canonical(payload)
    return payload


def validate(path: Path) -> list[str]:
    errors: list[str] = []
    try:
        payload = read(path)
    except Exception as exc:
        return [str(exc)]
    if payload.get("schema") != SCHEMA:
        errors.append("wrong schema")
    copy = dict(payload)
    stored = str(copy.pop("payload_sha256", ""))
    if stored != canonical(copy):
        errors.append("payload sha mismatch")
    if list(payload.get("seed_allocation", {}).get("fresh_c2d_confirmation") or []) != [2026079241, 2026079242, 2026079245, 2026079247]:
        errors.append("seed block mismatch")
    if int(payload.get("u220_screen", {}).get("row_cap", 0)) != 28 or int(payload.get("u440_confirm", {}).get("row_cap", 0)) != 16:
        errors.append("resource cap mismatch")
    if int(payload.get("u440_confirm", {}).get("required_positive_seed_count", 0)) != 3:
        errors.append("scientific gate mismatch")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--output", default=str(OUTPUT))
    validate_parser = sub.add_parser("validate")
    validate_parser.add_argument("--preregistration", default=str(OUTPUT))
    args = parser.parse_args()
    if args.command == "build":
        output = Path(args.output).resolve()
        if output.exists():
            raise SystemExit("refusing to overwrite C2d preregistration")
        payload = build()
        output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"status": "pass_c2d_preregistration", "path": str(output), "payload_sha256": payload["payload_sha256"]}, sort_keys=True))
        return 0
    errors = validate(Path(args.preregistration).resolve())
    print(json.dumps({"status": "pass" if not errors else "fail", "errors": errors}, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
