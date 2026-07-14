"""Build or validate the fail-closed C2c value-study preregistration.

C2c is a new study, not a retry of the failed proxy-ranked C2b slate.  It uses
two fresh train-innerdev development seeds to collect short/long-horizon value
labels and four disjoint confirmation seeds for the only live headroom gate.
Validation64 and blind128 are forbidden.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
MACHINE = PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"
BEHAVIOR = PLAN / "T32_BEHAVIOR_PRESSURE_CONTRACT_2026-07-11.json"
CURRENT = PLAN / "CURRENT_STATUS.json"

SCHEMA = "md_qd_swarm_t32_c2c_value_study_preregistration_v1"
DEFAULT_OUTPUT = PLAN / "T32_C2C_VALUE_STUDY_PREREGISTRATION_2026-07-11.json"
HISTORICAL_VALUE_SEEDS = [2026079260, 2026079261, 2026079262]
DEVELOPMENT_SEEDS = [2026079264, 2026079265]
CONFIRMATION_SEEDS = [2026079266, 2026079267, 2026079268, 2026079269]


class ContractError(ValueError):
    pass


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _source(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ContractError(f"required source is missing: {path}")
    return {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha(path)}


def _innerdev(machine: dict[str, Any]) -> set[int]:
    split = dict(machine.get("split_contract") or machine.get("splits") or {})
    values = dict(split.get("train_partition") or {}).get("inner_dev_seeds")
    if values is None:
        values = split.get("inner_dev_seeds")
    if values is None:
        values = dict(machine.get("train_split") or {}).get("inner_dev_seeds")
    if values is None:
        # Current contract stores these below split_contract.train256.
        for value in machine.values():
            if isinstance(value, dict) and "inner_dev_seeds" in value:
                values = value["inner_dev_seeds"]
                break
    return {int(value) for value in list(values or [])}


def _outcome_seed_mentions(seed: int) -> list[str]:
    """Return only completed/live outcome artifacts mentioning a proposed fresh seed.

    Static manifests and actor-off construction artifacts are intentionally not
    searched: they do not consume a confirmation seed.  A C2/C3 live result,
    closed-loop label, or value confirmation artifact does.
    """
    needles = ("live_result.json", "closed_loop_return_labels.jsonl", "value_confirmation", "c2b_micro_gate.json")
    found: list[str] = []
    for path in (ROOT / "paper_notes").rglob("*"):
        if not path.is_file() or not any(token in path.name for token in needles):
            continue
        try:
            if str(seed) in path.read_text(encoding="utf-8-sig", errors="ignore"):
                found.append(str(path.relative_to(ROOT)).replace("\\", "/"))
        except OSError:
            continue
    return found


def build() -> dict[str, Any]:
    machine = _read(MACHINE)
    behavior = _read(BEHAVIOR)
    current = _read(CURRENT)
    innerdev = _innerdev(machine)
    all_new = DEVELOPMENT_SEEDS + CONFIRMATION_SEEDS
    if not innerdev or not set(all_new).issubset(innerdev):
        raise ContractError("C2c seeds must all belong to frozen train_innerdev32")
    if set(HISTORICAL_VALUE_SEEDS) & set(all_new):
        raise ContractError("historical value seeds overlap new C2c seeds")
    if set(DEVELOPMENT_SEEDS) & set(CONFIRMATION_SEEDS):
        raise ContractError("C2c development and confirmation seeds overlap")
    if int(dict(current.get("preregistration_status") or {}).get("validation64_use_count", -1)) != 0:
        raise ContractError("validation64 was already consumed; C2c refuses to proceed")
    if int(dict(current.get("preregistration_status") or {}).get("blind128_use_count", -1)) != 0:
        raise ContractError("blind128 was already consumed; C2c refuses to proceed")
    freshness_errors = {str(seed): _outcome_seed_mentions(seed) for seed in all_new}
    freshness_errors = {seed: paths for seed, paths in freshness_errors.items() if paths}
    if freshness_errors:
        raise ContractError(f"proposed C2c fresh seeds already have outcome artifacts: {freshness_errors}")

    registry = dict(behavior.get("combination_registry") or {})
    rl = dict(registry.get("rl_hypothesis") or {})
    if rl.get("scenario_cell_id") != "G0T1" or rl.get("actoroff_micro_probe_allowed") is not True:
        raise ContractError("current behavior contract does not authorize bounded G0T1 actor-off construction")
    c2b = dict(dict(current.get("c2_oracle_authority") or {}).get("c2b_slate_micro") or {})
    if c2b.get("gate_status") != "fail_c2b_micro_futility_mathematically_unreachable":
        raise ContractError("C2c requires the terminal C2b futility artifact")

    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "study_id": "t32_c2c_value_racing_g0t1_train_innerdev_20260711",
        "study_role": "train_side_method_r_value_repair_not_c2b_retry",
        "scenario_cell_id": "G0T1",
        "combination_id": "rl_hypothesis",
        "split": "train256/train_innerdev32",
        "sources": {
            "machine_contract": _source(MACHINE),
            "behavior_pressure_contract": _source(BEHAVIOR),
            "current_status_at_preregistration": _source(CURRENT),
        },
        "seed_allocation": {
            "historical_completed_value_development_only": HISTORICAL_VALUE_SEEDS,
            "fresh_development_race": DEVELOPMENT_SEEDS,
            "fresh_confirmation": CONFIRMATION_SEEDS,
            "pairwise_disjoint": True,
            "validation64_allowed": False,
            "blind128_allowed": False,
        },
        "development_race": {
            "decision_context": "runtime_retask",
            "decision_update_index": 24,
            "default_actions_per_seed": 1,
            "nondefault_actions_per_seed": 6,
            "selection": "source_signature_plus_public_feature_farthest_first_without_candidate_rank_or_f9_semantics",
            "short_horizon_updates": 220,
            "short_horizon_primary": "delta_confirmed_u220_vs_same_state_default",
            "long_horizon_subset_per_seed": 3,
            "long_horizon_subset_rule": "default_plus_top2_positive_delta_u220_plus_one_source_diverse_uncertainty_probe",
            "long_horizon_updates": 440,
            "development_claim": "value_model_development_only",
        },
        "value_model": {
            "input": "public_candidate_feature_106_only",
            "forbidden_inputs": [
                "candidate_rank",
                "f9_proxy_role",
                "hidden_target_coordinates",
                "validation64_outcomes",
                "blind128_outcomes",
            ],
            "target": "delta_confirmed_u440_vs_same_state_default",
            "grouping_unit": "base_seed",
            "oof_protocol": "leave_one_seed_out",
            "uncertainty": "seed_block_bootstrap_ensemble",
            "confidence_z": 1.645,
            "selection_requires_positive_lcb": True,
            "calibration_gates": {
                "minimum_complete_seed_groups": 5,
                "maximum_oof_mae_u440": 1.5,
                "minimum_oof_spearman": 0.20,
                "minimum_interval_coverage_90": 0.75,
                "minimum_positive_precision_for_delta_u220_gt_zero": 0.60,
            },
        },
        "confirmation_micro": {
            "actions_per_seed": 3,
            "composition": "same_state_default_plus_two_positive_value_lcb_source_diverse_candidates",
            "outcome_horizon_updates": 440,
            "primary_outcome": "best_nondefault_minus_default_confirmed_u440",
            "required_positive_seed_count": 3,
            "planned_seed_count": 4,
            "minimum_positive_seed_fraction": 0.75,
            "minimum_median_best_delta_u440": 0.0,
            "safety_noninferiority_required": True,
            "visual_integrity_required": True,
            "external_collider_max_force_n": 0.20,
            "early_futility": {
                "enabled": True,
                "check_after_each_complete_seed_slate": True,
                "stop_when_maximum_achievable_positive_seed_count_below_required": True,
                "first_mandatory_review_after_complete_seed_count": 2,
            },
        },
        "resource_contract": {
            "maximum_parallel_isaac_processes": 4,
            "maximum_retries_per_row": 1,
            "development_short_horizon_row_cap": 14,
            "development_long_horizon_row_cap": 8,
            "confirmation_u440_row_cap": 12,
            "total_live_row_cap": 34,
            "row_outputs_must_be_isolated": True,
        },
        "permissions": {
            "static_and_actoroff_construction": True,
            "development_racing": True,
            "confirmation_live": False,
            "confirmation_live_unlock": "pass_candidate_long_horizon_value_calibration",
            "c3_training": False,
            "c4_training": False,
            "c5_archive": False,
            "paper_main_table": False,
        },
        "stop_rules": [
            "Never resume or reinterpret the failed C2b-v4 slate.",
            "If value calibration fails, stop before confirmation U440.",
            "If confirmation 3-of-4 becomes mathematically unreachable, stop remaining rows immediately.",
            "Do not change thresholds, seed blocks, CandidateSet sources or target manifests after outcomes are read.",
        ],
        "claim_boundary": (
            "C2c is a bounded train-innerdev mechanism repair. A pass may only re-establish candidate-value "
            "headroom and permit a separately registered C3 evidence study; it is not RL, QD closure, synergy, "
            "validation64, blind128 or paper-main evidence."
        ),
    }
    payload["payload_sha256"] = _canonical_sha(payload)
    return payload


def validate(path: Path) -> list[str]:
    errors: list[str] = []
    try:
        payload = _read(path)
    except Exception as exc:  # pragma: no cover - fail-closed CLI path
        return [f"cannot read preregistration: {exc}"]
    if payload.get("schema") != SCHEMA:
        errors.append("wrong schema")
    declared = str(payload.get("payload_sha256") or "")
    copy = dict(payload)
    copy.pop("payload_sha256", None)
    if declared != _canonical_sha(copy):
        errors.append("payload sha256 mismatch")
    allocation = dict(payload.get("seed_allocation") or {})
    if allocation.get("fresh_development_race") != DEVELOPMENT_SEEDS:
        errors.append("development seed block changed")
    if allocation.get("fresh_confirmation") != CONFIRMATION_SEEDS:
        errors.append("confirmation seed block changed")
    if allocation.get("validation64_allowed") is not False or allocation.get("blind128_allowed") is not False:
        errors.append("protected split permission changed")
    for name, source in dict(payload.get("sources") or {}).items():
        item = dict(source or {})
        source_path = ROOT / str(item.get("path") or "")
        if not source_path.is_file() or _sha(source_path) != item.get("sha256"):
            errors.append(f"bound source stale: {name}")
    if dict(payload.get("permissions") or {}).get("confirmation_live") is not False:
        errors.append("preregistration may not directly unlock confirmation live execution")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_build = sub.add_parser("build")
    p_build.add_argument("--output", default=str(DEFAULT_OUTPUT))
    p_validate = sub.add_parser("validate")
    p_validate.add_argument("--preregistration", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    if args.command == "build":
        output = Path(args.output).resolve()
        payload = build()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"status": "pass_c2c_value_study_preregistration", "output": str(output), "payload_sha256": payload["payload_sha256"]}, sort_keys=True))
        return 0
    path = Path(args.preregistration).resolve()
    errors = validate(path)
    print(json.dumps({"status": "pass" if not errors else "fail", "errors": errors, "path": str(path)}, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
