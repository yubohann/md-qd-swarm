"""CPU-only falsification smoke for the C2c long-horizon value slate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.candidate_value_slate import (  # noqa: E402
    CandidateValueContractError,
    PASS_CALIBRATION,
    VALUE_SCHEMA,
    VALUE_TARGET,
    ValueSlateConfig,
    select_value_diverse_slate,
)


MODEL_SHA = "a" * 64


def candidate(action_id: str, rank: int, mean: float, std: float, source: str) -> dict:
    return {
        "action_id": action_id,
        "candidate_rank": rank,
        "candidate_sources": [source],
        "f9_proxy_risk_pair_role": (
            "higher_proxy_risk_member" if action_id == "high_value_bad_rank" else "none"
        ),
        "long_horizon_value": {
            "schema": VALUE_SCHEMA,
            "prediction_target": VALUE_TARGET,
            "prediction_mean_delta_u440": mean,
            "prediction_std_delta_u440": std,
            "prediction_lcb_delta_u440": mean - 1.645 * std,
            "model_sha256": MODEL_SHA,
            "training_split": "train256/train_fit224",
            "oof_prediction": True,
            "confirmation_seed_disjoint": True,
            "calibration_gate_status": PASS_CALIBRATION,
        },
    }


def must_reject(rows: list[dict], reason: str) -> None:
    try:
        select_value_diverse_slate(
            rows,
            default_action_id="default",
            config=ValueSlateConfig(nondefault_count=2),
        )
    except CandidateValueContractError:
        return
    raise AssertionError(f"C2c selector accepted forbidden case: {reason}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output")
    args = parser.parse_args()
    default = {"action_id": "default", "candidate_rank": 0, "candidate_sources": ["default"]}
    rows = [
        default,
        candidate("low_value_good_rank", 1, 0.8, 0.2, "source_a"),
        candidate("high_value_bad_rank", 99, 2.0, 0.2, "source_b"),
        candidate("third", 2, 1.2, 0.2, "source_c"),
    ]
    slate = select_value_diverse_slate(
        rows,
        default_action_id="default",
        config=ValueSlateConfig(nondefault_count=2),
    )
    assert slate["selected_action_ids"] == ["default", "high_value_bad_rank", "third"]
    assert slate["candidate_rank_used_for_selection"] is False
    assert slate["f9_proxy_role_used_for_value"] is False
    assert slate["live_execution_permission"] is False

    not_oof = json.loads(json.dumps(rows))
    not_oof[1]["long_horizon_value"]["oof_prediction"] = False
    must_reject(not_oof, "non-OOF prediction")
    validation_leak = json.loads(json.dumps(rows))
    validation_leak[1]["long_horizon_value"]["training_split"] = "validation64"
    must_reject(validation_leak, "validation64 leakage")
    mixed_models = json.loads(json.dumps(rows))
    mixed_models[1]["long_horizon_value"]["model_sha256"] = "b" * 64
    must_reject(mixed_models, "mixed value models")
    inconsistent_lcb = json.loads(json.dumps(rows))
    inconsistent_lcb[1]["long_horizon_value"]["prediction_lcb_delta_u440"] = 99.0
    must_reject(inconsistent_lcb, "inconsistent uncertainty bound")

    artifact = {
        "schema": "md_qd_swarm_t32_c2c_value_slate_smoke_v1",
        "status": "pass_c2c_value_slate_construction_smoke",
        "slate": slate,
        "checks": [
            "candidate_rank_ignored",
            "proxy_role_has_no_value_semantics",
            "higher_value_bad_rank_selected",
            "source_diversity",
            "oof_required",
            "validation64_rejected",
            "single_model_required",
            "uncertainty_lcb_recomputed",
            "no_live_or_training_unlock",
        ],
        "claim_boundary": "CPU construction smoke only; no Isaac rollout, oracle pass, C3, C4 or C5 permission.",
    }
    if args.output:
        output = Path(args.output)
        if not output.is_absolute():
            output = ROOT / output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(artifact, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
