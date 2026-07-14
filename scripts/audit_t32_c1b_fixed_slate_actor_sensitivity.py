"""Audit a C1b Actor on diverse descriptor-invariant CandidateSet blocks.

This is an offline selector diagnostic.  It can authorize a later live
fixed-slate replay smoke, but never formal descriptor causality, C3/C4, or a
QD-score.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_t32_fixed_slate_actor_sensitivity import (  # noqa: E402
    _authority_strength,
    _load_actor,
    _max_pairwise_centered_logit_rms,
    _pool_diversity,
)
from scripts.train_t32_descriptor_candidate_actor import _semantic_action_id  # noqa: E402
from method.t32_qd_rl.theory_contracts import blend_candidate_logits  # noqa: E402


SCHEMA = "md_qd_swarm_t32_c1b_diverse_fixed_slate_actor_sensitivity_v1"


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"JSONL line {line_no} is not an object")
            rows.append(value)
    return rows


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def audit(
    *,
    dataset_report_path: Path,
    training_report_path: Path,
    device_name: str,
    min_blocks: int,
    min_sensitive_blocks: int,
    min_sensitive_fraction: float,
) -> dict[str, Any]:
    dataset_report = read_json(dataset_report_path)
    training_report = read_json(training_report_path)
    if dataset_report.get("gate_status") != "pass_c1b_diverse_fixed_slate_proxy_dataset":
        raise ValueError("source C1b fixed-slate dataset did not pass")
    dataset_path = Path(str(dataset_report["output_jsonl"])).resolve()
    if not dataset_path.is_file() or str(dataset_report.get("output_jsonl_sha256")) != sha(dataset_path):
        raise ValueError("source C1b dataset hash is stale")
    checkpoint = Path(str(training_report["trained_checkpoint"])).resolve()
    if not checkpoint.is_file():
        raise ValueError("trained Actor checkpoint is missing")
    if str(training_report.get("training_mode")) != "warm_start" or bool(
        training_report.get("closed_loop_return_dataset_used")
    ):
        raise ValueError("this auditor accepts C1b proxy warm-start only")

    device = torch.device(device_name if device_name == "cpu" or torch.cuda.is_available() else "cpu")
    actor, checkpoint_contract = _load_actor(checkpoint, device)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(dataset_path):
        if not bool(row.get("fixed_slate_counterfactual")):
            raise ValueError("dataset contains a non-fixed-slate row")
        grouped[str(row.get("candidate_set_hash") or "")].append(row)

    blocks: list[dict[str, Any]] = []
    for candidate_set_hash, rows in sorted(grouped.items()):
        if not candidate_set_hash:
            blocks.append({"candidate_set_hash": candidate_set_hash, "error": "missing_candidate_set_hash"})
            continue
        rows.sort(key=lambda row: int(row.get("density_descriptor_pool_index", -1)))
        anchor_candidates = [dict(value) for value in list(rows[0].get("candidate_actions") or [])]
        anchor_payload = [
            {
                "action_id": _semantic_action_id(candidate.get("action_id", "")),
                "features": [round(float(value), 8) for value in list(candidate.get("candidate_feature") or [])],
            }
            for candidate in anchor_candidates
        ]
        fixed = True
        for row in rows[1:]:
            payload = [
                {
                    "action_id": _semantic_action_id(candidate.get("action_id", "")),
                    "features": [round(float(value), 8) for value in list(candidate.get("candidate_feature") or [])],
                }
                for candidate in list(row.get("candidate_actions") or [])
            ]
            fixed = fixed and payload == anchor_payload
        features = [list(candidate.get("candidate_feature") or []) for candidate in anchor_candidates]
        if not fixed or not anchor_candidates or any(len(values) != actor.config.candidate_feature_dim for values in features):
            blocks.append({"candidate_set_hash": candidate_set_hash, "error": "candidate_slate_or_feature_abi_changed"})
            continue
        feature_tensor = torch.tensor(features, dtype=torch.float32, device=device).unsqueeze(0)
        mask = torch.ones((1, len(features)), dtype=torch.bool, device=device)
        heuristic = [
            float(candidate.get("heuristic_default_score", candidate.get("heuristic_score", 0.0)))
            for candidate in anchor_candidates
        ]
        diversity = _pool_diversity(anchor_candidates)
        actor_logits_by_token: list[list[float]] = []
        token_rows: list[dict[str, Any]] = []
        with torch.no_grad():
            for row in rows:
                descriptor = [float(value) for value in list(row.get("desc_prime") or [])]
                logits = actor(
                    torch.tensor(descriptor, dtype=torch.float32, device=device).unsqueeze(0),
                    feature_tensor,
                    mask,
                )[0].detach().cpu().tolist()
                pure_index = max(range(len(logits)), key=lambda index: float(logits[index]))
                blend = blend_candidate_logits(
                    heuristic_prior_logits=heuristic,
                    actor_delta_logits=logits,
                    desc_strength=_authority_strength(descriptor),
                    current_diversity=diversity,
                )
                blended_index = max(range(len(blend.final_logits)), key=lambda index: float(blend.final_logits[index]))
                actor_logits_by_token.append([float(value) for value in logits])
                token_rows.append(
                    {
                        "token": int(row.get("density_descriptor_pool_index", -1)),
                        "pure_actor_selected_index": pure_index,
                        "pure_actor_selected_action_id": str(anchor_candidates[pure_index].get("action_id") or ""),
                        "blended_selected_index": blended_index,
                        "blended_selected_action_id": str(anchor_candidates[blended_index].get("action_id") or ""),
                        "label_action_index": int(row.get("label_action_index", -1)),
                        "authority_alpha": float(blend.alpha),
                    }
                )
        pure_unique = len({int(row["pure_actor_selected_index"]) for row in token_rows})
        blended_unique = len({int(row["blended_selected_index"]) for row in token_rows})
        centered_rms = _max_pairwise_centered_logit_rms(actor_logits_by_token)
        blocks.append(
            {
                "candidate_set_hash": candidate_set_hash,
                "seed": int(rows[0].get("layout_seed", -1)),
                "decision_context": str(rows[0].get("decision_context") or ""),
                "decision_update_index": int(rows[0].get("decision_update_index", -1)),
                "descriptor_count": len(rows),
                "candidate_count": len(anchor_candidates),
                "pure_actor_unique_selection_count": pure_unique,
                "blended_unique_selection_count": blended_unique,
                "actor_centered_logit_max_pairwise_rms": centered_rms,
                "actor_logits_numerically_descriptor_sensitive": centered_rms > 1.0e-4,
                "actor_selection_descriptor_sensitive": pure_unique > 1,
                "blended_selector_descriptor_sensitive": blended_unique > 1,
                "heuristic_prior_suppresses_descriptor_response": pure_unique > 1 and blended_unique == 1,
                "tokens": token_rows,
            }
        )

    eligible = [block for block in blocks if "error" not in block and int(block["descriptor_count"]) == 8]
    sensitive = [block for block in eligible if bool(block["blended_selector_descriptor_sensitive"])]
    numerical = [block for block in eligible if bool(block["actor_logits_numerically_descriptor_sensitive"])]
    fraction = len(sensitive) / len(eligible) if eligible else 0.0
    checks = {
        "minimum_eligible_blocks": len(eligible) >= min_blocks,
        "minimum_blended_sensitive_blocks": len(sensitive) >= min_sensitive_blocks,
        "minimum_blended_sensitive_fraction": fraction >= min_sensitive_fraction,
        "all_eligible_blocks_numerically_sensitive": len(numerical) == len(eligible) and bool(eligible),
        "training_gate_passed": str(training_report.get("gate_status")) == "pass",
    }
    passed = all(checks.values())
    return {
        "schema": SCHEMA,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_report": str(dataset_report_path),
        "dataset_report_sha256": sha(dataset_report_path),
        "dataset_jsonl": str(dataset_path),
        "dataset_jsonl_sha256": sha(dataset_path),
        "training_report": str(training_report_path),
        "training_report_sha256": sha(training_report_path),
        "candidate_actor_checkpoint": str(checkpoint),
        "candidate_actor_checkpoint_sha256": sha(checkpoint),
        "checkpoint_allowed_claim": checkpoint_contract.get("allowed_claim"),
        "device": str(device),
        "eligible_block_count": len(eligible),
        "numerically_sensitive_block_count": len(numerical),
        "blended_sensitive_block_count": len(sensitive),
        "blended_sensitive_fraction": fraction,
        "thresholds": {
            "min_blocks": min_blocks,
            "min_sensitive_blocks": min_sensitive_blocks,
            "min_sensitive_fraction": min_sensitive_fraction,
        },
        "checks": checks,
        "blocks": blocks,
        "gate_status": (
            "pass_c1b_fixed_slate_actor_sensitivity_live_smoke_construction_only"
            if passed
            else "fail_c1b_fixed_slate_actor_sensitivity"
        ),
        "live_fixed_slate_smoke_construction_allowed": passed,
        "live_route_execution_performed": False,
        "formal_descriptor_causality_established": False,
        "formal_qd_archive_claim_unlocked": False,
        "c3_permission": False,
        "c4_permission": False,
        "claim_boundary": (
            "A pass demonstrates only that a C1b warm-start Actor can change its blended selection across descriptors "
            "on frozen train-side CandidateSets. Live matched-state route/behavior evidence remains required."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-report", required=True)
    parser.add_argument("--training-report", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--min-blocks", type=int, default=12)
    parser.add_argument("--min-sensitive-blocks", type=int, default=6)
    parser.add_argument("--min-sensitive-fraction", type=float, default=0.50)
    args = parser.parse_args()
    result = audit(
        dataset_report_path=Path(args.dataset_report).resolve(),
        training_report_path=Path(args.training_report).resolve(),
        device_name=str(args.device),
        min_blocks=int(args.min_blocks),
        min_sensitive_blocks=int(args.min_sensitive_blocks),
        min_sensitive_fraction=float(args.min_sensitive_fraction),
    )
    dump(Path(args.output).resolve(), result)
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "gate_status",
                    "eligible_block_count",
                    "blended_sensitive_block_count",
                    "blended_sensitive_fraction",
                )
            },
            sort_keys=True,
        )
    )
    return 0 if result["gate_status"].startswith("pass_") else 1


if __name__ == "__main__":
    raise SystemExit(main())
