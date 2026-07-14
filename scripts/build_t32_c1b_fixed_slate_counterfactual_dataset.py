"""Build C1b proxy warm-start rows on descriptor-invariant CandidateSets.

The input is a descriptor activation JobManifest whose completed rows expose
public CandidateSet features.  For each seed, the lowest-token completed row is
the frozen slate.  Every descriptor is rescored on that exact slate by the
existing descriptor cell-ranker teacher.  The output is C1/L1 proxy data only;
it is never a substitute for C3 closed-loop return labels.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import torch

from build_t32_candidate_action_dataset import _feature_names
from train_t32_descriptor_cell_ranker import RankerConfig, T32DescriptorCellRanker


SCHEMA = "md_qd_swarm_t32_c1b_fixed_slate_counterfactual_dataset_v1"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _semantic_action_id(value: Any) -> str:
    return "|".join(
        "d*" if re.fullmatch(r"d-?\d+", part) else part
        for part in str(value or "").split("|")
    )


def _load_ranker(path: Path, device: torch.device) -> T32DescriptorCellRanker:
    payload = torch.load(path, map_location=device, weights_only=False)
    contract = dict(payload.get("contract") or {})
    cfg = dict(contract.get("config") or {})
    model = T32DescriptorCellRanker(
        RankerConfig(
            desc_dim=int(cfg.get("desc_dim", 8)),
            cell_feature_dim=int(cfg.get("cell_feature_dim", 15)),
            hidden_dim=int(cfg.get("hidden_dim", 192)),
        )
    ).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return model


def _completed_gate(job: dict[str, Any]) -> dict[str, Any] | None:
    path = Path(str(job["output_dir"])).resolve() / "gate_decision.json"
    if not path.is_file():
        return None
    gate = _read_json(path)
    return gate if str(gate.get("gate_status") or "") == "matrix_row_complete" else None


def _feature_index(names: list[str], name: str) -> int:
    try:
        return names.index(name)
    except ValueError as exc:
        raise ValueError(f"Required 106-D candidate feature is missing: {name}") from exc


def build(manifest_path: Path, output_dir: Path, device_name: str) -> dict[str, Any]:
    manifest = _read_json(manifest_path)
    checkpoint = Path(
        str(manifest["input_artifacts"]["descriptor_cell_ranker_checkpoint"]["path"])
    ).resolve()
    device = torch.device(device_name if device_name == "cpu" or torch.cuda.is_available() else "cpu")
    ranker = _load_ranker(checkpoint, device)
    names = list(_feature_names())
    candidate_cell_start = _feature_index(names, "candidate_cell_feature_00")
    candidate_cell_end = candidate_cell_start + int(ranker.config.cell_feature_dim)
    start_distance_index = _feature_index(names, "candidate_start_distance_norm")
    unobserved_index = _feature_index(names, "candidate_unobserved_priority")
    heuristic_score_index = _feature_index(names, "heuristic_default_score")

    completed: dict[int, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for raw_job in list(manifest.get("jobs") or []):
        job = dict(raw_job)
        gate = _completed_gate(job)
        if gate is not None:
            completed[int(job["seed"])].append((int(job["descriptor_token_index"]), gate))

    output_rows: list[dict[str, Any]] = []
    blocks: list[dict[str, Any]] = []
    for seed, token_gates in sorted(completed.items()):
        token_gates.sort(key=lambda item: item[0])
        if len(token_gates) < 2:
            continue
        anchor_token, anchor_gate = token_gates[0]
        anchor_contract = dict(anchor_gate.get("candidate_set_contract") or {})
        anchor_candidates = [dict(item) for item in list(anchor_contract.get("candidate_actions") or [])]
        feature_rows = [
            list(item.get("features", item.get("candidate_feature", [])) or [])
            for item in anchor_candidates
        ]
        if not anchor_candidates or any(len(row) != len(names) for row in feature_rows):
            raise ValueError(f"Seed {seed} anchor CandidateSet does not satisfy the 106-D feature ABI")
        semantic_actions = [_semantic_action_id(item.get("action_id", "")) for item in anchor_candidates]
        semantic_slate_hash = hashlib.sha256(
            json.dumps(
                {"actions": semantic_actions, "features": feature_rows},
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:16]
        anchor_heuristic = _semantic_action_id(anchor_contract.get("heuristic_default_action_id", ""))
        heuristic_index = semantic_actions.index(anchor_heuristic) if anchor_heuristic in semantic_actions else max(
            range(len(feature_rows)), key=lambda index: float(feature_rows[index][heuristic_score_index])
        )
        cell_features = torch.tensor(
            [row[candidate_cell_start:candidate_cell_end] for row in feature_rows],
            dtype=torch.float32,
            device=device,
        )
        labels: set[str] = set()
        for token, gate in token_gates:
            desc = [float(value) for value in list(gate.get("actor_input_descriptor") or [])]
            if len(desc) != int(ranker.config.desc_dim):
                raise ValueError(f"Seed {seed} token {token} has invalid descriptor length {len(desc)}")
            with torch.no_grad():
                logits = ranker(
                    torch.tensor(desc, dtype=torch.float32, device=device).unsqueeze(0),
                    cell_features,
                )[0]
            lo = float(logits.min().detach().cpu())
            hi = float(logits.max().detach().cpu())
            denom = max(1.0e-6, hi - lo)
            conditioned = [float((value - lo) / denom) for value in logits.detach().cpu().tolist()]
            candidates: list[dict[str, Any]] = []
            for index, (candidate, features, ranker_score) in enumerate(
                zip(anchor_candidates, feature_rows, conditioned)
            ):
                enriched = dict(candidate)
                enriched["action_id"] = re.sub(r"\|d-?\d+\|", f"|d{token}|", str(candidate.get("action_id", "")), count=1)
                enriched["candidate_feature"] = [float(value) for value in features]
                enriched.pop("features", None)
                cost = max(0.0, min(1.0, float(features[start_distance_index])))
                unobserved = max(0.0, min(1.0, float(features[unobserved_index])))
                proxy = float(ranker_score * (1.0 - 0.30 * cost) * (0.70 + 0.30 * unobserved))
                enriched["proxy_teacher_score"] = proxy
                enriched["teacher_score"] = proxy
                enriched["fixed_slate_descriptor_cell_ranker_score"] = float(ranker_score)
                enriched["target_coordinates_used"] = False
                candidates.append(enriched)
            label_index = max(
                range(len(candidates)),
                key=lambda index: (
                    float(candidates[index]["proxy_teacher_score"]),
                    float(feature_rows[index][heuristic_score_index]),
                    -index,
                ),
            )
            label_id = str(candidates[label_index]["action_id"])
            labels.add(_semantic_action_id(label_id))
            output_rows.append(
                {
                    "schema": "md_qd_swarm_t32_candidate_action_decision_v1",
                    "label_level": "L1_fixed_slate_proxy_warm_start",
                    "training_stage_allowed": "C1b_fixed_slate_proxy_warm_start_only",
                    "closed_loop_return_label": False,
                    "true_rl_label": False,
                    "teacher_source": "descriptor_cell_ranker_fixed_slate_counterfactual",
                    "proxy_teacher_score_source": "descriptor_cell_ranker_fixed_slate_counterfactual",
                    "policy_may_load_this_sample": False,
                    "planner_may_load_this_sample": False,
                    "hidden_target_coordinates_redacted": True,
                    "public_manifest": str(gate.get("public_manifest") or anchor_gate.get("public_manifest") or ""),
                    "layout_seed": seed,
                    "decision_context": str(anchor_contract.get("decision_context") or "initial_route_start"),
                    "decision_update_index": int(anchor_gate.get("candidate_action_decision_update_index", 0) or 0),
                    "runtime_observed_cell_count": 0,
                    "public_state_hash": str(anchor_contract.get("public_state_hash") or anchor_gate.get("public_state_hash") or ""),
                    "density_descriptor_pool_index": token,
                    "desc_prime": desc,
                    "desc_prime_hash": hashlib.sha256(json.dumps(desc).encode("utf-8")).hexdigest()[:16],
                    "candidate_set_hash": semantic_slate_hash,
                    "candidate_set_join_key_source": "fixed_semantic_slate_hash",
                    "candidate_action_count": len(candidates),
                    "candidate_action_sources": sorted(
                        {str(source) for item in candidates for source in list(item.get("candidate_sources") or [])}
                    ),
                    "candidate_actions": candidates,
                    "candidate_feature_names": names,
                    "candidate_feature_dim": len(names),
                    "heuristic_default_action_index": heuristic_index,
                    "heuristic_default_action_id": str(candidates[heuristic_index]["action_id"]),
                    "label_action_index": label_index,
                    "label_action_id": label_id,
                    "label_proxy_teacher_score": float(candidates[label_index]["proxy_teacher_score"]),
                    "fixed_slate_anchor_token": anchor_token,
                    "fixed_slate_counterfactual": True,
                    "claim_boundary": [
                        "Candidate identities, order and features are fixed across descriptor tokens within the seed.",
                        "Labels are cell-ranker proxy warm-start targets, not closed-loop return labels or RL.",
                    ],
                }
            )
        blocks.append(
            {
                "seed": seed,
                "anchor_token": anchor_token,
                "descriptor_count": len(token_gates),
                "candidate_count": len(anchor_candidates),
                "semantic_slate_hash": semantic_slate_hash,
                "distinct_label_count": len(labels),
                "label_changes_with_descriptor": len(labels) > 1,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "candidate_action_decisions.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    label_change_blocks = sum(1 for block in blocks if bool(block["label_changes_with_descriptor"]))
    distinct_slate_count = len({str(block["semantic_slate_hash"]) for block in blocks})
    report = {
        "schema": SCHEMA,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "job_manifest": str(manifest_path),
        "job_manifest_sha256": _sha256(manifest_path),
        "descriptor_cell_ranker_checkpoint": str(checkpoint),
        "descriptor_cell_ranker_checkpoint_sha256": _sha256(checkpoint),
        "output_jsonl": str(jsonl_path.resolve()),
        "output_jsonl_sha256": _sha256(jsonl_path),
        "completed_seed_block_count": len(blocks),
        "row_count": len(output_rows),
        "label_changing_seed_block_count": label_change_blocks,
        "distinct_semantic_slate_count": distinct_slate_count,
        "blocks": blocks,
        "gate_checks": {
            "at_least_four_seed_blocks": len(blocks) >= 4,
            "at_least_32_rows": len(output_rows) >= 32,
            "at_least_two_label_changing_blocks": label_change_blocks >= 2,
            "at_least_four_distinct_semantic_slates": distinct_slate_count >= 4,
            "feature_abi_106": len(names) == 106,
        },
        "gate_status": "pass" if len(blocks) >= 4 and len(output_rows) >= 32 and label_change_blocks >= 2 and distinct_slate_count >= 4 and len(names) == 106 else "fail_or_incomplete",
        "allowed_claim": "C1b_fixed_slate_proxy_warm_start_dataset_only",
        "retrain_permission": False,
        "c3_permission": False,
    }
    _write_json(output_dir / "dataset_report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    report = build(Path(args.job_manifest).resolve(), Path(args.output_dir).resolve(), str(args.device))
    print(json.dumps({key: report[key] for key in ("gate_status", "completed_seed_block_count", "row_count", "label_changing_seed_block_count")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
