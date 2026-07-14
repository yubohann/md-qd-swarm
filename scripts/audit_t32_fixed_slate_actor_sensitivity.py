"""Score every descriptor token on one frozen CandidateSet per seed.

This is a CPU/GPU diagnostic of selector sensitivity only. It never executes a
route and cannot establish descriptor causality. It separates three failure
modes cheaply: the Actor logits ignore desc_prime, the Actor changes but the
heuristic-prior blend suppresses it, or the blended selector changes on a truly
fixed feature slate and merits a later live forced-replay test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from train_t32_descriptor_candidate_actor import (
    CandidateActorConfig,
    T32DescriptorCandidateActor,
)
from method.t32_qd_rl.theory_contracts import blend_candidate_logits


SCHEMA = "md_qd_swarm_t32_fixed_slate_actor_sensitivity_v1"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _authority_strength(desc: list[float]) -> float:
    if not desc:
        return 0.0
    raw = 2.0 * sum(abs(float(value) - 0.5) for value in desc) / max(1.0, float(len(desc)))
    return max(0.0, min(1.0, raw))


def _pool_diversity(candidates: list[dict[str, Any]]) -> float:
    if not candidates:
        return 1.0
    source_count = len({str(src) for row in candidates for src in list(row.get("candidate_sources") or [])})
    action_count = len({str(row.get("action_type") or "") for row in candidates})
    agent_count = len({int(row.get("agent_id", -1)) for row in candidates})
    cell_count = len({int(row.get("public_cell_index", -1)) for row in candidates})
    return max(1.0e-6, float(source_count + action_count + agent_count + cell_count) / (4.0 * len(candidates)))


def _max_pairwise_centered_logit_rms(values: list[list[float]]) -> float:
    centered: list[list[float]] = []
    for row in values:
        mean = sum(row) / max(1, len(row))
        centered.append([float(value - mean) for value in row])
    maximum = 0.0
    for index, left in enumerate(centered):
        for right in centered[index + 1 :]:
            if len(left) != len(right) or not left:
                continue
            maximum = max(
                maximum,
                math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)) / len(left)),
            )
    return maximum


def _load_actor(path: Path, device: torch.device) -> tuple[T32DescriptorCandidateActor, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    contract = dict(payload.get("contract") or {})
    config = dict(contract.get("config") or {})
    actor_config = CandidateActorConfig(
        desc_dim=int(config.get("desc_dim", 8)),
        candidate_feature_dim=int(config.get("candidate_feature_dim", 106)),
        hidden_dim=int(config.get("hidden_dim", 384)),
        use_pool_context=bool(config.get("use_pool_context", False)),
    )
    model = T32DescriptorCandidateActor(actor_config).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return model, contract


def _completed_gate(job: dict[str, Any]) -> dict[str, Any] | None:
    path = Path(str(job["output_dir"])).resolve() / "gate_decision.json"
    if not path.is_file():
        return None
    gate = _load_json(path)
    return gate if str(gate.get("gate_status") or "") == "matrix_row_complete" else None


def audit(manifest_path: Path, device_name: str) -> dict[str, Any]:
    manifest = _load_json(manifest_path)
    checkpoint = Path(str(manifest["input_artifacts"]["candidate_actor_checkpoint"]["path"])).resolve()
    device = torch.device(device_name if device_name == "cpu" or torch.cuda.is_available() else "cpu")
    actor, contract = _load_actor(checkpoint, device)
    completed: dict[int, list[tuple[int, dict[str, Any]]]] = {}
    for job in list(manifest.get("jobs") or []):
        gate = _completed_gate(dict(job))
        if gate is not None:
            completed.setdefault(int(job["seed"]), []).append((int(job["descriptor_token_index"]), gate))
    blocks: list[dict[str, Any]] = []
    for seed, token_gates in sorted(completed.items()):
        token_gates.sort(key=lambda item: item[0])
        anchor_token, anchor_gate = token_gates[0]
        candidate_set = dict(anchor_gate.get("candidate_set_contract") or {})
        candidates = [dict(item) for item in list(candidate_set.get("candidate_actions") or [])]
        features = [list(item.get("features") or item.get("candidate_feature") or []) for item in candidates]
        if not candidates or any(len(row) != int(actor.config.candidate_feature_dim) for row in features):
            blocks.append({"seed": seed, "error": "anchor_candidate_feature_abi_invalid"})
            continue
        feature_tensor = torch.tensor(features, dtype=torch.float32, device=device).unsqueeze(0)
        mask = torch.ones((1, len(candidates)), dtype=torch.bool, device=device)
        heuristic = [
            float(item.get("heuristic_default_score", item.get("heuristic_score", 0.0)))
            for item in candidates
        ]
        diversity = _pool_diversity(candidates)
        rows: list[dict[str, Any]] = []
        with torch.no_grad():
            for token, gate in token_gates:
                desc = [float(item) for item in list(gate.get("actor_input_descriptor") or [])]
                desc_tensor = torch.tensor(desc, dtype=torch.float32, device=device).unsqueeze(0)
                actor_logits = actor(desc_tensor, feature_tensor, mask)[0].detach().cpu().tolist()
                pure_index = max(range(len(actor_logits)), key=lambda index: float(actor_logits[index]))
                blend = blend_candidate_logits(
                    heuristic_prior_logits=heuristic,
                    actor_delta_logits=actor_logits,
                    desc_strength=_authority_strength(desc),
                    current_diversity=diversity,
                )
                order = sorted(range(len(blend.final_logits)), key=lambda index: -float(blend.final_logits[index]))
                selected = order[0]
                margin = float(blend.final_logits[order[0]] - blend.final_logits[order[1]]) if len(order) > 1 else 0.0
                rows.append(
                    {
                        "token": token,
                        "descriptor": desc,
                        "authority_alpha": float(blend.alpha),
                        "pure_actor_selected_index": pure_index,
                        "pure_actor_selected_action_id": str(candidates[pure_index].get("action_id") or ""),
                        "blended_selected_index": selected,
                        "blended_selected_action_id": str(candidates[selected].get("action_id") or ""),
                        "blended_top1_margin": margin,
                        "live_row_selected_action_id": str(gate.get("actor_selected_action_id") or ""),
                        "actor_logits": [float(value) for value in actor_logits],
                    }
                )
        pure_unique = len({int(row["pure_actor_selected_index"]) for row in rows})
        blended_unique = len({int(row["blended_selected_index"]) for row in rows})
        centered_logit_rms = _max_pairwise_centered_logit_rms(
            [list(row["actor_logits"]) for row in rows]
        )
        blocks.append(
            {
                "seed": seed,
                "anchor_token": anchor_token,
                "completed_token_count": len(rows),
                "frozen_candidate_count": len(candidates),
                "candidate_feature_dim": int(actor.config.candidate_feature_dim),
                "candidate_pool_diversity": diversity,
                "pure_actor_unique_selection_count": pure_unique,
                "blended_unique_selection_count": blended_unique,
                "actor_centered_logit_max_pairwise_rms": centered_logit_rms,
                "actor_logits_numerically_descriptor_sensitive": centered_logit_rms > 1.0e-4,
                "actor_selection_descriptor_sensitive": pure_unique > 1,
                "blended_selector_descriptor_sensitive": blended_unique > 1,
                "heuristic_prior_suppresses_descriptor_response": pure_unique > 1 and blended_unique == 1,
                "rows": rows,
            }
        )
    eligible_blocks = [block for block in blocks if "error" not in block and int(block["completed_token_count"]) >= 2]
    sensitive_blocks = sum(1 for block in eligible_blocks if bool(block["blended_selector_descriptor_sensitive"]))
    if not eligible_blocks:
        status = "incomplete_no_multi_token_seed_block"
    elif sensitive_blocks == 0:
        status = "fail_fixed_slate_actor_insensitive_on_completed_blocks"
    else:
        status = "diagnostic_fixed_slate_actor_sensitivity_observed"
    return {
        "schema": SCHEMA,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "job_manifest": str(manifest_path.resolve()),
        "candidate_actor_checkpoint": str(checkpoint),
        "candidate_actor_checkpoint_sha256": _sha256(checkpoint),
        "checkpoint_allowed_claim": contract.get("allowed_claim"),
        "device": str(device),
        "status": status,
        "eligible_seed_block_count": len(eligible_blocks),
        "blended_sensitive_seed_block_count": sensitive_blocks,
        "live_route_execution_performed": False,
        "descriptor_causality_established": False,
        "scientific_unlock": False,
        "retrain_permission": False,
        "next_action": (
            "Do not spend Isaac rows on fixed-slate live replay until Actor/blend sensitivity is repaired on train-side data."
            if eligible_blocks and sensitive_blocks == 0
            else "If sensitivity persists across seeds, construct a versioned fixed-slate live forced-replay study."
        ),
        "seed_blocks": blocks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    result = audit(Path(args.job_manifest).resolve(), str(args.device))
    _write_json(Path(args.output).resolve(), result)
    print(json.dumps({key: result[key] for key in ("status", "eligible_seed_block_count", "blended_sensitive_seed_block_count")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
