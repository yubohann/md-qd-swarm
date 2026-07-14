"""Build diverse C1b fixed-slate proxy rows from completed actor-off traces.

This adapter freezes each public CandidateSet before applying the eight
descriptor interventions.  It separates descriptor-conditioned selection from
descriptor-conditioned proposal generation.  Labels remain descriptor-cell-
ranker proxy targets: the output may warm-start C1b only and is never C3/RL or
formal descriptor-causality evidence.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_t32_c1b_fixed_slate_counterfactual_dataset import (  # noqa: E402
    _feature_index,
    _load_ranker,
    _semantic_action_id,
)
from scripts.build_t32_candidate_action_dataset import _feature_names  # noqa: E402


SCHEMA = "md_qd_swarm_t32_c1b_actoroff_fixed_slate_counterfactual_dataset_v1"
OVERLAY_SCHEMA = "md_qd_swarm_t32_c2b_v2_actoroff_overlay_job_v1"
OVERLAY_VALIDATOR = ROOT / "scripts" / "build_t32_c2b_v2_actoroff_job_manifest.py"
ALLOWED_CONTEXTS = ("runtime_retask", "post_confirm")


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(value: Any, *, length: int = 16) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()[:length]


def dump_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def validate_overlay(path: Path) -> dict[str, Any]:
    raw = read(path)
    if raw.get("schema") != OVERLAY_SCHEMA:
        raise ValueError("wrong C2b-v2 actor-off overlay schema")
    runtime = Path(str(raw["runtime"]["isaac_python"]["path"])).resolve()
    result = subprocess.run(
        [str(runtime), str(OVERLAY_VALIDATOR), "validate", "--job-manifest", str(path)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=180,
    )
    if result.returncode:
        raise ValueError("actor-off overlay validation failed: " + result.stderr.strip())
    return json.loads(result.stdout)


def descriptor_tokens(source_root: Path) -> dict[int, list[float]]:
    tokens: dict[int, list[list[float]]] = defaultdict(list)
    for row_dir in sorted((source_root / "jobs").glob("*_token_*")):
        match = re.search(r"token_(\d+)$", row_dir.name)
        gate_path = row_dir / "gate_decision.json"
        if match is None or not gate_path.is_file():
            continue
        gate = read(gate_path)
        descriptor = [float(value) for value in list(gate.get("actor_input_descriptor") or [])]
        if len(descriptor) == 8:
            tokens[int(match.group(1))].append(descriptor)
    normalized: dict[int, list[float]] = {}
    for token, values in sorted(tokens.items()):
        unique = {tuple(round(value, 10) for value in descriptor) for descriptor in values}
        if len(unique) != 1:
            raise ValueError(f"descriptor token {token} is not stable across the source seed block")
        normalized[token] = list(values[0])
    if tuple(normalized) != tuple(range(8)):
        raise ValueError(f"expected descriptor tokens 0..7, found {sorted(normalized)}")
    return normalized


def actoroff_reports(overlay_path: Path, max_slates_per_seed: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    overlay = validate_overlay(overlay_path)
    if str(overlay.get("scenario_cell_id")) != "G1T1":
        raise ValueError("C1b diverse fixed-slate source must be the completed G1T1 actor-off collection")
    base_path = Path(str(overlay["base_actoroff_job_manifest"]["path"])).resolve()
    base = read(base_path)
    seeds = [int(value) for value in list(base["train_side"]["seeds"])]
    rows_root = overlay_path.parent / "rows"
    selected: list[dict[str, Any]] = []
    for seed in seeds:
        row_dir = rows_root / f"seed_{seed}"
        result_path = row_dir / "c2b_v2_actoroff_row_result.json"
        gate_path = row_dir / "gate_decision.json"
        provenance_path = row_dir / "external_contact_provenance_v2.json"
        visual_path = row_dir / "visual_integrity_gate.json"
        for source in (result_path, gate_path, provenance_path, visual_path):
            if not source.is_file():
                raise ValueError(f"missing actor-off source artifact: {source}")
        result, gate = read(result_path), read(gate_path)
        provenance, visual = read(provenance_path), read(visual_path)
        if not bool(result.get("execution_ok")):
            raise ValueError(f"seed {seed} actor-off execution did not pass")
        if not bool(provenance.get("external_contact_gate_pass")) or not bool(visual.get("video_export_allowed")):
            raise ValueError(f"seed {seed} actor-off safety/visual evidence did not pass")
        candidates: list[dict[str, Any]] = []
        seen: set[str] = set()
        for raw in list(gate.get("candidate_action_decision_reports") or []):
            report = dict(raw)
            context = str(
                report.get("t32_candidate_action_decision_context", report.get("decision_context", ""))
            )
            update = int(
                report.get(
                    "t32_candidate_action_decision_policy_update_index",
                    report.get("decision_update_index", -1),
                )
            )
            if context not in ALLOWED_CONTEXTS or update < 1 or not bool(report.get("route_execution_ok")):
                continue
            contract = dict(report.get("candidate_set_contract") or {})
            actions = [dict(value) for value in list(contract.get("candidate_actions") or [])]
            feature_rows = [list(action.get("features") or []) for action in actions]
            if not actions or any(len(values) != 106 for values in feature_rows):
                continue
            if bool(report.get("t32_candidate_action_target_coordinates_used")):
                raise ValueError(f"seed {seed} {context}/U{update} used hidden target coordinates")
            semantic = [
                {
                    "action_id": _semantic_action_id(action.get("action_id", "")),
                    "features": [round(float(value), 8) for value in features],
                }
                for action, features in zip(actions, feature_rows)
            ]
            slate_hash = canonical_hash(semantic)
            if slate_hash in seen:
                continue
            seen.add(slate_hash)
            candidates.append(
                {
                    "seed": seed,
                    "context": context,
                    "update": update,
                    "report": report,
                    "contract": contract,
                    "actions": actions,
                    "feature_rows": feature_rows,
                    "semantic_slate_hash": slate_hash,
                    "gate_path": str(gate_path),
                    "gate_sha256": sha(gate_path),
                }
            )
        candidates.sort(key=lambda row: (int(row["update"]), ALLOWED_CONTEXTS.index(str(row["context"]))))
        # Deterministic context balance: first runtime rows plus the first
        # post-confirm row when one exists, then fill chronologically.
        post = next((row for row in candidates if row["context"] == "post_confirm"), None)
        chosen = [row for row in candidates if row["context"] == "runtime_retask"][:max_slates_per_seed]
        if post is not None and max_slates_per_seed >= 2:
            chosen = chosen[: max_slates_per_seed - 1] + [post]
        for row in candidates:
            if len(chosen) >= max_slates_per_seed:
                break
            if row not in chosen:
                chosen.append(row)
        if len(chosen) < max_slates_per_seed:
            raise ValueError(f"seed {seed} exposes only {len(chosen)} distinct eligible fixed slates")
        selected.extend(chosen)
    return selected, {"overlay": overlay, "base": base, "base_path": base_path}


def build(
    *,
    overlay_path: Path,
    descriptor_source_root: Path,
    output_dir: Path,
    device_name: str,
    max_slates_per_seed: int,
    min_blocks: int,
    min_rows: int,
    min_label_changing_blocks: int,
    min_distinct_slates: int,
) -> dict[str, Any]:
    source_manifest_path = descriptor_source_root / "descriptor_causality_smoke_job_manifest.json"
    source_manifest = read(source_manifest_path)
    checkpoint = Path(
        str(source_manifest["input_artifacts"]["descriptor_cell_ranker_checkpoint"]["path"])
    ).resolve()
    device = torch.device(device_name if device_name == "cpu" or torch.cuda.is_available() else "cpu")
    ranker = _load_ranker(checkpoint, device)
    descriptors = descriptor_tokens(descriptor_source_root)
    selected, actoroff = actoroff_reports(overlay_path, max_slates_per_seed)

    names = list(_feature_names())
    cell_start = _feature_index(names, "candidate_cell_feature_00")
    cell_end = cell_start + int(ranker.config.cell_feature_dim)
    start_distance_index = _feature_index(names, "candidate_start_distance_norm")
    unobserved_index = _feature_index(names, "candidate_unobserved_priority")
    heuristic_default_score_index = _feature_index(names, "heuristic_default_score")

    rows: list[dict[str, Any]] = []
    blocks: list[dict[str, Any]] = []
    for block_index, source in enumerate(selected):
        actions = list(source["actions"])
        feature_rows = list(source["feature_rows"])
        report = dict(source["report"])
        contract = dict(source["contract"])
        semantic_actions = [_semantic_action_id(action.get("action_id", "")) for action in actions]
        heuristic_semantic = _semantic_action_id(contract.get("heuristic_default_action_id", ""))
        heuristic_index = (
            semantic_actions.index(heuristic_semantic)
            if heuristic_semantic in semantic_actions
            else max(range(len(actions)), key=lambda index: float(feature_rows[index][heuristic_default_score_index]))
        )
        cell_features = torch.tensor(
            [values[cell_start:cell_end] for values in feature_rows],
            dtype=torch.float32,
            device=device,
        )
        public_state_hash = str(contract.get("public_state_hash") or report.get("public_state_hash") or "")
        candidate_set_hash = canonical_hash(
            {
                "scenario_cell_id": "G1T1",
                "seed": source["seed"],
                "context": source["context"],
                "update": source["update"],
                "public_state_hash": public_state_hash,
                "semantic_slate_hash": source["semantic_slate_hash"],
            }
        )
        labels: set[str] = set()
        for token, descriptor in descriptors.items():
            with torch.no_grad():
                logits = ranker(
                    torch.tensor(descriptor, dtype=torch.float32, device=device).unsqueeze(0),
                    cell_features,
                )[0]
            lo, hi = float(logits.min().cpu()), float(logits.max().cpu())
            denom = max(1.0e-6, hi - lo)
            ranker_scores = [float((value - lo) / denom) for value in logits.detach().cpu().tolist()]
            candidates: list[dict[str, Any]] = []
            for action, features, ranker_score in zip(actions, feature_rows, ranker_scores):
                enriched = dict(action)
                action_id = re.sub(r"\|d-?\d+\|", f"|d{token}|", str(action.get("action_id", "")), count=1)
                enriched["action_id"] = action_id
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
                    float(feature_rows[index][heuristic_default_score_index]),
                    -index,
                ),
            )
            label_id = str(candidates[label_index]["action_id"])
            labels.add(_semantic_action_id(label_id))
            rows.append(
                {
                    "schema": "md_qd_swarm_t32_candidate_action_decision_v1",
                    "label_level": "L1_fixed_slate_proxy_warm_start",
                    "training_stage_allowed": "C1b_fixed_slate_proxy_warm_start_only",
                    "closed_loop_return_label": False,
                    "true_rl_label": False,
                    "teacher_source": "descriptor_cell_ranker_actoroff_fixed_slate_counterfactual",
                    "proxy_teacher_score_source": "descriptor_cell_ranker_actoroff_fixed_slate_counterfactual",
                    "policy_may_load_this_sample": False,
                    "planner_may_load_this_sample": False,
                    "hidden_target_coordinates_redacted": True,
                    "public_manifest": str(report.get("public_manifest") or read(Path(source["gate_path"])).get("public_manifest") or ""),
                    "layout_seed": int(source["seed"]),
                    "decision_context": str(source["context"]),
                    "decision_update_index": int(source["update"]),
                    "runtime_observed_cell_count": int(report.get("runtime_observed_cell_count", -1) or -1),
                    "public_state_hash": public_state_hash,
                    "density_descriptor_pool_index": int(token),
                    "desc_prime": [float(value) for value in descriptor],
                    "desc_prime_hash": canonical_hash(descriptor),
                    "candidate_set_hash": candidate_set_hash,
                    "candidate_set_join_key_source": "fixed_actoroff_public_state_semantic_slate_hash",
                    "candidate_action_count": len(candidates),
                    "candidate_action_sources": sorted(
                        {str(source_name) for candidate in candidates for source_name in list(candidate.get("candidate_sources") or [])}
                    ),
                    "candidate_actions": candidates,
                    "candidate_feature_names": names,
                    "candidate_feature_dim": len(names),
                    "heuristic_default_action_index": heuristic_index,
                    "heuristic_default_action_id": str(candidates[heuristic_index]["action_id"]),
                    "label_action_index": label_index,
                    "label_action_id": label_id,
                    "label_proxy_teacher_score": float(candidates[label_index]["proxy_teacher_score"]),
                    "fixed_slate_block_index": block_index,
                    "fixed_slate_counterfactual": True,
                    "source_actoroff_gate": str(source["gate_path"]),
                    "source_actoroff_gate_sha256": str(source["gate_sha256"]),
                    "claim_boundary": [
                        "Candidate identities, order and 106-D features are frozen before descriptor intervention.",
                        "The source public state comes from completed safe actor-off G1T1 train-side telemetry.",
                        "Labels are proxy warm-start targets, not closed-loop returns, RL, or formal descriptor causality.",
                    ],
                }
            )
        blocks.append(
            {
                "block_index": block_index,
                "seed": int(source["seed"]),
                "decision_context": str(source["context"]),
                "decision_update_index": int(source["update"]),
                "public_state_hash": public_state_hash,
                "candidate_count": len(actions),
                "descriptor_count": len(descriptors),
                "semantic_slate_hash": str(source["semantic_slate_hash"]),
                "candidate_set_hash": candidate_set_hash,
                "distinct_label_count": len(labels),
                "label_changes_with_descriptor": len(labels) > 1,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "candidate_action_decisions.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    changing = sum(bool(block["label_changes_with_descriptor"]) for block in blocks)
    distinct = len({str(block["semantic_slate_hash"]) for block in blocks})
    checks = {
        "minimum_blocks": len(blocks) >= min_blocks,
        "minimum_rows": len(rows) >= min_rows,
        "minimum_label_changing_blocks": changing >= min_label_changing_blocks,
        "minimum_distinct_semantic_slates": distinct >= min_distinct_slates,
        "exact_eight_descriptors_per_block": bool(blocks) and all(int(block["descriptor_count"]) == 8 for block in blocks),
        "feature_abi_106": len(names) == 106,
    }
    report = {
        "schema": SCHEMA,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_actoroff_overlay": str(overlay_path),
        "source_actoroff_overlay_sha256": sha(overlay_path),
        "source_actoroff_base_manifest": str(actoroff["base_path"]),
        "source_actoroff_base_manifest_sha256": sha(actoroff["base_path"]),
        "source_descriptor_root": str(descriptor_source_root),
        "source_descriptor_manifest": str(source_manifest_path),
        "source_descriptor_manifest_sha256": sha(source_manifest_path),
        "descriptor_cell_ranker_checkpoint": str(checkpoint),
        "descriptor_cell_ranker_checkpoint_sha256": sha(checkpoint),
        "output_jsonl": str(jsonl_path),
        "output_jsonl_sha256": sha(jsonl_path),
        "block_count": len(blocks),
        "row_count": len(rows),
        "label_changing_block_count": changing,
        "distinct_semantic_slate_count": distinct,
        "decision_context_counts": dict(
            sorted(
                (context, sum(block["decision_context"] == context for block in blocks))
                for context in ALLOWED_CONTEXTS
            )
        ),
        "thresholds": {
            "min_blocks": min_blocks,
            "min_rows": min_rows,
            "min_label_changing_blocks": min_label_changing_blocks,
            "min_distinct_slates": min_distinct_slates,
        },
        "checks": checks,
        "blocks": blocks,
        "gate_status": "pass_c1b_diverse_fixed_slate_proxy_dataset" if all(checks.values()) else "fail_c1b_diverse_fixed_slate_proxy_dataset",
        "allowed_claim": "C1b_diverse_fixed_slate_proxy_warm_start_dataset_only",
        "training_permission": "C1b_warm_start_only" if all(checks.values()) else False,
        "c3_permission": False,
        "formal_descriptor_causality_established": False,
        "formal_qd_archive_claim_unlocked": False,
    }
    dump_json(output_dir / "dataset_report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actoroff-overlay", required=True)
    parser.add_argument("--descriptor-source-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-slates-per-seed", type=int, default=4)
    parser.add_argument("--min-blocks", type=int, default=12)
    parser.add_argument("--min-rows", type=int, default=96)
    parser.add_argument("--min-label-changing-blocks", type=int, default=6)
    parser.add_argument("--min-distinct-slates", type=int, default=12)
    args = parser.parse_args()
    if not 2 <= args.max_slates_per_seed <= 8:
        raise SystemExit("--max-slates-per-seed must be in [2,8]")
    report = build(
        overlay_path=Path(args.actoroff_overlay).resolve(),
        descriptor_source_root=Path(args.descriptor_source_root).resolve(),
        output_dir=Path(args.output_dir).resolve(),
        device_name=str(args.device),
        max_slates_per_seed=int(args.max_slates_per_seed),
        min_blocks=int(args.min_blocks),
        min_rows=int(args.min_rows),
        min_label_changing_blocks=int(args.min_label_changing_blocks),
        min_distinct_slates=int(args.min_distinct_slates),
    )
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "gate_status",
                    "block_count",
                    "row_count",
                    "label_changing_block_count",
                    "distinct_semantic_slate_count",
                )
            },
            sort_keys=True,
        )
    )
    return 0 if report["gate_status"].startswith("pass_") else 1


if __name__ == "__main__":
    raise SystemExit(main())
