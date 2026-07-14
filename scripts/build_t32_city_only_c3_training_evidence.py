"""Bind a complete City-only C3 dataset to staged return-selector training.

The artifact is deliberately incompatible with the retired L0--L5 C3
evidence schema.  City development seeds are a disjoint seed partition used
only for checkpoint selection, never a map-disjoint claim or gradient input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from build_t32_candidate_action_dataset import _feature_names


ROOT = Path(__file__).resolve().parents[1]
WARM_START = ROOT / "paper_notes" / "t32_descriptor_candidate_actor_c1b_actoroff_fixedslate_balanced_g1t1_h384_e60_b16_20260711" / "t32_descriptor_candidate_actor.pt"
SCHEMA = "md_qd_swarm_t32_city_only_c3_training_evidence_v1"


class EvidenceError(ValueError):
    """Raised for a fail-closed City-only C3 evidence error."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise EvidenceError(f"expected JSON object: {path}")
    return value


def _jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise EvidenceError(f"non-object JSONL row: {path}")
            rows.append(value)
    return rows


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise EvidenceError(f"missing required artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, sort_keys=True, indent=2, ensure_ascii=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _checkpoint_contract(path: Path) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    if not path.is_file():
        return {}, ["missing C1b warm-start checkpoint"]
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        return {}, [f"cannot load C1b checkpoint: {exc}"]
    contract = dict(payload.get("contract") or {})
    config = dict(contract.get("config") or {})
    for key, expected in {"desc_dim": 8, "candidate_feature_dim": 106, "hidden_dim": 384, "use_pool_context": True}.items():
        if config.get(key) != expected:
            errors.append(f"C1b ABI {key} is not {expected!r}")
    if contract.get("training_stage") != "C1_heuristic_warm_start":
        errors.append("checkpoint is not the C1b warm start")
    return {**_binding(path), "config": config, "training_stage": contract.get("training_stage")}, errors


def build(args: argparse.Namespace) -> int:
    dataset_path = args.dataset_manifest.resolve()
    output = args.output.resolve()
    warm_start = args.init_checkpoint.resolve()
    for path, role in ((dataset_path, "dataset manifest"), (warm_start, "C1b checkpoint")):
        if not path.is_file() or not path.is_relative_to(ROOT.resolve()) or path.drive.lower() == "f:":
            raise EvidenceError(f"{role} must be a project-local file outside F:")
    if output.exists() or not output.is_relative_to(ROOT.resolve()) or output.drive.lower() == "f:":
        raise EvidenceError("output must be a new project-local file outside F:")
    dataset = _read(dataset_path)
    decisions_path = Path(str(dict(dataset.get("candidate_action_decisions") or {}).get("path") or "")).resolve()
    labels_path = Path(str(dict(dataset.get("closed_loop_labels") or {}).get("path") or "")).resolve()
    errors: list[str] = []
    if dataset.get("schema") != "md_qd_swarm_t32_city_only_c3_dataset_manifest_v1":
        errors.append("wrong City dataset schema")
    if dataset.get("status") != "pass_city_only_c3_dataset_complete" or dataset.get("training_input_permission") is not True:
        errors.append("dataset is incomplete and not training eligible")
    for binding, path, role in ((dict(dataset.get("candidate_action_decisions") or {}), decisions_path, "decisions"), (dict(dataset.get("closed_loop_labels") or {}), labels_path, "labels")):
        if not path.is_file() or binding.get("sha256") != _sha(path):
            errors.append(f"{role} binding is stale")
    decisions, labels = _jsonl(decisions_path), _jsonl(labels_path)
    partition = dict(dataset.get("seed_partition") or {})
    train_seeds = {int(value) for value in partition.get("train_city_seeds") or []}
    development_seeds = {int(value) for value in partition.get("development_city_seeds") or []}
    expected_features = list(_feature_names())
    labels_by_key = {(str(row.get("candidate_set_hash") or ""), str(row.get("candidate_action_id") or "")): row for row in labels}
    assignments: list[dict[str, Any]] = []
    counts = Counter()
    for decision in decisions:
        seed = int(decision.get("base_seed", -1))
        candidate_set_hash = str(decision.get("candidate_set_hash") or "")
        candidates = list(decision.get("candidate_actions") or [])
        if decision.get("layout_id") != "RIVERMARK_CITY" or decision.get("within_city_only") is not True or decision.get("map_disjoint") is not False:
            errors.append(f"non-City decision: {candidate_set_hash}")
            continue
        if len(list(decision.get("desc_prime") or [])) != 8 or list(decision.get("candidate_feature_names") or []) != expected_features:
            errors.append(f"feature ABI mismatch: {candidate_set_hash}")
            continue
        roles = [str(row.get("forced_action_role") or "") for row in candidates]
        f9_candidates = list(decision.get("evaluation_stratum_actions") or [])
        if (
            len(candidates) != 3
            or roles != ["heuristic_default", "runtime_opportunity", "runtime_opportunity"]
            or int(decision.get("heuristic_default_action_index", -1)) != 0
            or decision.get("f9_excluded_from_ranker") is not True
            or int(decision.get("strict_forced_action_count", -1)) != 4
            or len(f9_candidates) != 1
            or str(f9_candidates[0].get("forced_action_role") or "") != "f9_hard_negative"
        ):
            errors.append(f"rankable CandidateSet/F9 stratum contract mismatch: {candidate_set_hash}")
            continue
        if not candidate_set_hash or any(len(list(row.get("candidate_feature") or [])) != 106 for row in candidates):
            errors.append(f"candidate feature mismatch: {candidate_set_hash}")
            continue
        action_ids = [str(row.get("action_id") or "") for row in candidates]
        f9_action_id = str(f9_candidates[0].get("action_id") or "")
        strict_action_ids = action_ids + [f9_action_id]
        if len(set(strict_action_ids)) != 4 or any((candidate_set_hash, action_id) not in labels_by_key for action_id in strict_action_ids):
            errors.append(f"missing strict label: {candidate_set_hash}")
            continue
        for action_id in strict_action_ids:
            label = labels_by_key[(candidate_set_hash, action_id)]
            weights = dict(label.get("return_weights") or {})
            if not (label.get("closed_loop_label_training_eligible") is True and label.get("route_executed") is True and label.get("hidden_leakage") is False and str(label.get("closed_loop_label_join_contract_status") or "").startswith("strict") and float(weights.get("qd_score", -1.0)) == 0.0 and float(weights.get("duplicate_coverage", -1.0)) == 0.0):
                errors.append(f"non-strict closed-loop label: {candidate_set_hash}:{action_id}")
        if seed in train_seeds:
            role = "city_train_gradient"
        elif seed in development_seeds:
            role = "city_development_selection"
        else:
            errors.append(f"seed outside frozen City partition: {seed}")
            continue
        counts[role] += 1
        assignments.append({"candidate_set_hash": candidate_set_hash, "base_seed": seed, "scenario_cell_id": decision.get("scenario_cell_id"), "partition": role})
    if len(decisions) != 40 or len(labels) != 160:
        errors.append("full 40-block/160-label City dataset is required")
    if counts["city_train_gradient"] != 32 or counts["city_development_selection"] != 8:
        errors.append("City train/development decision partition is incomplete")
    for role in ("city_train_gradient", "city_development_selection"):
        if {str(item.get("scenario_cell_id") or "") for item in assignments if item["partition"] == role} != {"G0T1", "G1T1"}:
            errors.append(f"{role} lacks G0T1/G1T1 coverage")
    checkpoint, checkpoint_errors = _checkpoint_contract(warm_start)
    errors.extend(checkpoint_errors)
    permission = not errors
    artifact = {
        "schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "pass_city_only_c3_training_evidence" if permission else "fail_city_only_c3_training_evidence",
        "training_input_permission": permission, "city_only": True, "map_disjoint": False,
        "dataset": _binding(dataset_path), "candidate_action_decisions": _binding(decisions_path), "closed_loop_labels": _binding(labels_path),
        "init_checkpoint": checkpoint,
        "split": {"train_partition": "city_train_gradient", "development_partition": "city_development_selection", "assignments": sorted(assignments, key=lambda item: item["candidate_set_hash"]), "assignment_sha256": _canonical(sorted(assignments, key=lambda item: item["candidate_set_hash"]))},
        "finetune_contract": {"freeze_trunk_epochs": 8, "unfrozen_trunk_learning_rate_scale": 0.25, "scratch_primary_run_allowed": False, "return_head_learning_rate": 0.0003},
        "data_summary": {"decision_count": len(decisions), "label_count": len(labels), "rankable_actions_per_decision": 3, "evaluation_only_f9_actions_per_decision": 1, "partition_counts": dict(counts)},
        "validation_errors": sorted(set(errors)),
        "claim_boundary": "This authorizes only City-only C3 return-supervised selector training. It is not map-disjoint, cross-map, true actor-critic RL, QD, validation, blind, or QD+RL synergy evidence.",
    }
    artifact["payload_sha256"] = _canonical(artifact)
    _atomic_json(output, artifact)
    print(json.dumps({"output": str(output), "status": artifact["status"], "error_count": len(artifact["validation_errors"])}, indent=2))
    return 0 if permission else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, default=WARM_START)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        return build(args)
    except (EvidenceError, OSError, json.JSONDecodeError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=os.sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
