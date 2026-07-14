"""Build a strict City-only C3 dataset from completed collection blocks.

Only the four actions actually forced from a discovery CandidateSet become a
training row.  The remaining sampled candidates have no realized return label
and are deliberately excluded.  A partial collection produces a health report
only. `training_input_permission` also requires a complete dispatch with both
fresh City train and fresh City development-no-gradient roles; transfer-gate
blocks remain health evidence only.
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

from build_t32_candidate_action_dataset import _feature_names


ROOT = Path(__file__).resolve().parents[1]
ROLES = ("heuristic_default", "runtime_opportunity", "runtime_opportunity", "f9_hard_negative")
FORMAL_COLLECTION_SCHEMA = "md_qd_swarm_t32_city_only_c3_collection_dispatch_v1"
TRANSFER_GATE_SCHEMA = "md_qd_swarm_t32_city_u500_r13_c2_to_c3_transfer_dispatch_v1"


class DatasetError(ValueError):
    """Raised when a City-only collection row fails the strict data contract."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise DatasetError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise DatasetError(f"required artifact missing: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _project(path: Path, role: str) -> Path:
    path = path.resolve()
    if not path.is_relative_to(ROOT.resolve()) or path.drive.lower() == "f:":
        raise DatasetError(f"{role} must be project-local and outside F:")
    return path


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False, dir=path.parent) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_new_json(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        raise DatasetError(f"refusing to overwrite immutable output: {path}")
    _atomic_write(path, json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True) + "\n")


def _write_new_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if path.exists():
        raise DatasetError(f"refusing to overwrite immutable output: {path}")
    _atomic_write(path, "".join(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n" for row in rows))


def _payload_hash(dispatch: dict[str, Any]) -> str:
    body = {key: value for key, value in dispatch.items() if key not in {"payload_sha256", "prelaunch_review"}}
    return _canonical(body)


def _strict_audit_path(audit_root: Path, job_id: str, index: int) -> Path:
    filename = f"city_only_c3_{job_id}_action{index:02d}_strict_audit_v1.json"
    flat = audit_root / filename
    nested = audit_root / job_id / filename
    if flat.is_file():
        return flat
    return nested


def _completed_job(
    *, job: dict[str, Any], audit_root: Path, feature_names: list[str]
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], dict[str, Any]]:
    """Return one decision, its labels, and a machine-readable job health row."""
    job_id = str(job.get("job_id") or "")
    output = Path(str(job.get("output_dir") or "")).resolve()
    discovery_path = output / "c3_candidate_discovery_result.json"
    required = [discovery_path]
    for index in range(4):
        action_dir = output / "forced_returns" / f"action_{index:02d}"
        required.extend((
            action_dir / "c3_forced_return_result.json",
            action_dir / "c3_closed_loop_label.json",
            action_dir / "c3_forced_return_execution_plan.json",
            _strict_audit_path(audit_root, job_id, index),
        ))
    if not all(path.is_file() for path in required):
        return None, [], {
            "job_id": job_id, "state": "incomplete_or_not_started", "output_dir": str(output),
            "missing_count": sum(not path.is_file() for path in required),
        }
    discovery = _read(discovery_path)
    selected = list(discovery.get("selected_actions") or [])
    decision_payload = dict(discovery.get("decision") or {})
    candidate_set = dict(decision_payload.get("candidate_set") or {})
    candidates = list(candidate_set.get("candidate_actions") or [])
    actions_by_id = {str(row.get("action_id") or ""): dict(row) for row in candidates}
    candidate_set_hash = str(decision_payload.get("candidate_set_hash") or "")
    public_state_hash = str(decision_payload.get("public_state_hash") or "")
    desc_prime = list(candidate_set.get("desc_prime") or [])
    errors: list[str] = []
    if (
        discovery.get("status") != "pass_c3_candidate_discovery"
        or len(selected) != 4
        or [str(row.get("role") or "") for row in selected] != list(ROLES)
        or len(desc_prime) != 8
        or not candidate_set_hash
        or not public_state_hash
    ):
        errors.append("discovery_contract")
    forced_candidates: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    for index, selected_row in enumerate(selected):
        action = dict(selected_row.get("action") or {})
        action_id = str(action.get("action_id") or "")
        canonical_candidate = actions_by_id.get(action_id)
        result_path = output / "forced_returns" / f"action_{index:02d}" / "c3_forced_return_result.json"
        label_path = output / "forced_returns" / f"action_{index:02d}" / "c3_closed_loop_label.json"
        plan_path = output / "forced_returns" / f"action_{index:02d}" / "c3_forced_return_execution_plan.json"
        strict_path = _strict_audit_path(audit_root, job_id, index)
        result, label, strict = _read(result_path), _read(label_path), _read(strict_path)
        label_weights = dict(label.get("return_weights") or {})
        checks = {
            "strict_audit": str(strict.get("gate_status") or "").startswith("pass"),
            "role_index": int(result.get("action_index", -1)) == index and result.get("action_role") == ROLES[index],
            "candidate_identity": canonical_candidate is not None and result.get("candidate_action_id") == action_id,
            "decision_identity": result.get("candidate_set_hash") == candidate_set_hash and result.get("public_state_hash") == public_state_hash,
            "strict_label": label.get("closed_loop_label_training_eligible") is True
            and str(label.get("closed_loop_label_join_contract_status") or "").startswith("strict"),
            "route": label.get("route_executed") is True and bool(str(label.get("executed_route_hash") or "")),
            "leakage": result.get("hidden_leakage") is False and label.get("hidden_leakage") is False,
            "return_boundary": float(label_weights.get("qd_score", -1.0)) == 0.0
            and float(label_weights.get("duplicate_coverage", -1.0)) == 0.0,
            "score": isinstance(label.get("score"), (int, float)),
            "feature_abi": canonical_candidate is not None and len(list(canonical_candidate.get("features") or [])) == len(feature_names),
        }
        if not all(checks.values()):
            errors.append(f"action_{index:02d}:" + ",".join(name for name, passed in checks.items() if not passed))
            continue
        candidate = dict(canonical_candidate or {})
        candidate["candidate_feature"] = list(candidate.pop("features"))
        candidate["closed_loop_return_score"] = float(label["score"])
        candidate["forced_action_role"] = ROLES[index]
        forced_candidates.append(candidate)
        labels.append({
            **label,
            "candidate_action_id": action_id,
            "candidate_set_hash": candidate_set_hash,
            "public_state_hash": public_state_hash,
            "action_index": index,
            "action_role": ROLES[index],
            "source_label": _binding(label_path),
            "source_forced_result": _binding(result_path),
            "source_execution_plan": _binding(plan_path),
            "source_strict_audit": _binding(strict_path),
        })
    if errors or len(forced_candidates) != 4 or len(labels) != 4:
        return None, [], {
            "job_id": job_id, "state": "failed_strict_data_contract", "output_dir": str(output), "errors": errors,
        }
    action_ids = [str(row["action_id"]) for row in forced_candidates]
    if len(set(action_ids)) != 4 or action_ids[0] != str(candidate_set.get("heuristic_default_action_id") or ""):
        return None, [], {
            "job_id": job_id, "state": "failed_strict_data_contract", "output_dir": str(output),
            "errors": ["four-action slate or heuristic default identity mismatch"],
        }
    rankable_candidates = [
        row for row in forced_candidates if str(row.get("forced_action_role") or "") != "f9_hard_negative"
    ]
    f9_stratum_candidates = [
        row for row in forced_candidates if str(row.get("forced_action_role") or "") == "f9_hard_negative"
    ]
    if (
        len(rankable_candidates) != 3
        or [str(row.get("forced_action_role") or "") for row in rankable_candidates]
        != ["heuristic_default", "runtime_opportunity", "runtime_opportunity"]
        or len(f9_stratum_candidates) != 1
    ):
        return None, [], {
            "job_id": job_id, "state": "failed_strict_data_contract", "output_dir": str(output),
            "errors": ["F9 must be an evaluation-only stratum outside the rankable CandidateSet"],
        }
    decision = {
        "schema": "md_qd_swarm_t32_city_only_c3_realized_return_decision_v1",
        "job_id": job_id,
        "base_seed": int(job["base_seed"]),
        "layout_id": "RIVERMARK_CITY",
        "layout_split_role": job["layout_split_role"],
        "within_city_only": True,
        "map_disjoint": False,
        "scenario_cell_id": job["scenario_cell_id"],
        "candidate_set_hash": candidate_set_hash,
        "public_state_hash": public_state_hash,
        "decision_context": decision_payload.get("context"),
        "decision_update_index": decision_payload.get("update_index"),
        "desc_prime": desc_prime,
        "candidate_feature_names": feature_names,
        "candidate_feature_dim": len(feature_names),
        # The F9 label is retained below for audit coverage, but cannot enter the learned ranker.
        "candidate_actions": rankable_candidates,
        "ranker_action_roles": ["heuristic_default", "runtime_opportunity", "runtime_opportunity"],
        "evaluation_stratum_actions": f9_stratum_candidates,
        "strict_forced_action_count": 4,
        "f9_excluded_from_ranker": True,
        "heuristic_default_action_index": 0,
        "hidden_target_coordinates_redacted": True,
        "policy_may_load_this_sample": False,
        "planner_may_load_this_sample": False,
        "source_discovery": _binding(discovery_path),
    }
    return decision, labels, {
        "job_id": job_id, "state": "complete_strict", "output_dir": str(output),
        "candidate_set_hash": candidate_set_hash, "label_count": 4,
    }


def build(args: argparse.Namespace) -> int:
    dispatch_path = _project(args.dispatch, "dispatch")
    audit_root = _project(args.audit_root, "audit root")
    output_dir = _project(args.output_dir, "output directory")
    if output_dir.exists():
        raise DatasetError(f"output directory already exists: {output_dir}")
    dispatch = _read(dispatch_path)
    if (
        dispatch.get("schema") not in {FORMAL_COLLECTION_SCHEMA, TRANSFER_GATE_SCHEMA}
        or str(dispatch.get("payload_sha256") or "") != _payload_hash(dispatch)
    ):
        raise DatasetError("City-only dispatch schema or payload hash is invalid")
    feature_names = list(_feature_names())
    jobs = [dict(row) for row in dispatch.get("jobs") or []]
    decisions: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    health: list[dict[str, Any]] = []
    for job in sorted(jobs, key=lambda row: (int(row.get("base_seed", -1)), str(row.get("scenario_cell_id") or ""))):
        decision, job_labels, row_health = _completed_job(job=job, audit_root=audit_root, feature_names=feature_names)
        health.append(row_health)
        if decision is not None:
            decisions.append(decision)
            labels.extend(job_labels)
    partition = dict(dispatch.get("seed_partition") or {})
    completed_train = sum(item.get("state") == "complete_strict" and item["job_id"] in {str(job.get("job_id")) for job in jobs if job.get("layout_split_role") == "fresh_city_train"} for item in health)
    completed_development = sum(item.get("state") == "complete_strict" and item["job_id"] in {str(job.get("job_id")) for job in jobs if job.get("layout_split_role") == "fresh_city_development_no_gradient"} for item in health)
    errors = [item for item in health if item.get("state") == "failed_strict_data_contract"]
    complete = len(decisions) == len(jobs) and len(labels) == 4 * len(jobs)
    job_roles = {str(job.get("layout_split_role") or "") for job in jobs}
    formal_training_roles = {"fresh_city_train", "fresh_city_development_no_gradient"}
    transfer_only_role = "fresh_city_transfer_gate_not_gradient_or_development"
    formal_training_partition = (
        job_roles == formal_training_roles
        and completed_train > 0
        and completed_development > 0
    )
    transfer_only_partition = job_roles == {transfer_only_role}
    training_input_permission = complete and not errors and formal_training_partition
    output_dir.mkdir(parents=True, exist_ok=False)
    decisions_path = output_dir / "city_only_c3_candidate_action_decisions.jsonl"
    labels_path = output_dir / "city_only_c3_closed_loop_labels.jsonl"
    _write_new_jsonl(decisions_path, decisions)
    _write_new_jsonl(labels_path, labels)
    artifact = {
        "schema": "md_qd_swarm_t32_city_only_c3_dataset_manifest_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dispatch": {**_binding(dispatch_path), "payload_sha256": dispatch.get("payload_sha256")},
        "entrypoint": _binding(Path(__file__).resolve()),
        "audit_root": str(audit_root),
        "candidate_feature_names_sha256": _canonical(feature_names),
        "candidate_feature_dim": len(feature_names),
        "candidate_action_decisions": _binding(decisions_path),
        "closed_loop_labels": _binding(labels_path),
        "seed_partition": partition,
        "job_accounting": {
            "expected_block_count": len(jobs), "completed_strict_block_count": len(decisions),
            "expected_label_count": 4 * len(jobs), "completed_strict_label_count": len(labels),
            "completed_train_block_count": completed_train, "completed_development_block_count": completed_development,
            "layout_split_roles": sorted(job_roles),
        },
        "jobs": health,
        "strict_contract_error_count": len(errors),
        "formal_training_partition": formal_training_partition,
        "transfer_only_partition": transfer_only_partition,
        "training_input_permission": training_input_permission,
        "status": (
            "pass_city_only_c3_dataset_complete"
            if training_input_permission
            else "complete_city_only_c3_transfer_dataset_not_training_eligible"
            if complete and not errors and transfer_only_partition
            else "complete_city_only_c3_dataset_missing_train_development_partition"
            if complete and not errors
            else "partial_city_only_c3_dataset_not_training_eligible"
        ),
        "claim_boundary": "City-only strict realized-return data only. A partial dataset is health evidence, never training permission. This is not true RL, QD, validation, blind, map-disjoint, cross-map, or generalization evidence.",
    }
    artifact["payload_sha256"] = _canonical(artifact)
    _write_new_json(output_dir / "city_only_c3_dataset_manifest.json", artifact)
    print(json.dumps({"output_dir": str(output_dir), "status": artifact["status"], "completed_blocks": len(decisions), "expected_blocks": len(jobs)}, indent=2))
    return 0 if not errors else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", type=Path, required=True)
    parser.add_argument("--audit-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        return build(args)
    except (DatasetError, OSError, json.JSONDecodeError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=os.sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
