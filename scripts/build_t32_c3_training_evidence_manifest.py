"""Build and validate the fail-closed C3 training evidence contract.

C3 is a return-supervised selector study. It is authorized by the active C3
development contract, initialized from the frozen C1b checkpoint, trained on
L0-L3, and selected on map-disjoint L4-L5. Historical forced-action rows,
proxy labels, validation layouts, and blind layouts are not valid inputs.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

import build_t32_c3_development_job_manifest as collection_contract
from method.t32_qd_rl.closed_loop_labels import C3_RETURN_WEIGHT_CONTRACT


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
MACHINE_CONTRACT = PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"
C3_AUTHORIZATION = PLAN / "T32_C3_DEVELOPMENT_AUTHORIZATION_2026-07-12.json"
C3_COLLECTION_MANIFEST = (
    ROOT / "paper_notes" / "t32_plan19_c3_development_collection_20260712" / "c3_development_job_manifest_v5.json"
)
WARM_START_CHECKPOINT = collection_contract.WARM_START_CHECKPOINT
SCHEMA = "md_qd_swarm_t32_c3_training_evidence_manifest_v2"
TRAIN_LAYOUTS = {"L0", "L1", "L2", "L3"}
INNER_DEV_LAYOUTS = {"L4", "L5"}
ALLOWED_SCENARIO_CELLS = {"G0T1", "G1T1"}
FORBIDDEN_FEATURE_TOKENS = ("f2_", "f6_", "f7_", "f8_", "f9_", "duplicate_coverage", "ambiguity")


class EvidenceError(ValueError):
    """Raised when an input cannot serve as C3 training evidence."""


def _resolve(path_text: str | Path) -> Path:
    path = Path(path_text)
    return (path if path.is_absolute() else ROOT / path).resolve()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceError(f"cannot parse JSON: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise EvidenceError(f"expected JSON object: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise EvidenceError(f"missing JSONL input: {path}")
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EvidenceError(f"invalid JSONL at {path}:{line_no}: {exc}") from exc
        if not isinstance(row, dict):
            raise EvidenceError(f"expected JSON object at {path}:{line_no}")
        rows.append(row)
    if not rows:
        raise EvidenceError(f"JSONL input is empty: {path}")
    return rows


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _binding(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise EvidenceError(f"missing bound source: {path}")
    return {"path": str(path), "sha256": _sha256(path)}


def _validate_binding(binding: dict[str, Any], expected: Path, role: str) -> list[str]:
    errors: list[str] = []
    raw = str(binding.get("path", ""))
    path = _resolve(raw) if raw else Path()
    if not raw or path != expected.resolve():
        errors.append(f"{role} points to an unexpected path")
    elif not path.is_file() or str(binding.get("sha256", "")) != _sha256(path):
        errors.append(f"{role} binding is missing or stale")
    return errors


def _validate_authorization(path: Path) -> list[str]:
    errors: list[str] = []
    try:
        payload = _read_json(path)
    except EvidenceError as exc:
        return [str(exc)]
    if str(payload.get("schema")) != "md_qd_swarm_t32_c3_development_authorization_v1":
        errors.append("C3 authorization schema is wrong")
    if str(payload.get("status")) != "pass_operator_authorized_c3_development":
        errors.append("C3 development authorization is inactive")
    allows = {str(value) for value in list(payload.get("allows") or [])}
    if "C3_development_return_supervised_training" not in allows:
        errors.append("C3 authorization does not allow return-supervised training")
    if payload.get("historical_runtime_headroom_evidence_accepted_for_development") is not True:
        errors.append("bounded runtime headroom is not accepted for C3 development")
    return errors


def _checkpoint_contract(path: Path) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    if not path.is_file():
        return {}, [f"missing C1b warm-start checkpoint: {path}"]
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        return {}, [f"cannot load C1b warm-start checkpoint: {exc}"]
    contract = dict(payload.get("contract") or {})
    config = dict(contract.get("config") or {})
    expected = {
        "desc_dim": 8,
        "candidate_feature_dim": 106,
        "hidden_dim": 384,
        "use_pool_context": True,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            errors.append(f"warm-start checkpoint {key}={config.get(key)!r}, expected {value!r}")
    if str(contract.get("training_stage")) != "C1_heuristic_warm_start":
        errors.append("warm-start checkpoint is not a C1 checkpoint")
    if str(contract.get("allowed_claim")) != "warm_start_candidate_selector_only":
        errors.append("warm-start checkpoint claim boundary is wrong")
    if not isinstance(payload.get("model_state_dict"), dict) or not payload.get("model_state_dict"):
        errors.append("warm-start checkpoint lacks model_state_dict")
    return {
        "path": str(path),
        "sha256": _sha256(path),
        "config": config,
        "training_stage": contract.get("training_stage"),
        "allowed_claim": contract.get("allowed_claim"),
    }, errors


def _label_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row.get("candidate_set_hash", "")), str(
        row.get("candidate_action_id", row.get("action_id", ""))
    )


def _label_is_train_eligible(row: dict[str, Any]) -> bool:
    status = str(row.get("closed_loop_label_join_contract_status", "")).lower()
    weights = dict(row.get("return_weights") or {})
    return (
        bool(row.get("closed_loop_label_training_eligible"))
        and bool(row.get("route_executed"))
        and not bool(row.get("hidden_leakage"))
        and status.startswith("strict")
        and "|diagnostic" not in status
        and str(row.get("return_weight_contract")) == C3_RETURN_WEIGHT_CONTRACT
        and float(weights.get("qd_score", -1.0)) == 0.0
        and float(weights.get("duplicate_coverage", -1.0)) == 0.0
    )


def _row_layout(row: dict[str, Any]) -> str:
    return str(row.get("layout_id", row.get("layout", ""))).upper()


def _row_scenario(row: dict[str, Any]) -> str:
    return str(row.get("scenario_cell_id", row.get("scenario_cell", ""))).upper()


def _validate_rows(
    decisions: list[dict[str, Any]],
    labels: list[dict[str, Any]],
    *,
    min_labels_per_decision: int,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    errors: list[str] = []
    labels_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in labels:
        key = _label_key(row)
        if not all(key):
            errors.append("closed-loop label lacks candidate_set_hash or action id")
            continue
        if key in labels_by_key:
            errors.append(f"duplicate closed-loop label key: {key[0]}:{key[1]}")
        if not _label_is_train_eligible(row):
            errors.append(f"label is not strict C3 task-return evidence: {key[0]}:{key[1]}")
            continue
        try:
            float(row.get("score"))
        except (TypeError, ValueError):
            errors.append(f"label has no numeric realized-return score: {key[0]}:{key[1]}")
            continue
        labels_by_key[key] = row

    eligible: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    dropped = Counter()
    for row in decisions:
        candidate_hash = str(row.get("candidate_set_hash", ""))
        layout_id = _row_layout(row)
        scenario = _row_scenario(row)
        if not candidate_hash or candidate_hash in seen_hashes:
            errors.append("decision candidate_set_hash is missing or duplicated")
            continue
        seen_hashes.add(candidate_hash)
        if layout_id not in TRAIN_LAYOUTS | INNER_DEV_LAYOUTS:
            errors.append(f"decision uses forbidden layout {layout_id!r}")
            continue
        if scenario not in ALLOWED_SCENARIO_CELLS:
            errors.append(f"decision uses forbidden scenario cell {scenario!r}")
            continue
        if bool(row.get("policy_may_load_this_sample")) or bool(row.get("planner_may_load_this_sample")):
            errors.append(f"decision {candidate_hash} is policy/planner-loadable")
            continue
        if not bool(row.get("hidden_target_coordinates_redacted")):
            errors.append(f"decision {candidate_hash} lacks hidden-coordinate redaction")
            continue
        feature_names = [str(value).lower() for value in list(row.get("candidate_feature_names") or [])]
        if len(feature_names) != 106:
            errors.append(f"decision {candidate_hash} does not expose the frozen 106D feature ABI")
            continue
        if any(token in name for token in FORBIDDEN_FEATURE_TOKENS for name in feature_names):
            errors.append(f"decision {candidate_hash} leaks diagnostic/telemetry factors into Actor features")
            continue
        candidates = list(row.get("candidate_actions") or [])
        default_index = int(row.get("heuristic_default_action_index", -1))
        if not candidates or not 0 <= default_index < len(candidates):
            errors.append(f"decision {candidate_hash} has no valid CandidateSet/default")
            continue
        action_ids = [str(candidate.get("action_id", "")) for candidate in candidates]
        if not all(action_ids) or len(action_ids) != len(set(action_ids)):
            errors.append(f"decision {candidate_hash} has missing or duplicate action ids")
            continue
        if any(bool(candidate.get("f9_actor_feature_included")) for candidate in candidates):
            errors.append(f"decision {candidate_hash} includes F9 in Actor features")
            continue
        labeled = [action_id for action_id in action_ids if (candidate_hash, action_id) in labels_by_key]
        if action_ids[default_index] not in labeled:
            dropped["missing_labeled_default"] += 1
            continue
        if len(labeled) < int(min_labels_per_decision):
            dropped["too_few_labels"] += 1
            continue
        partition = "train_fit" if layout_id in TRAIN_LAYOUTS else "inner_dev"
        eligible.append(
            {
                "candidate_set_hash": candidate_hash,
                "partition": partition,
                "layout_id": layout_id,
                "scenario_cell_id": scenario,
                "base_seed": int(row.get("base_seed", row.get("layout_seed", row.get("seed", -1)))),
                "labeled_action_count": len(labeled),
            }
        )
    summary = {
        "input_decision_count": len(decisions),
        "input_label_count": len(labels),
        "eligible_decision_count": len(eligible),
        "eligible_label_count": sum(item["labeled_action_count"] for item in eligible),
        "dropped_decisions": dict(sorted(dropped.items())),
        "layout_counts": dict(sorted(Counter(item["layout_id"] for item in eligible).items())),
        "scenario_counts": dict(sorted(Counter(item["scenario_cell_id"] for item in eligible).items())),
    }
    return eligible, summary, errors


def _build(args: argparse.Namespace) -> int:
    output = _resolve(args.output)
    authorization_path = _resolve(args.c3_development_authorization)
    collection_path = _resolve(args.c3_collection_manifest)
    checkpoint_path = _resolve(args.init_checkpoint)
    decisions_path = _resolve(args.candidate_action_decisions_jsonl)
    labels_path = _resolve(args.closed_loop_labels_jsonl)
    errors = _validate_authorization(authorization_path)
    try:
        collection_contract.validate(collection_path, require_phase1_pass=False)
    except (collection_contract.ContractError, OSError, ValueError) as exc:
        errors.append(f"C3 collection manifest is invalid: {exc}")
    checkpoint, checkpoint_errors = _checkpoint_contract(checkpoint_path)
    errors.extend(checkpoint_errors)
    eligible: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    try:
        decisions = _read_jsonl(decisions_path)
        labels = _read_jsonl(labels_path)
        eligible, summary, row_errors = _validate_rows(
            decisions,
            labels,
            min_labels_per_decision=max(1, int(args.min_labels_per_decision)),
        )
        errors.extend(row_errors)
    except EvidenceError as exc:
        errors.append(str(exc))
    assignments = [
        {
            "candidate_set_hash": item["candidate_set_hash"],
            "partition": item["partition"],
            "layout_id": item["layout_id"],
            "scenario_cell_id": item["scenario_cell_id"],
        }
        for item in sorted(eligible, key=lambda value: value["candidate_set_hash"])
    ]
    partitions = {item["partition"] for item in eligible}
    if partitions != {"train_fit", "inner_dev"}:
        errors.append("C3 data lacks map-disjoint train-fit or inner-dev rows")
    for partition in ("train_fit", "inner_dev"):
        scenarios = {item["scenario_cell_id"] for item in eligible if item["partition"] == partition}
        if scenarios != ALLOWED_SCENARIO_CELLS:
            errors.append(f"{partition} does not contain both G0T1 and G1T1")
    if int(summary.get("eligible_decision_count", 0)) < int(args.min_joined_decisions):
        errors.append("eligible decision count is below the frozen C3 minimum")
    if int(summary.get("eligible_label_count", 0)) < int(args.min_joined_labels):
        errors.append("eligible label count is below the frozen C3 minimum")
    permission = not errors
    artifact: dict[str, Any] = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "pass_c3_training_evidence_contract" if permission else "fail_c3_training_evidence_contract",
        "training_input_permission": permission,
        "machine_contract": _binding(MACHINE_CONTRACT),
        "c3_development_authorization": _binding(authorization_path),
        "c3_collection_manifest": _binding(collection_path),
        "init_checkpoint": checkpoint,
        "finetune_contract": {
            "mode": "mandatory_c1b_warm_start_then_staged_finetune",
            "hidden_dim": 384,
            "pool_context": True,
            "freeze_trunk_epochs": 8,
            "unfrozen_trunk_learning_rate_scale": 0.25,
            "scratch_primary_run_allowed": False,
        },
        "candidate_action_decisions": _binding(decisions_path),
        "closed_loop_labels": _binding(labels_path),
        "factor_contract": {
            "scenario_cells": sorted(ALLOWED_SCENARIO_CELLS),
            "G1": "F1+F3_geometry_pressure",
            "T1": "F4+F5_runtime_opportunity",
            "F6": "telemetry_only_zero_return_weight",
            "F9": "detector_stratum_only_not_actor_feature",
            "F2_F7_F8": "diagnostic_only",
            "return_weight_contract": C3_RETURN_WEIGHT_CONTRACT,
        },
        "minimums": {
            "min_labels_per_decision": int(args.min_labels_per_decision),
            "min_joined_decisions": int(args.min_joined_decisions),
            "min_joined_labels": int(args.min_joined_labels),
        },
        "split": {
            "schema": "md_qd_swarm_t32_map_disjoint_c3_split_v1",
            "train_fit_layouts": sorted(TRAIN_LAYOUTS),
            "inner_dev_layouts": sorted(INNER_DEV_LAYOUTS),
            "candidate_set_assignments": assignments,
            "assignment_sha256": _canonical_sha256(assignments),
        },
        "data_summary": summary,
        "validation_errors": sorted(set(errors)),
        "claim_boundary": [
            "This authorizes only C3 return-supervised selector development.",
            "It is not true actor-critic RL, formal QD, validation, blind, or QD+RL synergy evidence.",
        ],
    }
    artifact["payload_sha256"] = _canonical_sha256(artifact)
    _write_json(output, artifact)
    print(json.dumps({"status": artifact["status"], "error_count": len(artifact["validation_errors"])}))
    return 0 if permission else 1


def _validate_manifest(path: Path) -> list[str]:
    if not path.is_file():
        return [f"missing C3 training evidence manifest: {path}"]
    try:
        artifact = _read_json(path)
    except EvidenceError as exc:
        return [str(exc)]
    errors: list[str] = []
    unsigned = dict(artifact)
    recorded_hash = str(unsigned.pop("payload_sha256", ""))
    if recorded_hash != _canonical_sha256(unsigned):
        errors.append("C3 evidence payload hash is stale")
    if str(artifact.get("schema")) != SCHEMA:
        errors.append("wrong C3 training evidence schema")
    if str(artifact.get("status")) != "pass_c3_training_evidence_contract" or not bool(
        artifact.get("training_input_permission")
    ):
        errors.append("C3 training evidence manifest is not permitted")
    errors.extend(_validate_binding(dict(artifact.get("machine_contract") or {}), MACHINE_CONTRACT, "machine contract"))
    errors.extend(
        _validate_binding(
            dict(artifact.get("c3_development_authorization") or {}), C3_AUTHORIZATION, "C3 authorization"
        )
    )
    errors.extend(
        _validate_binding(
            dict(artifact.get("c3_collection_manifest") or {}), C3_COLLECTION_MANIFEST, "C3 collection manifest"
        )
    )
    errors.extend(_validate_authorization(C3_AUTHORIZATION))
    checkpoint = dict(artifact.get("init_checkpoint") or {})
    errors.extend(_validate_binding(checkpoint, WARM_START_CHECKPOINT, "C1b warm-start checkpoint"))
    _, checkpoint_errors = _checkpoint_contract(WARM_START_CHECKPOINT)
    errors.extend(checkpoint_errors)
    finetune = dict(artifact.get("finetune_contract") or {})
    if (
        str(finetune.get("mode")) != "mandatory_c1b_warm_start_then_staged_finetune"
        or int(finetune.get("hidden_dim", -1)) != 384
        or finetune.get("pool_context") is not True
        or int(finetune.get("freeze_trunk_epochs", -1)) != 8
        or float(finetune.get("unfrozen_trunk_learning_rate_scale", -1.0)) != 0.25
        or finetune.get("scratch_primary_run_allowed") is not False
    ):
        errors.append("C3 staged finetune contract is missing or stale")
    for key in ("candidate_action_decisions", "closed_loop_labels"):
        binding = dict(artifact.get(key) or {})
        raw = str(binding.get("path", ""))
        if not raw:
            errors.append(f"missing {key} binding")
            continue
        bound = _resolve(raw)
        if not bound.is_file() or str(binding.get("sha256", "")) != _sha256(bound):
            errors.append(f"{key} binding is missing or stale")
    factor = dict(artifact.get("factor_contract") or {})
    if (
        set(factor.get("scenario_cells") or []) != ALLOWED_SCENARIO_CELLS
        or "telemetry_only" not in str(factor.get("F6", ""))
        or "not_actor_feature" not in str(factor.get("F9", ""))
        or str(factor.get("return_weight_contract")) != C3_RETURN_WEIGHT_CONTRACT
    ):
        errors.append("C3 factor/return contract is missing or stale")
    split = dict(artifact.get("split") or {})
    assignments = list(split.get("candidate_set_assignments") or [])
    if set(split.get("train_fit_layouts") or []) != TRAIN_LAYOUTS:
        errors.append("C3 train layouts are stale")
    if set(split.get("inner_dev_layouts") or []) != INNER_DEV_LAYOUTS:
        errors.append("C3 inner-dev layouts are stale")
    if not assignments or str(split.get("assignment_sha256")) != _canonical_sha256(assignments):
        errors.append("C3 map-disjoint split assignments are missing or stale")
    for item in assignments:
        layout_id = str(item.get("layout_id", ""))
        expected = "train_fit" if layout_id in TRAIN_LAYOUTS else "inner_dev" if layout_id in INNER_DEV_LAYOUTS else ""
        if str(item.get("partition")) != expected or str(item.get("scenario_cell_id")) not in ALLOWED_SCENARIO_CELLS:
            errors.append("C3 split contains a non-map-disjoint or invalid assignment")
            break
    return sorted(set(errors))


def _validate(args: argparse.Namespace) -> int:
    path = _resolve(args.training_evidence_manifest)
    errors = _validate_manifest(path)
    print(json.dumps({"training_evidence_manifest": str(path), "valid": not errors, "errors": errors}))
    return 0 if not errors else 1


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--c3-development-authorization", default=str(C3_AUTHORIZATION))
    build.add_argument("--c3-collection-manifest", default=str(C3_COLLECTION_MANIFEST))
    build.add_argument("--init-checkpoint", default=str(WARM_START_CHECKPOINT))
    build.add_argument("--candidate-action-decisions-jsonl", required=True)
    build.add_argument("--closed-loop-labels-jsonl", required=True)
    build.add_argument("--output", required=True)
    build.add_argument("--min-labels-per-decision", type=int, default=4)
    build.add_argument("--min-joined-decisions", type=int, default=96)
    build.add_argument("--min-joined-labels", type=int, default=384)
    validate = sub.add_parser("validate")
    validate.add_argument("--training-evidence-manifest", required=True)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    return _build(args) if args.command == "build" else _validate(args)


if __name__ == "__main__":
    raise SystemExit(main())
