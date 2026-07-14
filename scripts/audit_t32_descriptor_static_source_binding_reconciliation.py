"""Fail-closed reconciliation of historical static binding and current preflight code.

This audit never invokes the static runner's ``--execute`` branch.  It keeps
the completed r4 static gate as historical evidence, while binding a distinct
current-code JobManifest and command-only preview to their actual bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from build_t32_descriptor_static_binding_job_manifest_v2 import (
    STATIC_BINDING_CODE_PATHS,
    current_static_binding_v2_code_hashes,
    validate_job_manifest,
    verify_input_artifacts,
)
from t32_descriptor_causality_contract import ContractError, file_sha256, load_json, relative_to_repo, resolve_repo_path, write_json


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_t32_descriptor_static_source_binding_reconciliation_audit_v1"
PASS_GATE = "pass_current_static_source_and_preflight_binding_no_execution"
FAIL_GATE = "fail_current_static_source_and_preflight_binding"
DEFAULT_HISTORICAL_GATE = (
    "paper_notes/t32_descriptor_static_binding_train_innerdev9256_9259_20260711_r4/"
    "fresh_static_binding_gate_v2.json"
)
DEFAULT_CURRENT_MANIFEST = (
    "debug/t32_descriptor_static_binding_current_code_preflight_20260713/"
    "fresh_static_binding_job_manifest_v2.json"
)
DEFAULT_COMMAND_ONLY_PLAN = (
    "debug/t32_descriptor_static_binding_current_code_preflight_20260713/"
    "command_only_execution_plan_v2.json"
)
DEFAULT_STATUS = "T32_SPLIT_PLANS_2026-07-07/CURRENT_STATUS.json"


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _repo_path(value: str) -> Path:
    candidate = Path(value)
    return candidate.resolve() if candidate.is_absolute() else (ROOT / candidate).resolve()


def _require_file(value: str, label: str) -> Path:
    path = _repo_path(value)
    if not path.is_file():
        raise ContractError(f"Missing {label}: {path}")
    return path


def _record(path: Path) -> dict[str, Any]:
    return {
        "path": relative_to_repo(path),
        "sha256": file_sha256(path),
        "size_bytes": int(path.stat().st_size),
    }


def _check(checks: list[dict[str, Any]], name: str, passed: bool, evidence: Any) -> None:
    checks.append({"id": name, "passed": bool(passed), "evidence": evidence})


def _as_dict(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ContractError(f"{label} must be an object")
    return dict(value)


def _job_expected_paths(plan: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    for job in plan.get("jobs") or []:
        if not isinstance(job, dict):
            continue
        artifacts = job.get("attempt_artifacts")
        if not isinstance(artifacts, dict):
            continue
        paths.extend(str(value) for value in artifacts.values())
    return sorted(set(paths))


def _plan_jobs_match_manifest(manifest: dict[str, Any], plan: dict[str, Any]) -> tuple[bool, list[str]]:
    manifest_jobs = manifest.get("batch_jobs")
    preview_jobs = plan.get("jobs")
    if not isinstance(manifest_jobs, list) or not isinstance(preview_jobs, list):
        return False, ["job list missing or malformed"]
    errors: list[str] = []
    if len(manifest_jobs) != len(preview_jobs):
        errors.append("job count differs")
        return False, errors
    manifest_by_id = {
        str(job.get("job_id") or ""): job for job in manifest_jobs if isinstance(job, dict)
    }
    for preview in preview_jobs:
        if not isinstance(preview, dict):
            errors.append("preview job malformed")
            continue
        job_id = str(preview.get("job_id") or "")
        source = manifest_by_id.get(job_id)
        if source is None:
            errors.append(f"unknown preview job: {job_id}")
            continue
        for key in ("geometry_level", "scenario_cells"):
            if preview.get(key) != source.get(key):
                errors.append(f"{job_id}:{key} differs from manifest")
        if int(preview.get("attempt", 0)) != 1:
            errors.append(f"{job_id}:command-only attempt must be 1")
        command = preview.get("command")
        if not isinstance(command, list) or not command:
            errors.append(f"{job_id}:command missing")
    return not errors, errors


def audit(
    *,
    historical_gate_path: Path,
    current_manifest_path: Path,
    command_only_plan_path: Path,
    status_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    if output_path.exists():
        raise ContractError(f"Refusing to overwrite immutable reconciliation audit: {output_path}")
    if not output_path.parent.is_dir():
        raise ContractError(f"Reconciliation audit parent must already exist: {output_path.parent}")

    historical_gate = _as_dict(load_json(historical_gate_path), "historical gate")
    manifest = _as_dict(load_json(current_manifest_path), "current manifest")
    command_only_plan = _as_dict(load_json(command_only_plan_path), "command-only plan")
    status = _as_dict(load_json(status_path), "current status")
    checks: list[dict[str, Any]] = []

    historical_code = _as_dict(historical_gate.get("static_code_sha256"), "historical static_code_sha256")
    current_code = current_static_binding_v2_code_hashes()
    manifest_code = _as_dict(manifest.get("static_code_sha256"), "current manifest static_code_sha256")
    all_code_keys = sorted(set(historical_code) | set(current_code) | set(manifest_code))
    relation = {
        label: {
            "historical_sha256": str(historical_code.get(label) or "").lower() or None,
            "current_sha256": current_code.get(label),
            "current_manifest_sha256": str(manifest_code.get(label) or "").lower() or None,
            "relationship": (
                "same_hash"
                if str(historical_code.get(label) or "").lower() == current_code.get(label)
                else "historical_current_source_diverged"
            ),
        }
        for label in all_code_keys
    }
    changed_labels = [label for label, item in relation.items() if item["relationship"] != "same_hash"]
    _check(
        checks,
        "historical_static_gate_is_preserved_as_historical_evidence",
        historical_gate.get("schema") == "md_qd_swarm_t32_descriptor_static_binding_gate_v2"
        and historical_gate.get("gate_status") == "pass_fresh_train_innerdev_gxt_static_binding_v2",
        {
            "historical_gate": _record(historical_gate_path),
            "gate_status": historical_gate.get("gate_status"),
            "claim_boundary": historical_gate.get("claim_boundary"),
        },
    )
    _check(
        checks,
        "historical_current_difference_is_explicit_not_retroactive",
        changed_labels == ["static_binding_contract_helpers"],
        {"changed_labels": changed_labels, "relation": relation},
    )
    _check(
        checks,
        "restored_target_leakage_auditor_matches_historical_binding",
        relation.get("target_leakage_auditor", {}).get("relationship") == "same_hash"
        and relation.get("target_leakage_auditor", {}).get("current_sha256")
        == "d90ae3d59917ff6497e3414fe60aa577a615023dc7cd9ade4cd129f105857986",
        relation.get("target_leakage_auditor"),
    )

    manifest_errors: list[str] = []
    try:
        validate_job_manifest(manifest)
        verify_input_artifacts(manifest.get("input_artifacts"))
    except ContractError as exc:
        manifest_errors.append(str(exc))
    payload = dict(manifest)
    recorded_payload = str(payload.pop("payload_sha256", "")).lower()
    _check(
        checks,
        "current_manifest_is_current_source_and_input_bound",
        not manifest_errors
        and recorded_payload == _canonical_sha(payload)
        and manifest_code == current_code,
        {
            "manifest": _record(current_manifest_path),
            "payload_sha256": recorded_payload,
            "current_code_sha256": current_code,
            "manifest_validation_errors": manifest_errors,
        },
    )

    jobs_match, job_errors = _plan_jobs_match_manifest(manifest, command_only_plan)
    execution_paths = {
        "execution_plan": current_manifest_path.parent / "fresh_static_binding_execution_plan_v2.json",
        "execution_summary": current_manifest_path.parent / "fresh_static_binding_execution_summary_v2.json",
        "execution_gate": current_manifest_path.parent / "fresh_static_binding_gate_v2.json",
        "logs": current_manifest_path.parent / "logs",
        "batch_promotions": current_manifest_path.parent / "batch_promotions",
    }
    occupied_execution_paths = [
        label for label, path in execution_paths.items() if path.exists()
    ]
    expected_attempt_paths = _job_expected_paths(command_only_plan)
    occupied_attempt_paths = [
        str(path) for path in expected_attempt_paths if _repo_path(path).exists()
    ]
    _check(
        checks,
        "command_only_preview_is_bound_and_execution_free",
        command_only_plan.get("schema") == "md_qd_swarm_t32_descriptor_static_binding_execution_plan_v2"
        and str(command_only_plan.get("job_manifest_sha256") or "").lower() == file_sha256(current_manifest_path)
        and str(command_only_plan.get("job_manifest_payload_sha256") or "").lower() == recorded_payload
        and command_only_plan.get("execution_started") is False
        and command_only_plan.get("evidence_eligible") is False
        and jobs_match
        and not occupied_execution_paths
        and not occupied_attempt_paths,
        {
            "command_only_plan": _record(command_only_plan_path),
            "job_errors": job_errors,
            "occupied_execution_paths": occupied_execution_paths,
            "occupied_attempt_paths": occupied_attempt_paths,
            "expected_attempt_path_count": len(expected_attempt_paths),
        },
    )

    c3_binding = _as_dict(status.get("c3_source_binding"), "CURRENT_STATUS c3_source_binding")
    descriptor_authority = _as_dict(
        status.get("descriptor_causality_authority"), "CURRENT_STATUS descriptor_causality_authority"
    )
    fresh_static_authority = _as_dict(
        descriptor_authority.get("fresh_static_binding"), "CURRENT_STATUS fresh_static_binding"
    )
    _check(
        checks,
        "authority_preserves_c3_negative_and_static_execution_block",
        c3_binding.get("gate_status") == "pass_c3_current_executor_source_binding"
        and "does not repair the runtime-opportunity failure" in str(c3_binding.get("claim_boundary") or "")
        and fresh_static_authority.get("status") == "descriptor_static_binding_missing_or_invalid"
        and fresh_static_authority.get("runtime_or_training_permission") is False,
        {
            "status": _record(status_path),
            "c3_source_binding_gate": c3_binding.get("gate_status"),
            "fresh_static_status": fresh_static_authority.get("status"),
            "fresh_static_runtime_or_training_permission": fresh_static_authority.get(
                "runtime_or_training_permission"
            ),
        },
    )

    failed = [check["id"] for check in checks if not check["passed"]]
    result = {
        "schema": SCHEMA,
        "created_at_utc": _timestamp(),
        "auditor": _record(Path(__file__).resolve()),
        "historical_static_gate": {
            "record": _record(historical_gate_path),
            "recorded_gate_status": historical_gate.get("gate_status"),
            "recorded_static_code_sha256": historical_code,
        },
        "current_preflight": {
            "job_manifest": _record(current_manifest_path),
            "job_manifest_payload_sha256": recorded_payload,
            "command_only_plan": _record(command_only_plan_path),
            "current_static_code_sha256": current_code,
            "static_code_paths": STATIC_BINDING_CODE_PATHS,
        },
        "historical_current_source_relation": relation,
        "checks": checks,
        "failed_checks": failed,
        "passed": not failed,
        "gate_status": PASS_GATE if not failed else FAIL_GATE,
        "execution_proof": {
            "isaac_started": False,
            "static_execute_started": False,
            "runtime_or_training_started": False,
            "validation64_started": False,
            "blind128_started": False,
            "basis": "Current command-only plan has execution_started=false, no execution workspace or attempt artifacts exist, and this audit never calls a runner.",
        },
        "claim_boundary": (
            "This binds current static-target source and a command-only preflight only. "
            "The r4 gate remains historical execution evidence and is not recast as current-source execution. "
            "No Isaac, static execution, C3 collection/training, C4/C5, validation64, or blind128 was started."
        ),
        "next_gate": "blocked_pending_separate_authorization_for_any_fresh_static_execution",
    }
    write_json(output_path, result)
    return result


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-gate", default=DEFAULT_HISTORICAL_GATE)
    parser.add_argument("--current-manifest", default=DEFAULT_CURRENT_MANIFEST)
    parser.add_argument("--command-only-plan", default=DEFAULT_COMMAND_ONLY_PLAN)
    parser.add_argument("--status", default=DEFAULT_STATUS)
    parser.add_argument("--output", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        result = audit(
            historical_gate_path=_require_file(args.historical_gate, "historical static gate"),
            current_manifest_path=_require_file(args.current_manifest, "current preflight manifest"),
            command_only_plan_path=_require_file(args.command_only_plan, "command-only plan"),
            status_path=_require_file(args.status, "current status"),
            output_path=_repo_path(args.output),
        )
    except ContractError as exc:
        print(f"static source-binding reconciliation blocked: {exc}")
        return 2
    print(json.dumps({"output": str(_repo_path(args.output)), "gate_status": result["gate_status"], "failed_checks": result["failed_checks"]}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
