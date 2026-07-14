"""Execute the attempt-isolated v2 fresh G0/G1 static-binding JobManifest."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from build_t32_descriptor_static_binding_job_manifest_v2 import (
    ATTEMPT_PROMOTION_SCHEMA,
    BATCH_TIMEOUT_SEC,
    MAX_PARALLEL_STATIC_BATCHES,
    MAX_RETRIES_PER_BATCH,
    SCHEMA,
    attempt_artifact_paths,
    attempt_output_roots,
    directory_tree_record,
    validate_job_manifest,
    verify_input_artifacts,
    verify_static_binding_v2_code_hashes,
)
from t32_descriptor_causality_contract import ContractError, file_sha256, load_json, relative_to_repo, resolve_repo_path, write_json


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_SCHEMA = "md_qd_swarm_t32_descriptor_static_binding_execution_summary_v2"
PLAN_SCHEMA = "md_qd_swarm_t32_descriptor_static_binding_execution_plan_v2"


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _immutable_write_json(path: Path, payload: dict[str, Any], *, label: str) -> None:
    if path.exists():
        raise ContractError(f"Refusing to overwrite immutable {label}: {path}")
    write_json(path, payload)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--command-only", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--max-parallel", type=int, default=MAX_PARALLEL_STATIC_BATCHES)
    return parser.parse_args(argv)


def terminate_process_tree(process: subprocess.Popen[str]) -> str:
    """Terminate the host batch runner and every Isaac child it owns."""
    if process.poll() is not None:
        return "already_exited"
    if os.name == "nt":
        result = subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            text=True,
            capture_output=True,
            check=False,
        )
        if result.returncode == 0:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
            if process.poll() is not None:
                return "taskkill_tree"
    process.terminate()
    try:
        process.wait(timeout=30)
        return "terminate"
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=30)
        return "kill"


def _load_verified(manifest_path: Path) -> dict[str, Any]:
    manifest = load_json(manifest_path)
    validate_job_manifest(manifest)
    verify_static_binding_v2_code_hashes(manifest.get("static_code_sha256"))
    verify_input_artifacts(manifest.get("input_artifacts"))
    holdout = Path(str(dict(manifest["input_artifacts"])["holdout_static_eligibility"]["path"]))
    holdout_payload = load_json(holdout)
    if str(holdout_payload.get("gate_status") or "") != "pass_static_profile_eligibility":
        raise ContractError("Fresh-static v2 holdout eligibility is no longer passing")
    return manifest


def _output_dir(manifest_path: Path) -> Path:
    return manifest_path.parent


def _promotion_path(output_dir: Path, job_id: str) -> Path:
    return output_dir / "batch_promotions" / f"{job_id}.json"


def _execution_paths(output_dir: Path) -> dict[str, Path]:
    return {
        "plan": output_dir / "fresh_static_binding_execution_plan_v2.json",
        "summary": output_dir / "fresh_static_binding_execution_summary_v2.json",
        "gate": output_dir / "fresh_static_binding_gate_v2.json",
        "logs": output_dir / "logs",
        "promotions": output_dir / "batch_promotions",
    }


def _require_clean_execution_workspace(output_dir: Path) -> None:
    occupied = [label for label, path in _execution_paths(output_dir).items() if path.exists()]
    if occupied:
        raise ContractError(
            "Fresh-static binding execution workspace is not clean: "
            f"{occupied}. Use a new immutable study directory; do not overwrite prior evidence."
        )


def _command_for_attempt(job: dict[str, Any], attempt_number: int) -> tuple[list[str], str, dict[str, str]]:
    command = [str(value) for value in job["command"]]
    try:
        tag_index = command.index("--tag")
        canonical_tag = str(job["canonical_tag"])
        if command[tag_index + 1] != canonical_tag:
            raise ContractError(f"{job['job_id']} command is not bound to its canonical tag")
    except (ValueError, IndexError) as exc:
        if isinstance(exc, ContractError):
            raise
        raise ContractError(f"{job['job_id']} command lacks a valid --tag binding") from exc
    artifacts = attempt_artifact_paths(job, attempt_number)
    attempt_tag = str(Path(artifacts["batch_summary"]).parent.name).replace("plan02_selected_family_batch_", "")
    command[tag_index + 1] = attempt_tag
    return command, attempt_tag, artifacts


def _command_preview(manifest_path: Path, manifest: dict[str, Any], max_parallel: int) -> dict[str, Any]:
    return {
        "schema": PLAN_SCHEMA,
        "created_at_utc": _timestamp(),
        "job_manifest_path": str(manifest_path),
        "job_manifest_sha256": file_sha256(manifest_path),
        "job_manifest_payload_sha256": manifest["payload_sha256"],
        "execution_started": False,
        "evidence_eligible": False,
        "max_parallel": int(max_parallel),
        "batch_timeout_sec": int(manifest["execution"]["batch_timeout_sec"]),
        "maximum_retries_per_batch": int(manifest["execution"]["max_retries_per_batch"]),
        "attempt_isolated": True,
        "jobs": [
            {
                "job_id": str(job["job_id"]),
                "geometry_level": str(job["geometry_level"]),
                "scenario_cells": list(job["scenario_cells"]),
                "attempt": 1,
                "attempt_tag": _command_for_attempt(job, 1)[1],
                "command": _command_for_attempt(job, 1)[0],
                "attempt_artifacts": _command_for_attempt(job, 1)[2],
            }
            for job in manifest["batch_jobs"]
        ],
        "claim_boundary": "Command-only is read-only. Only --execute launches static target generation/audits; this runner has no runtime, oracle, or training command.",
    }


def _write_execution_plan(manifest_path: Path, manifest: dict[str, Any], *, max_parallel: int) -> Path:
    plan = _command_preview(manifest_path, manifest, max_parallel)
    plan["execution_started"] = True
    path = _execution_paths(_output_dir(manifest_path))["plan"]
    _immutable_write_json(path, plan, label="fresh-static execution plan")
    return path


def _assert_attempt_outputs_absent(artifacts: dict[str, str], *, job_id: str, attempt_number: int) -> None:
    occupied = [str(path) for path in attempt_output_roots(artifacts) if path.exists()]
    if occupied:
        raise ContractError(
            f"{job_id} attempt {attempt_number} would reuse existing output roots: {occupied}. "
            "Start a new immutable study instead."
        )


def _artifact_record(path_text: str) -> dict[str, str]:
    path = resolve_repo_path(path_text)
    if not path.is_file():
        raise ContractError(f"Attempt promotion requires missing artifact: {path}")
    return {"path": relative_to_repo(path), "sha256": file_sha256(path)}


def _promote_attempt(
    *,
    manifest_path: Path,
    manifest: dict[str, Any],
    job: dict[str, Any],
    attempt_number: int,
    attempt_tag: str,
    artifacts: dict[str, str],
    output_dir: Path,
) -> dict[str, Any]:
    destination = _promotion_path(output_dir, str(job["job_id"]))
    if destination.exists():
        raise ContractError(f"Attempt promotion already exists for {job['job_id']}: {destination}")
    required_files = {
        key: value
        for key, value in artifacts.items()
        if key != "target_manifest_root"
    }
    records = {key: _artifact_record(value) for key, value in required_files.items()}
    target_root = resolve_repo_path(artifacts["target_manifest_root"])
    target_tree = directory_tree_record(target_root)
    payload = {
        "schema": ATTEMPT_PROMOTION_SCHEMA,
        "created_at_utc": _timestamp(),
        "job_manifest_path": str(manifest_path),
        "job_manifest_sha256": file_sha256(manifest_path),
        "job_manifest_payload_sha256": manifest["payload_sha256"],
        "job_id": str(job["job_id"]),
        "geometry_level": str(job["geometry_level"]),
        "canonical_tag": str(job["canonical_tag"]),
        "attempt": int(attempt_number),
        "attempt_tag": attempt_tag,
        "attempt_artifacts": artifacts,
        "artifact_records": records,
        "target_manifest_tree": target_tree,
        "promotion_status": "promoted_immutable_attempt_pointer",
        "canonical_outputs_materialized": False,
        "claim_boundary": "This pointer promotes one complete isolated static-batch attempt. It is not runtime, training, oracle, or descriptor-causality evidence.",
    }
    _immutable_write_json(destination, payload, label=f"{job['job_id']} attempt promotion")
    return {"path": str(destination), "sha256": file_sha256(destination), "attempt_tag": attempt_tag}


def _start_job(job: dict[str, Any], *, output_dir: Path, attempt: int) -> dict[str, Any]:
    attempt_number = int(attempt) + 1
    command, attempt_tag, artifacts = _command_for_attempt(job, attempt_number)
    _assert_attempt_outputs_absent(artifacts, job_id=str(job["job_id"]), attempt_number=attempt_number)
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{job['job_id']}_attempt_{attempt_number}.log"
    if log_path.exists():
        raise ContractError(
            f"Refusing to overwrite static-binding v2 log {log_path}. Use a new immutable study directory."
        )
    handle = log_path.open("x", encoding="utf-8", newline="")
    handle.write(f"started_utc={_timestamp()}\n")
    handle.write(f"attempt={attempt_number}\n")
    handle.write(f"attempt_tag={attempt_tag}\n")
    handle.write(f"command={subprocess.list2cmdline(command)}\n\n")
    handle.flush()
    process = subprocess.Popen(
        command,
        cwd=str(ROOT),
        stdout=handle,
        stderr=subprocess.STDOUT,
        text=True,
        env=os.environ.copy(),
    )
    return {
        "job": job,
        "attempt": int(attempt),
        "attempt_tag": attempt_tag,
        "attempt_artifacts": artifacts,
        "process": process,
        "handle": handle,
        "log_path": log_path,
        "started_monotonic": time.monotonic(),
    }


def _finish_job(active: dict[str, Any], *, timed_out: bool, termination_method: str) -> dict[str, Any]:
    process: subprocess.Popen[str] = active["process"]
    active["handle"].close()
    job = dict(active["job"])
    returncode = int(process.returncode if process.returncode is not None else -999)
    return {
        "job_id": str(job["job_id"]),
        "geometry_level": str(job["geometry_level"]),
        "scenario_cells": list(job["scenario_cells"]),
        "attempt": int(active["attempt"]) + 1,
        "attempt_tag": str(active["attempt_tag"]),
        "attempt_artifacts": dict(active["attempt_artifacts"]),
        "returncode": returncode,
        "wall_time_sec": round(time.monotonic() - float(active["started_monotonic"]), 3),
        "batch_timeout_sec": BATCH_TIMEOUT_SEC,
        "timed_out": bool(timed_out),
        "termination_method": termination_method,
        "log_path": str(active["log_path"]),
        "status": "inner_batch_completed" if returncode == 0 and not timed_out else "execution_failed",
        "evidence_eligible": False,
    }


def execute_manifest(manifest_path: Path, manifest: dict[str, Any], max_parallel: int) -> dict[str, Any]:
    output_dir = _output_dir(manifest_path)
    timeout_sec = int(manifest["execution"]["batch_timeout_sec"])
    max_retries = int(manifest["execution"]["max_retries_per_batch"])
    queued: list[tuple[dict[str, Any], int]] = [(dict(job), 0) for job in manifest["batch_jobs"]]
    active: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    while queued or active:
        while queued and len(active) < max_parallel:
            job, attempt = queued.pop(0)
            active.append(_start_job(job, output_dir=output_dir, attempt=attempt))
        next_active: list[dict[str, Any]] = []
        for item in active:
            process: subprocess.Popen[str] = item["process"]
            elapsed = time.monotonic() - float(item["started_monotonic"])
            timed_out = bool(elapsed > timeout_sec and process.poll() is None)
            termination_method = "not_required"
            if timed_out:
                termination_method = terminate_process_tree(process)
            if process.poll() is None:
                next_active.append(item)
                continue
            row = _finish_job(item, timed_out=timed_out, termination_method=termination_method)
            if row["status"] == "inner_batch_completed":
                try:
                    row["promotion"] = _promote_attempt(
                        manifest_path=manifest_path,
                        manifest=manifest,
                        job=dict(item["job"]),
                        attempt_number=int(row["attempt"]),
                        attempt_tag=str(row["attempt_tag"]),
                        artifacts=dict(row["attempt_artifacts"]),
                        output_dir=output_dir,
                    )
                    row["status"] = "completed_and_promoted"
                except ContractError as exc:
                    row["status"] = "execution_failed"
                    row["promotion_error"] = str(exc)
            records.append(row)
            if row["status"] != "completed_and_promoted" and int(item["attempt"]) < max_retries:
                queued.append((dict(item["job"]), int(item["attempt"]) + 1))
        active = next_active
        if active:
            time.sleep(1.0)

    latest: dict[str, dict[str, Any]] = {}
    for row in records:
        latest[str(row["job_id"])] = row
    final_records = [latest[str(job["job_id"])] for job in manifest["batch_jobs"] if str(job["job_id"]) in latest]
    summary = {
        "schema": SUMMARY_SCHEMA,
        "created_at_utc": _timestamp(),
        "job_manifest_path": str(manifest_path),
        "job_manifest_sha256": file_sha256(manifest_path),
        "job_manifest_payload_sha256": manifest["payload_sha256"],
        "runner_sha256": file_sha256(Path(__file__).resolve()),
        "batch_timeout_sec": timeout_sec,
        "maximum_retries_per_batch": max_retries,
        "attempt_isolated": True,
        "execution_attempt_count": len(records),
        "completed_batch_count": len(final_records),
        "execution_success_count": sum(1 for row in final_records if row["status"] == "completed_and_promoted"),
        "execution_failure_count": sum(1 for row in final_records if row["status"] != "completed_and_promoted"),
        "timed_out_attempt_count": sum(1 for row in records if bool(row["timed_out"])),
        "records": records,
        "final_records": final_records,
        "evidence_eligible": False,
        "next_action": "Run the v2 static-binding auditor; execution status and immutable attempt promotion are distinct from the static binding gate.",
    }
    _immutable_write_json(
        _execution_paths(output_dir)["summary"], summary, label="fresh-static execution summary"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    manifest_path = Path(args.job_manifest).resolve()
    try:
        manifest = _load_verified(manifest_path)
    except ContractError as exc:
        print(f"fresh-static binding v2 runner blocked: {exc}")
        return 2
    if not 1 <= int(args.max_parallel) <= MAX_PARALLEL_STATIC_BATCHES:
        print("fresh-static binding v2 runner blocked: --max-parallel must be within the manifest cap")
        return 2
    if args.command_only:
        print(json.dumps(_command_preview(manifest_path, manifest, int(args.max_parallel)), indent=2, sort_keys=True))
        return 0
    try:
        _require_clean_execution_workspace(_output_dir(manifest_path))
        _write_execution_plan(manifest_path, manifest, max_parallel=int(args.max_parallel))
        summary = execute_manifest(manifest_path, manifest, int(args.max_parallel))
        from audit_t32_descriptor_static_binding_v2 import audit_manifest

        gate = audit_manifest(
            manifest_path,
            execution_summary_path=_execution_paths(_output_dir(manifest_path))["summary"],
            write_gate=True,
        )
    except ContractError as exc:
        print(f"fresh-static binding v2 execution blocked: {exc}")
        return 2
    print(_execution_paths(_output_dir(manifest_path))["gate"])
    return 0 if int(summary["execution_failure_count"]) == 0 and bool(gate.get("passed")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
