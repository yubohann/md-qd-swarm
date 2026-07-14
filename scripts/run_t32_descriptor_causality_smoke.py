"""Execute a bounded, fail-closed G1T0 descriptor-causality smoke manifest."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from build_t32_descriptor_static_binding_job_manifest_v2 import directory_tree_record
from t32_descriptor_causality_smoke_contract_v2 import (
    require_smoke_v2_manifest_shape,
    verify_smoke_v2_runtime_code_hashes,
)
from t32_descriptor_causality_contract import (
    ContractError,
    REPO_ROOT,
    file_sha256,
    load_json,
    verify_artifact_records,
    write_json,
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--command-only", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--max-parallel", type=int, default=4)
    return parser.parse_args(argv)


def _load_verified_manifest(path: Path) -> dict[str, Any]:
    manifest = load_json(path)
    require_smoke_v2_manifest_shape(manifest)
    verify_smoke_v2_runtime_code_hashes(manifest.get("runtime_code_sha256"))
    verify_artifact_records(manifest.get("input_artifacts"))
    target_tree = (manifest.get("input_artifacts") or {}).get("target_manifest_tree")
    if not isinstance(target_tree, dict):
        raise ContractError("Descriptor smoke JobManifest lacks target-manifest-tree provenance")
    if directory_tree_record(Path(str(target_tree.get("path") or ""))) != target_tree:
        raise ContractError("Descriptor smoke target-manifest tree is stale")
    return manifest


def _command_for_job(
    manifest_path: Path, manifest: dict[str, Any], job: dict[str, Any]
) -> list[str]:
    row_adapter = REPO_ROOT / "scripts" / "run_t32_descriptor_activation_row.py"
    return [
        sys.executable,
        str(row_adapter),
        "--job-manifest",
        str(manifest_path),
        "--job-id",
        str(job["job_id"]),
    ]


def _job_record(
    *, manifest_path: Path, manifest_hash: str, manifest: dict[str, Any], job: dict[str, Any], command: list[str]
) -> dict[str, Any]:
    return {
        "schema": "md_qd_swarm_t32_descriptor_causality_smoke_job_execution_v1",
        "created_at_utc": _timestamp(),
        "job_manifest_path": str(manifest_path),
        "job_manifest_sha256": manifest_hash,
        "runtime_code_sha256": manifest["runtime_code_sha256"],
        "job_id": str(job["job_id"]),
        "seed": int(job["seed"]),
        "descriptor_token_index": int(job["descriptor_token_index"]),
        "scenario_cell": "G1T0",
        "anchor_decision_update_index": -1,
        "runtime_retask_enabled": False,
        "command": command,
        "command_line": subprocess.list2cmdline(command),
        "status": "planned",
        "evidence_eligible": False,
    }


def _write_plan(manifest_path: Path, manifest: dict[str, Any], *, execute: bool, max_parallel: int) -> Path:
    output_dir = Path(manifest["execution"]["output_dir"])
    manifest_hash = file_sha256(manifest_path)
    plan = {
        "schema": "md_qd_swarm_t32_descriptor_causality_smoke_execution_plan_v1",
        "created_at_utc": _timestamp(),
        "job_manifest_path": str(manifest_path),
        "job_manifest_sha256": manifest_hash,
        "invocation_mode": "execute" if execute else "command_only",
        "run_state": "ready_to_execute" if execute else "planned_only",
        "execution_started": False,
        "execution_completed": False,
        "evidence_eligible": False,
        "max_parallel": int(max_parallel),
        "planned_job_count": len(manifest["jobs"]),
        "jobs": [
            {
                "job_id": job["job_id"],
                "output_dir": job["output_dir"],
                "command": _command_for_job(manifest_path, manifest, job),
            }
            for job in manifest["jobs"]
        ],
        "note": (
            "Only --execute launches bounded Isaac rows. Every row uses actor_on, token_index, "
            "G1T0, and runtime retask disabled."
        ),
    }
    path = output_dir / "descriptor_causality_smoke_execution_plan.json"
    write_json(path, plan)
    return path


def _set_plan_state(path: Path, **updates: Any) -> None:
    plan = load_json(path)
    plan.update(updates)
    plan["updated_at_utc"] = _timestamp()
    write_json(path, plan)


def _start_job(
    *, manifest_path: Path, manifest_hash: str, manifest: dict[str, Any], job: dict[str, Any]
) -> dict[str, Any]:
    job_dir = Path(job["output_dir"])
    if job_dir.exists():
        raise ContractError(
            f"Refusing to overwrite descriptor smoke job directory: {job_dir}. "
            "Use a fresh study/output directory after investigating the prior row."
        )
    job_dir.mkdir(parents=True, exist_ok=False)
    command = _command_for_job(manifest_path, manifest, job)
    record = _job_record(
        manifest_path=manifest_path,
        manifest_hash=manifest_hash,
        manifest=manifest,
        job=job,
        command=command,
    )
    record["status"] = "running"
    record["started_at_utc"] = _timestamp()
    write_json(job_dir / "job_execution_record.json", record)
    stdout_handle = (job_dir / "stdout.log").open("w", encoding="utf-8", newline="")
    stderr_handle = (job_dir / "stderr.log").open("w", encoding="utf-8", newline="")
    process = subprocess.Popen(
        command,
        cwd=str(REPO_ROOT),
        stdout=stdout_handle,
        stderr=stderr_handle,
        text=True,
        env=os.environ.copy(),
    )
    return {
        "job": job,
        "job_dir": job_dir,
        "record": record,
        "process": process,
        "stdout": stdout_handle,
        "stderr": stderr_handle,
        "started_monotonic": time.monotonic(),
    }


def _finalize_job(active: dict[str, Any], *, timed_out: bool) -> dict[str, Any]:
    process: subprocess.Popen[str] = active["process"]
    active["stdout"].close()
    active["stderr"].close()
    record = dict(active["record"])
    record["finished_at_utc"] = _timestamp()
    record["wall_time_sec"] = round(time.monotonic() - float(active["started_monotonic"]), 3)
    record["returncode"] = process.returncode
    record["timed_out"] = bool(timed_out)
    record["status"] = "completed" if process.returncode == 0 and not timed_out else "execution_failed"
    record["evidence_eligible"] = False
    write_json(Path(active["job_dir"]) / "job_execution_record.json", record)
    return {
        "job_id": record["job_id"],
        "status": record["status"],
        "returncode": record["returncode"],
        "timed_out": record["timed_out"],
        "wall_time_sec": record["wall_time_sec"],
    }


def execute_manifest(manifest_path: Path, manifest: dict[str, Any], max_parallel: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest_hash = file_sha256(manifest_path)
    queue = list(manifest["jobs"])
    active: list[dict[str, Any]] = []
    completed: list[dict[str, Any]] = []
    row_timeout = int(manifest["execution"]["row_timeout_sec"])
    while queue or active:
        while queue and len(active) < max_parallel:
            active.append(
                _start_job(
                    manifest_path=manifest_path,
                    manifest_hash=manifest_hash,
                    manifest=manifest,
                    job=queue.pop(0),
                )
            )
        next_active: list[dict[str, Any]] = []
        for item in active:
            process: subprocess.Popen[str] = item["process"]
            elapsed = time.monotonic() - float(item["started_monotonic"])
            timed_out = elapsed > row_timeout
            if timed_out and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=30)
            if process.poll() is None:
                next_active.append(item)
            else:
                completed.append(_finalize_job(item, timed_out=timed_out))
        active = next_active
        if active:
            time.sleep(1.0)
    summary = {
        "schema": "md_qd_swarm_t32_descriptor_causality_smoke_execution_summary_v1",
        "created_at_utc": _timestamp(),
        "job_manifest_path": str(manifest_path),
        "job_manifest_sha256": manifest_hash,
        "completed_job_count": len(completed),
        "execution_success_count": sum(1 for row in completed if row["status"] == "completed"),
        "execution_failure_count": sum(1 for row in completed if row["status"] != "completed"),
        "rows": completed,
        "note": "Execution status is distinct from descriptor-causality evidence; run the auditor before interpreting rows.",
    }
    write_json(Path(manifest["execution"]["output_dir"]) / "descriptor_causality_smoke_execution_summary.json", summary)
    return completed, summary


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not 1 <= int(args.max_parallel) <= 4:
        print("descriptor causality runner blocked: max-parallel must be within 1..4")
        return 2
    manifest_path = Path(args.job_manifest).resolve()
    try:
        manifest = _load_verified_manifest(manifest_path)
        plan_path = _write_plan(
            manifest_path, manifest, execute=bool(args.execute), max_parallel=int(args.max_parallel)
        )
    except ContractError as exc:
        print(f"descriptor causality runner blocked: {exc}")
        return 2
    if bool(args.command_only):
        print(plan_path)
        return 0

    _set_plan_state(plan_path, run_state="running", execution_started=True)
    try:
        _, execution_summary = execute_manifest(manifest_path, manifest, int(args.max_parallel))
        from audit_t32_descriptor_causality_smoke import audit_manifest

        gate = audit_manifest(manifest_path)
    except ContractError as exc:
        _set_plan_state(
            plan_path,
            run_state="execution_blocked",
            execution_completed=False,
            execution_error=str(exc),
        )
        print(f"descriptor causality execution blocked: {exc}")
        return 2
    execution_failed = int(execution_summary["execution_failure_count"]) > 0
    passed = not execution_failed and bool(gate.get("passed"))
    _set_plan_state(
        plan_path,
        run_state="completed_pass" if passed else "completed_fail",
        execution_completed=True,
        execution_failure_count=int(execution_summary["execution_failure_count"]),
        activation_gate_status=str(gate.get("gate_status") or ""),
    )
    print(Path(manifest["execution"]["output_dir"]) / "descriptor_causality_smoke_gate.json")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
