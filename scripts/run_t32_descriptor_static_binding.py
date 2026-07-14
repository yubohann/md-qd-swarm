"""Execute or inspect the bounded fresh G0/G1 static-target binding manifest."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from build_t32_descriptor_static_binding_job_manifest import (
    SCHEMA,
    validate_job_manifest,
    verify_static_binding_code_hashes,
)
from t32_descriptor_causality_contract import ContractError, file_sha256, load_json, write_json


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--command-only", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--max-parallel", type=int, default=2)
    return parser.parse_args(argv)


def _artifact_valid(path: Path, expected: str) -> bool:
    if not path.is_file():
        return False
    try:
        payload = load_json(path)
    except ContractError:
        return False
    return str(payload.get("gate_status") or "") == expected


def _load_verified(path: Path) -> dict[str, Any]:
    manifest = load_json(path)
    validate_job_manifest(manifest)
    verify_static_binding_code_hashes(manifest.get("static_code_sha256"))
    artifacts = manifest.get("input_artifacts") or {}
    holdout = artifacts.get("holdout_static_eligibility") or {}
    holdout_path = Path(str(holdout.get("path") or ""))
    if not holdout_path.is_file() or str(holdout.get("sha256") or "").lower() != file_sha256(holdout_path).lower():
        raise ContractError("Fresh-static binding holdout eligibility record is missing or stale")
    if not _artifact_valid(holdout_path, "pass_static_profile_eligibility"):
        raise ContractError("Fresh-static binding holdout eligibility is no longer passing")
    return manifest


def _manifest_output_dir(manifest_path: Path) -> Path:
    # The builder always writes the manifest directly beneath its study root.
    return manifest_path.parent


def _write_execution_plan(manifest_path: Path, manifest: dict[str, Any], *, execute: bool, max_parallel: int) -> Path:
    output_dir = _manifest_output_dir(manifest_path)
    plan = {
        "schema": "md_qd_swarm_t32_descriptor_static_binding_execution_plan_v1",
        "created_at_utc": _timestamp(),
        "job_manifest_path": str(manifest_path),
        "job_manifest_sha256": file_sha256(manifest_path),
        "execution_started": bool(execute),
        "evidence_eligible": False,
        "max_parallel": int(max_parallel),
        "jobs": [
            {
                "job_id": job["job_id"],
                "geometry_level": job["geometry_level"],
                "scenario_cells": job["scenario_cells"],
                "command": job["command"],
            }
            for job in manifest["batch_jobs"]
        ],
        "claim_boundary": "Only --execute launches static target generation/audits; no runtime, oracle, or training command exists in this runner.",
    }
    path = output_dir / "fresh_static_binding_execution_plan.json"
    write_json(path, plan)
    return path


def _start_job(job: dict[str, Any], *, output_dir: Path) -> dict[str, Any]:
    job_id = str(job["job_id"])
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{job_id}.log"
    if log_path.exists():
        raise ContractError(
            f"Refusing to overwrite static binding log {log_path}. Use a fresh study directory after inspection."
        )
    handle = log_path.open("w", encoding="utf-8", newline="")
    handle.write(f"started_utc={_timestamp()}\n")
    handle.write(f"command={subprocess.list2cmdline(list(job['command']))}\n\n")
    handle.flush()
    process = subprocess.Popen(
        list(job["command"]),
        cwd=str(Path(__file__).resolve().parents[1]),
        stdout=handle,
        stderr=subprocess.STDOUT,
        text=True,
        env=os.environ.copy(),
    )
    return {
        "job": job,
        "process": process,
        "handle": handle,
        "log_path": log_path,
        "started": time.monotonic(),
    }


def _finish_job(active: dict[str, Any]) -> dict[str, Any]:
    process: subprocess.Popen[str] = active["process"]
    active["handle"].close()
    job = active["job"]
    return {
        "job_id": str(job["job_id"]),
        "geometry_level": str(job["geometry_level"]),
        "scenario_cells": list(job["scenario_cells"]),
        "returncode": int(process.returncode or 0),
        "wall_time_sec": round(time.monotonic() - float(active["started"]), 3),
        "log_path": str(active["log_path"]),
        "status": "completed" if int(process.returncode or 0) == 0 else "execution_failed",
        "evidence_eligible": False,
    }


def execute_manifest(manifest_path: Path, manifest: dict[str, Any], max_parallel: int) -> dict[str, Any]:
    output_dir = _manifest_output_dir(manifest_path)
    queued = list(manifest["batch_jobs"])
    active: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    while queued or active:
        while queued and len(active) < max_parallel:
            active.append(_start_job(queued.pop(0), output_dir=output_dir))
        next_active: list[dict[str, Any]] = []
        for item in active:
            if item["process"].poll() is None:
                next_active.append(item)
            else:
                rows.append(_finish_job(item))
        active = next_active
        if active:
            time.sleep(1.0)
    summary = {
        "schema": "md_qd_swarm_t32_descriptor_static_binding_execution_summary_v1",
        "created_at_utc": _timestamp(),
        "job_manifest_path": str(manifest_path),
        "job_manifest_sha256": file_sha256(manifest_path),
        "completed_batch_count": len(rows),
        "execution_success_count": sum(1 for row in rows if row["status"] == "completed"),
        "execution_failure_count": sum(1 for row in rows if row["status"] != "completed"),
        "rows": rows,
        "evidence_eligible": False,
        "next_action": "Run audit_t32_descriptor_static_binding.py; an execution result is not a static binding gate.",
    }
    write_json(output_dir / "fresh_static_binding_execution_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    manifest_path = Path(args.job_manifest).resolve()
    try:
        manifest = _load_verified(manifest_path)
    except ContractError as exc:
        print(f"fresh-static binding runner blocked: {exc}")
        return 2
    if int(args.max_parallel) <= 0 or int(args.max_parallel) > int(manifest["execution"]["max_parallel_static_batches"]):
        print("fresh-static binding runner blocked: --max-parallel must be between 1 and the manifest cap")
        return 2
    plan_path = _write_execution_plan(
        manifest_path, manifest, execute=bool(args.execute), max_parallel=int(args.max_parallel)
    )
    if args.command_only:
        print(plan_path)
        return 0
    summary = execute_manifest(manifest_path, manifest, int(args.max_parallel))
    print(summary["execution_success_count"], summary["execution_failure_count"])
    return 0 if int(summary["execution_failure_count"]) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
