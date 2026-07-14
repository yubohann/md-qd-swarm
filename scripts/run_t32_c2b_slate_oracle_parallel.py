"""Bounded four-way executor for a C2b pre-registered candidate slate."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "scripts" / "build_t32_c2b_slate_job_manifest.py"
RUNNER = ROOT / "scripts" / "run_t32_c2b_slate_oracle_live.py"


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def result_at(path: Path) -> dict[str, Any] | None:
    file = path / "c2b_slate_live_result.json"
    return read(file) if file.is_file() else None


def u440(result: dict[str, Any] | None) -> float | None:
    if not isinstance(result, dict):
        return None
    value = dict(dict(result.get("quality_telemetry") or {}).get("confirmed_by_budget") or {}).get("U440")
    return float(value) if isinstance(value, (int, float)) else None


def strict_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def row_timeout_sec_for(job: dict[str, Any]) -> int:
    """Read the source-bound timeout and reject missing/nonpositive values."""
    try:
        timeout_sec = int(dict(job.get("oracle_evaluation") or {})["row_timeout_sec"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("C2b job lacks a valid source-bound row_timeout_sec") from exc
    if timeout_sec <= 0:
        raise ValueError("C2b row_timeout_sec must be positive")
    return timeout_sec


def terminate_process_tree(process: subprocess.Popen[str]) -> str:
    """Stop a timed-out live-runner and any Isaac child it launched."""
    if process.poll() is not None:
        return "already_exited"
    if os.name == "nt":
        terminated = subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            text=True,
            capture_output=True,
            check=False,
        )
        if terminated.returncode == 0:
            return "taskkill_tree"
    process.terminate()
    try:
        process.wait(timeout=30)
        return "terminate"
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=30)
        return "kill"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--parallel-jobs", type=int, default=4)
    parser.add_argument("--command-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.parallel_jobs <= 4:
        raise SystemExit("parallel-jobs must be in [1,4] under the RTX4090/Isaac contract")
    manifest_path, output = Path(args.job_manifest).resolve(), Path(args.output_dir).resolve()
    validation = subprocess.run([sys.executable, str(BUILDER), "validate", "--job-manifest", str(manifest_path)], cwd=ROOT, text=True, capture_output=True)
    if validation.returncode:
        raise SystemExit("C2b JobManifest validation failed: " + validation.stderr.strip())
    manifest = read(manifest_path)
    tasks = [
        (index, str(action["role"]))
        for index, job in enumerate(manifest["jobs"])
        for action in list(job.get("forced_actions") or [])
    ]
    timeout_by_job = {
        int(index): row_timeout_sec_for(dict(job)) for index, job in enumerate(manifest["jobs"])
    }
    plan = {
        "schema": "md_qd_swarm_t32_c2b_slate_parallel_plan_v2",
        "job_manifest": str(manifest_path),
        "job_manifest_sha256": sha(manifest_path),
        "job_manifest_payload_sha256": manifest["payload_sha256"],
        "parallel_runner_sha256": sha(Path(__file__).resolve()),
        "live_runner_sha256": sha(RUNNER),
        "task_count": len(tasks),
        "parallel_jobs": args.parallel_jobs,
        "maximum_retries_per_row": 1,
        "tasks": [
            {
                "job_index": index,
                "job_id": manifest["jobs"][index]["job_id"],
                "action_role": role,
                "row_timeout_sec": timeout_by_job[index],
            }
            for index, role in tasks
        ],
        "formal_qd_score_allowed": False,
        "paper_main_table_permission": False,
    }
    if args.command_only:
        print(json.dumps(plan, sort_keys=True))
        return 0
    output.mkdir(parents=True, exist_ok=True)
    dump(output / "c2b_slate_parallel_plan.json", plan)
    pending = [(index, role, 0) for index, role in tasks]
    running: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    while pending or running:
        while pending and len(running) < args.parallel_jobs:
            index, role, attempt = pending.pop(0)
            job = manifest["jobs"][index]
            row_dir = output / str(job["job_id"]) / role / f"attempt_{attempt + 1}"
            row_dir.mkdir(parents=True, exist_ok=True)
            stdout = (row_dir / "stdout.log").open("w", encoding="utf-8")
            stderr = (row_dir / "stderr.log").open("w", encoding="utf-8")
            command = [sys.executable, str(RUNNER), "--job-manifest", str(manifest_path), "--job-index", str(index), "--action-role", role, "--output-dir", str(row_dir)]
            process = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr, text=True)
            running.append(
                {
                    "process": process,
                    "job_index": index,
                    "role": role,
                    "attempt": attempt,
                    "row_dir": row_dir,
                    "stdout": stdout,
                    "stderr": stderr,
                    "started_monotonic": time.monotonic(),
                    "row_timeout_sec": timeout_by_job[index],
                }
            )
        time.sleep(2)
        remaining = []
        for active in running:
            process: subprocess.Popen[str] = active["process"]
            index = int(active["job_index"])
            role = str(active["role"])
            attempt = int(active["attempt"])
            row_dir = Path(active["row_dir"])
            stdout = active["stdout"]
            stderr = active["stderr"]
            elapsed_sec = time.monotonic() - float(active["started_monotonic"])
            row_timeout_sec = int(active["row_timeout_sec"])
            timed_out = bool(elapsed_sec > row_timeout_sec and process.poll() is None)
            termination_method = "not_required"
            if timed_out:
                termination_method = terminate_process_tree(process)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    termination_method = "wait_timeout_after_" + termination_method
            code = process.poll()
            if code is None:
                remaining.append(active)
                continue
            stdout.close(); stderr.close()
            result = result_at(row_dir)
            record = {
                "job_index": index,
                "job_id": manifest["jobs"][index]["job_id"],
                "scenario_cell_id": manifest["jobs"][index]["scenario_cell_id"],
                "action_role": role,
                "attempt": attempt + 1,
                "output_dir": str(row_dir),
                "returncode": code,
                "wall_time_sec": round(elapsed_sec, 3),
                "row_timeout_sec": row_timeout_sec,
                "timed_out": timed_out,
                "termination_method": termination_method,
                "result_exists": result is not None,
                "result_sha256": sha(row_dir / "c2b_slate_live_result.json") if result is not None else None,
                "result_schema": None if result is None else result.get("schema"),
                "result_job_manifest_sha256": None if result is None else result.get("job_manifest_sha256"),
                "result_job_manifest_payload_sha256": None if result is None else result.get("job_manifest_payload_sha256"),
                "execution_configuration_sha256": None if result is None else result.get("execution_configuration_sha256"),
                "execution_ok": bool(not timed_out and result and result.get("execution_ok")),
                "activation_gate_status": None if not result else result.get("activation_gate_status"),
            }
            records.append(record)
            if (code != 0 or not record["execution_ok"]) and attempt == 0:
                pending.append((index, role, 1))
        running = remaining
    latest: dict[tuple[int, str], dict[str, Any]] = {}
    for record in records:
        latest[(int(record["job_index"]), str(record["action_role"]))] = record
    comparisons: list[dict[str, Any]] = []
    for index, job in enumerate(manifest["jobs"]):
        values: dict[str, Any] = {}
        for action in list(job["forced_actions"]):
            role = str(action["role"])
            record = latest.get((index, role))
            result = result_at(Path(record["output_dir"])) if record and record.get("execution_ok") else None
            telemetry = dict(result.get("quality_telemetry") or {}) if result else {}
            values[role] = {
                "execution_ok": bool(record and record.get("execution_ok")),
                "confirmed_u440": u440(result),
                "quality_safety_rejected": strict_bool(telemetry.get("quality_safety_rejected")),
                "aurc_confirmed": telemetry.get("aurc_confirmed"),
                "output_dir": None if record is None else record["output_dir"],
            }
        comparisons.append({"job_id": job["job_id"], "scenario_cell_id": job["scenario_cell_id"], "seed": job["seed"], "actions": values})
    activation_count = sum(1 for record in latest.values() if record.get("execution_ok"))
    summary = {
        "schema": "md_qd_swarm_t32_c2b_slate_parallel_summary_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "job_manifest": str(manifest_path),
        "job_manifest_sha256": sha(manifest_path),
        "job_manifest_payload_sha256": manifest["payload_sha256"],
        "parallel_runner_sha256": sha(Path(__file__).resolve()),
        "live_runner_sha256": sha(RUNNER),
        "task_count": len(tasks),
        "completed_execution_ready_rows": activation_count,
        "execution_gate_status": "pass_c2b_slate_execution_activation" if activation_count == len(tasks) else "fail_c2b_slate_execution_activation",
        "oracle_evaluation": dict(manifest["jobs"][0]["oracle_evaluation"]),
        "records": records,
        "comparisons": comparisons,
        "headroom_effect_gate_status": "not_evaluated_requires_c2b_slate_auditor",
        "formal_qd_score_allowed": False,
        "paper_main_table_permission": False,
        "claim_boundary": "Execution activation is not headroom evidence. The F9 tempting hard negative is a discrimination diagnostic and is excluded from the useful-slate maximum.",
    }
    dump(output / "c2b_slate_parallel_summary.json", summary)
    print(json.dumps({"execution_gate_status": summary["execution_gate_status"], "completed_execution_ready_rows": activation_count, "task_count": len(tasks)}, sort_keys=True))
    return 0 if activation_count == len(tasks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
