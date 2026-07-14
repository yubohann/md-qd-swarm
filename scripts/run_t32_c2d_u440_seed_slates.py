"""Run C2d U440 one four-action seed slate at a time with mathematical futility stops."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path.home() / "anaconda3/envs/env_isaaclab/python.exe"
VALIDATOR = ROOT / "scripts/build_t32_c2d_u440_manifest.py"
ROW_RUNNER = ROOT / "scripts/run_t32_c2d_u440_live.py"
AUDITOR = ROOT / "scripts/audit_t32_c2d_u440_oracle.py"
RESULT_NAME = "c2d_u440_live_result.json"

def read(path: Path) -> dict[str, Any]: return json.loads(path.read_text(encoding="utf-8-sig"))
def write(path: Path, value: Any) -> None: path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
def sha(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()
def kill(pid: int) -> None: subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], cwd=ROOT, capture_output=True, text=True)

def futility_reached(*, positive: int, complete: int, total: int, required: int, minimum_review: int) -> bool:
    if complete < minimum_review: return False
    return positive + (total - complete) < required

def run_job(manifest_path: Path, output_root: Path, job_index: int, job: dict[str, Any], retry_cap: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tasks = [{"role": action["role"], "timeout": int(job["evaluation"]["row_timeout_sec"])} for action in job["actions"]]; attempts = {task["role"]: 0 for task in tasks}; pending = list(tasks); active = {}; records = []
    while pending or active:
        while pending and len(active) < 4:
            task = pending.pop(0); role = task["role"]; attempts[role] += 1; row_dir = output_root / "rows" / job["job_id"] / role / f"attempt_{attempts[role]}"; log_dir = output_root / "logs" / job["job_id"] / role / f"attempt_{attempts[role]}"; row_dir.mkdir(parents=True, exist_ok=True); log_dir.mkdir(parents=True, exist_ok=True)
            stdout = (log_dir / "stdout.log").open("w", encoding="utf-8"); stderr = (log_dir / "stderr.log").open("w", encoding="utf-8"); command = [str(PYTHON), str(ROW_RUNNER), "--job-manifest", str(manifest_path), "--job-index", str(job_index), "--action-role", role, "--output-dir", str(row_dir)]; process = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr, text=True); active[role] = {"process": process, "stdout": stdout, "stderr": stderr, "started": time.monotonic(), "attempt": attempts[role], "row_dir": row_dir, "timeout": task["timeout"]}
        finished = []
        for role, state in list(active.items()):
            returncode = state["process"].poll(); timed_out = False
            if returncode is None and time.monotonic() - state["started"] > state["timeout"]: kill(state["process"].pid); returncode = state["process"].wait(timeout=30); timed_out = True
            if returncode is None: continue
            state["stdout"].close(); state["stderr"].close(); record = {"job_id": job["job_id"], "seed": job["seed"], "action_role": role, "attempt": state["attempt"], "returncode": int(returncode), "timed_out": timed_out, "row_dir": str(state["row_dir"])}; records.append(record)
            if returncode and state["attempt"] <= retry_cap: pending.append({"role": role, "timeout": state["timeout"]})
            finished.append(role)
        for role in finished: active.pop(role, None)
        if active and not finished: time.sleep(1)
    latest = {record["action_role"]: record for record in records}; results = []
    for task in tasks:
        record = latest.get(task["role"]); path = Path(record["row_dir"]) / RESULT_NAME if record else Path("missing"); results.append(read(path) if path.is_file() else {"job_id": job["job_id"], "seed": job["seed"], "action_role": task["role"], "execution_ok": False, "missing": str(path)})
    return records, results

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--job-manifest", required=True); parser.add_argument("--output-root", required=True); parser.add_argument("--retry", type=int, default=1); args = parser.parse_args(); manifest_path = Path(args.job_manifest).resolve(); output_root = Path(args.output_root).resolve()
    validation = subprocess.run([str(PYTHON), str(VALIDATOR), "validate", "--job-manifest", str(manifest_path)], cwd=ROOT, text=True, capture_output=True, timeout=180)
    if validation.returncode: raise SystemExit("C2d U440 manifest validation failed: " + validation.stdout + validation.stderr)
    manifest = read(manifest_path); required = int(manifest["gate"]["required_positive_seed_count"]); retry_cap = min(max(0, int(args.retry)), int(manifest["runtime"]["maximum_retries_per_row"])); all_records = []; all_results = []; seed_reports = []; futility = False; execution_failure = False
    for job_index, job in enumerate(manifest["jobs"]):
        records, results = run_job(manifest_path, output_root, job_index, job, retry_cap); all_records.extend(records); all_results.extend(results)
        if not all(bool(value.get("execution_ok")) for value in results): execution_failure = True; seed_reports.append({"seed": job["seed"], "status": "execution_failure"}); break
        default = next(value for value in results if value["action_role"] == "default_anchor"); default_u440 = float(default["quality_telemetry"]["confirmed_by_budget"]["U440"]); deltas = [float(value["quality_telemetry"]["confirmed_by_budget"]["U440"]) - default_u440 for value in results if value["action_role"] != "default_anchor"]; best = max(deltas); safety = all(bool(value["activation_checks"]["visual_integrity"]) and bool(value["activation_checks"]["external_contact"]) for value in results)
        seed_reports.append({"seed": job["seed"], "status": "complete", "default_u440": default_u440, "nondefault_delta_u440": deltas, "best_delta_u440": best, "positive": best > 0.0, "safety_pass": safety})
        positives = sum(bool(value.get("positive")) for value in seed_reports); remaining = len(manifest["jobs"]) - len(seed_reports); maximum = positives + remaining
        progress = {"schema": "md_qd_swarm_t32_c2d_u440_progress_v1", "updated_utc": datetime.now(timezone.utc).isoformat(), "complete_seed_count": len(seed_reports), "positive_seed_count": positives, "remaining_seed_count": remaining, "maximum_achievable_positive_seed_count": maximum, "required_positive_seed_count": required, "seed_reports": seed_reports, "execution_failure": execution_failure, "futility": maximum < required}
        write(output_root / "c2d_u440_progress.json", progress)
        if futility_reached(positive=positives, complete=len(seed_reports), total=len(manifest["jobs"]), required=required, minimum_review=int(manifest["gate"]["early_futility"]["mandatory_after_complete_seed_count"])): futility = True; break
    complete = [value for value in seed_reports if value.get("status") == "complete"]; positives = sum(bool(value.get("positive")) for value in complete); bests = [float(value["best_delta_u440"]) for value in complete]; median_best = statistics.median(bests) if bests else float("nan"); safety = all(bool(value.get("safety_pass")) for value in complete) and bool(complete)
    passed = not execution_failure and not futility and len(complete) == 4 and positives >= required and median_best >= float(manifest["gate"]["minimum_median_best_delta_u440"]) and safety
    gate_status = "pass_c2d_forced_oracle_headroom" if passed else ("fail_c2d_u440_execution" if execution_failure else ("fail_c2d_forced_oracle_futility_mathematically_unreachable" if futility else "fail_c2d_forced_oracle_headroom"))
    summary = {"schema": "md_qd_swarm_t32_c2d_u440_seed_slate_summary_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "job_manifest": str(manifest_path), "job_manifest_sha256": sha(manifest_path), "seed_reports": seed_reports, "records": all_records, "results": all_results, "complete_seed_count": len(complete), "positive_seed_count": positives, "required_positive_seed_count": required, "median_best_delta_u440": median_best if math.isfinite(median_best) else None, "safety_pass": safety, "futility_stop": futility, "execution_failure": execution_failure, "gate_status": gate_status, "c3_training_permission": passed, "c4_training_permission": False, "c5_archive_permission": False}
    summary_path = output_root / "c2d_u440_seed_slate_summary.json"
    audit_path = output_root / "c2d_u440_oracle_gate.json"
    write(summary_path, summary)
    audit_run = subprocess.run(
        [str(PYTHON), str(AUDITOR), "audit", "--summary", str(summary_path), "--output", str(audit_path)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=180,
    )
    audit_ok = audit_run.returncode == 0
    print(json.dumps({"gate_status": gate_status, "complete_seeds": len(complete), "positive_seeds": positives, "c3_training_permission": passed, "c2d_oracle_audit_path": str(audit_path), "c2d_oracle_audit_ok": audit_ok}, sort_keys=True))
    if audit_run.stdout.strip(): print(audit_run.stdout.strip())
    if audit_run.stderr.strip(): print(audit_run.stderr.strip(), file=sys.stderr)
    return 0 if passed and audit_ok else 1

if __name__ == "__main__": raise SystemExit(main())
