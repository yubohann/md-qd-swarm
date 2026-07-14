"""Bounded four-way scheduler and neutral summary for C2 JobManifest v2."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_t32_phase03_forced_oracle_live.py"
BUILDER = ROOT / "scripts" / "build_t32_forced_oracle_job_manifest_v2.py"


def dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load(path: Path) -> dict[str, Any]: return json.loads(path.read_text(encoding="utf-8-sig"))


def result_at(path: Path) -> dict[str, Any] | None:
    file = path / "forced_oracle_live_result.json"
    return load(file) if file.is_file() else None


def quality(result: dict[str, Any] | None) -> float | None:
    if not isinstance(result, dict): return None
    value = dict(result.get("quality_telemetry") or {}).get("quality")
    return float(value) if isinstance(value, (int, float)) else None


def confirmed_u440(result: dict[str, Any] | None) -> float | None:
    if not isinstance(result, dict): return None
    value = dict(dict(result.get("quality_telemetry") or {}).get("confirmed_by_budget") or {}).get("U440")
    return float(value) if isinstance(value, (int, float)) else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True); parser.add_argument("--output-dir", required=True)
    parser.add_argument("--parallel-jobs", type=int, default=4); parser.add_argument("--command-only", action="store_true")
    args = parser.parse_args(); manifest_path = Path(args.job_manifest).resolve(); output = Path(args.output_dir).resolve()
    if not 1 <= args.parallel_jobs <= 4: raise SystemExit("parallel-jobs must be in [1,4] under the RTX4090/Isaac contract")
    validation = subprocess.run([sys.executable, str(BUILDER), "validate", "--job-manifest", str(manifest_path)], cwd=ROOT, text=True, capture_output=True)
    if validation.returncode: raise SystemExit("C2 JobManifest validation failed: " + validation.stderr.strip())
    manifest = load(manifest_path); tasks = [(index, role) for index, _job in enumerate(manifest["jobs"]) for role in ("forced_default_anchor", "forced_nondefault_candidate")]
    plan = {"schema": "md_qd_swarm_t32_forced_oracle_parallel_plan_v2", "job_manifest": str(manifest_path), "task_count": len(tasks), "parallel_jobs": args.parallel_jobs, "maximum_retries_per_row": 1, "tasks": [{"job_index": index, "job_id": manifest["jobs"][index]["job_id"], "action_role": role} for index, role in tasks], "formal_qd_score_allowed": False, "paper_main_table_permission": False}
    if args.command_only: print(json.dumps(plan, sort_keys=True)); return 0
    output.mkdir(parents=True, exist_ok=True); dump(output / "forced_oracle_parallel_plan.json", plan)
    pending = [(index, role, 0) for index, role in tasks]; running: list[tuple[subprocess.Popen[str], int, str, int, Path, Any, Any]] = []; records: list[dict[str, Any]] = []
    while pending or running:
        while pending and len(running) < args.parallel_jobs:
            index, role, attempt = pending.pop(0); job = manifest["jobs"][index]; row_dir = output / job["job_id"] / role / f"attempt_{attempt + 1}"; row_dir.mkdir(parents=True, exist_ok=True)
            stdout = (row_dir / "stdout.log").open("w", encoding="utf-8"); stderr = (row_dir / "stderr.log").open("w", encoding="utf-8")
            command = [sys.executable, str(RUNNER), "--job-manifest", str(manifest_path), "--job-index", str(index), "--action-role", role, "--output-dir", str(row_dir)]
            process = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr, text=True)
            running.append((process, index, role, attempt, row_dir, stdout, stderr))
        time.sleep(2)
        still = []
        for process, index, role, attempt, row_dir, stdout, stderr in running:
            code = process.poll()
            if code is None: still.append((process, index, role, attempt, row_dir, stdout, stderr)); continue
            stdout.close(); stderr.close(); result = result_at(row_dir)
            record = {"job_index": index, "job_id": manifest["jobs"][index]["job_id"], "action_role": role, "attempt": attempt + 1, "output_dir": str(row_dir), "returncode": code, "result_exists": result is not None, "execution_ok": bool(result and result.get("execution_ok")), "activation_gate_status": None if not result else result.get("activation_gate_status")}
            records.append(record)
            if (code != 0 or not record["execution_ok"]) and attempt == 0: pending.append((index, role, 1))
        running = still
    latest: dict[tuple[int, str], dict[str, Any]] = {}
    for record in records: latest[(record["job_index"], record["action_role"])] = record
    comparisons = []
    for index, job in enumerate(manifest["jobs"]):
        anchor = latest.get((index, "forced_default_anchor")); alternative = latest.get((index, "forced_nondefault_candidate")); anchor_result = result_at(Path(anchor["output_dir"])) if anchor and anchor.get("execution_ok") else None; alternative_result = result_at(Path(alternative["output_dir"])) if alternative and alternative.get("execution_ok") else None
        anchor_quality, alternative_quality = quality(anchor_result), quality(alternative_result); anchor_u440, alternative_u440 = confirmed_u440(anchor_result), confirmed_u440(alternative_result)
        comparisons.append({"job_id": job["job_id"], "seed": job["seed"], "anchor_execution_ok": bool(anchor and anchor.get("execution_ok")), "alternative_execution_ok": bool(alternative and alternative.get("execution_ok")), "anchor_quality": anchor_quality, "alternative_quality": alternative_quality, "alternative_minus_anchor_quality": None if anchor_quality is None or alternative_quality is None else alternative_quality - anchor_quality, "anchor_confirmed_u440": anchor_u440, "alternative_confirmed_u440": alternative_u440, "alternative_minus_anchor_confirmed_u440": None if anchor_u440 is None or alternative_u440 is None else alternative_u440 - anchor_u440})
    activation_passes = sum(1 for record in latest.values() if record.get("execution_ok")); summary = {"schema": "md_qd_swarm_t32_forced_oracle_parallel_summary_v2", "created_utc": datetime.now(timezone.utc).isoformat(), "task_count": len(tasks), "completed_execution_ready_rows": activation_passes, "execution_gate_status": "pass_c2_execution_activation" if activation_passes == len(tasks) else "fail_c2_execution_activation", "oracle_evaluation": dict(manifest["jobs"][0]["oracle_evaluation"]), "records": records, "comparisons": comparisons, "oracle_effect_gate_status": "not_evaluated_statistical_gate_requires_pre_registered_effect_and_ci", "formal_qd_score_allowed": False, "paper_main_table_permission": False, "claim_boundary": "Execution activation is not an oracle-effect result. A candidate loss is interpretable only after both paired activations pass and the registered U440 horizon is completed."}
    dump(output / "forced_oracle_parallel_summary.json", summary); print(json.dumps({"execution_gate_status": summary["execution_gate_status"], "completed_execution_ready_rows": activation_passes, "task_count": len(tasks)}, sort_keys=True)); return 0 if activation_passes == len(tasks) else 1


if __name__ == "__main__": raise SystemExit(main())
