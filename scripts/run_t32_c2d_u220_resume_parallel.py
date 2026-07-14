"""Run only incomplete C2d U220 rows and merge them with frozen successes."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path.home() / "anaconda3/envs/env_isaaclab/python.exe"
VALIDATOR = ROOT / "scripts/build_t32_c2d_u220_resume_manifest.py"
RESULT_NAME = "c2d_race_live_result.json"


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def kill(pid: int) -> None:
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], cwd=ROOT, capture_output=True, text=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-manifest", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--max-parallel", type=int, default=4)
    parser.add_argument("--retry", type=int, default=1)
    args = parser.parse_args()
    resume_path = Path(args.resume_manifest).resolve(); output_root = Path(args.output_root).resolve()
    validation = subprocess.run([str(PYTHON), str(VALIDATOR), "validate", "--job-manifest", str(resume_path)], cwd=ROOT, text=True, capture_output=True, timeout=180)
    if validation.returncode: raise SystemExit("C2d resume manifest validation failed: " + validation.stdout + validation.stderr)
    resume = read(resume_path)
    race_path = Path(str(resume["frozen_race_manifest"]["path"])).resolve()
    row_runner = Path(str(resume["runtime"]["repair_row_runner"]["path"])).resolve()
    maximum = int(args.max_parallel)
    if maximum < 1 or maximum > min(4, int(resume["runtime"]["maximum_parallel"])): raise SystemExit("invalid max-parallel")
    retry_cap = min(max(0, int(args.retry)), int(resume["runtime"]["maximum_retries_per_row"]))
    tasks = list(resume["pending_repair_rows"]); pending = list(range(len(tasks))); attempts = {index: 0 for index in pending}; active: dict[int, dict[str, Any]] = {}; records = []
    while pending or active:
        while pending and len(active) < maximum:
            index = pending.pop(0); task = tasks[index]; attempts[index] += 1
            row_dir = output_root / "rows" / task["job_id"] / task["action_role"] / f"attempt_{attempts[index]}"
            log_dir = output_root / "logs" / task["job_id"] / task["action_role"] / f"attempt_{attempts[index]}"
            row_dir.mkdir(parents=True, exist_ok=True); log_dir.mkdir(parents=True, exist_ok=True)
            stdout = (log_dir / "stdout.log").open("w", encoding="utf-8"); stderr = (log_dir / "stderr.log").open("w", encoding="utf-8")
            command = [str(PYTHON), str(row_runner), "--job-manifest", str(race_path), "--job-index", str(task["job_index"]), "--action-role", str(task["action_role"]), "--output-dir", str(row_dir)]
            process = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr, text=True)
            active[index] = {"process": process, "stdout": stdout, "stderr": stderr, "started": time.monotonic(), "attempt": attempts[index], "row_dir": row_dir}
        finished = []
        for index, state in list(active.items()):
            process = state["process"]; returncode = process.poll(); timed_out = False
            if returncode is None and time.monotonic() - state["started"] > int(tasks[index]["timeout_sec"]):
                kill(process.pid); returncode = process.wait(timeout=30); timed_out = True
            if returncode is None: continue
            state["stdout"].close(); state["stderr"].close()
            record = {**tasks[index], "attempt": state["attempt"], "returncode": int(returncode), "timed_out": timed_out, "row_dir": str(state["row_dir"])}
            records.append(record)
            if returncode and state["attempt"] <= retry_cap: pending.append(index)
            finished.append(index)
        for index in finished: active.pop(index, None)
        write(output_root / "c2d_u220_resume_progress.json", {"schema": "md_qd_swarm_t32_c2d_u220_resume_progress_v1", "updated_utc": datetime.now(timezone.utc).isoformat(), "pending_repair_rows": len(pending), "active_rows": [{"task_index": index, "pid": state["process"].pid, "seed": tasks[index]["seed"], "action_role": tasks[index]["action_role"], "elapsed_sec": round(time.monotonic() - state["started"], 3)} for index, state in active.items()], "completed_attempt_records": len(records)})
        if active and not finished: time.sleep(1)
    latest = {(record["job_id"], record["action_role"]): record for record in records}
    repaired_results = []
    for task in tasks:
        record = latest.get((task["job_id"], task["action_role"])); path = Path(record["row_dir"]) / RESULT_NAME if record else Path("missing")
        repaired_results.append(read(path) if path.is_file() else {"job_id": task["job_id"], "seed": task["seed"], "action_role": task["action_role"], "execution_ok": False, "missing": str(path)})
    frozen_results = [read(Path(str(row["result_path"])).resolve()) for row in resume["completed_success_rows"]]
    merged = [*frozen_results, *repaired_results]
    keys = {(str(row.get("job_id")), str(row.get("action_role"))) for row in merged}
    passed = len(merged) == 28 and len(keys) == 28 and all(bool(row.get("execution_ok")) for row in merged)
    summary = {
        "schema": "md_qd_swarm_t32_c2d_u220_merged_summary_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "resume_manifest": str(resume_path),
        "resume_manifest_sha256": sha(resume_path),
        "frozen_race_manifest": str(race_path),
        "frozen_race_manifest_sha256": sha(race_path),
        "expected_action_rows": 28,
        "frozen_success_rows": len(frozen_results),
        "repair_execution_rows": len(repaired_results),
        "completed_execution_ok_rows": sum(bool(row.get("execution_ok")) for row in merged),
        "records": records,
        "results": merged,
        "gate_status": "pass_c2d_u220_screen_execution" if passed else "fail_c2d_u220_screen_execution",
        "u440_permission": passed,
        "training_permission": False,
    }
    write(output_root / "c2d_race_parallel_summary.json", summary)
    print(json.dumps({"gate_status": summary["gate_status"], "completed": summary["completed_execution_ok_rows"], "expected": 28}, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
