"""Execute the C1b fixed-slate live smoke with bounded four-way parallelism."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_t32_c1b_live_fixed_slate_smoke_manifest import validate  # noqa: E402


RUNNER = ROOT / "scripts" / "run_t32_c1b_live_fixed_slate_smoke_row.py"


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--parallel-jobs", type=int, default=4)
    parser.add_argument("--command-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.parallel_jobs <= 4:
        raise SystemExit("parallel-jobs must be in [1,4]")
    manifest_path = Path(args.job_manifest).resolve()
    output = Path(args.output_dir).resolve()
    manifest = validate(manifest_path)
    manifest_v2 = str(manifest.get("schema")) == "md_qd_swarm_t32_c1b_live_fixed_slate_smoke_manifest_v2"
    tasks = [(index, str(arm["arm"])) for index, job in enumerate(manifest["jobs"]) for arm in job["arms"]]
    plan = {
        "schema": "md_qd_swarm_t32_c1b_live_fixed_slate_parallel_plan_v2" if manifest_v2 else "md_qd_swarm_t32_c1b_live_fixed_slate_parallel_plan_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "job_manifest": str(manifest_path),
        "job_manifest_payload_sha256": manifest["payload_sha256"],
        "task_count": len(tasks),
        "parallel_jobs": args.parallel_jobs,
        "maximum_retries_per_row": 1,
        "tasks": [{"job_index": index, "job_id": manifest["jobs"][index]["job_id"], "arm": arm} for index, arm in tasks],
    }
    if args.command_only:
        print(json.dumps(plan, sort_keys=True))
        return 0
    output.mkdir(parents=True, exist_ok=True)
    dump(output / "c1b_fixed_slate_parallel_plan.json", plan)
    pending = [(index, arm, 0) for index, arm in tasks]
    running: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    timeout_sec = int(manifest["execution"]["row_timeout_sec"])
    while pending or running:
        while pending and len(running) < args.parallel_jobs:
            index, arm, attempt = pending.pop(0)
            job = manifest["jobs"][index]
            row_dir = output / str(job["job_id"]) / arm / f"attempt_{attempt + 1}"
            row_dir.mkdir(parents=True, exist_ok=True)
            stdout_handle = (row_dir / "stdout.log").open("w", encoding="utf-8")
            stderr_handle = (row_dir / "stderr.log").open("w", encoding="utf-8")
            command = [sys.executable, str(RUNNER), "--job-manifest", str(manifest_path), "--job-index", str(index), "--arm", arm, "--output-dir", str(row_dir)]
            process = subprocess.Popen(command, cwd=ROOT, stdout=stdout_handle, stderr=stderr_handle, text=True)
            running.append({
                "process": process,
                "job_index": index,
                "arm": arm,
                "attempt": attempt,
                "row_dir": row_dir,
                "stdout": stdout_handle,
                "stderr": stderr_handle,
                "started": time.monotonic(),
            })
        time.sleep(2)
        remaining: list[dict[str, Any]] = []
        for active in running:
            process: subprocess.Popen[str] = active["process"]
            elapsed = time.monotonic() - float(active["started"])
            timed_out = elapsed > timeout_sec and process.poll() is None
            if timed_out:
                if sys.platform == "win32":
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, text=True, check=False)
                else:
                    process.kill()
            code = process.poll()
            if code is None:
                remaining.append(active)
                continue
            active["stdout"].close()
            active["stderr"].close()
            result_path = Path(active["row_dir"]) / "c1b_fixed_slate_row_result.json"
            result = read(result_path) if result_path.is_file() else {}
            record = {
                "job_index": active["job_index"],
                "job_id": manifest["jobs"][active["job_index"]]["job_id"],
                "arm": active["arm"],
                "attempt": active["attempt"] + 1,
                "output_dir": str(active["row_dir"]),
                "returncode": code,
                "timed_out": timed_out,
                "wall_time_sec": round(elapsed, 3),
                "result_exists": result_path.is_file(),
                "execution_ok": bool(result.get("execution_ok")),
                "gate_status": result.get("gate_status"),
            }
            records.append(record)
            if (code != 0 or not record["execution_ok"]) and active["attempt"] == 0:
                pending.append((active["job_index"], active["arm"], 1))
        running = remaining
    latest: dict[tuple[int, str], dict[str, Any]] = {}
    for record in records:
        latest[(int(record["job_index"]), str(record["arm"]))] = record
    ready = sum(bool(record.get("execution_ok")) for record in latest.values())
    summary = {
        "schema": "md_qd_swarm_t32_c1b_live_fixed_slate_parallel_summary_v2" if manifest_v2 else "md_qd_swarm_t32_c1b_live_fixed_slate_parallel_summary_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "job_manifest": str(manifest_path),
        "job_manifest_payload_sha256": manifest["payload_sha256"],
        "task_count": len(tasks),
        "completed_execution_ready_rows": ready,
        "execution_gate_status": "pass_c1b_live_fixed_slate_execution_activation" if ready == len(tasks) else "fail_c1b_live_fixed_slate_execution_activation",
        "records": records,
        "claim_boundary": "Execution activation only; paired route-effect interpretation requires the dedicated auditor.",
    }
    dump(output / "c1b_fixed_slate_parallel_summary.json", summary)
    print(json.dumps({"execution_gate_status": summary["execution_gate_status"], "completed_execution_ready_rows": ready, "task_count": len(tasks)}, sort_keys=True))
    return 0 if ready == len(tasks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
