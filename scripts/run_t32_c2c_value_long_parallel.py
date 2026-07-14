"""Run the manifest-bound C2c development U440 rows in isolated four-way shards."""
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
VALIDATOR = ROOT / "scripts" / "build_t32_c2c_development_u440_manifest.py"
ROW_RUNNER = ROOT / "scripts" / "run_t32_c2c_value_long_live.py"
RESULT_NAME = "c2c_value_long_live_result.json"


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _kill_tree(pid: int) -> None:
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], cwd=ROOT, capture_output=True, text=True)


def _progress(
    output_root: Path,
    manifest_path: Path,
    expected: int,
    pending: list[int],
    active: dict[int, dict[str, Any]],
    records: list[dict[str, Any]],
) -> None:
    latest = {(record["job_id"], record["action_role"]): record for record in records}
    completed = sum(
        (Path(record["row_dir"]) / RESULT_NAME).is_file()
        for record in latest.values()
    )
    _write(
        output_root / "c2c_value_long_parallel_progress.json",
        {
            "schema": "md_qd_swarm_t32_c2c_value_long_parallel_progress_v1",
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "job_manifest": str(manifest_path),
            "job_manifest_sha256": _sha(manifest_path),
            "expected_action_rows": expected,
            "completed_result_files": completed,
            "pending_rows": len(pending),
            "active_rows": [
                {
                    "task_index": index,
                    "pid": state["process"].pid,
                    "job_id": state["job_id"],
                    "action_role": state["action_role"],
                    "attempt": state["attempt"],
                    "elapsed_sec": round(time.monotonic() - state["started"], 3),
                }
                for index, state in sorted(active.items())
            ],
            "attempt_records": records,
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--max-parallel", type=int, default=4)
    parser.add_argument("--retry", type=int, default=1)
    args = parser.parse_args()
    manifest_path = Path(args.job_manifest).resolve()
    output_root = Path(args.output_root).resolve()
    validation = subprocess.run(
        [str(PYTHON), str(VALIDATOR), "validate", "--job-manifest", str(manifest_path)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=180,
    )
    if validation.returncode:
        raise SystemExit("C2c U440 manifest validation failed: " + validation.stdout + validation.stderr)
    manifest = _read(manifest_path)
    maximum = int(args.max_parallel)
    manifest_maximum = int(dict(manifest["runtime"])["maximum_parallel"])
    if maximum < 1 or maximum > min(4, manifest_maximum):
        raise SystemExit("invalid max-parallel")
    retry_cap = min(max(0, int(args.retry)), int(dict(manifest["runtime"])["maximum_retries_per_row"]))
    tasks: list[dict[str, Any]] = []
    for job_index, job in enumerate(manifest["jobs"]):
        for action in job["actions"]:
            tasks.append(
                {
                    "job_index": job_index,
                    "job_id": job["job_id"],
                    "seed": int(job["seed"]),
                    "action_role": action["role"],
                    "timeout_sec": int(job["evaluation"]["row_timeout_sec"]),
                }
            )
    expected = int(manifest["expected_action_rows"])
    if len(tasks) != expected:
        raise SystemExit(f"manifest task cardinality mismatch: tasks={len(tasks)} expected={expected}")
    pending = list(range(expected))
    attempts = {index: 0 for index in pending}
    active: dict[int, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    output_root.mkdir(parents=True, exist_ok=True)
    _progress(output_root, manifest_path, expected, pending, active, records)
    while pending or active:
        while pending and len(active) < maximum:
            index = pending.pop(0)
            task = tasks[index]
            attempts[index] += 1
            row_dir = output_root / "rows" / task["job_id"] / task["action_role"] / f"attempt_{attempts[index]}"
            log_dir = output_root / "logs" / task["job_id"] / task["action_role"] / f"attempt_{attempts[index]}"
            row_dir.mkdir(parents=True, exist_ok=True)
            log_dir.mkdir(parents=True, exist_ok=True)
            stdout = (log_dir / "stdout.log").open("w", encoding="utf-8")
            stderr = (log_dir / "stderr.log").open("w", encoding="utf-8")
            command = [
                str(PYTHON), str(ROW_RUNNER),
                "--job-manifest", str(manifest_path),
                "--job-index", str(task["job_index"]),
                "--action-role", task["action_role"],
                "--output-dir", str(row_dir),
            ]
            process = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr, text=True)
            active[index] = {
                "process": process,
                "stdout": stdout,
                "stderr": stderr,
                "started": time.monotonic(),
                "attempt": attempts[index],
                "row_dir": row_dir,
                "job_id": task["job_id"],
                "action_role": task["action_role"],
            }
        finished: list[int] = []
        for index, state in list(active.items()):
            process = state["process"]
            returncode = process.poll()
            timed_out = False
            if returncode is None and time.monotonic() - state["started"] > tasks[index]["timeout_sec"]:
                _kill_tree(process.pid)
                returncode = process.wait(timeout=30)
                timed_out = True
            if returncode is None:
                continue
            state["stdout"].close()
            state["stderr"].close()
            record = {
                **tasks[index],
                "attempt": state["attempt"],
                "returncode": int(returncode),
                "timed_out": timed_out,
                "row_dir": str(state["row_dir"]),
            }
            records.append(record)
            if returncode and state["attempt"] <= retry_cap:
                pending.append(index)
            finished.append(index)
        for index in finished:
            active.pop(index, None)
        _progress(output_root, manifest_path, expected, pending, active, records)
        if active and not finished:
            time.sleep(1.0)
    latest = {(record["job_id"], record["action_role"]): record for record in records}
    results: list[dict[str, Any]] = []
    for task in tasks:
        record = latest.get((task["job_id"], task["action_role"]))
        path = Path(record["row_dir"]) / RESULT_NAME if record else Path("missing")
        results.append(
            _read(path)
            if path.is_file()
            else {
                "job_id": task["job_id"],
                "seed": task["seed"],
                "action_role": task["action_role"],
                "execution_ok": False,
                "missing": str(path),
            }
        )
    passed = len(results) == expected and all(bool(value.get("execution_ok")) for value in results)
    summary = {
        "schema": "md_qd_swarm_t32_c2c_value_long_parallel_summary_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "job_manifest": str(manifest_path),
        "job_manifest_sha256": _sha(manifest_path),
        "expected_action_rows": expected,
        "completed_execution_ok_rows": sum(bool(value.get("execution_ok")) for value in results),
        "records": records,
        "results": results,
        "gate_status": "pass_c2c_development_u440_execution" if passed else "fail_c2c_development_u440_execution",
        "confirmation_permission": False,
        "training_permission": False,
    }
    _write(output_root / "c2c_value_long_parallel_summary.json", summary)
    print(json.dumps({"gate_status": summary["gate_status"], "completed": summary["completed_execution_ok_rows"], "expected": expected}, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
