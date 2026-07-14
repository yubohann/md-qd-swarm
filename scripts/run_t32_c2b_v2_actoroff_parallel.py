"""Run one C2b-v2 scenario actor-off overlay as isolated parallel rows."""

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
VALIDATOR = ROOT / "scripts" / "build_t32_c2b_v2_actoroff_job_manifest.py"
ROW_RUNNER = ROOT / "scripts" / "run_t32_c2b_v2_actoroff_row.py"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def validate_overlay(path: Path) -> dict[str, Any]:
    raw = read(path)
    runtime = Path(str(raw["runtime"]["isaac_python"]["path"])).resolve()
    result = subprocess.run(
        [str(runtime), str(VALIDATOR), "validate", "--job-manifest", str(path)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=180,
    )
    if result.returncode:
        raise RuntimeError("overlay validation failed: " + result.stderr.strip())
    return json.loads(result.stdout)


def start(runtime: Path, overlay: Path, seed: int, row_dir: Path, log_dir: Path) -> tuple[subprocess.Popen[str], Any, Any]:
    row_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout = (log_dir / "stdout.log").open("w", encoding="utf-8")
    stderr = (log_dir / "stderr.log").open("w", encoding="utf-8")
    process = subprocess.Popen(
        [
            str(runtime),
            str(ROW_RUNNER),
            "--job-manifest",
            str(overlay),
            "--seed",
            str(seed),
            "--output-dir",
            str(row_dir),
        ],
        cwd=ROOT,
        stdout=stdout,
        stderr=stderr,
        text=True,
    )
    return process, stdout, stderr


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--retry", type=int, default=1)
    args = parser.parse_args()
    overlay_path = Path(args.job_manifest).resolve()
    overlay = validate_overlay(overlay_path)
    base = read(Path(str(overlay["base_actoroff_job_manifest"]["path"])).resolve())
    runtime = Path(str(overlay["runtime"]["isaac_python"]["path"])).resolve()
    output_root = Path(str(overlay["execution"]["output_root"])).resolve()
    declared = int(overlay["execution"]["parallel_shards"])
    maximum = int(args.max_parallel)
    if maximum < 1 or maximum > declared:
        raise SystemExit(f"--max-parallel must be in [1,{declared}]")
    retry_cap = min(max(0, int(args.retry)), int(overlay["execution"]["maximum_retries_per_row"]))
    seeds = [int(value) for value in base["train_side"]["seeds"]]
    pending = list(seeds)
    attempts = {seed: 0 for seed in seeds}
    active: dict[int, tuple[subprocess.Popen[str], Any, Any, int]] = {}
    records: list[dict[str, Any]] = []

    while pending or active:
        while pending and len(active) < maximum:
            seed = pending.pop(0)
            attempts[seed] += 1
            process, stdout, stderr = start(
                runtime,
                overlay_path,
                seed,
                output_root / "rows" / f"seed_{seed}",
                output_root / "logs" / f"seed_{seed}" / f"attempt_{attempts[seed]}",
            )
            active[seed] = (process, stdout, stderr, attempts[seed])
        finished: list[int] = []
        for seed, (process, stdout, stderr, attempt) in list(active.items()):
            returncode = process.poll()
            if returncode is None:
                continue
            stdout.close()
            stderr.close()
            records.append({"seed": seed, "attempt": attempt, "returncode": int(returncode)})
            if returncode and attempt <= retry_cap:
                pending.append(seed)
            finished.append(seed)
        for seed in finished:
            active.pop(seed, None)
        if active and not finished:
            time.sleep(0.5)

    final = {int(item["seed"]): item for item in records}
    row_results: list[dict[str, Any]] = []
    for seed in seeds:
        path = output_root / "rows" / f"seed_{seed}" / "c2b_v2_actoroff_row_result.json"
        row_results.append(read(path) if path.is_file() else {"seed": seed, "execution_ok": False, "missing": str(path)})
    passed = bool(
        len(final) == len(seeds)
        and all(int(final[seed]["returncode"]) == 0 for seed in seeds)
        and all(bool(item.get("execution_ok")) for item in row_results)
    )
    summary = {
        "schema": "md_qd_swarm_t32_c2b_v2_actoroff_parallel_summary_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "job_manifest": str(overlay_path),
        "job_manifest_sha256": sha(overlay_path),
        "scenario_cell_id": str(overlay["scenario_cell_id"]),
        "parallel_shards_this_launcher": maximum,
        "global_parallel_contract": 4,
        "retry_cap": retry_cap,
        "records": records,
        "row_results": row_results,
        "gate_status": "pass_c2b_v2_actoroff_collection" if passed else "fail_c2b_v2_actoroff_collection",
        "forced_oracle_permission": False,
        "training_permission": False,
    }
    dump(output_root / "c2b_v2_actoroff_parallel_summary.json", summary)
    print(json.dumps({"gate_status": summary["gate_status"], "scenario_cell_id": summary["scenario_cell_id"], "seed_count": len(seeds)}))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
