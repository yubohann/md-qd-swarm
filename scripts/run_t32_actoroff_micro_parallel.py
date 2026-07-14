"""Run the bounded actor-off micro JobManifest as isolated parallel shards.

This launcher owns only orchestration: all scientific parameters come from the
validated JobManifest, each seed receives an isolated row/log directory, and
the manifest-bound Isaac interpreter executes the per-row runner.  It is not
a formal experiment runner and does not grant any paper-table permission.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_VALIDATOR = ROOT / "scripts" / "build_t32_actoroff_micro_job_manifest.py"
ROW_RUNNER = ROOT / "scripts" / "run_t32_phase03_actoroff_micro_live.py"
LINEAGE_AUDITOR = ROOT / "scripts" / "audit_t32_actoroff_micro_lineage.py"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def dump_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def validate_manifest(manifest_path: Path) -> dict[str, Any]:
    # This process may be started by any Python, so use the manifest-bound
    # interpreter to validate the same runtime that will execute the rows.
    raw = read_json(manifest_path)
    runtime = Path(str((raw.get("runtime") or {}).get("isaac_python", {}).get("path", ""))).resolve()
    bound_hash = str((raw.get("runtime") or {}).get("isaac_python", {}).get("sha256", ""))
    if not runtime.is_file() or sha256(runtime) != bound_hash:
        raise ValueError("manifest-bound Isaac interpreter is absent or stale")
    result = subprocess.run(
        [str(runtime), str(MANIFEST_VALIDATOR), "validate", "--job-manifest", str(manifest_path)],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if result.returncode:
        raise ValueError("JobManifest failed validation: " + result.stderr.strip())
    return json.loads(result.stdout)


def start_row(*, runtime: Path, manifest: Path, seed: int, row_dir: Path, log_dir: Path) -> tuple[subprocess.Popen[str], Any, Any]:
    row_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout = (log_dir / "stdout.log").open("w", encoding="utf-8")
    stderr = (log_dir / "stderr.log").open("w", encoding="utf-8")
    command = [
        str(runtime),
        str(ROW_RUNNER),
        "--job-manifest",
        str(manifest),
        "--seed",
        str(seed),
        "--output-dir",
        str(row_dir),
    ]
    return subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr, text=True), stdout, stderr


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    parser.add_argument("--output-root", default="")
    parser.add_argument("--max-parallel", type=int, default=0)
    parser.add_argument("--retry", type=int, default=1)
    parser.add_argument("--skip-lineage-audit", action="store_true")
    args = parser.parse_args()

    manifest_path = Path(args.job_manifest).resolve()
    job = validate_manifest(manifest_path)
    runtime = Path(str(job["runtime"]["isaac_python"]["path"])).resolve()
    output_root = Path(args.output_root).resolve() if args.output_root else Path(str(job["execution"]["output_dir"])).resolve()
    declared_parallel = int(job.get("execution", {}).get("parallel_shards", 0))
    requested_parallel = int(args.max_parallel) if int(args.max_parallel) > 0 else declared_parallel
    if requested_parallel < 1 or requested_parallel > declared_parallel:
        raise SystemExit(f"--max-parallel must be in [1,{declared_parallel}]")
    retry_cap = min(max(0, int(args.retry)), int(job.get("execution", {}).get("maximum_retries_per_row", 1)))
    seeds = [int(value) for value in list(job.get("train_side", {}).get("seeds") or [])]
    pending = list(seeds)
    active: dict[int, tuple[subprocess.Popen[str], Any, Any, int]] = {}
    records: list[dict[str, Any]] = []
    attempts: dict[int, int] = {seed: 0 for seed in seeds}

    while pending or active:
        while pending and len(active) < requested_parallel:
            seed = pending.pop(0)
            attempts[seed] += 1
            process, stdout, stderr = start_row(
                runtime=runtime,
                manifest=manifest_path,
                seed=seed,
                row_dir=output_root / "rows" / f"seed_{seed}",
                log_dir=output_root / "logs" / f"seed_{seed}" / f"attempt_{attempts[seed]}",
            )
            active[seed] = (process, stdout, stderr, attempts[seed])
        finished: list[int] = []
        for seed, (process, stdout, stderr, attempt) in active.items():
            returncode = process.poll()
            if returncode is None:
                continue
            stdout.close()
            stderr.close()
            record = {"seed": seed, "attempt": attempt, "returncode": int(returncode)}
            records.append(record)
            if returncode and attempt <= retry_cap:
                pending.append(seed)
            finished.append(seed)
        for seed in finished:
            active.pop(seed, None)
        if active and not finished:
            # Polling avoids a separate control shell while Isaac uses the GPU.
            time.sleep(0.5)

    final_by_seed = {int(record["seed"]): record for record in records}
    audits: list[dict[str, Any]] = []
    if not bool(args.skip_lineage_audit):
        for seed in seeds:
            audit_path = output_root / "audits" / f"seed_{seed}" / "lineage_audit.json"
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            completed = subprocess.run(
                [str(runtime), str(LINEAGE_AUDITOR), "--row-dir", str(output_root / "rows" / f"seed_{seed}"), "--output", str(audit_path)],
                cwd=ROOT,
                text=True,
                capture_output=True,
            )
            audit = read_json(audit_path) if audit_path.is_file() else {}
            audits.append({
                "seed": seed,
                "auditor_returncode": int(completed.returncode),
                "lineage_gate_status": audit.get("lineage_gate_status"),
                "execution_ready_row_count": audit.get("execution_ready_row_count"),
            })
    passed = (
        len(final_by_seed) == len(seeds)
        and all(int(final_by_seed[seed]["returncode"]) == 0 for seed in seeds)
        and (bool(args.skip_lineage_audit) or all(item.get("lineage_gate_status") == "pass_actoroff_execution_lineage" for item in audits))
    )
    summary = {
        "schema": "md_qd_swarm_t32_actoroff_micro_parallel_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "job_manifest": str(manifest_path),
        "job_manifest_sha256": sha256(manifest_path),
        "runtime_interpreter": {"path": str(runtime), "sha256": sha256(runtime)},
        "parallel_shards": requested_parallel,
        "retry_cap": retry_cap,
        "records": records,
        "audits": audits,
        "gate_status": "pass_actoroff_micro_parallel_execution_and_lineage" if passed else "fail_actoroff_micro_parallel_execution_or_lineage",
        "formal_qd_score_allowed": False,
        "paper_main_table_permission": False,
    }
    dump_json(output_root / "actoroff_micro_parallel_summary.json", summary)
    print(json.dumps({"gate_status": summary["gate_status"], "seed_count": len(seeds), "parallel_shards": requested_parallel}, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
