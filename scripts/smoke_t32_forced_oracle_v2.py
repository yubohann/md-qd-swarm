"""Non-executing smoke checks for the C2 non-legacy v2 toolchain."""
from __future__ import annotations
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
BUILDER = ROOT / "scripts" / "build_t32_forced_oracle_job_manifest_v2.py"
RUNNER = ROOT / "scripts" / "run_t32_phase03_forced_oracle_live.py"
PARALLEL = ROOT / "scripts" / "run_t32_phase03_forced_oracle_parallel.py"


def main() -> int:
    parser = __import__("argparse").ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True); args = parser.parse_args()
    manifest = Path(args.job_manifest).resolve()
    checked = subprocess.run([PYTHON, str(BUILDER), "validate", "--job-manifest", str(manifest)], cwd=ROOT, text=True, capture_output=True)
    if checked.returncode: raise SystemExit(checked.stderr)
    payload = json.loads(manifest.read_text(encoding="utf-8")); seeds = [int(job["seed"]) for job in payload["jobs"]]
    assert len(seeds) == 4 and len(set(seeds)) == 4, "C2 pilot must bind four unique base seeds"
    command = subprocess.run([PYTHON, str(RUNNER), "--job-manifest", str(manifest), "--job-index", "0", "--action-role", "forced_default_anchor", "--output-dir", str(ROOT / "paper_notes" / "_smoke_no_execution"), "--command-only"], cwd=ROOT, text=True, capture_output=True)
    if command.returncode: raise SystemExit(command.stderr)
    plan = json.loads(command.stdout); assert plan["snapshot_clone"] is False and plan["formal_qd_score_allowed"] is False
    assert plan["launcher_mode"] == "direct_manifest_bound_isaac_python_argv"
    parallel = subprocess.run([PYTHON, str(PARALLEL), "--job-manifest", str(manifest), "--output-dir", str(ROOT / "paper_notes" / "_smoke_no_execution"), "--parallel-jobs", "4", "--command-only"], cwd=ROOT, text=True, capture_output=True)
    if parallel.returncode: raise SystemExit(parallel.stderr)
    parallel_plan = json.loads(parallel.stdout); assert parallel_plan["task_count"] == 8 and parallel_plan["maximum_retries_per_row"] == 1
    rejected = subprocess.run([PYTHON, str(PARALLEL), "--job-manifest", str(manifest), "--output-dir", str(ROOT / "paper_notes" / "_smoke_no_execution"), "--parallel-jobs", "5", "--command-only"], cwd=ROOT, text=True, capture_output=True)
    assert rejected.returncode != 0, "parallel cap >4 must fail closed"
    print(json.dumps({"status": "pass", "unique_seed_count": len(set(seeds)), "task_count": 8, "direct_argv_launcher": True, "parallel_cap_enforced": True}, sort_keys=True)); return 0


if __name__ == "__main__": raise SystemExit(main())
