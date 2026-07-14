"""Contract smoke for the C2b-v3 execution-only visual guard amendment."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_t32_c2b_v3_slate_job_manifest import validate  # noqa: E402


LIVE = ROOT / "scripts" / "run_t32_c2b_v3_slate_oracle_live.py"
PARALLEL = ROOT / "scripts" / "run_t32_c2b_v3_slate_oracle_parallel.py"
BUILD_META = ROOT / "scripts" / "generated" / "run_s4_s5_e8g_live_cf2x_city_policy_visual_safe_v2.build.json"


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    manifest_path = Path(args.job_manifest).resolve()
    manifest = validate(manifest_path)
    parent = read(Path(str(manifest["parent_c2b_v2_manifest"]["path"])).resolve())
    meta = read(BUILD_META)
    jobs, parent_jobs = list(manifest["jobs"]), list(parent["jobs"])
    checks: dict[str, bool] = {
        "eight_jobs_preserved": len(jobs) == len(parent_jobs) == 8,
        "slates_seeds_timing_horizon_preserved": all(
            job["scenario_cell_id"] == old["scenario_cell_id"]
            and int(job["seed"]) == int(old["seed"])
            and job["forced_actions"] == old["forced_actions"]
            and job["decision_context"] == old["decision_context"]
            and int(job["decision_update_index"]) == int(old["decision_update_index"])
            and job["oracle_evaluation"] == old["oracle_evaluation"]
            for job, old in zip(jobs, parent_jobs)
        ),
        "only_execution_runner_rebound": all(
            job["episode_input"]["public_manifest"] == old["episode_input"]["public_manifest"]
            and job["episode_input"]["hidden_manifest"] == old["episode_input"]["hidden_manifest"]
            and job["episode_input"]["runtime_interpreter"] == old["episode_input"]["runtime_interpreter"]
            and job["episode_input"]["e8g_command"][0] == old["episode_input"]["e8g_command"][0]
            and job["episode_input"]["e8g_command"][2:] == old["episode_input"]["e8g_command"][2:]
            and job["episode_input"]["e8g_command"][1] != old["episode_input"]["e8g_command"][1]
            for job, old in zip(jobs, parent_jobs)
        ),
        "visual_gate_unchanged_buffer_added": float(manifest["execution_amendment"]["visual_gate_threshold_m"]) == 0.75
        and float(manifest["execution_amendment"]["visual_guard_buffer_m"]) == 0.02
        and float(manifest["execution_amendment"]["visual_guard_effective_clearance_m"]) == 0.77,
        "contact_threshold_unchanged": float(manifest["execution_amendment"]["external_contact_threshold_n"]) == 0.20,
        "scientific_parameters_unchanged": manifest["execution_amendment"]["scientific_parameters_changed"] is False,
        "outcomes_not_used_for_amendment": manifest["execution_amendment"]["outcomes_inspected_before_amendment"] is False,
        "frozen_e8g_preserved": meta.get("frozen_source_unchanged") is True,
        "generated_guard_defaults_correct": float(meta.get("visual_agent_clearance_default_m", -1.0)) == 0.75
        and float(meta.get("visual_agent_guard_buffer_default_m", -1.0)) == 0.02
        and float(meta.get("visual_guard_effective_clearance_default_m", -1.0)) == 0.77,
        "training_and_formal_permissions_closed": manifest.get("training_permission") is False
        and manifest.get("formal_qd_score_allowed") is False
        and manifest.get("paper_main_table_permission") is False,
    }
    with tempfile.TemporaryDirectory(prefix="t32_c2bv3_cmd_") as temporary:
        live = subprocess.run(
            [sys.executable, str(LIVE), "--job-manifest", str(manifest_path), "--job-index", "0", "--action-role", "forced_default_anchor", "--output-dir", temporary, "--command-only"],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
    parallel = subprocess.run(
        [sys.executable, str(PARALLEL), "--job-manifest", str(manifest_path), "--output-dir", str(Path(args.output).resolve().parent / "runs"), "--parallel-jobs", "4", "--command-only"],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    checks["live_command_constructs"] = live.returncode == 0
    checks["parallel_plan_constructs_32_rows"] = parallel.returncode == 0 and '"task_count": 32' in parallel.stdout
    passed = all(checks.values())
    report = {
        "schema": "md_qd_swarm_t32_c2b_v3_visual_guard_contract_smoke_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "job_manifest": str(manifest_path),
        "job_manifest_payload_sha256": manifest["payload_sha256"],
        "checks": checks,
        "gate_status": "pass_c2b_v3_visual_guard_contract_smoke" if passed else "fail_c2b_v3_visual_guard_contract_smoke",
        "live_execution_performed": False,
        "scientific_outcome_inspected": False,
        "training_permission": False,
    }
    dump(Path(args.output).resolve(), report)
    print(json.dumps({"gate_status": report["gate_status"], "check_count": len(checks)}, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
