"""Dependency-light contract smoke for the C1b fixed-slate live study."""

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

from scripts.build_t32_c1b_live_fixed_slate_smoke_manifest import validate  # noqa: E402


ROW_RUNNER = ROOT / "scripts" / "run_t32_c1b_live_fixed_slate_smoke_row.py"
PARALLEL_RUNNER = ROOT / "scripts" / "run_t32_c1b_live_fixed_slate_smoke_parallel.py"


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
    jobs = list(manifest["jobs"])
    checks: dict[str, bool] = {
        "exact_four_distinct_seeds": len(jobs) == 4 and len({int(job["seed"]) for job in jobs}) == 4,
        "exact_eight_rows": int(manifest["execution"]["expected_row_count"]) == 8,
        "two_distinct_descriptor_actions_per_job": all(
            len(list(job["arms"])) == 2
            and len({str(arm["semantic_action_id"]) for arm in job["arms"]}) == 2
            and len({str(arm["descriptor_hash"]) for arm in job["arms"]}) == 2
            for job in jobs
        ),
        "same_input_binding_within_each_pair": all(
            bool(job["source_live_candidate_set_hash"])
            and bool(job["source_public_state_hash"])
            and int(job["outcome_horizon_updates"]) > int(job["decision_update_index"])
            for job in jobs
        ),
        "formal_permissions_closed": all(
            manifest["permissions"].get(key) is False
            for key in ("c3", "c4", "formal_descriptor_causality", "formal_qd_score", "validation64", "blind128")
        ),
        "visual_and_contact_thresholds_unchanged": float(manifest["visual_contract"]["external_contact_threshold_n"]) == 0.20
        and float(manifest["visual_contract"]["visual_min_separation_m"]) == 0.75,
        "visual_guard_v2_exact": str(manifest.get("schema"))
        == "md_qd_swarm_t32_c1b_live_fixed_slate_smoke_manifest_v2"
        and float(manifest["visual_contract"].get("visual_guard_buffer_m", -1.0)) == 0.02
        and float(manifest["visual_contract"].get("visual_guard_effective_clearance_m", -1.0)) == 0.77
        and all(
            float(dict(job.get("execution_amendment") or {}).get("visual_guard_buffer_m", -1.0)) == 0.02
            and float(dict(job.get("execution_amendment") or {}).get("visual_guard_effective_clearance_m", -1.0)) == 0.77
            and dict(job.get("execution_amendment") or {}).get("scientific_parameters_changed") is False
            and Path(str(job["source_command"][1])).resolve()
            == Path(str(job["visual_safe_runner"]["path"])).resolve()
            for job in jobs
        ),
    }
    command_checks: list[dict[str, Any]] = []
    for job_index, job in enumerate(jobs):
        arm = str(job["arms"][0]["arm"])
        with tempfile.TemporaryDirectory(prefix="t32_c1b_cmd_") as temporary:
            result = subprocess.run(
                [sys.executable, str(ROW_RUNNER), "--job-manifest", str(manifest_path), "--job-index", str(job_index), "--arm", arm, "--output-dir", temporary, "--command-only"],
                cwd=ROOT,
                text=True,
                capture_output=True,
            )
            command_checks.append({"job_index": job_index, "returncode": result.returncode, "stderr": result.stderr.strip()})
    checks["all_row_commands_construct"] = all(row["returncode"] == 0 for row in command_checks)
    parallel = subprocess.run(
        [sys.executable, str(PARALLEL_RUNNER), "--job-manifest", str(manifest_path), "--output-dir", str(Path(args.output).resolve().parent / "runs"), "--parallel-jobs", "4", "--command-only"],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    checks["parallel_plan_constructs"] = parallel.returncode == 0 and '"task_count": 8' in parallel.stdout
    with tempfile.TemporaryDirectory(prefix="t32_c1b_tamper_") as temporary:
        tampered = json.loads(json.dumps(manifest))
        tampered["jobs"][0]["execution_amendment"]["visual_guard_buffer_m"] = 0.0
        tampered_path = Path(temporary) / "tampered.json"
        dump(tampered_path, tampered)
        tamper_rejected = False
        try:
            validate(tampered_path)
        except ValueError:
            tamper_rejected = True
        checks["payload_tamper_rejected"] = tamper_rejected
    passed = all(checks.values())
    report = {
        "schema": "md_qd_swarm_t32_c1b_live_fixed_slate_contract_smoke_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "job_manifest": str(manifest_path),
        "job_manifest_payload_sha256": manifest["payload_sha256"],
        "checks": checks,
        "row_command_checks": command_checks,
        "gate_status": "pass_c1b_live_fixed_slate_contract_smoke" if passed else "fail_c1b_live_fixed_slate_contract_smoke",
        "live_execution_performed": False,
        "c3_permission": False,
        "formal_descriptor_causality_established": False,
    }
    dump(Path(args.output).resolve(), report)
    print(json.dumps({"gate_status": report["gate_status"], "check_count": len(checks)}, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
