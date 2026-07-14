"""Dependency-light contract smoke for the C2b-v4 timeout amendment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_t32_c2b_v4_timeout_slate_job_manifest import validate  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    path = Path(args.job_manifest).resolve()
    manifest = validate(path, deep=False)
    jobs = list(manifest["jobs"])
    amendment = dict(manifest["timeout_execution_amendment"])
    checks = {
        "exact_eight_jobs": len(jobs) == 8,
        "timeout_extended_only": int(amendment["parent_row_timeout_sec"]) == 2400
        and int(amendment["row_timeout_sec"]) == 7200
        and amendment.get("scientific_parameters_changed") is False
        and amendment.get("outcomes_inspected_before_amendment") is False,
        "all_job_timeouts_exact": all(
            int(job["episode_input"]["row_timeout_sec"]) == 7200
            and int(job["oracle_evaluation"]["row_timeout_sec"]) == 7200
            for job in jobs
        ),
        "scientific_bindings_unchanged": all(
            int(job["decision_update_index"]) == 24
            and int(job["oracle_evaluation"]["policy_updates"]) == 440
            and float(job["execution_amendment"]["visual_gate_threshold_m"]) == 0.75
            and float(job["execution_amendment"]["visual_guard_buffer_m"]) == 0.02
            and float(job["execution_amendment"]["external_contact_threshold_n"]) == 0.20
            for job in jobs
        ),
        "permissions_closed": manifest.get("training_permission") is False
        and manifest.get("formal_qd_score_allowed") is False
        and manifest.get("paper_main_table_permission") is False,
    }
    deep = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "build_t32_c2b_v4_timeout_slate_job_manifest.py"),
            "validate",
            "--job-manifest",
            str(path),
            "--deep",
            "--quiet",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    checks["deep_parent_rebuild_validation_pass"] = deep.returncode == 0
    with tempfile.TemporaryDirectory(prefix="t32_c2bv4_cmd_") as temporary:
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "run_t32_c2b_v4_timeout_slate_oracle_parallel.py"),
                "--job-manifest",
                str(path),
                "--output-dir",
                temporary,
                "--parallel-jobs",
                "4",
                "--command-only",
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
    checks["parallel_command_constructs"] = result.returncode == 0 and '"task_count": 32' in result.stdout
    passed = all(checks.values())
    artifact = {
        "schema": "md_qd_swarm_t32_c2b_v4_timeout_contract_smoke_v1",
        "job_manifest": str(path),
        "job_manifest_payload_sha256": manifest["payload_sha256"],
        "checks": checks,
        "gate_status": "pass_c2b_v4_timeout_contract_smoke" if passed else "fail_c2b_v4_timeout_contract_smoke",
        "execution_permission": False,
        "claim_boundary": "Construction-only timeout contingency; no live execution or scientific outcome is evaluated.",
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"gate_status": artifact["gate_status"], "check_count": len(checks)}, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
