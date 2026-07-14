"""Command-only positive/negative smoke for strict matched-replay wrappers."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SINGLE = ROOT / "scripts" / "run_t32_phase03_forced_candidate_rollouts.ps1"
PARALLEL = ROOT / "scripts" / "run_t32_phase03_forced_candidate_jobs_parallel.ps1"


def _run(args: list[str], *, expect_success: bool) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(args, cwd=ROOT, text=True, capture_output=True, check=False)
    if (result.returncode == 0) is not expect_success:
        raise AssertionError(
            f"Unexpected exit={result.returncode} for {args}\nstdout={result.stdout}\nstderr={result.stderr}"
        )
    return result


def _powershell(script: Path, *args: str) -> list[str]:
    return [
        "powershell.exe",
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(script),
        *args,
    ]


def main() -> int:
    single = _run(
        _powershell(SINGLE, "-ForcedCandidateActionIds", "hard", "-CommandOnly"),
        expect_success=True,
    )
    single_payload = json.loads(single.stdout)
    assert single_payload["execution_started"] is False
    assert single_payload["true_snapshot_clone_implemented"] is False
    assert single_payload["formal_evidence_allowed"] is False

    for forbidden in ("-DisableForcedCandidateSetHashGate", "-ForceAllDecisions"):
        _run(
            _powershell(
                SINGLE,
                "-ForcedCandidateActionIds",
                "hard",
                "-CommandOnly",
                forbidden,
            ),
            expect_success=False,
        )

    with tempfile.TemporaryDirectory(prefix="t32_forced_replay_smoke_") as raw_temp:
        temp = Path(raw_temp)
        manifest = temp / "forced_jobs.json"
        output_dir = temp / "must_not_be_created"
        binding = {
            "protocol": "matched_public_state_replay_forced_candidate_oracle",
            "true_snapshot_clone_implemented": False,
            "seed": 2026079000,
            "configuration_sha256": "a" * 64,
            "public_state_hash": "public-state",
            "candidate_set_hash": "candidate-set",
            "decision_update_index": 24,
            "activation_hashes": {
                "expected_activation_identity_sha256": "b" * 64,
                "baseline_action_lineage_sha256": "c" * 64,
            },
        }
        payload = {
            "schema": "md_qd_swarm_t32_forced_candidate_rollout_job_manifest_v1",
            "oracle_protocol": "matched_public_state_replay_forced_candidate_oracle",
            "true_snapshot_clone_implemented": False,
            "jobs": [
                {
                    "schema": "md_qd_swarm_t32_forced_candidate_rollout_job_v1",
                    "oracle_protocol": "matched_public_state_replay_forced_candidate_oracle",
                    "true_snapshot_clone_implemented": False,
                    "seed": 2026079000,
                    "candidate_set_hash": "candidate-set",
                    "decision_update_index": 24,
                    "forced_candidate_action_ids": ["hard", "useful"],
                    "matched_public_state_replay_binding": binding,
                }
            ],
        }
        manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        parallel = _run(
            _powershell(
                PARALLEL,
                "-JobManifest",
                str(manifest),
                "-OutputDir",
                str(output_dir),
                "-CommandOnly",
            ),
            expect_success=True,
        )
        parallel_payload = json.loads(parallel.stdout)
        assert parallel_payload["execution_started"] is False
        assert parallel_payload["job_count"] == 1
        assert not output_dir.exists()

        missing = json.loads(json.dumps(payload))
        missing["jobs"][0].pop("matched_public_state_replay_binding")
        missing_path = temp / "missing_binding.json"
        missing_path.write_text(json.dumps(missing), encoding="utf-8")
        _run(
            _powershell(PARALLEL, "-JobManifest", str(missing_path), "-CommandOnly"),
            expect_success=False,
        )

        false_clone = json.loads(json.dumps(payload))
        false_clone["true_snapshot_clone_implemented"] = True
        clone_path = temp / "false_clone.json"
        clone_path.write_text(json.dumps(false_clone), encoding="utf-8")
        _run(
            _powershell(PARALLEL, "-JobManifest", str(clone_path), "-CommandOnly"),
            expect_success=False,
        )

    print(
        json.dumps(
            {
                "status": "pass",
                "single_command_only": True,
                "parallel_command_only": True,
                "disable_hash_gate_blocked": True,
                "force_all_decisions_blocked": True,
                "missing_replay_binding_blocked": True,
                "snapshot_clone_claim_blocked": True,
                "execution_started": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
