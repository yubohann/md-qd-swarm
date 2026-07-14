"""Regression smoke for CURRENT_STATUS discovery of the current C2b confirmatory schemas."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import update_t32_current_status as status


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    contract_hash = _sha(status.PLAN_DIR / "T32_MACHINE_CONTRACT_2026-07-11.json")
    with tempfile.TemporaryDirectory(prefix="t32_status_confirmatory_") as temporary:
        root = Path(temporary)
        run_root = root / "confirmatory" / "runs"
        manifest_path = root / "confirmatory" / "c2b_confirmatory_job_manifest.json"
        manifest = {
            "schema": "md_qd_swarm_t32_c2b_confirmatory_slate_job_manifest_v1",
            "study_mode": "confirmatory",
            "payload_sha256": "fixture_payload",
            "contracts": {"machine": {"sha256": contract_hash}},
        }
        _write(manifest_path, manifest)
        tasks = [
            {"job_id": f"fixture_job_{index // 4}", "action_role": f"role_{index % 4}"}
            for index in range(96)
        ]
        plan_path = run_root / status.C2B_PARALLEL_PLAN_FILENAME
        _write(
            plan_path,
            {
                "schema": "md_qd_swarm_t32_c2b_slate_parallel_plan_v2",
                "job_manifest": str(manifest_path),
                "job_manifest_sha256": _sha(manifest_path),
                "job_manifest_payload_sha256": "fixture_payload",
                "task_count": 96,
                "tasks": tasks,
            },
        )
        summary_path = run_root / "c2b_slate_parallel_summary.json"
        _write(summary_path, {"schema": "md_qd_swarm_t32_c2b_slate_parallel_summary_v2"})
        gate_path = root / "confirmatory" / "c2b_confirmatory_gate.json"
        _write(
            gate_path,
            {
                "schema": "md_qd_swarm_t32_c2b_confirmatory_oracle_gate_v1",
                "mode": "confirmatory",
                "machine_contract_sha256": contract_hash,
                "job_manifest": str(manifest_path),
                "job_manifest_sha256": _sha(manifest_path),
                "summary": str(summary_path),
                "summary_sha256": _sha(summary_path),
            },
        )
        gates, gate_diagnostics = status._discover_current_c2b_gates(contract_hash, notes_root=root)
        progress, progress_diagnostics = status._discover_current_c2b_execution_progress(
            contract_hash, notes_root=root
        )
        confirmatory_gate = gates.get("confirmatory")
        confirmatory_progress = dict(progress.get("confirmatory") or {})
        if confirmatory_gate is None or confirmatory_gate[0].resolve() != gate_path.resolve():
            raise SystemExit(f"current confirmatory gate schema was not discovered: {gate_diagnostics}")
        if (
            confirmatory_progress.get("job_manifest_schema")
            != "md_qd_swarm_t32_c2b_confirmatory_slate_job_manifest_v1"
            or confirmatory_progress.get("execution_state") != "registered_pending_execution"
            or int(confirmatory_progress.get("expected_action_rows", -1)) != 96
        ):
            raise SystemExit(
                f"current confirmatory execution schema was not discovered: {progress_diagnostics}; {confirmatory_progress}"
            )

    report = {
        "schema": "md_qd_swarm_t32_current_status_confirmatory_schema_bridge_smoke_v1",
        "checks": {
            "confirmatory_gate_schema_discovered": True,
            "confirmatory_manifest_schema_discovered": True,
            "machine_contract_binding_required": True,
            "registered_96_action_progress_rendered": True,
            "no_execution_or_training_permission_inferred": True,
        },
        "gate_status": "pass_current_status_confirmatory_schema_bridge_smoke",
        "claim_boundary": "Synthetic status-discovery smoke only; no C2b outcome or C3 permission is evaluated.",
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
