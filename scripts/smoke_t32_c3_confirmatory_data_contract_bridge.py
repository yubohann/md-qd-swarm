"""CPU-only regression smoke for the C2b-confirmatory to C3 evidence bridge."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import tempfile

import build_t32_c3_training_evidence_manifest as c3


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    machine = c3._read_json(c3.MACHINE_CONTRACT)
    thresholds = dict(dict(machine.get("gate_registry") or {}).get("G_C2B_SLATE_CONFIRMATORY") or {})
    scenarios = ["G0T1", "G1T1"]

    with tempfile.TemporaryDirectory(prefix="t32_c3_bridge_") as temporary:
        root = Path(temporary)
        manifest_path = root / "confirmatory_manifest.json"
        summary_path = root / "parallel_summary.json"
        gate_path = root / "confirmatory_gate.json"
        jobs = [
            {
                "job_id": f"fixture_{scenario}_{seed}",
                "scenario_cell_id": scenario,
                "seed": seed,
                "decision_context": "runtime_retask",
                "decision_update_index": 24,
            }
            for scenario in scenarios
            for seed in range(12)
        ]
        manifest = {
            "schema": c3.C2B_JOB_MANIFEST_SCHEMA,
            "study_mode": "confirmatory",
            "required_scenario_cells": scenarios,
            "jobs_per_scenario": 12,
            "jobs": jobs,
            "contracts": {
                "machine": {
                    "path": str(c3.MACHINE_CONTRACT),
                    "sha256": c3._sha256(c3.MACHINE_CONTRACT),
                }
            },
        }
        manifest["payload_sha256"] = c3._canonical_sha256(manifest)
        _write(manifest_path, manifest)
        summary = {
            "schema": c3.C2B_PARALLEL_SUMMARY_SCHEMA,
            "job_manifest_sha256": c3._sha256(manifest_path),
            "job_manifest_payload_sha256": manifest["payload_sha256"],
            "execution_gate_status": "pass_c2b_slate_execution_activation",
            "task_count": 96,
            "completed_execution_ready_rows": 96,
        }
        _write(summary_path, summary)
        gate = {
            "schema": c3.C2B_SCHEMA,
            "mode": "confirmatory",
            "gate_status": "pass_c2b_confirmatory_oracle",
            "unlocks": c3.C2B_CONFIRMATORY_UNLOCK,
            "c3_data_contract_study_permission": True,
            "retrain_permission": False,
            "machine_contract_sha256": c3._sha256(c3.MACHINE_CONTRACT),
            "confirmatory_preregistration": str(c3.C2B_CONFIRMATORY_PREREGISTRATION),
            "confirmatory_preregistration_sha256": c3._sha256(c3.C2B_CONFIRMATORY_PREREGISTRATION),
            "thresholds": thresholds,
            "job_manifest": str(manifest_path),
            "job_manifest_sha256": c3._sha256(manifest_path),
            "job_manifest_payload_sha256": manifest["payload_sha256"],
            "summary": str(summary_path),
            "summary_sha256": c3._sha256(summary_path),
            "execution_errors": [],
            "decision_timing_stratification": {
                "decision_context": "runtime_retask",
                "decision_update_index": 24,
                "pass": True,
            },
        }
        _write(gate_path, gate)
        _, errors = c3._validate_c2b_gate(gate_path)
        if errors:
            raise SystemExit(f"valid data-contract-only confirmatory gate rejected: {errors}")

        unsafe = copy.deepcopy(gate)
        unsafe["retrain_permission"] = True
        _write(gate_path, unsafe)
        _, unsafe_errors = c3._validate_c2b_gate(gate_path)
        if not any("data-contract study" in error for error in unsafe_errors):
            raise SystemExit(f"direct retrain permission was not rejected: {unsafe_errors}")

    report = {
        "schema": "md_qd_swarm_t32_c3_confirmatory_data_contract_bridge_smoke_v1",
        "checks": {
            "current_confirmatory_gate_schema_accepted": True,
            "current_confirmatory_manifest_schema_accepted": True,
            "complete_96_action_execution_binding_required": True,
            "data_contract_permission_accepted": True,
            "direct_retrain_permission_rejected": True,
            "current_preregistration_and_machine_contract_bound": True,
        },
        "gate_status": "pass_c3_confirmatory_data_contract_bridge_smoke",
        "claim_boundary": "Construction-only C3 bridge smoke; no live outcome, training, or C3 success is evaluated.",
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
