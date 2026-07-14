"""Regression smoke for the C2b micro-to-confirmatory fail-closed guard.

The guard is intentionally independent of live C2b execution.  It proves that
CURRENT_STATUS will not turn a passing micro screen into a scale permission
without a distinct, train-innerdev, 12-seed confirmatory preregistration.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import tempfile

import update_t32_current_status as current_status
from method.t32_qd_rl.experiment_protocol import load_t32_machine_contract


ROOT = Path(__file__).resolve().parents[1]
PLAN_DIR = ROOT / "T32_SPLIT_PLANS_2026-07-07"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional JSON artifact path")
    args = parser.parse_args(argv)
    contract = load_t32_machine_contract()
    source_study = current_status._read_json(current_status.C2B_CONFIRMATORY_PREREGISTRATION)
    active_micro_path = current_status._resolve(
        source_study["frozen_against"]["active_micro_job_manifest"]["path"]
    )
    active_micro_execution = {"job_manifest": str(active_micro_path)}
    actual_ok, actual_errors = current_status._validate_c2b_confirmatory_preregistration(
        contract, active_micro_execution
    )
    if not actual_ok or actual_errors:
        raise SystemExit(f"current version-isolated preregistration is invalid: {actual_errors}")

    original_study_path = current_status.C2B_CONFIRMATORY_PREREGISTRATION
    original_audit_path = current_status.C2B_CONFIRMATORY_PREREGISTRATION_AUDIT
    with tempfile.TemporaryDirectory(prefix="t32_c2b_confirm_guard_") as temporary:
        root = Path(temporary)
        study_path = root / "confirmatory_preregistration.json"
        audit_path = root / "confirmatory_preregistration_audit.json"
        current_status.C2B_CONFIRMATORY_PREREGISTRATION = study_path
        current_status.C2B_CONFIRMATORY_PREREGISTRATION_AUDIT = audit_path
        try:
            missing_ok, missing_errors = current_status._validate_c2b_confirmatory_preregistration(
                contract, active_micro_execution
            )
            if missing_ok or not any("No version-isolated" in error for error in missing_errors):
                raise SystemExit(f"missing confirmatory preregistration did not fail closed: {missing_errors}")

            study = copy.deepcopy(source_study)
            study_path.write_text(json.dumps(study, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            audit_path.write_text(
                json.dumps(
                    {
                        "schema": "md_qd_swarm_t32_c2b_confirmatory_preregistration_audit_v2",
                        "preregistration_sha256": hashlib.sha256(study_path.read_bytes()).hexdigest(),
                        "gate_status": "pass_c2b_confirmatory_preregistration",
                        "execution_permission": False,
                    },
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            valid_ok, valid_errors = current_status._validate_c2b_confirmatory_preregistration(
                contract, active_micro_execution
            )
            if not valid_ok or valid_errors:
                raise SystemExit(f"valid isolated preregistration rejected: {valid_errors}")

            overlap = copy.deepcopy(study)
            overlap_seeds = list(overlap["base_seed_block"])
            overlap_seeds[-1] = 2026079260
            overlap["base_seed_block"] = overlap_seeds
            for row in overlap["scenario_cells"].values():
                row["base_seeds"] = list(overlap_seeds)
            study_path.write_text(json.dumps(overlap, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            audit_path.write_text(
                json.dumps(
                    {
                        "schema": "md_qd_swarm_t32_c2b_confirmatory_preregistration_audit_v2",
                        "preregistration_sha256": hashlib.sha256(study_path.read_bytes()).hexdigest(),
                        "gate_status": "pass_c2b_confirmatory_preregistration",
                        "execution_permission": False,
                    },
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            overlap_ok, overlap_errors = current_status._validate_c2b_confirmatory_preregistration(
                contract, active_micro_execution
            )
            if overlap_ok or not any("overlap" in error for error in overlap_errors):
                raise SystemExit(f"micro overlap was not rejected: {overlap_errors}")
        finally:
            current_status.C2B_CONFIRMATORY_PREREGISTRATION = original_study_path
            current_status.C2B_CONFIRMATORY_PREREGISTRATION_AUDIT = original_audit_path

    report = {
        "schema": "md_qd_swarm_t32_c2b_confirmatory_preregistration_guard_smoke_v1",
        "missing_confirmatory_fail_closed": True,
        "current_and_synthetic_isolated_confirmatory_accepted": True,
        "micro_overlap_rejected": True,
        "evidence_scope": "synthetic_status_guard_smoke_only",
        "claim_boundary": "This validates status gating only; it neither registers nor executes a C2b confirmatory study.",
    }
    if args.output is not None:
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
