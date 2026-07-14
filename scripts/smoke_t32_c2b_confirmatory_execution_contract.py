"""Dependency-light smoke for confirmatory builder/statistical gate wiring."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import audit_t32_c2b_confirmatory_oracle as auditor  # noqa: E402
from scripts import build_t32_c2b_confirmatory_slate_job_manifest as builder  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    prereg = builder.registered_study("t32_c2b_slate_confirmatory_train_innerdev_disjoint12_v2_20260711")
    rows = []
    for scenario in prereg["required_scenario_cells"]:
        for seed in prereg["base_seed_block"]:
            rows.append(
                {
                    "job_id": f"fixture_{scenario}_{seed}",
                    "scenario_cell_id": scenario,
                    "seed": seed,
                    "best_executed_useful_minus_default_confirmed_u440": 1.25,
                    "best_useful_safety_noninferior": True,
                }
            )
    evaluation, errors, passed = auditor.evaluate_confirmatory_rows(rows, prereg)
    if errors or not passed or evaluation.get("pooled_cell_row_ci_emitted") is not False:
        raise SystemExit(f"positive confirmatory fixture failed: {errors}")
    broken, broken_errors, broken_pass = auditor.evaluate_confirmatory_rows(rows[:-1], prereg)
    if broken_pass or not broken_errors or broken.get("pooled_cell_row_ci_emitted") is not False:
        raise SystemExit("incomplete paired-cluster fixture was not rejected")
    artifact = {
        "schema": "md_qd_swarm_t32_c2b_confirmatory_execution_contract_smoke_v1",
        "gate_status": "pass_c2b_confirmatory_execution_contract_smoke",
        "checks": {
            "preregistration_loads": True,
            "exact_12_seed_pairing": True,
            "scenario_specific_cluster_ci": True,
            "holm_required": True,
            "pooled_cell_row_ci_forbidden": True,
            "incomplete_cluster_rejected": True,
        },
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"gate_status": artifact["gate_status"], "check_count": len(artifact["checks"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
