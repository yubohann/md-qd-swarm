"""Synthetic, non-executing smoke for the paired-study preflight tool."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PREFLIGHT = ROOT / "scripts" / "assess_t32_paired_study_preflight.py"
INPUT_SCHEMA = "md_qd_swarm_t32_paired_study_preflight_input_v1"


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run(input_path: Path, output_path: Path, expected_returncode: int) -> dict[str, Any]:
    result = subprocess.run(
        [sys.executable, str(PREFLIGHT), "--input", str(input_path), "--output", str(output_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != expected_returncode:
        raise AssertionError(
            f"unexpected return code {result.returncode}, expected {expected_returncode}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return json.loads(output_path.read_text(encoding="utf-8"))


def complete_input() -> dict[str, Any]:
    return {
        "schema": INPUT_SCHEMA,
        "study_id": "synthetic_paired_preflight_contract_smoke",
        "evidence_scope": "synthetic_contract_smoke_only",
        "estimand": {
            "id": "synthetic_useful_slate_minus_default_u440",
            "unit": "confirmed_targets_at_u440",
            "analysis_unit": "paired_base_block",
            "direction": "greater",
            "null_value": 0.0,
            "minimum_practical_effect": 0.75,
            "promotion_ci_lower_bound": 0.0,
        },
        "multiplicity": {
            "family_id": "synthetic_c2b_and_validation_primary_family",
            "family_scope": "two preregistered scenario-cell contrasts",
            "planned_primary_hypothesis_count": 2,
            "adjustment": "holm",
            "alpha": 0.05,
        },
        "precision": {
            "confidence_level": 0.95,
            "target_power": 0.8,
            "target_ci_half_width": 0.5,
            "bootstrap_samples": 10000,
            "simulation_draws": 10000,
            "random_seed": 20260711,
        },
        "pilot": {
            "status": "available",
            "source_id": "synthetic_nonexperimental_fixture",
            "source_scope": "synthetic_contract_smoke_only",
            "paired_deltas": [1.1, 1.6, 1.4, 1.9, 1.2, 1.8, 1.5, 1.7],
        },
        "planned_block_counts": {
            "c2b_micro_per_scenario": 4,
            "c2b_confirmatory_per_scenario": 12,
            "validation64_paired_base_blocks": 16,
        },
        "promotion_plan_id": "c2b_confirmatory_per_scenario",
    }


def missing_pilot_input() -> dict[str, Any]:
    payload = complete_input()
    payload["study_id"] = "synthetic_missing_pilot_contract_smoke"
    payload["pilot"] = {
        "status": "declared_missing",
        "missing_reason": "no train-side paired pilot has been collected",
    }
    return payload


def declared_null_pilot_input() -> dict[str, Any]:
    payload = complete_input()
    payload["study_id"] = "synthetic_declared_null_pilot_contract_smoke"
    payload["pilot"] = {
        "status": "declared_null",
        "missing_reason": "a declared null is not a substitute for observed paired pilot deltas",
    }
    return payload


def missing_estimand_input() -> dict[str, Any]:
    payload = complete_input()
    payload["study_id"] = "synthetic_missing_estimand_contract_smoke"
    payload.pop("estimand")
    return payload


def missing_multiplicity_input() -> dict[str, Any]:
    payload = complete_input()
    payload["study_id"] = "synthetic_missing_multiplicity_contract_smoke"
    payload.pop("multiplicity")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "paper_notes" / "t32_paired_study_preflight_synthetic_smoke_20260711"),
    )
    args = parser.parse_args()
    output_dir = Path(args.output_dir).resolve()
    available_input = output_dir / "synthetic_available_pilot_input.json"
    missing_input = output_dir / "synthetic_missing_pilot_input.json"
    declared_null_input = output_dir / "synthetic_declared_null_pilot_input.json"
    available_report = output_dir / "synthetic_available_pilot_report.json"
    missing_report = output_dir / "synthetic_missing_pilot_report.json"
    declared_null_report = output_dir / "synthetic_declared_null_pilot_report.json"
    missing_estimand_input_path = output_dir / "synthetic_missing_estimand_input.json"
    missing_estimand_report = output_dir / "synthetic_missing_estimand_report.json"
    missing_multiplicity_input_path = output_dir / "synthetic_missing_multiplicity_input.json"
    missing_multiplicity_report = output_dir / "synthetic_missing_multiplicity_report.json"
    write_json(available_input, complete_input())
    write_json(missing_input, missing_pilot_input())
    write_json(declared_null_input, declared_null_pilot_input())
    write_json(missing_estimand_input_path, missing_estimand_input())
    write_json(missing_multiplicity_input_path, missing_multiplicity_input())
    available = run(available_input, available_report, expected_returncode=0)
    missing = run(missing_input, missing_report, expected_returncode=1)
    declared_null = run(declared_null_input, declared_null_report, expected_returncode=1)
    missing_estimand = run(missing_estimand_input_path, missing_estimand_report, expected_returncode=1)
    missing_multiplicity = run(missing_multiplicity_input_path, missing_multiplicity_report, expected_returncode=1)
    assert available["gate_status"] == "pass_paired_study_preflight"
    assert available["promotion_preflight"]["promotion_authorized"] is False
    assert available["pilot_effect_estimate"]["mean_paired_delta"] is not None
    assert set(available["recommendations"]) == {
        "c2b_micro_per_scenario",
        "c2b_confirmatory_per_scenario",
        "validation64_paired_base_blocks",
    }
    assert missing["gate_status"] == "blocked_paired_study_preflight"
    assert missing["promotion_preflight"]["blocked"] is True
    if "pilot_effect_estimate" in missing:
        raise AssertionError("declared missing pilot must not fabricate an effect estimate")
    assert declared_null["gate_status"] == "blocked_paired_study_preflight"
    assert declared_null["promotion_preflight"]["blocked"] is True
    if "pilot_effect_estimate" in declared_null:
        raise AssertionError("declared null pilot must not fabricate an effect estimate")
    for invalid, required_error in (
        (missing_estimand, "estimand object is required"),
        (missing_multiplicity, "multiplicity object is required"),
    ):
        assert invalid["gate_status"] == "blocked_paired_study_preflight"
        assert invalid["promotion_preflight"]["blocked"] is True
        assert required_error in invalid["validation_errors"]
        if "pilot_effect_estimate" in invalid:
            raise AssertionError("incomplete preregistration must not emit an effect estimate")
    summary = {
        "schema": "md_qd_swarm_t32_paired_study_preflight_smoke_v1",
        "status": "pass",
        "evidence_scope": "synthetic_contract_smoke_only",
        "available_pilot_preflight_status": available["promotion_preflight"]["preflight_status"],
        "missing_pilot_gate_status": missing["gate_status"],
        "missing_pilot_fail_closed": missing["promotion_preflight"]["blocked"],
        "declared_null_pilot_fail_closed": declared_null["promotion_preflight"]["blocked"],
        "missing_estimand_fail_closed": missing_estimand["promotion_preflight"]["blocked"],
        "missing_multiplicity_fail_closed": missing_multiplicity["promotion_preflight"]["blocked"],
        "promotion_authorized_by_preflight": available["promotion_preflight"]["promotion_authorized"],
        "formal_qd_score_allowed": False,
        "paper_main_table_permission": False,
    }
    write_json(output_dir / "smoke_summary.json", summary)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
