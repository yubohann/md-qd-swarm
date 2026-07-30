from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from aerocity_method.contracts.io import canonical_sha256, read_json_object, write_json_atomic
from aerocity_method.contracts.models import ABI_VERSION


def _passing_payload() -> dict[str, Any]:
    return {
        "history_record": {
            "schema_version": ABI_VERSION,
            "run_or_change_id": "process-cli-matrix",
            "authority_version": "method-plan-v7-executable-m0-g0-contract",
            "code_snapshot_hash": canonical_sha256({"code": "matrix"}),
            "config_hash": canonical_sha256({"config": "matrix"}),
            "task_scene": "deterministic-toy",
            "split_role": "development",
            "historical_pitfall_ids": ["P03_ARTIFACT_ABSENCE_OVERCLAIM"],
            "related_review_paths": ["docs/历史踩坑档案/历史踩坑禁止重犯清单.md"],
            "preventive_controls": ["artifact completeness gate"],
            "falsification_tests": ["missing artifact negative path"],
            "falsification_results": ["PASS"],
            "artifact_completeness_status": "PASS",
            "open_upstream_failures": [],
        },
        "validity_evidence": {
            "schema_version": ABI_VERSION,
            "scene_validator_passed": True,
            "reset_stable": True,
            "asset_closure_passed": True,
            "targets_total": 8,
            "legal_targets": 8,
            "reachable_targets": 8,
            "observable_targets": 8,
            "opportunities_total": 16,
            "oracle_feasible_instances": 4,
            "oracle_total_instances": 4,
            "random_score": 0.1,
            "strong_baseline_score": 0.5,
            "oracle_score": 0.9,
            "score_floor": 0.0,
            "score_ceiling": 1.0,
            "richness_ranges": {"topology": 1.0, "occlusion": 0.5},
            "metric_monotonic": True,
            "split_registered": True,
            "budget_registered": True,
            "privileges_equal": True,
            "failure_denominator_complete": True,
            "independent_units": 4,
        },
        "g0_evidence": {
            "artifact_complete": True,
            "correctness_errors": 0,
            "provenance_errors": 0,
            "leakage_errors": 0,
            "illegal_probability_mass": 0.0,
            "feasible_cells": 2,
            "duplicate_ratio": 0.0,
            "rl_interface_ready": True,
            "rl_dependency_ready": True,
            "signal_metric": "CPE-LCA",
            "signal_direction": "lower",
            "baseline_signal": 2.0,
            "method_signal": 1.5,
            "signal_tolerance": 0.0,
            "compute_within_budget": True,
            "memory_within_budget": True,
            "novelty_search_complete": True,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Exercise all G0 CLI process exit paths")
    parser.add_argument("--output-directory", required=True, type=Path)
    args = parser.parse_args()
    args.output_directory.mkdir(parents=True, exist_ok=True)
    cases: dict[str, tuple[dict[str, Any], int, bool]] = {}
    cases["go"] = (_passing_payload(), 0, False)
    pause = _passing_payload()
    pause["g0_evidence"]["leakage_errors"] = 1
    cases["pause"] = (pause, 3, False)
    validity = _passing_payload()
    validity["validity_evidence"]["opportunities_total"] = 0
    cases["validity"] = (validity, 4, False)
    attribution = _passing_payload()
    attribution["g0_evidence"]["feasible_cells"] = 1
    cases["attribution"] = (attribution, 5, False)
    cases["schema"] = ({"invalid": True}, 2, False)
    cases["dry_run"] = (copy.deepcopy(_passing_payload()), 0, True)
    rows: list[dict[str, Any]] = []
    for name, (payload, expected_exit, dry_run) in cases.items():
        input_path = args.output_directory / f"{name}-input.json"
        output_path = args.output_directory / f"{name}-output.json"
        write_json_atomic(input_path, payload)
        command = [
            sys.executable,
            "-m",
            "aerocity_method.cli",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ]
        if dry_run:
            command.append("--dry-run")
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        result = read_json_object(output_path)
        rows.append(
            {
                "case": name,
                "expected_exit": expected_exit,
                "actual_exit": completed.returncode,
                "status": result.get("status", result.get("g0", {}).get("status")),
                "passed": completed.returncode == expected_exit,
            }
        )
    report = {
        "schema_version": ABI_VERSION,
        "cases": rows,
        "status": "PASS" if all(row["passed"] for row in rows) else "FAIL",
    }
    report_path = args.output_directory / "cli-matrix-report.json"
    write_json_atomic(report_path, report)
    print(json.dumps({"status": report["status"], "output": str(report_path)}))
    return 0 if report["status"] == "PASS" else 7


if __name__ == "__main__":
    raise SystemExit(main())
