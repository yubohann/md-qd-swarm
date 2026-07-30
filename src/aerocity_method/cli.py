"""G0 evidence validator CLI."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from aerocity_method.contracts.io import canonical_sha256, read_json_object, write_json_atomic
from aerocity_method.evaluation.gate import G0Evidence, evaluate_g0
from aerocity_method.evaluation.history_gate import (
    HistoricalRegressionRecord,
    evaluate_history_gate,
)
from aerocity_method.evaluation.validity import (
    EvaluationValidityEvidence,
    ValidityThresholds,
    evaluate_validity,
)

EXIT_CODES = {
    "GO_TO_M1": 0,
    "PAUSE_CURRENT_RUN": 3,
    "VALIDITY_NOT_READY": 4,
    "ATTRIBUTION_UNRESOLVED": 5,
}


def evaluate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    history_record = HistoricalRegressionRecord.from_dict(payload["history_record"])
    history_report = evaluate_history_gate(history_record)
    validity_payload = payload["validity_evidence"]
    validity_evidence = EvaluationValidityEvidence(
        scene_validator_passed=validity_payload["scene_validator_passed"],
        reset_stable=validity_payload["reset_stable"],
        asset_closure_passed=validity_payload["asset_closure_passed"],
        targets_total=validity_payload["targets_total"],
        legal_targets=validity_payload["legal_targets"],
        reachable_targets=validity_payload["reachable_targets"],
        observable_targets=validity_payload["observable_targets"],
        opportunities_total=validity_payload["opportunities_total"],
        oracle_feasible_instances=validity_payload["oracle_feasible_instances"],
        oracle_total_instances=validity_payload["oracle_total_instances"],
        random_score=validity_payload["random_score"],
        strong_baseline_score=validity_payload["strong_baseline_score"],
        oracle_score=validity_payload["oracle_score"],
        score_floor=validity_payload["score_floor"],
        score_ceiling=validity_payload["score_ceiling"],
        richness_ranges=tuple(
            (key, value) for key, value in validity_payload["richness_ranges"].items()
        ),
        metric_monotonic=validity_payload["metric_monotonic"],
        split_registered=validity_payload["split_registered"],
        budget_registered=validity_payload["budget_registered"],
        privileges_equal=validity_payload["privileges_equal"],
        failure_denominator_complete=validity_payload["failure_denominator_complete"],
        independent_units=validity_payload["independent_units"],
        unresolved_contradictions=tuple(
            validity_payload.get("unresolved_contradictions", [])
        ),
        schema_version=validity_payload.get(
            "schema_version", history_record.schema_version
        ),
    )
    thresholds = ValidityThresholds(**payload.get("validity_thresholds", {}))
    validity_report = evaluate_validity(validity_evidence, thresholds)
    g0 = payload["g0_evidence"]
    evidence = G0Evidence(
        history=history_report,
        validity=validity_report,
        artifact_complete=g0["artifact_complete"],
        correctness_errors=g0["correctness_errors"],
        provenance_errors=g0["provenance_errors"],
        leakage_errors=g0["leakage_errors"],
        illegal_probability_mass=g0["illegal_probability_mass"],
        feasible_cells=g0["feasible_cells"],
        duplicate_ratio=g0["duplicate_ratio"],
        rl_interface_ready=g0["rl_interface_ready"],
        rl_dependency_ready=g0["rl_dependency_ready"],
        signal_metric=g0["signal_metric"],
        signal_direction=g0["signal_direction"],
        baseline_signal=g0["baseline_signal"],
        method_signal=g0["method_signal"],
        signal_tolerance=g0["signal_tolerance"],
        compute_within_budget=g0["compute_within_budget"],
        memory_within_budget=g0["memory_within_budget"],
        novelty_search_complete=g0["novelty_search_complete"],
        unresolved_factors=tuple(g0.get("unresolved_factors", [])),
    )
    report = evaluate_g0(evidence)
    return {
        "schema_version": history_record.schema_version,
        "input_hash": canonical_sha256(payload),
        "history_gate": history_report.to_dict(),
        "validity_gate": validity_report.to_dict(),
        "g0": report.to_dict(),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate AeroCity method M0/G0 evidence")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        payload = read_json_object(args.input)
        if args.dry_run:
            evaluate_payload(payload)
            report = {
                "status": "DRY_RUN_VALID",
                "input_hash": canonical_sha256(payload),
                "scientific_result_generated": False,
            }
            write_json_atomic(args.output, report)
            print(json.dumps(report, sort_keys=True))
            return 0
        report = evaluate_payload(payload)
        write_json_atomic(args.output, report)
        summary = {"status": report["g0"]["status"], "output": str(args.output)}
        print(json.dumps(summary, sort_keys=True))
        return EXIT_CODES[report["g0"]["status"]]
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as exc:
        error = {"status": "CONFIG_OR_SCHEMA_ERROR", "error": str(exc)}
        try:
            write_json_atomic(args.output, error)
        except OSError:
            pass
        print(json.dumps(error, sort_keys=True), file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover - last-resort process boundary
        error = {"status": "UNHANDLED_EXECUTION_ERROR", "error": repr(exc)}
        try:
            write_json_atomic(args.output, error)
        except OSError:
            pass
        print(json.dumps(error, sort_keys=True), file=sys.stderr)
        return 10


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
