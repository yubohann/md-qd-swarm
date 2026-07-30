from __future__ import annotations

from pathlib import Path

from aerocity_method.cli import main
from aerocity_method.contracts.io import canonical_sha256, read_json_object, write_json_atomic
from aerocity_method.contracts.models import ABI_VERSION
from aerocity_method.contracts.registry import (
    AdmissionError,
    ExperimentRegistry,
    SplitRegistry,
    ThirdPartyRegistry,
    load_json_yaml,
)

ROOT = Path(__file__).resolve().parents[2]


def passing_payload():
    return {
        "history_record": {
            "schema_version": ABI_VERSION,
            "run_or_change_id": "cli-run",
            "authority_version": "plan-v7",
            "code_snapshot_hash": canonical_sha256({"code": 1}),
            "config_hash": canonical_sha256({"config": 1}),
            "task_scene": "toy",
            "split_role": "development",
            "historical_pitfall_ids": ["P03_ARTIFACT_ABSENCE_OVERCLAIM"],
            "related_review_paths": ["docs/history.md"],
            "preventive_controls": ["artifact gate"],
            "falsification_tests": ["negative test"],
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


def test_repository_manifests_are_valid_and_toy_is_admitted():
    third = ThirdPartyRegistry(load_json_yaml(ROOT / "manifests" / "third_party_manifest.yaml"))
    experiments = ExperimentRegistry(
        load_json_yaml(ROOT / "manifests" / "experiment_registry.yaml"), third
    )
    splits = SplitRegistry(load_json_yaml(ROOT / "manifests" / "split_registry.yaml"))
    assert experiments.require_admitted("toy-g0-v1").adapter == "internal-toy"
    assert splits.get("toy-development-v1").role == "development"


def test_pending_adapter_cannot_enter_current_matrix():
    third = ThirdPartyRegistry(load_json_yaml(ROOT / "manifests" / "third_party_manifest.yaml"))
    try:
        third.require_admitted("AeroCityBench-public")
    except AdmissionError as exc:
        assert "pending_admission" in str(exc)
    else:
        raise AssertionError("pending adapter was incorrectly admitted")


def test_cli_go_exit_and_atomic_report(tmp_path):
    source = tmp_path / "input.json"
    output = tmp_path / "output.json"
    write_json_atomic(source, passing_payload())
    assert main(("--input", str(source), "--output", str(output))) == 0
    assert read_json_object(output)["g0"]["status"] == "GO_TO_M1"


def test_cli_pause_exit_for_leakage(tmp_path):
    payload = passing_payload()
    payload["g0_evidence"]["leakage_errors"] = 1
    source = tmp_path / "input.json"
    output = tmp_path / "output.json"
    write_json_atomic(source, payload)
    assert main(("--input", str(source), "--output", str(output))) == 3
    assert read_json_object(output)["g0"]["status"] == "PAUSE_CURRENT_RUN"


def test_cli_validity_exit(tmp_path):
    payload = passing_payload()
    payload["validity_evidence"]["opportunities_total"] = 0
    source = tmp_path / "input.json"
    output = tmp_path / "output.json"
    write_json_atomic(source, payload)
    assert main(("--input", str(source), "--output", str(output))) == 4


def test_cli_attribution_unresolved_exit(tmp_path):
    payload = passing_payload()
    payload["g0_evidence"]["feasible_cells"] = 1
    source = tmp_path / "input.json"
    output = tmp_path / "output.json"
    write_json_atomic(source, payload)
    assert main(("--input", str(source), "--output", str(output))) == 5
    assert read_json_object(output)["g0"]["status"] == "ATTRIBUTION_UNRESOLVED"


def test_cli_schema_error_exit(tmp_path):
    source = tmp_path / "input.json"
    output = tmp_path / "output.json"
    write_json_atomic(source, {"missing": "everything"})
    assert main(("--input", str(source), "--output", str(output))) == 2
    assert read_json_object(output)["status"] == "CONFIG_OR_SCHEMA_ERROR"


def test_cli_dry_run_does_not_generate_scientific_result(tmp_path):
    source = tmp_path / "input.json"
    output = tmp_path / "output.json"
    write_json_atomic(source, passing_payload())
    assert main(("--input", str(source), "--output", str(output), "--dry-run")) == 0
    report = read_json_object(output)
    assert report["status"] == "DRY_RUN_VALID"
    assert report["scientific_result_generated"] is False


def test_cli_dry_run_rejects_invalid_schema(tmp_path):
    source = tmp_path / "input.json"
    output = tmp_path / "output.json"
    write_json_atomic(source, {"not": "a G0 contract"})
    assert main(("--input", str(source), "--output", str(output), "--dry-run")) == 2
    assert read_json_object(output)["status"] == "CONFIG_OR_SCHEMA_ERROR"
