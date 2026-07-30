from __future__ import annotations

import pytest

from aerocity_method.archives.qd import ArchiveSpec, DescriptorAxis, Elite, QDArchive
from aerocity_method.contracts.io import canonical_sha256
from aerocity_method.evaluation.gate import G0Evidence, evaluate_g0
from aerocity_method.evaluation.history_gate import (
    HistoricalRegressionRecord,
    evaluate_history_gate,
)
from aerocity_method.evaluation.ledger import (
    BudgetExceeded,
    ResourceLedger,
    RunLedger,
    RunRecord,
)
from aerocity_method.evaluation.metrics import (
    archive_metrics,
    calibration_error,
    cpe_lca,
    selection_gain,
    selection_regret,
)
from aerocity_method.evaluation.validity import (
    EvaluationValidityEvidence,
    ValidityThresholds,
    evaluate_validity,
)


def history_record(**changes):
    values = dict(
        run_or_change_id="run-1",
        authority_version="plan-v1",
        code_snapshot_hash=canonical_sha256({"code": 1}),
        config_hash=canonical_sha256({"config": 1}),
        task_scene="toy-scene",
        split_role="development",
        historical_pitfall_ids=("P03_ARTIFACT_ABSENCE_OVERCLAIM",),
        related_review_paths=("docs/history.md",),
        preventive_controls=("artifact gate",),
        falsification_tests=("missing artifact test",),
        falsification_results=("PASS",),
        artifact_completeness_status="PASS",
        open_upstream_failures=(),
    )
    values.update(changes)
    return HistoricalRegressionRecord(**values)


def validity_evidence(**changes):
    values = dict(
        scene_validator_passed=True,
        reset_stable=True,
        asset_closure_passed=True,
        targets_total=10,
        legal_targets=10,
        reachable_targets=10,
        observable_targets=9,
        opportunities_total=20,
        oracle_feasible_instances=4,
        oracle_total_instances=4,
        random_score=0.1,
        strong_baseline_score=0.5,
        oracle_score=0.9,
        score_floor=0.0,
        score_ceiling=1.0,
        richness_ranges=(("topology", 1.0), ("occlusion", 0.5)),
        metric_monotonic=True,
        split_registered=True,
        budget_registered=True,
        privileges_equal=True,
        failure_denominator_complete=True,
        independent_units=4,
    )
    values.update(changes)
    return EvaluationValidityEvidence(**values)


def passing_g0(**changes):
    values = dict(
        history=evaluate_history_gate(history_record()),
        validity=evaluate_validity(validity_evidence()),
        artifact_complete=True,
        correctness_errors=0,
        provenance_errors=0,
        leakage_errors=0,
        illegal_probability_mass=0.0,
        feasible_cells=2,
        duplicate_ratio=0.0,
        rl_interface_ready=True,
        rl_dependency_ready=True,
        signal_metric="CPE-LCA",
        signal_direction="lower",
        baseline_signal=2.0,
        method_signal=1.5,
        signal_tolerance=0.0,
        compute_within_budget=True,
        memory_within_budget=True,
        novelty_search_complete=True,
    )
    values.update(changes)
    return G0Evidence(**values)


def test_history_gate_passes_complete_record():
    assert evaluate_history_gate(history_record()).status == "PASS"


def test_history_gate_opens_on_missing_controls():
    report = evaluate_history_gate(history_record(preventive_controls=()))
    assert report.status == "OPEN"


def test_history_gate_fails_confirmed_regression():
    report = evaluate_history_gate(history_record(falsification_results=("FAIL: reproduced",)))
    assert report.status == "FAIL"


def test_history_gate_not_applicable_requires_justification():
    report = evaluate_history_gate(
        history_record(
            historical_pitfall_ids=("NONE_WITH_JUSTIFICATION",),
            related_review_paths=(),
            preventive_controls=(),
            falsification_tests=(),
            falsification_results=(),
            not_applicable_justification="documentation spelling only",
        )
    )
    assert report.status == "NOT_APPLICABLE"


def test_validity_passes_balanced_task():
    assert evaluate_validity(validity_evidence()).status == "PASS"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"scene_validator_passed": False}, "SCENE_VALIDATOR_FAILED"),
        ({"observable_targets": 0}, "OBSERVABLE_TARGET_FRACTION_LOW"),
        ({"opportunities_total": 0}, "NO_LEGAL_OBSERVATION_OPPORTUNITIES"),
        ({"strong_baseline_score": 0.11}, "RANDOM_TO_BASELINE_GAP_TOO_SMALL"),
        ({"failure_denominator_complete": False}, "FAILURE_DENOMINATOR_INCOMPLETE"),
    ],
)
def test_validity_failure_reasons_are_specific(change, reason):
    report = evaluate_validity(validity_evidence(**change))
    assert report.status == "VALIDITY_NOT_READY"
    assert reason in report.reasons


def test_validity_contradiction_is_unresolved():
    report = evaluate_validity(
        validity_evidence(unresolved_contradictions=("oracle below baseline",))
    )
    assert report.status == "ATTRIBUTION_UNRESOLVED"


def test_validity_threshold_validation():
    with pytest.raises(ValueError):
        ValidityThresholds(minimum_legal_fraction=1.1)


def test_metrics_have_correct_direction():
    assert selection_gain(0.8, 0.5) == pytest.approx(0.3)
    assert selection_regret(0.8, 1.0) == pytest.approx(0.2)
    assert selection_regret(1.2, 1.0) == 0.0
    assert calibration_error((0.2, 0.8), (0.0, 1.0)) == pytest.approx(0.2)


def test_cpe_lca_is_checkpoint_normalized():
    assert cpe_lca((0, 1, 2), (2, 1, 0)) == pytest.approx(1.0)
    assert cpe_lca((0, 10, 20), (2, 1, 0)) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        cpe_lca((0, 0), (1, 0))


def test_archive_metric_duplicate_ratio_is_zero(manifests):
    archive = QDArchive(
        ArchiveSpec((DescriptorAxis("x", 0, 1, 2), DescriptorAxis("z", 0, 1, 2)))
    )
    archive.add_or_update(
        Elite(
            candidate_id=manifests[0].candidate_id,
            manifest_hash=manifests[0].manifest_hash,
            behavior_hash=canonical_sha256({"b": 1}),
            realised_descriptor=(0.1, 0.1),
            quality=1,
            cost=0,
            feasible=True,
            source="test",
        )
    )
    assert archive_metrics(archive)["duplicate_ratio"] == 0.0


def test_resource_ledger_rejects_before_overrun():
    ledger = ResourceLedger({"wall": 10.0})
    ledger.consume("wall", 8)
    with pytest.raises(BudgetExceeded):
        ledger.consume("wall", 3)
    assert ledger.used["wall"] == 8.0


def test_run_ledger_keeps_failures_in_denominator():
    ledger = RunLedger()
    ledger.add(RunRecord("run-1", "EXECUTED", "VALID"))
    ledger.add(RunRecord("run-2", "TIMEOUT", "NOT_EVALUATED", failure_class="COMPUTE"))
    ledger.add(RunRecord("run-2-retry", "EXECUTED", "VALID", retried_from="run-2"))
    assert ledger.denominator_complete()
    assert ledger.summary() == {
        "planned": 3,
        "executed": 2,
        "failed": 1,
        "retried": 1,
        "scientifically_valid": 2,
    }


def test_g0_passes_complete_evidence():
    assert evaluate_g0(passing_g0()).status == "GO_TO_M1"


def test_g0_hard_failure_has_highest_priority():
    report = evaluate_g0(
        passing_g0(
            leakage_errors=1,
            validity=evaluate_validity(validity_evidence(observable_targets=0)),
        )
    )
    assert report.status == "PAUSE_CURRENT_RUN"
    assert "LEAKAGE_ERRORS" in report.reasons


def test_g0_missing_artifact_pauses_current_run():
    report = evaluate_g0(passing_g0(artifact_complete=False))
    assert report.status == "PAUSE_CURRENT_RUN"
    assert "ARTIFACT_INCOMPLETE" in report.reasons


def test_g0_validity_not_ready_is_not_algorithm_failure():
    report = evaluate_g0(
        passing_g0(validity=evaluate_validity(validity_evidence(opportunities_total=0)))
    )
    assert report.status == "VALIDITY_NOT_READY"


def test_g0_weak_signal_is_unresolved_not_auto_deletion():
    report = evaluate_g0(passing_g0(method_signal=3.0))
    assert report.status == "ATTRIBUTION_UNRESOLVED"
    assert "PRE_REGISTERED_SIGNAL_NOT_NONINFERIOR" in report.reasons


def test_g0_missing_rl_dependency_is_explicit():
    report = evaluate_g0(passing_g0(rl_dependency_ready=False))
    assert report.status == "ATTRIBUTION_UNRESOLVED"
    assert "RL_DEPENDENCY_UNAVAILABLE" in report.reasons


def test_g0_candidate_headroom_is_required_without_deleting_qd():
    report = evaluate_g0(passing_g0(feasible_cells=1))
    assert report.status == "ATTRIBUTION_UNRESOLVED"
    assert "INSUFFICIENT_FEASIBLE_CELLS" in report.reasons
