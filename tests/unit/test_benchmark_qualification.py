from __future__ import annotations

from aerocity_method.evaluation.benchmark_qualification import (
    BenchmarkCandidateEvidence,
    BenchmarkQualificationProtocol,
    QualificationCriterion,
    qualify_benchmarks,
)


def protocol() -> BenchmarkQualificationProtocol:
    return BenchmarkQualificationProtocol(
        criteria=(
            QualificationCriterion("task_fit", 2.0),
            QualificationCriterion("reproducibility", 1.0),
        )
    )


def candidate(name: str, task_fit: float, **changes) -> BenchmarkCandidateEvidence:
    values = dict(
        benchmark_id=name,
        spatial_dimension=3,
        scores=(("task_fit", task_fit), ("reproducibility", 4.0)),
        score_justifications=(
            ("task_fit", "frozen task-fit evidence"),
            ("reproducibility", "frozen reproduction evidence"),
        ),
        source_locked=True,
        license_status="clear",
        license_audit_attempted=True,
        reproduction_status="passed",
        reproduction_attempted=True,
        adapter_status="passed",
        anti_leakage_status="passed",
        scenario_count=3,
        evidence_artifacts=(f"reports/{name}.json",),
        claim_limit="development evidence only",
    )
    values.update(changes)
    return BenchmarkCandidateEvidence(**values)


def test_not_run_candidate_prevents_premature_elimination():
    report = qualify_benchmarks(
        (
            candidate("alpha", 5.0),
            candidate("beta", 4.0),
            candidate(
                "gamma",
                1.0,
                reproduction_status="not_run",
                reproduction_attempted=False,
                adapter_status="not_run",
                anti_leakage_status="not_run",
            ),
        ),
        protocol(),
    )
    assert report["status"] == "QUALIFICATION_NOT_READY"
    assert report["selected"] == []
    assert report["eliminated"] == []


def test_not_deployed_candidate_is_pending_not_a_false_failure():
    report = qualify_benchmarks(
        (
            candidate("alpha", 5.0),
            candidate("beta", 4.0),
            candidate(
                "gamma",
                1.0,
                reproduction_status="not_deployed",
                reproduction_attempted=False,
                adapter_status="not_deployed",
                anti_leakage_status="not_run",
            ),
        ),
        protocol(),
    )
    assert report["status"] == "QUALIFICATION_NOT_READY"
    gamma = next(row for row in report["ranking"] if row["benchmark_id"] == "gamma")
    assert gamma["pending"] == ["REPRODUCTION_NOT_RUN", "ANTI_LEAKAGE_NOT_RUN", "ADAPTER_NOT_READY"]


def test_partial_adapter_cannot_be_selected_as_a_final_candidate():
    report = qualify_benchmarks(
        (
            candidate("alpha", 5.0, adapter_status="partial"),
            candidate("beta", 4.0),
            candidate("gamma", 3.0),
        ),
        protocol(),
    )
    assert report["status"] == "QUALIFICATION_NOT_READY"
    alpha = next(row for row in report["ranking"] if row["benchmark_id"] == "alpha")
    assert alpha["pending"] == ["ADAPTER_NOT_READY"]
    assert not alpha["eligible"]


def test_complete_evidence_selects_two_by_frozen_weighted_score():
    report = qualify_benchmarks(
        (candidate("alpha", 5.0), candidate("beta", 4.0), candidate("gamma", 1.0)),
        protocol(),
    )
    assert report["status"] == "QUALIFIED"
    assert report["selected"] == ["alpha", "beta"]
    assert report["eliminated"] == ["gamma"]


def test_failed_reproduction_is_a_hard_failure_not_missing_data():
    report = qualify_benchmarks(
        (
            candidate("alpha", 5.0),
            candidate("beta", 4.0),
            candidate("gamma", 5.0, reproduction_status="failed"),
        ),
        protocol(),
    )
    assert report["status"] == "QUALIFIED"
    gamma = next(row for row in report["ranking"] if row["benchmark_id"] == "gamma")
    assert not gamma["eligible"]
    assert "REPRODUCTION_FAILED" in gamma["hard_failures"]


def test_terminal_failure_does_not_require_wasteful_adapter_work():
    report = qualify_benchmarks(
        (
            candidate("alpha", 5.0),
            candidate("beta", 4.0),
            candidate(
                "gamma",
                5.0,
                license_status="unresolved",
                reproduction_status="not_run",
                reproduction_attempted=False,
                adapter_status="not_run",
                anti_leakage_status="not_run",
            ),
        ),
        protocol(),
    )
    assert report["status"] == "QUALIFIED"
    assert report["selected"] == ["alpha", "beta"]
    gamma = next(row for row in report["ranking"] if row["benchmark_id"] == "gamma")
    assert gamma["measurement_complete"]
    assert gamma["terminally_screened_out"]
    assert not gamma["eligible"]


def test_unresolved_license_without_a_completed_audit_remains_pending():
    report = qualify_benchmarks(
        (
            candidate("alpha", 5.0),
            candidate("beta", 4.0),
            candidate(
                "gamma",
                3.0,
                license_status="unresolved",
                license_audit_attempted=False,
                reproduction_status="not_run",
                reproduction_attempted=False,
                adapter_status="not_run",
                anti_leakage_status="not_run",
            ),
        ),
        protocol(),
    )
    gamma = next(row for row in report["ranking"] if row["benchmark_id"] == "gamma")
    assert not gamma["measurement_complete"]
    assert not gamma["terminally_screened_out"]


def test_pending_reproduction_with_too_few_scenarios_is_not_terminal():
    report = qualify_benchmarks(
        (
            candidate("alpha", 5.0),
            candidate("beta", 4.0),
            candidate(
                "gamma",
                3.0,
                reproduction_status="not_run",
                scenario_count=0,
            ),
        ),
        protocol(),
    )
    assert report["status"] == "QUALIFICATION_NOT_READY"
    gamma = next(row for row in report["ranking"] if row["benchmark_id"] == "gamma")
    assert not gamma["measurement_complete"]
    assert not gamma["terminally_screened_out"]


def test_two_dimensional_candidate_is_terminally_ineligible():
    report = qualify_benchmarks(
        (
            candidate("alpha", 5.0),
            candidate("beta", 4.0),
            candidate("gamma", 5.0, spatial_dimension=2),
        ),
        protocol(),
    )
    gamma = next(row for row in report["ranking"] if row["benchmark_id"] == "gamma")
    assert gamma["terminally_screened_out"]
    assert "DIMENSIONALITY_MISMATCH" in gamma["hard_failures"]
