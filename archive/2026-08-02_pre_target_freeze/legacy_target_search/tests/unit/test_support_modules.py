from __future__ import annotations

from aerocity_method.contracts.snapshot import build_source_snapshot, verify_source_snapshot
from aerocity_method.evaluation.artifacts import validate_artifacts
from aerocity_method.evaluation.validators import (
    MetricScenario,
    SceneValidationProbe,
    TargetOpportunityProbe,
    build_validity_evidence,
    metric_is_monotonic,
)
from aerocity_method.evaluation.validity import evaluate_validity
from aerocity_method.runtime.process_boundary import (
    build_public_request,
    sanitized_method_environment,
    validate_public_request,
)


def test_source_snapshot_detects_file_change(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("answer = 1\n", encoding="utf-8")
    snapshot = build_source_snapshot(tmp_path, ("source.py",))
    assert verify_source_snapshot(tmp_path, snapshot) == ()
    source.write_text("answer = 2\n", encoding="utf-8")
    assert verify_source_snapshot(tmp_path, snapshot) == ("source.py",)


def test_artifact_completeness_checks_files_shards_and_counts(tmp_path):
    (tmp_path / "report.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "shard-a").mkdir()
    passing = validate_artifacts(
        tmp_path,
        ("report.json",),
        ("shard-a",),
        planned=2,
        executed=1,
        failed=1,
    )
    assert passing.status == "PASS"
    failing = validate_artifacts(
        tmp_path,
        ("missing.json",),
        ("shard-a", "./shard-a"),
        planned=2,
        executed=1,
        failed=0,
    )
    assert failing.status == "FAIL"
    assert failing.duplicate_shard_directories == ("shard-a",)


def test_validity_builder_uses_method_independent_probes():
    scene = SceneValidationProbe(
        "scene-a", True, 2, 2, 3, 1, "reset-hash", "reset-hash"
    )
    targets = (
        TargetOpportunityProbe("target-a", True, True, 2),
        TargetOpportunityProbe("target-b", True, True, 1),
    )
    evidence = build_validity_evidence(
        (scene,),
        targets,
        oracle_feasible_instances=2,
        oracle_total_instances=2,
        random_score=0.1,
        strong_baseline_score=0.5,
        oracle_score=0.9,
        score_floor=0.0,
        score_ceiling=1.0,
        richness_ranges=(("topology", 1.0), ("occlusion", 0.5)),
        metric_scenarios=(
            MetricScenario(0, 1, 2, 0),
            MetricScenario(1, 0, 1, 1),
        ),
        split_registered=True,
        budget_registered=True,
        privileges_equal=True,
        failure_denominator_complete=True,
        independent_units=4,
    )
    assert evaluate_validity(evidence).status == "PASS"


def test_metric_monotonicity_detects_inverted_score():
    assert not metric_is_monotonic(
        (MetricScenario(0, 1, 2, 1), MetricScenario(1, 0, 1, 0))
    )


def test_public_request_round_trip_and_environment_sanitization(context, manifests):
    payload = build_public_request(context, manifests, (True, False, True))
    assert validate_public_request(payload)["request_hash"] == payload["request_hash"]
    environment = sanitized_method_environment(
        {
            "PATH": "safe",
            "PRIVATE_TOKEN": "hidden",
            "PUBLIC_CONFIG": "private-canary-42",
        },
        canaries=("private-canary-42",),
    )
    assert environment == {"PATH": "safe"}
