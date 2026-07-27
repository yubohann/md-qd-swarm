from __future__ import annotations

import json
from pathlib import Path

import pytest

from md_qd_swarm.experiment_coordinator import (
    REQUIRED_SUCCESS_EVIDENCE,
    build_native_job_request,
)
from md_qd_swarm.experiment_freeze import canonical_freeze_sha256
from md_qd_swarm.experiment_queue import build_experiment_queue
from md_qd_swarm.experiment_runtime import canonical_sha256, write_json_atomic
from md_qd_swarm.validation_admission import (
    BENCHMARK_GATE,
    METHOD_GATE,
    evaluate_validation_screening,
)
from tests.native_artifact_support import attach_execution_artifacts

ROOT = Path(__file__).parents[1]


def _freeze() -> dict:
    return json.loads((ROOT / "examples/five_day_experiment_freeze.json").read_text())


def _queue(freeze: dict) -> dict:
    jobs = [
        attach_execution_artifacts(job.as_dict())
        for job in build_experiment_queue(freeze)
        if "validation-screening" in job.analysis_blocks
    ]
    assert len(jobs) == 48
    return {
        "schema": "md-qd-swarm.experiment-queue",
        "freeze_sha256": canonical_freeze_sha256(freeze),
        "queue_sha256": canonical_sha256(jobs),
        "jobs": jobs,
    }


def _result(
    queue: dict,
    job: dict,
    *,
    n5: int,
    descriptor_source: str = "native-applied-pose-v1",
    formal: bool = True,
) -> dict:
    ids = [f"target-{index:02d}" for index in range(32)]
    retained = {
        "N0": ids,
        "N1": ids,
        "N2": ids,
        "N3": ids,
        "N4": ids[: max(n5, 16)],
        "N5": ids[:n5],
    }
    levels = ("N0", "N1", "N2", "N3", "N4", "N5")
    losses = {
        f"{left}->{right}": sorted(set(retained[left]) - set(retained[right]))
        for left, right in zip(levels[:-1], levels[1:], strict=True)
    }
    evidence = {key: {"present": True} for key in REQUIRED_SUCCESS_EVIDENCE}
    evidence["native_action_receipt"] = {
        "realized_descriptor_source": descriptor_source,
        "present": True,
    }
    evidence["n0_n5_retained_and_loss_ids"] = {
        "counts": {level: len(retained[level]) for level in levels},
        "retained": retained,
        "loss_sets": losses,
        "formal_benchmark_admission": formal,
    }
    request = build_native_job_request(
        freeze_sha256=queue["freeze_sha256"],
        queue_sha256=queue["queue_sha256"],
        job=job,
    )
    previous = request["semantic_identity"]["semantic_chain_sha256"]
    runtime_payloads = {}
    runtime_hashes = {}
    for field in (
        "candidate_bundle_sha256",
        "action_proposal_sha256",
        "action_token_sha256",
        "applied_route_sha256",
        "perception_frame_bundle_sha256",
        "communication_trace_sha256",
        "metrics_sha256",
        "receipt_sha256",
    ):
        runtime_payload = {"kind": field, "parent_sha256": previous}
        runtime_digest = canonical_sha256(runtime_payload)
        runtime_payloads[field] = runtime_payload
        runtime_hashes[field] = runtime_digest
        previous = runtime_digest
    evidence["scenario_episode_method_hashes"] = request["semantic_identity"]
    evidence["native_action_receipt"].update(
        {
            "runtime_payloads": runtime_payloads,
            "runtime_hashes": runtime_hashes,
        }
    )
    evidence["camera_rgb_depth_semantic_timestamps"]["frame_bundle_sha256"] = (
        runtime_hashes["perception_frame_bundle_sha256"]
    )
    evidence["communication_trace"]["trace_sha256"] = runtime_hashes[
        "communication_trace_sha256"
    ]
    evidence["path_energy_collision_guard_return_timeout_metrics"]["metrics_sha256"] = (
        runtime_hashes["metrics_sha256"]
    )
    return {
        "schema": "md-qd-swarm.native-job-result",
        "freeze_sha256": queue["freeze_sha256"],
        "queue_sha256": queue["queue_sha256"],
        "job_id": job["job_id"],
        "job_identity_sha256": request["job_identity_sha256"],
        "request_sha256": request["request_sha256"],
        "semantic_identity": request["semantic_identity"],
        "status": "succeeded",
        "evidence": evidence,
    }


def _write_screening(
    tmp_path: Path,
    *,
    q1r1_n5: int = 24,
    q1r0_n5: int = 20,
    q0r1_n5: int = 18,
    q0r0_n5: int = 16,
    qd_source: str = "native-applied-pose-v1",
) -> tuple[dict, dict, Path]:
    freeze = _freeze()
    queue = _queue(freeze)
    results = tmp_path / "results"
    scores = {"Q1R1": q1r1_n5, "Q1R0": q1r0_n5, "Q0R1": q0r1_n5, "Q0R0": q0r0_n5}
    for job in queue["jobs"]:
        comparator = job["factor_arm"] or job["method_id"]
        n5 = scores.get(comparator, 16)
        source = qd_source if comparator in ("Q1R1", "Q1R0") else "native-applied-pose-v1"
        payload = _result(queue, job, n5=n5, descriptor_source=source)
        write_json_atomic(results / f"{job['job_id']}.json", payload)
    return freeze, queue, results


def test_missing_screening_result_never_unlocks_blind_test(tmp_path: Path) -> None:
    freeze, queue, results = _write_screening(tmp_path)
    (results / f"{queue['jobs'][0]['job_id']}.json").unlink()
    report = evaluate_validation_screening(queue, freeze, results)
    assert report["screening"]["expected_job_count"] == 48
    assert report["gates"][BENCHMARK_GATE]["admitted"] is False
    assert "validation_screening_results_incomplete" in report["gates"][METHOD_GATE]["reasons"]


def test_screening_must_use_the_frozen_center_condition(tmp_path: Path) -> None:
    freeze, queue, results = _write_screening(tmp_path)
    job = queue["jobs"][0]
    result_path = results / f"{job['job_id']}.json"
    job["condition"]["time_budget_s"] = 600
    queue["queue_sha256"] = canonical_sha256(queue["jobs"])
    payload = json.loads(result_path.read_text())
    payload["queue_sha256"] = queue["queue_sha256"]
    write_json_atomic(result_path, payload)
    report = evaluate_validation_screening(queue, freeze, results)
    assert report["gates"][BENCHMARK_GATE]["admitted"] is False
    reasons = report["gates"][BENCHMARK_GATE]["reasons"]
    assert "validation_screening_structure_invalid" in reasons


def test_queue_is_bound_to_the_exact_freeze_quality_gates(tmp_path: Path) -> None:
    freeze, queue, results = _write_screening(tmp_path)
    freeze["quality_gates"]["minimum_validation_q1r1_n5_over_n2"] = 0.0
    with pytest.raises(ValueError, match="freeze hash mismatch"):
        evaluate_validation_screening(queue, freeze, results)


def test_unfrozen_registered_strong_baseline_cannot_enter_screening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    freeze, queue, results = _write_screening(tmp_path)
    monkeypatch.setattr(
        "md_qd_swarm.validation_admission.strong_baseline_ids",
        lambda: ("not-in-the-frozen-queue",),
    )
    report = evaluate_validation_screening(queue, freeze, results)
    assert report["metrics"]["strong_baseline_ids"] == []
    reasons = report["gates"][BENCHMARK_GATE]["reasons"]
    assert "no_native_strong_baseline_registered" in reasons


def test_four_of_thirty_two_is_valid_evidence_but_not_a_useful_method(tmp_path: Path) -> None:
    freeze, queue, results = _write_screening(tmp_path, q1r1_n5=4)
    report = evaluate_validation_screening(queue, freeze, results)
    assert report["screening"]["complete"] is True
    assert report["metrics"]["mean_n5_over_n2_by_comparator"]["Q1R1"] == 0.125
    assert report["gates"][METHOD_GATE]["admitted"] is False
    assert "q1r1_validation_recall_below_floor" in report["gates"][METHOD_GATE]["reasons"]


def test_planned_only_qd_descriptor_is_rejected(tmp_path: Path) -> None:
    freeze, queue, results = _write_screening(tmp_path, qd_source="test-fixture")
    report = evaluate_validation_screening(queue, freeze, results)
    assert report["provenance"]["qd_non_native_job_ids"]
    assert "qd_descriptor_not_native_applied_pose" in report["gates"][METHOD_GATE]["reasons"]


def test_primary_planning_prototypes_are_not_strong_native_baselines(tmp_path: Path) -> None:
    freeze, queue, results = _write_screening(tmp_path)
    report = evaluate_validation_screening(queue, freeze, results)
    assert report["metrics"]["strong_baseline_ids"] == []
    assert "no_native_strong_baseline_registered" in report["gates"][BENCHMARK_GATE]["reasons"]


def test_paired_rl_degradation_is_explicitly_rejected(tmp_path: Path) -> None:
    freeze, queue, results = _write_screening(
        tmp_path, q1r1_n5=18, q1r0_n5=24, q0r1_n5=12, q0r0_n5=20
    )
    report = evaluate_validation_screening(queue, freeze, results)
    reasons = report["gates"][METHOD_GATE]["reasons"]
    assert "rl_hurts_qd_arm" in reasons
    assert "rl_hurts_non_qd_arm" in reasons
