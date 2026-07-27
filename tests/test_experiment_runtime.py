from __future__ import annotations

import json
from pathlib import Path

import pytest

from md_qd_swarm.experiment_runtime import (
    QueueState,
    ResultQualityGate,
    canonical_sha256,
    write_json_atomic,
)


def _queue() -> dict:
    jobs = [
        {
            "job_id": "episode-1",
            "split": "train",
            "depends_on_job_ids": [],
            "admission_requirements": ["n0:a", "n1:a", "n2:a"],
        },
        {
            "job_id": "episode-2",
            "split": "train",
            "depends_on_job_ids": ["episode-1"],
            "admission_requirements": ["n0:a", "n1:a", "n2:a"],
        },
    ]
    return {
        "schema": "md-qd-swarm.experiment-queue",
        "freeze_sha256": "f" * 64,
        "queue_sha256": canonical_sha256(jobs),
        "jobs": jobs,
    }


def test_queue_state_requires_admission_and_pair_order(tmp_path: Path) -> None:
    state = QueueState(_queue(), tmp_path / "state.json")
    admissions = {"n0:a": True, "n1:a": True, "n2:a": True}
    assert state.decide("episode-2", admissions).status == "pending"
    assert state.start("episode-1", admissions).status == "running"
    artifact = tmp_path / "episode-1.json"
    write_json_atomic(artifact, {"status": "succeeded"})
    state.finish("episode-1", "succeeded", reason="ok", artifact_path=artifact)
    assert state.start("episode-2", admissions).status == "running"


def test_unadmitted_job_is_skipped_without_backend_execution(tmp_path: Path) -> None:
    state = QueueState(_queue(), tmp_path / "state.json")
    decision = state.start("episode-1", {"n0:a": True, "n1:a": False, "n2:a": True})
    assert decision.status == "skipped"
    assert "n1:a" in decision.reason
    assert state.summary()["skipped"] == 1


def test_missing_admission_waits_instead_of_permanently_skipping(tmp_path: Path) -> None:
    state = QueueState(_queue(), tmp_path / "state.json")
    decision = state.start("episode-1", {"n0:a": True})
    assert decision.status == "pending"
    assert decision.reason.startswith("waiting_for_admission:")
    assert state.status("episode-1") == "pending"


def test_non_boolean_admission_fails_closed(tmp_path: Path) -> None:
    state = QueueState(_queue(), tmp_path / "state.json")
    with pytest.raises(ValueError, match="booleans"):
        state.decide("episode-1", {"n0:a": True, "n1:a": "yes", "n2:a": True})


def test_interrupted_running_job_is_not_silently_retried(tmp_path: Path) -> None:
    state_path = tmp_path / "state.json"
    state = QueueState(_queue(), state_path)
    admissions = {"n0:a": True, "n1:a": True, "n2:a": True}
    state.start("episode-1", admissions)
    resumed = QueueState(_queue(), state_path)
    assert resumed.status("episode-1") == "running"
    assert resumed.interrupted_job_ids == ("episode-1",)
    assert resumed.decide("episode-1", admissions).reason == "interrupted_without_terminal_receipt"
    resumed.finish("episode-1", "failed", reason="native_backend_error")
    with pytest.raises(ValueError, match="immutable"):
        resumed.finish("episode-1", "succeeded", reason="rewritten")
    with pytest.raises(ValueError, match="immutable"):
        resumed.finish("episode-1", "failed", reason="same_status_rewritten")


def test_queue_hash_and_job_set_tampering_fail_closed(tmp_path: Path) -> None:
    queue = _queue()
    queue["jobs"][0]["split"] = "test"
    with pytest.raises(ValueError, match="queue hash"):
        QueueState(queue, tmp_path / "state.json")


def test_queue_state_is_transitively_bound_to_freeze(tmp_path: Path) -> None:
    queue = _queue()
    state_path = tmp_path / "state.json"
    QueueState(queue, state_path).save()

    changed_freeze = _queue()
    changed_freeze["freeze_sha256"] = "e" * 64
    with pytest.raises(ValueError, match="immutable queue"):
        QueueState(changed_freeze, state_path)

    missing_freeze = _queue()
    del missing_freeze["freeze_sha256"]
    with pytest.raises(ValueError, match="freeze hash"):
        QueueState(missing_freeze, tmp_path / "other-state.json")

    queue = _queue()
    state = QueueState(queue, tmp_path / "state.json")
    state.save()
    payload = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    del payload["jobs"]["episode-2"]
    write_json_atomic(tmp_path / "state.json", payload)
    with pytest.raises(ValueError, match="job set"):
        QueueState(queue, tmp_path / "state.json")


def test_quality_gate_rejects_four_of_thirty_two_and_requires_validation_gain() -> None:
    gate = ResultQualityGate()
    reasons = gate.benchmark_reasons(n0=32, n1=30, n2=26, best_baseline_n5=4)
    assert "strong_baseline_recall_below_floor" in reasons
    assert not gate.benchmark_reasons(n0=32, n1=30, n2=26, best_baseline_n5=14)
    saturated = gate.benchmark_reasons(n0=32, n1=30, n2=26, best_baseline_n5=17)
    assert "strong_baseline_recall_above_ceiling" in saturated
    method_reasons = gate.method_reasons(
        q1r1_n5_over_n2=0.60,
        best_baseline_n5_over_n2=0.61,
        best_ablation_n5_over_n2=0.58,
    )
    assert "q1r1_does_not_beat_best_baseline" in method_reasons
    assert not gate.method_reasons(
        q1r1_n5_over_n2=0.70,
        best_baseline_n5_over_n2=0.60,
        best_ablation_n5_over_n2=0.65,
    )


def test_quality_gate_rejects_empty_strong_baseline_band() -> None:
    with pytest.raises(ValueError, match="usefulness band"):
        ResultQualityGate(
            minimum_strong_baseline_n5_over_n2=0.60,
            maximum_strong_baseline_n5_over_n2=0.60,
        )


def test_rl_admission_reasons_disable_only_when_paired_arm_degrades() -> None:
    gate = ResultQualityGate()
    assert gate.rl_admission_reasons(
        q1r1_n5_over_n2=0.70,
        q1r0_n5_over_n2=0.60,
        q0r1_n5_over_n2=0.61,
        q0r0_n5_over_n2=0.60,
    ) == ()
    assert gate.rl_admission_reasons(
        q1r1_n5_over_n2=0.50,
        q1r0_n5_over_n2=0.60,
        q0r1_n5_over_n2=0.40,
        q0r0_n5_over_n2=0.60,
    ) == ("rl_hurts_qd_arm", "rl_hurts_non_qd_arm")


def test_benchmark_ratio_gate_matches_count_gate_without_quantization() -> None:
    gate = ResultQualityGate()
    assert gate.benchmark_ratio_reasons(
        n1_over_n0=0.8,
        n2_over_n1=0.7,
        best_baseline_n5_over_n2=0.5,
    ) == gate.benchmark_reasons(n0=100, n1=80, n2=56, best_baseline_n5=28)


def test_quality_gate_is_loaded_from_machine_readable_freeze() -> None:
    root = Path(__file__).resolve().parents[1]
    freeze = json.loads(
        (root / "examples" / "five_day_experiment_freeze.json").read_text(encoding="utf-8")
    )
    gate = ResultQualityGate.from_freeze(freeze)
    assert gate.minimum_n1_over_n0 == 0.75
    assert gate.maximum_strong_baseline_n5_over_n2 == 0.60
    assert gate.minimum_validation_advantage == 0.02
