from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from md_qd_swarm.experiment_coordinator import (
    REQUIRED_SUCCESS_EVIDENCE,
    build_native_job_request,
    derive_semantic_job_identity,
    load_admissions,
    run_ready_jobs,
)
from md_qd_swarm.experiment_runtime import canonical_sha256, write_json_atomic
from tests.native_artifact_support import attach_execution_artifacts


def _queue() -> dict:
    jobs = [
        attach_execution_artifacts({
            "job_id": "job-a",
            "split": "train",
            "scenario_seed": 2001,
            "physics_seed": 200101,
            "condition": {
                "target_count": 32,
                "spatial_pattern": "mixed",
                "vertical_profile": "balanced-3d",
                "occlusion": "medium",
                "cluster_count": 4,
                "cluster_radius_m": 4.0,
                "cluster_fraction": 0.5,
                "min_target_separation_m": 1.75,
                "minimum_obstacle_clearance_m": 0.75,
                "max_structure_clearance_m": 6.0,
                "minimum_local_occupancy": 0.08,
                "fleet_size": 4,
                "recognition_range_m": 10,
                "camera_pitch_deg": 15,
                "camera_horizontal_fov_deg": 60,
                "camera_vertical_fov_deg": 45,
                "time_budget_s": 300,
                "communication": "delayed",
                "confirmation_frames": 3,
                "visibility_profile": "haze",
                "minimum_rgb_contrast": 0.10,
            },
            "method_id": "contextual-online-qd-rl",
            "factor_arm": "Q1R1",
            "episode_index": 1,
            "load_checkpoint": False,
            "checkpoint_source": "fresh",
            "online_update_after_receipt": False,
            "depends_on_job_ids": [],
            "admission_requirements": ["n0:a", "n1:a", "n2:a"],
        })
    ]
    return {
        "schema": "md-qd-swarm.experiment-queue",
        "freeze_sha256": "f" * 64,
        "queue_sha256": canonical_sha256(jobs),
        "jobs": jobs,
    }


def _successful_result(queue: dict, job_id: str = "job-a") -> dict:
    retained = {
        "N0": ["target-0", "target-1"],
        "N1": ["target-0", "target-1"],
        "N2": ["target-0", "target-1"],
        "N3": ["target-0", "target-1"],
        "N4": ["target-0", "target-1"],
        "N5": ["target-0"],
    }
    loss_sets = {
        "N0->N1": [],
        "N1->N2": [],
        "N2->N3": [],
        "N3->N4": [],
        "N4->N5": ["target-1"],
    }
    evidence = {key: {"present": True} for key in REQUIRED_SUCCESS_EVIDENCE}
    evidence["n0_n5_retained_and_loss_ids"] = {
        "counts": {level: len(ids) for level, ids in retained.items()},
        "retained": retained,
        "loss_sets": loss_sets,
        "formal_benchmark_admission": False,
    }
    job = next(row for row in queue["jobs"] if row["job_id"] == job_id)
    request = build_native_job_request(
        freeze_sha256=queue["freeze_sha256"],
        queue_sha256=queue["queue_sha256"],
        job=job,
    )
    previous = request["semantic_identity"]["semantic_chain_sha256"]
    payloads = {}
    hashes = {}
    runtime_fields = (
        "candidate_bundle_sha256",
        "action_proposal_sha256",
        "action_token_sha256",
        "applied_route_sha256",
        "perception_frame_bundle_sha256",
        "communication_trace_sha256",
        "metrics_sha256",
        "receipt_sha256",
    )
    for field in runtime_fields:
        payload = {"kind": field, "parent_sha256": previous}
        digest = canonical_sha256(payload)
        payloads[field] = payload
        hashes[field] = digest
        previous = digest
    evidence["scenario_episode_method_hashes"] = request["semantic_identity"]
    evidence["native_action_receipt"] = {
        "runtime_payloads": payloads,
        "runtime_hashes": hashes,
    }
    evidence["camera_rgb_depth_semantic_timestamps"] = {
        "frame_bundle_sha256": hashes["perception_frame_bundle_sha256"]
    }
    evidence["communication_trace"] = {
        "trace_sha256": hashes["communication_trace_sha256"]
    }
    evidence["path_energy_collision_guard_return_timeout_metrics"] = {
        "metrics_sha256": hashes["metrics_sha256"]
    }
    return {
        "schema": "md-qd-swarm.native-job-result",
        "freeze_sha256": queue["freeze_sha256"],
        "queue_sha256": queue["queue_sha256"],
        "job_id": job_id,
        "job_identity_sha256": request["job_identity_sha256"],
        "request_sha256": request["request_sha256"],
        "semantic_identity": request["semantic_identity"],
        "status": "succeeded",
        "evidence": evidence,
    }


def test_existing_valid_success_is_adopted_without_invoking_backend(tmp_path: Path) -> None:
    queue = _queue()
    result = tmp_path / "artifacts" / "results" / "job-a.json"
    write_json_atomic(result, _successful_result(queue))
    summary = run_ready_jobs(
        queue,
        state_path=tmp_path / "state.json",
        admissions={"n0:a": True, "n1:a": True, "n2:a": True},
        artifact_dir=tmp_path / "artifacts",
        backend_command=[str(tmp_path / "backend-that-must-not-run")],
        max_jobs=1,
    )
    assert summary["succeeded"] == 1
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert state["jobs"]["job-a"]["attempts"] == 0
    assert state["jobs"]["job-a"]["reason"] == "adopted_existing_valid_result"


def test_missing_admission_leaves_job_pending(tmp_path: Path) -> None:
    summary = run_ready_jobs(
        _queue(),
        state_path=tmp_path / "state.json",
        admissions={"n0:a": True},
        artifact_dir=tmp_path / "artifacts",
        backend_command=[sys.executable, "missing-backend.py"],
        max_jobs=1,
    )
    assert summary["pending"] == 1
    assert not (tmp_path / "artifacts").exists()


def test_interrupted_job_without_result_becomes_auditable_failure(
    tmp_path: Path, monkeypatch
) -> None:
    queue = _queue()
    state_path = tmp_path / "state.json"
    # Simulate a coordinator/process loss after start and before result write.
    from md_qd_swarm.experiment_runtime import QueueState

    state = QueueState(queue, state_path)
    state.start("job-a", {"n0:a": True, "n1:a": True, "n2:a": True})

    def backend_must_not_run(*_args, **_kwargs):
        raise AssertionError("an interrupted immutable job must not be retried")

    monkeypatch.setattr(subprocess, "Popen", backend_must_not_run)
    summary = run_ready_jobs(
        queue,
        state_path=state_path,
        admissions={"n0:a": True, "n1:a": True, "n2:a": True},
        artifact_dir=tmp_path / "artifacts",
        backend_command=["native-backend"],
        max_jobs=1,
    )
    assert summary["failed"] == 1
    payload = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    row = payload["jobs"]["job-a"]
    assert row["reason"] == "interrupted_without_result"
    receipt = json.loads(Path(row["artifact_path"]).read_text(encoding="utf-8"))
    assert receipt["status"] == "failed"
    assert receipt["evidence"]["failure_record"]["kind"] == "interrupted_without_result"


def test_admissions_loader_rejects_non_boolean_values(tmp_path: Path) -> None:
    path = tmp_path / "admissions.json"
    write_json_atomic(
        path,
        {"schema": "md-qd-swarm.admissions", "admissions": {"n0:a": "yes"}},
    )
    try:
        load_admissions(path)
    except ValueError as error:
        assert "booleans" in str(error)
    else:  # pragma: no cover
        raise AssertionError("non-boolean admission was accepted")


def test_empty_success_evidence_is_not_adopted(tmp_path: Path) -> None:
    queue = _queue()
    result = tmp_path / "artifacts" / "results" / "job-a.json"
    payload = _successful_result(queue)
    payload["evidence"]["native_action_receipt"] = {}
    write_json_atomic(result, payload)
    summary = run_ready_jobs(
        queue,
        state_path=tmp_path / "state.json",
        admissions={"n0:a": True, "n1:a": True, "n2:a": True},
        artifact_dir=tmp_path / "artifacts",
        backend_command=[str(tmp_path / "backend-that-must-not-run")],
        max_jobs=1,
    )
    assert summary["failed"] == 1
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert state["jobs"]["job-a"]["reason"] == "invalid_existing_result"


def test_online_update_success_requires_structured_update_evidence(tmp_path: Path) -> None:
    queue = _queue()
    queue["jobs"][0]["online_update_after_receipt"] = True
    queue["queue_sha256"] = canonical_sha256(queue["jobs"])
    result = tmp_path / "artifacts" / "results" / "job-a.json"
    write_json_atomic(result, _successful_result(queue))
    summary = run_ready_jobs(
        queue,
        state_path=tmp_path / "state.json",
        admissions={"n0:a": True, "n1:a": True, "n2:a": True},
        artifact_dir=tmp_path / "artifacts",
        backend_command=[str(tmp_path / "backend-that-must-not-run")],
        max_jobs=1,
    )
    assert summary["failed"] == 1
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert state["jobs"]["job-a"]["reason"] == "invalid_existing_result"


def test_batch_protocol_invokes_backend_once_for_all_ready_jobs(
    tmp_path: Path, monkeypatch
) -> None:
    queue = _queue()
    second = dict(queue["jobs"][0], job_id="job-b")
    queue["jobs"].append(second)
    queue["queue_sha256"] = canonical_sha256(queue["jobs"])
    calls: list[list[str]] = []

    class FakeProcess:
        pid = 40123
        returncode = 0

        def __init__(self, command: list[str]) -> None:
            self.command = command

        def communicate(self) -> tuple[bytes, bytes]:
            batch_path = Path(self.command[-1])
            batch = json.loads(batch_path.read_text(encoding="utf-8"))
            for row in batch["jobs"]:
                payload = _successful_result(queue, row["job_id"])
                write_json_atomic(row["result_json"], payload)
            return b"ok", b""

    def fake_popen(command, **_kwargs):
        calls.append(command)
        return FakeProcess(command)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    summary = run_ready_jobs(
        queue,
        state_path=tmp_path / "state.json",
        admissions={"n0:a": True, "n1:a": True, "n2:a": True},
        artifact_dir=tmp_path / "artifacts",
        backend_command=["native-backend"],
        max_jobs=2,
    )
    assert summary["succeeded"] == 2
    assert len(calls) == 1
    assert "--batch-json" in calls[0]
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert state["jobs"]["job-a"]["backend_process"]["pid"] == 40123


def test_nonzero_backend_exit_forces_failure_even_with_valid_result(
    tmp_path: Path, monkeypatch
) -> None:
    queue = _queue()

    class FakeProcess:
        pid = 40124
        returncode = 7

        def __init__(self, command: list[str]) -> None:
            self.command = command

        def communicate(self) -> tuple[bytes, bytes]:
            batch = json.loads(Path(self.command[-1]).read_text(encoding="utf-8"))
            row = batch["jobs"][0]
            write_json_atomic(row["result_json"], _successful_result(queue))
            return b"partial", b"fatal backend error"

    def fake_popen(command, **_kwargs):
        return FakeProcess(command)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    root = tmp_path / "artifacts"
    summary = run_ready_jobs(
        queue,
        state_path=tmp_path / "state.json",
        admissions={"n0:a": True, "n1:a": True, "n2:a": True},
        artifact_dir=root,
        backend_command=["native-backend"],
        max_jobs=1,
    )
    assert summary["failed"] == 1
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert state["jobs"]["job-a"]["reason"].startswith("backend_exit_7")
    failure_path = Path(state["jobs"]["job-a"]["artifact_path"])
    failure = json.loads(failure_path.read_text(encoding="utf-8"))
    record = failure["evidence"]["failure_record"]
    assert record["backend_exit_code"] == 7
    assert record["stderr_sha256"] == hashlib.sha256(b"fatal backend error").hexdigest()


def test_missing_backend_records_auditable_failure(tmp_path: Path, monkeypatch) -> None:
    def missing_backend(_command, **_kwargs):
        raise FileNotFoundError("native-backend-does-not-exist")

    monkeypatch.setattr(subprocess, "Popen", missing_backend)
    root = tmp_path / "artifacts"
    summary = run_ready_jobs(
        _queue(),
        state_path=tmp_path / "state.json",
        admissions={"n0:a": True, "n1:a": True, "n2:a": True},
        artifact_dir=root,
        backend_command=["native-backend-does-not-exist"],
        max_jobs=1,
    )
    assert summary["failed"] == 1
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    row = state["jobs"]["job-a"]
    assert row["status"] == "failed"
    assert row["reason"].startswith("backend_launch_error:FileNotFoundError")
    failure = json.loads(Path(row["artifact_path"]).read_text(encoding="utf-8"))
    assert failure["evidence"]["failure_record"]["backend_exit_code"] is None


def test_empty_failure_record_is_rejected(tmp_path: Path) -> None:
    queue = _queue()
    result = tmp_path / "artifacts" / "results" / "job-a.json"
    request = build_native_job_request(
        freeze_sha256=queue["freeze_sha256"],
        queue_sha256=queue["queue_sha256"],
        job=queue["jobs"][0],
    )
    write_json_atomic(
        result,
        {
            "schema": "md-qd-swarm.native-job-result",
            "freeze_sha256": queue["freeze_sha256"],
            "queue_sha256": queue["queue_sha256"],
            "job_id": "job-a",
            "job_identity_sha256": request["job_identity_sha256"],
            "request_sha256": request["request_sha256"],
            "semantic_identity": request["semantic_identity"],
            "status": "failed",
            "evidence": {"failure_record": {}},
        },
    )
    summary = run_ready_jobs(
        queue,
        state_path=tmp_path / "state.json",
        admissions={"n0:a": True, "n1:a": True, "n2:a": True},
        artifact_dir=tmp_path / "artifacts",
        backend_command=[str(tmp_path / "must-not-run")],
        max_jobs=1,
    )
    assert summary["failed"] == 1
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert state["jobs"]["job-a"]["reason"] == "invalid_existing_result"


def test_result_cannot_rebind_same_job_id_to_changed_job_payload(tmp_path: Path) -> None:
    queue = _queue()
    payload = _successful_result(queue)
    payload["job_identity_sha256"] = "0" * 64
    result = tmp_path / "artifacts" / "results" / "job-a.json"
    write_json_atomic(result, payload)

    summary = run_ready_jobs(
        queue,
        state_path=tmp_path / "state.json",
        admissions={"n0:a": True, "n1:a": True, "n2:a": True},
        artifact_dir=tmp_path / "artifacts",
        backend_command=[str(tmp_path / "must-not-run")],
        max_jobs=1,
    )
    assert summary["failed"] == 1
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert state["jobs"]["job-a"]["reason"] == "invalid_existing_result"


def test_semantic_identity_is_derived_from_scientific_inputs() -> None:
    queue = _queue()
    job = queue["jobs"][0]
    identity = derive_semantic_job_identity(
        freeze_sha256=queue["freeze_sha256"], job=job
    )
    changed = json.loads(json.dumps(job))
    changed["condition"]["visibility_profile"] = "smoke"
    changed = attach_execution_artifacts(changed)
    changed_identity = derive_semantic_job_identity(
        freeze_sha256=queue["freeze_sha256"], job=changed
    )
    assert identity["scenario_sha256"] == changed_identity["scenario_sha256"]
    assert identity["episode_sha256"] != changed_identity["episode_sha256"]
    assert identity["method_sha256"] != changed_identity["method_sha256"]


def test_result_rejects_semantic_and_runtime_chain_tampering(tmp_path: Path) -> None:
    mutations = (
        lambda payload: payload["semantic_identity"].__setitem__(
            "scenario_sha256", "0" * 64
        ),
        lambda payload: payload["evidence"]["scenario_episode_method_hashes"].__setitem__(
            "episode_sha256", "0" * 64
        ),
        lambda payload: payload["evidence"]["native_action_receipt"][
            "runtime_payloads"
        ]["action_token_sha256"].__setitem__("parent_sha256", "0" * 64),
        lambda payload: payload["evidence"]["native_action_receipt"][
            "runtime_hashes"
        ].__setitem__("action_token_sha256", "0" * 64),
        lambda payload: payload["evidence"]["native_action_receipt"][
            "runtime_payloads"
        ]["receipt_sha256"].__setitem__("parent_sha256", "0" * 64),
        lambda payload: payload["evidence"][
            "camera_rgb_depth_semantic_timestamps"
        ].__setitem__("frame_bundle_sha256", "0" * 64),
        lambda payload: payload["evidence"]["communication_trace"].__setitem__(
            "trace_sha256", "0" * 64
        ),
        lambda payload: payload["evidence"][
            "path_energy_collision_guard_return_timeout_metrics"
        ].__setitem__("metrics_sha256", "0" * 64),
    )
    for index, mutate in enumerate(mutations):
        root = tmp_path / str(index)
        queue = _queue()
        result = root / "artifacts" / "results" / "job-a.json"
        payload = _successful_result(queue)
        mutate(payload)
        write_json_atomic(result, payload)
        summary = run_ready_jobs(
            queue,
            state_path=root / "state.json",
            admissions={"n0:a": True, "n1:a": True, "n2:a": True},
            artifact_dir=root / "artifacts",
            backend_command=[str(root / "must-not-run")],
            max_jobs=1,
        )
        assert summary["failed"] == 1
