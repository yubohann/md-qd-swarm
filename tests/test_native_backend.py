from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

from md_qd_swarm.experiment_coordinator import build_native_job_request, run_ready_jobs
from md_qd_swarm.experiment_runtime import canonical_sha256, write_json_atomic
from md_qd_swarm.native_artifacts import (
    NATIVE_N1_ADMISSION_SCHEMA,
    REQUIRED_NATIVE_ARTIFACT_KINDS,
    native_input_directory,
)
from md_qd_swarm.native_backend import (
    NativeExecutionUnavailable,
    UnavailableNativeSession,
    execute_batch,
    execute_protocol_job,
    validate_native_batch,
)
from md_qd_swarm.native_isaac_session import ProjectIsaacSession
from tests.native_artifact_support import (
    attach_execution_artifacts,
    materialize_execution_artifacts,
)


def _job(job_id: str) -> dict:
    return attach_execution_artifacts({
        "job_id": job_id,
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
        "online_update_after_receipt": True,
        "depends_on_job_ids": [],
        "admission_requirements": ["n0:a", "n1:a", "n2:a"],
    })


def _request(job: dict) -> dict:
    return build_native_job_request(
        freeze_sha256="f" * 64,
        queue_sha256="e" * 64,
        job=job,
    )


def _batch(rows: list[dict]) -> dict:
    base = {
        "schema": "md-qd-swarm.native-job-batch",
        "freeze_sha256": "f" * 64,
        "queue_sha256": "e" * 64,
        "jobs": rows,
    }
    return {**base, "batch_sha256": canonical_sha256(base)}


def _rewrite_json_artifact(
    request_path: Path,
    job: dict,
    kind: str,
    payload: dict,
) -> None:
    reference = next(
        row for row in job["execution_artifacts"] if row["artifact_kind"] == kind
    )
    path = native_input_directory(request_path, job["job_id"]) / reference["public_filename"]
    write_json_atomic(path, payload)
    reference["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()


class _RecordingUnavailableSession(UnavailableNativeSession):
    def __init__(self) -> None:
        self.reset_job_ids: list[str] = []
        self.artifact_kinds: list[tuple[str, ...]] = []
        self.artifact_paths: list[dict[str, Path]] = []
        self.closed = 0

    def reset(self, request, artifacts):
        self.reset_job_ids.append(str(request["job_id"]))
        self.artifact_kinds.append(tuple(sorted(artifacts)))
        self.artifact_paths.append(dict(artifacts))
        return super().reset(request, artifacts)

    def close(self) -> None:
        self.closed += 1


class _UnverifiedSuccessSession(UnavailableNativeSession):
    def execute(self, request, artifacts):
        return {"status": "succeeded", "job_id": request["job_id"]}


class _StaticResetRuntime:
    def __init__(self) -> None:
        self.reset_paths: dict[str, Path] = {}
        self.closed = 0

    def reset(self, request, artifacts):
        self.reset_paths = dict(artifacts)
        return {
            "job_id": request["job_id"],
            "static_reset_verified": True,
            "reset_verified": False,
            "formal": False,
        }

    def execute(self, request, artifacts):
        raise NativeExecutionUnavailable("dynamic native execution is not admitted")

    def close(self):
        self.closed += 1


class _DynamicDiagnosticSession(UnavailableNativeSession):
    def execute(self, request, artifacts):
        raise NativeExecutionUnavailable(
            "action-token execution is not admitted",
            execution_evidence={
                "formal": False,
                "control_step_count": 120,
                "maximum_displacement_m": 0.42,
                "private_target_information_used": False,
            },
        )


def test_batch_protocol_reuses_one_session_and_writes_every_failure(tmp_path: Path) -> None:
    rows = []
    for index in range(2):
        job_id = f"job-{index}"
        request_path = tmp_path / "requests" / f"{job_id}.json"
        result_path = tmp_path / "results" / f"{job_id}.json"
        write_json_atomic(request_path, _request(_job(job_id)))
        materialize_execution_artifacts(request_path, _job(job_id))
        rows.append(
            {
                "job_id": job_id,
                "request_json": str(request_path),
                "result_json": str(result_path),
            }
        )
    session = _RecordingUnavailableSession()
    assert execute_batch(_batch(rows), session=session) == {"succeeded": 0, "failed": 2}
    assert session.reset_job_ids == ["job-0", "job-1"]
    assert session.artifact_kinds == [
        tuple(sorted(REQUIRED_NATIVE_ARTIFACT_KINDS)),
        tuple(sorted(REQUIRED_NATIVE_ARTIFACT_KINDS)),
    ]
    assert all(
        path.is_absolute() and path.is_file()
        for paths in session.artifact_paths
        for path in paths.values()
    )
    assert session.closed == 1
    for row in rows:
        result = json.loads(Path(row["result_json"]).read_text(encoding="utf-8"))
        assert result["status"] == "failed"
        assert result["semantic_identity"] == _request(_job(row["job_id"]))[
            "semantic_identity"
        ]
        assert result["evidence"]["failure_record"]["kind"].startswith(
            "native_session_error"
        )


def test_backend_refuses_success_without_verified_reset(tmp_path: Path) -> None:
    job = _job("job-a")
    request_path = tmp_path / "request.json"
    result_path = tmp_path / "result.json"
    write_json_atomic(request_path, _request(job))
    materialize_execution_artifacts(request_path, job)
    status = execute_protocol_job(
        request_path=request_path,
        result_path=result_path,
        session=_UnverifiedSuccessSession(),
    )
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert status == "failed"
    assert result["status"] == "failed"
    assert "reset_verified" in result["evidence"]["failure_record"]["message"]


def test_failed_dynamic_diagnostic_preserves_execution_evidence(tmp_path: Path) -> None:
    job = _job("job-a")
    request_path = tmp_path / "request.json"
    result_path = tmp_path / "result.json"
    write_json_atomic(request_path, _request(job))
    materialize_execution_artifacts(request_path, job)

    status = execute_protocol_job(
        request_path=request_path,
        result_path=result_path,
        session=_DynamicDiagnosticSession(),
    )

    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert status == "failed"
    assert result["evidence"]["execution_evidence"] == {
        "formal": False,
        "control_step_count": 120,
        "maximum_displacement_m": 0.42,
        "private_target_information_used": False,
    }


def test_native_execution_evidence_rejects_nonfinite_or_nonjson_values() -> None:
    with pytest.raises(ValueError, match="finite JSON"):
        NativeExecutionUnavailable(
            "bad evidence",
            execution_evidence={"value": float("nan")},
        )
    with pytest.raises(ValueError, match="finite JSON"):
        NativeExecutionUnavailable(
            "bad evidence",
            execution_evidence={"value": object()},
        )


def test_batch_and_request_tampering_fail_before_session_execution(tmp_path: Path) -> None:
    job = _job("job-a")
    request_path = tmp_path / "request.json"
    result_path = tmp_path / "result.json"
    request = _request(job)
    write_json_atomic(request_path, request)
    materialize_execution_artifacts(request_path, job)
    row = {
        "job_id": "job-a",
        "request_json": str(request_path),
        "result_json": str(result_path),
    }
    batch = _batch([row])
    batch["jobs"][0]["job_id"] = "other"
    with pytest.raises(ValueError, match="content hash"):
        validate_native_batch(batch)

    request["job"]["physics_seed"] = 9
    write_json_atomic(request_path, request)
    with pytest.raises(ValueError, match="content or digest"):
        execute_protocol_job(
            request_path=request_path,
            result_path=result_path,
            session=UnavailableNativeSession(),
        )
    assert not result_path.exists()


def test_native_artifact_replacement_fails_before_reset(tmp_path: Path) -> None:
    job = _job("job-a")
    request_path = tmp_path / "requests" / "job-a.json"
    result_path = tmp_path / "results" / "job-a.json"
    write_json_atomic(request_path, _request(job))
    materialize_execution_artifacts(request_path, job)
    target = tmp_path / "inputs" / "job-a" / "private_target_manifest.json"
    target.write_bytes(target.read_bytes() + b"replacement")
    session = _RecordingUnavailableSession()
    status = execute_protocol_job(
        request_path=request_path,
        result_path=result_path,
        session=session,
    )
    assert status == "failed"
    assert session.reset_job_ids == []
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert "private_target_manifest" in result["evidence"]["failure_record"]["message"]


def test_robot_asset_replacement_fails_before_reset(tmp_path: Path) -> None:
    job = _job("job-a")
    request_path = tmp_path / "requests" / "job-a.json"
    result_path = tmp_path / "results" / "job-a.json"
    write_json_atomic(request_path, _request(job))
    materialize_execution_artifacts(request_path, job)
    robot = native_input_directory(request_path, job["job_id"]) / "robot_asset.usd"
    robot.write_bytes(robot.read_bytes() + b"replacement")
    session = _RecordingUnavailableSession()

    assert execute_protocol_job(
        request_path=request_path,
        result_path=result_path,
        session=session,
    ) == "failed"
    assert session.reset_job_ids == []
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert "robot_asset" in result["evidence"]["failure_record"]["message"]


def test_marker_only_n1_admission_fails_before_reset(tmp_path: Path) -> None:
    job = _job("job-a")
    request_path = tmp_path / "requests" / "job-a.json"
    result_path = tmp_path / "results" / "job-a.json"
    materialize_execution_artifacts(request_path, job)
    _rewrite_json_artifact(
        request_path,
        job,
        "n1_admission",
        {"schema": NATIVE_N1_ADMISSION_SCHEMA},
    )
    write_json_atomic(request_path, _request(job))
    session = _RecordingUnavailableSession()

    assert execute_protocol_job(
        request_path=request_path,
        result_path=result_path,
        session=session,
    ) == "failed"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert session.reset_job_ids == []
    assert "admission_sha256" in result["evidence"]["failure_record"]["message"]


def test_nonformal_n1_cannot_satisfy_logical_job_admission(tmp_path: Path) -> None:
    job = _job("job-a")
    request_path = tmp_path / "requests" / "job-a.json"
    result_path = tmp_path / "results" / "job-a.json"
    materialize_execution_artifacts(request_path, job)
    reference = next(
        row for row in job["execution_artifacts"] if row["artifact_kind"] == "n1_admission"
    )
    path = native_input_directory(request_path, job["job_id"]) / reference["public_filename"]
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.pop("admission_sha256")
    payload["formal"] = False
    payload["admitted"] = False
    payload["admission_sha256"] = canonical_sha256(payload)
    _rewrite_json_artifact(request_path, job, "n1_admission", payload)
    write_json_atomic(request_path, _request(job))
    session = _RecordingUnavailableSession()

    assert execute_protocol_job(
        request_path=request_path,
        result_path=result_path,
        session=session,
    ) == "failed"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert session.reset_job_ids == []
    assert "logical job requirement" in result["evidence"]["failure_record"]["message"]


def test_method_factor_arm_substitution_fails_before_reset(tmp_path: Path) -> None:
    job = _job("job-a")
    request_path = tmp_path / "requests" / "job-a.json"
    result_path = tmp_path / "results" / "job-a.json"
    materialize_execution_artifacts(request_path, job)
    reference = next(
        row for row in job["execution_artifacts"] if row["artifact_kind"] == "method_spec"
    )
    path = native_input_directory(request_path, job["job_id"]) / reference["public_filename"]
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["method"]["factor_arm"] = "Q0R0"
    payload.pop("artifact_sha256")
    payload["artifact_sha256"] = canonical_sha256(payload)
    _rewrite_json_artifact(request_path, job, "method_spec", payload)
    write_json_atomic(request_path, _request(job))
    session = _RecordingUnavailableSession()

    assert execute_protocol_job(
        request_path=request_path,
        result_path=result_path,
        session=session,
    ) == "failed"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert session.reset_job_ids == []
    assert "factor_arm" in result["evidence"]["failure_record"]["message"]


def test_project_session_receives_verified_paths_and_preserves_failed_reset_evidence(
    tmp_path: Path,
) -> None:
    job = _job("job-a")
    request_path = tmp_path / "requests" / "job-a.json"
    result_path = tmp_path / "results" / "job-a.json"
    request = _request(job)
    write_json_atomic(request_path, request)
    materialize_execution_artifacts(request_path, job)
    runtime = _StaticResetRuntime()
    session = ProjectIsaacSession(runtime=runtime)

    status = execute_protocol_job(
        request_path=request_path,
        result_path=result_path,
        session=session,
    )

    assert status == "failed"
    assert set(runtime.reset_paths) == REQUIRED_NATIVE_ARTIFACT_KINDS
    assert all(path.is_absolute() for path in runtime.reset_paths.values())
    result = json.loads(result_path.read_text(encoding="utf-8"))
    reset = result["evidence"]["reset_evidence"]
    assert reset["static_reset_verified"] is True
    assert reset["reset_verified"] is False
    assert reset["verified_artifact_sha256"] == {
        row["artifact_kind"]: row["sha256"]
        for row in sorted(job["execution_artifacts"], key=lambda item: item["artifact_kind"])
    }
    serialized_request = request_path.read_text(encoding="utf-8")
    assert str(tmp_path.resolve()) not in serialized_request
    session.close()
    assert runtime.closed == 1


def test_legacy_scalar_job_is_not_native_executable() -> None:
    job = _job("job-a")
    job.pop("execution_artifacts")
    with pytest.raises(ValueError, match="lacks execution artifacts"):
        build_native_job_request(
            freeze_sha256="f" * 64,
            queue_sha256="e" * 64,
            job=job,
        )


def test_policy_abi_and_candidate_config_change_native_method_identity() -> None:
    original = _job("job-a")
    baseline = _request(original)["semantic_identity"]
    for kind in ("policy_abi", "candidate_config"):
        changed = json.loads(json.dumps(original))
        row = next(item for item in changed["execution_artifacts"] if item["artifact_kind"] == kind)
        row["sha256"] = "9" * 64
        identity = _request(changed)["semantic_identity"]
        assert identity["scenario_sha256"] == baseline["scenario_sha256"]
        assert identity["episode_sha256"] == baseline["episode_sha256"]
        assert identity["method_sha256"] != baseline["method_sha256"]


def test_robot_asset_changes_native_episode_identity() -> None:
    original = _job("job-a")
    baseline = _request(original)["semantic_identity"]
    changed = json.loads(json.dumps(original))
    row = next(
        item
        for item in changed["execution_artifacts"]
        if item["artifact_kind"] == "robot_asset"
    )
    row["sha256"] = "9" * 64

    identity = _request(changed)["semantic_identity"]

    assert identity["scenario_sha256"] == baseline["scenario_sha256"]
    assert identity["episode_public_sha256"] == baseline["episode_public_sha256"]
    assert identity["episode_sha256"] != baseline["episode_sha256"]
    assert identity["semantic_chain_sha256"] != baseline["semantic_chain_sha256"]


def test_project_backend_cli_closes_a_real_coordinator_vertical_slice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _job("job-a")
    jobs = [job]
    queue = {
        "schema": "md-qd-swarm.experiment-queue",
        "freeze_sha256": "f" * 64,
        "queue_sha256": canonical_sha256(jobs),
        "jobs": jobs,
    }
    root = Path(__file__).resolve().parents[1]
    old_pythonpath = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv(
        "PYTHONPATH",
        str(root / "src") + (os.pathsep + old_pythonpath if old_pythonpath else ""),
    )
    request_path = tmp_path / "artifacts" / "requests" / "job-a.json"
    materialize_execution_artifacts(request_path, job)
    summary = run_ready_jobs(
        queue,
        state_path=tmp_path / "state.json",
        admissions={"n0:a": True, "n1:a": True, "n2:a": True},
        artifact_dir=tmp_path / "artifacts",
        backend_command=[
            sys.executable,
            "-m",
            "md_qd_swarm.native_backend",
            "--executor",
            "unavailable",
        ],
        max_jobs=1,
    )
    assert summary["failed"] == 1
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    result = json.loads(
        Path(state["jobs"]["job-a"]["artifact_path"]).read_text(encoding="utf-8")
    )
    assert result["evidence"]["failure_record"]["kind"].startswith(
        "native_session_error"
    )
