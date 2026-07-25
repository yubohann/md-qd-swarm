"""Execute an immutable queue without rerunning already valid native artifacts."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from .experiment_runtime import QueueState, write_json_atomic

RESULT_SCHEMA = "md-qd-swarm.native-job-result"
REQUIRED_SUCCESS_EVIDENCE = frozenset(
    {
        "scenario_episode_method_hashes",
        "n0_n5_retained_and_loss_ids",
        "native_action_receipt",
        "camera_rgb_depth_semantic_timestamps",
        "communication_trace",
        "path_energy_collision_guard_return_timeout_metrics",
        "failure_record",
    }
)


def _write_bytes_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def load_admissions(path: str | Path) -> dict[str, bool]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") != "md-qd-swarm.admissions":
        raise ValueError("admission file schema mismatch")
    values = payload.get("admissions")
    if not isinstance(values, dict) or any(
        not isinstance(key, str) or not isinstance(value, bool)
        for key, value in values.items()
    ):
        raise ValueError("admissions must map string identities to booleans")
    return dict(values)


def validate_native_result(
    payload: Mapping[str, Any], *, queue_sha256: str, job_id: str
) -> str:
    if payload.get("schema") != RESULT_SCHEMA:
        raise ValueError("native result schema mismatch")
    if payload.get("queue_sha256") != queue_sha256:
        raise ValueError("native result belongs to another queue")
    if payload.get("job_id") != job_id:
        raise ValueError("native result belongs to another job")
    status = payload.get("status")
    if status not in ("succeeded", "failed"):
        raise ValueError("native result status must be succeeded or failed")
    evidence = payload.get("evidence")
    if not isinstance(evidence, Mapping):
        raise ValueError("native result evidence must be an object")
    if status == "succeeded":
        missing = sorted(REQUIRED_SUCCESS_EVIDENCE - set(evidence))
        if missing:
            raise ValueError("successful native result lacks evidence: " + ",".join(missing))
        empty = sorted(
            field
            for field in REQUIRED_SUCCESS_EVIDENCE
            if evidence[field] is None or evidence[field] in ({}, [], "")
        )
        if empty:
            raise ValueError("successful native result has empty evidence: " + ",".join(empty))
    elif "failure_record" not in evidence:
        raise ValueError("failed native result lacks failure_record")
    return str(status)


def _load_result(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("native result must be a JSON object")
    return payload


def _failure_artifact(
    artifact_dir: Path,
    *,
    queue_sha256: str,
    job_id: str,
    reason: str,
) -> Path:
    path = artifact_dir / "results" / f"{job_id}.coordinator-failure.json"
    write_json_atomic(
        path,
        {
            "schema": RESULT_SCHEMA,
            "queue_sha256": queue_sha256,
            "job_id": job_id,
            "status": "failed",
            "evidence": {"failure_record": {"kind": reason}},
        },
    )
    return path


def run_ready_jobs(
    queue: Mapping[str, Any],
    *,
    state_path: str | Path,
    admissions: Mapping[str, bool],
    artifact_dir: str | Path,
    backend_command: Sequence[str],
    max_jobs: int,
    backend_protocol: Literal["batch", "job"] = "batch",
) -> dict[str, int]:
    if not backend_command or any(not str(part) for part in backend_command):
        raise ValueError("backend command must contain non-empty arguments")
    if not isinstance(max_jobs, int) or isinstance(max_jobs, bool) or max_jobs < 1:
        raise ValueError("max_jobs must be a positive integer")
    if backend_protocol not in ("batch", "job"):
        raise ValueError("backend_protocol must be batch or job")
    state = QueueState(queue, state_path)
    root = Path(artifact_dir)
    completed = 0
    ready: list[tuple[str, Path, Path]] = []
    for job in state.jobs:
        if completed >= max_jobs:
            break
        job_id = str(job["job_id"])
        decision = state.decide(job_id, admissions)
        if decision.status != "running":
            if decision.status in ("skipped", "blocked"):
                state.start(job_id, admissions)
            continue

        request_path = root / "requests" / f"{job_id}.json"
        result_path = root / "results" / f"{job_id}.json"
        write_json_atomic(
            request_path,
            {
                "schema": "md-qd-swarm.native-job-request",
                "queue_sha256": state.queue_sha256,
                "job": job,
            },
        )

        if result_path.is_file():
            try:
                result_status = validate_native_result(
                    _load_result(result_path),
                    queue_sha256=state.queue_sha256,
                    job_id=job_id,
                )
            except (OSError, ValueError, json.JSONDecodeError) as error:
                failure = _failure_artifact(
                    root,
                    queue_sha256=state.queue_sha256,
                    job_id=job_id,
                    reason=f"invalid_existing_result:{type(error).__name__}:{error}",
                )
                state.finish(
                    job_id,
                    "failed",
                    reason="invalid_existing_result",
                    artifact_path=failure,
                )
            else:
                state.finish(
                    job_id,
                    result_status,
                    reason="adopted_existing_valid_result",
                    artifact_path=result_path,
                )
            completed += 1
            continue

        state.start(job_id, admissions)
        ready.append((job_id, request_path, result_path))
        completed += 1
        if backend_protocol == "job":
            _run_backend_batch(
                state,
                root,
                backend_command,
                ((job_id, request_path, result_path),),
                protocol="job",
            )
            ready.clear()
    if ready:
        _run_backend_batch(
            state,
            root,
            backend_command,
            tuple(ready),
            protocol="batch",
        )
    return state.summary()


def _run_backend_batch(
    state: QueueState,
    root: Path,
    backend_command: Sequence[str],
    ready: Sequence[tuple[str, Path, Path]],
    *,
    protocol: Literal["batch", "job"],
) -> None:
    if protocol == "batch":
        batch_id = f"batch-{ready[0][0]}-{len(ready)}"
        batch_path = root / "requests" / f"{batch_id}.json"
        write_json_atomic(
            batch_path,
            {
                "schema": "md-qd-swarm.native-job-batch",
                "queue_sha256": state.queue_sha256,
                "jobs": [
                    {
                        "job_id": job_id,
                        "request_json": str(request_path),
                        "result_json": str(result_path),
                    }
                    for job_id, request_path, result_path in ready
                ],
            },
        )
        command = [*(str(part) for part in backend_command), "--batch-json", str(batch_path)]
        log_stem = batch_id
    else:
        job_id, request_path, result_path = ready[0]
        command = [
            *(str(part) for part in backend_command),
            "--job-json",
            str(request_path),
            "--result-json",
            str(result_path),
        ]
        log_stem = job_id
    process = subprocess.run(command, check=False, capture_output=True)
    _write_bytes_atomic(root / "logs" / f"{log_stem}.stdout", process.stdout)
    _write_bytes_atomic(root / "logs" / f"{log_stem}.stderr", process.stderr)
    for job_id, _request_path, result_path in ready:
        try:
            result = _load_result(result_path)
            result_status = validate_native_result(
                result,
                queue_sha256=state.queue_sha256,
                job_id=job_id,
            )
        except (OSError, ValueError, json.JSONDecodeError) as error:
            reason = f"backend_exit_{process.returncode}:{type(error).__name__}:{error}"
            failure = _failure_artifact(
                root,
                queue_sha256=state.queue_sha256,
                job_id=job_id,
                reason=reason,
            )
            state.finish(
                job_id,
                "failed",
                reason=reason,
                artifact_path=failure,
            )
        else:
            reason = "backend_result_valid"
            if process.returncode != 0:
                reason = f"valid_result_adopted_despite_backend_exit_{process.returncode}"
            state.finish(job_id, result_status, reason=reason, artifact_path=result_path)
