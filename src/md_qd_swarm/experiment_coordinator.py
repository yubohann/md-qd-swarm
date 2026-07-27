"""Execute an immutable queue without rerunning already valid native artifacts."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from .experiment_runtime import QueueState, canonical_sha256, write_json_atomic
from .native_artifacts import (
    METHOD_UPDATE_EVIDENCE_SCHEMA,
    native_artifact_semantic_identity,
    validate_native_artifact_references,
)

RESULT_SCHEMA = "md-qd-swarm.native-job-result"
REQUEST_SCHEMA = "md-qd-swarm.native-job-request"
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

_FUNNEL_LEVELS = ("N0", "N1", "N2", "N3", "N4", "N5")
_FUNNEL_LOSS_KEYS = tuple(
    f"{left}->{right}" for left, right in zip(_FUNNEL_LEVELS[:-1], _FUNNEL_LEVELS[1:], strict=True)
)
_SHA256_HEX_LENGTH = 64
_REQUIRED_FAILURE_FIELDS = frozenset(
    {
        "kind",
        "message",
        "backend_exit_code",
        "stdout_sha256",
        "stderr_sha256",
        "command_sha256",
        "occurred_at_utc",
    }
)

_SCENARIO_CONDITION_FIELDS = frozenset(
    {
        "target_count",
        "spatial_pattern",
        "vertical_profile",
        "occlusion",
        "cluster_count",
        "cluster_radius_m",
        "cluster_fraction",
        "min_target_separation_m",
        "minimum_obstacle_clearance_m",
        "max_structure_clearance_m",
        "minimum_local_occupancy",
    }
)
_RUNTIME_CHAIN_FIELDS = (
    "candidate_bundle_sha256",
    "action_proposal_sha256",
    "action_token_sha256",
    "applied_route_sha256",
    "perception_frame_bundle_sha256",
    "communication_trace_sha256",
    "metrics_sha256",
    "receipt_sha256",
)


def _bytes_sha256(payload: bytes) -> str:
    return sha256(payload).hexdigest()


def _command_sha256(command: Sequence[str]) -> str:
    encoded = (json.dumps(list(command), separators=(",", ":")) + "\n").encode()
    return _bytes_sha256(encoded)


def _validate_sha256(value: Any, field: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != _SHA256_HEX_LENGTH
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")


def _validate_failure_record(value: Any) -> None:
    if not isinstance(value, Mapping):
        raise ValueError("failure_record must be an object")
    missing = sorted(_REQUIRED_FAILURE_FIELDS - set(value))
    if missing:
        raise ValueError("failure_record lacks fields: " + ",".join(missing))
    for field in ("kind", "message"):
        if not isinstance(value[field], str) or not value[field].strip():
            raise ValueError(f"failure_record.{field} must be a non-empty string")
    exit_code = value["backend_exit_code"]
    if exit_code is not None and (
        not isinstance(exit_code, int) or isinstance(exit_code, bool)
    ):
        raise ValueError("failure_record.backend_exit_code must be an integer or null")
    for field in ("stdout_sha256", "stderr_sha256", "command_sha256"):
        _validate_sha256(value[field], f"failure_record.{field}")
    occurred_at = value["occurred_at_utc"]
    if not isinstance(occurred_at, str) or not occurred_at.endswith("Z"):
        raise ValueError("failure_record.occurred_at_utc must be an ISO-8601 UTC timestamp")
    try:
        datetime.fromisoformat(occurred_at.removesuffix("Z") + "+00:00")
    except ValueError as error:
        raise ValueError(
            "failure_record.occurred_at_utc must be an ISO-8601 UTC timestamp"
        ) from error


def _non_empty_id_set(value: Any, field: str, *, allow_empty: bool = True) -> set[str]:
    """Validate JSON-safe target IDs without treating a marker as evidence."""
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field} must be an array of target IDs")
    ids = list(value)
    if any(not isinstance(item, str) or not item.strip() for item in ids):
        raise ValueError(f"{field} contains an empty or non-string target ID")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{field} contains duplicate target IDs")
    if not allow_empty and not ids:
        raise ValueError(f"{field} must not be empty")
    return set(ids)


def _validate_n0_n5_evidence(value: Any) -> None:
    """Check the complete nested funnel and every adjacent loss set.

    Counts alone are deliberately insufficient: a result claiming ``4/32``
    must identify those four IDs and account for the 28 losses.  This validator
    accepts a low-recall *execution result* as valid evidence, but never turns
    it into a scientific pass.
    """
    if not isinstance(value, Mapping):
        raise ValueError("n0_n5_retained_and_loss_ids must be an object")
    counts = value.get("counts")
    retained = value.get("retained")
    loss_sets = value.get("loss_sets")
    if not isinstance(counts, Mapping) or not isinstance(retained, Mapping) or not isinstance(
        loss_sets, Mapping
    ):
        raise ValueError("N0-N5 evidence requires counts, retained, and loss_sets")
    if set(counts) != set(_FUNNEL_LEVELS):
        raise ValueError("N0-N5 counts must contain exactly N0 through N5")
    if set(retained) != set(_FUNNEL_LEVELS):
        raise ValueError("N0-N5 retained must contain exactly N0 through N5")
    if set(loss_sets) != set(_FUNNEL_LOSS_KEYS):
        raise ValueError("N0-N5 loss_sets must contain every adjacent transition")

    retained_sets: dict[str, set[str]] = {}
    for level in _FUNNEL_LEVELS:
        count = counts[level]
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError(f"N0-N5 count {level} must be a non-negative integer")
        retained_sets[level] = _non_empty_id_set(
            retained[level], f"retained.{level}", allow_empty=level != "N0"
        )
        if count != len(retained_sets[level]):
            raise ValueError(f"N0-N5 count {level} disagrees with retained IDs")

    for left, right in zip(_FUNNEL_LEVELS[:-1], _FUNNEL_LEVELS[1:], strict=True):
        if not retained_sets[right].issubset(retained_sets[left]):
            raise ValueError(f"retained.{right} is not nested in retained.{left}")
        expected_loss = retained_sets[left] - retained_sets[right]
        actual_loss = _non_empty_id_set(
            loss_sets[f"{left}->{right}"], f"loss_sets.{left}->{right}"
        )
        if actual_loss != expected_loss:
            raise ValueError(f"loss_sets.{left}->{right} disagrees with retained IDs")

    formal = value.get("formal_benchmark_admission")
    if not isinstance(formal, bool):
        raise ValueError("N0-N5 evidence must declare formal_benchmark_admission")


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


def derive_semantic_job_identity(
    *, freeze_sha256: str, job: Mapping[str, Any]
) -> dict[str, str]:
    """Derive pre-execution scientific identities from immutable job inputs.

    Runtime products such as an ActionToken or native frame do not exist when
    the queue is frozen.  They are therefore excluded here and linked by the
    result provenance chain instead of being guessed in advance.
    """
    _validate_sha256(freeze_sha256, "freeze_sha256")
    references = validate_native_artifact_references(
        job.get("execution_artifacts", ()),
        load_checkpoint=bool(job.get("load_checkpoint")),
    )
    identity = native_artifact_semantic_identity(
        references, freeze_sha256=freeze_sha256
    )
    checkpoint_lineage = job.get("checkpoint_lineage")
    if checkpoint_lineage is None:
        return identity
    if not isinstance(checkpoint_lineage, Mapping):
        raise ValueError("checkpoint_lineage must be an object")
    if job.get("checkpoint_source") != "pair-previous":
        raise ValueError("checkpoint_lineage is only valid for pair-previous jobs")
    predecessor_job_id = checkpoint_lineage.get("predecessor_job_id")
    if not isinstance(predecessor_job_id, str) or not predecessor_job_id:
        raise ValueError("checkpoint lineage predecessor job ID is invalid")
    predecessor_result_sha256 = checkpoint_lineage.get("predecessor_result_sha256")
    _validate_sha256(predecessor_result_sha256, "predecessor_result_sha256")
    base = dict(identity)
    base.pop("semantic_chain_sha256")
    base["checkpoint_lineage_sha256"] = canonical_sha256(dict(checkpoint_lineage))
    base["method_sha256"] = canonical_sha256(
        {
            "artifact_method_sha256": identity["method_sha256"],
            "checkpoint_lineage_sha256": base["checkpoint_lineage_sha256"],
        }
    )
    return {**base, "semantic_chain_sha256": canonical_sha256(base)}


def _validate_semantic_and_runtime_chain(
    evidence: Mapping[str, Any], expected_semantic: Mapping[str, str]
) -> None:
    declared = evidence.get("scenario_episode_method_hashes")
    if not isinstance(declared, Mapping) or dict(declared) != dict(expected_semantic):
        raise ValueError("scenario/episode/method semantic identity mismatch")

    native = evidence.get("native_action_receipt")
    if not isinstance(native, Mapping):
        raise ValueError("native_action_receipt must be an object")
    runtime_payloads = native.get("runtime_payloads")
    runtime_hashes = native.get("runtime_hashes")
    if not isinstance(runtime_payloads, Mapping) or not isinstance(runtime_hashes, Mapping):
        raise ValueError("native action evidence requires payloads and hashes")
    if set(runtime_payloads) != set(_RUNTIME_CHAIN_FIELDS) or set(runtime_hashes) != set(
        _RUNTIME_CHAIN_FIELDS
    ):
        raise ValueError("native runtime chain fields are incomplete")

    previous = expected_semantic["semantic_chain_sha256"]
    for field in _RUNTIME_CHAIN_FIELDS:
        payload = runtime_payloads[field]
        if not isinstance(payload, Mapping):
            raise ValueError(f"native runtime payload {field} must be an object")
        if payload.get("parent_sha256") != previous:
            raise ValueError(f"native runtime payload {field} breaks the parent chain")
        supplied = runtime_hashes[field]
        _validate_sha256(supplied, f"native_action_receipt.runtime_hashes.{field}")
        expected = canonical_sha256(payload)
        if supplied != expected:
            raise ValueError(f"native runtime payload {field} content hash mismatch")
        previous = supplied

    frame_evidence = evidence.get("camera_rgb_depth_semantic_timestamps")
    if not isinstance(frame_evidence, Mapping):
        raise ValueError("camera frame evidence must be an object")
    if (
        frame_evidence.get("frame_bundle_sha256")
        != runtime_hashes["perception_frame_bundle_sha256"]
    ):
        raise ValueError("camera frame evidence is not bound to the runtime chain")
    communication = evidence.get("communication_trace")
    if not isinstance(communication, Mapping) or (
        communication.get("trace_sha256")
        != runtime_hashes["communication_trace_sha256"]
    ):
        raise ValueError("communication evidence is not bound to the runtime chain")
    metrics = evidence.get("path_energy_collision_guard_return_timeout_metrics")
    if not isinstance(metrics, Mapping) or (
        metrics.get("metrics_sha256") != runtime_hashes["metrics_sha256"]
    ):
        raise ValueError("metric evidence is not bound to the runtime chain")


def build_native_job_request(
    *, freeze_sha256: str, queue_sha256: str, job: Mapping[str, Any]
) -> dict[str, Any]:
    """Build the canonical transport identity passed to a native backend."""
    job_id = job.get("job_id")
    if not isinstance(job_id, str) or not job_id:
        raise ValueError("native job request requires a non-empty job_id")
    semantic_identity = derive_semantic_job_identity(
        freeze_sha256=freeze_sha256,
        job=job,
    )
    base: dict[str, Any] = {
        "schema": REQUEST_SCHEMA,
        "freeze_sha256": freeze_sha256,
        "queue_sha256": queue_sha256,
        "job_id": job_id,
        "job_identity_sha256": canonical_sha256(job),
        "semantic_identity": semantic_identity,
        "job": dict(job),
    }
    return {**base, "request_sha256": canonical_sha256(base)}


def validate_native_job_request(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute a backend request instead of trusting its declared digests."""
    if payload.get("schema") != REQUEST_SCHEMA:
        raise ValueError("native job request schema mismatch")
    job = payload.get("job")
    if not isinstance(job, Mapping):
        raise ValueError("native job request lacks a job object")
    freeze_sha256 = payload.get("freeze_sha256")
    queue_sha256 = payload.get("queue_sha256")
    _validate_sha256(freeze_sha256, "freeze_sha256")
    _validate_sha256(queue_sha256, "queue_sha256")
    expected = build_native_job_request(
        freeze_sha256=str(freeze_sha256),
        queue_sha256=str(queue_sha256),
        job=job,
    )
    if dict(payload) != expected:
        raise ValueError("native job request content or digest mismatch")
    return expected


def validate_native_result(
    payload: Mapping[str, Any],
    *,
    freeze_sha256: str,
    queue_sha256: str,
    job: Mapping[str, Any],
) -> str:
    expected_request = build_native_job_request(
        freeze_sha256=freeze_sha256,
        queue_sha256=queue_sha256,
        job=job,
    )
    job_id = str(job["job_id"])
    if payload.get("schema") != RESULT_SCHEMA:
        raise ValueError("native result schema mismatch")
    if payload.get("queue_sha256") != queue_sha256:
        raise ValueError("native result belongs to another queue")
    if payload.get("freeze_sha256") != freeze_sha256:
        raise ValueError("native result belongs to another experiment freeze")
    if payload.get("job_id") != job_id:
        raise ValueError("native result belongs to another job")
    if payload.get("job_identity_sha256") != expected_request["job_identity_sha256"]:
        raise ValueError("native result job identity mismatch")
    if payload.get("request_sha256") != expected_request["request_sha256"]:
        raise ValueError("native result request identity mismatch")
    if payload.get("semantic_identity") != expected_request["semantic_identity"]:
        raise ValueError("native result semantic identity mismatch")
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
        _validate_n0_n5_evidence(evidence["n0_n5_retained_and_loss_ids"])
        _validate_semantic_and_runtime_chain(
            evidence,
            expected_request["semantic_identity"],
        )
        if job.get("online_update_after_receipt") is True:
            method_update = evidence.get("method_update")
            if not isinstance(method_update, Mapping) or (
                method_update.get("schema") != METHOD_UPDATE_EVIDENCE_SCHEMA
            ):
                raise ValueError(
                    "successful online-update job lacks structured method update evidence"
                )
    elif "failure_record" not in evidence:
        raise ValueError("failed native result lacks failure_record")
    else:
        _validate_failure_record(evidence["failure_record"])
    return str(status)


def _load_result(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("native result must be a JSON object")
    return payload


def _failure_artifact(
    artifact_dir: Path,
    *,
    freeze_sha256: str,
    queue_sha256: str,
    job: Mapping[str, Any],
    reason: str,
    message: str | None = None,
    backend_exit_code: int | None = None,
    stdout: bytes = b"",
    stderr: bytes = b"",
    command: Sequence[str] = (),
) -> Path:
    request = build_native_job_request(
        freeze_sha256=freeze_sha256,
        queue_sha256=queue_sha256,
        job=job,
    )
    job_id = str(job["job_id"])
    path = artifact_dir / "results" / f"{job_id}.coordinator-failure.json"
    write_json_atomic(
        path,
        {
            "schema": RESULT_SCHEMA,
            "freeze_sha256": freeze_sha256,
            "queue_sha256": queue_sha256,
            "job_id": job_id,
            "job_identity_sha256": request["job_identity_sha256"],
            "request_sha256": request["request_sha256"],
            "semantic_identity": request["semantic_identity"],
            "status": "failed",
            "evidence": {
                "failure_record": {
                    "kind": reason,
                    "message": message or reason,
                    "backend_exit_code": backend_exit_code,
                    "stdout_sha256": _bytes_sha256(stdout),
                    "stderr_sha256": _bytes_sha256(stderr),
                    "command_sha256": _command_sha256(command),
                    "occurred_at_utc": datetime.now(UTC)
                    .isoformat()
                    .replace("+00:00", "Z"),
                }
            },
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
    job_resolver: Callable[[Mapping[str, Any], Path], Mapping[str, Any]] | None = None,
) -> dict[str, int]:
    if not backend_command or any(not str(part) for part in backend_command):
        raise ValueError("backend command must contain non-empty arguments")
    if not isinstance(max_jobs, int) or isinstance(max_jobs, bool) or max_jobs < 1:
        raise ValueError("max_jobs must be a positive integer")
    if backend_protocol not in ("batch", "job"):
        raise ValueError("backend_protocol must be batch or job")
    state = QueueState(queue, state_path)
    root = Path(artifact_dir)

    # A missing coordinator completion must never be interpreted as permission
    # to re-run the same immutable job.  Preserve a valid result written just
    # before the interruption; otherwise make the interruption auditable.
    for job_id in state.interrupted_job_ids:
        job = state.by_id[job_id]
        execution_job = dict(job_resolver(job, root) if job_resolver is not None else job)
        if execution_job.get("job_id") != job_id:
            raise ValueError("native job resolver changed the logical job ID")
        result_path = root / "results" / f"{job_id}.json"
        if result_path.is_file():
            try:
                result_status = validate_native_result(
                    _load_result(result_path),
                    freeze_sha256=state.freeze_sha256,
                    queue_sha256=state.queue_sha256,
                    job=execution_job,
                )
            except (OSError, ValueError, json.JSONDecodeError) as error:
                failure = _failure_artifact(
                    root,
                    freeze_sha256=state.freeze_sha256,
                    queue_sha256=state.queue_sha256,
                    job=execution_job,
                    reason=f"interrupted_invalid_result:{type(error).__name__}:{error}",
                )
                state.finish(
                    job_id,
                    "failed",
                    reason="interrupted_invalid_result",
                    artifact_path=failure,
                )
            else:
                state.finish(
                    job_id,
                    result_status,
                    reason="recovered_valid_result_after_interruption",
                    artifact_path=result_path,
                )
            continue
        failure = _failure_artifact(
            root,
            freeze_sha256=state.freeze_sha256,
            queue_sha256=state.queue_sha256,
            job=execution_job,
            reason="interrupted_without_result",
            message="coordinator restarted while job was running and no native result exists",
        )
        state.finish(
            job_id,
            "failed",
            reason="interrupted_without_result",
            artifact_path=failure,
        )

    completed = 0
    ready: list[tuple[str, dict[str, Any], Path, Path]] = []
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
        execution_job = dict(job_resolver(job, root) if job_resolver is not None else job)
        if execution_job.get("job_id") != job_id:
            raise ValueError("native job resolver changed the logical job ID")
        request = build_native_job_request(
            freeze_sha256=state.freeze_sha256,
            queue_sha256=state.queue_sha256,
            job=execution_job,
        )
        write_json_atomic(request_path, request)

        if result_path.is_file():
            try:
                result_status = validate_native_result(
                    _load_result(result_path),
                    freeze_sha256=state.freeze_sha256,
                    queue_sha256=state.queue_sha256,
                    job=execution_job,
                )
            except (OSError, ValueError, json.JSONDecodeError) as error:
                failure = _failure_artifact(
                    root,
                    freeze_sha256=state.freeze_sha256,
                    queue_sha256=state.queue_sha256,
                    job=execution_job,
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
        ready.append((job_id, execution_job, request_path, result_path))
        completed += 1
        if backend_protocol == "job":
            _run_backend_batch(
                state,
                root,
                backend_command,
                ((job_id, execution_job, request_path, result_path),),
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
    ready: Sequence[tuple[str, Mapping[str, Any], Path, Path]],
    *,
    protocol: Literal["batch", "job"],
) -> None:
    if protocol == "batch":
        batch_id = f"batch-{ready[0][0]}-{len(ready)}"
        batch_path = root / "requests" / f"{batch_id}.json"
        batch_base = {
            "schema": "md-qd-swarm.native-job-batch",
            "freeze_sha256": state.freeze_sha256,
            "queue_sha256": state.queue_sha256,
            "jobs": [
                    {
                        "job_id": job_id,
                        "request_json": str(request_path),
                        "result_json": str(result_path),
                    }
                    for job_id, _job, request_path, result_path in ready
                ],
        }
        write_json_atomic(
            batch_path,
            {**batch_base, "batch_sha256": canonical_sha256(batch_base)},
        )
        command = [*(str(part) for part in backend_command), "--batch-json", str(batch_path)]
        log_stem = batch_id
    else:
        job_id, _job, request_path, result_path = ready[0]
        command = [
            *(str(part) for part in backend_command),
            "--job-json",
            str(request_path),
            "--result-json",
            str(result_path),
        ]
        log_stem = job_id
    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError as error:
        stdout = b""
        stderr = str(error).encode("utf-8", errors="replace")
        _write_bytes_atomic(root / "logs" / f"{log_stem}.stdout", stdout)
        _write_bytes_atomic(root / "logs" / f"{log_stem}.stderr", stderr)
        reason = f"backend_launch_error:{type(error).__name__}"
        for job_id, execution_job, _request_path, _result_path in ready:
            failure = _failure_artifact(
                root,
                freeze_sha256=state.freeze_sha256,
                queue_sha256=state.queue_sha256,
                job=execution_job,
                reason=reason,
                message=str(error),
                backend_exit_code=None,
                stdout=stdout,
                stderr=stderr,
                command=command,
            )
            state.finish(job_id, "failed", reason=reason, artifact_path=failure)
        return
    state.record_backend_launch(
        tuple(job_id for job_id, _job, _request_path, _result_path in ready),
        backend_pid=process.pid,
        backend_command_sha256=_command_sha256(command),
        started_at_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    )
    stdout, stderr = process.communicate()
    returncode = process.returncode
    _write_bytes_atomic(root / "logs" / f"{log_stem}.stdout", stdout)
    _write_bytes_atomic(root / "logs" / f"{log_stem}.stderr", stderr)
    for job_id, execution_job, _request_path, result_path in ready:
        if returncode != 0:
            reason = f"backend_exit_{returncode}"
            failure = _failure_artifact(
                root,
                freeze_sha256=state.freeze_sha256,
                queue_sha256=state.queue_sha256,
                job=execution_job,
                reason=reason,
                message=(
                    stderr.decode("utf-8", errors="replace").strip()
                    or f"backend exited with status {returncode}"
                ),
                backend_exit_code=returncode,
                stdout=stdout,
                stderr=stderr,
                command=command,
            )
            state.finish(job_id, "failed", reason=reason, artifact_path=failure)
            continue
        try:
            result = _load_result(result_path)
            result_status = validate_native_result(
                result,
                freeze_sha256=state.freeze_sha256,
                queue_sha256=state.queue_sha256,
                job=execution_job,
            )
        except (OSError, ValueError, json.JSONDecodeError) as error:
            reason = f"backend_exit_{returncode}:{type(error).__name__}:{error}"
            failure = _failure_artifact(
                root,
                freeze_sha256=state.freeze_sha256,
                queue_sha256=state.queue_sha256,
                job=execution_job,
                reason=reason,
                message=str(error),
                backend_exit_code=returncode,
                stdout=stdout,
                stderr=stderr,
                command=command,
            )
            state.finish(
                job_id,
                "failed",
                reason=reason,
                artifact_path=failure,
            )
        else:
            state.finish(
                job_id,
                result_status,
                reason="backend_result_valid",
                artifact_path=result_path,
            )
