"""Project-owned persistent native job protocol.

The protocol is intentionally useful before the full Isaac executor is
admitted: request, batch, reset, failure, and result semantics can be tested
without manufacturing a successful native episode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import traceback
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

from .experiment_coordinator import (
    RESULT_SCHEMA,
    canonical_sha256,
    validate_native_job_request,
    validate_native_result,
)
from .experiment_runtime import write_json_atomic
from .native_artifacts import validate_native_artifact_files

BATCH_SCHEMA = "md-qd-swarm.native-job-batch"


class NativeSession(Protocol):
    """A single persistent Isaac application serving multiple reset jobs."""

    def reset(
        self,
        request: Mapping[str, Any],
        artifacts: Mapping[str, Path],
    ) -> Mapping[str, Any]: ...

    def execute(
        self,
        request: Mapping[str, Any],
        artifacts: Mapping[str, Path],
    ) -> Mapping[str, Any]: ...

    def close(self) -> None: ...


class NativeExecutionUnavailable(RuntimeError):
    """Raised when the protocol is present but native execution is not admitted."""

    def __init__(
        self,
        message: str,
        *,
        execution_evidence: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        evidence = {} if execution_evidence is None else dict(execution_evidence)
        try:
            json.dumps(evidence, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError("native execution evidence must be finite JSON data") from error
        self.execution_evidence = evidence


class UnavailableNativeSession:
    """Fail-closed diagnostic session; it can never emit a success result."""

    def reset(
        self,
        request: Mapping[str, Any],
        artifacts: Mapping[str, Path],
    ) -> Mapping[str, Any]:
        return {
            "job_id": request["job_id"],
            "verified_artifact_kinds": sorted(artifacts),
            "reset_verified": False,
            "formal": False,
        }

    def execute(
        self,
        request: Mapping[str, Any],
        artifacts: Mapping[str, Path],
    ) -> Mapping[str, Any]:
        raise NativeExecutionUnavailable(
            "project Isaac executor has not supplied a reset-verified native episode"
        )

    def close(self) -> None:
        return None


def _bytes_sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _command_sha256(command: Sequence[str]) -> str:
    encoded = (json.dumps(list(command), separators=(",", ":")) + "\n").encode()
    return _bytes_sha256(encoded)


def _failure_result(
    request: Mapping[str, Any],
    *,
    kind: str,
    message: str,
    command: Sequence[str] = (),
    reset_evidence: Mapping[str, Any] | None = None,
    execution_evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    evidence: dict[str, Any] = {
        "failure_record": {
            "kind": kind,
            "message": message,
            "backend_exit_code": None,
            "stdout_sha256": _bytes_sha256(b""),
            "stderr_sha256": _bytes_sha256(message.encode("utf-8")),
            "command_sha256": _command_sha256(command),
            "occurred_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        }
    }
    if reset_evidence is not None:
        evidence["reset_evidence"] = dict(reset_evidence)
    if execution_evidence is not None:
        evidence["execution_evidence"] = dict(execution_evidence)
    return {
        "schema": RESULT_SCHEMA,
        "freeze_sha256": request["freeze_sha256"],
        "queue_sha256": request["queue_sha256"],
        "job_id": request["job_id"],
        "job_identity_sha256": request["job_identity_sha256"],
        "request_sha256": request["request_sha256"],
        "semantic_identity": request["semantic_identity"],
        "status": "failed",
        "evidence": evidence,
    }


def validate_native_batch(payload: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    if payload.get("schema") != BATCH_SCHEMA:
        raise ValueError("native batch schema mismatch")
    supplied = payload.get("batch_sha256")
    base = dict(payload)
    base.pop("batch_sha256", None)
    if supplied != canonical_sha256(base):
        raise ValueError("native batch content hash mismatch")
    jobs = payload.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("native batch requires at least one job")
    rows: list[dict[str, Any]] = []
    seen_job_ids: set[str] = set()
    seen_results: set[str] = set()
    for index, row in enumerate(jobs):
        if not isinstance(row, Mapping):
            raise ValueError(f"native batch job {index} must be an object")
        job_id = row.get("job_id")
        request_json = row.get("request_json")
        result_json = row.get("result_json")
        identity_values = (job_id, request_json, result_json)
        if not all(isinstance(value, str) and value for value in identity_values):
            raise ValueError(f"native batch job {index} has invalid paths or ID")
        if job_id in seen_job_ids or result_json in seen_results:
            raise ValueError("native batch job IDs and result paths must be unique")
        seen_job_ids.add(str(job_id))
        seen_results.add(str(result_json))
        rows.append(dict(row))
    return tuple(rows)


def _load_request(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("native request must be a JSON object")
    return validate_native_job_request(payload)


def execute_protocol_job(
    *,
    request_path: str | Path,
    result_path: str | Path,
    session: NativeSession,
    expected_job_id: str | None = None,
    expected_freeze_sha256: str | None = None,
    expected_queue_sha256: str | None = None,
    command: Sequence[str] = (),
) -> str:
    """Execute one protocol job and always persist a terminal artifact."""
    request = _load_request(request_path)
    if expected_job_id is not None and request["job_id"] != expected_job_id:
        raise ValueError("batch row and request job IDs differ")
    if (
        expected_freeze_sha256 is not None
        and request["freeze_sha256"] != expected_freeze_sha256
    ):
        raise ValueError("batch and request freeze hashes differ")
    if (
        expected_queue_sha256 is not None
        and request["queue_sha256"] != expected_queue_sha256
    ):
        raise ValueError("batch and request queue hashes differ")
    reset_evidence: Mapping[str, Any] | None = None
    try:
        verified_artifacts = MappingProxyType(
            validate_native_artifact_files(request, request_path=request_path)
        )
        reset_evidence = session.reset(request, verified_artifacts)
        if not isinstance(reset_evidence, Mapping):
            raise ValueError("native reset evidence must be an object")
        result = dict(session.execute(request, verified_artifacts))
        if result.get("status") == "succeeded":
            if reset_evidence.get("reset_verified") is not True:
                raise ValueError("native success requires reset_verified evidence")
            result["reset_evidence"] = dict(reset_evidence)
        status = validate_native_result(
            result,
            freeze_sha256=str(request["freeze_sha256"]),
            queue_sha256=str(request["queue_sha256"]),
            job=request["job"],
        )
    except Exception as error:
        execution_evidence = getattr(error, "execution_evidence", None)
        result = _failure_result(
            request,
            kind=f"native_session_error:{type(error).__name__}",
            message=str(error) or traceback.format_exc(limit=5),
            command=command,
            reset_evidence=reset_evidence,
            execution_evidence=(
                execution_evidence if isinstance(execution_evidence, Mapping) else None
            ),
        )
        status = "failed"
    write_json_atomic(result_path, result)
    return status


def execute_batch(
    batch: Mapping[str, Any], *, session: NativeSession, command: Sequence[str] = ()
) -> dict[str, int]:
    rows = validate_native_batch(batch)
    counts = {"succeeded": 0, "failed": 0}
    try:
        for row in rows:
            status = execute_protocol_job(
                request_path=row["request_json"],
                result_path=row["result_json"],
                expected_job_id=str(row["job_id"]),
                expected_freeze_sha256=str(batch["freeze_sha256"]),
                expected_queue_sha256=str(batch["queue_sha256"]),
                session=session,
                command=command,
            )
            counts[status] += 1
    finally:
        session.close()
    return counts


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--batch-json", type=Path)
    group.add_argument("--job-json", type=Path)
    parser.add_argument("--result-json", type=Path)
    parser.add_argument(
        "--executor",
        choices=("isaac", "unavailable"),
        default="isaac",
    )
    return parser


def _create_session(executor: str) -> NativeSession:
    if executor == "unavailable":
        return UnavailableNativeSession()
    try:
        from .native_isaac_session import ProjectIsaacSession
    except ImportError as error:
        raise NativeExecutionUnavailable(
            "project native Isaac session cannot be imported"
        ) from error
    return ProjectIsaacSession()


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    session = _create_session(args.executor)
    command = tuple(sys.argv if argv is None else ("md-qd-swarm-native-backend", *argv))
    if args.batch_json is not None:
        payload = json.loads(args.batch_json.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("native batch must be a JSON object")
        counts = execute_batch(payload, session=session, command=command)
    else:
        if args.result_json is None:
            raise ValueError("--result-json is required with --job-json")
        try:
            status = execute_protocol_job(
                request_path=args.job_json,
                result_path=args.result_json,
                session=session,
                command=command,
            )
            counts = {"succeeded": int(status == "succeeded"), "failed": int(status == "failed")}
        finally:
            session.close()
    print(json.dumps(counts, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
