#!/usr/bin/env python3
"""Audit the CF2X USD closure after coordinator-equivalent artifact staging."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from md_qd_swarm.experiment_coordinator import build_native_job_request
from md_qd_swarm.experiment_runtime import canonical_sha256, write_json_atomic
from md_qd_swarm.native_artifacts import (
    NativeArtifactAssignmentResolver,
    validate_native_artifact_files,
)

_SCHEMA = "md-qd-swarm.native-cf2x-staging-audit.v1"
_DEPENDENCY = Path("configuration") / "cf2x_robot_schema.usd"


def _object(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is not readable JSON") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage_and_audit(
    *,
    queue: Mapping[str, Any],
    assignment: Mapping[str, Any],
    artifact_dir: Path,
    job_id: str,
) -> dict[str, Any]:
    jobs = queue.get("jobs")
    if not isinstance(jobs, list):
        raise ValueError("queue has no jobs array")
    matches = [job for job in jobs if isinstance(job, Mapping) and job.get("job_id") == job_id]
    if len(matches) != 1:
        raise ValueError("job_id must resolve exactly once in the queue")
    freeze_sha256 = queue.get("freeze_sha256")
    queue_sha256 = queue.get("queue_sha256")
    if not isinstance(freeze_sha256, str) or not isinstance(queue_sha256, str):
        raise ValueError("queue identity is malformed")
    resolver = NativeArtifactAssignmentResolver(
        assignment,
        freeze_sha256=freeze_sha256,
        queue_sha256=queue_sha256,
    )
    staged_job = resolver(dict(matches[0]), artifact_dir)
    request = build_native_job_request(
        freeze_sha256=freeze_sha256,
        queue_sha256=queue_sha256,
        job=staged_job,
    )
    request_path = artifact_dir / "requests" / f"{job_id}.json"
    if request_path.exists():
        raise FileExistsError(f"refusing to overwrite staged request: {request_path}")
    write_json_atomic(request_path, request)
    resolved = validate_native_artifact_files(request, request_path=request_path)
    robot = resolved.get("robot_asset")
    if robot is None:
        raise ValueError("staged request lacks robot_asset")
    dependency = robot.parent / _DEPENDENCY
    if not dependency.is_file():
        raise FileNotFoundError("staged CF2X schema sublayer is missing")
    reference = next(
        row for row in staged_job["execution_artifacts"] if row["artifact_kind"] == "robot_asset"
    )
    dependencies = reference.get("dependency_sha256")
    expected = dependencies.get(_DEPENDENCY.as_posix()) if isinstance(dependencies, dict) else None
    actual = _sha256(dependency)
    if not isinstance(expected, str) or actual != expected:
        raise ValueError("staged CF2X schema sublayer digest mismatch")
    base = {
        "schema": _SCHEMA,
        "formal": False,
        "benchmark_admission": "not-admitted",
        "job_id": job_id,
        "freeze_sha256": freeze_sha256,
        "queue_sha256": queue_sha256,
        "request_sha256": request["request_sha256"],
        "robot_asset_path": str(robot.resolve()),
        "robot_asset_sha256": _sha256(robot),
        "dependency_relative_path": _DEPENDENCY.as_posix(),
        "dependency_path": str(dependency.resolve()),
        "dependency_sha256": actual,
        "artifact_assignment_sha256": staged_job["artifact_assignment_sha256"],
        "validated_artifact_kinds": sorted(resolved),
        "closure_staged": True,
    }
    return {**base, "audit_sha256": canonical_sha256(base)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--assignment", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"refusing to overwrite existing evidence: {output}")
    result = stage_and_audit(
        queue=_object(args.queue.resolve(), "queue"),
        assignment=_object(args.assignment.resolve(), "assignment"),
        artifact_dir=args.artifact_dir.resolve(),
        job_id=args.job_id,
    )
    write_json_atomic(output, result)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
