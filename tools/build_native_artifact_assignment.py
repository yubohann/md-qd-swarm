#!/usr/bin/env python3
"""Build a queue-bound native artifact assignment from explicit local sources."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from md_qd_swarm.experiment_runtime import canonical_sha256, write_json_atomic
from md_qd_swarm.native_artifacts import (
    ARTIFACT_ASSIGNMENT_SCHEMA,
    OPTIONAL_NATIVE_ARTIFACT_KINDS,
    REQUIRED_NATIVE_ARTIFACT_KINDS,
    NativeArtifactAssignmentResolver,
)

SOURCE_SCHEMA = "md-qd-swarm.native-artifact-sources"


def _load_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def build_assignment(
    queue: Mapping[str, Any],
    sources: Mapping[str, Any],
    *,
    source_manifest_path: Path,
) -> dict[str, Any]:
    if queue.get("schema") != "md-qd-swarm.experiment-queue":
        raise ValueError("experiment queue schema mismatch")
    jobs = queue.get("jobs")
    if not isinstance(jobs, list) or queue.get("queue_sha256") != canonical_sha256(jobs):
        raise ValueError("experiment queue jobs or digest are invalid")
    if sources.get("schema") != SOURCE_SCHEMA:
        raise ValueError("native artifact source manifest schema mismatch")
    if sources.get("freeze_sha256") != queue.get("freeze_sha256"):
        raise ValueError("artifact sources belong to another freeze")
    if sources.get("queue_sha256") != queue.get("queue_sha256"):
        raise ValueError("artifact sources belong to another queue")
    source_jobs = sources.get("jobs")
    by_id = {str(job["job_id"]): job for job in jobs}
    if not isinstance(source_jobs, Mapping) or set(source_jobs) != set(by_id):
        raise ValueError("artifact source job set differs from the logical queue")

    output_jobs: dict[str, list[dict[str, Any]]] = {}
    for job_id, job in by_id.items():
        rows = source_jobs[job_id]
        if not isinstance(rows, list) or any(not isinstance(row, Mapping) for row in rows):
            raise ValueError(f"artifact sources for {job_id} must be an array of objects")
        output_rows: list[dict[str, Any]] = []
        kinds: list[str] = []
        for row in rows:
            kind = row.get("artifact_kind")
            if kind not in REQUIRED_NATIVE_ARTIFACT_KINDS | OPTIONAL_NATIVE_ARTIFACT_KINDS:
                raise ValueError(f"unsupported artifact kind for {job_id}: {kind}")
            raw_source = row.get("source_path")
            if not isinstance(raw_source, str) or not raw_source:
                raise ValueError(f"artifact source path is invalid for {job_id}:{kind}")
            source = Path(raw_source)
            if not source.is_absolute():
                source = (source_manifest_path.parent / source).resolve()
            else:
                source = source.resolve()
            if not source.is_file():
                raise FileNotFoundError(f"artifact source is missing for {job_id}:{kind}")
            payload = source.read_bytes()
            reference = {
                key: value for key, value in row.items() if key != "source_path"
            }
            reference["sha256"] = hashlib.sha256(payload).hexdigest()
            reference["source_path"] = str(source)
            output_rows.append(reference)
            kinds.append(str(kind))
        if len(kinds) != len(set(kinds)):
            raise ValueError(f"artifact source kinds are duplicated for {job_id}")
        missing = REQUIRED_NATIVE_ARTIFACT_KINDS - set(kinds)
        if missing:
            raise ValueError(
                f"artifact sources for {job_id} lack: " + ",".join(sorted(missing))
            )
        has_checkpoint = "checkpoint" in kinds
        pair_previous = job.get("checkpoint_source") == "pair-previous"
        if pair_previous and has_checkpoint:
            raise ValueError("pair-previous checkpoint must be resolved from predecessor evidence")
        if bool(job.get("load_checkpoint")) and not pair_previous and not has_checkpoint:
            raise ValueError(f"fixed checkpoint source is missing for {job_id}")
        if not bool(job.get("load_checkpoint")) and has_checkpoint:
            raise ValueError(f"non-loading job unexpectedly assigns a checkpoint: {job_id}")
        output_jobs[job_id] = output_rows

    base = {
        "schema": ARTIFACT_ASSIGNMENT_SCHEMA,
        "freeze_sha256": queue["freeze_sha256"],
        "queue_sha256": queue["queue_sha256"],
        "jobs": output_jobs,
    }
    assignment = {**base, "assignment_sha256": canonical_sha256(base)}
    NativeArtifactAssignmentResolver(
        assignment,
        freeze_sha256=str(queue["freeze_sha256"]),
        queue_sha256=str(queue["queue_sha256"]),
    )
    return assignment


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("queue", type=Path)
    parser.add_argument("sources", type=Path)
    parser.add_argument("output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    assignment = build_assignment(
        _load_object(args.queue),
        _load_object(args.sources),
        source_manifest_path=args.sources.resolve(),
    )
    write_json_atomic(args.output, assignment)
    print(
        json.dumps(
            {
                "assignment_sha256": assignment["assignment_sha256"],
                "job_count": len(assignment["jobs"]),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
