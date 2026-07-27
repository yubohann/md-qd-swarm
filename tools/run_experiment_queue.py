"""Run ready jobs from the frozen queue through a project-native backend."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from md_qd_swarm.experiment_coordinator import load_admissions, run_ready_jobs
from md_qd_swarm.native_artifacts import NativeArtifactAssignmentResolver


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("queue", type=Path)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--admissions", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--artifact-assignment", type=Path, required=True)
    parser.add_argument("--max-jobs", type=int, default=1)
    parser.add_argument(
        "--backend-protocol",
        choices=("batch", "job"),
        default="batch",
        help="batch is required for formal runs; job is for one-off smoke debugging",
    )
    parser.add_argument(
        "backend_command",
        nargs=argparse.REMAINDER,
        help="backend executable and arguments after --",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    backend = list(args.backend_command)
    if backend and backend[0] == "--":
        backend.pop(0)
    if not backend:
        raise ValueError("a backend command is required after --")
    queue = json.loads(args.queue.read_text(encoding="utf-8"))
    if not isinstance(queue, dict):
        raise ValueError("experiment queue must be a JSON object")
    assignment = json.loads(args.artifact_assignment.read_text(encoding="utf-8"))
    if not isinstance(assignment, dict):
        raise ValueError("native artifact assignment must be a JSON object")
    resolver = NativeArtifactAssignmentResolver(
        assignment,
        freeze_sha256=str(queue.get("freeze_sha256")),
        queue_sha256=str(queue.get("queue_sha256")),
    )
    summary = run_ready_jobs(
        queue,
        state_path=args.state,
        admissions=load_admissions(args.admissions),
        artifact_dir=args.artifact_dir,
        backend_command=backend,
        max_jobs=args.max_jobs,
        backend_protocol=args.backend_protocol,
        job_resolver=resolver,
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
