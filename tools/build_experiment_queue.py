"""Materialize the deterministic five-day episode queue."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from md_qd_swarm.experiment_freeze import canonical_freeze_sha256, load_and_validate_freeze
from md_qd_swarm.experiment_queue import build_experiment_queue


def _write_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, sort_keys=True, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("freeze", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--private-test-seeds", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    freeze, _summary = load_and_validate_freeze(args.freeze)
    private = None
    if args.private_test_seeds is not None:
        private = json.loads(args.private_test_seeds.read_text(encoding="utf-8"))
    jobs = build_experiment_queue(freeze, private_test_seeds=private)
    rows = [job.as_dict() for job in jobs]
    counts: dict[str, int] = {}
    for job in jobs:
        counts[job.split] = counts.get(job.split, 0) + 1
    digest = hashlib.sha256(
        (json.dumps(rows, sort_keys=True, separators=(",", ":")) + "\n").encode()
    ).hexdigest()
    payload: dict[str, object] = {
        "schema": "md-qd-swarm.experiment-queue",
        "freeze_sha256": canonical_freeze_sha256(freeze),
        "queue_sha256": digest,
        "job_count": len(rows),
        "split_counts": counts,
        "jobs": rows,
    }
    _write_atomic(args.output, payload)
    summary = {
        key: payload[key]
        for key in ("freeze_sha256", "queue_sha256", "job_count", "split_counts")
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
