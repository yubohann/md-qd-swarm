"""Build validation usefulness admissions from all frozen screening results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from md_qd_swarm.experiment_coordinator import load_admissions
from md_qd_swarm.experiment_runtime import write_json_atomic
from md_qd_swarm.validation_admission import (
    build_admissions_payload,
    evaluate_validation_screening,
)


def _object(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fail closed unless all frozen validation-screening results are useful"
    )
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--base-admissions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    report = evaluate_validation_screening(
        _object(args.queue), _object(args.freeze), args.results_dir
    )
    base = None if args.base_admissions is None else load_admissions(args.base_admissions)
    payload = build_admissions_payload(report, base)
    digest = write_json_atomic(args.output, payload)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": digest,
                "admissions": payload["admissions"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
