"""Validate the public five-day freeze and optional evaluator-private test seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from md_qd_swarm.experiment_freeze import (
    canonical_freeze_sha256,
    load_and_validate_freeze,
    validate_private_test_seeds,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("freeze", type=Path)
    parser.add_argument("--private-test-seeds", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    payload, summary = load_and_validate_freeze(args.freeze)
    result: dict[str, object] = {
        "status": "valid",
        "freeze_sha256": canonical_freeze_sha256(payload),
        **summary,
        "private_test_seeds_verified": False,
    }
    if args.private_test_seeds is not None:
        private = json.loads(args.private_test_seeds.read_text(encoding="utf-8"))
        if not isinstance(private, dict):
            raise ValueError("private test seed file must be a JSON object")
        seeds = validate_private_test_seeds(payload, private)
        result["private_test_seeds_verified"] = True
        result["private_test_scenario_count"] = len(seeds)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
