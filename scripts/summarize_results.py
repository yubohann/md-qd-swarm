"""Summarize an MD-QD-Swarm run directory."""

from __future__ import annotations

import argparse
from pathlib import Path

from mdqd.io import read_json, read_jsonl, write_json


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    run_dir = Path(args.run_dir)
    records = read_jsonl(run_dir / "evaluations.jsonl")
    archive = read_json(run_dir / "archive.json")
    best = sorted(records, key=lambda item: float(item.get("quality", 0.0)), reverse=True)[:10]
    summary = {
        "run_dir": str(run_dir),
        "evaluations": len(records),
        "archive_cell_count": archive.get("cell_count", 0),
        "archive_coverage": archive.get("coverage", 0.0),
        "qd_score": archive.get("qd_score", 0.0),
        "best_candidates": [
            {
                "candidate_id": item["candidate_id"],
                "quality": item["quality"],
                "success_rate": item["metrics"]["success_rate"],
                "coverage_rate": item["metrics"]["coverage_rate"],
                "constraint_violation": item["metrics"]["constraint_violation"],
            }
            for item in best
        ],
    }
    write_json(run_dir / "summary_compact.json", summary)
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

