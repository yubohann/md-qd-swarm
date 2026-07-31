"""Apply the frozen three-candidate benchmark qualification protocol."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.contracts.io import read_json_object, write_json_atomic
from aerocity_method.evaluation.benchmark_qualification import (
    BenchmarkCandidateEvidence,
    BenchmarkQualificationProtocol,
    qualify_benchmarks,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    protocol = BenchmarkQualificationProtocol.from_dict(read_json_object(args.protocol))
    evidence_payload = read_json_object(args.evidence)
    if evidence_payload.get("schema_version") != "benchmark-qualification-evidence-v3":
        raise ValueError("benchmark qualification evidence schema mismatch")
    candidates = tuple(
        BenchmarkCandidateEvidence.from_dict(row)
        for row in evidence_payload.get("candidates", ())
    )
    report = qualify_benchmarks(candidates, protocol)
    write_json_atomic(args.output, report)
    print(report["status"])
    return 0 if report["status"] == "QUALIFIED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
