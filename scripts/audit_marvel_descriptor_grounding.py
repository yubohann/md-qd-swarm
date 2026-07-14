"""Offline G0 descriptor-grounding audit for MARVEL O/P/Q.

This script does not start MARVEL workers, collect rollouts, train policies, or
touch the official TestWorker.  It consumes existing JSONL records if provided;
otherwise it writes a failing-but-actionable empty audit that blocks O/P/Q-lite.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _add_project_path() -> None:
    root = project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsonl", default="", help="Existing rollout/replay records; no collection is performed.")
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260626_descriptor_grounding")
    parser.add_argument("--min-std", type=float, default=1e-3)
    parser.add_argument("--min-abs-correlation", type=float, default=0.02)
    parser.add_argument("--allow-empty", action="store_true", help="Return success even when no records exist; for CI import checks only.")
    return parser


def main() -> int:
    _add_project_path()
    from method.marvel_descriptor_grounding import audit_descriptor_grounding, load_jsonl_records, write_grounding_report

    args = build_argparser().parse_args()
    root = project_root()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir

    records = []
    input_path = Path(args.input_jsonl) if args.input_jsonl else None
    if input_path is not None:
        if not input_path.is_absolute():
            input_path = root / input_path
        if not input_path.is_file():
            raise SystemExit(f"input-jsonl not found: {input_path}")
        records = load_jsonl_records(input_path)

    report = audit_descriptor_grounding(
        records,
        min_std=args.min_std,
        min_abs_correlation=args.min_abs_correlation,
    )
    report["input_jsonl"] = str(input_path) if input_path else ""
    report["experiments_started"] = False
    report["official_rollouts_started"] = False
    write_grounding_report(output_dir, report)
    print(json.dumps({"output_dir": str(output_dir), "g0_pass": report["g0_pass"], "records": len(records)}, ensure_ascii=False, indent=2))
    if args.allow_empty and not records:
        return 0
    return 0 if report["g0_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
