"""Evaluate the Phase03 C2 candidate oracle upper-bound gate.

Input is a closed-loop forced-candidate label file, not the L1 proxy teacher
dataset.  Each row must be compatible with CandidateReturnLabel.to_dict().
This script does not run Isaac and does not train an Actor.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl import (  # noqa: E402
    CandidateOracleConfig,
    evaluate_candidate_oracle_upper_bound,
)


def _read_labels(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return []
    if text.startswith("["):
        payload = json.loads(text)
        if not isinstance(payload, list):
            raise ValueError(f"Expected JSON list in {path}")
        return [dict(item) for item in payload]
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"Expected JSON object at {path}:{line_no}")
        rows.append(dict(row))
    return rows


def run(args: argparse.Namespace) -> dict[str, Any]:
    labels_path = Path(args.closed_loop_labels)
    if not labels_path.is_absolute():
        labels_path = ROOT / labels_path
    labels = _read_labels(labels_path)
    report = evaluate_candidate_oracle_upper_bound(
        labels,
        config=CandidateOracleConfig(
            min_candidates=int(args.min_candidates),
            min_candidate_sets=int(args.min_candidate_sets),
            min_passed_candidate_sets=int(args.min_passed_candidate_sets),
            min_pass_rate=float(args.min_pass_rate),
            min_delta_score=float(args.min_delta_score),
            min_delta_confirmed_u220=float(args.min_delta_confirmed_u220),
            min_delta_confirmed_u440=float(args.min_delta_confirmed_u440),
            require_heuristic_default_label=not bool(args.allow_missing_heuristic_default_label),
            require_route_executed=not bool(args.allow_route_not_executed),
            require_no_safety_fail=not bool(args.allow_safety_fail),
            require_no_hidden_leakage=not bool(args.allow_hidden_leakage),
        ),
    )
    report.update(
        {
            "closed_loop_labels_path": str(labels_path),
            "label_row_count": int(len(labels)),
            "input_contract": "closed_loop_forced_candidate_labels_only",
            "rejects_l1_proxy_teacher_dataset": True,
            "allowed_claim": "candidate_pool_has_learnable_oracle_headroom" if report["passed"] else "no_oracle_headroom_yet",
            "blocked_claims": [
                "true_RL_actor_critic",
                "actor_on_live_success",
                "online_QD_archive_emitter",
                "paper_main_table_success",
            ],
        }
    )
    output_path = Path(args.output) if args.output else None
    if output_path is not None:
        if not output_path.is_absolute():
            output_path = ROOT / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closed-loop-labels", required=True, help="JSONL/JSON closed-loop CandidateReturnLabel rows.")
    parser.add_argument("--output", default="")
    parser.add_argument("--min-candidates", type=int, default=2)
    parser.add_argument("--min-candidate-sets", type=int, default=1)
    parser.add_argument("--min-passed-candidate-sets", type=int, default=1)
    parser.add_argument("--min-pass-rate", type=float, default=0.10)
    parser.add_argument("--min-delta-score", type=float, default=1.0)
    parser.add_argument("--min-delta-confirmed-u220", type=float, default=1.0)
    parser.add_argument("--min-delta-confirmed-u440", type=float, default=1.0)
    parser.add_argument("--allow-missing-heuristic-default-label", action="store_true")
    parser.add_argument("--allow-route-not-executed", action="store_true")
    parser.add_argument("--allow-safety-fail", action="store_true")
    parser.add_argument("--allow-hidden-leakage", action="store_true")
    parser.add_argument("--fail-on-fail", action="store_true")
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    report = run(args)
    if args.fail_on_fail and not bool(report["passed"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
