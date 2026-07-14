"""Regression guard for Phase03 fixed_strong_default selection behavior.

This does not prove policy quality. It only checks that the conservative
actor-off default keeps the intended authority boundary:

* initial_route_start should preserve continue_current_route / route_continuity
  over plain frontier utility
* runtime_retask should not default to myopic hard negatives
* post_confirm debt should remain available as a strong default in its context
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from build_t32_candidate_action_dataset import _fixed_strong_default_score


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "t32_fixed_strong_default_regression_guard_20260710"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = Path(str(args.output_dir))
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    cases = {
        "initial_continue": (
            {
                "candidate_source_scores": {
                    "continue_current_route": 1.0,
                    "nearest_frontier": 1.0,
                    "route_continuity": 1.0,
                },
                "action_type": "continue",
            },
            "initial_route_start",
        ),
        "initial_frontier": (
            {
                "candidate_source_scores": {
                    "frontier_utility": 1.0,
                },
                "action_type": "search",
            },
            "initial_route_start",
        ),
        "runtime_continue": (
            {
                "candidate_source_scores": {
                    "continue_current_route": 1.0,
                    "route_continuity": 1.0,
                },
                "action_type": "continue",
            },
            "runtime_retask",
        ),
        "runtime_frontier": (
            {
                "candidate_source_scores": {
                    "frontier_utility": 1.0,
                },
                "action_type": "search",
            },
            "runtime_retask",
        ),
        "runtime_hard_negative": (
            {
                "candidate_source_scores": {
                    "myopic_confusable_candidate": 1.0,
                    "spread_balance": 1.0,
                },
                "action_type": "search",
            },
            "runtime_retask",
        ),
        "post_confirm_debt": (
            {
                "candidate_source_scores": {
                    "post_confirm_debt": 1.0,
                },
                "action_type": "retask",
            },
            "post_confirm",
        ),
        "post_confirm_frontier": (
            {
                "candidate_source_scores": {
                    "frontier_utility": 1.0,
                },
                "action_type": "search",
            },
            "post_confirm",
        ),
    }

    scores = {
        name: float(_fixed_strong_default_score(candidate, decision_context=context))
        for name, (candidate, context) in cases.items()
    }
    checks = {
        "initial_continue_beats_frontier": scores["initial_continue"] > scores["initial_frontier"],
        "runtime_continue_beats_frontier": scores["runtime_continue"] > scores["runtime_frontier"],
        "runtime_frontier_beats_hard_negative": scores["runtime_frontier"] > scores["runtime_hard_negative"],
        "post_confirm_debt_beats_frontier": scores["post_confirm_debt"] > scores["post_confirm_frontier"],
    }
    passed = all(bool(value) for value in checks.values())
    report = {
        "schema": "md_qd_swarm_t32_fixed_strong_default_regression_guard_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass" if passed else "fail",
        "checks": checks,
        "scores": scores,
        "claim_boundary": [
            "This is a deterministic scoring regression guard only.",
            "It does not prove RL performance, QD closure, or live runtime success.",
            "It only protects actor-off default-policy semantics from drifting toward hard negatives or short-sighted overrides.",
        ],
    }
    _write_json(output_dir / "gate_decision.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
