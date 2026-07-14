"""Summarize joined Phase03 decisions and closed-loop labels before retraining.

This script is a lightweight guardrail. It checks whether the current
decision/label pair is still too small to support meaningful actor retraining.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from merge_t32_live_closed_loop_training_data import _filter_joinable_sets, _read_jsonl  # noqa: E402


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def _count_label_keys(rows: list[dict[str, Any]]) -> int:
    keys = {
        (
            str(row.get("candidate_set_hash", "")),
            str(row.get("candidate_action_id", row.get("action_id", ""))),
        )
        for row in rows
        if str(row.get("candidate_set_hash", "")) and str(row.get("candidate_action_id", row.get("action_id", "")))
    }
    return int(len(keys))


def _candidate_sources(decisions: list[dict[str, Any]]) -> list[str]:
    sources: set[str] = set()
    for row in decisions:
        for candidate in list(row.get("candidate_actions") or []):
            for source in list(candidate.get("candidate_sources") or []):
                source_text = str(source)
                if source_text:
                    sources.add(source_text)
    return sorted(sources)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-action-decisions-jsonl", required=True)
    parser.add_argument("--closed-loop-labels-jsonl", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--min-labels-per-decision", type=int, default=2)
    parser.add_argument("--require-heuristic-default-label", action="store_true")
    parser.add_argument("--fail-min-joined-decision-count", type=int, default=0)
    parser.add_argument("--fail-min-joined-label-count", type=int, default=0)
    args = parser.parse_args()

    decision_path = _resolve(args.candidate_action_decisions_jsonl)
    label_path = _resolve(args.closed_loop_labels_jsonl)
    decisions = _read_jsonl(decision_path)
    labels = _read_jsonl(label_path)
    joined_decisions, joined_labels, join_summary = _filter_joinable_sets(
        decisions,
        labels,
        min_labels_per_decision=max(1, int(args.min_labels_per_decision)),
        require_heuristic_default_label=bool(args.require_heuristic_default_label),
    )

    input_sources = _candidate_sources(decisions)
    summary: dict[str, Any] = {
        "schema": "md_qd_swarm_t32_closed_loop_training_data_health_v1",
        "candidate_action_decisions_jsonl": str(decision_path),
        "closed_loop_labels_jsonl": str(label_path),
        "input_decision_count": int(len(decisions)),
        "input_label_count": int(len(labels)),
        "input_unique_label_key_count": _count_label_keys(labels),
        "input_candidate_source_count": int(len(input_sources)),
        "input_candidate_sources": input_sources,
        "join_summary": join_summary,
        "joined_decision_count": int(len(joined_decisions)),
        "joined_label_count": int(len(joined_labels)),
        "joined_unique_label_key_count": _count_label_keys(joined_labels),
        "fail_min_joined_decision_count": int(args.fail_min_joined_decision_count),
        "fail_min_joined_label_count": int(args.fail_min_joined_label_count),
        "passed": True,
        "failure_reasons": [],
        "claim_boundary": [
            "This is a training-data health report only.",
            "It does not prove RL success, QD success, or candidate oracle success by itself.",
            "Its role is to stop obviously too-small retraining inputs from being treated as meaningful evidence.",
        ],
    }

    failure_reasons: list[str] = []
    if int(args.fail_min_joined_decision_count) > 0 and int(len(joined_decisions)) < int(args.fail_min_joined_decision_count):
        failure_reasons.append(
            f"joined_decision_count_below_threshold:{len(joined_decisions)}<{int(args.fail_min_joined_decision_count)}"
        )
    if int(args.fail_min_joined_label_count) > 0 and int(len(joined_labels)) < int(args.fail_min_joined_label_count):
        failure_reasons.append(
            f"joined_label_count_below_threshold:{len(joined_labels)}<{int(args.fail_min_joined_label_count)}"
        )
    summary["failure_reasons"] = failure_reasons
    summary["passed"] = not failure_reasons

    text = json.dumps(summary, indent=2, sort_keys=True)
    if args.output:
        output_path = _resolve(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if not failure_reasons else 2


if __name__ == "__main__":
    raise SystemExit(main())
