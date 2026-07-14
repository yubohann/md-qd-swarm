"""Audit whether a forced-candidate manifest is join-ready for closed-loop merge.

This focuses on a recurring Phase03 pitfall:
  - a forced manifest may expand non-default labels,
  - but later merge still drops a candidate set because the heuristic-default
    action has no closed-loop label for that candidate_set_hash.

The audit answers two concrete questions per manifest job:
  1. Is the heuristic-default label already present in the supplied label roots?
  2. How many of the manifest's forced actions already have labels?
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


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    text = path.read_text(encoding="utf-8-sig")
    for line_no, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"Expected JSON object at {path}:{line_no}")
        rows.append(dict(row))
    return rows


def _resolve_label_files(items: list[str]) -> list[Path]:
    files: list[Path] = []
    for item in items:
        path = _resolve(item)
        if path.is_dir():
            candidate = path / "closed_loop_return_labels.jsonl"
            if candidate.is_file():
                files.append(candidate)
                continue
            matches = sorted(path.rglob("closed_loop_return_labels.jsonl"))
            files.extend(matches)
            continue
        if path.is_file():
            files.append(path)
            continue
        raise FileNotFoundError(f"Label input not found: {path}")
    deduped: list[Path] = []
    seen: set[str] = set()
    for path in files:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(path)
    return deduped


def _label_action_id(row: dict[str, Any]) -> str:
    return str(row.get("candidate_action_id", row.get("action_id", "")) or "")


def build_report(manifest_path: Path, label_inputs: list[str]) -> dict[str, Any]:
    manifest = _read_json(manifest_path)
    jobs = list(manifest.get("jobs") or [])
    label_files = _resolve_label_files(label_inputs)

    label_pairs: set[tuple[str, str]] = set()
    per_file_counts: dict[str, int] = {}
    for path in label_files:
        rows = _read_jsonl(path)
        per_file_counts[str(path)] = int(len(rows))
        for row in rows:
            label_pairs.add((str(row.get("candidate_set_hash", "")), _label_action_id(row)))

    reports: list[dict[str, Any]] = []
    missing_default_count = 0
    fully_unlabeled_job_count = 0
    for job in jobs:
        candidate_set_hash = str(job.get("candidate_set_hash", "") or "")
        heuristic_default_action_id = str(job.get("heuristic_default_action_id", "") or "")
        forced_action_ids = [str(value) for value in list(job.get("forced_candidate_action_ids") or []) if str(value)]
        heuristic_default_present = (candidate_set_hash, heuristic_default_action_id) in label_pairs
        forced_labeled_count = sum(
            1 for action_id in forced_action_ids if (candidate_set_hash, str(action_id)) in label_pairs
        )
        if not heuristic_default_present:
            missing_default_count += 1
        if forced_labeled_count == 0:
            fully_unlabeled_job_count += 1
        reports.append(
            {
                "seed": int(job.get("seed", -1) or -1),
                "decision_update_index": int(job.get("decision_update_index", -1) or -1),
                "candidate_set_hash": candidate_set_hash,
                "normalized_decision_key": str(job.get("normalized_decision_key", "") or ""),
                "heuristic_default_action_id": heuristic_default_action_id,
                "heuristic_default_label_present": bool(heuristic_default_present),
                "forced_action_count": int(len(forced_action_ids)),
                "forced_actions_labeled_count": int(forced_labeled_count),
                "forced_actions_all_labeled": bool(forced_labeled_count == len(forced_action_ids) and forced_action_ids),
                "selection_reason": str(job.get("selection_reason", "") or ""),
            }
        )

    return {
        "schema": "md_qd_swarm_t32_forced_manifest_join_readiness_v1",
        "manifest_path": str(manifest_path),
        "label_input_count": int(len(label_files)),
        "label_input_row_counts": per_file_counts,
        "job_count": int(len(jobs)),
        "missing_heuristic_default_label_jobs": int(missing_default_count),
        "fully_unlabeled_jobs": int(fully_unlabeled_job_count),
        "jobs": reports,
        "claim_boundary": [
            "This audit checks merge/join readiness only.",
            "It does not prove oracle headroom, RL superiority, or QD success.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Forced manifest JSON path.")
    parser.add_argument(
        "--label-input",
        action="append",
        required=True,
        help="closed_loop_return_labels.jsonl path or directory containing it. Repeatable.",
    )
    parser.add_argument("--output", default="", help="Optional JSON output path.")
    args = parser.parse_args()

    manifest_path = _resolve(args.manifest)
    report = build_report(manifest_path=manifest_path, label_inputs=list(args.label_input or []))
    text = json.dumps(report, indent=2, sort_keys=True)
    if str(args.output or "").strip():
        output_path = _resolve(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
