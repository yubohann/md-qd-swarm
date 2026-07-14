"""Merge T32 candidate-action dataset shards into one training JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _resolve(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return data


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


def merge(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_jsonl = output_dir / "candidate_action_decisions.jsonl"

    decision_count = 0
    positive_label_count = 0
    heuristic_match_count = 0
    feature_dims: set[int] = set()
    candidate_counts: list[int] = []
    contexts: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    manifests: set[str] = set()
    shard_reports: list[dict[str, Any]] = []

    with output_jsonl.open("w", encoding="utf-8") as out_stream:
        for shard_dir_token in args.shard_dirs:
            shard_dir = _resolve(shard_dir_token)
            shard_jsonl = shard_dir / "candidate_action_decisions.jsonl"
            shard_gate = shard_dir / "gate_decision.json"
            if not shard_jsonl.is_file():
                raise FileNotFoundError(f"Missing shard decisions: {shard_jsonl}")
            if not shard_gate.is_file():
                raise FileNotFoundError(f"Missing shard gate: {shard_gate}")
            shard_report = _read_json(shard_gate)
            if str(shard_report.get("gate_status")) != "pass":
                raise ValueError(f"Shard gate is not pass: {shard_gate}")
            shard_reports.append(
                {
                    "shard_dir": str(shard_dir),
                    "gate_status": str(shard_report.get("gate_status")),
                    "decision_count": int(shard_report.get("decision_count", 0)),
                    "layout_count": int(shard_report.get("layout_count", 0)),
                    "sha256": _sha256_file(shard_jsonl),
                }
            )
            with shard_jsonl.open("r", encoding="utf-8") as in_stream:
                for line in in_stream:
                    text = line.strip()
                    if not text:
                        continue
                    row = json.loads(text)
                    out_stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
                    decision_count += 1
                    positive_label_count += int(float(row.get("label_teacher_score", 0.0)) > 0.0)
                    heuristic_match_count += int(bool(row.get("heuristic_default_matches_label", False)))
                    feature_dims.add(int(row.get("candidate_feature_dim", 0)))
                    candidate_counts.append(int(row.get("candidate_action_count", 0)))
                    contexts[str(row.get("decision_context", ""))] += 1
                    manifests.add(str(row.get("public_manifest", "")))
                    for source in row.get("candidate_action_sources", []) or []:
                        sources[str(source)] += 1

    gate_checks = {
        "decision_count_ge_min": decision_count >= int(args.min_decisions),
        "positive_label_decision_count_ge_min": positive_label_count >= int(args.min_positive_label_decisions),
        "layout_count_ge_min": len(manifests) >= int(args.min_layouts),
        "single_feature_dim": len(feature_dims) == 1,
        "candidate_sources_ge_min": len([key for key, value in sources.items() if value > 0])
        >= int(args.min_candidate_sources),
    }
    report = {
        "schema": "md_qd_swarm_t32_candidate_action_dataset_merge_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass" if all(gate_checks.values()) else "fail",
        "gate_checks": gate_checks,
        "output_decisions_jsonl": str(output_jsonl),
        "output_decisions_sha256": _sha256_file(output_jsonl),
        "shard_reports": shard_reports,
        "shard_count": int(len(shard_reports)),
        "decision_count": int(decision_count),
        "positive_label_decision_count": int(positive_label_count),
        "heuristic_default_label_match_count": int(heuristic_match_count),
        "heuristic_default_label_match_rate": float(heuristic_match_count / max(1, decision_count)),
        "layout_count": int(len(manifests)),
        "candidate_feature_dim": int(next(iter(feature_dims))) if len(feature_dims) == 1 else sorted(feature_dims),
        "candidate_count_min": int(min(candidate_counts) if candidate_counts else 0),
        "candidate_count_max": int(max(candidate_counts) if candidate_counts else 0),
        "candidate_count_mean": float(sum(candidate_counts) / max(1, len(candidate_counts))),
        "decision_context_counts": dict(sorted(contexts.items())),
        "candidate_source_counts": dict(sorted(sources.items())),
        "claim_boundary": [
            "This only merges target-redacted candidate-action decisions.",
            "Hidden target-derived teacher scores remain offline labels only.",
            "Live policy/planner must not load teacher scores.",
        ],
    }
    _write_json(output_dir / "candidate_action_dataset_report.json", report)
    _write_json(output_dir / "gate_decision.json", report)
    return report


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--shard-dirs", nargs="+", required=True)
    parser.add_argument("--min-decisions", type=int, default=1)
    parser.add_argument("--min-positive-label-decisions", type=int, default=1)
    parser.add_argument("--min-layouts", type=int, default=1)
    parser.add_argument("--min-candidate-sources", type=int, default=4)
    return parser


def main() -> int:
    report = merge(build_argparser().parse_args())
    print(
        json.dumps(
            {
                "gate_status": report["gate_status"],
                "decision_count": report["decision_count"],
                "layout_count": report["layout_count"],
                "candidate_feature_dim": report["candidate_feature_dim"],
                "output_decisions_jsonl": report["output_decisions_jsonl"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if report["gate_status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
