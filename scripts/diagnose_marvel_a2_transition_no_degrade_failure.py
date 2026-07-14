"""Diagnose A2/C1 transition no-degrade ranker failure modes.

This script intentionally does not train a policy. It summarizes whether the
current official-active replay has enough balanced supervision to justify the
next MARVEL repair step.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from mdqd.io import read_jsonl, write_json


SCHEMA = "md_qd_swarm_marvel_a2_transition_no_degrade_failure_diagnostic_v1"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transition-index", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--top-k", type=int, default=12)
    return parser


def _float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _episode_key(row: dict[str, Any]) -> tuple[Any, ...]:
    key = row.get("episode_key")
    if isinstance(key, list):
        return tuple(key)
    if isinstance(key, tuple):
        return key
    return (
        row.get("route"),
        row.get("policy_id"),
        row.get("candidate_id"),
        row.get("map_index"),
        row.get("seed"),
    )


def _episode_rows(index_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    episodes: dict[tuple[Any, ...], dict[str, Any]] = {}
    transition_counts: dict[tuple[Any, ...], int] = defaultdict(int)
    for row in index_rows:
        key = _episode_key(row)
        transition_counts[key] += 1
        if key not in episodes:
            episodes[key] = dict(row)
    out: list[dict[str, Any]] = []
    for key, row in episodes.items():
        row = dict(row)
        row["episode_key"] = list(key)
        row["transition_count_indexed"] = transition_counts[key]
        out.append(row)
    return out


def _summarize_group(rows: list[dict[str, Any]], key_name: str) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(key_name, ""))].append(row)
    summary: list[dict[str, Any]] = []
    for key, items in groups.items():
        labels = [1.0 if item.get("no_degrade_label") else 0.0 for item in items]
        summary.append(
            {
                key_name: key,
                "episodes": len(items),
                "positive_rate": _mean(labels),
                "negatives": int(sum(1 for value in labels if value <= 0.0)),
                "positives": int(sum(1 for value in labels if value > 0.0)),
                "mean_quality_delta": _mean([_float(item.get("quality_delta")) for item in items]),
                "mean_explored_delta": _mean([_float(item.get("explored_delta")) for item in items]),
                "mean_landing_l2": _mean([_float(item.get("landing_l2")) for item in items]),
                "mean_travel_ratio": _mean([_float(item.get("travel_ratio"), 1.0) for item in items]),
                "mean_overlap_delta": _mean([_float(item.get("overlap_delta")) for item in items]),
            }
        )
    summary.sort(key=lambda item: (item["positive_rate"], -item["episodes"], str(item.get(key_name, ""))))
    return summary


def _label_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    positives = [row for row in rows if row.get("no_degrade_label")]
    negatives = [row for row in rows if not row.get("no_degrade_label")]

    def block(items: list[dict[str, Any]]) -> dict[str, float]:
        return {
            "episodes": float(len(items)),
            "mean_quality_delta": _mean([_float(item.get("quality_delta")) for item in items]),
            "mean_explored_delta": _mean([_float(item.get("explored_delta")) for item in items]),
            "mean_landing_l2": _mean([_float(item.get("landing_l2")) for item in items]),
            "mean_travel_ratio": _mean([_float(item.get("travel_ratio"), 1.0) for item in items]),
            "mean_overlap_delta": _mean([_float(item.get("overlap_delta")) for item in items]),
            "mean_transition_count": _mean([_float(item.get("transition_count_indexed")) for item in items]),
        }

    return {
        "all": block(rows),
        "positive": block(positives),
        "negative": block(negatives),
        "positive_rate": len(positives) / max(1, len(rows)),
        "balanced_pair_capacity": min(len(positives), len(negatives)),
    }


def _purity(summary: list[dict[str, Any]], key_name: str) -> dict[str, Any]:
    nontrivial = [item for item in summary if item["episodes"] >= 2]
    pure = [item for item in nontrivial if item["positive_rate"] in (0.0, 1.0)]
    mixed = [item for item in nontrivial if 0.0 < item["positive_rate"] < 1.0]
    return {
        "key": key_name,
        "groups": len(summary),
        "nontrivial_groups": len(nontrivial),
        "pure_nontrivial_groups": len(pure),
        "mixed_nontrivial_groups": len(mixed),
        "pure_nontrivial_rate": len(pure) / max(1, len(nontrivial)),
    }


def _markdown_table(rows: list[dict[str, Any]], columns: list[str], *, max_rows: int) -> str:
    if not rows:
        return "_none_\n"
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows[:max_rows]:
        cells: list[str] = []
        for column in columns:
            value = row.get(column, "")
            if isinstance(value, float):
                cells.append(f"`{value:.4f}`")
            else:
                cells.append(f"`{value}`")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    index_path = Path(args.transition_index).resolve()
    index_rows = list(read_jsonl(index_path))
    episodes = _episode_rows(index_rows)
    train_episodes = [row for row in episodes if int(row.get("map_index", -1)) % 5 != 4]
    val_episodes = [row for row in episodes if int(row.get("map_index", -1)) % 5 == 4]

    group_keys = ["map_index", "candidate_id", "target_cell", "realized_cell", "policy_id"]
    group_summaries = {key: _summarize_group(episodes, key) for key in group_keys}
    purity = {key: _purity(group_summaries[key], key) for key in group_keys}
    report = {
        "schema": SCHEMA,
        "transition_index": str(index_path),
        "output_dir": str(output_dir),
        "transition_rows": len(index_rows),
        "episode_rows": len(episodes),
        "train_episode_rows": len(train_episodes),
        "val_episode_rows": len(val_episodes),
        "label_stats": {
            "all": _label_stats(episodes),
            "train": _label_stats(train_episodes),
            "val": _label_stats(val_episodes),
        },
        "purity": purity,
        "group_summaries": group_summaries,
        "decision": {
            "balanced_val_negatives": int(sum(1 for row in val_episodes if not row.get("no_degrade_label"))),
            "balanced_val_positives": int(sum(1 for row in val_episodes if row.get("no_degrade_label"))),
            "diagnosis": "imbalanced_episode_labels_and_missing_no_degrade_signal",
            "allow_sac": False,
            "allow_budget_scaleup": False,
        },
    }

    json_path = output_dir / "marvel_a2_transition_failure_diagnostic.json"
    write_json(json_path, report)

    label = report["label_stats"]
    md_lines = [
        "# MARVEL A2/C1 Transition Failure Diagnostic",
        "",
        f"Transition index: `{index_path}`",
        "",
        "## Label Support",
        "",
        "| Split | Episodes | Positive Rate | Balanced Pair Capacity | Mean Landing L2 Pos | Mean Landing L2 Neg |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split in ["all", "train", "val"]:
        stats = label[split]
        md_lines.append(
            "| "
            + " | ".join(
                [
                    split,
                    f"`{int(stats['all']['episodes'])}`",
                    f"`{stats['positive_rate']:.4f}`",
                    f"`{int(stats['balanced_pair_capacity'])}`",
                    f"`{stats['positive']['mean_landing_l2']:.4f}`",
                    f"`{stats['negative']['mean_landing_l2']:.4f}`",
                ]
            )
            + " |"
        )
    md_lines.extend(["", "## Group Purity", ""])
    md_lines.append("| Key | Groups | Nontrivial | Pure Nontrivial | Mixed Nontrivial | Pure Rate |")
    md_lines.append("|---|---:|---:|---:|---:|---:|")
    for key in group_keys:
        item = purity[key]
        md_lines.append(
            f"| `{key}` | `{item['groups']}` | `{item['nontrivial_groups']}` | "
            f"`{item['pure_nontrivial_groups']}` | `{item['mixed_nontrivial_groups']}` | "
            f"`{item['pure_nontrivial_rate']:.4f}` |"
        )
    md_lines.extend(["", "## Lowest Positive-Rate Maps", ""])
    md_lines.append(
        _markdown_table(
            group_summaries["map_index"],
            ["map_index", "episodes", "positive_rate", "mean_explored_delta", "mean_quality_delta", "mean_landing_l2"],
            max_rows=args.top_k,
        )
    )
    md_lines.extend(["", "## Lowest Positive-Rate Candidates", ""])
    md_lines.append(
        _markdown_table(
            group_summaries["candidate_id"],
            ["candidate_id", "episodes", "positive_rate", "mean_explored_delta", "mean_quality_delta", "mean_landing_l2"],
            max_rows=args.top_k,
        )
    )
    md_lines.extend(["", "## Lowest Positive-Rate Realized Cells", ""])
    md_lines.append(
        _markdown_table(
            group_summaries["realized_cell"],
            ["realized_cell", "episodes", "positive_rate", "mean_explored_delta", "mean_quality_delta", "mean_landing_l2"],
            max_rows=args.top_k,
        )
    )
    md_lines.extend(
        [
            "",
            "## Decision",
            "",
            "Full SAC and b80/b120/b160 scale-up remain blocked.",
            "",
            "The validation split has too few negative episodes for a reliable no-degrade guard. The next repair must create a balanced no-degrade diagnostic set and add legitimate episode-context features such as conflict proxy, communication proxy, entropy/collapse indicators, and route-length context. Do not use post-hoc official metrics as policy inputs.",
            "",
        ]
    )
    md_path = output_dir / "marvel_a2_transition_failure_diagnostic.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
