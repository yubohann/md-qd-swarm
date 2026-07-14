"""Build a QD-aware replay index for MARVEL A1.

The index joins transition records with official episode outcomes and assigns
sampling weights from rare realized cells, high descriptor landing error, and
official quality. It is preparation for descriptor-conditioned SAC critic
training; it is not a trained policy by itself.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from mdqd.io import read_jsonl, write_json
from method.marvel_descriptor_replay import build_qd_aware_replay_index, write_jsonl


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transition-replay", required=True)
    parser.add_argument("--episode-replay", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--rare-cell-weight", type=float, default=1.0)
    parser.add_argument("--landing-error-weight", type=float, default=1.0)
    parser.add_argument("--miss-weight", type=float, default=0.5)
    parser.add_argument("--quality-weight", type=float, default=0.25)
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _mean(values: list[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(sum(vals) / len(vals)) if vals else 0.0


def _stdev(values: list[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    if len(vals) < 2:
        return 0.0
    mu = _mean(vals)
    return float(math.sqrt(sum((value - mu) ** 2 for value in vals) / (len(vals) - 1)))


def _summarize(index_rows: list[dict[str, Any]]) -> dict[str, Any]:
    weights = [float(row.get("sample_weight", 0.0)) for row in index_rows]
    landing = [float(row.get("landing_l2", 0.0)) for row in index_rows]
    cells = [str(row.get("realized_cell", "")) for row in index_rows]
    target_cells = [str(row.get("target_cell", "")) for row in index_rows]
    exact = [1.0 if row.get("exact_cell_hit") else 0.0 for row in index_rows]
    adjacent = [1.0 if row.get("adjacent_cell_hit") else 0.0 for row in index_rows]
    by_cell = Counter(cells)
    return {
        "indexed_transition_count": len(index_rows),
        "realized_cell_count": len(set(cells)),
        "target_cell_count": len(set(target_cells)),
        "sample_weight_mean": _mean(weights),
        "sample_weight_std": _stdev(weights),
        "sample_weight_min": min(weights) if weights else 0.0,
        "sample_weight_max": max(weights) if weights else 0.0,
        "landing_l2_mean": _mean(landing),
        "landing_l2_std": _stdev(landing),
        "exact_cell_hit_rate": _mean(exact),
        "adjacent_cell_hit_rate": _mean(adjacent),
        "most_common_realized_cells": by_cell.most_common(12),
    }


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    summary = report.get("summary") or {}
    lines = [
        "# MARVEL A1 QD-aware Replay Index",
        "",
        f"Transition replay: `{report.get('transition_replay')}`",
        f"Episode replay: `{report.get('episode_replay')}`",
        f"Index path: `{report.get('index_path')}`",
        "",
        "## Summary",
        "",
        f"- Indexed transitions: `{summary.get('indexed_transition_count')}`",
        f"- Realized cells: `{summary.get('realized_cell_count')}`",
        f"- Target cells: `{summary.get('target_cell_count')}`",
        f"- Landing L2 mean: `{summary.get('landing_l2_mean')}`",
        f"- Exact hit rate: `{summary.get('exact_cell_hit_rate')}`",
        f"- Adjacent hit rate: `{summary.get('adjacent_cell_hit_rate')}`",
        f"- Sample weight mean/std: `{summary.get('sample_weight_mean')}` / `{summary.get('sample_weight_std')}`",
        f"- Sample weight min/max: `{summary.get('sample_weight_min')}` / `{summary.get('sample_weight_max')}`",
        "",
        "## Weight Formula",
        "",
        "```text",
        "sample_weight = 1",
        "  + rare_cell_weight * (1 / sqrt(realized_cell_count))",
        "  + landing_error_weight * landing_l2",
        "  + miss_weight * I(not adjacent cell hit)",
        "  + quality_weight * official_quality",
        "```",
        "",
        "## Claim Boundary",
        "",
        "- This file prepares A1 replay sampling only.",
        "- It does not train a critic or policy.",
        "- A/B/C gates still require official TestWorker evaluation and baseline comparisons.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    transition_replay = Path(args.transition_replay)
    if not transition_replay.is_absolute():
        transition_replay = root / transition_replay
    episode_replay = Path(args.episode_replay)
    if not episode_replay.is_absolute():
        episode_replay = root / episode_replay
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    transition_rows = read_jsonl(transition_replay)
    episode_rows = read_jsonl(episode_replay)
    index_rows = build_qd_aware_replay_index(
        transition_rows=transition_rows,
        episode_rows=episode_rows,
        rare_cell_weight=float(args.rare_cell_weight),
        landing_error_weight=float(args.landing_error_weight),
        miss_weight=float(args.miss_weight),
        quality_weight=float(args.quality_weight),
    )
    index_path = output_dir / "marvel_a1_qd_aware_replay_index.jsonl"
    write_jsonl(index_path, index_rows)
    report = {
        "schema": "md_qd_swarm_marvel_a1_replay_index_report_v1",
        "transition_replay": str(transition_replay),
        "episode_replay": str(episode_replay),
        "index_path": str(index_path),
        "config": {
            "rare_cell_weight": float(args.rare_cell_weight),
            "landing_error_weight": float(args.landing_error_weight),
            "miss_weight": float(args.miss_weight),
            "quality_weight": float(args.quality_weight),
        },
        "summary": _summarize(index_rows),
    }
    write_json(output_dir / "marvel_a1_qd_aware_replay_index_report.json", report)
    _write_markdown(output_dir / "marvel_a1_qd_aware_replay_index_report.md", report)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
