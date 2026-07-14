"""Summarize multi-seed promotion-selection experiments."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

from mdqd.io import read_json, write_json


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", default="promotion_selection_patch12_20260619")
    parser.add_argument("--output-dir", default="paper_notes/patch12_promotion_selection")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _sd(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu = _mean(values)
    return math.sqrt(sum((value - mu) ** 2 for value in values) / (len(values) - 1))


def _parse_selection_seed(name: str, prefix: str) -> tuple[str, int]:
    suffix = name.removeprefix(prefix).strip("_")
    selection, seed_text = suffix.rsplit("_s", 1)
    return selection, int(seed_text)


def _best_metric(summary: dict[str, Any], key: str) -> float:
    best = summary.get("best") or []
    if not best:
        return 0.0
    return float(best[0].get("metrics", {}).get(key, 0.0))


def _write_markdown(path: Path, prefix: str, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Patch12 Promotion-Selection Summary",
        "",
        f"Suite prefix: `{prefix}`",
        "",
        "| Selection | Seeds | Promoted | Cells | QD-score | Best quality | Best success | Best victim found | Best violation |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| "
            f"{row['selection']} | "
            f"{row['seeds']} | "
            f"{row['promoted_mean']:.2f} +/- {row['promoted_sd']:.2f} | "
            f"{row['cells_mean']:.4f} +/- {row['cells_sd']:.4f} | "
            f"{row['qd_score_mean']:.4f} +/- {row['qd_score_sd']:.4f} | "
            f"{row['best_quality_mean']:.4f} +/- {row['best_quality_sd']:.4f} | "
            f"{row['best_success_mean']:.4f} +/- {row['best_success_sd']:.4f} | "
            f"{row['best_victim_found_mean']:.4f} +/- {row['best_victim_found_sd']:.4f} | "
            f"{row['best_violation_mean']:.4f} +/- {row['best_violation_sd']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Notes:",
            "",
            "- This is promotion-only selection on the existing MD-QD archive; it does not alter offspring generation.",
            "- The evaluator is the local F4 IsaacLab-style SAR adapter, not the official SAREnv PathEvaluator.",
            "- Pair this table with the multiseed official SAREnv bridge before making paper claims.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    groups: dict[str, list[dict[str, Any]]] = {}
    for run_dir in sorted((root / "results").glob(f"{args.prefix}_*")):
        summary_path = run_dir / "promotion_summary.json"
        if not summary_path.exists():
            continue
        selection, seed = _parse_selection_seed(run_dir.name, args.prefix)
        summary = read_json(summary_path)
        archive = summary.get("archive", {})
        groups.setdefault(selection, []).append(
            {
                "seed": seed,
                "run_dir": str(run_dir),
                "promoted": float(summary.get("promoted", 0.0)),
                "cells": float(archive.get("cell_count", 0.0)),
                "qd_score": float(archive.get("qd_score", 0.0)),
                "best_quality": float((summary.get("best") or [{}])[0].get("quality", 0.0)),
                "best_success": _best_metric(summary, "success_rate"),
                "best_victim_found": _best_metric(summary, "victim_found_rate"),
                "best_violation": _best_metric(summary, "constraint_violation"),
            }
        )

    rows = []
    for selection, items in sorted(groups.items()):
        def col(name: str) -> list[float]:
            return [float(item[name]) for item in items]

        rows.append(
            {
                "selection": selection,
                "seeds": len(items),
                "items": items,
                "promoted_mean": _mean(col("promoted")),
                "promoted_sd": _sd(col("promoted")),
                "cells_mean": _mean(col("cells")),
                "cells_sd": _sd(col("cells")),
                "qd_score_mean": _mean(col("qd_score")),
                "qd_score_sd": _sd(col("qd_score")),
                "best_quality_mean": _mean(col("best_quality")),
                "best_quality_sd": _sd(col("best_quality")),
                "best_success_mean": _mean(col("best_success")),
                "best_success_sd": _sd(col("best_success")),
                "best_victim_found_mean": _mean(col("best_victim_found")),
                "best_victim_found_sd": _sd(col("best_victim_found")),
                "best_violation_mean": _mean(col("best_violation")),
                "best_violation_sd": _sd(col("best_violation")),
            }
        )

    payload = {"schema": "md_qd_swarm_promotion_selection_summary_v1", "prefix": args.prefix, "rows": rows}
    write_json(output_dir / "promotion_selection_summary.json", payload)
    _write_markdown(output_dir / "promotion_selection_summary.md", args.prefix, rows)
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
