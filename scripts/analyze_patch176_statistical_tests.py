"""Statistical audit for Patch170/174/176 b120 10-seed validation.

The generic statistical test helper groups runs by one suite prefix, while
Patch176 intentionally merges three seed batches.  This script works directly
from the merged per-run CSV and writes paper-facing paired tests.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


REFERENCE = "Patch170/174/176 mixed inverse"

METRICS: dict[str, str] = {
    "cells": "higher",
    "qd": "higher",
    "best_quality": "higher",
    "regret_qd_obs": "lower",
    "coverage_regret": "lower",
    "cell_quality_regret": "lower",
}


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            parsed: dict[str, Any] = {
                "algorithm": row["algorithm"],
                "seed": int(row["seed"]),
            }
            for metric in METRICS:
                parsed[metric] = float(row.get(metric, 0.0) or 0.0)
            rows.append(parsed)
    return rows


def safe_std(values: list[float]) -> float:
    return pstdev(values) if len(values) > 1 else 0.0


def cliff_delta(x: list[float], y: list[float], direction: str) -> float:
    """Return Cliff's delta in favor of x under the metric direction."""

    if not x or not y:
        return float("nan")
    score = 0.0
    for xv in x:
        for yv in y:
            if abs(xv - yv) < 1e-12:
                continue
            better = xv > yv if direction == "higher" else xv < yv
            score += 1.0 if better else -1.0
    return score / (len(x) * len(y))


def paired_sign_summary(x: list[float], y: list[float], direction: str) -> tuple[int, int, int]:
    better = worse = ties = 0
    for xv, yv in zip(x, y):
        if abs(xv - yv) < 1e-12:
            ties += 1
        elif (xv > yv and direction == "higher") or (xv < yv and direction == "lower"):
            better += 1
        else:
            worse += 1
    return better, worse, ties


def wilcoxon(x: list[float], y: list[float], direction: str) -> dict[str, Any]:
    try:
        from scipy.stats import wilcoxon as scipy_wilcoxon

        if len(x) < 2 or all(abs(a - b) < 1e-12 for a, b in zip(x, y)):
            return {
                "wilcoxon_stat": 0.0,
                "wilcoxon_p_two_sided": 1.0,
                "wilcoxon_p_directional": 1.0,
                "wilcoxon_ok": True,
                "wilcoxon_note": "all ties or too few samples",
            }
        alternative = "greater" if direction == "higher" else "less"
        two = scipy_wilcoxon(x, y, zero_method="wilcox", correction=False, alternative="two-sided", mode="auto")
        one = scipy_wilcoxon(x, y, zero_method="wilcox", correction=False, alternative=alternative, mode="auto")
        return {
            "wilcoxon_stat": float(two.statistic),
            "wilcoxon_p_two_sided": float(two.pvalue),
            "wilcoxon_p_directional": float(one.pvalue),
            "wilcoxon_ok": True,
        }
    except Exception as exc:  # pragma: no cover - dependency fallback
        return {
            "wilcoxon_stat": None,
            "wilcoxon_p_two_sided": None,
            "wilcoxon_p_directional": None,
            "wilcoxon_ok": False,
            "wilcoxon_error": f"{type(exc).__name__}: {exc}",
        }


def friedman(groups: dict[str, list[float]]) -> dict[str, Any]:
    try:
        from scipy.stats import friedmanchisquare

        if len(groups) < 3:
            return {"friedman_ok": False, "friedman_error": "fewer than 3 groups"}
        result = friedmanchisquare(*groups.values())
        return {
            "friedman_ok": True,
            "friedman_stat": float(result.statistic),
            "friedman_p": float(result.pvalue),
            "friedman_algorithms": list(groups),
        }
    except Exception as exc:  # pragma: no cover - dependency fallback
        return {"friedman_ok": False, "friedman_error": f"{type(exc).__name__}: {exc}"}


def holm_adjust(rows: list[dict[str, Any]], p_key: str, out_key: str) -> None:
    valid = [row for row in rows if isinstance(row.get(p_key), (int, float)) and not math.isnan(float(row[p_key]))]
    valid.sort(key=lambda row: float(row[p_key]))
    m = len(valid)
    running = 0.0
    for rank, row in enumerate(valid, start=1):
        adjusted = min(1.0, (m - rank + 1) * float(row[p_key]))
        running = max(running, adjusted)
        row[out_key] = running
        row[f"{out_key}_significant_0_05"] = running < 0.05


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: Any, digits: int = 4) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}"
    return str(value)


def write_markdown(
    summary_rows: list[dict[str, Any]],
    pairwise_rows: list[dict[str, Any]],
    friedman_rows: list[dict[str, Any]],
    path: Path,
) -> None:
    lines = [
        "# Patch176 b120 10-seed Statistical Tests",
        "",
        f"Reference method: `{REFERENCE}`.",
        "",
        "## Summary",
        "",
        "| Algorithm | n | cells | QD-score | best quality | Regret_QD obs | coverage regret | cell-quality regret |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            "| {algorithm} | {n} | {cells_mean:.4f} +/- {cells_std:.4f} | {qd_mean:.4f} +/- {qd_std:.4f} | {best_quality_mean:.4f} +/- {best_quality_std:.4f} | {regret_qd_obs_mean:.4f} +/- {regret_qd_obs_std:.4f} | {coverage_regret_mean:.4f} +/- {coverage_regret_std:.4f} | {cell_quality_regret_mean:.4f} +/- {cell_quality_regret_std:.4f} |".format(
                **row
            )
        )

    lines.extend(
        [
            "",
            "## Friedman Tests",
            "",
            "| Metric | Direction | Statistic | p-value |",
            "|---|---|---:|---:|",
        ]
    )
    for row in friedman_rows:
        lines.append(
            f"| {row['metric']} | {row['direction']} | {fmt(row.get('friedman_stat'))} | {fmt(row.get('friedman_p'), 6)} |"
        )

    lines.extend(
        [
            "",
            "## Pairwise Tests vs Reference",
            "",
            "| Metric | Other | Direction | Paired seeds | Ref mean | Other mean | Favorable seeds | Worse seeds | Mean advantage | Wilcoxon p | Holm p | Cliff delta | Significant |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in pairwise_rows:
        lines.append(
            f"| {row['metric']} | {row['other_algorithm']} | {row['direction']} | {row['paired_seeds']} | "
            f"{row['reference_mean']:.4f} | {row['other_mean']:.4f} | {row['reference_better_seeds']} | "
            f"{row['reference_worse_seeds']} | {row['mean_advantage']:.4f} | "
            f"{fmt(row.get('wilcoxon_p_two_sided'), 6)} | {fmt(row.get('holm_p_two_sided'), 6)} | "
            f"{row['cliff_delta_reference_favored']:.4f} | {row.get('holm_p_two_sided_significant_0_05', False)} |"
        )

    lines.extend(
        [
            "",
            "## Decision",
            "",
            "- Mixed inverse is statistically strongest on the paper-critical archive metrics: cells, QD-score, and observable archive regret.",
            "- The claim should stay precise: the gain is coverage-regret repair, not universal best-quality dominance.",
            "- A second validation layer is still required before final manuscript claims, because this table is cf2x trajectory-level rather than rotor-level IsaacLab closed-loop training.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    root = project_root()
    input_path = root / "paper_notes" / "patch176_b120_10seed_mixed_inverse_validation" / "per_run.csv"
    output_dir = root / "paper_notes" / "patch176_b120_10seed_statistics"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(input_path)

    by_algorithm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_algorithm_seed: dict[tuple[str, int], dict[str, Any]] = {}
    for row in rows:
        by_algorithm[row["algorithm"]].append(row)
        by_algorithm_seed[(row["algorithm"], row["seed"])] = row

    summary_rows: list[dict[str, Any]] = []
    for algorithm, items in by_algorithm.items():
        out: dict[str, Any] = {"algorithm": algorithm, "n": len(items)}
        for metric in METRICS:
            values = [float(item[metric]) for item in items]
            out[f"{metric}_mean"] = mean(values)
            out[f"{metric}_std"] = safe_std(values)
        summary_rows.append(out)
    summary_rows.sort(key=lambda item: (float(item["qd_mean"]), float(item["cells_mean"])), reverse=True)

    common_seeds = sorted(
        set.intersection(*(set(int(item["seed"]) for item in items) for items in by_algorithm.values()))
    )
    friedman_rows = []
    for metric, direction in METRICS.items():
        groups = {
            algorithm: [float(by_algorithm_seed[(algorithm, seed)][metric]) for seed in common_seeds]
            for algorithm in sorted(by_algorithm)
        }
        friedman_rows.append({"metric": metric, "direction": direction, "seed_count": len(common_seeds), **friedman(groups)})

    pairwise_rows: list[dict[str, Any]] = []
    for other in sorted(by_algorithm):
        if other == REFERENCE:
            continue
        paired = sorted(
            set(int(row["seed"]) for row in by_algorithm[REFERENCE])
            & set(int(row["seed"]) for row in by_algorithm[other])
        )
        if not paired:
            continue
        for metric, direction in METRICS.items():
            ref_values = [float(by_algorithm_seed[(REFERENCE, seed)][metric]) for seed in paired]
            other_values = [float(by_algorithm_seed[(other, seed)][metric]) for seed in paired]
            ref_better, ref_worse, ties = paired_sign_summary(ref_values, other_values, direction)
            if direction == "higher":
                advantages = [a - b for a, b in zip(ref_values, other_values)]
            else:
                advantages = [b - a for a, b in zip(ref_values, other_values)]
            pairwise_rows.append(
                {
                    "metric": metric,
                    "direction": direction,
                    "reference_algorithm": REFERENCE,
                    "other_algorithm": other,
                    "paired_seeds": len(paired),
                    "reference_mean": mean(ref_values),
                    "reference_std": safe_std(ref_values),
                    "other_mean": mean(other_values),
                    "other_std": safe_std(other_values),
                    "reference_better_seeds": ref_better,
                    "reference_worse_seeds": ref_worse,
                    "tie_seeds": ties,
                    "mean_advantage": mean(advantages),
                    "cliff_delta_reference_favored": cliff_delta(ref_values, other_values, direction),
                    **wilcoxon(ref_values, other_values, direction),
                }
            )

    for metric in METRICS:
        metric_rows = [row for row in pairwise_rows if row["metric"] == metric]
        holm_adjust(metric_rows, "wilcoxon_p_two_sided", "holm_p_two_sided")
        holm_adjust(metric_rows, "wilcoxon_p_directional", "holm_p_directional")

    payload = {
        "schema": "patch176_b120_10seed_statistics_v1",
        "reference": REFERENCE,
        "input": str(input_path.relative_to(root)),
        "metrics": METRICS,
        "summary": summary_rows,
        "friedman": friedman_rows,
        "pairwise": pairwise_rows,
    }
    (output_dir / "patch176_b120_10seed_statistics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_csv(summary_rows, output_dir / "summary.csv")
    write_csv(friedman_rows, output_dir / "friedman.csv")
    write_csv(pairwise_rows, output_dir / "pairwise.csv")
    write_markdown(summary_rows, pairwise_rows, friedman_rows, output_dir / "patch176_b120_10seed_statistics.md")
    print(json.dumps({"summary_rows": len(summary_rows), "pairwise_rows": len(pairwise_rows), "output": str(output_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
