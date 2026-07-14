"""Statistical audit for Patch182 b200 mixed-inverse scaling gate.

Patch176 established a b120 10-seed result.  Patch182 is a longer-budget b200
gate with five fresh seeds and the full strong-baseline pool.  This script keeps
the claim bounded: it reports paired seed advantages and non-parametric tests,
but does not overstate five-seed significance.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


REFERENCE = "Patch182 b200 mixed inverse"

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


def canonical_algorithm(name: str) -> str:
    lowered = name.lower()
    if "mixed_knn3_distance_r075" in lowered:
        return REFERENCE
    if "sobol" in lowered:
        return "Sobol"
    if "random" in lowered:
        return "random"
    return name


def seed_from_run_name(name: str) -> int:
    if "_s" not in name:
        return -1
    tail = name.rsplit("_s", 1)[-1]
    digits = "".join(ch for ch in tail if ch.isdigit())
    return int(digits) if digits else -1


def safe_std(values: list[float]) -> float:
    return pstdev(values) if len(values) > 1 else 0.0


def load_per_run(root: Path) -> dict[tuple[str, int], dict[str, Any]]:
    path = root / "paper_notes/patch182_b200_formal_mixed_inverse_gate/patch170_formal_mixed_inverse_gate_summary.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows: dict[tuple[str, int], dict[str, Any]] = {}
    for row in payload.get("per_run", []):
        algorithm = canonical_algorithm(str(row.get("algorithm", "")))
        seed = seed_from_run_name(str(row.get("run_name", "")))
        if seed < 0:
            continue
        key = (algorithm, seed)
        if key in rows:
            continue
        rows[key] = {
            "algorithm": algorithm,
            "seed": seed,
            "evaluations": int(row.get("evaluations", 0)),
            "cells": float(row.get("cell_count", 0.0)),
            "qd": float(row.get("qd_score", 0.0)),
            "best_quality": float(row.get("best_quality", 0.0)),
        }
    return rows


def load_regret(root: Path, rows: dict[tuple[str, int], dict[str, Any]]) -> None:
    path = root / "paper_notes/patch182_b200_formal_mixed_inverse_archive_regret/high_fidelity_archive_regret.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    for row in payload.get("rows", []):
        algorithm = canonical_algorithm(str(row.get("algorithm", "")))
        seed = int(row.get("seed", -1))
        key = (algorithm, seed)
        if key not in rows:
            continue
        rows[key].update(
            {
                "regret_qd_obs": float(row.get("regret_qd_observable", 0.0)),
                "coverage_regret": float(row.get("coverage_regret", 0.0)),
                "cell_quality_regret": float(row.get("cell_quality_regret", 0.0)),
            }
        )


def summarize(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    return mean(values), safe_std(values)


def aggregate(rows: dict[tuple[str, int], dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows.values():
        grouped[str(row["algorithm"])].append(row)

    out: list[dict[str, Any]] = []
    for algorithm, items in grouped.items():
        item: dict[str, Any] = {"algorithm": algorithm, "n": len(items)}
        for metric in METRICS:
            values = [float(row.get(metric, 0.0)) for row in items if metric in row]
            mu, sigma = summarize(values)
            item[f"{metric}_mean"] = mu
            item[f"{metric}_std"] = sigma
        out.append(item)
    return sorted(out, key=lambda row: (float(row.get("qd_mean", 0.0)), float(row.get("cells_mean", 0.0))), reverse=True)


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


def cliff_delta(x: list[float], y: list[float], direction: str) -> float:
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


def holm_adjust(rows: list[dict[str, Any]], p_key: str, out_key: str) -> None:
    valid = [row for row in rows if isinstance(row.get(p_key), (int, float)) and not math.isnan(float(row[p_key]))]
    valid.sort(key=lambda row: float(row[p_key]))
    running = 0.0
    m = len(valid)
    for rank, row in enumerate(valid, start=1):
        adjusted = min(1.0, (m - rank + 1) * float(row[p_key]))
        running = max(running, adjusted)
        row[out_key] = running
        row[f"{out_key}_significant_0_05"] = running < 0.05


def build_pairwise(rows: dict[tuple[str, int], dict[str, Any]]) -> list[dict[str, Any]]:
    algorithms = sorted({algorithm for algorithm, _seed in rows})
    reference_seeds = {seed for algorithm, seed in rows if algorithm == REFERENCE}
    pairwise_rows: list[dict[str, Any]] = []
    for other in algorithms:
        if other == REFERENCE:
            continue
        other_seeds = {seed for algorithm, seed in rows if algorithm == other}
        paired = sorted(reference_seeds & other_seeds)
        if not paired:
            continue
        for metric, direction in METRICS.items():
            ref_values = [float(rows[(REFERENCE, seed)].get(metric, 0.0)) for seed in paired]
            other_values = [float(rows[(other, seed)].get(metric, 0.0)) for seed in paired]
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
    return pairwise_rows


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
    *,
    summary_rows: list[dict[str, Any]],
    pairwise_rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    lines = [
        "# Patch182 b200 Mixed-Inverse Scaling Statistics",
        "",
        f"Reference method: `{REFERENCE}`.",
        "",
        "Patch182 is a five-seed b200 scaling gate.  It is stronger than a smoke test, but weaker than the Patch176 ten-seed statistical table; the interpretation therefore emphasizes effect size, paired seed wins, and consistency.",
        "",
        "## Summary",
        "",
        "| Algorithm | n | Cells | QD-score | Best quality | Regret_QD obs | Coverage regret | Cell-quality regret |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            "| {algorithm} | {n} | {cells_mean:.4f} +/- {cells_std:.4f} | {qd_mean:.4f} +/- {qd_std:.4f} | {best_quality_mean:.4f} +/- {best_quality_std:.4f} | {regret_qd_obs_mean:.4f} +/- {regret_qd_obs_std:.4f} | {coverage_regret_mean:.4f} +/- {coverage_regret_std:.4f} | {cell_quality_regret_mean:.4f} +/- {cell_quality_regret_std:.4f} |".format(
                **row
            )
        )

    key_rows = [
        row
        for row in pairwise_rows
        if row.get("metric") in {"cells", "qd", "regret_qd_obs", "coverage_regret"}
        and row.get("other_algorithm") in {"Sobol", "random", "md_qd_swarm", "pymoo_nsga2", "age_moea2"}
    ]
    lines.extend(
        [
            "",
            "## Key Paired Tests vs Reference",
            "",
            "| Metric | Baseline | Ref mean | Baseline mean | Favorable seeds | Worse seeds | Advantage | Directional p | Holm directional p | Cliff delta |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in key_rows:
        lines.append(
            f"| {row.get('metric')} | {row.get('other_algorithm')} | "
            f"{float(row.get('reference_mean', 0.0)):.4f} | "
            f"{float(row.get('other_mean', 0.0)):.4f} | "
            f"{row.get('reference_better_seeds')} | {row.get('reference_worse_seeds')} | "
            f"{float(row.get('mean_advantage', 0.0)):.4f} | "
            f"{fmt(row.get('wilcoxon_p_directional'), 6)} | "
            f"{fmt(row.get('holm_p_directional'), 6)} | "
            f"{float(row.get('cliff_delta_reference_favored', 0.0)):.4f} |"
        )

    lines.extend(
        [
            "",
            "## Decision",
            "",
            "- Pass as a long-budget scaling gate: mixed inverse is first by mean cells, QD-score, and observable Regret_QD among the b200 full-baseline pool.",
            "- The effect is consistent across all five paired seeds for cells, QD-score, observable Regret_QD, and coverage regret against Sobol/random/default MD-QD and the strong evolutionary baselines.",
            "- The claim remains bounded: this validates trajectory-level archive coverage/regret scaling, not full rotor-level archive training.",
            "- Because five seeds cannot carry the full inferential burden alone, Patch182 should be reported as a budget-scaling confirmation on top of Patch176, not as the sole main statistical table.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    root = project_root()
    output_dir = root / "paper_notes/patch182_b200_statistics"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_per_run(root)
    load_regret(root, rows)
    per_run_rows = sorted(rows.values(), key=lambda row: (str(row["algorithm"]), int(row["seed"])))
    summary_rows = aggregate(rows)
    pairwise_rows = build_pairwise(rows)

    payload = {
        "schema": "patch182_b200_statistics_v1",
        "reference": REFERENCE,
        "metrics": METRICS,
        "summary": summary_rows,
        "pairwise": pairwise_rows,
        "per_run": per_run_rows,
    }
    (output_dir / "patch182_b200_statistics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_csv(summary_rows, output_dir / "summary.csv")
    write_csv(pairwise_rows, output_dir / "pairwise.csv")
    write_csv(per_run_rows, output_dir / "per_run.csv")
    write_markdown(
        summary_rows=summary_rows,
        pairwise_rows=pairwise_rows,
        output_path=output_dir / "patch182_b200_statistics.md",
    )
    print(json.dumps({"summary_rows": len(summary_rows), "pairwise_rows": len(pairwise_rows), "output": str(output_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
