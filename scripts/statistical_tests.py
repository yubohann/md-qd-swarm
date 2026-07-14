"""Run reviewer-facing statistical tests for multi-seed paper results."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from mdqd.io import read_json, write_json


METRICS = [
    "archive_cell_count",
    "qd_score",
    "best_quality",
    "best_success_rate",
    "best_constraint_violation",
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-prefix", required=True)
    parser.add_argument("--baseline", default="md_qd_swarm")
    parser.add_argument("--output-dir", default="paper_notes")
    parser.add_argument("--min-paired-seeds", type=int, default=5)
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _infer_seed(name: str, config: dict[str, Any]) -> int | None:
    if "seed" in config:
        try:
            return int(config["seed"])
        except (TypeError, ValueError):
            pass
    marker = "_s"
    if marker not in name:
        return None
    tail = name.rsplit(marker, 1)[-1]
    digits = ""
    for char in tail:
        if char.isdigit():
            digits += char
        else:
            break
    return int(digits) if digits else None


def _load_rows(root: Path, suite_prefix: str) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(root.glob("results/*/summary_compact.json")):
        run_dir = path.parent
        if suite_prefix not in run_dir.name or "_ablation_" in run_dir.name:
            continue
        config_path = run_dir / "run_config.json"
        if not config_path.exists():
            continue
        config = read_json(config_path)
        summary = read_json(path)
        best = summary.get("best_candidates") or []
        row = {
            "run_name": run_dir.name,
            "evaluator": str(config.get("evaluator", "proxy")),
            "algorithm": str(config.get("algorithm", {}).get("name", run_dir.name)),
            "backend": str(config.get("algorithm", {}).get("backend", "local")),
            "seed": _infer_seed(run_dir.name, config),
            "archive_cell_count": _safe_float(summary.get("archive_cell_count", 0.0)),
            "qd_score": _safe_float(summary.get("qd_score", 0.0)),
            "best_quality": _safe_float(best[0].get("quality") if best else 0.0),
            "best_success_rate": _safe_float(best[0].get("success_rate") if best else 0.0),
            "best_constraint_violation": _safe_float(best[0].get("constraint_violation") if best else 0.0),
        }
        if row["seed"] is not None:
            rows.append(row)
    return rows


def _std(values: list[float]) -> float:
    return stdev(values) if len(values) > 1 else 0.0


def _a12(x: list[float], y: list[float]) -> float:
    """Vargha-Delaney A12: probability that x is larger than y."""

    if not x or not y:
        return float("nan")
    wins = 0.0
    for xv in x:
        for yv in y:
            if xv > yv:
                wins += 1.0
            elif xv == yv:
                wins += 0.5
    return wins / (len(x) * len(y))


def _wilcoxon(x: list[float], y: list[float]) -> dict[str, Any]:
    try:
        from scipy.stats import wilcoxon

        if len(x) < 2 or all(abs(a - b) < 1e-12 for a, b in zip(x, y)):
            return {"statistic": 0.0, "p_value": 1.0, "ok": True, "note": "all ties or too few samples"}
        result = wilcoxon(x, y, zero_method="wilcox", correction=False, alternative="two-sided", mode="auto")
        return {"statistic": float(result.statistic), "p_value": float(result.pvalue), "ok": True}
    except Exception as exc:
        return {"statistic": None, "p_value": None, "ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _friedman(groups: dict[str, list[float]]) -> dict[str, Any]:
    try:
        from scipy.stats import friedmanchisquare

        eligible = {key: value for key, value in groups.items() if len(value) >= 2}
        if len(eligible) < 3:
            return {"ok": False, "error": "fewer than 3 algorithms"}
        result = friedmanchisquare(*eligible.values())
        return {"ok": True, "statistic": float(result.statistic), "p_value": float(result.pvalue), "algorithms": list(eligible)}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _holm(pairs: list[dict[str, Any]]) -> None:
    valid = [item for item in pairs if isinstance(item.get("p_value"), (int, float)) and not math.isnan(float(item["p_value"]))]
    ordered = sorted(valid, key=lambda item: float(item["p_value"]))
    m = len(ordered)
    running = 0.0
    for rank, item in enumerate(ordered, start=1):
        adjusted = min(1.0, (m - rank + 1) * float(item["p_value"]))
        running = max(running, adjusted)
        item["holm_p_value"] = running
        item["holm_significant_0_05"] = running < 0.05


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# MD-QD-Swarm Statistical Tests",
        "",
        f"Suite: `{report['suite_prefix']}`",
        f"Reference algorithm: `{report['baseline']}`",
        "",
        "## Friedman Tests",
        "",
        "| Evaluator | Metric | Statistic | p-value | Algorithms |",
        "|---|---|---:|---:|---|",
    ]
    for item in report["friedman"]:
        lines.append(
            f"| {item['evaluator']} | {item['metric']} | {item.get('statistic')} | "
            f"{item.get('p_value')} | {', '.join(item.get('algorithms', []))} |"
        )
    lines.extend(
        [
            "",
            "## Pairwise Wilcoxon vs Reference",
            "",
            "| Evaluator | Metric | Other | Paired seeds | Ref mean | Other mean | Diff | p | Holm p | A12(ref>other) | Significant |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for item in report["pairwise"]:
        lines.append(
            f"| {item['evaluator']} | {item['metric']} | {item['other_algorithm']} | {item['paired_seed_count']} | "
            f"{item['baseline_mean']:.4f} | {item['other_mean']:.4f} | {item['mean_diff']:.4f} | "
            f"{item.get('p_value')} | {item.get('holm_p_value')} | {item['a12_baseline_greater']:.4f} | "
            f"{item.get('holm_significant_0_05', False)} |"
        )
    lines.extend(
        [
            "",
            "Notes:",
            "",
            "- A12 > 0.5 favors the reference algorithm; A12 < 0.5 favors the compared algorithm.",
            "- Holm correction is applied within the reported pairwise family.",
            "- These tests are descriptive audit evidence. They do not compensate for scaffold-grade baselines or local-adapter caveats.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _load_rows(root, args.suite_prefix)

    by_eval_algo_seed: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in rows:
        by_eval_algo_seed[(row["evaluator"], row["algorithm"], int(row["seed"]))] = row

    evaluators = sorted({row["evaluator"] for row in rows})
    algorithms = sorted({row["algorithm"] for row in rows})
    friedman_rows = []
    pairwise_rows = []

    for evaluator in evaluators:
        seeds_by_alg = {
            alg: sorted({int(row["seed"]) for row in rows if row["evaluator"] == evaluator and row["algorithm"] == alg})
            for alg in algorithms
        }
        common_all = sorted(set.intersection(*(set(v) for v in seeds_by_alg.values() if v))) if seeds_by_alg else []
        for metric in METRICS:
            groups = {}
            for alg in algorithms:
                seeds = common_all
                values = [
                    float(by_eval_algo_seed[(evaluator, alg, seed)][metric])
                    for seed in seeds
                    if (evaluator, alg, seed) in by_eval_algo_seed
                ]
                if len(values) == len(seeds) and values:
                    groups[alg] = values
            result = _friedman(groups)
            result.update({"evaluator": evaluator, "metric": metric, "seed_count": len(common_all)})
            friedman_rows.append(result)

        for other in algorithms:
            if other == args.baseline:
                continue
            for metric in METRICS:
                paired = sorted(
                    set(seeds_by_alg.get(args.baseline, []))
                    & set(seeds_by_alg.get(other, []))
                )
                if len(paired) < args.min_paired_seeds:
                    continue
                baseline_values = [float(by_eval_algo_seed[(evaluator, args.baseline, seed)][metric]) for seed in paired]
                other_values = [float(by_eval_algo_seed[(evaluator, other, seed)][metric]) for seed in paired]
                test = _wilcoxon(baseline_values, other_values)
                pairwise_rows.append(
                    {
                        "evaluator": evaluator,
                        "metric": metric,
                        "baseline_algorithm": args.baseline,
                        "other_algorithm": other,
                        "paired_seed_count": len(paired),
                        "baseline_mean": mean(baseline_values),
                        "baseline_std": _std(baseline_values),
                        "other_mean": mean(other_values),
                        "other_std": _std(other_values),
                        "mean_diff": mean(baseline_values) - mean(other_values),
                        "a12_baseline_greater": _a12(baseline_values, other_values),
                        **test,
                    }
                )
    _holm(pairwise_rows)

    report = {
        "schema": "md_qd_swarm_statistical_tests_v1",
        "suite_prefix": args.suite_prefix,
        "baseline": args.baseline,
        "run_count": len(rows),
        "metrics": METRICS,
        "friedman": friedman_rows,
        "pairwise": pairwise_rows,
    }
    write_json(output_dir / "paper_statistical_tests.json", report)
    _write_csv(pairwise_rows, output_dir / "paper_pairwise_wilcoxon.csv")
    _write_csv(friedman_rows, output_dir / "paper_friedman_tests.csv")
    _write_markdown(report, output_dir / "paper_statistical_tests.md")
    print({"runs": len(rows), "pairwise": len(pairwise_rows), "friedman": len(friedman_rows), "md": str(output_dir / "paper_statistical_tests.md")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
