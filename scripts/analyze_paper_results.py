"""Aggregate multi-seed paper results into publication-facing tables."""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from mdqd.io import read_json, write_json


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-prefix", default=None, help="Only include result directories whose name contains this text.")
    parser.add_argument("--output-dir", default="paper_notes")
    parser.add_argument("--min-seeds", type=int, default=3)
    parser.add_argument("--include-ablation", action="store_true")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _std(values: list[float]) -> float:
    return stdev(values) if len(values) > 1 else 0.0


def _run_name(path: Path) -> str:
    return path.parent.name


def _infer_seed(name: str, config: dict[str, Any]) -> int | None:
    if "seed" in config:
        try:
            return int(config["seed"])
        except (TypeError, ValueError):
            pass
    match = re.search(r"_s(\d+)(?:$|_)", name)
    return int(match.group(1)) if match else None


def _load_summary(path: Path) -> dict[str, Any] | None:
    run_dir = path.parent
    config_path = run_dir / "run_config.json"
    if not config_path.exists():
        return None
    config = read_json(config_path)
    summary = read_json(path)
    name = run_dir.name
    best = summary.get("best_candidates") or []
    best_quality = _safe_float(best[0].get("quality") if best else 0.0)
    return {
        "run_name": name,
        "run_dir": str(run_dir),
        "algorithm": str(config.get("algorithm", {}).get("name", summary.get("algorithm", name))),
        "backend": str(config.get("algorithm", {}).get("backend", "local")),
        "evaluator": str(config.get("evaluator", "proxy")),
        "fidelity": str(config.get("fidelity", {}).get("initial", "F0_proxy")),
        "seed": _infer_seed(name, config),
        "budget": int(config.get("algorithm", {}).get("budget", summary.get("evaluations", 0)) or summary.get("evaluations", 0)),
        "evaluations": int(summary.get("evaluations", 0)),
        "archive_cell_count": int(summary.get("archive_cell_count", 0)),
        "archive_coverage": _safe_float(summary.get("archive_coverage", 0.0)),
        "qd_score": _safe_float(summary.get("qd_score", 0.0)),
        "best_quality": best_quality,
        "best_success_rate": _safe_float(best[0].get("success_rate") if best else 0.0),
        "best_coverage_rate": _safe_float(best[0].get("coverage_rate") if best else 0.0),
        "best_constraint_violation": _safe_float(best[0].get("constraint_violation") if best else 0.0),
    }


def _collect(root: Path, suite_prefix: str | None, *, include_ablation: bool) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(root.glob("results/*/summary_compact.json")):
        name = _run_name(path)
        if suite_prefix and suite_prefix not in name:
            continue
        if not include_ablation and "_ablation_" in name:
            continue
        item = _load_summary(path)
        if item is not None:
            rows.append(item)
    return rows


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (row["evaluator"], row["fidelity"], row["algorithm"], row["backend"])
        grouped[key].append(row)
    aggregates = []
    for (evaluator, fidelity, algorithm, backend), items in grouped.items():
        seeds = sorted({item["seed"] for item in items if item["seed"] is not None})
        aggregates.append(
            {
                "evaluator": evaluator,
                "fidelity": fidelity,
                "algorithm": algorithm,
                "backend": backend,
                "runs": len(items),
                "seeds": seeds,
                "seed_count": len(seeds),
                "evaluations_mean": mean([float(item["evaluations"]) for item in items]),
                "archive_cells_mean": mean([float(item["archive_cell_count"]) for item in items]),
                "archive_cells_std": _std([float(item["archive_cell_count"]) for item in items]),
                "coverage_mean": mean([float(item["archive_coverage"]) for item in items]),
                "coverage_std": _std([float(item["archive_coverage"]) for item in items]),
                "qd_score_mean": mean([float(item["qd_score"]) for item in items]),
                "qd_score_std": _std([float(item["qd_score"]) for item in items]),
                "best_quality_mean": mean([float(item["best_quality"]) for item in items]),
                "best_quality_std": _std([float(item["best_quality"]) for item in items]),
                "best_success_rate_mean": mean([float(item["best_success_rate"]) for item in items]),
                "best_constraint_violation_mean": mean([float(item["best_constraint_violation"]) for item in items]),
            }
        )
    return sorted(aggregates, key=lambda item: (item["evaluator"], -float(item["qd_score_mean"])))


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _fmt(mean_value: float, std_value: float) -> str:
    return f"{mean_value:.4f} +/- {std_value:.4f}"


def _write_markdown(aggregates: list[dict[str, Any]], output: Path, *, suite_prefix: str | None, min_seeds: int) -> None:
    lines = [
        "# MD-QD-Swarm Aggregated Paper Results",
        "",
        f"Suite filter: `{suite_prefix or 'all'}`",
        "",
        "| Evaluator | Algorithm | Backend | Seeds | Cells | QD-score | Best quality | Best success | Violation |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in aggregates:
        seed_note = str(item["seed_count"])
        if int(item["seed_count"]) < min_seeds:
            seed_note += " *"
        lines.append(
            f"| {item['evaluator']} | {item['algorithm']} | {item['backend']} | {seed_note} | "
            f"{_fmt(float(item['archive_cells_mean']), float(item['archive_cells_std']))} | "
            f"{_fmt(float(item['qd_score_mean']), float(item['qd_score_std']))} | "
            f"{_fmt(float(item['best_quality_mean']), float(item['best_quality_std']))} | "
            f"{float(item['best_success_rate_mean']):.4f} | "
            f"{float(item['best_constraint_violation_mean']):.4f} |"
        )
    lines.extend(
        [
            "",
            "Notes:",
            "",
            f"- `*` means fewer than `{min_seeds}` seeds; do not use as final paper evidence.",
            "- Local scaffold baselines and public-benchmark fallback adapters are separated from `pymoo` rows by the Backend column.",
            "- This table is an experiment audit table. Paper claims still require the benchmark/backend caveats to be stated honestly.",
        ]
    )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _collect(root, args.suite_prefix, include_ablation=args.include_ablation)
    aggregates = _aggregate(rows)
    payload = {
        "schema": "md_qd_swarm_aggregated_results_v1",
        "suite_prefix": args.suite_prefix,
        "include_ablation": bool(args.include_ablation),
        "run_count": len(rows),
        "aggregate_count": len(aggregates),
        "rows": rows,
        "aggregates": aggregates,
    }
    write_json(output_dir / "paper_result_aggregate.json", payload)
    _write_csv(rows, output_dir / "paper_result_runs.csv")
    _write_csv(aggregates, output_dir / "paper_result_aggregate.csv")
    _write_markdown(aggregates, output_dir / "paper_result_aggregate.md", suite_prefix=args.suite_prefix, min_seeds=args.min_seeds)
    print({"runs": len(rows), "aggregates": len(aggregates), "md": str(output_dir / "paper_result_aggregate.md")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
