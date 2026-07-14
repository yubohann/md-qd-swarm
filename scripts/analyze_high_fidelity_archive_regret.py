"""Estimate high-fidelity archive-regret proxies from official-driver runs.

This script is intentionally conservative.  It does not claim access to the
true high-fidelity optimum.  Instead, for each seed it builds an observable
reference archive from the union of available official-driver candidate pools,
then decomposes each algorithm's regret against that union archive.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from mdqd.io import read_json, write_json


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-glob",
        action="append",
        default=None,
        help="Glob(s) pointing to official-driver evaluation JSONL files.",
    )
    parser.add_argument("--output-dir", default="paper_notes/high_fidelity_archive_regret")
    parser.add_argument("--bins", type=int, default=6)
    parser.add_argument("--top-k", type=int, default=5)
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _cell_id(record: dict[str, Any], bins: int) -> str:
    descriptor = record.get("descriptor") or {}
    values = descriptor.get("values") if isinstance(descriptor, dict) else None
    if not values:
        metrics = record.get("metrics") or {}
        values = [
            metrics.get("formation_compactness", 0.5),
            metrics.get("search_dispersion", 0.5),
            metrics.get("communication_load", 0.5),
            metrics.get("path_aggressiveness", 0.5),
        ]
    coords = []
    for value in values:
        clipped = max(0.0, min(1.0, float(value)))
        coords.append(str(min(bins - 1, int(math.floor(clipped * bins)))))
    return "_".join(coords)


def _seed_from_path(path: Path) -> int | None:
    match = re.search(r"_s(\d+)(?:__|\\|/|$)", str(path.parent))
    return int(match.group(1)) if match else None


def _is_portfolio_component_path(path: Path) -> bool:
    """Return true for child runs emitted by run_portfolio_official_search."""

    parent_name = path.parent.name
    if "__" not in parent_name:
        return False
    base_name = parent_name.split("__", 1)[0]
    base_dir = path.parent.parent / base_name
    return (base_dir / "component_runs.json").exists()


def _algorithm_from_path(path: Path, records: list[dict[str, Any]]) -> str:
    summary_path = path.parent / "run_summary.json"
    if summary_path.exists():
        summary = read_json(summary_path)
        if summary.get("algorithm"):
            algorithm = str(summary["algorithm"])
            config_path = path.parent / "run_config.json"
            if algorithm == "md_qd_swarm" and config_path.exists():
                config = read_json(config_path)
                mode = str(config.get("algorithm", {}).get("official_alignment_mode", "quality"))
                if mode not in {"", "quality", "none", "local_quality"}:
                    return f"{algorithm}:{mode}"
            return algorithm
    name = path.parent.name
    if "_random_" in name:
        return "random"
    if "_mdqd_" in name or "_md_qd_" in name:
        return "md_qd_swarm"
    if records:
        return str(records[0].get("source", "unknown"))
    return "unknown"


def _archive_from_records(records: list[dict[str, Any]], bins: int) -> dict[str, dict[str, Any]]:
    archive: dict[str, dict[str, Any]] = {}
    for record in records:
        cell = _cell_id(record, bins)
        quality = float(record.get("quality", 0.0))
        if cell not in archive or quality > float(archive[cell].get("quality", 0.0)):
            archive[cell] = record
    return archive


def _mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def _stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))


def _ranking_regret(records: list[dict[str, Any]], top_k: int) -> dict[str, float]:
    if not records:
        return {
            "best_official_likelihood": 0.0,
            "prior_top1_regret": 0.0,
            "prior_topk_regret": 0.0,
            "prior_top1_victim_regret": 0.0,
            "prior_topk_victim_regret": 0.0,
        }
    best_likelihood = max(float((row.get("metrics") or {}).get("official_likelihood", 0.0)) for row in records)
    best_victim = max(float((row.get("metrics") or {}).get("official_victim_found_rate", 0.0)) for row in records)
    ranked = sorted(records, key=lambda row: float(row.get("sarenv_official_prior_score", 0.0)), reverse=True)
    top1 = ranked[:1]
    topk = ranked[: max(1, top_k)]
    top1_like = max(float((row.get("metrics") or {}).get("official_likelihood", 0.0)) for row in top1)
    topk_like = max(float((row.get("metrics") or {}).get("official_likelihood", 0.0)) for row in topk)
    top1_victim = max(float((row.get("metrics") or {}).get("official_victim_found_rate", 0.0)) for row in top1)
    topk_victim = max(float((row.get("metrics") or {}).get("official_victim_found_rate", 0.0)) for row in topk)
    return {
        "best_official_likelihood": best_likelihood,
        "prior_top1_regret": max(0.0, best_likelihood - top1_like),
        "prior_topk_regret": max(0.0, best_likelihood - topk_like),
        "prior_top1_victim_regret": max(0.0, best_victim - top1_victim),
        "prior_topk_victim_regret": max(0.0, best_victim - topk_victim),
    }


def _audit_row(run: dict[str, Any], ideal_archive: dict[str, dict[str, Any]], bins: int, top_k: int) -> dict[str, Any]:
    records = run["records"]
    archive = _archive_from_records(records, bins)
    ideal_qd = sum(float(row.get("quality", 0.0)) for row in ideal_archive.values())
    run_qd = sum(float(row.get("quality", 0.0)) for row in archive.values())
    coverage_regret = 0.0
    cell_quality_regret = 0.0
    missing_cells = 0
    for cell, ideal_record in ideal_archive.items():
        ideal_quality = float(ideal_record.get("quality", 0.0))
        if cell not in archive:
            missing_cells += 1
            coverage_regret += ideal_quality
        else:
            cell_quality_regret += max(0.0, ideal_quality - float(archive[cell].get("quality", 0.0)))
    ranking = _ranking_regret(records, top_k)
    non_elite_fraction = 1.0 - (len(archive) / max(1, len(records)))
    return {
        "algorithm": run["algorithm"],
        "seed": run["seed"],
        "run_dir": run["run_dir"],
        "evaluations": len(records),
        "archive_cells": len(archive),
        "ideal_cells": len(ideal_archive),
        "missing_ideal_cells": missing_cells,
        "qd_h_observable": run_qd,
        "qd_h_observable_star": ideal_qd,
        "regret_qd_observable": max(0.0, ideal_qd - run_qd),
        "coverage_regret": coverage_regret,
        "cell_quality_regret": cell_quality_regret,
        "promotion_regret_proxy": non_elite_fraction,
        **ranking,
    }


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["algorithm"])].append(row)
    numeric_fields = [
        "evaluations",
        "archive_cells",
        "ideal_cells",
        "missing_ideal_cells",
        "qd_h_observable",
        "qd_h_observable_star",
        "regret_qd_observable",
        "coverage_regret",
        "cell_quality_regret",
        "promotion_regret_proxy",
        "best_official_likelihood",
        "prior_top1_regret",
        "prior_topk_regret",
        "prior_top1_victim_regret",
        "prior_topk_victim_regret",
    ]
    summaries = []
    for algorithm, items in sorted(grouped.items()):
        summary: dict[str, Any] = {"algorithm": algorithm, "run_count": len(items)}
        for field in numeric_fields:
            values = [float(item.get(field, 0.0)) for item in items]
            summary[f"{field}_mean"] = _mean(values)
            summary[f"{field}_std"] = _stdev(values)
        summaries.append(summary)
    return summaries


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    input_globs = report.get("inputs", {}).get("input_glob", [])
    input_note = ", ".join(f"`{item}`" for item in input_globs) if input_globs else "`unknown`"
    lines = [
        "# High-Fidelity Archive-Regret Proxy",
        "",
        "This audit builds an observable high-fidelity reference archive from the union of available official-driver candidate pools for each seed.",
        "It is a proxy for `Regret_QD(B)`, not a claim that the true high-fidelity optimum has been found.",
        "",
        f"Input globs: {input_note}.",
        "",
        "## Aggregate",
        "",
        "| Algorithm | Runs | QD_H(A_B) | QD_H(A*_obs) | Regret_QD obs | Coverage regret | Cell-quality regret | Promotion proxy | Prior top-1 regret | Prior top-k regret |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["aggregate"]:
        lines.append(
            f"| {row['algorithm']} | {row['run_count']} | "
            f"{float(row['qd_h_observable_mean']):.4f} +/- {float(row['qd_h_observable_std']):.4f} | "
            f"{float(row['qd_h_observable_star_mean']):.4f} | "
            f"{float(row['regret_qd_observable_mean']):.4f} | "
            f"{float(row['coverage_regret_mean']):.4f} | "
            f"{float(row['cell_quality_regret_mean']):.4f} | "
            f"{float(row['promotion_regret_proxy_mean']):.4f} | "
            f"{float(row['prior_top1_regret_mean']):.6f} | "
            f"{float(row['prior_topk_regret_mean']):.6f} |"
        )
    lines.extend(
        [
            "",
            "## Per-Run Rows",
            "",
            "| Algorithm | Seed | Cells | Ideal cells | Missing cells | Regret_QD obs | Coverage regret | Cell regret | Prior top-1 regret |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in sorted(report["rows"], key=lambda item: (item["seed"], item["algorithm"])):
        lines.append(
            f"| {row['algorithm']} | {row['seed']} | {row['archive_cells']} | {row['ideal_cells']} | "
            f"{row['missing_ideal_cells']} | {float(row['regret_qd_observable']):.4f} | "
            f"{float(row['coverage_regret']):.4f} | {float(row['cell_quality_regret']):.4f} | "
            f"{float(row['prior_top1_regret']):.6f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation Guard",
            "",
            "- This is driven only by the configured official-driver candidate pools above.",
            "- The reference archive is observable-only: it uses the union of candidates already evaluated under the official driver.",
            "- Larger official-driver matrices should reduce the uncertainty of this regret estimate before it becomes a central result.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    input_globs = args.input_glob or ["results/patch26_sarenv_official_outer_*_b18_s*/evaluations.jsonl"]
    runs = []
    for pattern in input_globs:
        for path in sorted(root.glob(pattern)):
            if _is_portfolio_component_path(path):
                continue
            records = _read_jsonl(path)
            if not records:
                continue
            runs.append(
                {
                    "run_dir": str(path.parent),
                    "path": str(path),
                    "seed": _seed_from_path(path),
                    "algorithm": _algorithm_from_path(path, records),
                    "records": records,
                }
            )
    by_seed: dict[int | None, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        by_seed[run["seed"]].append(run)
    rows: list[dict[str, Any]] = []
    for seed, seed_runs in sorted(by_seed.items(), key=lambda item: (-1 if item[0] is None else int(item[0]))):
        union_records = [record for run in seed_runs for record in run["records"]]
        ideal_archive = _archive_from_records(union_records, args.bins)
        for run in seed_runs:
            rows.append(_audit_row(run, ideal_archive, args.bins, args.top_k))
    report = {
        "schema": "md_qd_swarm_high_fidelity_archive_regret_proxy_v1",
        "inputs": {
            "input_glob": input_globs,
            "bins": args.bins,
            "top_k": args.top_k,
        },
        "rows": rows,
        "aggregate": _aggregate(rows),
        "limits": [
            "Observable union archive only; not the true high-fidelity optimum.",
            "The official-driver matrix covers only the algorithms and seeds supplied through --input-glob.",
            "Promotion regret is approximated by non-elite official evaluations and cheap-prior rank regret.",
        ],
    }
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "high_fidelity_archive_regret.json", report)
    _write_csv(rows, output_dir / "high_fidelity_archive_regret_rows.csv")
    _write_csv(report["aggregate"], output_dir / "high_fidelity_archive_regret_aggregate.csv")
    _write_markdown(report, output_dir / "high_fidelity_archive_regret.md")
    print({"output_dir": str(output_dir), "runs": len(runs), "rows": len(rows)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
