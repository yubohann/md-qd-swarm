"""Attribute fixed-budget portfolio archive gains to MD-QD and intensifier components."""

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
        required=True,
        help="Glob(s) pointing to portfolio evaluations.jsonl files.",
    )
    parser.add_argument("--output-dir", default="paper_notes/patch82_portfolio_component_attribution")
    parser.add_argument("--bins", type=int, default=6)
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
    coords: list[str] = []
    for value in values:
        clipped = max(0.0, min(1.0, float(value)))
        coords.append(str(min(bins - 1, int(math.floor(clipped * bins)))))
    return "_".join(coords)


def _archive(records: list[dict[str, Any]], bins: int) -> dict[str, dict[str, Any]]:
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
    mu = _mean(values)
    return math.sqrt(sum((value - mu) ** 2 for value in values) / (len(values) - 1))


def _seed_from_name(path: Path) -> int | None:
    match = re.search(r"_s(\d+)(?:$|__)", path.parent.name)
    return int(match.group(1)) if match else None


def _is_portfolio_component_path(path: Path) -> bool:
    parent_name = path.parent.name
    if "__" not in parent_name:
        return False
    base_name = parent_name.split("__", 1)[0]
    return (path.parent.parent / base_name / "component_runs.json").exists()


def _algorithm_from_run(run_dir: Path) -> str:
    config_path = run_dir / "run_config.json"
    if config_path.exists():
        config = read_json(config_path)
        return str(config.get("algorithm", {}).get("name", run_dir.name))
    summary_path = run_dir / "run_summary.json"
    if summary_path.exists():
        summary = read_json(summary_path)
        return str(summary.get("algorithm", run_dir.name))
    return run_dir.name


def _component(record: dict[str, Any]) -> str:
    component = str(record.get("portfolio_component") or record.get("source") or "unknown")
    if component.startswith("mdqd_scout_refine"):
        return "mdqd_scout_refine"
    if component.startswith("pymoo_age2"):
        return "pymoo_age2"
    return component.split(":", 1)[0]


def _safe_max_record(records: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    if not records:
        return None
    if key == "official_likelihood":
        return max(records, key=lambda row: float((row.get("metrics") or {}).get("official_likelihood", 0.0)))
    return max(records, key=lambda row: float(row.get(key, 0.0)))


def _row(path: Path, bins: int) -> dict[str, Any]:
    run_dir = path.parent
    records = _read_jsonl(path)
    by_component: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_component[_component(record)].append(record)

    component_runs = {}
    component_path = run_dir / "component_runs.json"
    if component_path.exists():
        component_runs = read_json(component_path)

    merged_archive = _archive(records, bins)
    component_archives = {
        component: _archive(items, bins) for component, items in by_component.items()
    }
    component_cells = {
        component: set(archive.keys()) for component, archive in component_archives.items()
    }
    mdqd_cells = component_cells.get("mdqd_scout_refine", set())
    intensifier_cells = component_cells.get("pymoo_age2", set())
    merged_elite_components = {
        cell: _component(record) for cell, record in merged_archive.items()
    }
    mdqd_elite_cells = [cell for cell, component in merged_elite_components.items() if component == "mdqd_scout_refine"]
    intensifier_elite_cells = [cell for cell, component in merged_elite_components.items() if component == "pymoo_age2"]
    intensifier_unique_cells = intensifier_cells - mdqd_cells
    intensifier_replacement_cells = [
        cell for cell in intensifier_elite_cells if cell in mdqd_cells and cell in intensifier_cells
    ]

    best_like = _safe_max_record(records, "official_likelihood")
    best_quality = _safe_max_record(records, "quality")
    quality_selected_metrics = (best_quality or {}).get("metrics") or {}

    result: dict[str, Any] = {
        "run_dir": str(run_dir),
        "algorithm": _algorithm_from_run(run_dir),
        "seed": _seed_from_name(path),
        "evaluations": len(records),
        "mdqd_budget": int(component_runs.get("mdqd_budget", len(by_component.get("mdqd_scout_refine", [])))),
        "intensifier_budget": int(component_runs.get("intensifier_budget", len(by_component.get("pymoo_age2", [])))),
        "merged_cells": len(merged_archive),
        "merged_qd_score": sum(float(record.get("quality", 0.0)) for record in merged_archive.values()),
        "mdqd_component_records": len(by_component.get("mdqd_scout_refine", [])),
        "intensifier_component_records": len(by_component.get("pymoo_age2", [])),
        "mdqd_component_cells": len(mdqd_cells),
        "intensifier_component_cells": len(intensifier_cells),
        "overlap_cells": len(mdqd_cells & intensifier_cells),
        "intensifier_unique_cells": len(intensifier_unique_cells),
        "mdqd_elite_cells": len(mdqd_elite_cells),
        "intensifier_elite_cells": len(intensifier_elite_cells),
        "intensifier_replacement_cells": len(intensifier_replacement_cells),
        "mdqd_elite_qd_contribution": sum(
            float(merged_archive[cell].get("quality", 0.0)) for cell in mdqd_elite_cells
        ),
        "intensifier_elite_qd_contribution": sum(
            float(merged_archive[cell].get("quality", 0.0)) for cell in intensifier_elite_cells
        ),
        "best_official_likelihood": float((best_like or {}).get("metrics", {}).get("official_likelihood", 0.0)),
        "best_official_likelihood_component": _component(best_like or {}),
        "quality_selected_official_likelihood": float(quality_selected_metrics.get("official_likelihood", 0.0)),
        "quality_selected_component": _component(best_quality or {}),
    }
    for component, items in by_component.items():
        likes = [float((item.get("metrics") or {}).get("official_likelihood", 0.0)) for item in items]
        result[f"{component}_mean_official_likelihood"] = _mean(likes)
    return result


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["algorithm"])].append(row)
    numeric_fields = [
        "evaluations",
        "mdqd_budget",
        "intensifier_budget",
        "merged_cells",
        "merged_qd_score",
        "mdqd_component_cells",
        "intensifier_component_cells",
        "overlap_cells",
        "intensifier_unique_cells",
        "mdqd_elite_cells",
        "intensifier_elite_cells",
        "intensifier_replacement_cells",
        "mdqd_elite_qd_contribution",
        "intensifier_elite_qd_contribution",
        "best_official_likelihood",
        "quality_selected_official_likelihood",
        "mdqd_scout_refine_mean_official_likelihood",
        "pymoo_age2_mean_official_likelihood",
    ]
    aggregate: list[dict[str, Any]] = []
    for algorithm, items in sorted(grouped.items()):
        summary: dict[str, Any] = {"algorithm": algorithm, "run_count": len(items)}
        for field in numeric_fields:
            values = [float(item.get(field, 0.0)) for item in items]
            summary[f"{field}_mean"] = _mean(values)
            summary[f"{field}_std"] = _stdev(values)
        summary["best_likelihood_from_intensifier_fraction"] = _mean(
            [1.0 if item.get("best_official_likelihood_component") == "pymoo_age2" else 0.0 for item in items]
        )
        summary["quality_selected_from_intensifier_fraction"] = _mean(
            [1.0 if item.get("quality_selected_component") == "pymoo_age2" else 0.0 for item in items]
        )
        aggregate.append(summary)
    return aggregate


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Portfolio Component Attribution",
        "",
        "This diagnostic attributes merged portfolio archive elites to the MD-QD archive-builder component and the pymoo AGE2 intensifier component.",
        "It uses already evaluated official-driver candidates and should be read as explanation, not as a new post-hoc method score.",
        "",
        "## Aggregate",
        "",
        "| Algorithm | Runs | MD-QD budget | AGE2 budget | Cells | QD-score | MD-QD component cells | AGE2 component cells | AGE2 unique cells | AGE2 elite cells | AGE2 replacements | Best-likelihood from AGE2 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["aggregate"]:
        lines.append(
            f"| {row['algorithm']} | {row['run_count']} | "
            f"{float(row['mdqd_budget_mean']):.2f} | {float(row['intensifier_budget_mean']):.2f} | "
            f"{float(row['merged_cells_mean']):.4f} | {float(row['merged_qd_score_mean']):.4f} | "
            f"{float(row['mdqd_component_cells_mean']):.4f} | "
            f"{float(row['intensifier_component_cells_mean']):.4f} | "
            f"{float(row['intensifier_unique_cells_mean']):.4f} | "
            f"{float(row['intensifier_elite_cells_mean']):.4f} | "
            f"{float(row['intensifier_replacement_cells_mean']):.4f} | "
            f"{float(row['best_likelihood_from_intensifier_fraction']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation Guard",
            "",
            "- Component attribution explains a fixed-budget portfolio result; it does not create a fair new algorithm unless the selection rule is run online under the same official-driver budget.",
            "- AGE2 unique cells and replacement cells indicate whether the intensifier helps the archive or only point-quality metrics.",
            "- A future adaptive portfolio should decide whether to continue AGE2 using descriptor-cell archive gain, not only best official likelihood.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    rows: list[dict[str, Any]] = []
    for pattern in args.input_glob:
        for path in sorted(root.glob(pattern)):
            if path.name == "evaluations.jsonl" and not _is_portfolio_component_path(path):
                rows.append(_row(path, args.bins))
    report = {
        "schema": "md_qd_swarm_portfolio_component_attribution_v1",
        "inputs": {"input_glob": args.input_glob, "bins": args.bins},
        "rows": rows,
        "aggregate": _aggregate(rows),
        "limits": [
            "Attribution over already evaluated portfolio records only.",
            "Not a new online selection rule or a corrected official-driver score.",
        ],
    }
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "portfolio_component_attribution.json", report)
    _write_csv(rows, output_dir / "portfolio_component_attribution_rows.csv")
    _write_csv(report["aggregate"], output_dir / "portfolio_component_attribution_aggregate.csv")
    _write_markdown(report, output_dir / "portfolio_component_attribution.md")
    print({"output_dir": str(output_dir), "runs": len(rows)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
