"""Audit descriptor target-cell steering in adaptive portfolio continuations."""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from mdqd.io import read_json, write_json


DEFAULT_GLOBS = [
    "results/patch86_region_gain_adaptive_portfolio_official_outer_b72_20260620_*_b72_s*/adaptive_continuation_component_0_region_gain.json",
    "results/patch87_region_frontier_adaptive_portfolio_official_outer_b72_20260620_*_b72_s*/adaptive_continuation_component_0_region_gain.json",
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata-glob",
        action="append",
        default=None,
        help="Glob(s) pointing to adaptive_continuation_component_*_region_gain.json files.",
    )
    parser.add_argument("--output-dir", default="paper_notes/patch88_descriptor_steering_error")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _seed_from_run_dir(run_dir: Path) -> int | None:
    match = re.search(r"_s(\d+)$", run_dir.name)
    return int(match.group(1)) if match else None


def _algorithm_from_run_dir(run_dir: Path) -> str:
    summary_path = run_dir / "run_summary.json"
    if summary_path.exists():
        return str(read_json(summary_path).get("algorithm", run_dir.name))
    config_path = run_dir / "run_config.json"
    if config_path.exists():
        config = read_json(config_path)
        algorithm = config.get("algorithm") or {}
        if isinstance(algorithm, dict):
            return str(algorithm.get("name", run_dir.name))
    return run_dir.name


def _coords(cell_id: str | None) -> list[int] | None:
    if not cell_id:
        return None
    try:
        return [int(part) for part in str(cell_id).split("_")]
    except ValueError:
        return None


def _distance(a: str | None, b: str | None) -> int | None:
    ca = _coords(a)
    cb = _coords(b)
    if ca is None or cb is None or len(ca) != len(cb):
        return None
    return sum(abs(x - y) for x, y in zip(ca, cb))


def _mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def _stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu = _mean(values)
    return math.sqrt(sum((value - mu) ** 2 for value in values) / (len(values) - 1))


def _metadata_paths(root: Path, patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        pattern_path = Path(pattern)
        if pattern_path.is_absolute():
            paths.extend(sorted(pattern_path.parent.glob(pattern_path.name)))
        else:
            paths.extend(sorted(root.glob(pattern)))
    return sorted(set(paths))


def _entry_rows(path: Path) -> list[dict[str, Any]]:
    payload = read_json(path)
    run_dir = path.parent
    algorithm = _algorithm_from_run_dir(run_dir)
    seed = _seed_from_run_dir(run_dir)
    component = str(payload.get("component_name") or "region_gain_continuation")
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(payload.get("used_entries") or []):
        target = item.get("target_cell_id")
        selected = item.get("selected_target_cell_id")
        realized = item.get("realized_cell_id")
        if selected is None:
            selected = target
        target_distance = _distance(str(target), str(realized))
        selected_distance = _distance(str(selected), str(realized))
        rows.append(
            {
                "algorithm": algorithm,
                "seed": seed,
                "run_dir": str(run_dir),
                "metadata_path": str(path),
                "component": component,
                "entry_index": index,
                "target_mode": str(item.get("target_mode") or "gain_cell"),
                "gain_kind": str(item.get("gain_kind") or ""),
                "target_cell_id": str(target),
                "selected_target_cell_id": str(selected),
                "realized_cell_id": str(realized),
                "target_cell_hit": str(target) == str(realized),
                "selected_target_cell_hit": str(selected) == str(realized),
                "archive_updated": bool(item.get("archive_updated", False)),
                "target_cell_distance": target_distance if target_distance is not None else "",
                "selected_target_cell_distance": selected_distance if selected_distance is not None else "",
                "prescreen_enabled": bool(item.get("prescreen_enabled", False)),
                "prescreen_variant_count": int(item.get("prescreen_variant_count") or 0),
                "prescreen_selected_predicted_cell_id": str(
                    item.get("prescreen_selected_predicted_cell_id") or ""
                ),
                "prescreen_selected_predicted_target_hit": bool(
                    item.get("prescreen_selected_predicted_target_hit", False)
                ),
                "prescreen_selected_predicted_cell_distance": item.get(
                    "prescreen_selected_predicted_cell_distance", ""
                ),
                "prescreen_candidate_target_hit_count": int(
                    item.get("prescreen_candidate_target_hit_count") or 0
                ),
            }
        )
    return rows


def _run_rows(entry_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int | None, str], list[dict[str, Any]]] = defaultdict(list)
    for row in entry_rows:
        grouped[(str(row["algorithm"]), row.get("seed"), str(row["run_dir"]))].append(row)
    rows: list[dict[str, Any]] = []
    for (algorithm, seed, run_dir), items in sorted(grouped.items()):
        records = len(items)
        frontier = [row for row in items if row["target_mode"] == "frontier"]
        target_distances = [
            float(row["target_cell_distance"]) for row in items if row["target_cell_distance"] != ""
        ]
        selected_distances = [
            float(row["selected_target_cell_distance"])
            for row in items
            if row["selected_target_cell_distance"] != ""
        ]
        target_hits = sum(1 for row in items if row["target_cell_hit"])
        selected_hits = sum(1 for row in items if row["selected_target_cell_hit"])
        frontier_selected_hits = sum(1 for row in frontier if row["selected_target_cell_hit"])
        archive_updates = sum(1 for row in items if row["archive_updated"])
        prescreen_rows = [row for row in items if row["prescreen_enabled"]]
        prescreen_predicted_hits = sum(1 for row in prescreen_rows if row["prescreen_selected_predicted_target_hit"])
        prescreen_any_candidate_hits = sum(
            1 for row in prescreen_rows if int(row.get("prescreen_candidate_target_hit_count") or 0) > 0
        )
        prescreen_distances = [
            float(row["prescreen_selected_predicted_cell_distance"])
            for row in prescreen_rows
            if row["prescreen_selected_predicted_cell_distance"] != ""
        ]
        prescreen_candidate_hit_counts = [
            float(row.get("prescreen_candidate_target_hit_count") or 0) for row in prescreen_rows
        ]
        rows.append(
            {
                "algorithm": algorithm,
                "seed": seed,
                "run_dir": run_dir,
                "records": records,
                "target_cell_hits": target_hits,
                "target_cell_hit_rate": target_hits / max(1, records),
                "selected_target_cell_hits": selected_hits,
                "selected_target_cell_hit_rate": selected_hits / max(1, records),
                "frontier_records": len(frontier),
                "frontier_selected_hits": frontier_selected_hits,
                "frontier_selected_hit_rate": frontier_selected_hits / max(1, len(frontier)),
                "archive_updates": archive_updates,
                "archive_update_rate": archive_updates / max(1, records),
                "unique_target_cells": len({str(row["target_cell_id"]) for row in items}),
                "unique_realized_cells": len({str(row["realized_cell_id"]) for row in items}),
                "target_cell_distance_mean": _mean(target_distances),
                "selected_target_cell_distance_mean": _mean(selected_distances),
                "prescreen_records": len(prescreen_rows),
                "prescreen_selected_predicted_hits": prescreen_predicted_hits,
                "prescreen_selected_predicted_hit_rate": prescreen_predicted_hits / max(1, len(prescreen_rows)),
                "prescreen_any_candidate_hits": prescreen_any_candidate_hits,
                "prescreen_any_candidate_hit_rate": prescreen_any_candidate_hits / max(1, len(prescreen_rows)),
                "prescreen_selected_predicted_distance_mean": _mean(prescreen_distances),
                "prescreen_candidate_target_hit_count_mean": _mean(prescreen_candidate_hit_counts),
            }
        )
    return rows


def _aggregate(run_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        grouped[str(row["algorithm"])].append(row)
    aggregate: list[dict[str, Any]] = []
    rate_fields = [
        "target_cell_hit_rate",
        "selected_target_cell_hit_rate",
        "frontier_selected_hit_rate",
        "archive_update_rate",
        "target_cell_distance_mean",
        "selected_target_cell_distance_mean",
        "prescreen_selected_predicted_hit_rate",
        "prescreen_any_candidate_hit_rate",
        "prescreen_selected_predicted_distance_mean",
        "prescreen_candidate_target_hit_count_mean",
    ]
    count_fields = [
        "records",
        "target_cell_hits",
        "selected_target_cell_hits",
        "frontier_records",
        "frontier_selected_hits",
        "archive_updates",
        "unique_target_cells",
        "unique_realized_cells",
        "prescreen_records",
        "prescreen_selected_predicted_hits",
        "prescreen_any_candidate_hits",
    ]
    for algorithm, rows in sorted(grouped.items()):
        item: dict[str, Any] = {"algorithm": algorithm, "run_count": len(rows)}
        for field in count_fields:
            values = [float(row.get(field, 0.0)) for row in rows]
            item[f"{field}_sum"] = sum(values)
            item[f"{field}_mean"] = _mean(values)
        for field in rate_fields:
            values = [float(row.get(field, 0.0)) for row in rows]
            item[f"{field}_mean"] = _mean(values)
            item[f"{field}_std"] = _stdev(values)
        records_sum = float(item.get("records_sum", 0.0))
        frontier_records_sum = float(item.get("frontier_records_sum", 0.0))
        item["pooled_target_cell_hit_rate"] = float(item.get("target_cell_hits_sum", 0.0)) / max(1.0, records_sum)
        item["pooled_selected_target_cell_hit_rate"] = float(
            item.get("selected_target_cell_hits_sum", 0.0)
        ) / max(1.0, records_sum)
        item["pooled_frontier_selected_hit_rate"] = float(
            item.get("frontier_selected_hits_sum", 0.0)
        ) / max(1.0, frontier_records_sum)
        item["pooled_archive_update_rate"] = float(item.get("archive_updates_sum", 0.0)) / max(1.0, records_sum)
        prescreen_records_sum = float(item.get("prescreen_records_sum", 0.0))
        item["pooled_prescreen_selected_predicted_hit_rate"] = float(
            item.get("prescreen_selected_predicted_hits_sum", 0.0)
        ) / max(1.0, prescreen_records_sum)
        item["pooled_prescreen_any_candidate_hit_rate"] = float(
            item.get("prescreen_any_candidate_hits_sum", 0.0)
        ) / max(1.0, prescreen_records_sum)
        aggregate.append(item)
    return aggregate


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Descriptor Steering Error Audit",
        "",
        "This audit reads adaptive-continuation metadata and compares the intended descriptor cell with the realized descriptor cell after candidate generation and official-driver evaluation.",
        "",
        "## Aggregate",
        "",
        "| Algorithm | Runs | Records | Target-hit rate | Selected-hit rate | Frontier records | Frontier-hit rate | Archive-update rate | Mean selected-cell distance | Prescreen predicted-hit rate | Prescreen any-hit rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report.get("aggregate", []):
        lines.append(
            f"| {row.get('algorithm')} | {row.get('run_count')} | "
            f"{int(row.get('records_sum', 0))} | "
            f"{float(row.get('pooled_target_cell_hit_rate', 0.0)):.4f} | "
            f"{float(row.get('pooled_selected_target_cell_hit_rate', 0.0)):.4f} | "
            f"{int(row.get('frontier_records_sum', 0))} | "
            f"{float(row.get('pooled_frontier_selected_hit_rate', 0.0)):.4f} | "
            f"{float(row.get('pooled_archive_update_rate', 0.0)):.4f} | "
            f"{float(row.get('selected_target_cell_distance_mean_mean', 0.0)):.4f} | "
            f"{float(row.get('pooled_prescreen_selected_predicted_hit_rate', 0.0)):.4f} | "
            f"{float(row.get('pooled_prescreen_any_candidate_hit_rate', 0.0)):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Target-cell and selected-cell hit rates measure whether descriptor steering lands where intended; they are mechanism diagnostics, not optimizer wins by themselves.",
            "- Archive-update rate should be read together with the official-driver matrix and observable high-fidelity archive-regret audit.",
            "- If target hits improve but archive regret worsens, the next repair should improve target selection or learn a better inverse descriptor-to-gene proposal model rather than only steering harder.",
            "",
            "## Limits",
            "",
        ]
    )
    for item in report.get("limits", []):
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    output_dir = root / args.output_dir
    patterns = args.metadata_glob or DEFAULT_GLOBS
    paths = _metadata_paths(root, patterns)
    entry_rows: list[dict[str, Any]] = []
    for path in paths:
        entry_rows.extend(_entry_rows(path))
    run_rows = _run_rows(entry_rows)
    aggregate = _aggregate(run_rows)
    report = {
        "schema": "md_qd_swarm_descriptor_steering_error_audit_v1",
        "input_glob": patterns,
        "metadata_paths": [str(path) for path in paths],
        "entry_rows": entry_rows,
        "run_rows": run_rows,
        "aggregate": aggregate,
        "limits": [
            "This is an audit of already evaluated continuation metadata, not a new optimizer result.",
            "The observed ideal remains the evaluated official-driver candidate union, not the true high-fidelity optimum.",
            "Cell-hit diagnostics depend on the current four hand-designed descriptors and bins=6 archive discretization.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "descriptor_steering_error_audit.json", report)
    _write_csv(output_dir / "descriptor_steering_error_entries.csv", entry_rows)
    _write_csv(output_dir / "descriptor_steering_error_runs.csv", run_rows)
    _write_csv(output_dir / "descriptor_steering_error_aggregate.csv", aggregate)
    (output_dir / "descriptor_steering_error_audit.md").write_text(_markdown(report), encoding="utf-8")
    print(
        {
            "json": str(output_dir / "descriptor_steering_error_audit.json"),
            "md": str(output_dir / "descriptor_steering_error_audit.md"),
            "metadata_files": len(paths),
            "entry_rows": len(entry_rows),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
