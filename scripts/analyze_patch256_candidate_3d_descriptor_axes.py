"""Patch256: audit non-quality 3D descriptor-axis candidates.

Patch254 confirmed that communication is a live within-scene axis while
formation/compactness is compressed.  This script audits candidate second axes
from existing realized cf2x trajectory records without using coverage/targets.
It is a descriptor audit, not a new controller result.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY = (
    ROOT
    / "paper_notes"
    / "patch247_union_source_sampling_3d_archive_2026-06-23"
    / "patch243_3d_archive_update_smoke_summary.json"
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", default=str(DEFAULT_SUMMARY))
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "paper_notes" / "patch256_candidate_3d_descriptor_axes_2026-06-23"),
    )
    parser.add_argument("--bins", type=int, default=3)
    parser.add_argument("--min-scenes-with-variation", type=int, default=4)
    parser.add_argument("--min-archive-cells", type=int, default=4)
    parser.add_argument("--max-abs-quality-corr", type=float, default=0.85)
    parser.add_argument("--max-abs-comm-corr", type=float, default=0.90)
    return parser


def _resolve(path_raw: str | Path) -> Path:
    path = Path(path_raw)
    if not path.is_absolute():
        path = ROOT / path
    return path


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _bin(value: float, bins: int) -> int:
    return min(max(0, int(math.floor(_clip(value) * int(bins)))), int(bins) - 1)


def _metric(record: dict[str, Any], name: str, default: float = 0.0) -> float:
    metrics = record.get("metrics")
    if not isinstance(metrics, dict):
        return default
    try:
        return float(metrics.get(name, default))
    except (TypeError, ValueError):
        return default


def _quality(record: dict[str, Any]) -> float:
    try:
        return float(record.get("quality", 0.0))
    except (TypeError, ValueError):
        return 0.0


def _feasible(record: dict[str, Any]) -> bool:
    constraint = record.get("constraint_report")
    if isinstance(constraint, dict) and "feasible" in constraint:
        return bool(constraint["feasible"])
    return bool(record.get("ok", False))


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    mx = mean(xs)
    my = mean(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 1e-12 or vy <= 1e-12:
        return None
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return cov / math.sqrt(vx * vy)


def _candidate_builders() -> dict[str, Callable[[dict[str, Any]], float]]:
    return {
        "formation_compactness_3d": lambda r: _metric(r, "formation_compactness_3d"),
        "path_aggressiveness_3d_original": lambda r: _metric(r, "path_aggressiveness_3d"),
        "motion_activity_3d_calibrated": lambda r: _clip(_metric(r, "mean_step_xy_delta_m") / 0.025),
        "vertical_span_activity_3d_calibrated": lambda r: _clip(_metric(r, "mean_z_span_m") / 0.0125),
        "separation_floor_3d_calibrated": lambda r: _clip((_metric(r, "root_pairwise_min_xy_m") - 0.25) / 0.45),
    }


def _label(record: dict[str, Any]) -> str:
    value = record.get("override_gene_label") or record.get("source_trace_payload") or record.get("candidate_id")
    return str(value or "unknown")


def _audit_candidate(
    records: list[dict[str, Any]],
    *,
    name: str,
    value_fn: Callable[[dict[str, Any]], float],
    bins: int,
    max_abs_quality_corr: float,
    max_abs_comm_corr: float,
    min_scenes_with_variation: int,
    min_archive_cells: int,
) -> dict[str, Any]:
    rows = []
    cells: dict[str, dict[str, Any]] = {}
    by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        comm = _metric(record, "communication_neighbor_load_3d")
        candidate = _clip(value_fn(record))
        cell = f"{_bin(comm, bins)}_{_bin(candidate, bins)}"
        row = {
            "scene": str(record.get("scene_key", "unknown_scene")),
            "label": _label(record),
            "cell": cell,
            "feasible": _feasible(record),
            "quality": _quality(record),
            "communication_neighbor_load_3d": comm,
            name: candidate,
        }
        rows.append(row)
        by_scene[row["scene"]].append(row)
        if row["feasible"] and (cell not in cells or row["quality"] > cells[cell]["quality"]):
            cells[cell] = row

    scene_rows = []
    for scene, scene_records in sorted(by_scene.items()):
        scene_cells = sorted({row["cell"] for row in scene_records})
        candidate_bins = sorted({_bin(float(row[name]), bins) for row in scene_records})
        scene_rows.append(
            {
                "scene": scene,
                "record_count": len(scene_records),
                "feasible_count": sum(1 for row in scene_records if row["feasible"]),
                "unique_cells": scene_cells,
                "unique_cell_count": len(scene_cells),
                "candidate_bins": candidate_bins,
                "candidate_bin_count": len(candidate_bins),
                "has_within_scene_cell_variation": len(scene_cells) >= 2,
                "has_within_scene_candidate_variation": len(candidate_bins) >= 2,
            }
        )

    values = [float(row[name]) for row in rows]
    comm_values = [float(row["communication_neighbor_load_3d"]) for row in rows]
    qualities = [float(row["quality"]) for row in rows]
    quality_corr = _pearson(values, qualities)
    comm_corr = _pearson(values, comm_values)
    scenes_with_variation = sum(1 for row in scene_rows if row["has_within_scene_cell_variation"])
    scenes_with_candidate_variation = sum(1 for row in scene_rows if row["has_within_scene_candidate_variation"])
    archive_qd = sum(float(row["quality"]) for row in cells.values())
    candidate_bin_count = len({_bin(value, bins) for value in values})
    pass_gate = (
        len(cells) >= int(min_archive_cells)
        and scenes_with_variation >= int(min_scenes_with_variation)
        and scenes_with_candidate_variation >= int(min_scenes_with_variation)
        and candidate_bin_count >= 2
        and (quality_corr is None or abs(quality_corr) <= float(max_abs_quality_corr))
        and (comm_corr is None or abs(comm_corr) <= float(max_abs_comm_corr))
    )
    physical_range_m = None
    rejection_reasons = []
    if len(cells) < int(min_archive_cells):
        rejection_reasons.append(
            f"archive cell count {len(cells)} is below gate {int(min_archive_cells)}"
        )
    if scenes_with_variation < int(min_scenes_with_variation):
        rejection_reasons.append(
            f"within-scene cell variation appears in {scenes_with_variation} scenes, below gate {int(min_scenes_with_variation)}"
        )
    if scenes_with_candidate_variation < int(min_scenes_with_variation):
        rejection_reasons.append(
            f"candidate-axis variation appears in {scenes_with_candidate_variation} scenes, below gate {int(min_scenes_with_variation)}"
        )
    if candidate_bin_count < 2:
        rejection_reasons.append("candidate axis remains one-bin under fixed 0-1 descriptor bins")
    if quality_corr is not None and abs(quality_corr) > float(max_abs_quality_corr):
        rejection_reasons.append("axis is too strongly correlated with quality")
    if comm_corr is not None and abs(comm_corr) > float(max_abs_comm_corr):
        rejection_reasons.append("axis is too strongly correlated with the paired communication axis")

    def _add_reason(reason: str) -> None:
        if reason and reason not in rejection_reasons:
            rejection_reasons.append(reason)

    if name == "vertical_span_activity_3d_calibrated":
        raw_values = [_metric(record, "mean_z_span_m") for record in records]
        physical_range_m = max(raw_values) - min(raw_values) if raw_values else 0.0
        if physical_range_m < 0.02:
            _add_reason("centimeter-level vertical span is too small and may be low-level control noise")
    elif name == "separation_floor_3d_calibrated":
        raw_values = [_metric(record, "root_pairwise_min_xy_m") for record in records]
        physical_range_m = max(raw_values) - min(raw_values) if raw_values else 0.0
        _add_reason("root min separation is a safety/constraint proxy, not a behavior-diversity axis")
    elif name == "motion_activity_3d_calibrated":
        raw_values = [_metric(record, "mean_step_xy_delta_m") for record in records]
        physical_range_m = max(raw_values) - min(raw_values) if raw_values else 0.0
        if quality_corr is not None and abs(quality_corr) > float(max_abs_quality_corr):
            _add_reason("motion activity is too strongly correlated with quality under the current bridge")
    elif name == "formation_compactness_3d":
        raw_values = [_metric(record, "mean_pairwise_xy_m") for record in records]
        physical_range_m = max(raw_values) - min(raw_values) if raw_values else 0.0
        if candidate_bin_count < 2:
            _add_reason("axis remains one-bin under fixed 0-1 descriptor bins")
    elif name == "path_aggressiveness_3d_original":
        raw_values = [_metric(record, "mean_step_xy_delta_m") for record in records]
        physical_range_m = max(raw_values) - min(raw_values) if raw_values else 0.0
        if candidate_bin_count < 2:
            _add_reason("original 0-1 path-aggressiveness scaling is one-bin")
        if quality_corr is not None and abs(quality_corr) > float(max_abs_quality_corr):
            _add_reason("axis is too strongly correlated with quality")
    formal_rejection_reason = "; ".join(rejection_reasons)
    formal_axis_recommended = bool(pass_gate and not formal_rejection_reason)
    return {
        "candidate_axis": name,
        "record_count": len(rows),
        "feasible_count": sum(1 for row in rows if row["feasible"]),
        "value_min": min(values) if values else None,
        "value_max": max(values) if values else None,
        "value_range": (max(values) - min(values)) if values else None,
        "candidate_bin_count": candidate_bin_count,
        "archive_cell_count": len(cells),
        "archive_qd_score": archive_qd,
        "scenes_with_within_scene_cell_variation": scenes_with_variation,
        "scenes_with_within_scene_candidate_variation": scenes_with_candidate_variation,
        "quality_corr": quality_corr,
        "communication_corr": comm_corr,
        "physical_range_m": physical_range_m,
        "coverage_or_targets_used_as_archive_axis": False,
        "patch256_candidate_axis_pass": pass_gate,
        "formal_axis_recommended": formal_axis_recommended,
        "formal_rejection_reason": formal_rejection_reason,
        "scene_rows": scene_rows,
        "archive_cells": [
            {
                "cell": cell,
                "quality": row["quality"],
                "scene": row["scene"],
                "label": row["label"],
                "communication_neighbor_load_3d": row["communication_neighbor_load_3d"],
                name: row[name],
            }
            for cell, row in sorted(cells.items())
        ],
    }


def _write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Patch256 candidate 3D descriptor-axis audit",
        "",
        "Date: 2026-06-23  ",
        "Status: descriptor audit over existing realized 3D trajectories.",
        "",
        "## Gate",
        "",
        "```text",
        f"source_summary = {summary['source_summary']}",
        f"bins = {summary['config']['bins']}",
        "coverage_or_targets_used_as_archive_axis = false",
        "```",
        "",
        "## Candidate Results",
        "",
        "| Candidate axis | Mech pass | Formal rec | Cells | QD | Bin count | Scene cell-var | Scene axis-var | Value range | Physical range m | Corr quality | Corr comm |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in summary["candidate_results"]:
        quality_corr = result["quality_corr"]
        comm_corr = result["communication_corr"]
        lines.append(
            "| {name} | {passed} | {formal} | {cells} | {qd:.4f} | {bins} | {scene_cells} | {scene_axis} | {rng:.4f} | {phys} | {qc} | {cc} |".format(
                name=result["candidate_axis"],
                passed=str(result["patch256_candidate_axis_pass"]).lower(),
                formal=str(result["formal_axis_recommended"]).lower(),
                cells=result["archive_cell_count"],
                qd=result["archive_qd_score"],
                bins=result["candidate_bin_count"],
                scene_cells=result["scenes_with_within_scene_cell_variation"],
                scene_axis=result["scenes_with_within_scene_candidate_variation"],
                rng=float(result["value_range"] or 0.0),
                phys="NA" if result["physical_range_m"] is None else f"{float(result['physical_range_m']):.4f}",
                qc="NA" if quality_corr is None else f"{quality_corr:.4f}",
                cc="NA" if comm_corr is None else f"{comm_corr:.4f}",
            )
        )
    lines.extend(
        [
            "",
            "## Decision Rule",
            "",
            "```text",
            "A second axis is only a candidate if it is non-quality, not coverage/targets,",
            "creates within-scene cell variation, is not almost identical to communication,",
            "and is not simply a quality proxy.",
            "```",
            "",
        ]
    )
    for result in summary["candidate_results"]:
        lines.extend(
            [
                f"### {result['candidate_axis']}",
                "",
                f"Formal recommendation: `{str(result['formal_axis_recommended']).lower()}`  ",
                f"Reason: {result['formal_rejection_reason'] or 'mechanical gate passed without current formal-axis rejection.'}",
                "",
                "| Scene | Records | Feasible | Cells | Axis bins |",
                "|---|---:|---:|---|---|",
            ]
        )
        for row in result["scene_rows"]:
            lines.append(
                "| {scene} | {n} | {feasible} | {cells} | {bins} |".format(
                    scene=row["scene"],
                    n=row["record_count"],
                    feasible=row["feasible_count"],
                    cells=", ".join(row["unique_cells"]),
                    bins=", ".join(str(x) for x in row["candidate_bins"]),
                )
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, Any]:
    summary_path = _resolve(args.summary)
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError(f"{summary_path} has no records list")
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_results = [
        _audit_candidate(
            records,
            name=name,
            value_fn=value_fn,
            bins=int(args.bins),
            max_abs_quality_corr=float(args.max_abs_quality_corr),
            max_abs_comm_corr=float(args.max_abs_comm_corr),
            min_scenes_with_variation=int(args.min_scenes_with_variation),
            min_archive_cells=int(args.min_archive_cells),
        )
        for name, value_fn in _candidate_builders().items()
    ]
    summary = {
        "schema": "md_qd_swarm_patch256_candidate_3d_descriptor_axes_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_summary": _rel(summary_path),
        "config": {
            "bins": int(args.bins),
            "paired_axis": "communication_neighbor_load_3d",
            "coverage_or_targets_used_as_archive_axis": False,
            "min_scenes_with_variation": int(args.min_scenes_with_variation),
            "min_archive_cells": int(args.min_archive_cells),
            "max_abs_quality_corr": float(args.max_abs_quality_corr),
            "max_abs_comm_corr": float(args.max_abs_comm_corr),
        },
        "candidate_results": candidate_results,
        "passing_candidates": [
            result["candidate_axis"] for result in candidate_results if result["patch256_candidate_axis_pass"]
        ],
        "formal_recommended_candidates": [
            result["candidate_axis"] for result in candidate_results if result["formal_axis_recommended"]
        ],
    }
    (output_dir / "patch256_candidate_3d_descriptor_axes_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    _write_markdown(output_dir / "patch256_candidate_3d_descriptor_axes.md", summary)
    print(
        json.dumps(
            {
                "passing_candidates": summary["passing_candidates"],
                "formal_recommended_candidates": summary["formal_recommended_candidates"],
                "candidate_results": candidate_results,
            },
            indent=2,
        )
    )
    return summary


def main() -> int:
    summary = run(build_argparser().parse_args())
    return 0 if summary["formal_recommended_candidates"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
