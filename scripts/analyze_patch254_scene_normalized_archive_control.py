"""Patch254: audit whether 3D archive cells are gene-controlled within scenes.

Patch243-style archive summaries can show more than one occupied cell even when
the split is caused by scene identity.  This audit treats within-scene cell
variation across genes as the minimum evidence for 3D repertoire diversity.
Coverage/targets are not archive axes here; they remain quality/diagnostic
signals only.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARIES = [
    ROOT
    / "paper_notes"
    / "patch253_barrier_c_formation_diagnostic_2026-06-23"
    / "patch243_3d_archive_update_smoke_summary.json"
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summaries", nargs="*", default=[str(path) for path in DEFAULT_SUMMARIES])
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "paper_notes" / "patch254_scene_normalized_archive_control_2026-06-23"),
    )
    parser.add_argument("--min-feasible-ratio", type=float, default=10.0 / 12.0)
    parser.add_argument("--min-scenes-with-variation", type=int, default=2)
    parser.add_argument("--min-archive-cells", type=int, default=3)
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


def _record_label(record: dict[str, Any]) -> str:
    for key in ("override_gene_label", "source_trace_payload", "candidate_id"):
        value = record.get(key)
        if value not in (None, ""):
            return str(value)
    gene = record.get("gene")
    if isinstance(gene, dict) and isinstance(gene.get("values"), list):
        return ",".join(f"{float(value):.3f}" for value in gene["values"])
    return "unknown_gene"


def _is_feasible(record: dict[str, Any]) -> bool:
    constraint = record.get("constraint_report")
    if isinstance(constraint, dict) and "feasible" in constraint:
        return bool(constraint["feasible"])
    return bool(record.get("ok", False))


def _unique_sorted(values: list[str]) -> list[str]:
    return sorted({str(value) for value in values})


def _summarize_one(path: Path, config: argparse.Namespace) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError(f"{path} has no records list")

    by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if not isinstance(record, dict):
            continue
        scene = str(record.get("scene_key", "unknown_scene"))
        label = _record_label(record)
        by_scene[scene].append(record)
        by_label[label].append(record)

    scene_rows = []
    for scene, rows in sorted(by_scene.items()):
        cells = _unique_sorted([str(row.get("cell_id", "unknown_cell")) for row in rows])
        labels = _unique_sorted([_record_label(row) for row in rows])
        feasible_count = sum(1 for row in rows if _is_feasible(row))
        scene_rows.append(
            {
                "scene": scene,
                "record_count": len(rows),
                "feasible_count": feasible_count,
                "unique_gene_labels": labels,
                "unique_cells": cells,
                "unique_cell_count": len(cells),
                "has_within_scene_cell_variation": len(cells) >= 2,
            }
        )

    label_rows = []
    for label, rows in sorted(by_label.items()):
        cells = _unique_sorted([str(row.get("cell_id", "unknown_cell")) for row in rows])
        scenes = _unique_sorted([str(row.get("scene_key", "unknown_scene")) for row in rows])
        feasible_count = sum(1 for row in rows if _is_feasible(row))
        label_rows.append(
            {
                "gene_label": label,
                "record_count": len(rows),
                "feasible_count": feasible_count,
                "unique_scenes": scenes,
                "unique_cells": cells,
                "unique_cell_count": len(cells),
            }
        )

    feasible_count = sum(1 for row in records if isinstance(row, dict) and _is_feasible(row))
    feasible_ratio = feasible_count / max(1, len(records))
    scenes_with_variation = sum(1 for row in scene_rows if row["has_within_scene_cell_variation"])
    gate = payload.get("gate") if isinstance(payload.get("gate"), dict) else {}
    archive_cell_count = int(gate.get("archive_cell_count", 0))
    config_payload = payload.get("config") if isinstance(payload.get("config"), dict) else {}
    coverage_axis = bool(config_payload.get("coverage_or_targets_used_as_archive_axis", False))
    pass_gate = (
        feasible_ratio >= float(config.min_feasible_ratio)
        and scenes_with_variation >= int(config.min_scenes_with_variation)
        and archive_cell_count >= int(config.min_archive_cells)
        and not coverage_axis
    )
    scene_confounded = archive_cell_count > 1 and scenes_with_variation == 0
    return {
        "summary_path": _rel(path),
        "archive_cell_count": archive_cell_count,
        "archive_qd_score": float(gate.get("archive_qd_score", 0.0)),
        "record_count": len(records),
        "feasible_count": feasible_count,
        "feasible_ratio": feasible_ratio,
        "coverage_or_targets_used_as_archive_axis": coverage_axis,
        "scenes_with_within_scene_cell_variation": scenes_with_variation,
        "scene_confounded_cell_split": scene_confounded,
        "patch254_scene_normalized_archive_control_pass": pass_gate,
        "scene_rows": scene_rows,
        "gene_label_rows": label_rows,
    }


def _write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Patch254 scene-normalized archive-control audit",
        "",
        "Date: 2026-06-23  ",
        "Status: diagnostic audit over existing Patch243-style archive summaries.",
        "",
        "## Gate",
        "",
        "```text",
        f"input_summary_count = {summary['input_summary_count']}",
        f"all_pass = {str(summary['all_pass']).lower()}",
        "coverage_or_targets_allowed_as_archive_axis = false",
        "```",
        "",
        "## Results",
        "",
    ]
    for result in summary["results"]:
        lines.extend(
            [
                f"### {result['summary_path']}",
                "",
                "```text",
                f"record_count = {result['record_count']}",
                f"feasible_count = {result['feasible_count']}",
                f"feasible_ratio = {result['feasible_ratio']:.4f}",
                f"archive_cell_count = {result['archive_cell_count']}",
                f"archive_qd_score = {result['archive_qd_score']:.6f}",
                f"scenes_with_within_scene_cell_variation = {result['scenes_with_within_scene_cell_variation']}",
                f"scene_confounded_cell_split = {str(result['scene_confounded_cell_split']).lower()}",
                f"patch254_pass = {str(result['patch254_scene_normalized_archive_control_pass']).lower()}",
                "```",
                "",
                "| Scene | Records | Feasible | Cells | Gene labels |",
                "|---|---:|---:|---|---|",
            ]
        )
        for row in result["scene_rows"]:
            lines.append(
                "| {scene} | {n} | {feasible} | {cells} | {labels} |".format(
                    scene=row["scene"],
                    n=row["record_count"],
                    feasible=row["feasible_count"],
                    cells=", ".join(row["unique_cells"]),
                    labels=", ".join(row["unique_gene_labels"]),
                )
            )
        lines.extend(
            [
                "",
                "Interpretation:",
                "",
                "```text",
                "A cell split is valid repertoire evidence only if changing gene/policy behavior can change cells within the same scene.",
                "Scene-only cell separation is a descriptor/validation confound, not archive diversity.",
                "Coverage/targets remain quality or diagnostic projections and are not archive coordinates.",
                "```",
                "",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = [_summarize_one(_resolve(path), args) for path in args.summaries]
    summary = {
        "schema": "md_qd_swarm_patch254_scene_normalized_archive_control_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_summary_count": len(results),
        "gate": {
            "min_feasible_ratio": float(args.min_feasible_ratio),
            "min_scenes_with_variation": int(args.min_scenes_with_variation),
            "min_archive_cells": int(args.min_archive_cells),
            "coverage_or_targets_allowed_as_archive_axis": False,
        },
        "all_pass": bool(results) and all(result["patch254_scene_normalized_archive_control_pass"] for result in results),
        "results": results,
    }
    (output_dir / "patch254_scene_normalized_archive_control_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    _write_markdown(output_dir / "patch254_scene_normalized_archive_control.md", summary)
    print(json.dumps({"all_pass": summary["all_pass"], "results": results}, indent=2))
    return summary


def main() -> int:
    summary = run(build_argparser().parse_args())
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
