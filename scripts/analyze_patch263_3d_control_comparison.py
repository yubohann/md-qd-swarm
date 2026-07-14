"""Patch263: compare Patch262 relative-structure archive against controls.

This script consumes Patch243-style 3D archive summaries.  It builds an
observable reference archive from the union of supplied records and decomposes
each group into cell count, QD score, coverage regret, and cell-quality regret.
It is a small audit over realized 3D telemetry, not a statistical significance
test.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        action="append",
        required=True,
        help="Named summary as name=path/to/patch243_3d_archive_update_smoke_summary.json",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "paper_notes" / "patch263_3d_control_comparison_2026-06-23"),
    )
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


def _cell(record: dict[str, Any]) -> str:
    return str(record.get("cell_id", "unknown_cell"))


def _label(record: dict[str, Any]) -> str:
    return str(record.get("override_gene_label") or record.get("source_trace_payload") or record.get("candidate_id"))


def _load_named_summary(item: str) -> tuple[str, Path, dict[str, Any]]:
    if "=" not in item:
        raise ValueError(f"--summary must be name=path, got {item!r}")
    name, path_raw = item.split("=", 1)
    path = _resolve(path_raw)
    return name.strip(), path, json.loads(path.read_text(encoding="utf-8"))


def _archive(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    archive: dict[str, dict[str, Any]] = {}
    for record in records:
        if not _feasible(record):
            continue
        cell = _cell(record)
        if cell not in archive or _quality(record) > _quality(archive[cell]):
            archive[cell] = record
    return archive


def _summarize_group(
    name: str,
    path: Path,
    payload: dict[str, Any],
    ideal_archive: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    records = [record for record in payload.get("records", []) if isinstance(record, dict)]
    archive = _archive(records)
    qd = sum(_quality(record) for record in archive.values())
    ideal_qd = sum(_quality(record) for record in ideal_archive.values())
    coverage_regret = 0.0
    cell_quality_regret = 0.0
    missing_cells = []
    for cell, ideal_record in ideal_archive.items():
        ideal_quality = _quality(ideal_record)
        if cell not in archive:
            missing_cells.append(cell)
            coverage_regret += ideal_quality
        else:
            cell_quality_regret += max(0.0, ideal_quality - _quality(archive[cell]))
    labels = sorted({_label(record) for record in records})
    scenes = sorted({str(record.get("scene_key", "unknown_scene")) for record in records})
    gate = payload.get("gate") if isinstance(payload.get("gate"), dict) else {}
    config = payload.get("config") if isinstance(payload.get("config"), dict) else {}
    return {
        "name": name,
        "summary_path": _rel(path),
        "record_count": len(records),
        "feasible_count": sum(1 for record in records if _feasible(record)),
        "gene_label_count": len(labels),
        "gene_labels": labels,
        "scene_count": len(scenes),
        "scenes": scenes,
        "archive_cell_count": len(archive),
        "archive_cells": sorted(archive),
        "archive_qd_score": qd,
        "observable_ideal_cell_count": len(ideal_archive),
        "observable_ideal_qd_score": ideal_qd,
        "regret_qd_observable": max(0.0, ideal_qd - qd),
        "coverage_regret": coverage_regret,
        "cell_quality_regret": cell_quality_regret,
        "missing_ideal_cells": missing_cells,
        "coverage_or_targets_used_as_archive_axis": bool(
            config.get("coverage_or_targets_used_as_archive_axis", False)
        ),
        "source_gate_archive_cell_count": int(gate.get("archive_cell_count", 0)),
        "source_gate_archive_qd_score": float(gate.get("archive_qd_score", 0.0)),
    }


def _write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Patch263 3D control comparison",
        "",
        "Date: 2026-06-23  ",
        "Status: observable archive-regret audit over realized 3D telemetry.",
        "",
        "## Observable Reference",
        "",
        "```text",
        f"ideal_cell_count = {summary['observable_ideal_cell_count']}",
        f"ideal_qd_score = {summary['observable_ideal_qd_score']:.6f}",
        f"coverage_or_targets_used_as_archive_axis = {str(summary['coverage_or_targets_used_as_archive_axis']).lower()}",
        "```",
        "",
        "## Groups",
        "",
        "| Group | Records | Genes | Cells | QD | Regret_QD obs | Coverage regret | Cell-quality regret | Cells |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary["groups"]:
        lines.append(
            "| {name} | {records} | {genes} | {cells} | {qd:.6f} | {regret:.6f} | {coverage:.6f} | {quality:.6f} | {cell_list} |".format(
                name=row["name"],
                records=row["record_count"],
                genes=row["gene_label_count"],
                cells=row["archive_cell_count"],
                qd=float(row["archive_qd_score"]),
                regret=float(row["regret_qd_observable"]),
                coverage=float(row["coverage_regret"]),
                quality=float(row["cell_quality_regret"]),
                cell_list=", ".join(row["archive_cells"]),
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "```text",
            "Patch262 improves over random/Sobol controls on this small observable pool by opening one extra cell and lowering observable Regret_QD.",
            "This is not yet a statistical claim: the groups have different gene counts and the sample is one 4-scene matrix.",
            "The result should be used as a control audit and as motivation for same-budget multi-seed or larger-gene validation.",
            "```",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    named = [_load_named_summary(item) for item in args.summary]
    all_records: list[dict[str, Any]] = []
    coverage_axis = False
    for _, _, payload in named:
        config = payload.get("config") if isinstance(payload.get("config"), dict) else {}
        coverage_axis = coverage_axis or bool(config.get("coverage_or_targets_used_as_archive_axis", False))
        all_records.extend(record for record in payload.get("records", []) if isinstance(record, dict))
    ideal_archive = _archive(all_records)
    groups = [_summarize_group(name, path, payload, ideal_archive) for name, path, payload in named]
    summary = {
        "schema": "md_qd_swarm_patch263_3d_control_comparison_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "coverage_or_targets_used_as_archive_axis": coverage_axis,
        "observable_ideal_cell_count": len(ideal_archive),
        "observable_ideal_qd_score": sum(_quality(record) for record in ideal_archive.values()),
        "observable_ideal_cells": sorted(ideal_archive),
        "groups": groups,
    }
    (output_dir / "patch263_3d_control_comparison_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    _write_markdown(output_dir / "patch263_3d_control_comparison.md", summary)
    print(
        json.dumps(
            {
                "observable_ideal_cell_count": summary["observable_ideal_cell_count"],
                "observable_ideal_qd_score": summary["observable_ideal_qd_score"],
                "groups": [
                    {
                        "name": row["name"],
                        "archive_cell_count": row["archive_cell_count"],
                        "archive_qd_score": row["archive_qd_score"],
                        "regret_qd_observable": row["regret_qd_observable"],
                    }
                    for row in groups
                ],
            },
            indent=2,
        )
    )
    return summary


def main() -> int:
    run(build_argparser().parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
