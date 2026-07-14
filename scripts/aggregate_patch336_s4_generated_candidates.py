"""Aggregate S4 generated candidates under the Patch336 frozen descriptor contract.

This script does not run IsaacLab. It scans completed Patch331/Patch334-style
candidate audit and task-scoring outputs, writes a frozen 8x8 paper-facing
summary, and writes a 4x4 ablation summary when available.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "datasets" / "s4_rescue_50x50x8_2026-06-23"
DEFAULT_REGISTRY = DATASET_DIR / "debug" / "patch331_s4_generated_candidate_registry_2026-06-25.json"
DEFAULT_DESCRIPTOR_CONFIG = DATASET_DIR / "configs" / "s4_frozen_descriptor_patch336.json"
DEFAULT_OUTPUT_DIR = DATASET_DIR / "parsed_csv"


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _candidate_lookup(registry_path: Path) -> dict[str, dict[str, Any]]:
    registry = _load_json(registry_path)
    out: dict[str, dict[str, Any]] = {}
    for item in registry.get("candidates", []):
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", ""))
        if label:
            out[label] = item
    return out


def _task_by_run_dir(results_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for path in results_dir.glob("patch33*_s4_v2*_task_scoring_2026-06-25/patch281v2_s4_task_scoring.json"):
        try:
            data = _load_json(path)
        except json.JSONDecodeError:
            continue
        for row in data.get("rows", []):
            if not isinstance(row, dict):
                continue
            run_dir = str(row.get("run_dir", ""))
            if run_dir:
                out[str(Path(run_dir).resolve())] = row
    return out


def _audit_records(results_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in results_dir.glob("patch33*_s4_v2*_archive_audit_8x8_2026-06-25/patch269_virtual_slot_archive_audit_summary.json"):
        try:
            data = _load_json(path)
        except json.JSONDecodeError:
            continue
        for row in data.get("records", []):
            if isinstance(row, dict):
                row = dict(row)
                row["_audit_summary_path"] = str(path)
                records.append(row)
    return records


def _infer_registry_label(record: dict[str, Any]) -> str:
    label = str(record.get("override_gene_label", ""))
    if label.startswith("patch334_s4_v2_sobol_idx23_"):
        label = label.replace("patch334_s4_v2_sobol_idx23_", "patch331_s4_v2_", 1)
    source_map = {
        "patch329_s4_v2_minimal_schemafix_safety_aware_qd_z0pair": "patch331_s4_v2_safety_aware_qd_source00",
        "patch330_s4_v2_safety_idx1_safety_aware_qd_z1pair": "patch331_s4_v2_safety_aware_qd_source01",
        "patch330_s4_v2_safety_idx2_safety_aware_qd_z2pair_zpush": "patch331_s4_v2_safety_aware_qd_source02",
        "patch330_s4_v2_random_idx3_random_safe_0": "patch331_s4_v2_random_safe_source00",
        "patch330_s4_v2_random_idx4_random_safe_1": "patch331_s4_v2_random_safe_source01",
        "patch330_s4_v2_random_idx5_random_safe_2": "patch331_s4_v2_random_safe_source02",
        "patch330_s4_v2_sobol_idx6_sobol_safe_0": "patch331_s4_v2_sobol_safe_source00",
        "patch330_s4_v2_sobol_idx7_sobol_safe_1": "patch331_s4_v2_sobol_safe_source01",
        "patch330_s4_v2_sobol_idx8_sobol_safe_2": "patch331_s4_v2_sobol_safe_source02",
        "patch330_s4_v2_no_safety_idx9_no_safety_qd_0040": "patch331_s4_v2_no_safety_qd_source00",
        "patch330_s4_v2_no_safety_idx10_no_safety_qd_0044": "patch331_s4_v2_no_safety_qd_source01",
        "patch330_s4_v2_no_safety_idx11_no_safety_qd_0008": "patch331_s4_v2_no_safety_qd_source02",
    }
    if label in source_map:
        return source_map[label]
    return label


def _mode(item: dict[str, Any]) -> str:
    meta = item.get("generation_metadata")
    return str(meta.get("mode", "")) if isinstance(meta, dict) else ""


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _candidate_rows(
    *,
    registry_path: Path,
    descriptor_config_path: Path,
    results_dir: Path,
) -> list[dict[str, Any]]:
    lookup = _candidate_lookup(registry_path)
    task_rows = _task_by_run_dir(results_dir)
    rows_by_label: dict[str, dict[str, Any]] = {}
    for record in _audit_records(results_dir):
        label = _infer_registry_label(record)
        registry_item = lookup.get(label, {})
        run_dir = Path(str(record.get("run_dir", ""))).resolve()
        task = task_rows.get(str(run_dir), {})
        constraint = record.get("constraint_report") if isinstance(record.get("constraint_report"), dict) else {}
        descriptor = record.get("descriptor") if isinstance(record.get("descriptor"), dict) else {}
        row = {
                "candidate_label": label,
                "global_index": registry_item.get("global_index", ""),
                "family": registry_item.get("family", ""),
                "family_ordinal": registry_item.get("family_ordinal", ""),
                "generation_mode": _mode(registry_item),
                "source_dir": registry_item.get("source_dir", ""),
                "feasible": bool(record.get("feasible", False)),
                "cell_8x8": record.get("cell_id", ""),
                "archive_quality": _as_float(record.get("quality")),
                "task_quality": _as_float(task.get("task_quality_score")),
                "task_smoke_pass": bool(task.get("task_smoke_pass", False)),
                "target_coverage_rate": _as_float(task.get("target_coverage_rate")),
                "boundary_inside_ratio": _as_float(task.get("boundary_inside_ratio")),
                "min_sep_3d_m": _as_float(constraint.get("min_pairwise_distance_3d_m")),
                "max_xy_error_m": _as_float(constraint.get("max_xy_error_m")),
                "max_z_error_m": _as_float(constraint.get("max_z_error_m")),
                "z_span_tail_mean_m": _as_float(descriptor.get("z_span_tail_mean_m")),
                "pair3d_tail_mean_m": _as_float(descriptor.get("mean_pairwise_distance_tail_3d_m")),
                "run_dir": record.get("run_dir", ""),
                "audit_summary_path": _rel(Path(str(record.get("_audit_summary_path")))),
                "descriptor_contract": _rel(descriptor_config_path),
            }
        old = rows_by_label.get(label)
        if old is None:
            rows_by_label[label] = row
            continue
        old_path = ROOT / str(old.get("audit_summary_path", ""))
        new_path = Path(str(record.get("_audit_summary_path", "")))
        old_mtime = old_path.stat().st_mtime if old_path.exists() else -1.0
        new_mtime = new_path.stat().st_mtime if new_path.exists() else -1.0
        if new_mtime >= old_mtime:
            rows_by_label[label] = row
    rows = list(rows_by_label.values())
    rows.sort(key=lambda r: (str(r.get("family")), int(r.get("global_index") or 999999)))
    return rows


def _family_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_family[str(row.get("family", ""))].append(row)
    out: list[dict[str, Any]] = []
    for family, group in sorted(by_family.items()):
        feasible = [row for row in group if bool(row.get("feasible"))]
        archive: dict[str, dict[str, Any]] = {}
        for row in feasible:
            cell = str(row.get("cell_8x8", ""))
            if not cell:
                continue
            if cell not in archive or _as_float(row.get("archive_quality")) > _as_float(archive[cell].get("archive_quality")):
                archive[cell] = row
        task_values = [_as_float(row.get("task_quality")) for row in group]
        out.append(
            {
                "family": family,
                "records": len(group),
                "feasible": len(feasible),
                "archive_cells_8x8": len(archive),
                "archive_cells_names_8x8": ";".join(sorted(archive)),
                "archive_qd_score_8x8": sum(max(0.0, _as_float(row.get("archive_quality"))) for row in archive.values()),
                "mean_task_quality": sum(task_values) / max(1, len(task_values)),
                "best_task_quality": max(task_values) if task_values else 0.0,
                "worst_min_sep_3d_m": min((_as_float(row.get("min_sep_3d_m")) for row in group), default=0.0),
                "worst_max_xy_error_m": max((_as_float(row.get("max_xy_error_m")) for row in group), default=0.0),
                "worst_max_z_error_m": max((_as_float(row.get("max_z_error_m")) for row in group), default=0.0),
                "claim_boundary": "Patch336 frozen 8x8 aggregate; generated candidates are diagnostic until Route B closed-loop exists.",
            }
        )
    return out


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    parser.add_argument("--descriptor-config", default=str(DEFAULT_DESCRIPTOR_CONFIG))
    parser.add_argument("--results-dir", default=str(DATASET_DIR / "results"))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--prefix", default="patch336_s4_generated_candidates")
    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    registry_path = Path(args.registry)
    if not registry_path.is_absolute():
        registry_path = ROOT / registry_path
    descriptor_config_path = Path(args.descriptor_config)
    if not descriptor_config_path.is_absolute():
        descriptor_config_path = ROOT / descriptor_config_path
    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = ROOT / results_dir
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    descriptor_config = _load_json(descriptor_config_path)
    rows = _candidate_rows(
        registry_path=registry_path,
        descriptor_config_path=descriptor_config_path,
        results_dir=results_dir,
    )
    summary = _family_summary(rows)
    candidate_csv = output_dir / f"{args.prefix}_candidate_rows_8x8.csv"
    summary_csv = output_dir / f"{args.prefix}_family_summary_8x8.csv"
    summary_json = output_dir / f"{args.prefix}_family_summary_8x8.json"
    _write_csv(candidate_csv, rows)
    _write_csv(summary_csv, summary)
    payload = {
        "schema": "md_qd_swarm_patch336_s4_generated_candidate_aggregate_v1",
        "descriptor_config": descriptor_config,
        "registry": _rel(registry_path),
        "candidate_rows": _rel(candidate_csv),
        "family_summary_csv": _rel(summary_csv),
        "completed_candidate_count": len(rows),
        "family_summary": summary,
        "claim_boundary": [
            "This is a frozen 8x8 aggregate over completed generated-candidate S4 live loops.",
            "It is not a Route B closed-loop emitter result.",
            "4x4 coarse bins should only be used as an ablation."
        ],
    }
    summary_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def main() -> int:
    run(build_argparser().parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
