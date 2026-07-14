"""Patch243: build a minimal 3D archive from Patch242 live cf2x telemetry.

Patch242 closed the live high-level policy-loop bridge.  Patch243 extracts
behavior descriptors from those realized 3D trajectories and performs a small
archive update smoke.  This is still not formal 3D validation: it has one
source gene/checkpoint and no archive-survival or Regret_QD comparison.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from mdqd.archive import QDArchive
from mdqd.descriptors import Descriptor
from mdqd.io import append_jsonl, read_json, write_json


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "patch243_3d_archive_update_smoke_2026-06-23"
DEFAULT_REPORTS = [
    ROOT / "results" / f"patch242_live_cf2x_policy_loop_{scene}" / "patch242_live_cf2x_policy_loop_report.json"
    for scene in ("downtown", "brownstone", "citytower", "restaurant")
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", nargs="*", default=[str(path) for path in DEFAULT_REPORTS])
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--bins", type=int, default=3)
    parser.add_argument("--max-compactness-distance-m", type=float, default=2.0)
    parser.add_argument("--base-communication-radius-m", type=float, default=0.50)
    parser.add_argument("--communication-radius-gain-m", type=float, default=0.80)
    return parser


def _rel(path: Path | str) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _pairwise_xy(positions: np.ndarray) -> np.ndarray:
    pairs: list[float] = []
    for i in range(positions.shape[0]):
        for j in range(i + 1, positions.shape[0]):
            pairs.append(float(np.linalg.norm(positions[i, :2] - positions[j, :2])))
    return np.asarray(pairs, dtype=np.float32)


def _trajectory_arrays(telemetry: dict[str, Any]) -> np.ndarray:
    rows = telemetry.get("records") if isinstance(telemetry.get("records"), list) else []
    positions = [row.get("root_pos_w") for row in rows if isinstance(row.get("root_pos_w"), list)]
    if not positions:
        raise ValueError("Telemetry has no root_pos_w records.")
    array = np.asarray(positions, dtype=np.float32)
    if array.ndim != 3 or array.shape[1] < 2 or array.shape[2] < 3:
        raise ValueError(f"Unexpected root_pos_w array shape: {array.shape}.")
    return array[:, :, :3]


def _gene_values(report: dict[str, Any]) -> list[float]:
    gene = report.get("gene") if isinstance(report.get("gene"), dict) else {}
    values = gene.get("values")
    if not isinstance(values, list) or len(values) != 4:
        return [0.5, 0.5, 0.5, 0.5]
    return [float(value) for value in values]


def _descriptor_from_trajectory(
    *,
    report: dict[str, Any],
    telemetry: dict[str, Any],
    max_compactness_distance_m: float,
    communication_radius_m: float,
) -> tuple[Descriptor, dict[str, float]]:
    positions = _trajectory_arrays(telemetry)
    pairwise_by_t = [_pairwise_xy(frame) for frame in positions]
    pairwise_values = np.concatenate([row for row in pairwise_by_t if row.size > 0])
    if pairwise_values.size == 0:
        raise ValueError("Need at least two agents for pairwise descriptor extraction.")

    step_delta = np.linalg.norm(np.diff(positions[:, :, :2], axis=0), axis=2) if positions.shape[0] > 1 else np.zeros((1, positions.shape[1]))
    neighbor_fractions = [float((row <= communication_radius_m).mean()) for row in pairwise_by_t if row.size > 0]
    mean_pairwise = float(pairwise_values.mean())
    min_pairwise = float(pairwise_values.min())
    z_values = positions[:, :, 2]
    z_span_by_t = z_values.max(axis=1) - z_values.min(axis=1)

    formation_compactness = _clip(1.0 - mean_pairwise / max(1e-6, max_compactness_distance_m))
    communication_neighbor_load = _clip(mean(neighbor_fractions) if neighbor_fractions else 0.0)
    path_aggressiveness = _clip(float(step_delta.mean()) / 0.20)
    vertical_stability = _clip(1.0 - float(z_span_by_t.mean()) / 0.20)

    descriptor = Descriptor(
        names=("formation_compactness_3d", "communication_neighbor_load_3d"),
        values=(formation_compactness, communication_neighbor_load),
    )
    metrics = {
        "formation_compactness_3d": formation_compactness,
        "communication_neighbor_load_3d": communication_neighbor_load,
        "path_aggressiveness_3d": path_aggressiveness,
        "vertical_stability_3d": vertical_stability,
        "mean_pairwise_xy_m": mean_pairwise,
        "min_pairwise_xy_m": min_pairwise,
        "mean_step_xy_delta_m": float(step_delta.mean()) if step_delta.size else 0.0,
        "mean_z_span_m": float(z_span_by_t.mean()),
        "max_xy_target_error_m": float((report.get("xy_target_error_m") or {}).get("max", 0.0)),
        "max_abs_z_error_m": float((report.get("z_error_m") or {}).get("max", 0.0)),
        "root_pairwise_min_xy_m": float(report.get("root_pairwise_min_xy_m", min_pairwise)),
        "communication_radius_m": communication_radius_m,
    }
    return descriptor, metrics


def _quality(report: dict[str, Any], metrics: dict[str, float]) -> float:
    xy_score = 1.0 - metrics["max_xy_target_error_m"] / 0.75
    z_score = 1.0 - metrics["max_abs_z_error_m"] / 0.20
    sep_score = metrics["root_pairwise_min_xy_m"] / 0.25
    return _clip(0.45 * _clip(xy_score) + 0.35 * _clip(z_score) + 0.20 * _clip(sep_score))


def _write_markdown(path: Path, summary: dict[str, Any]) -> None:
    gate = summary["gate"]
    rows = []
    for row in summary["records"]:
        desc = row["descriptor"]["values"]
        rows.append(
            "| {scene} | {cell} | {quality:.4f} | {d0:.4f} | {d1:.4f} | {mean_pair:.4f} | {comm_radius:.4f} |".format(
                scene=row["scene_key"],
                cell=row["cell_id"],
                quality=row["quality"],
                d0=desc[0],
                d1=desc[1],
                mean_pair=row["metrics"]["mean_pairwise_xy_m"],
                comm_radius=row["metrics"]["communication_radius_m"],
            )
        )
    text = "\n".join(
        [
            "# Patch243 3D archive update smoke",
            "",
            "Date: 2026-06-23  ",
            "Status: minimal 3D trajectory descriptor/archive smoke; not formal validation.",
            "",
            "## Result",
            "",
            "```text",
            f"payload_count = {gate['payload_count']}",
            f"trajectory_descriptor_extracted_payload_count = {gate['trajectory_descriptor_extracted_payload_count']}",
            f"archive_update_attempt_count = {gate['archive_update_attempt_count']}",
            f"accepted_archive_update_count = {gate['accepted_archive_update_count']}",
            f"archive_cell_count = {gate['archive_cell_count']}",
            f"archive_coverage = {gate['archive_coverage']:.6f}",
            f"archive_qd_score = {gate['archive_qd_score']:.6f}",
            f"archive_update_smoke_pass = {str(gate['archive_update_smoke_pass']).lower()}",
            f"formal_3d_validation_pass = {str(gate['formal_3d_validation_pass']).lower()}",
            "```",
            "",
            "| Scene | Cell | Quality | compactness_3d | comm_neighbor_load_3d | mean pairwise xy m | comm radius m |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
            "## Decision",
            "",
            "Keep this as the first minimal archive-update smoke using realized 3D cf2x trajectories.",
            "",
            "Do not promote it to formal IsaacLab / Urban SAR-Coverage validation because it uses one source gene/checkpoint, no multi-gene QD search, no held-out archive survival, and no Regret_QD baseline comparison.",
            "",
            "Archive axes are non-quality behavior axes:",
            "",
            "```text",
            "formation_compactness_3d",
            "communication_neighbor_load_3d",
            "```",
            "",
            "Coverage/targets are intentionally not used as archive axes.",
        ]
    )
    path.write_text(text + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "patch243_3d_archive_records.jsonl"
    if records_path.exists():
        records_path.unlink()

    archive = QDArchive(bins=int(args.bins), descriptor_dim=2)
    records: list[dict[str, Any]] = []
    accepted = 0
    for report_path_raw in args.reports:
        report_path = Path(report_path_raw)
        if not report_path.is_absolute():
            report_path = ROOT / report_path
        report = read_json(report_path)
        telemetry_path = Path(str(report.get("telemetry_path")))
        if not telemetry_path.is_absolute():
            telemetry_path = ROOT / telemetry_path
        telemetry = read_json(telemetry_path)
        gene = _gene_values(report)
        communication_radius = float(args.base_communication_radius_m) + float(args.communication_radius_gain_m) * gene[2]
        descriptor, metrics = _descriptor_from_trajectory(
            report=report,
            telemetry=telemetry,
            max_compactness_distance_m=float(args.max_compactness_distance_m),
            communication_radius_m=communication_radius,
        )
        quality = _quality(report, metrics)
        record = {
            "candidate_id": f"patch243_{report.get('scene_key')}_{report.get('source_trace_payload')}",
            "scene_key": report.get("scene_key"),
            "source_trace_payload": report.get("source_trace_payload"),
            "gene_override_active": bool(report.get("gene_override_active")),
            "override_gene_label": report.get("override_gene_label"),
            "source_run": report.get("source_run"),
            "policy_id": report.get("policy_id"),
            "checkpoint_id": report.get("checkpoint_id"),
            "gene": report.get("gene"),
            "source_gene": report.get("source_gene"),
            "descriptor": descriptor.to_dict(),
            "metrics": metrics,
            "quality": quality,
            "constraint_report": {
                "feasible": bool(report.get("ok")),
                "violation_count": 0 if report.get("ok") else 1,
                "constraint_violation": 0.0 if report.get("ok") else 1.0,
            },
            "report_path": _rel(report_path),
            "telemetry_path": _rel(telemetry_path),
            "claim_scope": "realized 3D trajectory descriptor archive-update smoke only",
        }
        if archive.update(descriptor=descriptor, quality=quality, record=record, update_rule="feasibility_first"):
            accepted += 1
        record["cell_id"] = archive.cell_id(descriptor)
        records.append(record)
        append_jsonl(records_path, record)

    archive_payload = archive.to_dict()
    summary = {
        "schema": "md_qd_swarm_patch243_3d_archive_update_smoke_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "bins": int(args.bins),
            "archive_descriptor_names": ["formation_compactness_3d", "communication_neighbor_load_3d"],
            "coverage_or_targets_used_as_archive_axis": False,
            "max_compactness_distance_m": float(args.max_compactness_distance_m),
            "base_communication_radius_m": float(args.base_communication_radius_m),
            "communication_radius_gain_m": float(args.communication_radius_gain_m),
        },
        "gate": {
            "payload_count": len(records),
            "trajectory_descriptor_extracted_payload_count": len(records),
            "archive_update_attempt_count": len(records),
            "accepted_archive_update_count": accepted,
            "archive_cell_count": archive_payload["cell_count"],
            "archive_coverage": archive_payload["coverage"],
            "archive_qd_score": archive_payload["qd_score"],
            "archive_update_smoke_pass": bool(records and archive_payload["cell_count"] >= 1 and all(row["constraint_report"]["feasible"] for row in records)),
            "formal_3d_validation_pass": False,
        },
        "claim_scope": "minimal 3D realized-trajectory descriptor/archive update smoke; not multi-gene formal validation",
        "records": records,
        "archive": archive_payload,
        "limitations": [
            "single source gene/checkpoint",
            "low-level controller remains hover_pd",
            "no multi-gene QD search in 3D",
            "no held-out archive survival audit",
            "no Regret_QD baseline comparison",
        ],
    }
    write_json(output_dir / "patch243_3d_archive_update_smoke_summary.json", summary)
    write_json(output_dir / "patch243_3d_archive.json", archive_payload)
    _write_markdown(output_dir / "patch243_3d_archive_update_smoke.md", summary)
    print(json.dumps(summary["gate"], indent=2))
    return summary


def main() -> int:
    summary = run(build_argparser().parse_args())
    return 0 if summary["gate"]["archive_update_smoke_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
