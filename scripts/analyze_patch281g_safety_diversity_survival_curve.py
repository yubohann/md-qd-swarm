"""Patch281G: safety-diversity survival curves from Patch281F telemetry.

This is an offline audit over already realized IsaacLab cf2x telemetry.  It
does not re-run the simulator and does not make safety a diversity axis.  Safety
thresholds gate archive survival; realized descriptor cells remain the same
z-span / 3D-pairwise cells used in Patch269/Patch281F.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from mdqd.io import read_json, write_json


PACK_DIR = ROOT / "paper_notes" / "swevo_reference_pack_2026-06-23"
DEFAULT_INPUTS = [
    PACK_DIR / "patch281f_room_full_3d_scaling_audit_2026-06-23" / "patch269_virtual_slot_archive_audit_summary.json",
    PACK_DIR / "patch281f_medium_full_3d_scaling_audit_2026-06-23" / "patch269_virtual_slot_archive_audit_summary.json",
]
DEFAULT_OUTPUT_DIR = PACK_DIR / "patch281g_safety_diversity_survival_curve_2026-06-23"


GROUP_ORDER = [
    "safety_aware_qd",
    "random_safe",
    "sobol_safe",
    "no_safety_qd",
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-summary", action="append", default=None)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--min-separation-thresholds",
        default="0.30,0.34,0.38,0.42,0.46,0.50,0.54",
        help="Comma-separated realized min 3D separation thresholds in meters.",
    )
    return parser


def _resolve(path_raw: str | Path) -> Path:
    path = Path(path_raw)
    if not path.is_absolute():
        path = ROOT / path
    return path


def _rel(path: Path | str) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _scale_name(summary_path: Path) -> str:
    text = str(summary_path).lower()
    if "patch281f_room" in text:
        return "room_10x10x4"
    if "patch281f_medium" in text:
        return "medium_20x20x6"
    return summary_path.parent.name


def _group(record: dict[str, Any]) -> str:
    label = str(record.get("override_gene_label") or "").lower()
    if "safety_aware_qd" in label:
        return "safety_aware_qd"
    if "random_safe" in label:
        return "random_safe"
    if "sobol_safe" in label:
        return "sobol_safe"
    if "no_safety_qd" in label:
        return "no_safety_qd"
    return "other"


def _passes(record: dict[str, Any], *, min_sep_m: float, max_xy_m: float, max_z_m: float) -> bool:
    constraints = record.get("constraint_report") if isinstance(record.get("constraint_report"), dict) else {}
    return (
        bool(record.get("ok", False))
        and bool(record.get("feasible", False))
        and not bool(constraints.get("policy_input_contains_descriptor_target", True))
        and not bool(constraints.get("rotor_level_training", True))
        and _float(constraints.get("min_pairwise_distance_3d_m")) >= float(min_sep_m)
        and _float(constraints.get("max_xy_error_m"), 999.0) <= float(max_xy_m)
        and _float(constraints.get("max_z_error_m"), 999.0) <= float(max_z_m)
    )


def _archive(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        cell = str(row.get("cell_id") or "unknown")
        if cell not in out or _float(row.get("quality")) > _float(out[cell].get("quality")):
            out[cell] = row
    return out


def _threshold_rows(summary: dict[str, Any], *, scale: str, thresholds: list[float]) -> list[dict[str, Any]]:
    config = summary.get("config") if isinstance(summary.get("config"), dict) else {}
    records = [row for row in summary.get("records", []) if isinstance(row, dict)]
    max_xy_m = 0.90 if scale.startswith("room") else 1.05
    max_z_m = 0.65 if scale.startswith("room") else 0.80
    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        for group in GROUP_ORDER:
            group_records = [row for row in records if _group(row) == group]
            survivors = [
                row
                for row in group_records
                if _passes(row, min_sep_m=float(threshold), max_xy_m=max_xy_m, max_z_m=max_z_m)
            ]
            archive = _archive(survivors)
            qd = sum(_float(row.get("quality")) for row in archive.values())
            rows.append(
                {
                    "scale": scale,
                    "group": group,
                    "min_separation_threshold_m": float(threshold),
                    "record_count": len(group_records),
                    "survivor_count": len(survivors),
                    "survival_rate": len(survivors) / max(1, len(group_records)),
                    "archive_cell_count": len(archive),
                    "archive_cells": sorted(archive),
                    "archive_qd_score": qd,
                    "max_xy_error_gate_m": max_xy_m,
                    "max_z_error_gate_m": max_z_m,
                    "source_archive_axes": config.get("archive_axes"),
                    "coverage_or_targets_used_as_archive_axis": False,
                }
            )
    return rows


def _advantage_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    keys = sorted({(row["scale"], row["min_separation_threshold_m"]) for row in rows})
    for scale, threshold in keys:
        subset = [row for row in rows if row["scale"] == scale and row["min_separation_threshold_m"] == threshold]
        ours = next((row for row in subset if row["group"] == "safety_aware_qd"), None)
        baselines = [row for row in subset if row["group"] != "safety_aware_qd"]
        if ours is None or not baselines:
            continue
        best_baseline_cells = max(int(row["archive_cell_count"]) for row in baselines)
        best_baseline_qd = max(float(row["archive_qd_score"]) for row in baselines)
        best_baseline_survival = max(float(row["survival_rate"]) for row in baselines)
        out.append(
            {
                "scale": scale,
                "min_separation_threshold_m": threshold,
                "ours_cells": int(ours["archive_cell_count"]),
                "best_baseline_cells": best_baseline_cells,
                "cell_advantage": int(ours["archive_cell_count"]) - best_baseline_cells,
                "ours_qd": float(ours["archive_qd_score"]),
                "best_baseline_qd": best_baseline_qd,
                "qd_advantage": float(ours["archive_qd_score"]) - best_baseline_qd,
                "ours_survival": float(ours["survival_rate"]),
                "best_baseline_survival": best_baseline_survival,
                "survival_advantage": float(ours["survival_rate"]) - best_baseline_survival,
            }
        )
    return out


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# Patch281G safety-diversity survival curve",
        "",
        "日期：2026-06-23",
        "",
        "## Scope",
        "",
        "This is an offline threshold audit over Patch281F realized IsaacLab telemetry.",
        "",
        "```text",
        "Safety thresholds gate archive survival.",
        "Safety is not used as a diversity axis.",
        "Archive axes remain realized z_span_tail_mean_m and mean_pairwise_distance_tail_3d_m.",
        "Coverage / success rate are not archive diversity axes.",
        "```",
        "",
        "## Group Curves",
        "",
        "| Scale | MinSep | Group | Survivors | Survival | Cells | QD | Cells list |",
        "|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in payload["rows"]:
        lines.append(
            "| {scale} | {thr:.2f} | {group} | {survivors}/{records} | {survival:.3f} | {cells} | {qd:.6f} | {cell_list} |".format(
                scale=row["scale"],
                thr=float(row["min_separation_threshold_m"]),
                group=row["group"],
                survivors=int(row["survivor_count"]),
                records=int(row["record_count"]),
                survival=float(row["survival_rate"]),
                cells=int(row["archive_cell_count"]),
                qd=float(row["archive_qd_score"]),
                cell_list=", ".join(row["archive_cells"]),
            )
        )
    lines.extend(
        [
            "",
            "## Ours Versus Best Baseline",
            "",
            "| Scale | MinSep | Ours cells | Best baseline cells | Cell adv | Ours QD | Best baseline QD | QD adv | Ours survival | Best baseline survival |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload["advantage_rows"]:
        lines.append(
            "| {scale} | {thr:.2f} | {ocells} | {bcells} | {cadv} | {oqd:.6f} | {bqd:.6f} | {qadv:.6f} | {osurv:.3f} | {bsurv:.3f} |".format(
                scale=row["scale"],
                thr=float(row["min_separation_threshold_m"]),
                ocells=int(row["ours_cells"]),
                bcells=int(row["best_baseline_cells"]),
                cadv=int(row["cell_advantage"]),
                oqd=float(row["ours_qd"]),
                bqd=float(row["best_baseline_qd"]),
                qadv=float(row["qd_advantage"]),
                osurv=float(row["ours_survival"]),
                bsurv=float(row["best_baseline_survival"]),
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "```text",
            "This curve answers how stricter realized safety thresholds compress feasible QD archive diversity.",
            "If all groups are feasible at the nominal gate, the stricter min-separation sweep reveals which archives survive additional safety pressure.",
            "Do not claim formal safety: this is realized telemetry thresholding, not a CBF theorem or online QP shield.",
            "```",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    inputs = [_resolve(path) for path in (args.input_summary or DEFAULT_INPUTS)]
    thresholds = [float(item.strip()) for item in str(args.min_separation_thresholds).split(",") if item.strip()]
    rows: list[dict[str, Any]] = []
    loaded_inputs = []
    for path in inputs:
        summary = read_json(path)
        scale = _scale_name(path)
        loaded_inputs.append({"scale": scale, "path": _rel(path)})
        rows.extend(_threshold_rows(summary, scale=scale, thresholds=thresholds))
    payload = {
        "schema": "md_qd_swarm_patch281g_safety_diversity_survival_curve_v1",
        "inputs": loaded_inputs,
        "thresholds": thresholds,
        "rows": rows,
        "advantage_rows": _advantage_rows(rows),
        "claim_scope": "offline realized-telemetry survival curve; not formal safety and not a new simulator rollout",
    }
    write_json(output_dir / "patch281g_safety_diversity_survival_curve_summary.json", payload)
    _write_markdown(output_dir / "patch281g_safety_diversity_survival_curve.md", payload)
    print(json.dumps({"rows": len(rows), "advantage_rows": len(payload["advantage_rows"]), "output_dir": _rel(output_dir)}, indent=2))
    return payload


def main() -> int:
    run(build_argparser().parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
