"""Summarize Patch75 online shadow inference for the cf2x tracker imitation model."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from mdqd.io import read_json, write_json


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORTS = [
    (
        "rescue",
        ROOT
        / "results/isaaclab_multirotor_cf2x_hover_pd_patch75_rescue_tracker_shadow_inference/cf2x_multirotor_smoke_report.json",
    ),
    (
        "formation",
        ROOT
        / "results/isaaclab_multirotor_cf2x_hover_pd_patch75_formation_tracker_shadow_inference/cf2x_multirotor_smoke_report.json",
    ),
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper_notes/cf2x_tracker_shadow_patch75")
    return parser


def _mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def _mission_row(mission: str, path: Path) -> dict[str, Any]:
    payload = read_json(path)
    shadow = payload.get("tracker_imitation_shadow") or {}
    telemetry = payload.get("tracker_telemetry") or {}
    worst = shadow.get("worst_label_error") or {}
    per_label_mae = shadow.get("per_label_mae") or {}
    per_label_max = shadow.get("per_label_max_abs_error") or {}
    per_instance = payload.get("per_instance") or []
    final_xy = [float(row.get("final_xy_target_error_m", 0.0)) for row in per_instance]
    max_xy = [float(row.get("max_xy_target_error_m", 0.0)) for row in per_instance]
    max_z = [float(row.get("max_abs_z_error_m", 0.0)) for row in per_instance]
    return {
        "mission": mission,
        "report_path": str(path),
        "ok": bool(payload.get("ok", False)),
        "control_mode": payload.get("control_mode"),
        "learned_controller": bool(payload.get("learned_controller", True)),
        "learned_tracker_shadow_inference": bool(payload.get("learned_tracker_shadow_inference", False)),
        "model": shadow.get("model"),
        "shadow_sample_count": int(shadow.get("sample_count", 0)),
        "overall_mae": float(shadow.get("overall_mae", 0.0)),
        "thrust_mae_n": float(shadow.get("thrust_mae_n", 0.0)),
        "wrench_mae": float(shadow.get("wrench_mae", 0.0)),
        "wrench_fz_mae": float(per_label_mae.get("wrench_fz_n", 0.0)),
        "wrench_fz_max_abs_error": float(per_label_max.get("wrench_fz_n", 0.0)),
        "worst_label": worst.get("label"),
        "worst_step": int(worst.get("step", -1)),
        "worst_env_index": int(worst.get("env_index", -1)),
        "worst_abs_error": float(worst.get("abs_error", 0.0)),
        "telemetry_sample_count": int(telemetry.get("sample_count", 0)),
        "max_sampled_xy_target_error_m": float(telemetry.get("max_sampled_xy_target_error_m", 0.0)),
        "mean_sampled_xy_target_error_m": float(telemetry.get("mean_sampled_xy_target_error_m", 0.0)),
        "max_sampled_abs_z_error_m": float(telemetry.get("max_sampled_abs_z_error_m", 0.0)),
        "min_sampled_root_pairwise_xy_m": (
            float(telemetry["min_sampled_root_pairwise_xy_m"])
            if telemetry.get("min_sampled_root_pairwise_xy_m") is not None
            else None
        ),
        "mean_final_xy_target_error_m": _mean(final_xy),
        "max_final_xy_target_error_m": max(final_xy) if final_xy else 0.0,
        "max_per_env_xy_target_error_m": max(max_xy) if max_xy else 0.0,
        "max_per_env_abs_z_error_m": max(max_z) if max_z else 0.0,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "mission",
        "ok",
        "control_mode",
        "learned_controller",
        "learned_tracker_shadow_inference",
        "shadow_sample_count",
        "overall_mae",
        "thrust_mae_n",
        "wrench_mae",
        "wrench_fz_mae",
        "wrench_fz_max_abs_error",
        "worst_label",
        "worst_step",
        "worst_env_index",
        "worst_abs_error",
        "telemetry_sample_count",
        "max_sampled_xy_target_error_m",
        "mean_sampled_xy_target_error_m",
        "max_sampled_abs_z_error_m",
        "min_sampled_root_pairwise_xy_m",
        "mean_final_xy_target_error_m",
        "max_final_xy_target_error_m",
        "max_per_env_xy_target_error_m",
        "max_per_env_abs_z_error_m",
        "model",
        "report_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column) for column in columns})


def _write_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Patch75 cf2x Tracker Shadow Inference",
        "",
        "Patch75 runs the Patch74 supervised tracker model online inside the IsaacLab cf2x bridge as a shadow predictor only. The `hover_pd` controller still commands the vehicle.",
        "",
        "| Mission | Shadow samples | Overall MAE | Thrust MAE (N) | Wrench MAE | wrench_fz_n MAE | Worst abs error | Worst step | Max sampled xy (m) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {mission} | {shadow_sample_count} | {overall_mae:.6f} | {thrust_mae_n:.6f} | "
            "{wrench_mae:.6f} | {wrench_fz_mae:.6f} | {worst_abs_error:.6f} | {worst_step} | "
            "{max_sampled_xy_target_error_m:.6f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- The balanced-split Patch74 model keeps low online error on both rescue and formation shadow runs.",
            "- The dominant residual is still the startup vertical-wrench label, so closed-loop learned deployment needs a safety gate for early transient thrust commands.",
            "- This is evidence for online inference and distribution checking, not learned low-level cf2x control.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else (ROOT / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [_mission_row(mission, path) for mission, path in DEFAULT_REPORTS]
    combined_samples = sum(row["shadow_sample_count"] for row in rows)
    combined_overall_mae = (
        sum(row["overall_mae"] * row["shadow_sample_count"] for row in rows) / max(1, combined_samples)
    )
    worst = max(rows, key=lambda row: row["worst_abs_error"]) if rows else {}
    summary = {
        "schema": "md_qd_swarm_cf2x_tracker_shadow_patch75_v1",
        "rows": rows,
        "combined": {
            "shadow_sample_count": combined_samples,
            "weighted_overall_mae": combined_overall_mae,
            "worst_mission": worst.get("mission"),
            "worst_label": worst.get("worst_label"),
            "worst_step": worst.get("worst_step"),
            "worst_abs_error": worst.get("worst_abs_error"),
        },
        "outputs": {
            "json": str(output_dir / "cf2x_tracker_shadow_patch75_summary.json"),
            "csv": str(output_dir / "cf2x_tracker_shadow_patch75_summary.csv"),
            "markdown": str(output_dir / "cf2x_tracker_shadow_patch75_summary.md"),
        },
        "limits": [
            "The tracker imitation model runs shadow inference only.",
            "The active low-level controller remains the hand-coded hover_pd tracker.",
            "The result is not closed-loop learned hover, learned rotor-level control, or rotor-level task training.",
        ],
    }
    write_json(output_dir / "cf2x_tracker_shadow_patch75_summary.json", summary)
    _write_csv(output_dir / "cf2x_tracker_shadow_patch75_summary.csv", rows)
    _write_markdown(output_dir / "cf2x_tracker_shadow_patch75_summary.md", rows)
    print(summary["outputs"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
