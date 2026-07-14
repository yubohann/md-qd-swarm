"""Summarize cf2x online command timing sweeps.

Patch60-Patch65 created rescue and formation cf2x command-bridge runs at
35, 42, and 50 simulator steps per high-level command frame.  This script
turns those individual smoke reports into a compact paper-facing table.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from mdqd.io import read_json, write_json


RUNS = [
    {
        "patch": "Patch60",
        "mission": "rescue",
        "steps_per_frame": 35,
        "report": "results/isaaclab_multirotor_cf2x_hover_pd_patch60_online_policy_dense_multiagent_command_bridge_full/cf2x_multirotor_smoke_report.json",
    },
    {
        "patch": "Patch65",
        "mission": "rescue",
        "steps_per_frame": 42,
        "report": "results/isaaclab_multirotor_cf2x_hover_pd_patch65_online_rescue_mid_timing_dense_multiagent_command_bridge/cf2x_multirotor_smoke_report.json",
    },
    {
        "patch": "Patch62",
        "mission": "rescue",
        "steps_per_frame": 50,
        "report": "results/isaaclab_multirotor_cf2x_hover_pd_patch62_online_rescue_slow_timing_dense_multiagent_command_bridge/cf2x_multirotor_smoke_report.json",
    },
    {
        "patch": "Patch61",
        "mission": "formation",
        "steps_per_frame": 35,
        "report": "results/isaaclab_multirotor_cf2x_hover_pd_patch61_online_formation_dense_multiagent_command_bridge/cf2x_multirotor_smoke_report.json",
    },
    {
        "patch": "Patch64",
        "mission": "formation",
        "steps_per_frame": 42,
        "report": "results/isaaclab_multirotor_cf2x_hover_pd_patch64_online_formation_mid_timing_dense_multiagent_command_bridge/cf2x_multirotor_smoke_report.json",
    },
    {
        "patch": "Patch63",
        "mission": "formation",
        "steps_per_frame": 50,
        "report": "results/isaaclab_multirotor_cf2x_hover_pd_patch63_online_formation_slow_timing_dense_multiagent_command_bridge/cf2x_multirotor_smoke_report.json",
    },
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="paper_notes/cf2x_timing_sweep_patch66")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def _range(values: list[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "mean": 0.0, "max": 0.0}
    return {"min": min(values), "mean": _mean(values), "max": max(values)}


def _metrics_from_report(root: Path, spec: dict[str, Any]) -> dict[str, Any]:
    path = root / str(spec["report"])
    payload = read_json(path)
    per_instance = list(payload.get("per_instance") or [])
    final_xy = [float(row.get("final_xy_target_error_m", 0.0)) for row in per_instance]
    max_xy = [float(row.get("max_xy_target_error_m", 0.0)) for row in per_instance]
    vertical_delta = [float(row.get("vertical_delta_m", 0.0)) for row in per_instance]
    pairwise = payload.get("pairwise_separation") or {}
    root_pairwise = pairwise.get("root_xy") or {}
    target_pairwise = pairwise.get("target_xy") or {}
    bridge = payload.get("policy_trajectory_bridge") or {}
    online = bridge.get("online_policy") or payload.get("online_policy_trajectory") or {}
    online_metrics = online.get("metrics") or {}
    controller = payload.get("controller") or {}
    return {
        "patch": spec["patch"],
        "mission": spec["mission"],
        "steps_per_frame": int(spec["steps_per_frame"]),
        "sim_steps": int(payload.get("sim_steps", 0)),
        "report": str(spec["report"]),
        "trajectory_frames": int(bridge.get("source_frames", 0)),
        "online_steps": int(online.get("steps", 0)),
        "online_success": float(online_metrics.get("success_rate", 0.0)),
        "online_coverage": float(online_metrics.get("coverage_rate", 0.0)),
        "trajectory_scale": float(bridge.get("trajectory_scale", controller.get("trajectory_scale", 0.0))),
        "final_xy_target_error_m": _range(final_xy),
        "max_xy_target_error_m": _range(max_xy),
        "vertical_delta_m": _range(vertical_delta),
        "root_xy_min_pairwise_m": float(root_pairwise.get("min_xy_m", 0.0)),
        "root_xy_final_min_pairwise_m": float(root_pairwise.get("final_min_xy_m", 0.0)),
        "target_xy_min_pairwise_m": float(target_pairwise.get("min_xy_m", 0.0)),
        "target_xy_final_min_pairwise_m": float(target_pairwise.get("final_min_xy_m", 0.0)),
    }


def _best_row(rows: list[dict[str, Any]], key: str, mode: str) -> dict[str, Any]:
    if mode == "min":
        return min(rows, key=lambda row: float(row[key]))
    return max(rows, key=lambda row: float(row[key]))


def _mission_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_mission: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_mission.setdefault(str(row["mission"]), []).append(row)
    summaries: dict[str, Any] = {}
    for mission, mission_rows in by_mission.items():
        compact_rows = [
            {
                **row,
                "final_xy_mean": float(row["final_xy_target_error_m"]["mean"]),
                "final_xy_max": float(row["final_xy_target_error_m"]["max"]),
                "peak_xy_max": float(row["max_xy_target_error_m"]["max"]),
                "vertical_abs_mean": abs(float(row["vertical_delta_m"]["mean"])),
            }
            for row in mission_rows
        ]
        best_final = _best_row(compact_rows, "final_xy_mean", "min")
        best_peak = _best_row(compact_rows, "peak_xy_max", "min")
        best_sep = _best_row(compact_rows, "root_xy_min_pairwise_m", "max")
        summaries[mission] = {
            "best_final_tracking_patch": best_final["patch"],
            "best_final_tracking_steps_per_frame": best_final["steps_per_frame"],
            "best_final_xy_mean_m": best_final["final_xy_mean"],
            "best_peak_tracking_patch": best_peak["patch"],
            "best_peak_tracking_steps_per_frame": best_peak["steps_per_frame"],
            "best_peak_xy_max_m": best_peak["peak_xy_max"],
            "best_min_separation_patch": best_sep["patch"],
            "best_min_separation_steps_per_frame": best_sep["steps_per_frame"],
            "best_root_xy_min_pairwise_m": best_sep["root_xy_min_pairwise_m"],
        }
    return summaries


def _interpretation(summaries: dict[str, Any]) -> list[str]:
    return [
        "Rescue timing behaves like a command-bandwidth trade-off in this sweep: 50 steps/frame is best for final and peak tracking, while 42 steps/frame gives the largest observed root-separation margin.",
        "Formation timing is not a simple monotonic sweep: 35 steps/frame remains best for final convergence, 42 steps/frame is best for peak tracking and separation, and 50 steps/frame is an intermediate diagnostic point.",
        "All six runs use learned high-level commands plus a hand-coded low-level cf2x tracker; the sweep should be reported as bridge calibration, not learned rotor-level task control.",
    ]


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fieldnames = [
        "mission",
        "patch",
        "steps_per_frame",
        "sim_steps",
        "trajectory_frames",
        "online_steps",
        "online_success",
        "online_coverage",
        "final_xy_mean_m",
        "final_xy_min_m",
        "final_xy_max_m",
        "max_xy_mean_m",
        "max_xy_max_m",
        "vertical_delta_mean_m",
        "root_xy_min_pairwise_m",
        "root_xy_final_min_pairwise_m",
        "target_xy_min_pairwise_m",
        "report",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "mission": row["mission"],
                    "patch": row["patch"],
                    "steps_per_frame": row["steps_per_frame"],
                    "sim_steps": row["sim_steps"],
                    "trajectory_frames": row["trajectory_frames"],
                    "online_steps": row["online_steps"],
                    "online_success": f"{row['online_success']:.6f}",
                    "online_coverage": f"{row['online_coverage']:.6f}",
                    "final_xy_mean_m": f"{row['final_xy_target_error_m']['mean']:.8f}",
                    "final_xy_min_m": f"{row['final_xy_target_error_m']['min']:.8f}",
                    "final_xy_max_m": f"{row['final_xy_target_error_m']['max']:.8f}",
                    "max_xy_mean_m": f"{row['max_xy_target_error_m']['mean']:.8f}",
                    "max_xy_max_m": f"{row['max_xy_target_error_m']['max']:.8f}",
                    "vertical_delta_mean_m": f"{row['vertical_delta_m']['mean']:.8f}",
                    "root_xy_min_pairwise_m": f"{row['root_xy_min_pairwise_m']:.8f}",
                    "root_xy_final_min_pairwise_m": f"{row['root_xy_final_min_pairwise_m']:.8f}",
                    "target_xy_min_pairwise_m": f"{row['target_xy_min_pairwise_m']:.8f}",
                    "report": row["report"],
                }
            )


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Patch66 cf2x Online Command Timing Sweep",
        "",
        "This table summarizes the fixed-checkpoint 35/42/50 steps-per-frame sweeps for rescue and formation online cf2x command bridges.",
        "",
        "| Mission | Patch | Steps/frame | Final xy mean/max (m) | Peak xy max (m) | Root min sep (m) | Online success/coverage |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["rows"]:
        lines.append(
            "| {mission} | {patch} | {steps} | {final_mean:.5f} / {final_max:.5f} | {peak:.5f} | {sep:.5f} | {success:.4f} / {coverage:.4f} |".format(
                mission=row["mission"],
                patch=row["patch"],
                steps=row["steps_per_frame"],
                final_mean=row["final_xy_target_error_m"]["mean"],
                final_max=row["final_xy_target_error_m"]["max"],
                peak=row["max_xy_target_error_m"]["max"],
                sep=row["root_xy_min_pairwise_m"],
                success=row["online_success"],
                coverage=row["online_coverage"],
            )
        )
    lines.extend(["", "## Mission-Level Reading", ""])
    for mission, summary in report["mission_summaries"].items():
        lines.append(
            "- `{mission}`: best final tracking `{final_patch}` at `{final_steps}` steps/frame; "
            "best peak tracking `{peak_patch}` at `{peak_steps}` steps/frame; "
            "largest root minimum separation `{sep_patch}` at `{sep_steps}` steps/frame.".format(
                mission=mission,
                final_patch=summary["best_final_tracking_patch"],
                final_steps=summary["best_final_tracking_steps_per_frame"],
                peak_patch=summary["best_peak_tracking_patch"],
                peak_steps=summary["best_peak_tracking_steps_per_frame"],
                sep_patch=summary["best_min_separation_patch"],
                sep_steps=summary["best_min_separation_steps_per_frame"],
            )
        )
    lines.extend(["", "## Interpretation", ""])
    for item in report["interpretation"]:
        lines.append(f"- {item}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [_metrics_from_report(root, spec) for spec in RUNS]
    rows.sort(key=lambda row: (str(row["mission"]), int(row["steps_per_frame"])))
    report = {
        "schema": "md_qd_swarm_cf2x_timing_sweep_v1",
        "rows": rows,
        "mission_summaries": _mission_summary(rows),
        "interpretation": _interpretation(_mission_summary(rows)),
    }
    write_json(output_dir / "cf2x_timing_sweep_summary.json", report)
    _write_csv(rows, output_dir / "cf2x_timing_sweep_summary.csv")
    _write_markdown(report, output_dir / "cf2x_timing_sweep_summary.md")
    print(
        {
            "json": str(output_dir / "cf2x_timing_sweep_summary.json"),
            "csv": str(output_dir / "cf2x_timing_sweep_summary.csv"),
            "md": str(output_dir / "cf2x_timing_sweep_summary.md"),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
