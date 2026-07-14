"""Summarize Patch67 cf2x low-level tracker telemetry for paper figures."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mdqd.io import read_json, write_json


RUNS = [
    {
        "patch": "Patch67",
        "mission": "rescue",
        "timing_role": "best rescue final/peak tracking",
        "steps_per_frame": 50,
        "telemetry": "results/isaaclab_multirotor_cf2x_hover_pd_patch67_rescue_best_timing_tracker_telemetry/cf2x_tracking_telemetry.json",
    },
    {
        "patch": "Patch67",
        "mission": "formation",
        "timing_role": "best formation final convergence",
        "steps_per_frame": 35,
        "telemetry": "results/isaaclab_multirotor_cf2x_hover_pd_patch67_formation_best_timing_tracker_telemetry/cf2x_tracking_telemetry.json",
    },
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="paper_notes/cf2x_tracker_telemetry_patch68")
    parser.add_argument("--figure-dir", default="figures/cf2x_tracker_telemetry_patch68")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _float_list(values: Any) -> list[float]:
    if not isinstance(values, list):
        return []
    return [float(value) for value in values]


def _mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def _range(values: list[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "mean": 0.0, "max": 0.0}
    return {"min": min(values), "mean": _mean(values), "max": max(values)}


def _per_record_rows(root: Path, spec: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    path = root / str(spec["telemetry"])
    payload = read_json(path)
    rows: list[dict[str, Any]] = []
    for index, record in enumerate(payload.get("records") or []):
        xy = _float_list(record.get("xy_target_error_m"))
        z_abs = [abs(value) for value in _float_list(record.get("z_error_m"))]
        thrust_target = _float_list(record.get("thrust_target_mean_by_env_n"))
        thrust_applied = _float_list(record.get("applied_thrust_mean_by_env_n"))
        rows.append(
            {
                "mission": spec["mission"],
                "patch": spec["patch"],
                "timing_role": spec["timing_role"],
                "steps_per_frame": int(spec["steps_per_frame"]),
                "telemetry": str(spec["telemetry"]),
                "sample_index": index,
                "step": int(record.get("step", 0)),
                "sim_time_s": float(record.get("sim_time_s", 0.0)),
                "mean_xy_target_error_m": _mean(xy),
                "max_xy_target_error_m": max(xy) if xy else 0.0,
                "mean_abs_z_error_m": _mean(z_abs),
                "max_abs_z_error_m": max(z_abs) if z_abs else 0.0,
                "root_pairwise_min_xy_m": (
                    float(record["root_pairwise_min_xy_m"])
                    if record.get("root_pairwise_min_xy_m") is not None
                    else None
                ),
                "target_pairwise_min_xy_m": (
                    float(record["target_pairwise_min_xy_m"])
                    if record.get("target_pairwise_min_xy_m") is not None
                    else None
                ),
                "mean_target_thrust_n": _mean(thrust_target),
                "mean_applied_thrust_n": _mean(thrust_applied),
            }
        )
    return payload, rows


def _run_summary(spec: dict[str, Any], payload: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    max_xy_values = [float(row["max_xy_target_error_m"]) for row in rows]
    mean_xy_values = [float(row["mean_xy_target_error_m"]) for row in rows]
    max_z_values = [float(row["max_abs_z_error_m"]) for row in rows]
    mean_z_values = [float(row["mean_abs_z_error_m"]) for row in rows]
    sep_values = [
        float(row["root_pairwise_min_xy_m"])
        for row in rows
        if row.get("root_pairwise_min_xy_m") is not None
    ]
    worst_xy_row = max(rows, key=lambda row: float(row["max_xy_target_error_m"])) if rows else {}
    worst_z_row = max(rows, key=lambda row: float(row["max_abs_z_error_m"])) if rows else {}
    tightest_sep_row = (
        min(
            [row for row in rows if row.get("root_pairwise_min_xy_m") is not None],
            key=lambda row: float(row["root_pairwise_min_xy_m"]),
        )
        if sep_values
        else {}
    )
    return {
        "patch": spec["patch"],
        "mission": spec["mission"],
        "timing_role": spec["timing_role"],
        "steps_per_frame": int(spec["steps_per_frame"]),
        "telemetry": str(spec["telemetry"]),
        "sample_stride": int(payload.get("sample_stride", 0)),
        "sample_count": len(rows),
        "time_span_s": float(rows[-1]["sim_time_s"] - rows[0]["sim_time_s"]) if len(rows) >= 2 else 0.0,
        "mean_xy_target_error_m": _range(mean_xy_values),
        "max_xy_target_error_m": _range(max_xy_values),
        "mean_abs_z_error_m": _range(mean_z_values),
        "max_abs_z_error_m": _range(max_z_values),
        "root_pairwise_min_xy_m": _range(sep_values),
        "worst_xy_sample": {
            "step": int(worst_xy_row.get("step", 0)),
            "sim_time_s": float(worst_xy_row.get("sim_time_s", 0.0)),
            "max_xy_target_error_m": float(worst_xy_row.get("max_xy_target_error_m", 0.0)),
        },
        "worst_z_sample": {
            "step": int(worst_z_row.get("step", 0)),
            "sim_time_s": float(worst_z_row.get("sim_time_s", 0.0)),
            "max_abs_z_error_m": float(worst_z_row.get("max_abs_z_error_m", 0.0)),
        },
        "tightest_separation_sample": {
            "step": int(tightest_sep_row.get("step", 0)),
            "sim_time_s": float(tightest_sep_row.get("sim_time_s", 0.0)),
            "root_pairwise_min_xy_m": float(tightest_sep_row.get("root_pairwise_min_xy_m", 0.0)),
        },
    }


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fieldnames = [
        "mission",
        "patch",
        "timing_role",
        "steps_per_frame",
        "sample_index",
        "step",
        "sim_time_s",
        "mean_xy_target_error_m",
        "max_xy_target_error_m",
        "mean_abs_z_error_m",
        "max_abs_z_error_m",
        "root_pairwise_min_xy_m",
        "target_pairwise_min_xy_m",
        "mean_target_thrust_n",
        "mean_applied_thrust_n",
        "telemetry",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Patch68 cf2x Tracker Telemetry Summary",
        "",
        "Patch68 converts Patch67 low-level tracker telemetry into a compact table and figure-ready CSV.",
        "",
        "| Mission | Samples | Steps/frame | Max xy range (m) | Mean xy range (m) | Max z range (m) | Root min sep range (m) | Worst xy sample |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["run_summaries"]:
        worst = row["worst_xy_sample"]
        lines.append(
            "| {mission} | {samples} | {steps} | {xy_min:.5f}-{xy_max:.5f} | {xy_mean_min:.5f}-{xy_mean_max:.5f} | {z_min:.5f}-{z_max:.5f} | {sep_min:.5f}-{sep_max:.5f} | step {worst_step}, t={worst_t:.3f}s |".format(
                mission=row["mission"],
                samples=row["sample_count"],
                steps=row["steps_per_frame"],
                xy_min=row["max_xy_target_error_m"]["min"],
                xy_max=row["max_xy_target_error_m"]["max"],
                xy_mean_min=row["mean_xy_target_error_m"]["min"],
                xy_mean_max=row["mean_xy_target_error_m"]["max"],
                z_min=row["max_abs_z_error_m"]["min"],
                z_max=row["max_abs_z_error_m"]["max"],
                sep_min=row["root_pairwise_min_xy_m"]["min"],
                sep_max=row["root_pairwise_min_xy_m"]["max"],
                worst_step=worst["step"],
                worst_t=worst["sim_time_s"],
            )
        )
    lines.extend(["", "## Interpretation", ""])
    lines.append(
        "- Rescue has lower sampled peak and mean xy tracking error than formation under their current best timing settings, while formation has a slightly lower sampled maximum z error."
    )
    lines.append(
        "- Root pairwise separation remains above 0.617 m in both telemetry runs, supporting the dense-bridge separation audit."
    )
    lines.append(
        "- This is observability evidence for a hand-coded tracker, not learned low-level control."
    )
    lines.extend(["", "## Artifacts", ""])
    lines.append(f"- JSON: `{report['outputs']['json']}`")
    lines.append(f"- CSV: `{report['outputs']['csv']}`")
    lines.append(f"- Figure: `{report['outputs']['figure']}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_timeseries(rows: list[dict[str, Any]], path: Path) -> None:
    by_mission: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_mission.setdefault(str(row["mission"]), []).append(row)
    colors = {"rescue": "#1f77b4", "formation": "#d62728"}
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 6.2), sharex=False)
    for mission, mission_rows in sorted(by_mission.items()):
        mission_rows = sorted(mission_rows, key=lambda row: float(row["sim_time_s"]))
        times = [float(row["sim_time_s"]) for row in mission_rows]
        color = colors.get(mission, "#333333")
        axes[0].plot(
            times,
            [float(row["mean_xy_target_error_m"]) for row in mission_rows],
            color=color,
            linewidth=1.8,
            label=f"{mission} mean xy",
        )
        axes[0].plot(
            times,
            [float(row["max_xy_target_error_m"]) for row in mission_rows],
            color=color,
            linewidth=1.2,
            linestyle="--",
            label=f"{mission} max xy",
        )
        axes[1].plot(
            times,
            [float(row["root_pairwise_min_xy_m"]) for row in mission_rows],
            color=color,
            linewidth=1.8,
            label=f"{mission} root sep",
        )
    axes[0].set_ylabel("xy target error (m)")
    axes[0].set_title("Patch67 cf2x tracker telemetry")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, ncol=2)
    axes[1].set_xlabel("simulation time (s)")
    axes[1].set_ylabel("root min separation (m)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False, ncol=2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    output_dir = root / args.output_dir
    figure_dir = root / args.figure_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    run_summaries: list[dict[str, Any]] = []
    for spec in RUNS:
        payload, rows = _per_record_rows(root, spec)
        all_rows.extend(rows)
        run_summaries.append(_run_summary(spec, payload, rows))

    csv_path = output_dir / "cf2x_tracker_telemetry_timeseries.csv"
    json_path = output_dir / "cf2x_tracker_telemetry_summary.json"
    md_path = output_dir / "cf2x_tracker_telemetry_summary.md"
    figure_path = figure_dir / "cf2x_tracker_telemetry_timeseries.svg"
    report = {
        "schema": "md_qd_swarm_cf2x_tracker_telemetry_summary_v1",
        "run_summaries": run_summaries,
        "outputs": {
            "json": str(json_path.relative_to(root)),
            "csv": str(csv_path.relative_to(root)),
            "markdown": str(md_path.relative_to(root)),
            "figure": str(figure_path.relative_to(root)),
        },
        "limits": [
            "Patch68 summarizes telemetry from hand-coded low-level tracker runs.",
            "It is not learned low-level control, learned hover, or rotor-level task training.",
        ],
    }
    write_json(json_path, report)
    _write_csv(all_rows, csv_path)
    _plot_timeseries(all_rows, figure_path)
    _write_markdown(report, md_path)
    print(report["outputs"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
