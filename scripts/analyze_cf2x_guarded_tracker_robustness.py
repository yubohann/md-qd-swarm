"""Summarize Patch77 multi-seed robustness for guarded cf2x tracker control."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from mdqd.io import read_json, write_json


ROOT = Path(__file__).resolve().parents[1]

PAIRS = [
    {
        "mission": "rescue",
        "seed": 6127,
        "hover": "results/isaaclab_multirotor_cf2x_patch77_rescue_s6127_hover/cf2x_multirotor_smoke_report.json",
        "guarded": "results/isaaclab_multirotor_cf2x_patch77_rescue_s6127_guarded/cf2x_multirotor_smoke_report.json",
    },
    {
        "mission": "rescue",
        "seed": 6131,
        "hover": "results/isaaclab_multirotor_cf2x_patch77_rescue_s6131_hover/cf2x_multirotor_smoke_report.json",
        "guarded": "results/isaaclab_multirotor_cf2x_patch77_rescue_s6131_guarded/cf2x_multirotor_smoke_report.json",
    },
    {
        "mission": "formation",
        "seed": 6127,
        "hover": "results/isaaclab_multirotor_cf2x_patch77_formation_s6127_hover/cf2x_multirotor_smoke_report.json",
        "guarded": "results/isaaclab_multirotor_cf2x_patch77_formation_s6127_guarded/cf2x_multirotor_smoke_report.json",
    },
    {
        "mission": "formation",
        "seed": 6131,
        "hover": "results/isaaclab_multirotor_cf2x_patch77_formation_s6131_hover/cf2x_multirotor_smoke_report.json",
        "guarded": "results/isaaclab_multirotor_cf2x_patch77_formation_s6131_guarded/cf2x_multirotor_smoke_report.json",
    },
]


METRICS_LOWER_IS_BETTER = [
    "max_sampled_xy_target_error_m",
    "mean_sampled_xy_target_error_m",
    "max_sampled_abs_z_error_m",
    "shadow_overall_mae",
]
METRICS_HIGHER_IS_BETTER = ["min_sampled_root_pairwise_xy_m"]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="paper_notes/cf2x_guarded_tracker_patch77_robustness")
    return parser


def _mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def _run_metrics(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    telemetry = payload.get("tracker_telemetry") or {}
    shadow = payload.get("tracker_imitation_shadow") or {}
    guard = payload.get("tracker_guarded_control") or {}
    per_instance = payload.get("per_instance") or []
    final_xy = [float(row.get("final_xy_target_error_m", 0.0)) for row in per_instance]
    return {
        "path": str(path.relative_to(ROOT)),
        "ok": bool(payload.get("ok", False)),
        "control_mode": payload.get("control_mode"),
        "model_commanded_fraction": guard.get("model_commanded_fraction"),
        "max_sampled_xy_target_error_m": float(telemetry.get("max_sampled_xy_target_error_m", 0.0)),
        "mean_sampled_xy_target_error_m": float(telemetry.get("mean_sampled_xy_target_error_m", 0.0)),
        "max_sampled_abs_z_error_m": float(telemetry.get("max_sampled_abs_z_error_m", 0.0)),
        "min_sampled_root_pairwise_xy_m": float(telemetry.get("min_sampled_root_pairwise_xy_m", 0.0)),
        "mean_final_xy_target_error_m": _mean(final_xy),
        "max_final_xy_target_error_m": max(final_xy) if final_xy else 0.0,
        "shadow_overall_mae": float(shadow.get("overall_mae", 0.0)),
        "shadow_thrust_mae_n": float(shadow.get("thrust_mae_n", 0.0)),
        "shadow_wrench_mae": float(shadow.get("wrench_mae", 0.0)),
        "shadow_worst_abs_error": float((shadow.get("worst_label_error") or {}).get("abs_error", 0.0)),
    }


def _pair_row(spec: dict[str, Any]) -> dict[str, Any]:
    hover = _run_metrics(ROOT / spec["hover"])
    guarded = _run_metrics(ROOT / spec["guarded"])
    row: dict[str, Any] = {
        "mission": spec["mission"],
        "seed": int(spec["seed"]),
        "hover": hover,
        "guarded": guarded,
        "ok": bool(hover["ok"] and guarded["ok"]),
        "model_commanded_fraction": guarded.get("model_commanded_fraction"),
    }
    deltas: dict[str, float] = {}
    wins: dict[str, bool] = {}
    for metric in METRICS_LOWER_IS_BETTER:
        delta = float(guarded[metric]) - float(hover[metric])
        deltas[metric] = delta
        wins[metric] = delta <= 0.0
    for metric in METRICS_HIGHER_IS_BETTER:
        delta = float(guarded[metric]) - float(hover[metric])
        deltas[metric] = delta
        wins[metric] = delta >= 0.0
    row["deltas_guarded_minus_hover"] = deltas
    row["guarded_wins"] = wins
    return row


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = METRICS_LOWER_IS_BETTER + METRICS_HIGHER_IS_BETTER
    aggregate: dict[str, Any] = {
        "pair_count": len(rows),
        "all_ok": all(bool(row.get("ok")) for row in rows),
        "mean_model_commanded_fraction": _mean(
            [float(row.get("model_commanded_fraction") or 0.0) for row in rows]
        ),
        "metrics": {},
    }
    for metric in metrics:
        deltas = [float(row["deltas_guarded_minus_hover"][metric]) for row in rows]
        wins = [bool(row["guarded_wins"][metric]) for row in rows]
        aggregate["metrics"][metric] = {
            "mean_delta_guarded_minus_hover": _mean(deltas),
            "min_delta": min(deltas) if deltas else 0.0,
            "max_delta": max(deltas) if deltas else 0.0,
            "guarded_win_count": sum(1 for value in wins if value),
            "pair_count": len(deltas),
        }
    return aggregate


def _mission_aggregates(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mission in sorted({str(row["mission"]) for row in rows}):
        out[mission] = _aggregate([row for row in rows if row["mission"] == mission])
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "mission",
        "seed",
        "ok",
        "model_commanded_fraction",
        "delta_max_sampled_xy_target_error_m",
        "delta_mean_sampled_xy_target_error_m",
        "delta_max_sampled_abs_z_error_m",
        "delta_min_sampled_root_pairwise_xy_m",
        "delta_shadow_overall_mae",
        "hover_max_sampled_xy_target_error_m",
        "guarded_max_sampled_xy_target_error_m",
        "hover_max_sampled_abs_z_error_m",
        "guarded_max_sampled_abs_z_error_m",
        "hover_min_sampled_root_pairwise_xy_m",
        "guarded_min_sampled_root_pairwise_xy_m",
        "hover_shadow_overall_mae",
        "guarded_shadow_overall_mae",
        "hover_path",
        "guarded_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            deltas = row["deltas_guarded_minus_hover"]
            hover = row["hover"]
            guarded = row["guarded"]
            writer.writerow(
                {
                    "mission": row["mission"],
                    "seed": row["seed"],
                    "ok": row["ok"],
                    "model_commanded_fraction": row.get("model_commanded_fraction"),
                    "delta_max_sampled_xy_target_error_m": deltas["max_sampled_xy_target_error_m"],
                    "delta_mean_sampled_xy_target_error_m": deltas["mean_sampled_xy_target_error_m"],
                    "delta_max_sampled_abs_z_error_m": deltas["max_sampled_abs_z_error_m"],
                    "delta_min_sampled_root_pairwise_xy_m": deltas["min_sampled_root_pairwise_xy_m"],
                    "delta_shadow_overall_mae": deltas["shadow_overall_mae"],
                    "hover_max_sampled_xy_target_error_m": hover["max_sampled_xy_target_error_m"],
                    "guarded_max_sampled_xy_target_error_m": guarded["max_sampled_xy_target_error_m"],
                    "hover_max_sampled_abs_z_error_m": hover["max_sampled_abs_z_error_m"],
                    "guarded_max_sampled_abs_z_error_m": guarded["max_sampled_abs_z_error_m"],
                    "hover_min_sampled_root_pairwise_xy_m": hover["min_sampled_root_pairwise_xy_m"],
                    "guarded_min_sampled_root_pairwise_xy_m": guarded["min_sampled_root_pairwise_xy_m"],
                    "hover_shadow_overall_mae": hover["shadow_overall_mae"],
                    "guarded_shadow_overall_mae": guarded["shadow_overall_mae"],
                    "hover_path": hover["path"],
                    "guarded_path": guarded["path"],
                }
            )


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Patch77 cf2x Guarded Tracker Robustness",
        "",
        "Patch77 re-runs the selected Patch76 guarded residual tracker on additional high-level rollout seeds, paired against `hover_pd` with the same seed.",
        "",
        "| Mission | Seed | Cmd frac | Delta max xy (m) | Delta mean xy (m) | Delta max z (m) | Delta min sep (m) | Delta shadow MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["rows"]:
        deltas = row["deltas_guarded_minus_hover"]
        lines.append(
            "| {mission} | {seed} | {cmd:.4f} | {dxy:.6f} | {dmxy:.6f} | {dz:.6f} | {dsep:.6f} | {dmae:.6f} |".format(
                mission=row["mission"],
                seed=row["seed"],
                cmd=float(row.get("model_commanded_fraction") or 0.0),
                dxy=deltas["max_sampled_xy_target_error_m"],
                dmxy=deltas["mean_sampled_xy_target_error_m"],
                dz=deltas["max_sampled_abs_z_error_m"],
                dsep=deltas["min_sampled_root_pairwise_xy_m"],
                dmae=deltas["shadow_overall_mae"],
            )
        )
    aggregate = report["aggregate"]
    lines.extend(["", "## Aggregate", ""])
    for metric, row in aggregate["metrics"].items():
        lines.append(
            "- `{metric}`: mean delta `{mean:.6f}`, guarded wins `{wins}/{count}`.".format(
                metric=metric,
                mean=float(row["mean_delta_guarded_minus_hover"]),
                wins=int(row["guarded_win_count"]),
                count=int(row["pair_count"]),
            )
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- The selected guard remains executable and avoids catastrophic drift on the added seeds.",
            "- It is not a robust improvement over `hover_pd`: xy, z, separation, and shadow-error deltas trade off across seeds.",
            "- This downgrades the Patch76 wording to guarded residual-assistance evidence plus a robustness limitation, not a general learned-controller result.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [_pair_row(spec) for spec in PAIRS]
    report = {
        "schema": "md_qd_swarm_cf2x_guarded_tracker_patch77_robustness_v1",
        "rows": rows,
        "aggregate": _aggregate(rows),
        "mission_aggregates": _mission_aggregates(rows),
        "decision": {
            "keep_as": "robustness_diagnostic",
            "claim": "selected guard is executable but seed-dependent",
            "rejected_claim": "robust learned low-level cf2x controller improvement over hover_pd",
        },
        "outputs": {
            "json": str((output_dir / "cf2x_guarded_tracker_patch77_robustness.json").relative_to(ROOT)),
            "csv": str((output_dir / "cf2x_guarded_tracker_patch77_robustness.csv").relative_to(ROOT)),
            "markdown": str((output_dir / "cf2x_guarded_tracker_patch77_robustness.md").relative_to(ROOT)),
        },
    }
    write_json(output_dir / "cf2x_guarded_tracker_patch77_robustness.json", report)
    _write_csv(output_dir / "cf2x_guarded_tracker_patch77_robustness.csv", rows)
    _write_markdown(output_dir / "cf2x_guarded_tracker_patch77_robustness.md", report)
    print(report["outputs"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
