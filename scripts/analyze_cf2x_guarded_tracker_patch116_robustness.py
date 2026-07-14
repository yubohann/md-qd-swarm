"""Summarize Patch116 cf2x guarded tracker robustness expansion.

Patch78 showed that collective-preserving guarded residuals reduce the z-axis
failure mode on two rollout seeds. Patch116 adds two more rollout seeds and
summarizes the paired hover_pd versus guarded-collective comparison over four
seeds for rescue and formation.
"""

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
        "source": "patch78_reference",
        "hover": "results/isaaclab_multirotor_cf2x_patch77_rescue_s6127_hover/cf2x_multirotor_smoke_report.json",
        "guarded": "results/isaaclab_multirotor_cf2x_patch78_rescue_s6127_guarded_collective/cf2x_multirotor_smoke_report.json",
    },
    {
        "mission": "rescue",
        "seed": 6131,
        "source": "patch78_reference",
        "hover": "results/isaaclab_multirotor_cf2x_patch77_rescue_s6131_hover/cf2x_multirotor_smoke_report.json",
        "guarded": "results/isaaclab_multirotor_cf2x_patch78_rescue_s6131_guarded_collective/cf2x_multirotor_smoke_report.json",
    },
    {
        "mission": "rescue",
        "seed": 6143,
        "source": "patch116_new",
        "hover": "results/isaaclab_multirotor_cf2x_patch116_rescue_s6143_hover/cf2x_multirotor_smoke_report.json",
        "guarded": "results/isaaclab_multirotor_cf2x_patch116_rescue_s6143_guarded_collective/cf2x_multirotor_smoke_report.json",
    },
    {
        "mission": "rescue",
        "seed": 6151,
        "source": "patch116_new",
        "hover": "results/isaaclab_multirotor_cf2x_patch116_rescue_s6151_hover/cf2x_multirotor_smoke_report.json",
        "guarded": "results/isaaclab_multirotor_cf2x_patch116_rescue_s6151_guarded_collective/cf2x_multirotor_smoke_report.json",
    },
    {
        "mission": "formation",
        "seed": 6127,
        "source": "patch78_reference",
        "hover": "results/isaaclab_multirotor_cf2x_patch77_formation_s6127_hover/cf2x_multirotor_smoke_report.json",
        "guarded": "results/isaaclab_multirotor_cf2x_patch78_formation_s6127_guarded_collective_z012/cf2x_multirotor_smoke_report.json",
    },
    {
        "mission": "formation",
        "seed": 6131,
        "source": "patch78_reference",
        "hover": "results/isaaclab_multirotor_cf2x_patch77_formation_s6131_hover/cf2x_multirotor_smoke_report.json",
        "guarded": "results/isaaclab_multirotor_cf2x_patch78_formation_s6131_guarded_collective_z012/cf2x_multirotor_smoke_report.json",
    },
    {
        "mission": "formation",
        "seed": 6143,
        "source": "patch116_new",
        "hover": "results/isaaclab_multirotor_cf2x_patch116_formation_s6143_hover/cf2x_multirotor_smoke_report.json",
        "guarded": "results/isaaclab_multirotor_cf2x_patch116_formation_s6143_guarded_collective_z012/cf2x_multirotor_smoke_report.json",
    },
    {
        "mission": "formation",
        "seed": 6151,
        "source": "patch116_new",
        "hover": "results/isaaclab_multirotor_cf2x_patch116_formation_s6151_hover/cf2x_multirotor_smoke_report.json",
        "guarded": "results/isaaclab_multirotor_cf2x_patch116_formation_s6151_guarded_collective_z012/cf2x_multirotor_smoke_report.json",
    },
]

LOWER_BETTER = [
    "max_sampled_xy_target_error_m",
    "mean_sampled_xy_target_error_m",
    "max_sampled_abs_z_error_m",
    "shadow_overall_mae",
]
HIGHER_BETTER = ["min_sampled_root_pairwise_xy_m"]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="paper_notes/cf2x_guarded_tracker_patch116_robustness")
    return parser


def _mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def _metrics(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    telemetry = payload.get("tracker_telemetry") or {}
    shadow = payload.get("tracker_imitation_shadow") or {}
    guard = payload.get("tracker_guarded_control") or {}
    controller = payload.get("controller") or {}
    return {
        "path": str(path.relative_to(ROOT)),
        "ok": bool(payload.get("ok", False)),
        "control_mode": payload.get("control_mode"),
        "policy_rollout_seed": controller.get("policy_rollout_seed"),
        "policy_rollout_horizon": controller.get("policy_rollout_horizon"),
        "trajectory_steps_per_frame": controller.get("trajectory_steps_per_frame"),
        "model_commanded_fraction": guard.get("model_commanded_fraction"),
        "preserve_collective": guard.get("preserve_collective"),
        "z_error_fallback_env_steps": guard.get("z_error_fallback_env_steps"),
        "xy_error_fallback_env_steps": guard.get("xy_error_fallback_env_steps"),
        "separation_fallback_env_steps": guard.get("separation_fallback_env_steps"),
        "max_sampled_xy_target_error_m": float(telemetry.get("max_sampled_xy_target_error_m", 0.0)),
        "mean_sampled_xy_target_error_m": float(telemetry.get("mean_sampled_xy_target_error_m", 0.0)),
        "max_sampled_abs_z_error_m": float(telemetry.get("max_sampled_abs_z_error_m", 0.0)),
        "min_sampled_root_pairwise_xy_m": float(telemetry.get("min_sampled_root_pairwise_xy_m", 0.0)),
        "shadow_overall_mae": float(shadow.get("overall_mae", 0.0)),
    }


def _delta(candidate: dict[str, Any], reference: dict[str, Any]) -> dict[str, float]:
    return {
        metric: float(candidate[metric]) - float(reference[metric])
        for metric in LOWER_BETTER + HIGHER_BETTER
    }


def _wins(delta: dict[str, float]) -> dict[str, bool]:
    out: dict[str, bool] = {}
    for metric in LOWER_BETTER:
        out[metric] = float(delta[metric]) <= 0.0
    for metric in HIGHER_BETTER:
        out[metric] = float(delta[metric]) >= 0.0
    return out


def _pair_row(spec: dict[str, Any]) -> dict[str, Any]:
    hover = _metrics(ROOT / spec["hover"])
    guarded = _metrics(ROOT / spec["guarded"])
    delta = _delta(guarded, hover)
    return {
        "mission": spec["mission"],
        "seed": int(spec["seed"]),
        "source": spec["source"],
        "hover": hover,
        "guarded_collective": guarded,
        "ok": bool(hover["ok"] and guarded["ok"]),
        "delta_guarded_minus_hover": delta,
        "guarded_wins_vs_hover": _wins(delta),
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = LOWER_BETTER + HIGHER_BETTER
    out: dict[str, Any] = {
        "pair_count": len(rows),
        "all_ok": all(bool(row.get("ok")) for row in rows),
        "mean_model_commanded_fraction": _mean(
            [float((row["guarded_collective"].get("model_commanded_fraction") or 0.0)) for row in rows]
        ),
        "metrics": {},
    }
    for metric in metrics:
        deltas = [float(row["delta_guarded_minus_hover"][metric]) for row in rows]
        wins = [bool(row["guarded_wins_vs_hover"][metric]) for row in rows]
        out["metrics"][metric] = {
            "mean_delta": _mean(deltas),
            "min_delta": min(deltas) if deltas else 0.0,
            "max_delta": max(deltas) if deltas else 0.0,
            "win_count": sum(1 for item in wins if item),
            "pair_count": len(rows),
        }
    return out


def _mission_aggregates(rows: list[dict[str, Any]]) -> dict[str, Any]:
    missions = sorted({str(row["mission"]) for row in rows})
    return {mission: _aggregate([row for row in rows if row["mission"] == mission]) for mission in missions}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "mission",
        "seed",
        "source",
        "commanded_fraction",
        "delta_max_xy",
        "delta_mean_xy",
        "delta_max_z",
        "delta_min_sep",
        "delta_shadow_mae",
        "win_max_xy",
        "win_mean_xy",
        "win_max_z",
        "win_min_sep",
        "win_shadow_mae",
        "hover_path",
        "guarded_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            delta = row["delta_guarded_minus_hover"]
            wins = row["guarded_wins_vs_hover"]
            guarded = row["guarded_collective"]
            writer.writerow(
                {
                    "mission": row["mission"],
                    "seed": row["seed"],
                    "source": row["source"],
                    "commanded_fraction": guarded.get("model_commanded_fraction"),
                    "delta_max_xy": delta["max_sampled_xy_target_error_m"],
                    "delta_mean_xy": delta["mean_sampled_xy_target_error_m"],
                    "delta_max_z": delta["max_sampled_abs_z_error_m"],
                    "delta_min_sep": delta["min_sampled_root_pairwise_xy_m"],
                    "delta_shadow_mae": delta["shadow_overall_mae"],
                    "win_max_xy": wins["max_sampled_xy_target_error_m"],
                    "win_mean_xy": wins["mean_sampled_xy_target_error_m"],
                    "win_max_z": wins["max_sampled_abs_z_error_m"],
                    "win_min_sep": wins["min_sampled_root_pairwise_xy_m"],
                    "win_shadow_mae": wins["shadow_overall_mae"],
                    "hover_path": row["hover"]["path"],
                    "guarded_path": guarded["path"],
                }
            )


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Patch116 cf2x Guarded Tracker Robustness Expansion",
        "",
        "Patch116 expands the Patch78 collective-preserving guarded residual audit to four rollout seeds per mission pair set.",
        "",
        "| Mission | Seed | Source | Cmd frac | Delta max xy | Delta mean xy | Delta max z | Delta min sep | Delta shadow MAE |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["rows"]:
        guarded = row["guarded_collective"]
        delta = row["delta_guarded_minus_hover"]
        lines.append(
            "| {mission} | {seed} | {source} | {cmd:.4f} | {dxy:.6f} | {dmxy:.6f} | {dz:.6f} | {dsep:.6f} | {dmae:.6f} |".format(
                mission=row["mission"],
                seed=row["seed"],
                source=row["source"],
                cmd=float(guarded.get("model_commanded_fraction") or 0.0),
                dxy=delta["max_sampled_xy_target_error_m"],
                dmxy=delta["mean_sampled_xy_target_error_m"],
                dz=delta["max_sampled_abs_z_error_m"],
                dsep=delta["min_sampled_root_pairwise_xy_m"],
                dmae=delta["shadow_overall_mae"],
            )
        )
    lines.extend(["", "## Aggregate", ""])
    for label, aggregate in [("all", report["aggregate"])] + sorted(report["mission_aggregates"].items()):
        lines.append(f"### {label}")
        lines.append(f"- Pairs: `{aggregate['pair_count']}`; all ok: `{aggregate['all_ok']}`; mean commanded fraction: `{float(aggregate['mean_model_commanded_fraction']):.4f}`.")
        for metric, stats in aggregate["metrics"].items():
            lines.append(
                "- `{metric}`: mean delta `{mean:.6f}`, wins `{wins}/{count}`.".format(
                    metric=metric,
                    mean=float(stats["mean_delta"]),
                    wins=int(stats["win_count"]),
                    count=int(stats["pair_count"]),
                )
            )
        lines.append("")
    lines.extend(
        [
            "Decision boundary:",
            "",
            "- Patch116 is a robustness audit of guarded residual assistance over `hover_pd`, not independent learned rotor-level control.",
            "- The method is stronger only where paired deltas consistently improve task-tracking or safety metrics without erasing separation margins.",
            "- A mixed result should trigger either a stricter mission-specific guard or a learned low-level controller trained directly in the rotor-level loop.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [_pair_row(spec) for spec in PAIRS]
    report = {
        "schema": "md_qd_swarm_cf2x_guarded_tracker_patch116_robustness_v1",
        "ok": all(bool(row["ok"]) for row in rows),
        "pair_count": len(rows),
        "new_pair_count": sum(1 for row in rows if row["source"] == "patch116_new"),
        "rows": rows,
        "aggregate": _aggregate(rows),
        "mission_aggregates": _mission_aggregates(rows),
        "claim_boundary": [
            "guarded residual assistance over hover_pd, not independent learned low-level control",
            "rotor-level cf2x IsaacLab runs are real actuator-command simulations, but not rotor-level task training",
            "paired hover comparison is required before claiming tracker improvement",
        ],
    }
    json_path = output_dir / "cf2x_guarded_tracker_patch116_robustness.json"
    csv_path = output_dir / "cf2x_guarded_tracker_patch116_robustness.csv"
    md_path = output_dir / "cf2x_guarded_tracker_patch116_robustness.md"
    write_json(json_path, report)
    _write_csv(csv_path, rows)
    _write_markdown(md_path, report)
    print({"json": str(json_path), "csv": str(csv_path), "markdown": str(md_path), "ok": report["ok"]})
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
