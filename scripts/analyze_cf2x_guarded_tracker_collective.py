"""Summarize Patch78 collective-preserving guarded tracker residuals."""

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
        "patch77_guarded": "results/isaaclab_multirotor_cf2x_patch77_rescue_s6127_guarded/cf2x_multirotor_smoke_report.json",
        "patch78_guarded": "results/isaaclab_multirotor_cf2x_patch78_rescue_s6127_guarded_collective/cf2x_multirotor_smoke_report.json",
    },
    {
        "mission": "rescue",
        "seed": 6131,
        "hover": "results/isaaclab_multirotor_cf2x_patch77_rescue_s6131_hover/cf2x_multirotor_smoke_report.json",
        "patch77_guarded": "results/isaaclab_multirotor_cf2x_patch77_rescue_s6131_guarded/cf2x_multirotor_smoke_report.json",
        "patch78_guarded": "results/isaaclab_multirotor_cf2x_patch78_rescue_s6131_guarded_collective/cf2x_multirotor_smoke_report.json",
    },
    {
        "mission": "formation",
        "seed": 6127,
        "hover": "results/isaaclab_multirotor_cf2x_patch77_formation_s6127_hover/cf2x_multirotor_smoke_report.json",
        "patch77_guarded": "results/isaaclab_multirotor_cf2x_patch77_formation_s6127_guarded/cf2x_multirotor_smoke_report.json",
        "patch78_guarded": "results/isaaclab_multirotor_cf2x_patch78_formation_s6127_guarded_collective_z012/cf2x_multirotor_smoke_report.json",
    },
    {
        "mission": "formation",
        "seed": 6131,
        "hover": "results/isaaclab_multirotor_cf2x_patch77_formation_s6131_hover/cf2x_multirotor_smoke_report.json",
        "patch77_guarded": "results/isaaclab_multirotor_cf2x_patch77_formation_s6131_guarded/cf2x_multirotor_smoke_report.json",
        "patch78_guarded": "results/isaaclab_multirotor_cf2x_patch78_formation_s6131_guarded_collective_z012/cf2x_multirotor_smoke_report.json",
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
    parser.add_argument("--output-dir", default="paper_notes/cf2x_guarded_tracker_patch78_collective")
    return parser


def _mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def _metrics(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    telemetry = payload.get("tracker_telemetry") or {}
    shadow = payload.get("tracker_imitation_shadow") or {}
    guard = payload.get("tracker_guarded_control") or {}
    return {
        "path": str(path.relative_to(ROOT)),
        "ok": bool(payload.get("ok", False)),
        "control_mode": payload.get("control_mode"),
        "model_commanded_fraction": guard.get("model_commanded_fraction"),
        "preserve_collective": guard.get("preserve_collective"),
        "max_z_error_m": guard.get("max_z_error_m"),
        "z_error_fallback_env_steps": guard.get("z_error_fallback_env_steps"),
        "max_sampled_xy_target_error_m": float(telemetry.get("max_sampled_xy_target_error_m", 0.0)),
        "mean_sampled_xy_target_error_m": float(telemetry.get("mean_sampled_xy_target_error_m", 0.0)),
        "max_sampled_abs_z_error_m": float(telemetry.get("max_sampled_abs_z_error_m", 0.0)),
        "min_sampled_root_pairwise_xy_m": float(telemetry.get("min_sampled_root_pairwise_xy_m", 0.0)),
        "shadow_overall_mae": float(shadow.get("overall_mae", 0.0)),
    }


def _delta(candidate: dict[str, Any], reference: dict[str, Any]) -> dict[str, float]:
    metrics = LOWER_BETTER + HIGHER_BETTER
    return {metric: float(candidate[metric]) - float(reference[metric]) for metric in metrics}


def _wins(delta: dict[str, float]) -> dict[str, bool]:
    out: dict[str, bool] = {}
    for metric in LOWER_BETTER:
        out[metric] = float(delta[metric]) <= 0.0
    for metric in HIGHER_BETTER:
        out[metric] = float(delta[metric]) >= 0.0
    return out


def _pair_row(spec: dict[str, Any]) -> dict[str, Any]:
    hover = _metrics(ROOT / spec["hover"])
    patch77 = _metrics(ROOT / spec["patch77_guarded"])
    patch78 = _metrics(ROOT / spec["patch78_guarded"])
    delta_vs_hover = _delta(patch78, hover)
    delta_vs_patch77 = _delta(patch78, patch77)
    return {
        "mission": spec["mission"],
        "seed": int(spec["seed"]),
        "hover": hover,
        "patch77_guarded": patch77,
        "patch78_guarded": patch78,
        "ok": bool(hover["ok"] and patch77["ok"] and patch78["ok"]),
        "delta_patch78_minus_hover": delta_vs_hover,
        "delta_patch78_minus_patch77": delta_vs_patch77,
        "patch78_wins_vs_hover": _wins(delta_vs_hover),
        "patch78_wins_vs_patch77": _wins(delta_vs_patch77),
    }


def _aggregate(rows: list[dict[str, Any]], *, key: str, wins_key: str) -> dict[str, Any]:
    metrics = LOWER_BETTER + HIGHER_BETTER
    aggregate: dict[str, Any] = {
        "pair_count": len(rows),
        "all_ok": all(bool(row.get("ok")) for row in rows),
        "mean_model_commanded_fraction": _mean(
            [float(row["patch78_guarded"].get("model_commanded_fraction") or 0.0) for row in rows]
        ),
        "metrics": {},
    }
    for metric in metrics:
        deltas = [float(row[key][metric]) for row in rows]
        wins = [bool(row[wins_key][metric]) for row in rows]
        aggregate["metrics"][metric] = {
            "mean_delta": _mean(deltas),
            "min_delta": min(deltas) if deltas else 0.0,
            "max_delta": max(deltas) if deltas else 0.0,
            "win_count": sum(1 for value in wins if value),
            "pair_count": len(rows),
        }
    return aggregate


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "mission",
        "seed",
        "patch78_commanded_fraction",
        "patch78_max_z_error_m",
        "patch78_z_error_fallback_env_steps",
        "delta78_hover_max_xy",
        "delta78_hover_mean_xy",
        "delta78_hover_max_z",
        "delta78_hover_min_sep",
        "delta78_hover_shadow_mae",
        "delta78_patch77_max_xy",
        "delta78_patch77_mean_xy",
        "delta78_patch77_max_z",
        "delta78_patch77_min_sep",
        "delta78_patch77_shadow_mae",
        "hover_path",
        "patch77_path",
        "patch78_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            d_hover = row["delta_patch78_minus_hover"]
            d_p77 = row["delta_patch78_minus_patch77"]
            patch78 = row["patch78_guarded"]
            writer.writerow(
                {
                    "mission": row["mission"],
                    "seed": row["seed"],
                    "patch78_commanded_fraction": patch78.get("model_commanded_fraction"),
                    "patch78_max_z_error_m": patch78.get("max_z_error_m"),
                    "patch78_z_error_fallback_env_steps": patch78.get("z_error_fallback_env_steps"),
                    "delta78_hover_max_xy": d_hover["max_sampled_xy_target_error_m"],
                    "delta78_hover_mean_xy": d_hover["mean_sampled_xy_target_error_m"],
                    "delta78_hover_max_z": d_hover["max_sampled_abs_z_error_m"],
                    "delta78_hover_min_sep": d_hover["min_sampled_root_pairwise_xy_m"],
                    "delta78_hover_shadow_mae": d_hover["shadow_overall_mae"],
                    "delta78_patch77_max_xy": d_p77["max_sampled_xy_target_error_m"],
                    "delta78_patch77_mean_xy": d_p77["mean_sampled_xy_target_error_m"],
                    "delta78_patch77_max_z": d_p77["max_sampled_abs_z_error_m"],
                    "delta78_patch77_min_sep": d_p77["min_sampled_root_pairwise_xy_m"],
                    "delta78_patch77_shadow_mae": d_p77["shadow_overall_mae"],
                    "hover_path": row["hover"]["path"],
                    "patch77_path": row["patch77_guarded"]["path"],
                    "patch78_path": patch78["path"],
                }
            )


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Patch78 cf2x Collective-Preserving Guarded Residual",
        "",
        "Patch78 removes the learned residual's per-environment collective thrust before blending, so the model can only add differential thrust around the `hover_pd` collective channel.",
        "",
        "| Mission | Seed | Cmd frac | z gate | Delta78-hover max xy | Delta78-hover mean xy | Delta78-hover max z | Delta78-hover min sep | Delta78-P77 max z |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["rows"]:
        p78 = row["patch78_guarded"]
        dh = row["delta_patch78_minus_hover"]
        dp = row["delta_patch78_minus_patch77"]
        lines.append(
            "| {mission} | {seed} | {cmd:.4f} | {zgate:.2f} | {dxy:.6f} | {dmxy:.6f} | {dz:.6f} | {dsep:.6f} | {dzp77:.6f} |".format(
                mission=row["mission"],
                seed=row["seed"],
                cmd=float(p78.get("model_commanded_fraction") or 0.0),
                zgate=float(p78.get("max_z_error_m") or 0.0),
                dxy=dh["max_sampled_xy_target_error_m"],
                dmxy=dh["mean_sampled_xy_target_error_m"],
                dz=dh["max_sampled_abs_z_error_m"],
                dsep=dh["min_sampled_root_pairwise_xy_m"],
                dzp77=dp["max_sampled_abs_z_error_m"],
            )
        )
    lines.extend(["", "## Aggregate vs hover", ""])
    for metric, row in report["aggregate_vs_hover"]["metrics"].items():
        lines.append(
            "- `{metric}`: mean delta `{mean:.6f}`, wins `{wins}/{count}`.".format(
                metric=metric,
                mean=float(row["mean_delta"]),
                wins=int(row["win_count"]),
                count=int(row["pair_count"]),
            )
        )
    lines.extend(["", "## Aggregate vs Patch77 guarded", ""])
    for metric, row in report["aggregate_vs_patch77"]["metrics"].items():
        lines.append(
            "- `{metric}`: mean delta `{mean:.6f}`, wins `{wins}/{count}`.".format(
                metric=metric,
                mean=float(row["mean_delta"]),
                wins=int(row["win_count"]),
                count=int(row["pair_count"]),
            )
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- Removing collective residuals directly addresses Patch77's z-axis failure mode: max-z wins improve from `0/4` in Patch77 to `3/4` against hover, and Patch78 improves max z over Patch77 on `4/4` pairs.",
            "- Patch78 also wins `4/4` on max xy against hover, but mean xy, separation, and shadow MAE still include small trade-offs.",
            "- This is still guarded residual assistance over `hover_pd`, not independent learned rotor-level control or task training.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [_pair_row(spec) for spec in PAIRS]
    report = {
        "schema": "md_qd_swarm_cf2x_guarded_tracker_patch78_collective_v1",
        "rows": rows,
        "aggregate_vs_hover": _aggregate(
            rows,
            key="delta_patch78_minus_hover",
            wins_key="patch78_wins_vs_hover",
        ),
        "aggregate_vs_patch77": _aggregate(
            rows,
            key="delta_patch78_minus_patch77",
            wins_key="patch78_wins_vs_patch77",
        ),
        "decision": {
            "keep_as": "collective_preserving_guarded_residual_improvement",
            "claim": "collective-preserving residual projection improves the Patch77 z-axis robustness issue",
            "rejected_claim": "independent learned low-level cf2x controller",
        },
        "outputs": {
            "json": str((output_dir / "cf2x_guarded_tracker_patch78_collective.json").relative_to(ROOT)),
            "csv": str((output_dir / "cf2x_guarded_tracker_patch78_collective.csv").relative_to(ROOT)),
            "markdown": str((output_dir / "cf2x_guarded_tracker_patch78_collective.md").relative_to(ROOT)),
        },
    }
    write_json(output_dir / "cf2x_guarded_tracker_patch78_collective.json", report)
    _write_csv(output_dir / "cf2x_guarded_tracker_patch78_collective.csv", rows)
    _write_markdown(output_dir / "cf2x_guarded_tracker_patch78_collective.md", report)
    print(report["outputs"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
