"""Summarize Patch76 guarded cf2x tracker-control experiments."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from mdqd.io import read_json, write_json


ROOT = Path(__file__).resolve().parents[1]

RUNS = [
    {
        "mission": "rescue",
        "variant": "hover_pd_patch75_baseline",
        "role": "baseline",
        "report": "results/isaaclab_multirotor_cf2x_hover_pd_patch75_rescue_tracker_shadow_inference/cf2x_multirotor_smoke_report.json",
    },
    {
        "mission": "formation",
        "variant": "hover_pd_patch75_baseline",
        "role": "baseline",
        "report": "results/isaaclab_multirotor_cf2x_hover_pd_patch75_formation_tracker_shadow_inference/cf2x_multirotor_smoke_report.json",
    },
    {
        "mission": "rescue",
        "variant": "raw_takeover_delta012",
        "role": "rejected_direct_takeover",
        "report": "results/isaaclab_multirotor_cf2x_patch76_rescue_guarded_learned_tracker/cf2x_multirotor_smoke_report.json",
    },
    {
        "mission": "rescue",
        "variant": "raw_takeover_delta006",
        "role": "rejected_direct_takeover",
        "report": "results/isaaclab_multirotor_cf2x_patch76_rescue_guarded_learned_tracker_g006/cf2x_multirotor_smoke_report.json",
    },
    {
        "mission": "rescue",
        "variant": "blend_a020_delta003_state",
        "role": "diagnostic_blended",
        "report": "results/isaaclab_multirotor_cf2x_patch76_rescue_guarded_blend_state_g003_a020/cf2x_multirotor_smoke_report.json",
    },
    {
        "mission": "formation",
        "variant": "blend_a020_delta003_state",
        "role": "diagnostic_blended",
        "report": "results/isaaclab_multirotor_cf2x_patch76_formation_guarded_blend_state_g003_a020/cf2x_multirotor_smoke_report.json",
    },
    {
        "mission": "formation",
        "variant": "blend_a010_delta0015_state",
        "role": "diagnostic_blended",
        "report": "results/isaaclab_multirotor_cf2x_patch76_formation_guarded_blend_state_g0015_a010/cf2x_multirotor_smoke_report.json",
    },
    {
        "mission": "formation",
        "variant": "blend_a005_delta00075_state",
        "role": "diagnostic_blended",
        "report": "results/isaaclab_multirotor_cf2x_patch76_formation_guarded_blend_state_g00075_a005/cf2x_multirotor_smoke_report.json",
    },
    {
        "mission": "rescue",
        "variant": "blend_a005_delta00075_xy010",
        "role": "selected_conservative",
        "report": "results/isaaclab_multirotor_cf2x_patch76_rescue_guarded_blend_state_g00075_a005_xy010/cf2x_multirotor_smoke_report.json",
    },
    {
        "mission": "formation",
        "variant": "blend_a005_delta00075_xy010",
        "role": "selected_conservative",
        "report": "results/isaaclab_multirotor_cf2x_patch76_formation_guarded_blend_state_g00075_a005_xy010/cf2x_multirotor_smoke_report.json",
    },
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="paper_notes/cf2x_guarded_tracker_patch76")
    return parser


def _mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _mission_row(spec: dict[str, str]) -> dict[str, Any]:
    path = ROOT / spec["report"]
    payload = read_json(path)
    telemetry = payload.get("tracker_telemetry") or {}
    shadow = payload.get("tracker_imitation_shadow") or {}
    guard = payload.get("tracker_guarded_control") or {}
    controller = payload.get("controller") or {}
    per_instance = payload.get("per_instance") or []
    final_xy = [float(row.get("final_xy_target_error_m", 0.0)) for row in per_instance]
    final_z = [float(row.get("vertical_delta_m", 0.0)) for row in per_instance]
    max_xy = [float(row.get("max_xy_target_error_m", 0.0)) for row in per_instance]
    max_z = [float(row.get("max_abs_z_error_m", 0.0)) for row in per_instance]
    worst = shadow.get("worst_label_error") or {}
    return {
        "mission": spec["mission"],
        "variant": spec["variant"],
        "role": spec["role"],
        "report_path": str(path.relative_to(ROOT)),
        "ok": bool(payload.get("ok", False)),
        "control_mode": payload.get("control_mode"),
        "learned_controller_flag": bool(payload.get("learned_controller", False)),
        "blend_alpha": _float_or_none(guard.get("blend_alpha")),
        "max_allowed_thrust_delta_n": _float_or_none(guard.get("max_allowed_thrust_delta_n")),
        "model_commanded_fraction": _float_or_none(guard.get("model_commanded_fraction")),
        "fallback_fraction": _float_or_none(guard.get("fallback_fraction")),
        "state_fallback_env_steps": int(guard.get("state_fallback_env_steps", 0)),
        "xy_error_fallback_env_steps": int(guard.get("xy_error_fallback_env_steps", 0)),
        "z_error_fallback_env_steps": int(guard.get("z_error_fallback_env_steps", 0)),
        "separation_fallback_env_steps": int(guard.get("separation_fallback_env_steps", 0)),
        "max_observed_thrust_delta_n": _float_or_none(guard.get("max_observed_thrust_delta_n")),
        "max_raw_thrust_delta_n": _float_or_none(guard.get("max_raw_thrust_delta_n")),
        "guard_max_xy_target_error_m": _float_or_none(guard.get("max_xy_target_error_m")),
        "guard_max_z_error_m": _float_or_none(guard.get("max_z_error_m")),
        "guard_min_root_pairwise_xy_m": _float_or_none(guard.get("min_root_pairwise_xy_m")),
        "controller_tracker_guard_blend_alpha": _float_or_none(controller.get("tracker_guard_blend_alpha")),
        "shadow_sample_count": int(shadow.get("sample_count", 0)),
        "shadow_overall_mae": float(shadow.get("overall_mae", 0.0)),
        "shadow_thrust_mae_n": float(shadow.get("thrust_mae_n", 0.0)),
        "shadow_wrench_mae": float(shadow.get("wrench_mae", 0.0)),
        "shadow_worst_label": worst.get("label"),
        "shadow_worst_step": int(worst.get("step", -1)),
        "shadow_worst_abs_error": float(worst.get("abs_error", 0.0)),
        "telemetry_sample_count": int(telemetry.get("sample_count", 0)),
        "max_sampled_xy_target_error_m": float(telemetry.get("max_sampled_xy_target_error_m", 0.0)),
        "mean_sampled_xy_target_error_m": float(telemetry.get("mean_sampled_xy_target_error_m", 0.0)),
        "max_sampled_abs_z_error_m": float(telemetry.get("max_sampled_abs_z_error_m", 0.0)),
        "min_sampled_root_pairwise_xy_m": _float_or_none(telemetry.get("min_sampled_root_pairwise_xy_m")),
        "mean_final_xy_target_error_m": _mean(final_xy),
        "max_final_xy_target_error_m": max(final_xy) if final_xy else 0.0,
        "mean_vertical_delta_m": _mean(final_z),
        "max_abs_vertical_delta_m": max([abs(value) for value in final_z]) if final_z else 0.0,
        "max_per_env_xy_target_error_m": max(max_xy) if max_xy else 0.0,
        "max_per_env_abs_z_error_m": max(max_z) if max_z else 0.0,
    }


def _add_baseline_deltas(rows: list[dict[str, Any]]) -> None:
    baselines = {
        row["mission"]: row
        for row in rows
        if row["role"] == "baseline"
    }
    metrics = [
        "max_sampled_xy_target_error_m",
        "mean_sampled_xy_target_error_m",
        "max_sampled_abs_z_error_m",
        "mean_final_xy_target_error_m",
        "max_final_xy_target_error_m",
        "shadow_overall_mae",
    ]
    for row in rows:
        baseline = baselines.get(row["mission"])
        if not baseline:
            continue
        for metric in metrics:
            row[f"delta_vs_hover_{metric}"] = float(row[metric]) - float(baseline[metric])
        baseline_sep = baseline.get("min_sampled_root_pairwise_xy_m")
        row_sep = row.get("min_sampled_root_pairwise_xy_m")
        row["delta_vs_hover_min_sampled_root_pairwise_xy_m"] = (
            float(row_sep) - float(baseline_sep)
            if row_sep is not None and baseline_sep is not None
            else None
        )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "mission",
        "variant",
        "role",
        "ok",
        "control_mode",
        "blend_alpha",
        "max_allowed_thrust_delta_n",
        "model_commanded_fraction",
        "fallback_fraction",
        "state_fallback_env_steps",
        "xy_error_fallback_env_steps",
        "z_error_fallback_env_steps",
        "separation_fallback_env_steps",
        "max_observed_thrust_delta_n",
        "max_raw_thrust_delta_n",
        "shadow_sample_count",
        "shadow_overall_mae",
        "shadow_thrust_mae_n",
        "shadow_wrench_mae",
        "shadow_worst_label",
        "shadow_worst_step",
        "shadow_worst_abs_error",
        "telemetry_sample_count",
        "max_sampled_xy_target_error_m",
        "delta_vs_hover_max_sampled_xy_target_error_m",
        "mean_sampled_xy_target_error_m",
        "delta_vs_hover_mean_sampled_xy_target_error_m",
        "max_sampled_abs_z_error_m",
        "delta_vs_hover_max_sampled_abs_z_error_m",
        "min_sampled_root_pairwise_xy_m",
        "delta_vs_hover_min_sampled_root_pairwise_xy_m",
        "mean_final_xy_target_error_m",
        "delta_vs_hover_mean_final_xy_target_error_m",
        "max_final_xy_target_error_m",
        "delta_vs_hover_max_final_xy_target_error_m",
        "report_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column) for column in columns})


def _fmt_optional(value: Any, digits: int = 6) -> str:
    if value is None:
        return "-"
    return f"{float(value):.{digits}f}"


def _write_markdown(path: Path, summary: dict[str, Any]) -> None:
    rows = summary["rows"]
    selected = [row for row in rows if row["role"] == "selected_conservative"]
    lines = [
        "# Patch76 cf2x Guarded Tracker Control",
        "",
        "Patch76 tests whether the Patch74 supervised tracker can move from online shadow inference to guarded closed-loop cf2x commands. The useful result is conservative residual-style blending, not full learned low-level control.",
        "",
        "| Mission | Variant | Role | Model cmd frac | Max xy (m) | Delta max xy | Mean xy (m) | Delta mean xy | Max z (m) | Delta max z | Min sep (m) | Delta sep | Shadow MAE |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {mission} | {variant} | {role} | {cmd} | {max_xy:.6f} | {dmax_xy} | {mean_xy:.6f} | {dmean_xy} | {max_z:.6f} | {dmax_z} | {sep} | {dsep} | {mae:.6f} |".format(
                mission=row["mission"],
                variant=row["variant"],
                role=row["role"],
                cmd=_fmt_optional(row.get("model_commanded_fraction"), 4),
                max_xy=row["max_sampled_xy_target_error_m"],
                dmax_xy=_fmt_optional(row.get("delta_vs_hover_max_sampled_xy_target_error_m")),
                mean_xy=row["mean_sampled_xy_target_error_m"],
                dmean_xy=_fmt_optional(row.get("delta_vs_hover_mean_sampled_xy_target_error_m")),
                max_z=row["max_sampled_abs_z_error_m"],
                dmax_z=_fmt_optional(row.get("delta_vs_hover_max_sampled_abs_z_error_m")),
                sep=_fmt_optional(row.get("min_sampled_root_pairwise_xy_m")),
                dsep=_fmt_optional(row.get("delta_vs_hover_min_sampled_root_pairwise_xy_m")),
                mae=row["shadow_overall_mae"],
            )
        )
    lines.extend(["", "## Selected Conservative Guard", ""])
    for row in selected:
        lines.append(
            "- {mission}: alpha={alpha}, commanded fraction={cmd}, max xy delta={dxy}, max z delta={dz}, min-separation delta={dsep}, shadow MAE={mae:.6f}.".format(
                mission=row["mission"],
                alpha=_fmt_optional(row.get("blend_alpha"), 3),
                cmd=_fmt_optional(row.get("model_commanded_fraction"), 4),
                dxy=_fmt_optional(row.get("delta_vs_hover_max_sampled_xy_target_error_m")),
                dz=_fmt_optional(row.get("delta_vs_hover_max_sampled_abs_z_error_m")),
                dsep=_fmt_optional(row.get("delta_vs_hover_min_sampled_root_pairwise_xy_m")),
                mae=row["shadow_overall_mae"],
            )
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- Direct learned takeover with loose delta guards is rejected: it compounds tracking drift and worsens the online error distribution.",
            "- Conservative blending can command a nonzero fraction of env-steps while avoiding the large rescue drift and formation separation regressions.",
            "- The selected guard is best framed as guarded residual assistance over `hover_pd`, not as a solved learned rotor-level tracker or rotor-level task training.",
            "",
            "Artifacts:",
            "",
            f"- JSON: `{summary['outputs']['json']}`",
            f"- CSV: `{summary['outputs']['csv']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [_mission_row(spec) for spec in RUNS]
    _add_baseline_deltas(rows)
    selected = [row for row in rows if row["role"] == "selected_conservative"]
    summary = {
        "schema": "md_qd_swarm_cf2x_guarded_tracker_patch76_v1",
        "rows": rows,
        "selected_conservative": selected,
        "decision": {
            "keep_code_path": True,
            "claim": "guarded residual-style low-level tracker assistance",
            "rejected_claim": "full learned low-level cf2x controller",
            "selected_variant": "blend_a005_delta00075_xy010",
        },
        "outputs": {
            "json": str((output_dir / "cf2x_guarded_tracker_patch76_summary.json").relative_to(ROOT)),
            "csv": str((output_dir / "cf2x_guarded_tracker_patch76_summary.csv").relative_to(ROOT)),
            "markdown": str((output_dir / "cf2x_guarded_tracker_patch76_summary.md").relative_to(ROOT)),
        },
        "limits": [
            "The learned tracker is blended with hover_pd and guarded by state-envelope fallback.",
            "This is not independent learned hover, full learned rotor-level control, or rotor-level task training.",
            "The formation selected run still has a small mean/final xy trade-off versus hover_pd, so claims should emphasize safety-bounded residual assistance.",
        ],
    }
    json_path = output_dir / "cf2x_guarded_tracker_patch76_summary.json"
    csv_path = output_dir / "cf2x_guarded_tracker_patch76_summary.csv"
    md_path = output_dir / "cf2x_guarded_tracker_patch76_summary.md"
    write_json(json_path, summary)
    _write_csv(csv_path, rows)
    _write_markdown(md_path, summary)
    print(summary["outputs"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
