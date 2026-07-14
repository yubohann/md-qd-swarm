"""Summarize cf2x tracker-imitation diagnostics across recent patches."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from mdqd.io import read_json, write_json


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = [
    (
        "Patch72 baseline dataset, legacy split",
        ROOT / "results/cf2x_tracker_imitation_patch72_error_audit/cf2x_tracker_imitation_summary.json",
    ),
    (
        "Patch73 early-dense dataset, legacy split",
        ROOT / "results/cf2x_tracker_imitation_patch73_early_dense/cf2x_tracker_imitation_summary.json",
    ),
    (
        "Patch74 early-dense dataset, balanced split",
        ROOT / "results/cf2x_tracker_imitation_patch74_early_dense_balanced_split/cf2x_tracker_imitation_summary.json",
    ),
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper_notes/cf2x_tracker_imitation_patch74_progress")
    return parser


def _row(name: str, path: Path) -> dict[str, Any]:
    payload = read_json(path)
    val_metrics = payload.get("val_metrics") or {}
    per_label = payload.get("val_per_label_mae") or {}
    worst = payload.get("worst_val_label_error") or {}
    return {
        "name": name,
        "path": str(path),
        "dataset": payload.get("dataset"),
        "rows": int(payload.get("rows", 0)),
        "train_rows": int(payload.get("train_rows", 0)),
        "val_rows": int(payload.get("val_rows", 0)),
        "split_mode": payload.get("split_mode", "legacy_step"),
        "device": payload.get("device"),
        "peak_torch_memory_mib": float(payload.get("peak_torch_memory_mib", 0.0)),
        "val_mse": float(val_metrics.get("mse", 0.0)),
        "val_mae": float(val_metrics.get("mae", 0.0)),
        "val_thrust_mae_n": float(val_metrics.get("thrust_mae_n", 0.0)),
        "val_wrench_mae": float(val_metrics.get("wrench_mae", 0.0)),
        "val_max_abs_error": float(val_metrics.get("max_abs_error", 0.0)),
        "wrench_fz_mae": float(per_label.get("wrench_fz_n", 0.0)),
        "worst_label": worst.get("label"),
        "worst_step": int(worst.get("step", -1)),
        "worst_env_index": int(worst.get("env_index", -1)),
        "worst_mission_id": int(worst.get("mission_id", -1)),
        "worst_abs_error": float(worst.get("abs_error", 0.0)),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "name",
        "rows",
        "train_rows",
        "val_rows",
        "split_mode",
        "device",
        "peak_torch_memory_mib",
        "val_mse",
        "val_mae",
        "val_thrust_mae_n",
        "val_wrench_mae",
        "wrench_fz_mae",
        "val_max_abs_error",
        "worst_label",
        "worst_step",
        "worst_env_index",
        "worst_mission_id",
        "worst_abs_error",
        "path",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column) for column in columns})


def _write_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# cf2x Tracker Imitation Progress",
        "",
        "| Run | Rows | Split | Val MAE | Thrust MAE (N) | Wrench MAE | wrench_fz_n MAE | Worst abs error |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {name} | {rows} | {split_mode} | {val_mae:.6f} | {val_thrust_mae_n:.6f} | "
            "{val_wrench_mae:.6f} | {wrench_fz_mae:.6f} | {worst_abs_error:.6f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- Patch73 increases telemetry coverage but the legacy step-based split puts almost all startup samples into validation, so it is a split-diagnostic failure rather than a learned-tracker improvement.",
            "- Patch74 keeps the early-dense telemetry and uses a deterministic balanced split, reducing the vertical-wrench holdout error substantially.",
            "- These runs still imitate labels from the hand-coded `hover_pd` tracker and are not closed-loop learned flight control.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else (ROOT / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [_row(name, path) for name, path in DEFAULT_RUNS]
    best = min(rows, key=lambda row: row["wrench_fz_mae"])
    summary = {
        "schema": "md_qd_swarm_cf2x_tracker_imitation_progress_v1",
        "rows": rows,
        "best_by_wrench_fz_mae": best,
        "limits": [
            "All rows are supervised imitation diagnostics for labels generated by the hand-coded hover_pd tracker.",
            "No model in this comparison has been deployed as a closed-loop IsaacLab low-level controller.",
        ],
    }
    json_path = output_dir / "cf2x_tracker_imitation_progress_summary.json"
    csv_path = output_dir / "cf2x_tracker_imitation_progress_summary.csv"
    md_path = output_dir / "cf2x_tracker_imitation_progress_summary.md"
    write_json(json_path, summary)
    _write_csv(csv_path, rows)
    _write_markdown(md_path, rows)
    print({"json": str(json_path), "csv": str(csv_path), "md": str(md_path), "best": best["name"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
