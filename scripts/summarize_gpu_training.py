"""Summarize GPU inner-RL training suites."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

from mdqd.io import read_json, write_json


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-prefix", default="final_gpu_long_patch12")
    parser.add_argument("--output-dir", default="paper_notes/patch12_gpu_training")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _sd(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu = _mean(values)
    return math.sqrt(sum((value - mu) ** 2 for value in values) / (len(values) - 1))


def _max_csv(path: Path, column: str) -> float:
    if not path.exists():
        return 0.0
    values = []
    with path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                values.append(float(row.get(column, "0") or 0.0))
            except ValueError:
                pass
    return max(values) if values else 0.0


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    title = str(payload.get("suite_prefix", "GPU Training")).replace("_", " ").strip()
    lines = [
        f"# {title} GPU Training Summary",
        "",
        f"Suite prefix: `{payload['suite_prefix']}`",
        "",
        "| Task | Runs | Success | Coverage | Constraint violation |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in payload["task_rows"]:
        lines.append(
            "| "
            f"{row['task']} | {row['runs']} | "
            f"{row['success_mean']:.4f} +/- {row['success_sd']:.4f} | "
            f"{row['coverage_mean']:.4f} +/- {row['coverage_sd']:.4f} | "
            f"{row['violation_mean']:.4f} +/- {row['violation_sd']:.4f} |"
        )
    lines.extend(
        [
            "",
            "GPU monitor:",
            "",
            f"- Max GPU utilization: `{payload['gpu_peak']['utilization_percent']:.1f}%`",
            f"- Max VRAM used: `{payload['gpu_peak']['memory_used_mib']:.1f} MiB`",
            f"- Max power: `{payload['gpu_peak']['power_w']:.2f} W`",
            f"- Max temperature: `{payload['gpu_peak']['temperature_c']:.1f} C`",
            "",
            "Limitations:",
            "",
            "- These are CUDA high-level inner-learner runs, not rotor-level IsaacLab quadrotor training.",
            "- The Torch learner now includes a centralized-critic MAPPO bridge for the local simple-swarm layer; manuscript claims must not call it a full rotor-level MAPPO/FPO/ReinFlow implementation.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    run_rows = []
    for run_dir in sorted((root / "results" / "inner_rl").glob(f"{args.suite_prefix}*")):
        result_path = run_dir / "training_result.json"
        if not result_path.exists():
            continue
        result = read_json(result_path)
        meta = result.get("metadata", {})
        final_eval = dict(meta.get("final_eval", {}))
        task = "formation" if "formation" in run_dir.name else "rescue" if "rescue" in run_dir.name else "unknown"
        run_rows.append(
            {
                "run": run_dir.name,
                "task": task,
                "success_rate": float(final_eval.get("success_rate", 0.0)),
                "coverage_rate": float(final_eval.get("coverage_rate", 0.0)),
                "constraint_violation": float(final_eval.get("constraint_violation", 0.0)),
                "eval_return": float(final_eval.get("eval_return", 0.0)),
                "episodes": int(meta.get("episodes", 0)),
                "horizon": int(meta.get("horizon", 0)),
            }
        )

    task_rows = []
    for task in sorted({row["task"] for row in run_rows}):
        items = [row for row in run_rows if row["task"] == task]
        def col(name: str) -> list[float]:
            return [float(item[name]) for item in items]

        task_rows.append(
            {
                "task": task,
                "runs": len(items),
                "success_mean": _mean(col("success_rate")),
                "success_sd": _sd(col("success_rate")),
                "coverage_mean": _mean(col("coverage_rate")),
                "coverage_sd": _sd(col("coverage_rate")),
                "violation_mean": _mean(col("constraint_violation")),
                "violation_sd": _sd(col("constraint_violation")),
            }
        )

    gpu_dirs = sorted((root / "results" / "gpu_monitor").glob(f"{args.suite_prefix}*"))
    gpu_peak = {
        "utilization_percent": max((_max_csv(path / "gpu_usage.csv", "utilization.gpu") for path in gpu_dirs), default=0.0),
        "memory_used_mib": max((_max_csv(path / "gpu_usage.csv", "memory.used") for path in gpu_dirs), default=0.0),
        "power_w": max((_max_csv(path / "gpu_usage.csv", "power.draw") for path in gpu_dirs), default=0.0),
        "temperature_c": max((_max_csv(path / "gpu_usage.csv", "temperature.gpu") for path in gpu_dirs), default=0.0),
    }
    payload = {
        "schema": "md_qd_swarm_gpu_training_summary_v1",
        "suite_prefix": str(args.suite_prefix),
        "run_count": len(run_rows),
        "run_rows": run_rows,
        "task_rows": task_rows,
        "gpu_peak": gpu_peak,
    }
    write_json(output_dir / "gpu_training_summary.json", payload)
    _write_markdown(output_dir / "gpu_training_summary.md", payload)
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
