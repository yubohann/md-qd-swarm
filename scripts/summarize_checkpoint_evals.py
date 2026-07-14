"""Summarize checkpoint replay evaluations."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

from mdqd.io import read_json, write_json


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-prefix", required=True)
    parser.add_argument("--output-dir", required=True)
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


def _task_from_name(name: str) -> str:
    if "formation" in name:
        return "formation"
    if "rescue" in name:
        return "rescue"
    return "unknown"


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    title = str(payload.get("suite_prefix", "Checkpoint Eval")).replace("_", " ")
    lines = [
        f"# {title} Checkpoint Replay Summary",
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
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    run_rows: list[dict[str, Any]] = []
    for path in sorted((root / "results" / "checkpoint_eval").glob(f"{args.suite_prefix}*/checkpoint_eval.json")):
        payload = read_json(path)
        metrics = payload.get("metrics", {})
        run_name = path.parent.name
        run_rows.append(
            {
                "run": run_name,
                "task": _task_from_name(run_name),
                "success_rate": float(metrics.get("success_rate", 0.0)),
                "coverage_rate": float(metrics.get("coverage_rate", 0.0)),
                "constraint_violation": float(metrics.get("constraint_violation", 0.0)),
                "episode_return": float(metrics.get("episode_return", 0.0)),
                "steps": int(payload.get("steps", 0)),
                "checkpoint": payload.get("checkpoint"),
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
                "return_mean": _mean(col("episode_return")),
                "return_sd": _sd(col("episode_return")),
            }
        )
    summary = {
        "schema": "md_qd_swarm_checkpoint_eval_summary_v1",
        "suite_prefix": args.suite_prefix,
        "run_count": len(run_rows),
        "run_rows": run_rows,
        "task_rows": task_rows,
    }
    write_json(output_dir / "checkpoint_eval_summary.json", summary)
    _write_markdown(output_dir / "checkpoint_eval_summary.md", summary)
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
