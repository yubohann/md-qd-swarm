"""Build the A10 support-and-risk dataset from A9 runner artifacts.

This script combines three evidence streams:

* static support/action-neighborhood features from A9 transition replay;
* paired official-vs-residual online trend summaries from TestWorker histories;
* map-level regression labels.

It deliberately does not emit an online fallback policy. The output is only a
frozen dataset and a readiness report for the next A10 risk-critic step.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from typing import Any

from scripts.analyze_marvel_a9_online_trends import analyze_runner as analyze_trends
from scripts.analyze_marvel_a9_state_risk import analyze_runner as analyze_state_risk


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_a10_support_risk_dataset_v1"

STATE_FEATURES = [
    "changed_rate",
    "waypoint_changed_rate",
    "heading_only_rate",
    "candidate_exact_rate",
    "candidate_same_slot_rate",
    "frontier_delta_mean",
    "f5_delta_mean",
    "official_gap_mean",
    "safe_count_mean",
    "official_entropy_mean",
    "residual_entropy_mean",
    "candidate_entropy_mean",
    "semantic_risk_rate",
]

TREND_FEATURES = [
    "history_len",
    "worst_explored_delta",
    "worst_explored_step",
    "worst_overlap_delta",
    "worst_overlap_step",
    "first_step_regression",
    "early_explored_delta_mean",
    "mid_explored_delta_mean",
    "late_explored_delta_mean",
    "early_overlap_delta_mean",
    "mid_overlap_delta_mean",
    "late_overlap_delta_mean",
    "residual_early_progress_slope",
    "official_early_progress_slope",
    "residual_late_progress_slope",
    "official_late_progress_slope",
    "residual_early_overlap_slope",
    "official_early_overlap_slope",
    "residual_late_overlap_slope",
    "official_late_overlap_slope",
    "early_changed_rate",
    "late_changed_rate",
]

LABELS = [
    "failure_label",
    "explored_failure_label",
    "overlap_failure_label",
    "soft_risk_score",
]


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def _float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _mean(values: list[float]) -> float:
    values = [value for value in values if math.isfinite(value)]
    return float(mean(values)) if values else 0.0


def _runner_label(path: Path) -> str:
    name = path.name
    return name[len("abc_exec_") :] if name.startswith("abc_exec_") else name


def _trend_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        failure_explored_delta=float(args.failure_explored_delta),
        failure_overlap_delta=float(args.failure_overlap_delta),
        step_explored_regression=float(args.step_explored_regression),
        step_overlap_regression=float(args.step_overlap_regression),
    )


def _by_map(rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for row in rows:
        out[int(row.get("map_index", -1))] = row
    return out


def _build_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for runner_arg in args.runner_dir:
        runner_dir = _resolve(runner_arg)
        run_label = _runner_label(runner_dir)
        state = analyze_state_risk(runner_dir)
        trends = analyze_trends(runner_dir, _trend_args(args))
        state_by_map = _by_map(state.get("per_map", []))
        trend_by_map = _by_map(trends.get("per_map", []))
        for map_index in sorted(set(state_by_map) | set(trend_by_map)):
            state_row = state_by_map.get(map_index, {})
            trend_row = trend_by_map.get(map_index, {})
            final_explored_delta = _float(
                trend_row.get("final_explored_delta"),
                _float(state_row.get("explored_delta")),
            )
            final_overlap_delta = _float(
                trend_row.get("final_overlap_delta"),
                _float(state_row.get("overlap_delta")),
            )
            explored_failure = int(final_explored_delta < float(args.failure_explored_delta))
            overlap_failure = int(final_overlap_delta > float(args.failure_overlap_delta))
            soft_risk = max(0.0, float(args.failure_explored_delta) - final_explored_delta)
            soft_risk += max(0.0, final_overlap_delta - float(args.failure_overlap_delta))
            row = {
                "run_label": run_label,
                "runner_dir": str(runner_dir),
                "map_index": map_index,
                "seed": int(trend_row.get("seed", -1)),
                "map_file": trend_row.get("map_file") or state_row.get("map_file", ""),
                "quality_delta": _float(state_row.get("quality_delta")),
                "final_explored_delta": final_explored_delta,
                "final_overlap_delta": final_overlap_delta,
                "travel_delta": _float(state_row.get("travel_delta")),
                "failure_label": int(explored_failure or overlap_failure),
                "explored_failure_label": explored_failure,
                "overlap_failure_label": overlap_failure,
                "soft_risk_score": soft_risk,
                "paired_trend_available": bool(trend_row.get("history_available", False)),
            }
            for key in STATE_FEATURES:
                row[key] = _float(state_row.get(key), math.nan)
            for key in TREND_FEATURES:
                value = trend_row.get(key, math.nan)
                row[key] = _float(value, math.nan) if value is not None else math.nan
            rows.append(row)
    return rows


def _feature_gaps(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    failures = [row for row in rows if int(row.get("failure_label", 0)) == 1]
    nonfailures = [row for row in rows if int(row.get("failure_label", 0)) == 0]
    out = []
    for key in STATE_FEATURES + TREND_FEATURES:
        failure_mean = _mean([_float(row.get(key), math.nan) for row in failures])
        nonfailure_mean = _mean([_float(row.get(key), math.nan) for row in nonfailures])
        out.append(
            {
                "feature": key,
                "failure_mean": failure_mean,
                "nonfailure_mean": nonfailure_mean,
                "gap_failure_minus_nonfailure": failure_mean - nonfailure_mean,
            }
        )
    return sorted(out, key=lambda row: abs(float(row["gap_failure_minus_nonfailure"])), reverse=True)


def _readiness(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    run_count = len({str(row.get("run_label")) for row in rows})
    failure_count = sum(int(row.get("failure_label", 0)) for row in rows)
    explored_failures = sum(int(row.get("explored_failure_label", 0)) for row in rows)
    overlap_failures = sum(int(row.get("overlap_failure_label", 0)) for row in rows)
    trend_available = sum(int(bool(row.get("paired_trend_available"))) for row in rows)
    ready_for_offline_training = (
        run_count >= int(args.min_runs_for_training)
        and len(rows) >= int(args.min_rows_for_training)
        and failure_count >= int(args.min_failures_for_training)
    )
    qualified_for_online_gate = (
        run_count >= int(args.min_runs_for_online_gate)
        and len(rows) >= int(args.min_rows_for_online_gate)
        and failure_count >= int(args.min_failures_for_online_gate)
        and trend_available == len(rows)
    )
    return {
        "row_count": len(rows),
        "run_count": run_count,
        "failure_count": failure_count,
        "explored_failure_count": explored_failures,
        "overlap_failure_count": overlap_failures,
        "paired_trend_rows": trend_available,
        "ready_for_offline_risk_training": bool(ready_for_offline_training),
        "qualified_for_online_gate": bool(qualified_for_online_gate),
        "decision": (
            "a10_dataset_ready_for_offline_risk_training"
            if ready_for_offline_training
            else "a10_dataset_collection_not_enough"
        ),
        "online_gate_decision": (
            "online_gate_not_authorized"
            if not qualified_for_online_gate
            else "online_gate_data_volume_ready_but_model_calibration_still_required"
        ),
        "required": {
            "min_runs_for_training": int(args.min_runs_for_training),
            "min_rows_for_training": int(args.min_rows_for_training),
            "min_failures_for_training": int(args.min_failures_for_training),
            "min_runs_for_online_gate": int(args.min_runs_for_online_gate),
            "min_rows_for_online_gate": int(args.min_rows_for_online_gate),
            "min_failures_for_online_gate": int(args.min_failures_for_online_gate),
        },
        "boundary": (
            "This dataset can support an offline A10 risk-critic experiment. "
            "It does not authorize a deployed fallback, b80/b120/b160, or an "
            "official MARVEL success claim."
        ),
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "run_label",
        "runner_dir",
        "map_index",
        "seed",
        "map_file",
        "quality_delta",
        "final_explored_delta",
        "final_overlap_delta",
        "travel_delta",
        "paired_trend_available",
    ] + LABELS + STATE_FEATURES + TREND_FEATURES
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    readiness = payload["readiness"]
    rows = payload["rows"]
    failures = [row for row in rows if int(row.get("failure_label", 0)) == 1]
    lines = [
        "# MARVEL A10 Support-Risk Dataset",
        "",
        f"Schema: `{payload['schema']}`",
        f"Rows: `{readiness['row_count']}`",
        f"Runs: `{readiness['run_count']}`",
        f"Failures: `{readiness['failure_count']}`",
        f"Ready for offline risk training: `{readiness['ready_for_offline_risk_training']}`",
        f"Qualified for online gate: `{readiness['qualified_for_online_gate']}`",
        f"Decision: `{readiness['decision']}`",
        f"Online gate decision: `{readiness['online_gate_decision']}`",
        "",
        "## Boundary",
        "",
        readiness["boundary"],
        "",
        "## Label",
        "",
        "```text",
        f"failure_label = final_explored_delta < {payload['thresholds']['failure_explored_delta']} or final_overlap_delta > {payload['thresholds']['failure_overlap_delta']}",
        "soft_risk_score = explored regression deficit + overlap regression excess",
        "```",
        "",
        "## Failure Rows",
        "",
        "| Run | Map | File | Explored delta | Overlap delta | First regression step | Late overlap delta | Changed | Gap |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in failures:
        first = row.get("first_step_regression")
        first_text = "" if first is None or not math.isfinite(_float(first, math.nan)) else str(int(_float(first)))
        lines.append(
            "| {run} | {map_index} | `{map_file}` | {explored:+.4f} | {overlap:+.4f} | {first} | {late_overlap:+.4f} | {changed:.3f} | {gap:.3f} |".format(
                run=row.get("run_label"),
                map_index=row.get("map_index"),
                map_file=row.get("map_file"),
                explored=_float(row.get("final_explored_delta")),
                overlap=_float(row.get("final_overlap_delta")),
                first=first_text,
                late_overlap=_float(row.get("late_overlap_delta_mean")),
                changed=_float(row.get("changed_rate")),
                gap=_float(row.get("official_gap_mean")),
            )
        )
    lines.extend(
        [
            "",
            "## Largest Feature Gaps",
            "",
            "| Feature | Failure mean | Nonfailure mean | Gap |",
            "|---|---:|---:|---:|",
        ]
    )
    for item in payload["feature_gaps"][:16]:
        lines.append(
            "| `{feature}` | {failure:.4f} | {nonfailure:.4f} | {gap:+.4f} |".format(
                feature=item["feature"],
                failure=_float(item["failure_mean"]),
                nonfailure=_float(item["nonfailure_mean"]),
                gap=_float(item["gap_failure_minus_nonfailure"]),
            )
        )
    lines.extend(
        [
            "",
            "## Next Action",
            "",
            "Use this frozen dataset to train or calibrate an A10 risk critic offline. Any deployed online gate still needs heldout-run calibration and a guarded same-seed/fresh m10 rerun. Do not scale to b80/b120/b160 from this dataset alone.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner-dir", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--failure-explored-delta", type=float, default=-0.05)
    parser.add_argument("--failure-overlap-delta", type=float, default=0.05)
    parser.add_argument("--step-explored-regression", type=float, default=-0.02)
    parser.add_argument("--step-overlap-regression", type=float, default=0.04)
    parser.add_argument("--min-runs-for-training", type=int, default=2)
    parser.add_argument("--min-rows-for-training", type=int, default=20)
    parser.add_argument("--min-failures-for-training", type=int, default=5)
    parser.add_argument("--min-runs-for-online-gate", type=int, default=3)
    parser.add_argument("--min-rows-for-online-gate", type=int, default=60)
    parser.add_argument("--min-failures-for-online-gate", type=int, default=10)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _build_rows(args)
    payload = {
        "schema": SCHEMA,
        "runner_dirs": [str(_resolve(path)) for path in args.runner_dir],
        "thresholds": {
            "failure_explored_delta": float(args.failure_explored_delta),
            "failure_overlap_delta": float(args.failure_overlap_delta),
            "step_explored_regression": float(args.step_explored_regression),
            "step_overlap_regression": float(args.step_overlap_regression),
        },
        "state_features": STATE_FEATURES,
        "trend_features": TREND_FEATURES,
        "rows": rows,
        "feature_gaps": _feature_gaps(rows),
        "readiness": _readiness(rows, args),
    }
    (output_dir / "marvel_a10_support_risk_dataset.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_jsonl(output_dir / "marvel_a10_support_risk_rows.jsonl", rows)
    _write_csv(output_dir / "marvel_a10_support_risk_rows.csv", rows)
    _write_markdown(output_dir / "marvel_a10_support_risk_dataset.md", payload)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "decision": payload["readiness"]["decision"],
                "online_gate_decision": payload["readiness"]["online_gate_decision"],
                "row_count": payload["readiness"]["row_count"],
                "failure_count": payload["readiness"]["failure_count"],
                "qualified_for_online_gate": payload["readiness"]["qualified_for_online_gate"],
            },
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
