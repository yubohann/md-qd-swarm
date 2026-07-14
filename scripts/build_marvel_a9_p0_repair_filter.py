"""Build a conservative A9 residual-policy P0 repair filter.

This is not the official MARVEL alignment gate. It consumes A9 residual-policy
smoke analyses and answers a narrower question:

    do we have a repeatedly positive A9 repair candidate worth sending into a
    dedicated P0 residual-policy runner?

The output deliberately keeps official scale-up disabled.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from mdqd.io import write_json


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_a9_p0_repair_filter_v1"


DEFAULT_ANALYSIS_JSONS = [
    "paper_notes/abc_exec_20260626_a9_p0_repair_smoke_m2_s16_analysis/marvel_a9_safe_action_matrix_analysis.json",
    "paper_notes/abc_exec_20260626_a9_p0_repair_smoke_m4_s24_analysis/marvel_a9_safe_action_matrix_analysis.json",
    "paper_notes/abc_exec_20260626_a9_p0_repair_smoke_m5_s32_analysis/marvel_a9_safe_action_matrix_analysis.json",
]


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload if isinstance(payload, dict) else {}


def _float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _mean(values: list[float]) -> float:
    return float(mean(values)) if values else 0.0


def _min(values: list[float]) -> float:
    return float(min(values)) if values else 0.0


def _candidate_ids_for_run(run_dir: Path) -> list[str]:
    smoke_path = run_dir / "marvel_descriptor_residual_policy_smoke.json"
    if not smoke_path.exists():
        return []
    report = _read_json(smoke_path)
    ids: list[str] = []
    for item in report.get("candidate_reports", []):
        if isinstance(item, dict) and item.get("candidate_id") is not None:
            ids.append(str(item["candidate_id"]))
    return sorted(set(ids))


def _run_records_from_analysis(path: Path) -> list[dict[str, Any]]:
    data = _read_json(path)
    records: list[dict[str, Any]] = []
    for run in data.get("runs", []):
        if not isinstance(run, dict):
            continue
        run_dir = _resolve(run.get("run_dir", ""))
        guard = run.get("guard") if isinstance(run.get("guard"), dict) else {}
        residual = (
            run.get("transition_summary_residual")
            if isinstance(run.get("transition_summary_residual"), dict)
            else {}
        )
        episode_delta = (
            ((run.get("episode_summary") or {}).get("residual_vs_official") or {})
            if isinstance(run.get("episode_summary"), dict)
            else {}
        )
        candidate_ids = _candidate_ids_for_run(run_dir)
        if not candidate_ids:
            candidate_ids = ["unknown_candidate"]
        records.append(
            {
                "analysis_json": str(path),
                "run_dir": str(run_dir),
                "run_name": str(run.get("run_name") or run_dir.name),
                "candidate_ids": candidate_ids,
                "candidate_key": "+".join(candidate_ids),
                "decision": str(run.get("decision")),
                "pass_no_degrade": bool(guard.get("pass_no_degrade")),
                "score_delta": _float(guard.get("mean_residual_delta_vs_official")),
                "official_score": _float(guard.get("official_score")),
                "residual_score": _float(guard.get("mean_residual_score")),
                "safe_exec_rate": _float(residual.get("executed_in_safe_set_rate")),
                "changed_rate": _float(residual.get("executed_changed_vs_official_rate")),
                "safe_nonofficial_rate": _float(residual.get("executed_safe_nonofficial_rate")),
                "waypoint_changed_rate": _float(residual.get("executed_waypoint_changed_rate")),
                "heading_changed_rate": _float(residual.get("executed_heading_changed_rate")),
                "quality_delta": _float(episode_delta.get("quality_delta")),
                "explored_delta": _float(episode_delta.get("explored_rate_delta")),
                "success_delta": _float(episode_delta.get("success_rate_delta")),
                "overlap_delta": _float(episode_delta.get("overlap_ratio_delta")),
                "travel_delta": _float(episode_delta.get("travel_dist_delta")),
                "descriptor_delta_l1": _float(episode_delta.get("descriptor_l1_delta_vs_official")),
                "landing_l1_delta": _float(episode_delta.get("landing_l1_delta")),
            }
        )
    return records


def _group_records(records: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record["candidate_key"])].append(record)

    reports: list[dict[str, Any]] = []
    selected: list[str] = []
    for candidate_key, rows in sorted(grouped.items()):
        support = len({str(row["run_name"]) for row in rows})
        score_deltas = [_float(row["score_delta"]) for row in rows]
        safe_rates = [_float(row["safe_exec_rate"]) for row in rows]
        changed_rates = [_float(row["changed_rate"]) for row in rows]
        quality_deltas = [_float(row["quality_delta"]) for row in rows]
        explored_deltas = [_float(row["explored_delta"]) for row in rows]
        success_deltas = [_float(row["success_delta"]) for row in rows]
        pass_support = support >= int(args.min_support)
        pass_no_degrade = all(bool(row["pass_no_degrade"]) for row in rows)
        pass_score = all(delta >= float(args.min_score_delta) for delta in score_deltas)
        pass_safe = all(rate >= float(args.min_safe_exec_rate) for rate in safe_rates)
        pass_changed = all(rate >= float(args.min_changed_rate) for rate in changed_rates)
        pass_quality = all(delta >= float(args.min_quality_delta) for delta in quality_deltas)
        pass_explored = all(delta >= float(args.min_explored_delta) for delta in explored_deltas)
        pass_success = all(delta >= float(args.min_success_delta) for delta in success_deltas)
        pass_filter = all(
            [
                pass_support,
                pass_no_degrade,
                pass_score,
                pass_safe,
                pass_changed,
                pass_quality,
                pass_explored,
                pass_success,
            ]
        )
        if pass_filter:
            selected.append(candidate_key)
        reports.append(
            {
                "candidate_key": candidate_key,
                "support": support,
                "pass_filter": pass_filter,
                "pass_support": pass_support,
                "pass_no_degrade": pass_no_degrade,
                "pass_score": pass_score,
                "pass_safe": pass_safe,
                "pass_changed": pass_changed,
                "pass_quality": pass_quality,
                "pass_explored": pass_explored,
                "pass_success": pass_success,
                "min_score_delta": _min(score_deltas),
                "mean_score_delta": _mean(score_deltas),
                "min_safe_exec_rate": _min(safe_rates),
                "min_changed_rate": _min(changed_rates),
                "mean_changed_rate": _mean(changed_rates),
                "min_quality_delta": _min(quality_deltas),
                "mean_quality_delta": _mean(quality_deltas),
                "min_explored_delta": _min(explored_deltas),
                "mean_explored_delta": _mean(explored_deltas),
                "mean_overlap_delta": _mean([_float(row["overlap_delta"]) for row in rows]),
                "mean_travel_delta": _mean([_float(row["travel_delta"]) for row in rows]),
                "mean_descriptor_delta_l1": _mean([_float(row["descriptor_delta_l1"]) for row in rows]),
                "rows": rows,
            }
        )
    return {
        "candidate_reports": reports,
        "selected_candidate_keys": selected,
        "selected_count": len(selected),
    }


def build_filter(args: argparse.Namespace) -> dict[str, Any]:
    paths = [_resolve(path) for path in args.analysis_json]
    missing = [str(path) for path in paths if not path.exists()]
    records: list[dict[str, Any]] = []
    for path in paths:
        if path.exists():
            records.extend(_run_records_from_analysis(path))
    grouped = _group_records(records, args)
    selected_count = int(grouped["selected_count"])
    return {
        "schema": SCHEMA,
        "analysis_jsons": [str(path) for path in paths if path.exists()],
        "missing_analysis_jsons": missing,
        "thresholds": {
            "min_support": int(args.min_support),
            "min_score_delta": float(args.min_score_delta),
            "min_safe_exec_rate": float(args.min_safe_exec_rate),
            "min_changed_rate": float(args.min_changed_rate),
            "min_quality_delta": float(args.min_quality_delta),
            "min_explored_delta": float(args.min_explored_delta),
            "min_success_delta": float(args.min_success_delta),
        },
        "run_record_count": len(records),
        **grouped,
        "a9_repair_filter_passed": bool(selected_count > 0),
        "ready_for_a9_residual_p0_runner": bool(selected_count > 0),
        "official_scaleup_allowed": False,
        "decision": "a9_repair_candidate_filter_passed"
        if selected_count > 0
        else "no_a9_repair_candidate_passed_filter",
        "boundary": (
            "This is an A9 residual-policy repair filter from same-seed smoke outputs. "
            "It is not the official MARVEL alignment gate and does not authorize "
            "b80/b120/b160, paper-scale seeds, or official success claims."
        ),
    }


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# MARVEL A9 P0 Repair Filter",
        "",
        f"Decision: `{report['decision']}`",
        f"Selected count: `{report['selected_count']}`",
        f"Ready for A9 residual P0 runner: `{report['ready_for_a9_residual_p0_runner']}`",
        f"Official scale-up allowed: `{report['official_scaleup_allowed']}`",
        "",
        "## Thresholds",
        "",
        "```text",
    ]
    for key, value in report["thresholds"].items():
        lines.append(f"{key} = {value}")
    lines.extend(
        [
            "```",
            "",
            "## Candidate Summary",
            "",
            "| Candidate | Support | Pass | Min score delta | Min safe exec | Min changed | Min quality delta | Min explored delta |",
            "|---|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for item in report["candidate_reports"]:
        lines.append(
            "| {candidate} | {support} | {passed} | {score} | {safe} | {changed} | {quality} | {explored} |".format(
                candidate=item["candidate_key"],
                support=item["support"],
                passed=item["pass_filter"],
                score=_fmt(item["min_score_delta"]),
                safe=_fmt(item["min_safe_exec_rate"]),
                changed=_fmt(item["min_changed_rate"]),
                quality=_fmt(item["min_quality_delta"]),
                explored=_fmt(item["min_explored_delta"]),
            )
        )
    lines.extend(["", "## Boundary", "", report["boundary"], ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-json", nargs="+", default=DEFAULT_ANALYSIS_JSONS)
    parser.add_argument("--output-dir", default="paper_notes/abc_exec_20260626_a9_p0_repair_filter")
    parser.add_argument("--min-support", type=int, default=3)
    parser.add_argument("--min-score-delta", type=float, default=0.0)
    parser.add_argument("--min-safe-exec-rate", type=float, default=0.99)
    parser.add_argument("--min-changed-rate", type=float, default=0.25)
    parser.add_argument("--min-quality-delta", type=float, default=0.0)
    parser.add_argument("--min-explored-delta", type=float, default=0.0)
    parser.add_argument("--min-success-delta", type=float, default=0.0)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    report = build_filter(args)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "marvel_a9_p0_repair_filter.json", report)
    _write_markdown(output_dir / "marvel_a9_p0_repair_filter.md", report)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "decision": report["decision"],
                "selected_count": report["selected_count"],
                "ready_for_a9_residual_p0_runner": report["ready_for_a9_residual_p0_runner"],
                "official_scaleup_allowed": False,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
