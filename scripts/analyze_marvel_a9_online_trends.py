"""Analyze A9 paired online trend traces from residual P0 runner reports.

This diagnostic reads the full ``marvel_a9_residual_p0_runner.json`` report,
not only the compact JSONL episode schema. The JSON report retains official
TestWorker histories such as ``explored_rate_history`` and
``overlap_ratio_history``. The output is evidence for future risk critics or
online instrumentation; it does not create a fallback policy and does not
authorize scale-up.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_a9_online_trend_analysis_v1"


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
    values = [float(v) for v in values if math.isfinite(float(v))]
    return float(mean(values)) if values else 0.0


def _corr(xs: list[float], ys: list[float]) -> float:
    pairs = [(x, y) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 3:
        return 0.0
    xs = [x for x, _ in pairs]
    ys = [y for _, y in pairs]
    mx = mean(xs)
    my = mean(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 0.0 or vy <= 0.0:
        return 0.0
    return float(sum((x - mx) * (y - my) for x, y in pairs) / math.sqrt(vx * vy))


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else {}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                if isinstance(item, dict):
                    rows.append(item)
    return rows


def _runner_label(path: Path) -> str:
    name = path.name
    return name[len("abc_exec_") :] if name.startswith("abc_exec_") else name


def _history(row: dict[str, Any], key: str) -> list[float]:
    metrics = row.get("metrics") or {}
    values = metrics.get(key)
    if not isinstance(values, list):
        return []
    return [_float(v, math.nan) for v in values]


def _by_key(rows: list[dict[str, Any]]) -> dict[tuple[int, int], dict[str, Any]]:
    out: dict[tuple[int, int], dict[str, Any]] = {}
    for row in rows:
        out[(int(row.get("map_index", -1)), int(row.get("seed", -1)))] = row
    return out


def _transition_action(row: dict[str, Any], index: Any) -> dict[str, Any]:
    actions = ((row.get("action_semantics_contract") or {}).get("actions") or [])
    try:
        idx = int(index)
    except (TypeError, ValueError):
        return {}
    if 0 <= idx < len(actions):
        item = actions[idx]
        return item if isinstance(item, dict) else {}
    return {}


def _transition_feature(action: dict[str, Any], index: int) -> float:
    prefix = action.get("neighbor_node_features_prefix") or []
    if index < len(prefix):
        return _float(prefix[index], math.nan)
    return math.nan


def _official_gap(row: dict[str, Any]) -> float:
    logp = ((row.get("logit_contract") or {}).get("official_logp_prefix") or [])
    valid = ((row.get("action_contract") or {}).get("valid_action_mask") or [])
    values = sorted(
        [_float(x) for x, ok in zip(logp, valid) if bool(ok) and _float(x) > -1.0e7],
        reverse=True,
    )
    return values[0] - values[1] if len(values) > 1 else 0.0


def _transition_rows_by_map(runner_dir: Path) -> dict[tuple[str, int, int], list[dict[str, Any]]]:
    rows = _read_jsonl(runner_dir / "marvel_a9_residual_p0_runner_transitions.jsonl")
    grouped: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    for row in rows:
        cid = str(row.get("candidate_id", ""))
        key = (cid, int(row.get("map_index", -1)), int(row.get("seed", -1)))
        grouped.setdefault(key, []).append(row)
    return grouped


def _transition_summary(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {
            "transition_count": 0.0,
            "changed_rate": 0.0,
            "early_changed_rate": 0.0,
            "late_changed_rate": 0.0,
            "waypoint_changed_rate": 0.0,
            "heading_only_rate": 0.0,
            "frontier_delta_mean": 0.0,
            "official_gap_mean": 0.0,
            "residual_entropy_mean": 0.0,
            "candidate_entropy_mean": 0.0,
        }
    by_step: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        step = int(row.get("step_index", int(row.get("call_index", 0)) // 4))
        by_step.setdefault(step, []).append(row)

    per_transition: list[dict[str, float]] = []
    for row in rows:
        action_contract = row.get("action_contract") or {}
        official_index = action_contract.get("official_action_index")
        executed_index = action_contract.get("executed_action_index")
        candidate_index = action_contract.get("candidate_action_index")
        official_action = _transition_action(row, official_index)
        executed_action = _transition_action(row, executed_index)
        candidate_action = _transition_action(row, candidate_index)
        changed = int(executed_index != official_index)
        waypoint_changed = int(
            changed
            and executed_action.get("waypoint_slot") != official_action.get("waypoint_slot")
        )
        heading_only = int(
            changed
            and executed_action.get("waypoint_slot") == official_action.get("waypoint_slot")
            and executed_action.get("heading_candidate_rank") != official_action.get("heading_candidate_rank")
        )
        candidate_same_slot = int(
            changed
            and executed_action.get("waypoint_slot") == candidate_action.get("waypoint_slot")
        )
        frontier_delta = _transition_feature(executed_action, 2) - _transition_feature(official_action, 2)
        per_transition.append(
            {
                "changed": float(changed),
                "waypoint_changed": float(waypoint_changed),
                "heading_only": float(heading_only),
                "candidate_same_slot": float(candidate_same_slot),
                "frontier_delta": frontier_delta,
                "official_gap": _official_gap(row),
                "residual_entropy": _float((row.get("logit_contract") or {}).get("residual_entropy"), math.nan),
                "candidate_entropy": _float((row.get("logit_contract") or {}).get("candidate_entropy"), math.nan),
                "step": float(row.get("step_index", int(row.get("call_index", 0)) // 4)),
            }
        )
    max_step = max((int(row["step"]) for row in per_transition), default=0)
    early = [row for row in per_transition if int(row["step"]) <= max(0, max_step // 3)]
    late = [row for row in per_transition if int(row["step"]) >= max(0, (2 * max_step) // 3)]
    return {
        "transition_count": float(len(rows)),
        "changed_rate": _mean([row["changed"] for row in per_transition]),
        "early_changed_rate": _mean([row["changed"] for row in early]),
        "late_changed_rate": _mean([row["changed"] for row in late]),
        "waypoint_changed_rate": _mean([row["waypoint_changed"] for row in per_transition]),
        "heading_only_rate": _mean([row["heading_only"] for row in per_transition]),
        "candidate_same_slot_rate": _mean([row["candidate_same_slot"] for row in per_transition]),
        "frontier_delta_mean": _mean([row["frontier_delta"] for row in per_transition]),
        "official_gap_mean": _mean([row["official_gap"] for row in per_transition]),
        "residual_entropy_mean": _mean([row["residual_entropy"] for row in per_transition]),
        "candidate_entropy_mean": _mean([row["candidate_entropy"] for row in per_transition]),
    }


def _slope(values: list[float], start: int, end: int) -> float:
    if not values:
        return 0.0
    start = max(0, min(start, len(values) - 1))
    end = max(0, min(end, len(values) - 1))
    if end <= start:
        return 0.0
    return float(values[end] - values[start]) / float(end - start)


def _history_summary(
    *,
    official: dict[str, Any],
    residual: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    off_exp = _history(official, "explored_rate_history")
    res_exp = _history(residual, "explored_rate_history")
    off_ov = _history(official, "overlap_ratio_history")
    res_ov = _history(residual, "overlap_ratio_history")
    n = min(len(off_exp), len(res_exp), len(off_ov), len(res_ov))
    if n <= 0:
        return {"history_available": False}
    off_exp = off_exp[:n]
    res_exp = res_exp[:n]
    off_ov = off_ov[:n]
    res_ov = res_ov[:n]
    exp_delta = [r - o for r, o in zip(res_exp, off_exp)]
    ov_delta = [r - o for r, o in zip(res_ov, off_ov)]
    worst_step, worst_exp_delta = min(enumerate(exp_delta), key=lambda item: item[1])
    worst_overlap_step, worst_overlap_delta = max(enumerate(ov_delta), key=lambda item: item[1])
    regression_steps = [
        i
        for i, (de, do) in enumerate(zip(exp_delta, ov_delta))
        if de < float(args.step_explored_regression) or do > float(args.step_overlap_regression)
    ]
    first_regression_step = regression_steps[0] if regression_steps else None
    third = max(1, (n - 1) // 3)
    return {
        "history_available": True,
        "history_len": n,
        "final_explored_delta": exp_delta[-1],
        "final_overlap_delta": ov_delta[-1],
        "worst_explored_delta": worst_exp_delta,
        "worst_explored_step": int(worst_step),
        "worst_overlap_delta": worst_overlap_delta,
        "worst_overlap_step": int(worst_overlap_step),
        "first_step_regression": first_regression_step,
        "early_explored_delta_mean": _mean(exp_delta[: third + 1]),
        "mid_explored_delta_mean": _mean(exp_delta[third : 2 * third + 1]),
        "late_explored_delta_mean": _mean(exp_delta[2 * third :]),
        "early_overlap_delta_mean": _mean(ov_delta[: third + 1]),
        "mid_overlap_delta_mean": _mean(ov_delta[third : 2 * third + 1]),
        "late_overlap_delta_mean": _mean(ov_delta[2 * third :]),
        "residual_early_progress_slope": _slope(res_exp, 0, third),
        "official_early_progress_slope": _slope(off_exp, 0, third),
        "residual_late_progress_slope": _slope(res_exp, 2 * third, n - 1),
        "official_late_progress_slope": _slope(off_exp, 2 * third, n - 1),
        "residual_early_overlap_slope": _slope(res_ov, 0, third),
        "official_early_overlap_slope": _slope(off_ov, 0, third),
        "residual_late_overlap_slope": _slope(res_ov, 2 * third, n - 1),
        "official_late_overlap_slope": _slope(off_ov, 2 * third, n - 1),
    }


def analyze_runner(runner_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    runner_dir = _resolve(runner_dir)
    report = _read_json(runner_dir / "marvel_a9_residual_p0_runner.json")
    transitions = _transition_rows_by_map(runner_dir)
    per_map: list[dict[str, Any]] = []
    for candidate_report in report.get("candidate_reports", []):
        if not isinstance(candidate_report, dict):
            continue
        cid = str(candidate_report.get("candidate_id", ""))
        policy_rows = candidate_report.get("policy_rows") or {}
        official_by_key = _by_key(policy_rows.get("official_checkpoint") or [])
        residual_by_key = _by_key(policy_rows.get("descriptor_residual_policy") or [])
        for key in sorted(set(official_by_key) & set(residual_by_key)):
            official = official_by_key[key]
            residual = residual_by_key[key]
            hist = _history_summary(official=official, residual=residual, args=args)
            transition = _transition_summary(transitions.get((cid, key[0], key[1]), []))
            failure = int(
                _float(hist.get("final_explored_delta"), 0.0) < float(args.failure_explored_delta)
                or _float(hist.get("final_overlap_delta"), 0.0) > float(args.failure_overlap_delta)
            )
            per_map.append(
                {
                    "run_label": _runner_label(runner_dir),
                    "runner_dir": str(runner_dir),
                    "candidate_id": cid,
                    "map_index": int(key[0]),
                    "seed": int(key[1]),
                    "map_file": residual.get("map_file"),
                    "failure_label": failure,
                    **hist,
                    **transition,
                }
            )
    feature_keys = [
        "worst_explored_delta",
        "worst_overlap_delta",
        "early_explored_delta_mean",
        "late_explored_delta_mean",
        "early_overlap_delta_mean",
        "late_overlap_delta_mean",
        "residual_early_progress_slope",
        "residual_late_progress_slope",
        "residual_early_overlap_slope",
        "residual_late_overlap_slope",
        "changed_rate",
        "early_changed_rate",
        "late_changed_rate",
        "waypoint_changed_rate",
        "heading_only_rate",
        "frontier_delta_mean",
        "official_gap_mean",
        "residual_entropy_mean",
    ]
    correlations = {
        key: _corr([_float(row.get(key), math.nan) for row in per_map], [_float(row.get("final_explored_delta"), math.nan) for row in per_map])
        for key in feature_keys
    }
    return {
        "runner_dir": str(runner_dir),
        "run_label": _runner_label(runner_dir),
        "per_map": per_map,
        "correlations_with_final_explored_delta": correlations,
    }


def _feature_mean_gaps(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    feature_keys = [
        "first_step_regression",
        "worst_explored_step",
        "worst_overlap_step",
        "early_explored_delta_mean",
        "late_explored_delta_mean",
        "early_overlap_delta_mean",
        "late_overlap_delta_mean",
        "residual_early_progress_slope",
        "residual_late_progress_slope",
        "residual_early_overlap_slope",
        "residual_late_overlap_slope",
        "changed_rate",
        "early_changed_rate",
        "late_changed_rate",
        "waypoint_changed_rate",
        "heading_only_rate",
        "frontier_delta_mean",
        "official_gap_mean",
        "residual_entropy_mean",
    ]
    failures = [row for row in rows if int(row.get("failure_label", 0)) == 1]
    nonfailures = [row for row in rows if int(row.get("failure_label", 0)) == 0]
    gaps = []
    for key in feature_keys:
        fail_mean = _mean([_float(row.get(key), math.nan) for row in failures])
        ok_mean = _mean([_float(row.get(key), math.nan) for row in nonfailures])
        gaps.append(
            {
                "feature": key,
                "failure_mean": fail_mean,
                "nonfailure_mean": ok_mean,
                "gap_failure_minus_nonfailure": fail_mean - ok_mean,
            }
        )
    return sorted(gaps, key=lambda item: abs(item["gap_failure_minus_nonfailure"]), reverse=True)


def _decision(rows: list[dict[str, Any]]) -> dict[str, Any]:
    failures = [row for row in rows if int(row.get("failure_label", 0)) == 1]
    early_detected = [
        row
        for row in failures
        if row.get("first_step_regression") is not None
        and int(row.get("first_step_regression")) <= max(1, int(row.get("history_len", 1)) // 2)
    ]
    if not failures:
        return {
            "decision": "online_trend_no_failures_in_inputs",
            "qualified_for_gate": False,
            "reason": "No failure rows were present; this cannot calibrate a risk gate.",
        }
    if len(early_detected) == len(failures):
        return {
            "decision": "online_trend_promising_but_not_a_gate",
            "qualified_for_gate": False,
            "reason": "Paired trend regressions appear before episode end, but they require official-vs-residual paired histories and are not available in a single online rollout yet.",
        }
    return {
        "decision": "online_trend_not_sufficient_as_gate",
        "qualified_for_gate": False,
        "reason": "At least one failure was not detected early by the current paired trend thresholds.",
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = payload.get("per_map", [])
    failures = [row for row in rows if int(row.get("failure_label", 0)) == 1]
    lines = [
        "# MARVEL A9 Online Trend Analysis",
        "",
        f"Schema: `{payload.get('schema')}`",
        f"Rows: `{len(rows)}`",
        f"Failures: `{len(failures)}`",
        f"Decision: `{(payload.get('decision') or {}).get('decision')}`",
        f"Qualified for gate: `{(payload.get('decision') or {}).get('qualified_for_gate')}`",
        "",
        "## Boundary",
        "",
        "This is a paired offline diagnostic. It does not implement a fallback, does not authorize b80/b120/b160, and does not support official MARVEL success claims.",
        "",
        "## Failure Rows",
        "",
        "| Run | Map | File | Final explored delta | Final overlap delta | First regression step | Worst explored step | Changed | Early changed | Late changed |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in failures:
        first_step = row.get("first_step_regression")
        lines.append(
            "| {run} | {map_index} | `{file}` | {exp:+.4f} | {ov:+.4f} | {first} | {worst} | {changed:.3f} | {early:.3f} | {late:.3f} |".format(
                run=row.get("run_label"),
                map_index=row.get("map_index"),
                file=row.get("map_file"),
                exp=_float(row.get("final_explored_delta")),
                ov=_float(row.get("final_overlap_delta")),
                first="" if first_step is None else int(first_step),
                worst=int(row.get("worst_explored_step", -1)),
                changed=_float(row.get("changed_rate")),
                early=_float(row.get("early_changed_rate")),
                late=_float(row.get("late_changed_rate")),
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
    for row in payload.get("feature_mean_gaps", [])[:12]:
        lines.append(
            "| `{feature}` | {fail:.4f} | {ok:.4f} | {gap:+.4f} |".format(
                feature=row.get("feature"),
                fail=_float(row.get("failure_mean")),
                ok=_float(row.get("nonfailure_mean")),
                gap=_float(row.get("gap_failure_minus_nonfailure")),
            )
        )
    lines.extend(
        [
            "",
            "## Next Action",
            "",
            (payload.get("decision") or {}).get("reason", ""),
            "",
            "Use this evidence to design logged online features or a learned risk critic. Do not convert these paired thresholds into a deployed gate.",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner-dir", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--failure-explored-delta", type=float, default=-0.05)
    parser.add_argument("--failure-overlap-delta", type=float, default=0.05)
    parser.add_argument("--step-explored-regression", type=float, default=-0.02)
    parser.add_argument("--step-overlap-regression", type=float, default=0.04)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = [analyze_runner(_resolve(path), args) for path in args.runner_dir]
    per_map = [row for run in runs for row in run.get("per_map", [])]
    payload = {
        "schema": SCHEMA,
        "runner_dirs": [str(_resolve(path)) for path in args.runner_dir],
        "thresholds": {
            "failure_explored_delta": float(args.failure_explored_delta),
            "failure_overlap_delta": float(args.failure_overlap_delta),
            "step_explored_regression": float(args.step_explored_regression),
            "step_overlap_regression": float(args.step_overlap_regression),
        },
        "runs": runs,
        "per_map": per_map,
        "feature_mean_gaps": _feature_mean_gaps(per_map),
        "decision": _decision(per_map),
    }
    (output_dir / "marvel_a9_online_trend_analysis.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_csv(output_dir / "marvel_a9_online_trend_rows.csv", per_map)
    _write_markdown(output_dir / "marvel_a9_online_trend_analysis.md", payload)
    print(json.dumps(payload["decision"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
