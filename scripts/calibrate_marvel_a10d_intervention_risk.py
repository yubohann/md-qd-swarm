"""Calibrate A10d single-step intervention risk scores.

This script consumes A10d labels and evaluates whether simple state/action
features can predict no-degrade failures under leave-map-out validation.  It is
diagnostic only; passing calibration would be required before any online guard.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any

from mdqd.io import write_json


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_a10d_intervention_risk_calibration_v1"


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
    return float(mean(values)) if values else 0.0


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                item = json.loads(line)
                if isinstance(item, dict):
                    rows.append(item)
    return rows


def _load_label_rows(label_path: Path) -> list[dict[str, Any]]:
    data = json.loads(label_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for report in data.get("candidate_reports", []):
        if isinstance(report, dict):
            for row in report.get("paired_deltas", []):
                if isinstance(row, dict):
                    rows.append(dict(row))
    return rows


def _call_rank_from_policy(policy: str) -> tuple[int | None, int | None]:
    # Expected policy label: call_3_rank_2
    parts = str(policy).split("_")
    call = None
    rank = None
    for i, part in enumerate(parts):
        if part == "call" and i + 1 < len(parts):
            try:
                call = int(parts[i + 1])
            except ValueError:
                pass
        if part == "rank" and i + 1 < len(parts):
            try:
                rank = int(parts[i + 1])
            except ValueError:
                pass
    return call, rank


def _build_rows(label_path: Path, transition_path: Path) -> list[dict[str, Any]]:
    labels = _load_label_rows(label_path)
    interventions = [row for row in _read_jsonl(transition_path) if row.get("intervened")]
    by_key: dict[tuple[int, int, int, int], dict[str, Any]] = {}
    for row in interventions:
        key = (
            int(row.get("map_index")),
            int(row.get("seed")),
            int(row.get("target_call_index")),
            int(row.get("requested_rank")),
        )
        by_key[key] = row

    out: list[dict[str, Any]] = []
    for label in labels:
        call, rank = _call_rank_from_policy(str(label.get("policy")))
        if call is None or rank is None:
            continue
        key = (int(label.get("map_index")), int(label.get("seed")), int(call), int(rank))
        trans = by_key.get(key)
        if not trans:
            continue
        safe_size = _float(trans.get("safe_set_size"))
        rel_logp = _float(trans.get("executed_rel_logp_vs_official"))
        official_gap = _float(trans.get("official_gap"))
        executed_rank = _float(trans.get("executed_rank_zero_indexed"))
        requested_rank = _float(trans.get("requested_rank"))
        call_index = _float(trans.get("call_index"))
        planning_step = _float(trans.get("planning_step"))
        agent_order = _float(trans.get("agent_order"))
        row = {
            **label,
            "source_dir": str(label_path.parent),
            "target_call_index": int(call),
            "requested_rank": int(rank),
            "executed_rank_zero_indexed": int(executed_rank),
            "safe_set_size": safe_size,
            "official_gap": official_gap,
            "executed_rel_logp_vs_official": rel_logp,
            "planning_step": planning_step,
            "agent_order": agent_order,
            "changed_vs_official": bool(trans.get("changed_vs_official")),
            "scores": {
                "requested_rank": requested_rank,
                "executed_rank": executed_rank,
                "logp_deficit": -rel_logp,
                "official_gap": official_gap,
                "low_safe_set": -safe_size,
                "call_index": call_index,
                "agent_order": agent_order,
                "rank_x_logp_deficit": requested_rank * max(0.0, -rel_logp),
                "gap_x_logp_deficit": official_gap * max(0.0, -rel_logp),
                "early_call_logp_deficit": max(0.0, 8.0 - call_index) * max(0.0, -rel_logp),
                "mid_call_logp_deficit": max(0.0, 16.0 - abs(call_index - 12.0)) * max(0.0, -rel_logp),
            },
        }
        out.append(row)
    return out


def _metrics(rows: list[dict[str, Any]], score_key: str, threshold: float) -> dict[str, float]:
    tp = fp = tn = fn = 0
    for row in rows:
        pred = _float((row.get("scores") or {}).get(score_key)) >= threshold
        label = int(row.get("failure_label", 0)) == 1
        if pred and label:
            tp += 1
        elif pred and not label:
            fp += 1
        elif not pred and label:
            fn += 1
        else:
            tn += 1
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    fallback_rate = (tp + fp) / max(1, len(rows))
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
        "precision": float(precision),
        "recall": float(recall),
        "fallback_rate": float(fallback_rate),
        "f1": float(f1),
    }


def _thresholds(rows: list[dict[str, Any]], score_key: str) -> list[float]:
    values = sorted({_float((row.get("scores") or {}).get(score_key)) for row in rows})
    if not values:
        return [0.0]
    mids = [values[0] - 1e-9]
    for a, b in zip(values, values[1:]):
        mids.append((a + b) / 2.0)
    mids.append(values[-1] + 1e-9)
    return mids


def _select_threshold(rows: list[dict[str, Any]], score_key: str, max_fallback_rate: float) -> tuple[float, dict[str, float]]:
    best_threshold = 0.0
    best_metrics: dict[str, float] = {}
    best_tuple = (-1.0, -1.0, -1.0)
    for threshold in _thresholds(rows, score_key):
        metrics = _metrics(rows, score_key, threshold)
        if metrics["fallback_rate"] > max_fallback_rate:
            continue
        key = (metrics["recall"], metrics["precision"], metrics["f1"])
        if key > best_tuple:
            best_tuple = key
            best_threshold = float(threshold)
            best_metrics = metrics
    if not best_metrics:
        # Fall back to best F1 if the fallback-rate constraint leaves no option.
        for threshold in _thresholds(rows, score_key):
            metrics = _metrics(rows, score_key, threshold)
            key = (metrics["f1"], metrics["recall"], metrics["precision"])
            if key > best_tuple:
                best_tuple = key
                best_threshold = float(threshold)
                best_metrics = metrics
    return best_threshold, best_metrics


def _leave_map_out(rows: list[dict[str, Any]], score_key: str, max_fallback_rate: float) -> dict[str, Any]:
    folds = []
    for map_index in sorted({int(row.get("map_index")) for row in rows}):
        train = [row for row in rows if int(row.get("map_index")) != map_index]
        test = [row for row in rows if int(row.get("map_index")) == map_index]
        threshold, train_metrics = _select_threshold(train, score_key, max_fallback_rate)
        test_metrics = _metrics(test, score_key, threshold)
        folds.append(
            {
                "map_index": int(map_index),
                "threshold": float(threshold),
                "train_failure_count": int(sum(int(row.get("failure_label", 0)) for row in train)),
                "test_failure_count": int(sum(int(row.get("failure_label", 0)) for row in test)),
                "train": train_metrics,
                "test": test_metrics,
            }
        )
    positive_folds = [fold for fold in folds if int(fold["test_failure_count"]) > 0]
    return {
        "folds": folds,
        "mean_precision": _mean([_float(fold["test"].get("precision")) for fold in folds]),
        "mean_recall": _mean([_float(fold["test"].get("recall")) for fold in folds]),
        "mean_fallback_rate": _mean([_float(fold["test"].get("fallback_rate")) for fold in folds]),
        "positive_min_precision": min([_float(fold["test"].get("precision")) for fold in positive_folds], default=0.0),
        "positive_min_recall": min([_float(fold["test"].get("recall")) for fold in positive_folds], default=0.0),
        "zero_failure_max_fallback_rate": max(
            [_float(fold["test"].get("fallback_rate")) for fold in folds if int(fold["test_failure_count"]) == 0],
            default=0.0,
        ),
    }


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# MARVEL A10d Intervention-Risk Calibration",
        "",
        f"Schema: `{payload.get('schema')}`",
        f"OK: `{payload.get('ok')}`",
        f"Decision: `{payload.get('decision')}`",
        f"Rows: `{payload.get('row_count')}`",
        f"Failures: `{payload.get('failure_count')}`",
        f"Positive maps: `{payload.get('positive_map_count')}`",
        f"Candidate scores: `{payload.get('candidate_scores')}`",
        f"Qualified scores: `{payload.get('qualified_scores')}`",
        f"Official scale-up allowed: `{payload.get('official_scaleup_allowed')}`",
        f"Online gate authorized: `{payload.get('online_gate_authorized')}`",
        "",
        "## Score Summary",
        "",
        "| Score | Positive min precision | Positive min recall | Zero-failure max fallback | Mean fallback | Qualified |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for score, row in (payload.get("score_reports") or {}).items():
        lines.append(
            "| {score} | {p:.3f} | {r:.3f} | {zf:.3f} | {mf:.3f} | {q} |".format(
                score=score,
                p=_float(row.get("positive_min_precision")),
                r=_float(row.get("positive_min_recall")),
                zf=_float(row.get("zero_failure_max_fallback_rate")),
                mf=_float(row.get("mean_fallback_rate")),
                q=str(bool(row.get("qualified"))),
            )
        )
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "This is leave-map-out calibration of simple A10d intervention features. It never authorizes an online guard by itself; a separate guarded held-out runner is mandatory.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        nargs="+",
        default="paper_notes/abc_exec_20260626_a10d_single_step_highrisk_m4_calls0_7_r2_5_cuda",
    )
    parser.add_argument(
        "--output-dir",
        default="paper_notes/abc_exec_20260626_a10d_intervention_risk_calibration_highrisk_m4",
    )
    parser.add_argument("--max-fallback-rate", type=float, default=0.25)
    parser.add_argument("--min-precision", type=float, default=0.50)
    parser.add_argument("--min-positive-recall", type=float, default=0.80)
    parser.add_argument("--min-positive-maps", type=int, default=2)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    raw_input_dirs = args.input_dir if isinstance(args.input_dir, list) else [args.input_dir]
    input_dirs = [_resolve(item) for item in raw_input_dirs]
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for input_dir in input_dirs:
        label_path = input_dir / "marvel_a10d_single_step_intervention_labels.json"
        transition_path = input_dir / "marvel_a10d_single_step_intervention_transitions.jsonl"
        rows.extend(_build_rows(label_path, transition_path))
    score_keys = sorted(set().union(*[(row.get("scores") or {}).keys() for row in rows])) if rows else []
    reports: dict[str, Any] = {}
    for score_key in score_keys:
        report = _leave_map_out(rows, score_key, float(args.max_fallback_rate))
        qualified = (
            _float(report.get("positive_min_precision")) >= float(args.min_precision)
            and _float(report.get("positive_min_recall")) >= float(args.min_positive_recall)
            and _float(report.get("zero_failure_max_fallback_rate")) <= float(args.max_fallback_rate)
        )
        report["qualified"] = bool(qualified)
        reports[score_key] = report

    positive_map_count = len({int(row.get("map_index")) for row in rows if int(row.get("failure_label", 0)) == 1})
    qualified_scores = [
        key
        for key, report in reports.items()
        if report.get("qualified") and positive_map_count >= int(args.min_positive_maps)
    ]
    candidate_scores = [key for key, report in reports.items() if report.get("qualified")]
    if qualified_scores:
        decision = "a10d_intervention_risk_candidate_requires_guarded_holdout"
    elif candidate_scores:
        decision = "a10d_intervention_risk_underpowered_candidate_not_deployable"
    else:
        decision = "a10d_intervention_risk_not_deployable"
    payload = {
        "schema": SCHEMA,
        "ok": True,
        "input_dirs": [str(item) for item in input_dirs],
        "input_dir": str(input_dirs[0]) if input_dirs else "",
        "output_dir": str(output_dir),
        "row_count": len(rows),
        "map_count": len({int(row.get("map_index")) for row in rows}),
        "failure_count": int(sum(int(row.get("failure_label", 0)) for row in rows)),
        "positive_map_count": int(positive_map_count),
        "score_reports": reports,
        "candidate_scores": candidate_scores,
        "qualified_scores": qualified_scores,
        "decision": decision,
        "official_scaleup_allowed": False,
        "online_gate_authorized": False,
        "requirements": {
            "min_precision": float(args.min_precision),
            "min_positive_recall": float(args.min_positive_recall),
            "max_fallback_rate": float(args.max_fallback_rate),
            "min_positive_maps": int(args.min_positive_maps),
        },
        "boundary": "A10d calibration is diagnostic. Online use still requires a separate guarded held-out runner; this script never authorizes an online guard.",
    }
    write_json(output_dir / "marvel_a10d_intervention_risk_calibration.json", payload)
    _write_markdown(output_dir / "marvel_a10d_intervention_risk_calibration.md", payload)
    print(json.dumps({
        "ok": True,
        "decision": payload["decision"],
        "row_count": payload["row_count"],
        "failure_count": payload["failure_count"],
        "qualified_scores": qualified_scores,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
