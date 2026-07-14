"""Build and audit a tiny A9 residual risk-label dataset.

This is a diagnostic bridge between the A9 residual P0 runner and any future
online fallback gate. It intentionally does not modify the runner or emit an
online gate unless the leave-one-run evidence is strong enough.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any

from scripts.analyze_marvel_a9_state_risk import analyze_runner


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_a9_risk_label_dataset_v1"

FEATURE_KEYS = [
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

LABEL_KEYS = [
    "failure_label",
    "soft_regression_score",
    "explored_regression_score",
    "overlap_regression_score",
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


def _run_label(path: Path) -> str:
    name = path.name
    if name.startswith("abc_exec_"):
        return name[len("abc_exec_") :]
    return name


def _build_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for runner_arg in args.runner_dir:
        runner_dir = _resolve(runner_arg)
        run = analyze_runner(runner_dir)
        label = _run_label(runner_dir)
        for item in run.get("per_map", []):
            explored_delta = _float(item.get("explored_delta"))
            overlap_delta = _float(item.get("overlap_delta"))
            explored_regression = max(0.0, float(args.failure_explored_delta) - explored_delta)
            overlap_regression = max(0.0, overlap_delta - float(args.failure_overlap_delta))
            row = {
                "run_label": label,
                "runner_dir": str(runner_dir),
                "map_index": int(item.get("map_index", -1)),
                "map_file": str(item.get("map_file", "")),
                "quality_delta": _float(item.get("quality_delta")),
                "explored_delta": explored_delta,
                "overlap_delta": overlap_delta,
                "travel_delta": _float(item.get("travel_delta")),
                "failure_label": int(
                    explored_delta < float(args.failure_explored_delta)
                    or overlap_delta > float(args.failure_overlap_delta)
                ),
                "soft_regression_score": explored_regression + overlap_regression,
                "explored_regression_score": explored_regression,
                "overlap_regression_score": overlap_regression,
            }
            for key in FEATURE_KEYS:
                row[key] = _float(item.get(key), math.nan)
            rows.append(row)
    return rows


def _safe_mean(values: list[float]) -> float:
    values = [value for value in values if math.isfinite(value)]
    return float(mean(values)) if values else 0.0


def _metrics(labels: list[int], preds: list[int]) -> dict[str, float]:
    tp = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 1)
    tn = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 0)
    fn = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 0)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fallback_rate = (tp + fp) / len(labels) if labels else 0.0
    return {
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fallback_rate": fallback_rate,
    }


def _thresholds(values: list[float]) -> list[float]:
    finite = sorted({value for value in values if math.isfinite(value)})
    if not finite:
        return []
    candidates = [finite[0] - 1.0e-9, finite[-1] + 1.0e-9]
    candidates.extend(finite)
    candidates.extend((a + b) * 0.5 for a, b in zip(finite, finite[1:]))
    return sorted(set(candidates))


def _predict(values: list[float], threshold: float, direction: str) -> list[int]:
    if direction == ">=":
        return [int(math.isfinite(value) and value >= threshold) for value in values]
    return [int(math.isfinite(value) and value <= threshold) for value in values]


def _choose_univariate_rule(
    train_rows: list[dict[str, Any]],
    feature: str,
    *,
    max_fallback_rate: float,
) -> dict[str, Any] | None:
    labels = [int(row["failure_label"]) for row in train_rows]
    values = [_float(row.get(feature), math.nan) for row in train_rows]
    if len(set(labels)) < 2:
        return None
    best: dict[str, Any] | None = None
    for direction in (">=", "<="):
        for threshold in _thresholds(values):
            preds = _predict(values, threshold, direction)
            metric = _metrics(labels, preds)
            if metric["fallback_rate"] > max_fallback_rate:
                continue
            score = (
                metric["recall"] * 100.0
                + metric["precision"] * 10.0
                + metric["f1"]
                - metric["fallback_rate"]
            )
            candidate = {
                "feature": feature,
                "direction": direction,
                "threshold": threshold,
                "score": score,
                "train_metrics": metric,
            }
            if best is None or candidate["score"] > best["score"]:
                best = candidate
    return best


def _apply_rule(rows: list[dict[str, Any]], rule: dict[str, Any]) -> dict[str, Any]:
    labels = [int(row["failure_label"]) for row in rows]
    values = [_float(row.get(str(rule["feature"])), math.nan) for row in rows]
    preds = _predict(values, float(rule["threshold"]), str(rule["direction"]))
    out = dict(rule)
    out["metrics"] = _metrics(labels, preds)
    out["predicted_maps"] = [
        {
            "run_label": row["run_label"],
            "map_index": row["map_index"],
            "map_file": row["map_file"],
            "failure_label": row["failure_label"],
            "prediction": pred,
            "feature_value": _float(row.get(str(rule["feature"])), math.nan),
            "explored_delta": row["explored_delta"],
            "overlap_delta": row["overlap_delta"],
        }
        for row, pred in zip(rows, preds)
        if pred or int(row["failure_label"])
    ]
    return out


def _leave_one_run(rows: list[dict[str, Any]], *, max_fallback_rate: float) -> list[dict[str, Any]]:
    run_labels = sorted({str(row["run_label"]) for row in rows})
    folds: list[dict[str, Any]] = []
    for heldout in run_labels:
        train = [row for row in rows if str(row["run_label"]) != heldout]
        test = [row for row in rows if str(row["run_label"]) == heldout]
        rules = [
            rule
            for feature in FEATURE_KEYS
            for rule in [_choose_univariate_rule(train, feature, max_fallback_rate=max_fallback_rate)]
            if rule is not None
        ]
        rules.sort(key=lambda item: item["score"], reverse=True)
        best = rules[0] if rules else None
        folds.append(
            {
                "heldout_run": heldout,
                "train_count": len(train),
                "test_count": len(test),
                "train_failures": sum(int(row["failure_label"]) for row in train),
                "test_failures": sum(int(row["failure_label"]) for row in test),
                "best_rule": best,
                "test_result": _apply_rule(test, best) if best else None,
                "top_rules": rules[:5],
            }
        )
    return folds


def _overall_feature_stats(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    failures = [row for row in rows if int(row["failure_label"]) == 1]
    nonfailures = [row for row in rows if int(row["failure_label"]) == 0]
    stats = []
    for feature in FEATURE_KEYS:
        fail_mean = _safe_mean([_float(row.get(feature), math.nan) for row in failures])
        ok_mean = _safe_mean([_float(row.get(feature), math.nan) for row in nonfailures])
        stats.append(
            {
                "feature": feature,
                "failure_mean": fail_mean,
                "nonfailure_mean": ok_mean,
                "mean_gap_failure_minus_nonfailure": fail_mean - ok_mean,
            }
        )
    return sorted(stats, key=lambda item: abs(item["mean_gap_failure_minus_nonfailure"]), reverse=True)


def _qualification(rows: list[dict[str, Any]], folds: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    total_failures = sum(int(row["failure_label"]) for row in rows)
    test_metrics = [
        ((fold.get("test_result") or {}).get("metrics") or {})
        for fold in folds
        if fold.get("test_result")
    ]
    all_folds_have_rule = len(test_metrics) == len(folds) and bool(folds)
    min_recall = min((_float(m.get("recall")) for m in test_metrics), default=0.0)
    min_precision = min((_float(m.get("precision")) for m in test_metrics), default=0.0)
    max_fallback = max((_float(m.get("fallback_rate")) for m in test_metrics), default=1.0)
    qualified = (
        len(rows) >= int(args.min_rows_for_gate)
        and total_failures >= int(args.min_failures_for_gate)
        and all_folds_have_rule
        and min_recall >= float(args.min_loro_recall)
        and min_precision >= float(args.min_loro_precision)
        and max_fallback <= float(args.max_loro_fallback_rate)
    )
    return {
        "qualified_for_online_gate": bool(qualified),
        "row_count": len(rows),
        "failure_count": total_failures,
        "all_folds_have_rule": all_folds_have_rule,
        "min_loro_recall": min_recall,
        "min_loro_precision": min_precision,
        "max_loro_fallback_rate": max_fallback,
        "required": {
            "min_rows_for_gate": int(args.min_rows_for_gate),
            "min_failures_for_gate": int(args.min_failures_for_gate),
            "min_loro_recall": float(args.min_loro_recall),
            "min_loro_precision": float(args.min_loro_precision),
            "max_loro_fallback_rate": float(args.max_loro_fallback_rate),
        },
        "decision": "risk_gate_calibration_passed" if qualified else "risk_gate_calibration_not_ready",
        "boundary": (
            "Even if this passes, the next step is an optional guarded m10 rerun. "
            "It does not authorize b80/b120/b160 or official MARVEL success claims."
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
        "map_file",
        "quality_delta",
        "explored_delta",
        "overlap_delta",
        "travel_delta",
    ] + LABEL_KEYS + FEATURE_KEYS
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    q = payload.get("qualification") or {}
    lines = [
        "# MARVEL A9 Risk-Label Dataset",
        "",
        f"Schema: `{payload.get('schema')}`",
        f"Rows: `{q.get('row_count')}`",
        f"Failures: `{q.get('failure_count')}`",
        f"Decision: `{q.get('decision')}`",
        f"Qualified for online gate: `{q.get('qualified_for_online_gate')}`",
        "",
        "## Boundary",
        "",
        str(q.get("boundary", "")),
        "",
        "## Label Definition",
        "",
        "```text",
        f"failure_label = explored_delta < {payload.get('failure_explored_delta')} or overlap_delta > {payload.get('failure_overlap_delta')}",
        "soft_regression_score = max(0, failure_explored_delta - explored_delta) + max(0, overlap_delta - failure_overlap_delta)",
        "```",
        "",
        "## Failure Rows",
        "",
    ]
    failures = [row for row in payload.get("rows", []) if int(row.get("failure_label", 0)) == 1]
    if not failures:
        lines.append("No labeled failures.")
    else:
        lines.extend(
            [
                "| Run | Map | File | Explored delta | Overlap delta | Changed | Gap | Cand exact | Frontier delta |",
                "|---|---:|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in failures:
            lines.append(
                "| {run} | {map_index} | `{map_file}` | {explored:+.4f} | {overlap:+.4f} | {changed:.3f} | {gap:.3f} | {cand:.3f} | {frontier:+.4f} |".format(
                    run=row.get("run_label"),
                    map_index=row.get("map_index"),
                    map_file=row.get("map_file"),
                    explored=_float(row.get("explored_delta")),
                    overlap=_float(row.get("overlap_delta")),
                    changed=_float(row.get("changed_rate")),
                    gap=_float(row.get("official_gap_mean")),
                    cand=_float(row.get("candidate_exact_rate")),
                    frontier=_float(row.get("frontier_delta_mean")),
                )
            )
    lines.extend(
        [
            "",
            "## Leave-One-Run Calibration",
            "",
            "| Heldout | Train fail | Test fail | Feature | Dir | Threshold | Test precision | Test recall | Test fallback |",
            "|---|---:|---:|---|---|---:|---:|---:|---:|",
        ]
    )
    for fold in payload.get("leave_one_run_folds", []):
        result = fold.get("test_result") or {}
        metric = result.get("metrics") or {}
        rule = fold.get("best_rule") or {}
        lines.append(
            "| {heldout} | {train_fail} | {test_fail} | `{feature}` | {direction} | {threshold:.6f} | {precision:.3f} | {recall:.3f} | {fallback:.3f} |".format(
                heldout=fold.get("heldout_run"),
                train_fail=fold.get("train_failures"),
                test_fail=fold.get("test_failures"),
                feature=rule.get("feature", "NONE"),
                direction=rule.get("direction", ""),
                threshold=_float(rule.get("threshold"), math.nan),
                precision=_float(metric.get("precision")),
                recall=_float(metric.get("recall")),
                fallback=_float(metric.get("fallback_rate")),
            )
        )
    lines.extend(
        [
            "",
            "## Feature Mean Gaps",
            "",
            "| Feature | Failure mean | Nonfailure mean | Gap |",
            "|---|---:|---:|---:|",
        ]
    )
    for item in payload.get("feature_stats", [])[:12]:
        lines.append(
            "| `{feature}` | {failure:.4f} | {nonfailure:.4f} | {gap:+.4f} |".format(
                feature=item.get("feature"),
                failure=_float(item.get("failure_mean")),
                nonfailure=_float(item.get("nonfailure_mean")),
                gap=_float(item.get("mean_gap_failure_minus_nonfailure")),
            )
        )
    lines.extend(
        [
            "",
            "## Next Action",
            "",
        ]
    )
    if q.get("qualified_for_online_gate"):
        lines.append("A tiny calibrated gate exists. Next action is a guarded same-seed/fresh m10 rerun only; keep official_scaleup_allowed=false.")
    else:
        lines.append("No robust calibrated gate yet. Stop threshold/fallback heuristics and instrument online progress/overlap trend or collect targeted rotating-map labels.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner-dir", nargs="+", required=True)
    parser.add_argument("--output-dir", default="paper_notes/abc_exec_20260626_a9_risk_label_dataset")
    parser.add_argument("--failure-explored-delta", type=float, default=-0.05)
    parser.add_argument("--failure-overlap-delta", type=float, default=0.05)
    parser.add_argument("--max-train-fallback-rate", type=float, default=0.4)
    parser.add_argument("--min-rows-for-gate", type=int, default=20)
    parser.add_argument("--min-failures-for-gate", type=int, default=3)
    parser.add_argument("--min-loro-recall", type=float, default=1.0)
    parser.add_argument("--min-loro-precision", type=float, default=0.5)
    parser.add_argument("--max-loro-fallback-rate", type=float, default=0.3)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _build_rows(args)
    folds = _leave_one_run(rows, max_fallback_rate=float(args.max_train_fallback_rate))
    payload = {
        "schema": SCHEMA,
        "runner_dirs": [str(_resolve(path)) for path in args.runner_dir],
        "failure_explored_delta": float(args.failure_explored_delta),
        "failure_overlap_delta": float(args.failure_overlap_delta),
        "feature_keys": FEATURE_KEYS,
        "rows": rows,
        "feature_stats": _overall_feature_stats(rows),
        "leave_one_run_folds": folds,
        "qualification": _qualification(rows, folds, args),
    }
    json_path = output_dir / "marvel_a9_risk_label_dataset.json"
    jsonl_path = output_dir / "marvel_a9_risk_label_rows.jsonl"
    csv_path = output_dir / "marvel_a9_risk_label_rows.csv"
    md_path = output_dir / "marvel_a9_risk_label_dataset.md"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    _write_jsonl(jsonl_path, rows)
    _write_csv(csv_path, rows)
    _write_markdown(md_path, payload)
    print(
        json.dumps(
            {
                "json": str(json_path),
                "jsonl": str(jsonl_path),
                "csv": str(csv_path),
                "md": str(md_path),
                "decision": payload["qualification"]["decision"],
                "qualified_for_online_gate": payload["qualification"]["qualified_for_online_gate"],
                "row_count": payload["qualification"]["row_count"],
                "failure_count": payload["qualification"]["failure_count"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
