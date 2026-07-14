"""Calibrate offline A10 risk critics on the frozen support-risk dataset.

This script is intentionally conservative:

* it trains only tiny logistic critics on frozen A10 rows;
* it evaluates by leave-one-run-out;
* it separates single-run support/action features from paired-trend diagnostic
  features;
* it never emits an online fallback policy.

The output decides whether the current evidence is strong enough for a guarded
same-seed/fresh m10 rerun. It does not authorize b80/b120/b160 or paper claims.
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
SCHEMA = "md_qd_swarm_marvel_a10_risk_critic_calibration_v1"

SUPPORT_FEATURES = [
    "official_gap_mean",
    "safe_count_mean",
    "official_entropy_mean",
    "residual_entropy_mean",
    "candidate_entropy_mean",
    "candidate_exact_rate",
    "candidate_same_slot_rate",
    "waypoint_changed_rate",
    "heading_only_rate",
    "frontier_delta_mean",
    "f5_delta_mean",
    "semantic_risk_rate",
]

SUPPORT_ACTION_SUMMARY_FEATURES = SUPPORT_FEATURES + [
    "changed_rate",
    "early_changed_rate",
    "late_changed_rate",
]

PAIRED_TREND_FEATURES = [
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
]

FEATURE_GROUPS = {
    "support_static": {
        "features": SUPPORT_FEATURES,
        "online_deployable": False,
        "reason": "Map-level aggregate support/action features; useful for offline critic design, not a direct per-step gate.",
    },
    "support_action_summary": {
        "features": SUPPORT_ACTION_SUMMARY_FEATURES,
        "online_deployable": False,
        "reason": "Includes rollout-level changed rates, so it cannot be used directly before an action is executed.",
    },
    "paired_trend_diagnostic": {
        "features": PAIRED_TREND_FEATURES,
        "online_deployable": False,
        "reason": "Requires official-vs-residual paired histories; diagnostic only.",
    },
    "combined_diagnostic": {
        "features": SUPPORT_ACTION_SUMMARY_FEATURES + PAIRED_TREND_FEATURES,
        "online_deployable": False,
        "reason": "Combines aggregate support and paired trend features; diagnostic only.",
    },
}


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def _float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _mean(values: list[float]) -> float:
    values = [v for v in values if math.isfinite(v)]
    return float(mean(values)) if values else 0.0


def _load_rows(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("rows"), list):
        return [row for row in data["rows"] if isinstance(row, dict)]
    raise ValueError(f"Could not find rows in {path}")


def _features(row: dict[str, Any], keys: list[str]) -> list[float]:
    return [_float(row.get(key), 0.0) for key in keys]


def _labels(rows: list[dict[str, Any]]) -> list[int]:
    return [int(row.get("failure_label", 0)) for row in rows]


def _metrics(labels: list[int], scores: list[float], threshold: float) -> dict[str, float]:
    preds = [int(score >= threshold) for score in scores]
    tp = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 1)
    tn = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 0)
    fn = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 0)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fallback_rate = (tp + fp) / len(labels) if labels else 0.0
    accuracy = (tp + tn) / len(labels) if labels else 0.0
    return {
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "fallback_rate": fallback_rate,
    }


def _standardize(train_x: list[list[float]], test_x: list[list[float]]) -> tuple[list[list[float]], list[list[float]], list[float], list[float]]:
    if not train_x:
        return train_x, test_x, [], []
    n = len(train_x[0])
    mus = [_mean([row[j] for row in train_x]) for j in range(n)]
    stds: list[float] = []
    for j in range(n):
        var = _mean([(row[j] - mus[j]) ** 2 for row in train_x])
        stds.append(math.sqrt(var) if var > 1.0e-12 else 1.0)

    def transform(items: list[list[float]]) -> list[list[float]]:
        return [[(row[j] - mus[j]) / stds[j] for j in range(n)] for row in items]

    return transform(train_x), transform(test_x), mus, stds


def _fit_logistic(
    train_x: list[list[float]],
    train_y: list[int],
    *,
    steps: int,
    lr: float,
    l2: float,
) -> tuple[list[float], float]:
    if not train_x:
        return [], 0.0
    n_features = len(train_x[0])
    weights = [0.0] * n_features
    bias = 0.0
    pos = max(1, sum(train_y))
    neg = max(1, len(train_y) - sum(train_y))
    sample_weights = [0.5 / pos if y == 1 else 0.5 / neg for y in train_y]

    for _ in range(steps):
        grad_w = [0.0] * n_features
        grad_b = 0.0
        weight_sum = sum(sample_weights)
        for x, y, sw in zip(train_x, train_y, sample_weights):
            logit = bias + sum(w * v for w, v in zip(weights, x))
            err = (_sigmoid(logit) - y) * sw
            grad_b += err
            for j, value in enumerate(x):
                grad_w[j] += err * value
        inv = 1.0 / max(weight_sum, 1.0e-12)
        bias -= lr * grad_b * inv
        for j in range(n_features):
            grad = grad_w[j] * inv + l2 * weights[j]
            weights[j] -= lr * grad
    return weights, bias


def _predict(xs: list[list[float]], weights: list[float], bias: float) -> list[float]:
    return [_sigmoid(bias + sum(w * v for w, v in zip(weights, row))) for row in xs]


def _candidate_thresholds(scores: list[float]) -> list[float]:
    finite = sorted({score for score in scores if math.isfinite(score)})
    if not finite:
        return [0.5]
    thresholds = [finite[0] - 1.0e-9, finite[-1] + 1.0e-9]
    thresholds.extend(finite)
    thresholds.extend((a + b) * 0.5 for a, b in zip(finite, finite[1:]))
    thresholds.append(0.5)
    return sorted(set(thresholds))


def _choose_threshold(labels: list[int], scores: list[float], max_fallback_rate: float) -> tuple[float, dict[str, float]]:
    best_threshold = 0.5
    best_metric = _metrics(labels, scores, best_threshold)
    best_score = -1.0e9
    for threshold in _candidate_thresholds(scores):
        metric = _metrics(labels, scores, threshold)
        if metric["fallback_rate"] > max_fallback_rate:
            continue
        score = metric["recall"] * 100.0 + metric["precision"] * 10.0 + metric["f1"] - metric["fallback_rate"]
        if score > best_score:
            best_score = score
            best_threshold = threshold
            best_metric = metric
    return best_threshold, best_metric


def _feature_importance(feature_keys: list[str], weights: list[float]) -> list[dict[str, Any]]:
    rows = [
        {
            "feature": feature,
            "weight": weight,
            "abs_weight": abs(weight),
        }
        for feature, weight in zip(feature_keys, weights)
    ]
    return sorted(rows, key=lambda item: float(item["abs_weight"]), reverse=True)


def _fit_fold(
    *,
    group_name: str,
    group: dict[str, Any],
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    feature_keys = list(group["features"])
    train_y = _labels(train_rows)
    test_y = _labels(test_rows)
    if len(set(train_y)) < 2:
        return {
            "group": group_name,
            "skipped": True,
            "reason": "training fold has only one class",
            "train_failures": sum(train_y),
            "test_failures": sum(test_y),
        }

    train_x_raw = [_features(row, feature_keys) for row in train_rows]
    test_x_raw = [_features(row, feature_keys) for row in test_rows]
    train_x, test_x, mus, stds = _standardize(train_x_raw, test_x_raw)
    weights, bias = _fit_logistic(
        train_x,
        train_y,
        steps=int(args.steps),
        lr=float(args.lr),
        l2=float(args.l2),
    )
    train_scores = _predict(train_x, weights, bias)
    test_scores = _predict(test_x, weights, bias)
    threshold, train_metric = _choose_threshold(train_y, train_scores, float(args.max_train_fallback_rate))
    test_metric = _metrics(test_y, test_scores, threshold)
    return {
        "group": group_name,
        "skipped": False,
        "online_deployable": bool(group.get("online_deployable", False)),
        "deployability_reason": str(group.get("reason", "")),
        "feature_count": len(feature_keys),
        "train_count": len(train_rows),
        "test_count": len(test_rows),
        "train_failures": sum(train_y),
        "test_failures": sum(test_y),
        "threshold": threshold,
        "train_metrics": train_metric,
        "test_metrics": test_metric,
        "test_predictions": [
            {
                "run_label": row.get("run_label"),
                "map_index": row.get("map_index"),
                "map_file": row.get("map_file"),
                "failure_label": int(row.get("failure_label", 0)),
                "score": score,
                "prediction": int(score >= threshold),
                "final_explored_delta": _float(row.get("final_explored_delta")),
                "final_overlap_delta": _float(row.get("final_overlap_delta")),
            }
            for row, score in zip(test_rows, test_scores)
        ],
        "feature_importance": _feature_importance(feature_keys, weights),
        "standardization": {
            "mean": dict(zip(feature_keys, mus)),
            "std": dict(zip(feature_keys, stds)),
        },
        "bias": bias,
    }


def _run_calibration(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    run_labels = sorted({str(row.get("run_label", "")) for row in rows})
    folds: list[dict[str, Any]] = []
    for group_name, group in FEATURE_GROUPS.items():
        for heldout in run_labels:
            train_rows = [row for row in rows if str(row.get("run_label", "")) != heldout]
            test_rows = [row for row in rows if str(row.get("run_label", "")) == heldout]
            fold = _fit_fold(
                group_name=group_name,
                group=group,
                train_rows=train_rows,
                test_rows=test_rows,
                args=args,
            )
            fold["heldout_run"] = heldout
            folds.append(fold)
    return folds


def _group_summary(folds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups = sorted({str(fold.get("group")) for fold in folds})
    out: list[dict[str, Any]] = []
    for group in groups:
        items = [fold for fold in folds if str(fold.get("group")) == group and not fold.get("skipped")]
        if not items:
            out.append({"group": group, "skipped": True})
            continue
        metrics = [fold["test_metrics"] for fold in items]
        out.append(
            {
                "group": group,
                "skipped": False,
                "online_deployable": bool(items[0].get("online_deployable", False)),
                "deployability_reason": items[0].get("deployability_reason", ""),
                "fold_count": len(items),
                "min_precision": min(_float(metric.get("precision")) for metric in metrics),
                "min_recall": min(_float(metric.get("recall")) for metric in metrics),
                "max_fallback_rate": max(_float(metric.get("fallback_rate")) for metric in metrics),
                "mean_f1": _mean([_float(metric.get("f1")) for metric in metrics]),
                "mean_accuracy": _mean([_float(metric.get("accuracy")) for metric in metrics]),
            }
        )
    return sorted(
        out,
        key=lambda item: (
            _float(item.get("min_recall")),
            _float(item.get("min_precision")),
            _float(item.get("mean_f1")),
            -_float(item.get("max_fallback_rate")),
        ),
        reverse=True,
    )


def _qualification(rows: list[dict[str, Any]], summaries: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    run_count = len({str(row.get("run_label", "")) for row in rows})
    failure_count = sum(int(row.get("failure_label", 0)) for row in rows)
    best = summaries[0] if summaries else {}
    deployable = [
        item
        for item in summaries
        if not item.get("skipped")
        and bool(item.get("online_deployable", False))
        and _float(item.get("min_recall")) >= float(args.min_loro_recall)
        and _float(item.get("min_precision")) >= float(args.min_loro_precision)
        and _float(item.get("max_fallback_rate")) <= float(args.max_loro_fallback_rate)
    ]
    data_volume_ready = (
        run_count >= int(args.min_runs_for_online_gate)
        and len(rows) >= int(args.min_rows_for_online_gate)
        and failure_count >= int(args.min_failures_for_online_gate)
    )
    qualified = bool(deployable) and data_volume_ready
    if qualified:
        decision = "a10_risk_critic_calibrated_for_guarded_m10_only"
    elif not data_volume_ready:
        decision = "a10_risk_critic_not_deployable_need_more_rotating_map_labels"
    else:
        decision = "a10_risk_critic_not_deployable_calibration_failed"
    return {
        "decision": decision,
        "qualified_for_guarded_m10_rerun": bool(qualified),
        "online_gate_authorized": False,
        "row_count": len(rows),
        "run_count": run_count,
        "failure_count": failure_count,
        "data_volume_ready": data_volume_ready,
        "best_group": best.get("group"),
        "best_group_online_deployable": bool(best.get("online_deployable", False)),
        "best_group_min_recall": _float(best.get("min_recall")),
        "best_group_min_precision": _float(best.get("min_precision")),
        "best_group_max_fallback_rate": _float(best.get("max_fallback_rate")),
        "required": {
            "min_loro_recall": float(args.min_loro_recall),
            "min_loro_precision": float(args.min_loro_precision),
            "max_loro_fallback_rate": float(args.max_loro_fallback_rate),
            "min_runs_for_online_gate": int(args.min_runs_for_online_gate),
            "min_rows_for_online_gate": int(args.min_rows_for_online_gate),
            "min_failures_for_online_gate": int(args.min_failures_for_online_gate),
        },
        "boundary": (
            "No online fallback policy is emitted. Passing this calibration would only allow a guarded m10 rerun. "
            "It never authorizes b80/b120/b160 or official MARVEL claims."
        ),
    }


def _write_fold_csv(path: Path, folds: list[dict[str, Any]]) -> None:
    rows = []
    for fold in folds:
        metric = fold.get("test_metrics") or {}
        rows.append(
            {
                "group": fold.get("group"),
                "heldout_run": fold.get("heldout_run"),
                "skipped": fold.get("skipped"),
                "train_failures": fold.get("train_failures"),
                "test_failures": fold.get("test_failures"),
                "threshold": fold.get("threshold"),
                "precision": metric.get("precision"),
                "recall": metric.get("recall"),
                "f1": metric.get("f1"),
                "accuracy": metric.get("accuracy"),
                "fallback_rate": metric.get("fallback_rate"),
            }
        )
    with path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = list(rows[0].keys()) if rows else []
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    q = payload["qualification"]
    lines = [
        "# MARVEL A10 Risk-Critic Calibration",
        "",
        f"Schema: `{payload['schema']}`",
        f"Rows: `{q['row_count']}`",
        f"Runs: `{q['run_count']}`",
        f"Failures: `{q['failure_count']}`",
        f"Decision: `{q['decision']}`",
        f"Qualified for guarded m10 rerun: `{q['qualified_for_guarded_m10_rerun']}`",
        f"Online gate authorized: `{q['online_gate_authorized']}`",
        "",
        "## Boundary",
        "",
        q["boundary"],
        "",
        "## Group Summary",
        "",
        "| Group | Deployable | Min precision | Min recall | Max fallback | Mean F1 | Note |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in payload.get("group_summary", []):
        if row.get("skipped"):
            lines.append(f"| `{row.get('group')}` | False | 0.000 | 0.000 | 1.000 | 0.000 | skipped |")
            continue
        lines.append(
            "| `{group}` | {deployable} | {precision:.3f} | {recall:.3f} | {fallback:.3f} | {f1:.3f} | {note} |".format(
                group=row.get("group"),
                deployable=bool(row.get("online_deployable", False)),
                precision=_float(row.get("min_precision")),
                recall=_float(row.get("min_recall")),
                fallback=_float(row.get("max_fallback_rate")),
                f1=_float(row.get("mean_f1")),
                note=str(row.get("deployability_reason", "")).replace("|", "/"),
            )
        )
    lines.extend(
        [
            "",
            "## Fold Details",
            "",
            "| Group | Heldout | Train fail | Test fail | Precision | Recall | Fallback |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for fold in payload.get("folds", []):
        metric = fold.get("test_metrics") or {}
        lines.append(
            "| `{group}` | `{heldout}` | {train_fail} | {test_fail} | {precision:.3f} | {recall:.3f} | {fallback:.3f} |".format(
                group=fold.get("group"),
                heldout=fold.get("heldout_run"),
                train_fail=fold.get("train_failures", 0),
                test_fail=fold.get("test_failures", 0),
                precision=_float(metric.get("precision")),
                recall=_float(metric.get("recall")),
                fallback=_float(metric.get("fallback_rate")),
            )
        )
    lines.extend(
        [
            "",
            "## Next Action",
            "",
        ]
    )
    if q["qualified_for_guarded_m10_rerun"]:
        lines.append("Calibration is strong enough only for a guarded same-seed/fresh m10 rerun. Keep official_scaleup_allowed=false.")
    else:
        lines.append("Calibration is not deployable. Stop A10 fallback implementation and collect targeted rotating-map labels or redesign the risk representation.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default="paper_notes/abc_exec_20260626_a10_support_risk_dataset_margin6_m10/marvel_a10_support_risk_dataset.json",
    )
    parser.add_argument(
        "--output-dir",
        default="paper_notes/abc_exec_20260626_a10_risk_critic_calibration_margin6_m10",
    )
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--l2", type=float, default=0.05)
    parser.add_argument("--max-train-fallback-rate", type=float, default=0.5)
    parser.add_argument("--min-loro-recall", type=float, default=1.0)
    parser.add_argument("--min-loro-precision", type=float, default=0.5)
    parser.add_argument("--max-loro-fallback-rate", type=float, default=0.4)
    parser.add_argument("--min-runs-for-online-gate", type=int, default=3)
    parser.add_argument("--min-rows-for-online-gate", type=int, default=60)
    parser.add_argument("--min-failures-for-online-gate", type=int, default=10)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    dataset = _resolve(args.dataset)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _load_rows(dataset)
    folds = _run_calibration(rows, args)
    summaries = _group_summary(folds)
    payload = {
        "schema": SCHEMA,
        "dataset": str(dataset),
        "feature_groups": FEATURE_GROUPS,
        "folds": folds,
        "group_summary": summaries,
        "qualification": _qualification(rows, summaries, args),
    }
    (output_dir / "marvel_a10_risk_critic_calibration.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_fold_csv(output_dir / "marvel_a10_risk_critic_calibration_folds.csv", folds)
    _write_markdown(output_dir / "marvel_a10_risk_critic_calibration.md", payload)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "decision": payload["qualification"]["decision"],
                "qualified_for_guarded_m10_rerun": payload["qualification"]["qualified_for_guarded_m10_rerun"],
                "online_gate_authorized": payload["qualification"]["online_gate_authorized"],
                "best_group": payload["qualification"]["best_group"],
                "best_group_min_recall": payload["qualification"]["best_group_min_recall"],
                "best_group_min_precision": payload["qualification"]["best_group_min_precision"],
            },
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
