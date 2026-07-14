"""Audit whether candidate genes can predict official SAREnv response metrics.

This complements the descriptor-landing audit.  The target is not just "which
cell will this candidate land in?", but whether an offline model can predict
official-driver quality, likelihood, victim rate, and covered area well enough
to justify an online guarded response surrogate.
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import GroupKFold, KFold

from scripts.analyze_descriptor_landing_learnability import feature_dict


DEFAULT_INPUT_GLOBS = [
    "results/*official_outer*_b*_s*/evaluations.jsonl",
    "results/patch80_pvoi_gated_b36_20260620_*_b36_s*/evaluations.jsonl",
]
DEFAULT_OUTPUT_DIR = "paper_notes/official_response_learnability"
TARGETS = [
    "quality",
    "official_likelihood",
    "official_victim_found_rate",
    "official_area_km2",
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-glob", action="append", default=None)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--keep-duplicates", action="store_true")
    return parser


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def expand_inputs(root: Path, patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(Path(item) for item in glob.glob(str(root / pattern), recursive=True))
    return sorted(set(path for path in paths if path.exists()))


def run_family(name: str) -> str:
    return re.sub(r"_s\d+.*$", "_s*", name)


def stable_key(values: dict[str, Any], targets: list[float]) -> str:
    payload = {"values": values, "targets": [round(float(item), 8) for item in targets]}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(encoded.encode("utf-8")).hexdigest()


def _metric(record: dict[str, Any], name: str) -> float:
    metrics = record.get("metrics") or {}
    return float(metrics.get(name, 0.0))


def load_rows(
    root: Path,
    patterns: list[str],
    *,
    keep_duplicates: bool,
    max_records: int,
) -> tuple[list[dict[str, Any]], list[Path], dict[str, Any]]:
    paths = expand_inputs(root, patterns)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    duplicate_count = 0
    for path in paths:
        if "__" in path.parent.name:
            continue
        for record in read_jsonl(path):
            values = record.get("values") or {}
            metrics = record.get("metrics") or {}
            if not values or "official_likelihood" not in metrics:
                continue
            targets = [
                float(record.get("quality", 0.0)),
                _metric(record, "official_likelihood"),
                _metric(record, "official_victim_found_rate"),
                _metric(record, "official_area_km2"),
            ]
            key = stable_key(values, targets)
            if not keep_duplicates and key in seen:
                duplicate_count += 1
                continue
            seen.add(key)
            rows.append(
                {
                    "path": str(path),
                    "run_dir": str(path.parent),
                    "run_name": path.parent.name,
                    "run_family": run_family(path.parent.name),
                    "candidate_id": record.get("candidate_id"),
                    "source": record.get("source"),
                    "portfolio_component": record.get("portfolio_component"),
                    "features": feature_dict(values),
                    "targets": targets,
                    "quality": targets[0],
                    "official_likelihood": targets[1],
                    "official_victim_found_rate": targets[2],
                    "official_area_km2": targets[3],
                    "sarenv_official_prior_score": float(record.get("sarenv_official_prior_score", 0.0)),
                }
            )
            if max_records and len(rows) >= max_records:
                break
        if max_records and len(rows) >= max_records:
            break
    summary = {
        "input_path_count": len(paths),
        "kept_record_count": len(rows),
        "duplicate_records_skipped": duplicate_count,
        "deduplicated": not keep_duplicates,
    }
    return rows, paths, summary


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return 0.0
    if float(np.std(a)) <= 1e-12 or float(np.std(b)) <= 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _mae(true: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.mean(np.abs(true - pred), axis=0)


def _rmse(true: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean((true - pred) ** 2, axis=0))


def _target_rows(model: str, cv_mode: str, true: np.ndarray, pred: np.ndarray) -> list[dict[str, Any]]:
    maes = _mae(true, pred)
    rmses = _rmse(true, pred)
    rows: list[dict[str, Any]] = []
    for idx, target in enumerate(TARGETS):
        rows.append(
            {
                "cv_mode": cv_mode,
                "model": model,
                "target": target,
                "mae": float(maes[idx]),
                "rmse": float(rmses[idx]),
                "pearson": _pearson(true[:, idx], pred[:, idx]),
                "true_mean": float(np.mean(true[:, idx])),
                "pred_mean": float(np.mean(pred[:, idx])),
            }
        )
    return rows


def _ranking_probe(rows: list[dict[str, Any]], pred: np.ndarray, test_idx: np.ndarray, cv_mode: str) -> dict[str, Any]:
    items = [rows[int(idx)] for idx in test_idx]
    true = np.asarray([item["targets"] for item in items], dtype=float)
    if len(items) == 0:
        return {}
    best_likelihood = float(np.max(true[:, 1]))
    best_quality = float(np.max(true[:, 0]))
    pred_quality_top = int(np.argmax(pred[:, 0]))
    pred_likelihood_top = int(np.argmax(pred[:, 1]))
    true_quality_top = int(np.argmax(true[:, 0]))
    true_likelihood_top = int(np.argmax(true[:, 1]))
    quality_order = np.argsort(-true[:, 0]).tolist()
    likelihood_order = np.argsort(-true[:, 1]).tolist()
    return {
        "cv_mode": cv_mode,
        "test_records": len(items),
        "pred_quality_top_likelihood_regret": max(0.0, best_likelihood - float(true[pred_quality_top, 1])),
        "pred_likelihood_top_likelihood_regret": max(0.0, best_likelihood - float(true[pred_likelihood_top, 1])),
        "pred_likelihood_top_quality_regret": max(0.0, best_quality - float(true[pred_likelihood_top, 0])),
        "actual_quality_top_likelihood_regret": max(0.0, best_likelihood - float(true[true_quality_top, 1])),
        "actual_likelihood_top_quality_regret": max(0.0, best_quality - float(true[true_likelihood_top, 0])),
        "actual_best_likelihood_quality_rank": int(quality_order.index(true_likelihood_top) + 1),
        "actual_best_quality_likelihood_rank": int(likelihood_order.index(true_quality_top) + 1),
    }


def _average_dicts(rows: list[dict[str, Any]], fields: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"fold_count": len(rows)}
    for field in fields:
        values = [float(row.get(field, 0.0)) for row in rows if field in row]
        out[f"{field}_mean"] = float(np.mean(values)) if values else 0.0
        out[f"{field}_std"] = float(np.std(values, ddof=0)) if values else 0.0
    return out


def evaluate(rows: list[dict[str, Any]], folds: int, seed: int, cv_mode: str) -> dict[str, Any]:
    vectorizer = DictVectorizer(sparse=False)
    x = vectorizer.fit_transform([row["features"] for row in rows])
    y = np.asarray([row["targets"] for row in rows], dtype=float)
    if cv_mode == "group_family":
        groups = np.asarray([row["run_family"] for row in rows])
        unique_groups = sorted(set(groups.tolist()))
        split_count = max(2, min(folds, len(unique_groups)))
        splits = list(GroupKFold(n_splits=split_count).split(x, y, groups=groups))
    else:
        split_count = max(2, min(folds, len(rows)))
        splits = list(KFold(n_splits=split_count, shuffle=True, random_state=seed).split(x))

    metric_rows: list[dict[str, Any]] = []
    ranking_rows: list[dict[str, Any]] = []
    for fold, (train_idx, test_idx) in enumerate(splits, start=1):
        mean_pred = np.repeat(np.mean(y[train_idx], axis=0, keepdims=True), len(test_idx), axis=0)
        metric_rows.extend(_target_rows("train_mean", cv_mode, y[test_idx], mean_pred))

        model = ExtraTreesRegressor(
            n_estimators=320,
            min_samples_leaf=2,
            random_state=seed + fold,
            n_jobs=-1,
        )
        model.fit(x[train_idx], y[train_idx])
        pred = model.predict(x[test_idx])
        pred[:, 0] = np.clip(pred[:, 0], 0.0, 1.0)
        pred[:, 1] = np.clip(pred[:, 1], 0.0, 0.05)
        pred[:, 2] = np.clip(pred[:, 2], 0.0, 1.0)
        pred[:, 3] = np.clip(pred[:, 3], 0.0, 1.0)
        metric_rows.extend(_target_rows("extra_trees_response", cv_mode, y[test_idx], pred))
        ranking = _ranking_probe(rows, pred, np.asarray(test_idx), cv_mode)
        ranking["fold"] = fold
        ranking_rows.append(ranking)

    grouped_metrics: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in metric_rows:
        grouped_metrics[(row["model"], row["target"])].append(row)
    summary_rows: list[dict[str, Any]] = []
    for (model, target), items in sorted(grouped_metrics.items()):
        summary = {"cv_mode": cv_mode, "model": model, "target": target, "fold_count": len(items)}
        for field in ["mae", "rmse", "pearson", "true_mean", "pred_mean"]:
            values = np.asarray([float(item[field]) for item in items], dtype=float)
            summary[f"{field}_mean"] = float(np.mean(values))
            summary[f"{field}_std"] = float(np.std(values, ddof=0))
        summary_rows.append(summary)

    ranking_summary = {"cv_mode": cv_mode}
    ranking_summary.update(
        _average_dicts(
            ranking_rows,
            [
                "pred_quality_top_likelihood_regret",
                "pred_likelihood_top_likelihood_regret",
                "pred_likelihood_top_quality_regret",
                "actual_quality_top_likelihood_regret",
                "actual_likelihood_top_quality_regret",
                "actual_best_likelihood_quality_rank",
                "actual_best_quality_likelihood_rank",
            ],
        )
    )
    return {
        "metrics": summary_rows,
        "ranking_rows": ranking_rows,
        "ranking_summary": ranking_summary,
    }


def run_conflict_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["run_dir"])].append(row)
    out: list[dict[str, Any]] = []
    for run_dir, items in grouped.items():
        by_quality = sorted(items, key=lambda item: float(item["quality"]), reverse=True)
        by_likelihood = sorted(items, key=lambda item: float(item["official_likelihood"]), reverse=True)
        best_q = by_quality[0]
        best_l = by_likelihood[0]
        q_rank_of_best_l = by_quality.index(best_l) + 1
        l_rank_of_best_q = by_likelihood.index(best_q) + 1
        out.append(
            {
                "run_dir": run_dir,
                "run_name": Path(run_dir).name,
                "records": len(items),
                "best_quality": float(best_q["quality"]),
                "best_quality_likelihood": float(best_q["official_likelihood"]),
                "best_likelihood": float(best_l["official_likelihood"]),
                "best_likelihood_quality": float(best_l["quality"]),
                "quality_selected_likelihood_regret": max(
                    0.0, float(best_l["official_likelihood"]) - float(best_q["official_likelihood"])
                ),
                "best_likelihood_quality_regret": max(0.0, float(best_q["quality"]) - float(best_l["quality"])),
                "best_likelihood_quality_rank": q_rank_of_best_l,
                "best_quality_likelihood_rank": l_rank_of_best_q,
                "top3_quality_best_likelihood": max(float(item["official_likelihood"]) for item in by_quality[:3]),
                "top5_quality_best_likelihood": max(float(item["official_likelihood"]) for item in by_quality[:5]),
            }
        )
    fields = [
        "quality_selected_likelihood_regret",
        "best_likelihood_quality_regret",
        "best_likelihood_quality_rank",
        "best_quality_likelihood_rank",
        "top3_quality_best_likelihood",
        "top5_quality_best_likelihood",
    ]
    aggregate = _average_dicts(out, fields)
    aggregate["run_count"] = len(out)
    return out, aggregate


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Official Response Learnability Audit",
        "",
        f"Records: `{report['dataset']['kept_record_count']}` from `{report['dataset']['input_path_count']}` input files.",
        "",
        "## Response Prediction",
        "",
        "| CV | Model | Target | MAE | RMSE | Pearson |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in report["metrics"]:
        lines.append(
            f"| {row['cv_mode']} | {row['model']} | {row['target']} | "
            f"{float(row['mae_mean']):.6f} | {float(row['rmse_mean']):.6f} | {float(row['pearson_mean']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Ranking Conflict",
            "",
            "| CV | Pred-Q top likelihood regret | Pred-L top likelihood regret | Pred-L top quality regret | Actual Q top likelihood regret | Best-L quality rank |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["ranking_summary"]:
        lines.append(
            f"| {row['cv_mode']} | "
            f"{float(row['pred_quality_top_likelihood_regret_mean']):.6f} | "
            f"{float(row['pred_likelihood_top_likelihood_regret_mean']):.6f} | "
            f"{float(row['pred_likelihood_top_quality_regret_mean']):.6f} | "
            f"{float(row['actual_quality_top_likelihood_regret_mean']):.6f} | "
            f"{float(row['actual_best_likelihood_quality_rank_mean']):.2f} |"
        )
    lines.extend(["", "## Run-Level Conflict", ""])
    agg = report["run_conflict_aggregate"]
    lines.append(
        f"Mean quality-selected likelihood regret: `{float(agg['quality_selected_likelihood_regret_mean']):.6f}` "
        f"over `{int(agg['run_count'])}` runs."
    )
    lines.extend(["", "## Interpretation", ""])
    for item in report["interpretation"]:
        lines.append(f"- {item}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    args = build_argparser().parse_args()
    root = Path.cwd()
    patterns = args.input_glob or DEFAULT_INPUT_GLOBS
    rows, paths, dataset = load_rows(
        root,
        patterns,
        keep_duplicates=args.keep_duplicates,
        max_records=args.max_records,
    )
    if len(rows) < 50:
        raise SystemExit(f"Need at least 50 official records, found {len(rows)}")
    random_eval = evaluate(rows, args.folds, args.seed, "random_kfold")
    group_eval = evaluate(rows, args.folds, args.seed, "group_family")
    conflict_rows, conflict_aggregate = run_conflict_rows(rows)
    metrics = [*random_eval["metrics"], *group_eval["metrics"]]
    ranking_summary = [random_eval["ranking_summary"], group_eval["ranking_summary"]]

    group_likelihood = next(
        row
        for row in metrics
        if row["cv_mode"] == "group_family"
        and row["model"] == "extra_trees_response"
        and row["target"] == "official_likelihood"
    )
    group_quality = next(
        row
        for row in metrics
        if row["cv_mode"] == "group_family" and row["model"] == "extra_trees_response" and row["target"] == "quality"
    )
    train_mean_likelihood = next(
        row
        for row in metrics
        if row["cv_mode"] == "group_family" and row["model"] == "train_mean" and row["target"] == "official_likelihood"
    )
    likelihood_mae_gain = float(train_mean_likelihood["mae_mean"]) - float(group_likelihood["mae_mean"])
    recommendation = (
        "test_guarded_official_response_surrogate"
        if likelihood_mae_gain > 0.0005 and float(group_quality["pearson_mean"]) > 0.35
        else "use_as_conflict_diagnostic_only"
    )
    interpretation = [
        "This is an offline audit over already evaluated official-driver records, not an optimizer result.",
        f"Grouped-holdout likelihood MAE improves over the train-mean baseline by {likelihood_mae_gain:.6f}.",
        f"Grouped-holdout quality Pearson is {float(group_quality['pearson_mean']):.4f}; likelihood Pearson is {float(group_likelihood['pearson_mean']):.4f}.",
        f"Mean run-level quality-selected likelihood regret is {float(conflict_aggregate['quality_selected_likelihood_regret_mean']):.6f}.",
        f"Recommendation: `{recommendation}`.",
    ]

    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "md_qd_swarm_official_response_learnability_v1",
        "config": {
            "input_glob": patterns,
            "folds": args.folds,
            "seed": args.seed,
            "deduplicated": not args.keep_duplicates,
            "max_records": args.max_records,
        },
        "inputs": [str(path) for path in paths],
        "dataset": dataset,
        "metrics": metrics,
        "ranking_rows": [*random_eval["ranking_rows"], *group_eval["ranking_rows"]],
        "ranking_summary": ranking_summary,
        "run_conflict_rows": conflict_rows,
        "run_conflict_aggregate": conflict_aggregate,
        "recommendation": recommendation,
        "interpretation": interpretation,
        "limits": [
            "Grouped holdout is by run-family, not a guarantee of future benchmark generalization.",
            "The audit uses the current SAREnv official-driver budget/fidelity mix.",
            "Predictive usefulness must still pass an online archive-regret guard.",
        ],
    }
    json_path = output_dir / "official_response_learnability.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    write_csv(
        output_dir / "official_response_model_metrics.csv",
        metrics,
        [
            "cv_mode",
            "model",
            "target",
            "fold_count",
            "mae_mean",
            "mae_std",
            "rmse_mean",
            "rmse_std",
            "pearson_mean",
            "pearson_std",
            "true_mean_mean",
            "pred_mean_mean",
        ],
    )
    write_csv(
        output_dir / "official_response_ranking_rows.csv",
        report["ranking_rows"],
        [
            "cv_mode",
            "fold",
            "test_records",
            "pred_quality_top_likelihood_regret",
            "pred_likelihood_top_likelihood_regret",
            "pred_likelihood_top_quality_regret",
            "actual_quality_top_likelihood_regret",
            "actual_likelihood_top_quality_regret",
            "actual_best_likelihood_quality_rank",
            "actual_best_quality_likelihood_rank",
        ],
    )
    write_csv(
        output_dir / "quality_likelihood_conflict_by_run.csv",
        conflict_rows,
        [
            "run_name",
            "records",
            "best_quality",
            "best_quality_likelihood",
            "best_likelihood",
            "best_likelihood_quality",
            "quality_selected_likelihood_regret",
            "best_likelihood_quality_regret",
            "best_likelihood_quality_rank",
            "best_quality_likelihood_rank",
            "top3_quality_best_likelihood",
            "top5_quality_best_likelihood",
        ],
    )
    write_markdown(output_dir / "official_response_learnability.md", report)
    print({"json": str(json_path), "recommendation": recommendation, "records": len(rows)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
