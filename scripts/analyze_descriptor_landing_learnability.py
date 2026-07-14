"""Audit whether candidate genes can predict descriptor archive cells.

Patch91 showed that a naive kNN inverse descriptor proposal did not land in
requested cells. This script tests the prerequisite question offline: given
already evaluated records, is gene-to-descriptor-cell prediction learnable?
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import KNeighborsClassifier


DEFAULT_INPUT_GLOBS = [
    "results/*official_outer*_b*_s*/evaluations.jsonl",
    "results/patch80_pvoi_gated_b36_20260620_*_b36_s*/evaluations.jsonl",
]
DEFAULT_OUTPUT_DIR = "paper_notes/patch92_descriptor_landing_learnability"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-glob", action="append", default=None)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--bins", type=int, default=6)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=92)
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
        matches = glob.glob(str(root / pattern), recursive=True)
        paths.extend(Path(item) for item in matches)
    return sorted(set(path for path in paths if path.exists()))


def descriptor_cell(values: list[float], bins: int) -> tuple[int, ...]:
    coords = []
    for value in values:
        clipped = min(1.0, max(0.0, float(value)))
        coords.append(min(bins - 1, int(math.floor(clipped * bins))))
    return tuple(coords)


def cell_id(cell: tuple[int, ...]) -> str:
    return "_".join(str(item) for item in cell)


def stable_feature_key(values: dict[str, Any], cell: tuple[int, ...]) -> str:
    payload = {"values": values, "cell": cell}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(encoded.encode("utf-8")).hexdigest()


def run_family(name: str) -> str:
    return re.sub(r"_s\d+.*$", "_s*", name)


def feature_dict(values: dict[str, Any]) -> dict[str, Any]:
    features: dict[str, Any] = {}
    for key, value in sorted(values.items()):
        if isinstance(value, bool):
            features[key] = int(value)
        elif isinstance(value, (int, float)):
            features[key] = float(value)
        elif value is None:
            continue
        else:
            features[f"{key}={value}"] = 1.0
    return features


def load_dataset(
    root: Path,
    patterns: list[str],
    bins: int,
    keep_duplicates: bool,
    max_records: int,
) -> tuple[list[dict[str, Any]], list[Path], dict[str, Any]]:
    paths = expand_inputs(root, patterns)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    duplicate_count = 0
    source_counts: Counter[str] = Counter()
    for path in paths:
        for record in read_jsonl(path):
            values = record.get("values") or {}
            descriptor = (record.get("descriptor") or {}).get("values") or []
            if not values or len(descriptor) != 4:
                continue
            cell = descriptor_cell([float(item) for item in descriptor], bins)
            key = stable_feature_key(values, cell)
            if not keep_duplicates and key in seen:
                duplicate_count += 1
                continue
            seen.add(key)
            row = {
                "path": str(path),
                "run_dir": str(path.parent),
                "candidate_id": record.get("candidate_id"),
                "source": record.get("source"),
                "algorithm": str(path.parent.name),
                "run_family": run_family(path.parent.name),
                "values": dict(values),
                "features": feature_dict(values),
                "descriptor_values": [float(item) for item in descriptor],
                "cell": cell,
                "cell_id": cell_id(cell),
                "quality": float(record.get("quality", 0.0)),
                "official_likelihood": float((record.get("metrics") or {}).get("official_likelihood", 0.0)),
                "archive_updated": bool(record.get("archive_updated", False)),
            }
            rows.append(row)
            source_counts[str(record.get("source"))] += 1
            if max_records and len(rows) >= max_records:
                break
        if max_records and len(rows) >= max_records:
            break
    summary = {
        "input_path_count": len(paths),
        "raw_record_count_after_filter": len(rows) + duplicate_count,
        "duplicate_records_skipped": duplicate_count,
        "kept_record_count": len(rows),
        "source_counts": dict(source_counts.most_common(20)),
    }
    return rows, paths, summary


def metric_row(name: str, true_cells: np.ndarray, pred_cells: np.ndarray) -> dict[str, Any]:
    delta = np.abs(true_cells.astype(int) - pred_cells.astype(int))
    l1 = delta.sum(axis=1)
    linf = delta.max(axis=1)
    exact = (l1 == 0).mean()
    per_dim = (delta == 0).mean(axis=0)
    return {
        "model": name,
        "exact_cell_accuracy": float(exact),
        "neighbor_l1_le_1_accuracy": float((l1 <= 1).mean()),
        "neighbor_l1_le_2_accuracy": float((l1 <= 2).mean()),
        "neighbor_linf_le_1_accuracy": float((linf <= 1).mean()),
        "mean_l1_cell_distance": float(l1.mean()),
        "median_l1_cell_distance": float(np.median(l1)),
        "per_dimension_accuracy": [float(item) for item in per_dim],
    }


def average_metric_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"model": rows[0]["model"], "fold_count": len(rows)}
    scalar_keys = [
        "exact_cell_accuracy",
        "neighbor_l1_le_1_accuracy",
        "neighbor_l1_le_2_accuracy",
        "neighbor_linf_le_1_accuracy",
        "mean_l1_cell_distance",
        "median_l1_cell_distance",
    ]
    for key in scalar_keys:
        values = np.asarray([float(row[key]) for row in rows], dtype=float)
        out[f"{key}_mean"] = float(values.mean())
        out[f"{key}_std"] = float(values.std(ddof=0))
    dims = np.asarray([row["per_dimension_accuracy"] for row in rows], dtype=float)
    out["per_dimension_accuracy_mean"] = [float(item) for item in dims.mean(axis=0)]
    out["per_dimension_accuracy_std"] = [float(item) for item in dims.std(axis=0)]
    return out


def evaluate_models(
    rows: list[dict[str, Any]],
    bins: int,
    folds: int,
    seed: int,
    cv_mode: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    vectorizer = DictVectorizer(sparse=False)
    x = vectorizer.fit_transform([row["features"] for row in rows])
    y_cells = np.asarray([row["cell"] for row in rows], dtype=int)
    y_descriptor = np.asarray([row["descriptor_values"] for row in rows], dtype=float)
    if cv_mode == "group_family":
        groups = np.asarray([row["run_family"] for row in rows])
        unique_groups = sorted(set(groups.tolist()))
        n_splits = max(2, min(folds, len(unique_groups)))
        splits = list(GroupKFold(n_splits=n_splits).split(x, y_cells, groups=groups))
    else:
        n_splits = max(2, min(folds, len(rows)))
        splits = list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(x))
    by_model: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)

    for fold, (train_idx, test_idx) in enumerate(splits, start=1):
        y_train = y_cells[train_idx]
        y_test = y_cells[test_idx]
        majority = Counter(cell_id(tuple(item)) for item in y_train).most_common(1)[0][0]
        majority_cell = np.asarray([int(part) for part in majority.split("_")], dtype=int)
        majority_pred = np.repeat(majority_cell.reshape(1, -1), len(test_idx), axis=0)
        by_model["majority_cell"].append(metric_row("majority_cell", y_test, majority_pred))

        k = min(7, max(1, len(train_idx)))
        knn = KNeighborsClassifier(n_neighbors=k, weights="distance")
        knn.fit(x[train_idx], y_train)
        by_model["knn7_gene_features"].append(
            metric_row("knn7_gene_features", y_test, np.asarray(knn.predict(x[test_idx]), dtype=int))
        )

        clf = ExtraTreesClassifier(
            n_estimators=240,
            min_samples_leaf=2,
            random_state=seed + fold,
            n_jobs=-1,
            class_weight=None,
        )
        clf.fit(x[train_idx], y_train)
        by_model["extra_trees_cell_classifier"].append(
            metric_row(
                "extra_trees_cell_classifier",
                y_test,
                np.asarray(clf.predict(x[test_idx]), dtype=int),
            )
        )

        reg = ExtraTreesRegressor(
            n_estimators=240,
            min_samples_leaf=2,
            random_state=seed + 100 + fold,
            n_jobs=-1,
        )
        reg.fit(x[train_idx], y_descriptor[train_idx])
        pred_descriptor = np.clip(reg.predict(x[test_idx]), 0.0, 1.0)
        pred_cells = np.asarray(
            [[min(bins - 1, int(math.floor(float(value) * bins))) for value in row] for row in pred_descriptor],
            dtype=int,
        )
        by_model["extra_trees_descriptor_regressor"].append(
            metric_row("extra_trees_descriptor_regressor", y_test, pred_cells)
        )

    aggregate = [average_metric_rows(model_rows) for model_rows in by_model.values()]
    for row in aggregate:
        row["cv_mode"] = cv_mode
    aggregate.sort(key=lambda item: (item["exact_cell_accuracy_mean"], item["neighbor_l1_le_1_accuracy_mean"]), reverse=True)

    # Fit once on the full dataset for feature importance diagnostics.
    full_clf = ExtraTreesClassifier(
        n_estimators=240,
        min_samples_leaf=2,
        random_state=seed,
        n_jobs=-1,
    )
    full_clf.fit(x, y_cells)
    names = vectorizer.get_feature_names_out()
    importances = getattr(full_clf, "feature_importances_", np.zeros(len(names)))
    feature_importance = [
        {"feature": str(name), "importance": float(score)}
        for name, score in sorted(zip(names, importances), key=lambda item: float(item[1]), reverse=True)[:25]
    ]
    return aggregate, feature_importance


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Patch92 Descriptor Landing Learnability Audit",
        "",
        f"Records: `{report['dataset']['kept_record_count']}` unique rows from `{report['dataset']['input_path_count']}` evaluation files.",
        f"Occupied descriptor cells: `{report['cell_summary']['unique_cell_count']}` with bins `{report['config']['bins']}`.",
        "",
        "## Random Deduplicated KFold",
        "",
        "| Model | Exact cell acc | L1<=1 acc | L1<=2 acc | Linf<=1 acc | Mean L1 distance |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["models"]:
        lines.append(
            f"| {row['model']} | "
            f"{row['exact_cell_accuracy_mean']:.4f} +/- {row['exact_cell_accuracy_std']:.4f} | "
            f"{row['neighbor_l1_le_1_accuracy_mean']:.4f} +/- {row['neighbor_l1_le_1_accuracy_std']:.4f} | "
            f"{row['neighbor_l1_le_2_accuracy_mean']:.4f} +/- {row['neighbor_l1_le_2_accuracy_std']:.4f} | "
            f"{row['neighbor_linf_le_1_accuracy_mean']:.4f} +/- {row['neighbor_linf_le_1_accuracy_std']:.4f} | "
            f"{row['mean_l1_cell_distance_mean']:.4f} |"
        )
    lines.extend(["", "## Patch-Family Grouped Holdout", ""])
    lines.append("| Model | Exact cell acc | L1<=1 acc | L1<=2 acc | Linf<=1 acc | Mean L1 distance |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in report["group_family_models"]:
        lines.append(
            f"| {row['model']} | "
            f"{row['exact_cell_accuracy_mean']:.4f} +/- {row['exact_cell_accuracy_std']:.4f} | "
            f"{row['neighbor_l1_le_1_accuracy_mean']:.4f} +/- {row['neighbor_l1_le_1_accuracy_std']:.4f} | "
            f"{row['neighbor_l1_le_2_accuracy_mean']:.4f} +/- {row['neighbor_l1_le_2_accuracy_std']:.4f} | "
            f"{row['neighbor_linf_le_1_accuracy_mean']:.4f} +/- {row['neighbor_linf_le_1_accuracy_std']:.4f} | "
            f"{row['mean_l1_cell_distance_mean']:.4f} |"
        )
    lines.extend(["", "## Interpretation", ""])
    for item in report["interpretation"]:
        lines.append(f"- {item}")
    lines.extend(["", "## Top Feature Importances", ""])
    lines.append("| Feature | Importance |")
    lines.append("|---|---:|")
    for row in report["feature_importance"][:15]:
        lines.append(f"| {row['feature']} | {row['importance']:.6f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    args = build_argparser().parse_args()
    root = Path.cwd()
    patterns = args.input_glob or DEFAULT_INPUT_GLOBS
    rows, paths, dataset_summary = load_dataset(
        root=root,
        patterns=patterns,
        bins=args.bins,
        keep_duplicates=args.keep_duplicates,
        max_records=args.max_records,
    )
    if len(rows) < 20:
        raise SystemExit(f"Need at least 20 usable rows, found {len(rows)}")

    cell_counts = Counter(row["cell_id"] for row in rows)
    model_rows, feature_importance = evaluate_models(rows, args.bins, args.folds, args.seed, "random_kfold")
    group_model_rows, _ = evaluate_models(rows, args.bins, args.folds, args.seed, "group_family")
    best = model_rows[0]
    group_best = group_model_rows[0]
    majority = next(row for row in model_rows if row["model"] == "majority_cell")
    group_majority = next(row for row in group_model_rows if row["model"] == "majority_cell")
    exact_gain = best["exact_cell_accuracy_mean"] - majority["exact_cell_accuracy_mean"]
    neighbor_gain = best["neighbor_l1_le_1_accuracy_mean"] - majority["neighbor_l1_le_1_accuracy_mean"]
    group_exact_gain = group_best["exact_cell_accuracy_mean"] - group_majority["exact_cell_accuracy_mean"]
    group_neighbor_gain = (
        group_best["neighbor_l1_le_1_accuracy_mean"]
        - group_majority["neighbor_l1_le_1_accuracy_mean"]
    )
    if group_best["exact_cell_accuracy_mean"] < 0.20 and group_best["neighbor_l1_le_1_accuracy_mean"] < 0.55:
        recommendation = "do_not_integrate_learned_proposal_yet"
    elif group_exact_gain > 0.05 or group_neighbor_gain > 0.10:
        recommendation = "integrate_as_candidate_ranker_with_guarded_prescreen"
    else:
        recommendation = "weak_signal_use_only_as_diagnostic"

    interpretation = [
        "This is an offline predictability audit, not a new optimizer result.",
        f"Best model is `{best['model']}` with exact-cell accuracy {best['exact_cell_accuracy_mean']:.4f} and L1<=1 neighbor accuracy {best['neighbor_l1_le_1_accuracy_mean']:.4f}.",
        f"Under patch-family grouped holdout, best model is `{group_best['model']}` with exact-cell accuracy {group_best['exact_cell_accuracy_mean']:.4f} and L1<=1 neighbor accuracy {group_best['neighbor_l1_le_1_accuracy_mean']:.4f}.",
        f"Majority-cell baseline exact accuracy is {majority['exact_cell_accuracy_mean']:.4f}; exact gain is {exact_gain:.4f}.",
        f"Grouped-holdout majority exact accuracy is {group_majority['exact_cell_accuracy_mean']:.4f}; grouped exact gain is {group_exact_gain:.4f}.",
        f"Recommendation: `{recommendation}`.",
    ]
    if recommendation == "integrate_as_candidate_ranker_with_guarded_prescreen":
        interpretation.append(
            "A learned proposal may be worth testing, but only as a guarded ranker with descriptor pre-screening and archive-regret guardrails."
        )
    else:
        interpretation.append(
            "The next method should improve descriptors/acquisition or gather more diverse landing data before spending more official evaluations."
        )

    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "md_qd_swarm_descriptor_landing_learnability_v1",
        "config": {
            "input_glob": patterns,
            "bins": args.bins,
            "folds": args.folds,
            "seed": args.seed,
            "deduplicated": not args.keep_duplicates,
            "max_records": args.max_records,
        },
        "inputs": [str(path) for path in paths],
        "dataset": dataset_summary,
        "cell_summary": {
            "unique_cell_count": len(cell_counts),
            "top_cells": [{"cell_id": key, "count": value} for key, value in cell_counts.most_common(20)],
        },
        "models": model_rows,
        "group_family_models": group_model_rows,
        "feature_importance": feature_importance,
        "recommendation": recommendation,
        "interpretation": interpretation,
        "limits": [
            "Cross-validation is offline and does not prove official-evaluation improvement.",
            "Patch-family grouped holdout is stricter than random KFold, but it still uses the same descriptor definitions and simulator stack.",
            "Rows are deduplicated by exact gene values plus realized cell by default to reduce repeated-baseline leakage.",
            "The target is the current four hand-designed descriptors with fixed bins=6.",
        ],
    }
    json_path = output_dir / "descriptor_landing_learnability.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    write_csv(
        output_dir / "descriptor_landing_model_metrics.csv",
        model_rows + group_model_rows,
        [
            "cv_mode",
            "model",
            "fold_count",
            "exact_cell_accuracy_mean",
            "exact_cell_accuracy_std",
            "neighbor_l1_le_1_accuracy_mean",
            "neighbor_l1_le_1_accuracy_std",
            "neighbor_l1_le_2_accuracy_mean",
            "neighbor_l1_le_2_accuracy_std",
            "neighbor_linf_le_1_accuracy_mean",
            "neighbor_linf_le_1_accuracy_std",
            "mean_l1_cell_distance_mean",
            "mean_l1_cell_distance_std",
        ],
    )
    write_csv(output_dir / "descriptor_landing_feature_importance.csv", feature_importance, ["feature", "importance"])
    write_csv(
        output_dir / "descriptor_landing_cell_frequency.csv",
        [{"cell_id": key, "count": value} for key, value in cell_counts.most_common()],
        ["cell_id", "count"],
    )
    write_markdown(output_dir / "descriptor_landing_learnability.md", report)
    print({"json": str(json_path), "recommendation": recommendation, "best_model": best["model"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
