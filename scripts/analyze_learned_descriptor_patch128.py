"""Offline Patch128 audit for learned descriptor adoption.

This script compares the current 4D hand-written descriptor grid against a
learned latent descriptor proxy built from behavior evidence.  It is not the
final trajectory Transformer; it is the gate that decides whether replacing the
descriptor is justified and what data contract is still missing.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


DEFAULT_DATASET = "paper_notes/patch128_learned_descriptor_pivot/learned_descriptor_dataset.jsonl"
DEFAULT_OUTPUT_DIR = "paper_notes/patch128_learned_descriptor_pivot"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--latent-dim", type=int, default=8)
    parser.add_argument("--latent-cells", type=int, default=64)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=128)
    parser.add_argument("--pair-sample-cap", type=int, default=20000)
    parser.add_argument("--max-records", type=int, default=60000)
    parser.add_argument("--trees", type=int, default=96)
    return parser


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def matrix_from_dicts(dicts: list[dict[str, float]]) -> tuple[np.ndarray, list[str]]:
    vectorizer = DictVectorizer(sparse=False)
    x = vectorizer.fit_transform(dicts)
    return np.asarray(x, dtype=float), list(vectorizer.get_feature_names_out())


def normalize01(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    lo = np.min(x, axis=0)
    hi = np.max(x, axis=0)
    span = np.maximum(hi - lo, 1e-12)
    return (x - lo) / span


def learned_latent(rows: list[dict[str, Any]], latent_dim: int, latent_cells: int, seed: int) -> dict[str, Any]:
    behavior_dicts = [row.get("behavior_features") or row.get("value_features") or {} for row in rows]
    x_behavior, feature_names = matrix_from_dicts(behavior_dicts)
    if x_behavior.shape[1] == 0:
        raise ValueError("No behavior features available for learned descriptor audit.")
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_behavior)
    n_components = max(1, min(latent_dim, x_scaled.shape[0], x_scaled.shape[1]))
    pca = PCA(n_components=n_components, random_state=seed)
    z = pca.fit_transform(x_scaled)
    if z.shape[1] < latent_dim:
        z = np.pad(z, ((0, 0), (0, latent_dim - z.shape[1])), constant_values=0.0)
    z01 = normalize01(z)
    n_clusters = max(2, min(int(latent_cells), max(2, len(rows))))
    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=seed,
        batch_size=min(1024, max(16, len(rows))),
        n_init=10,
    )
    labels = kmeans.fit_predict(z01)
    return {
        "embedding": z01,
        "labels": np.asarray([f"ld_{int(label):03d}" for label in labels], dtype=object),
        "feature_count": len(feature_names),
        "explained_variance_ratio": [float(item) for item in pca.explained_variance_ratio_],
        "n_clusters": n_clusters,
    }


def entropy(labels: np.ndarray) -> tuple[float, float]:
    if len(labels) == 0:
        return 0.0, 0.0
    counts = np.asarray(list(Counter(labels.tolist()).values()), dtype=float)
    p = counts / max(1.0, float(counts.sum()))
    h = float(-np.sum(p * np.log(p + 1e-12)))
    h_norm = h / max(1e-12, math.log(len(counts))) if len(counts) > 1 else 0.0
    return h, h_norm


def archive_summary(labels: np.ndarray, quality: np.ndarray, official: np.ndarray | None, capacity: int) -> dict[str, Any]:
    grouped_quality: defaultdict[str, list[float]] = defaultdict(list)
    grouped_official: defaultdict[str, list[float]] = defaultdict(list)
    for index, label in enumerate(labels.tolist()):
        grouped_quality[str(label)].append(float(quality[index]))
        if official is not None and math.isfinite(float(official[index])):
            grouped_official[str(label)].append(float(official[index]))
    h, h_norm = entropy(labels)
    quality_elites = [max(values) for values in grouped_quality.values()]
    official_elites = [max(values) for values in grouped_official.values() if values]
    return {
        "capacity": int(capacity),
        "occupied": len(grouped_quality),
        "occupancy_ratio": len(grouped_quality) / max(1, int(capacity)),
        "entropy": h,
        "entropy_norm": h_norm,
        "mean_cell_size": len(labels) / max(1, len(grouped_quality)),
        "max_cell_size": max(Counter(labels.tolist()).values()) if len(labels) else 0,
        "quality_qd_sum": float(np.sum(quality_elites)) if quality_elites else 0.0,
        "quality_elite_mean": float(np.mean(quality_elites)) if quality_elites else 0.0,
        "official_qd_sum": float(np.sum(official_elites)) if official_elites else None,
        "official_elite_mean": float(np.mean(official_elites)) if official_elites else None,
    }


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        avg_rank = 0.5 * (start + end - 1) + 1.0
        ranks[order[start:end]] = avg_rank
        start = end
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) != len(y) or len(x) < 3:
        return None
    rx = rankdata(np.asarray(x, dtype=float))
    ry = rankdata(np.asarray(y, dtype=float))
    if float(np.std(rx)) <= 1e-12 or float(np.std(ry)) <= 1e-12:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    if len(y_true) < 2:
        return None
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if denom <= 1e-12:
        return None
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / denom)


def regression_cv(name: str, x: np.ndarray, y: np.ndarray, folds: int, seed: int, trees: int) -> dict[str, Any]:
    n_splits = max(2, min(folds, len(y)))
    pred = np.zeros_like(y, dtype=float)
    for fold, (train_idx, test_idx) in enumerate(
        KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(x),
        start=1,
    ):
        model = ExtraTreesRegressor(
            n_estimators=max(16, int(trees)),
            min_samples_leaf=2,
            random_state=seed + fold,
            n_jobs=-1,
        )
        model.fit(x[train_idx], y[train_idx])
        pred[test_idx] = model.predict(x[test_idx])
    return {
        "view": name,
        "folds": n_splits,
        "mae": float(np.mean(np.abs(y - pred))),
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "r2": r2_score(y, pred),
        "spearman": spearman(y, pred),
    }


def classification_cv(name: str, x: np.ndarray, labels: np.ndarray, folds: int, seed: int, trees: int) -> dict[str, Any]:
    n_splits = max(2, min(folds, len(labels)))
    pred = np.empty(len(labels), dtype=object)
    for fold, (train_idx, test_idx) in enumerate(
        KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(x),
        start=1,
    ):
        y_train = labels[train_idx]
        counts = Counter(y_train.tolist())
        if len(counts) < 2:
            majority = counts.most_common(1)[0][0]
            pred[test_idx] = majority
            continue
        model = ExtraTreesClassifier(
            n_estimators=max(16, int(trees)),
            min_samples_leaf=2,
            random_state=seed + 100 + fold,
            n_jobs=-1,
        )
        model.fit(x[train_idx], y_train)
        pred[test_idx] = model.predict(x[test_idx])
    return {
        "view": name,
        "folds": n_splits,
        "exact_accuracy": float(np.mean(pred == labels)),
        "unique_labels": int(len(set(labels.tolist()))),
        "majority_baseline": float(Counter(labels.tolist()).most_common(1)[0][1] / len(labels)),
    }


def reversal_rate(labels: np.ndarray, quality: np.ndarray, official: np.ndarray, sample_cap: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    grouped: defaultdict[str, list[int]] = defaultdict(list)
    for index, label in enumerate(labels.tolist()):
        if math.isfinite(float(official[index])):
            grouped[str(label)].append(index)
    pairs: list[tuple[int, int]] = []
    for indices in grouped.values():
        if len(indices) < 2:
            continue
        for left_pos, left in enumerate(indices):
            for right in indices[left_pos + 1 :]:
                pairs.append((left, right))
    if len(pairs) > sample_cap:
        selected = rng.choice(len(pairs), size=sample_cap, replace=False)
        pairs = [pairs[int(item)] for item in selected]
    reversals = 0
    usable = 0
    for left, right in pairs:
        dq = float(quality[left] - quality[right])
        do = float(official[left] - official[right])
        if abs(dq) <= 1e-12 or abs(do) <= 1e-12:
            continue
        usable += 1
        if dq * do < 0.0:
            reversals += 1
    return {
        "usable_pairs": usable,
        "sampled_pairs": len(pairs),
        "ranking_reversal_rate": (reversals / usable) if usable else None,
    }


def decision(old_metrics: dict[str, Any], learned_metrics: dict[str, Any], trajectory_coverage: float) -> dict[str, Any]:
    old_reg = old_metrics["official_regression"]
    learned_reg = learned_metrics["official_regression"]
    old_mae = float(old_reg["mae"])
    learned_mae = float(learned_reg["mae"])
    old_rev = old_metrics["official_ranking_reversal"]["ranking_reversal_rate"]
    learned_rev = learned_metrics["official_ranking_reversal"]["ranking_reversal_rate"]
    landing_old = float(old_metrics["landing_predictability"]["exact_accuracy"])
    landing_learned = float(learned_metrics["landing_predictability"]["exact_accuracy"])
    mae_gain = (old_mae - learned_mae) / max(1e-12, old_mae)
    reversal_gain = None if old_rev is None or learned_rev is None else float(old_rev - learned_rev)
    return {
        "adopt_now": False,
        "adopt_phase": "A: dataset contract + offline learned latent audit",
        "replace_online_archive_now": False,
        "rationale": [
            "Learned descriptor direction is adopted, but the final trajectory encoder is gated on persisted rollout coverage.",
            "The online archive should only switch after latent descriptors improve official-score calibration and do not reduce landing predictability.",
            "Structure-conditioned policy branches and topology-conditioned MARL are downstream phases after the descriptor audit passes.",
        ],
        "thresholds": {
            "trajectory_coverage_for_final_encoder": 0.25,
            "minimum_official_mae_gain": 0.05,
            "minimum_landing_accuracy_ratio": 0.90,
            "preferred_reversal_rate_reduction": 0.02,
        },
        "observed": {
            "trajectory_coverage": trajectory_coverage,
            "official_mae_gain": mae_gain,
            "landing_accuracy_ratio": landing_learned / max(1e-12, landing_old),
            "ranking_reversal_gain": reversal_gain,
        },
        "passes_offline_gate": bool(
            trajectory_coverage >= 0.25
            and mae_gain >= 0.05
            and landing_learned >= 0.90 * landing_old
            and (reversal_gain is None or reversal_gain >= 0.02)
        ),
    }


def main() -> int:
    args = build_argparser().parse_args()
    root = Path.cwd()
    dataset_path = root / args.dataset
    rows = read_jsonl(dataset_path)
    raw_record_count = len(rows)
    if args.max_records and len(rows) > args.max_records:
        rng = np.random.default_rng(args.seed)
        indices = np.sort(rng.choice(len(rows), size=int(args.max_records), replace=False))
        rows = [rows[int(index)] for index in indices]
    if len(rows) < 8:
        raise SystemExit(f"Need at least 8 rows for Patch128 audit, got {len(rows)}.")
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    quality = np.asarray([float(row.get("quality", 0.0)) for row in rows], dtype=float)
    official = np.asarray(
        [
            float(row.get("official_score"))
            if row.get("official_score") is not None
            else float("nan")
            for row in rows
        ],
        dtype=float,
    )
    official_mask = np.isfinite(official)
    descriptor = np.asarray([row["descriptor_values"] for row in rows], dtype=float)
    old_labels = np.asarray([row["descriptor_cell_id"] for row in rows], dtype=object)
    gene_x, gene_feature_names = matrix_from_dicts([row.get("value_features") or {} for row in rows])
    latent = learned_latent(rows, args.latent_dim, args.latent_cells, args.seed)
    z = np.asarray(latent["embedding"], dtype=float)
    learned_labels = np.asarray(latent["labels"], dtype=object)

    if int(np.sum(official_mask)) < 8:
        raise SystemExit("Need at least 8 official-score rows for the Patch128 descriptor audit.")

    old_official_reg = regression_cv(
        "old_4d_descriptor",
        descriptor[official_mask],
        official[official_mask],
        args.folds,
        args.seed,
        args.trees,
    )
    learned_official_reg = regression_cv(
        "learned_latent_descriptor_proxy",
        z[official_mask],
        official[official_mask],
        args.folds,
        args.seed + 10,
        args.trees,
    )
    gene_official_reg = regression_cv(
        "gene_features_reference",
        gene_x[official_mask],
        official[official_mask],
        args.folds,
        args.seed + 20,
        args.trees,
    )
    old_quality_reg = regression_cv(
        "old_4d_descriptor",
        descriptor,
        quality,
        args.folds,
        args.seed + 30,
        args.trees,
    )
    learned_quality_reg = regression_cv(
        "learned_latent_descriptor_proxy",
        z,
        quality,
        args.folds,
        args.seed + 40,
        args.trees,
    )

    old_metrics = {
        "archive": archive_summary(old_labels, quality, official, capacity=6**4),
        "official_regression": old_official_reg,
        "quality_regression": old_quality_reg,
        "landing_predictability": classification_cv(
            "gene_to_old_4d_cell", gene_x, old_labels, args.folds, args.seed + 50, args.trees
        ),
        "official_ranking_reversal": reversal_rate(
            old_labels, quality, official, args.pair_sample_cap, args.seed + 60
        ),
    }
    learned_metrics = {
        "archive": archive_summary(learned_labels, quality, official, capacity=latent["n_clusters"]),
        "official_regression": learned_official_reg,
        "quality_regression": learned_quality_reg,
        "landing_predictability": classification_cv(
            "gene_to_learned_latent_cell", gene_x, learned_labels, args.folds, args.seed + 70, args.trees
        ),
        "official_ranking_reversal": reversal_rate(
            learned_labels, quality, official, args.pair_sample_cap, args.seed + 80
        ),
    }
    trajectory_coverage = float(np.mean([bool(row.get("trajectory_available")) for row in rows]))
    report = {
        "schema": "md_qd_swarm_patch128_learned_descriptor_audit_v1",
        "dataset": str(dataset_path),
        "raw_record_count": raw_record_count,
        "record_count": len(rows),
        "sampled": bool(raw_record_count != len(rows)),
        "max_records": int(args.max_records),
        "trees": int(args.trees),
        "official_score_count": int(np.sum(official_mask)),
        "trajectory_coverage": trajectory_coverage,
        "gene_feature_count": len(gene_feature_names),
        "learned_latent": {
            "latent_dim": int(args.latent_dim),
            "latent_cells": int(latent["n_clusters"]),
            "behavior_feature_count": int(latent["feature_count"]),
            "explained_variance_ratio": latent["explained_variance_ratio"],
        },
        "old_descriptor": old_metrics,
        "learned_descriptor_proxy": learned_metrics,
        "gene_reference": {
            "official_regression": gene_official_reg,
        },
        "decision": decision(old_metrics, learned_metrics, trajectory_coverage),
    }
    report_path = output_dir / "learned_descriptor_audit.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    md_lines = [
        "# Patch128 Learned Descriptor Offline Audit",
        "",
        f"- Records: {len(rows)}",
        f"- Official-score rows: {int(np.sum(official_mask))}",
        f"- Trajectory coverage: {trajectory_coverage:.4f}",
        f"- Learned latent cells: {latent['n_clusters']}",
        f"- Behavior features: {latent['feature_count']}",
        "",
        "## Old 4D Descriptor",
        f"- Occupied cells: {old_metrics['archive']['occupied']} / {old_metrics['archive']['capacity']}",
        f"- Entropy norm: {old_metrics['archive']['entropy_norm']:.4f}",
        f"- Official MAE: {old_official_reg['mae']:.6f}",
        f"- Landing accuracy: {old_metrics['landing_predictability']['exact_accuracy']:.4f}",
        f"- Ranking reversal: {old_metrics['official_ranking_reversal']['ranking_reversal_rate']}",
        "",
        "## Learned Descriptor Proxy",
        f"- Occupied cells: {learned_metrics['archive']['occupied']} / {learned_metrics['archive']['capacity']}",
        f"- Entropy norm: {learned_metrics['archive']['entropy_norm']:.4f}",
        f"- Official MAE: {learned_official_reg['mae']:.6f}",
        f"- Landing accuracy: {learned_metrics['landing_predictability']['exact_accuracy']:.4f}",
        f"- Ranking reversal: {learned_metrics['official_ranking_reversal']['ranking_reversal_rate']}",
        "",
        "## Decision",
        f"- Replace online archive now: {report['decision']['replace_online_archive_now']}",
        f"- Passes offline gate: {report['decision']['passes_offline_gate']}",
        f"- Adopt phase: {report['decision']['adopt_phase']}",
        "",
    ]
    (output_dir / "learned_descriptor_audit.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
