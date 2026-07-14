"""Patch204 AutoQD-style descriptor legitimacy audit.

This is a retrospective audit over real RL rollout records. It does not train a
new policy and it does not feed descriptor targets into the actor. The question
is whether hand-crafted descriptor cells are structured in a non-descriptor
behavior embedding, or whether the archive is being asked to organize behavior
along axes that the current executor does not actually realize.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_GLOBS = [
    "results/patch192_per_agent_gene_executor_smoke/patch195_component_novelty_b72_s23140[1-3]/evaluations.jsonl",
    "results/patch192_per_agent_gene_executor_smoke/patch201_archive_cell_novelty_b72_s23140[1-3]/evaluations.jsonl",
    "results/patch192_per_agent_gene_executor_smoke/patch202_patch195_fixed_b72_10seed_s2314*/evaluations.jsonl",
]

DESCRIPTOR_NAMES = {
    "formation_compactness",
    "search_dispersion",
    "communication_load",
    "path_aggressiveness",
}

DIRECT_DESCRIPTOR_ALIASES = {
    "formation_error",
    "runtime_message_density",
}

BEHAVIOR_FEATURES = [
    ("metrics", "success_rate"),
    ("metrics", "coverage_rate"),
    ("metrics", "constraint_violation"),
    ("metrics", "generalization_score"),
    ("metrics", "evaluation_cost"),
    ("metrics", "episode_return"),
    ("metrics", "completion_time"),
    ("metrics", "path_cost"),
    ("metrics", "vmas_targets_covered"),
    ("metrics", "vmas_n_targets"),
    ("metrics", "communication_runtime_neighbor_count_mean"),
    ("metrics", "min_pairwise_distance"),
    ("variance_dashboard", "per_agent_contribution_variance"),
    ("variance_dashboard", "per_step_action_variance_mean"),
    ("variance_dashboard", "per_step_action_variance_max"),
    ("variance_dashboard", "reward_variance"),
    ("variance_dashboard", "role_future_mi_proxy"),
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-glob", action="append", default=None)
    parser.add_argument("--output-dir", default="paper_notes/patch204_autoqd_descriptor_audit_2026-06-23")
    parser.add_argument("--bins", default="3,4,6")
    parser.add_argument("--knn-k", type=int, default=5)
    return parser


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _descriptor(record: dict[str, Any]) -> tuple[float, ...]:
    values = ((record.get("descriptor") or {}).get("values") or record.get("descriptor_values") or [])
    if not values:
        raise ValueError(f"record lacks descriptor values: {record.get('candidate_id')}")
    return tuple(float(x) for x in values)


def _expected_descriptor(record: dict[str, Any]) -> tuple[float, ...]:
    values = ((record.get("expected_descriptor") or {}).get("values") or [])
    return tuple(float(x) for x in values)


def _gene(record: dict[str, Any]) -> tuple[float, ...]:
    values = ((record.get("gene") or {}).get("values") or [])
    return tuple(float(x) for x in values)


def _run_id_from_path(path: Path) -> str:
    return path.parent.name


def _family_from_run(run_id: str) -> str:
    if run_id.startswith("patch195_"):
        return "patch195_recent_memory"
    if run_id.startswith("patch201_"):
        return "patch201_archive_cell"
    if run_id.startswith("patch202_"):
        return "patch202_patch195_10seed"
    return "other"


def _quality(record: dict[str, Any]) -> float:
    if "quality" in record:
        return float(record["quality"])
    metrics = record.get("metrics") or {}
    return float(metrics.get("success_rate", 0.0)) + 0.35 * float(metrics.get("coverage_rate", 0.0))


def _cell_id(descriptor: tuple[float, ...], bins: int) -> tuple[int, ...]:
    return tuple(int(max(0, min(bins - 1, value * bins))) for value in descriptor)


def _label_ids(cells: list[tuple[int, ...]]) -> np.ndarray:
    lookup: dict[tuple[int, ...], int] = {}
    labels = []
    for cell in cells:
        if cell not in lookup:
            lookup[cell] = len(lookup)
        labels.append(lookup[cell])
    return np.asarray(labels, dtype=int)


def _standardize(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return matrix
    mean = np.mean(matrix, axis=0)
    std = np.std(matrix, axis=0)
    std = np.where(std <= 1e-12, 1.0, std)
    values = (matrix - mean) / std
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def _pairwise_distances(matrix: np.ndarray) -> np.ndarray:
    n = len(matrix)
    distances = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            value = float(np.linalg.norm(matrix[i] - matrix[j]))
            distances[i, j] = value
            distances[j, i] = value
    return distances


def _mean_pairwise(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _silhouette_score(matrix: np.ndarray, labels: np.ndarray) -> float:
    n = len(matrix)
    unique = sorted(set(int(x) for x in labels))
    if n < 3 or len(unique) < 2:
        return 0.0
    distances = _pairwise_distances(matrix)
    scores = []
    for i in range(n):
        same = [j for j in range(n) if labels[j] == labels[i] and j != i]
        if same:
            a = float(np.mean([distances[i, j] for j in same]))
        else:
            a = 0.0
        other_means = []
        for label in unique:
            if label == labels[i]:
                continue
            members = [j for j in range(n) if labels[j] == label]
            if members:
                other_means.append(float(np.mean([distances[i, j] for j in members])))
        b = min(other_means) if other_means else 0.0
        denom = max(a, b)
        scores.append((b - a) / denom if denom > 1e-12 else 0.0)
    return float(np.mean(scores))


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[order[j]] == values[order[i]]:
            j += 1
        rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = rank
        i = j
    return ranks


def _spearman(a: list[float], b: list[float]) -> float:
    if len(a) < 3 or len(a) != len(b):
        return 0.0
    ar = _rankdata(np.asarray(a, dtype=float))
    br = _rankdata(np.asarray(b, dtype=float))
    ar = ar - float(np.mean(ar))
    br = br - float(np.mean(br))
    denom = float(np.linalg.norm(ar) * np.linalg.norm(br))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(ar, br) / denom)


def _neighbor_metrics(matrix: np.ndarray, descriptors: np.ndarray, cells: list[tuple[int, ...]], k: int) -> dict[str, float]:
    n = len(matrix)
    if n < 3:
        return {
            "one_nn_same_cell": 0.0,
            "same_cell_random_baseline": 0.0,
            "one_nn_same_cell_enrichment": 0.0,
            "knn_descriptor_distance_mean": 0.0,
            "random_descriptor_distance_mean": 0.0,
            "neighbor_descriptor_distance_ratio": 0.0,
            "behavior_descriptor_spearman": 0.0,
        }
    emb_dist = _pairwise_distances(matrix)
    desc_dist = _pairwise_distances(descriptors)
    labels = _label_ids(cells)
    same_counts = []
    knn_desc = []
    nearest_same = []
    nearest_count = max(1, min(int(k), n - 1))
    for i in range(n):
        order = [j for j in np.argsort(emb_dist[i]) if j != i]
        nearest = order[0]
        nearest_same.append(float(labels[nearest] == labels[i]))
        for j in order[:nearest_count]:
            same_counts.append(float(labels[j] == labels[i]))
            knn_desc.append(float(desc_dist[i, j]))
    random_same = []
    random_desc = []
    behavior_pairs = []
    descriptor_pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            random_same.append(float(labels[i] == labels[j]))
            random_desc.append(float(desc_dist[i, j]))
            behavior_pairs.append(float(emb_dist[i, j]))
            descriptor_pairs.append(float(desc_dist[i, j]))
    same_cell_random = _mean_pairwise(random_same)
    one_nn_same = _mean_pairwise(nearest_same)
    random_descriptor = _mean_pairwise(random_desc)
    knn_descriptor = _mean_pairwise(knn_desc)
    return {
        "one_nn_same_cell": one_nn_same,
        "same_cell_random_baseline": same_cell_random,
        "one_nn_same_cell_enrichment": one_nn_same / same_cell_random if same_cell_random > 1e-12 else 0.0,
        "knn_descriptor_distance_mean": knn_descriptor,
        "random_descriptor_distance_mean": random_descriptor,
        "neighbor_descriptor_distance_ratio": knn_descriptor / random_descriptor if random_descriptor > 1e-12 else 0.0,
        "behavior_descriptor_spearman": _spearman(behavior_pairs, descriptor_pairs),
    }


def _within_between_ratio(matrix: np.ndarray, cells: list[tuple[int, ...]]) -> dict[str, float]:
    n = len(matrix)
    if n < 3:
        return {"within_cell_distance_mean": 0.0, "between_cell_distance_mean": 0.0, "within_between_ratio": 0.0}
    labels = _label_ids(cells)
    distances = _pairwise_distances(matrix)
    within = []
    between = []
    for i in range(n):
        for j in range(i + 1, n):
            if labels[i] == labels[j]:
                within.append(float(distances[i, j]))
            else:
                between.append(float(distances[i, j]))
    within_mean = _mean_pairwise(within)
    between_mean = _mean_pairwise(between)
    return {
        "within_cell_distance_mean": within_mean,
        "between_cell_distance_mean": between_mean,
        "within_between_ratio": within_mean / between_mean if between_mean > 1e-12 else 0.0,
    }


def _get_nested(record: dict[str, Any], section: str, key: str) -> float:
    value = (record.get(section) or {}).get(key, 0.0)
    if value is None:
        return 0.0
    return float(value)


def _feature_matrix(records: list[dict[str, Any]], embedding: str) -> tuple[np.ndarray, list[str]]:
    if embedding == "behavior_no_descriptor":
        names = [f"{section}.{key}" for section, key in BEHAVIOR_FEATURES]
        rows = [[_get_nested(record, section, key) for section, key in BEHAVIOR_FEATURES] for record in records]
        return _standardize(np.asarray(rows, dtype=float)), names
    if embedding == "gene":
        rows = [_gene(record) for record in records]
        return _standardize(np.asarray(rows, dtype=float)), [f"gene_{i}" for i in range(len(rows[0]) if rows else 0)]
    if embedding == "expected_descriptor":
        rows = [_expected_descriptor(record) for record in records]
        return _standardize(np.asarray(rows, dtype=float)), [f"expected_descriptor_{i}" for i in range(len(rows[0]) if rows else 0)]
    if embedding == "descriptor_positive_control":
        rows = [_descriptor(record) for record in records]
        return _standardize(np.asarray(rows, dtype=float)), [f"descriptor_{i}" for i in range(len(rows[0]) if rows else 0)]
    raise ValueError(f"unknown embedding: {embedding}")


def _audit_contract(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "records": int(len(records)),
        "uses_rl_policy_true": int(sum(1 for row in records if row.get("uses_rl_policy") is True)),
        "uses_analytic_trajectory_false": int(sum(1 for row in records if row.get("uses_analytic_trajectory") is False)),
        "uses_handwritten_controller_false": int(sum(1 for row in records if row.get("uses_handwritten_controller") is False)),
        "policy_input_excludes_descriptor_target": int(
            sum(1 for row in records if row.get("policy_input_contains_descriptor_target") is False)
        ),
    }


def _load_records(patterns: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pattern in patterns:
        for path_text in sorted(glob.glob(str(ROOT / pattern))):
            path = Path(path_text)
            run_id = _run_id_from_path(path)
            for index, record in enumerate(_read_jsonl(path)):
                item = dict(record)
                item["_source_path"] = str(path)
                item["_run_id"] = run_id
                item["_family"] = _family_from_run(run_id)
                item["_row_index"] = index
                item["_descriptor"] = _descriptor(item)
                item["_quality"] = _quality(item)
                rows.append(item)
    return rows


def _interpret(row: dict[str, Any]) -> str:
    if row["embedding"] != "behavior_no_descriptor":
        return "control"
    if (
        float(row["silhouette"]) >= 0.10
        and float(row["one_nn_same_cell_enrichment"]) >= 1.35
        and float(row["neighbor_descriptor_distance_ratio"]) <= 0.85
    ):
        return "structured"
    if float(row["silhouette"]) <= 0.03 or float(row["one_nn_same_cell_enrichment"]) < 1.15:
        return "weak"
    return "mixed"


def _summarize_group(
    *,
    records: list[dict[str, Any]],
    bins: int,
    embedding: str,
    family: str,
    run_id: str,
    knn_k: int,
) -> dict[str, Any]:
    descriptors = np.asarray([row["_descriptor"] for row in records], dtype=float)
    cells = [_cell_id(tuple(row["_descriptor"]), bins) for row in records]
    matrix, feature_names = _feature_matrix(records, embedding)
    labels = _label_ids(cells)
    result: dict[str, Any] = {
        "family": family,
        "run_id": run_id,
        "bins": int(bins),
        "embedding": embedding,
        "records": int(len(records)),
        "features": int(len(feature_names)),
        "cells": int(len(set(cells))),
        "quality_mean": float(np.mean([row["_quality"] for row in records])) if records else 0.0,
        "expected_l2_mean": float(np.mean([float(row.get("expected_l2", 0.0)) for row in records])) if records else 0.0,
        "silhouette": _silhouette_score(matrix, labels),
    }
    result.update(_within_between_ratio(matrix, cells))
    result.update(_neighbor_metrics(matrix, descriptors, cells, knn_k))
    result["interpretation"] = _interpret(result)
    return result


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["family"]), int(row["bins"]), str(row["embedding"]))
        grouped.setdefault(key, []).append(row)
    out = []
    metric_keys = [
        "records",
        "cells",
        "quality_mean",
        "expected_l2_mean",
        "silhouette",
        "within_between_ratio",
        "one_nn_same_cell",
        "same_cell_random_baseline",
        "one_nn_same_cell_enrichment",
        "neighbor_descriptor_distance_ratio",
        "behavior_descriptor_spearman",
    ]
    for (family, bins, embedding), items in sorted(grouped.items()):
        row: dict[str, Any] = {
            "family": family,
            "bins": bins,
            "embedding": embedding,
            "runs": len(items),
        }
        for key in metric_keys:
            row[f"mean_{key}"] = float(np.mean([float(item.get(key, 0.0)) for item in items]))
            row[f"median_{key}"] = float(np.median([float(item.get(key, 0.0)) for item in items]))
        weak_count = sum(1 for item in items if item.get("interpretation") == "weak")
        mixed_count = sum(1 for item in items if item.get("interpretation") == "mixed")
        structured_count = sum(1 for item in items if item.get("interpretation") == "structured")
        row["weak_runs"] = weak_count
        row["mixed_runs"] = mixed_count
        row["structured_runs"] = structured_count
        out.append(row)
    return out


def _corrcoef_safe(matrix: np.ndarray) -> np.ndarray:
    if matrix.shape[0] < 2 or matrix.shape[1] < 1:
        return np.zeros((matrix.shape[1], matrix.shape[1]), dtype=float)
    centered = matrix - np.mean(matrix, axis=0)
    std = np.std(centered, axis=0)
    std = np.where(std <= 1e-12, 1.0, std)
    normalized = centered / std
    return np.corrcoef(normalized, rowvar=False)


def _descriptor_audit(records: list[dict[str, Any]]) -> dict[str, Any]:
    descriptor_names = ((records[0].get("descriptor") or {}).get("names") or []) if records else []
    realized = np.asarray([row["_descriptor"] for row in records], dtype=float)
    expected = np.asarray([_expected_descriptor(row) for row in records], dtype=float)
    corr = _corrcoef_safe(realized)
    ranges = []
    for idx, name in enumerate(descriptor_names):
        expected_range = float(np.max(expected[:, idx]) - np.min(expected[:, idx])) if len(expected) else 0.0
        realized_range = float(np.max(realized[:, idx]) - np.min(realized[:, idx])) if len(realized) else 0.0
        ranges.append(
            {
                "name": name,
                "expected_min": float(np.min(expected[:, idx])) if len(expected) else 0.0,
                "expected_max": float(np.max(expected[:, idx])) if len(expected) else 0.0,
                "expected_range": expected_range,
                "realized_min": float(np.min(realized[:, idx])) if len(realized) else 0.0,
                "realized_max": float(np.max(realized[:, idx])) if len(realized) else 0.0,
                "realized_range": realized_range,
                "realized_expected_range_ratio": realized_range / expected_range if expected_range > 1e-12 else 0.0,
            }
        )
    corr_rows = []
    for i, left in enumerate(descriptor_names):
        for j, right in enumerate(descriptor_names):
            corr_rows.append({"left": left, "right": right, "corr": float(corr[i, j])})
    return {
        "descriptor_names": descriptor_names,
        "realized_corr_matrix": corr.tolist(),
        "realized_corr_rows": corr_rows,
        "expected_vs_realized_ranges": ranges,
    }


def _pca_audit(records: list[dict[str, Any]]) -> dict[str, Any]:
    matrix, feature_names = _feature_matrix(records, "behavior_no_descriptor")
    if len(records) < 2 or matrix.shape[1] < 1:
        return {"feature_names": feature_names, "components": [], "effective_dims_90": 0, "effective_dims_95": 0}
    _, singular_values, vt = np.linalg.svd(matrix, full_matrices=False)
    variance = singular_values ** 2
    total = float(np.sum(variance))
    explained = variance / total if total > 1e-12 else np.zeros_like(variance)
    cumulative = np.cumsum(explained)
    components = []
    for idx, ratio in enumerate(explained[: min(8, len(explained))]):
        loading = vt[idx]
        top = sorted(
            [
                {
                    "feature": feature_names[j],
                    "loading": float(loading[j]),
                    "abs_loading": float(abs(loading[j])),
                }
                for j in range(len(feature_names))
            ],
            key=lambda item: item["abs_loading"],
            reverse=True,
        )[:6]
        components.append(
            {
                "pc": int(idx + 1),
                "explained_variance_ratio": float(ratio),
                "cumulative_variance_ratio": float(cumulative[idx]),
                "top_loadings": top,
            }
        )
    return {
        "feature_names": feature_names,
        "components": components,
        "effective_dims_90": int(np.searchsorted(cumulative, 0.90) + 1) if len(cumulative) else 0,
        "effective_dims_95": int(np.searchsorted(cumulative, 0.95) + 1) if len(cumulative) else 0,
    }


def _metric_corr(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = [
        "coverage_rate",
        "vmas_targets_covered",
        "communication_runtime_neighbor_count_mean",
        "min_pairwise_distance",
        "episode_return",
        "path_cost",
    ]
    descriptor_names = ((records[0].get("descriptor") or {}).get("names") or []) if records else []
    desc = np.asarray([row["_descriptor"] for row in records], dtype=float)
    rows = []
    for key in keys:
        values = np.asarray([(row.get("metrics") or {}).get(key, 0.0) for row in records], dtype=float)
        for idx, name in enumerate(descriptor_names):
            corr = _spearman(list(values), list(desc[:, idx])) if len(records) else 0.0
            rows.append({"metric": key, "descriptor": name, "spearman": float(corr)})
    gene = np.asarray([_gene(row) for row in records], dtype=float)
    gene_names = ((records[0].get("gene") or {}).get("names") or []) if records else []
    for g_idx, g_name in enumerate(gene_names):
        for d_idx, d_name in enumerate(descriptor_names):
            rows.append(
                {
                    "metric": f"gene.{g_name}",
                    "descriptor": d_name,
                    "spearman": _spearman(list(gene[:, g_idx]), list(desc[:, d_idx])) if len(records) else 0.0,
                }
            )
    return rows


def _markdown_report(contract: dict[str, Any], aggregate_rows: list[dict[str, Any]], detail_rows: list[dict[str, Any]]) -> str:
    return _markdown_report_full(contract, aggregate_rows, detail_rows, descriptor_audit={}, pca_audit={}, metric_corr=[])


def _markdown_report_full(
    contract: dict[str, Any],
    aggregate_rows: list[dict[str, Any]],
    detail_rows: list[dict[str, Any]],
    descriptor_audit: dict[str, Any],
    pca_audit: dict[str, Any],
    metric_corr: list[dict[str, Any]],
) -> str:
    behavior_rows = [row for row in aggregate_rows if row["embedding"] == "behavior_no_descriptor"]
    descriptor_rows = [row for row in aggregate_rows if row["embedding"] == "descriptor_positive_control"]
    lines = [
        "# Patch204 AutoQD-style descriptor legitimacy audit",
        "",
        "This audit uses only real RL rollout records and keeps descriptor targets out of the actor.",
        "",
        "## Contract",
        "",
        "```text",
        f"records = {contract['records']}",
        f"uses_rl_policy_true = {contract['uses_rl_policy_true']}",
        f"uses_analytic_trajectory_false = {contract['uses_analytic_trajectory_false']}",
        f"uses_handwritten_controller_false = {contract['uses_handwritten_controller_false']}",
        f"policy_input_excludes_descriptor_target = {contract['policy_input_excludes_descriptor_target']}",
        "```",
        "",
        "## Main audit: behavior_no_descriptor",
        "",
        "| Family | Bins | Runs | Mean silhouette | Mean 1NN enrichment | Mean neighbor descriptor ratio | Weak/Mixed/Structured |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in behavior_rows:
        lines.append(
            "| {family} | {bins} | {runs} | {mean_silhouette:.4f} | {mean_one_nn_same_cell_enrichment:.4f} | "
            "{mean_neighbor_descriptor_distance_ratio:.4f} | {weak_runs}/{mixed_runs}/{structured_runs} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Positive control: descriptor embedding",
            "",
            "| Family | Bins | Runs | Mean silhouette | Mean 1NN enrichment | Mean neighbor descriptor ratio |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in descriptor_rows:
        lines.append(
            "| {family} | {bins} | {runs} | {mean_silhouette:.4f} | {mean_one_nn_same_cell_enrichment:.4f} | "
            "{mean_neighbor_descriptor_distance_ratio:.4f} |".format(**row)
        )
    weak = sum(1 for row in detail_rows if row["embedding"] == "behavior_no_descriptor" and row["interpretation"] == "weak")
    mixed = sum(1 for row in detail_rows if row["embedding"] == "behavior_no_descriptor" and row["interpretation"] == "mixed")
    structured = sum(1 for row in detail_rows if row["embedding"] == "behavior_no_descriptor" and row["interpretation"] == "structured")
    lines.extend(
        [
            "",
            "## Descriptor redundancy",
            "",
            "| Left | Right | Corr |",
            "|---|---|---:|",
        ]
    )
    for row in descriptor_audit.get("realized_corr_rows", []):
        if row["left"] < row["right"]:
            lines.append("| {left} | {right} | {corr:.4f} |".format(**row))
    lines.extend(
        [
            "",
            "## Expected vs realized range",
            "",
            "| Descriptor | Expected range | Realized range | Ratio |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in descriptor_audit.get("expected_vs_realized_ranges", []):
        lines.append(
            "| {name} | {expected_range:.4f} | {realized_range:.4f} | {realized_expected_range_ratio:.4f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Behavior PCA",
            "",
            f"Effective dims for 90% variance: `{pca_audit.get('effective_dims_90', 0)}`.",
            "",
            "| PC | Explained | Cumulative | Top loading |",
            "|---:|---:|---:|---|",
        ]
    )
    for row in pca_audit.get("components", [])[:6]:
        top = row.get("top_loadings", [{}])[0]
        lines.append(
            "| {pc} | {explained_variance_ratio:.4f} | {cumulative_variance_ratio:.4f} | {feature} ({loading:.4f}) |".format(
                pc=row["pc"],
                explained_variance_ratio=row["explained_variance_ratio"],
                cumulative_variance_ratio=row["cumulative_variance_ratio"],
                feature=top.get("feature", "-"),
                loading=top.get("loading", 0.0),
            )
        )
    comm_rows = [
        row
        for row in metric_corr
        if row["metric"] in {"communication_runtime_neighbor_count_mean", "coverage_rate", "vmas_targets_covered"}
    ]
    lines.extend(
        [
            "",
            "## Key metric-descriptor Spearman",
            "",
            "| Metric | Descriptor | Spearman |",
            "|---|---|---:|",
        ]
    )
    for row in comm_rows:
        lines.append("| {metric} | {descriptor} | {spearman:.4f} |".format(**row))
    lines.extend(
        [
            "",
            "## Decision",
            "",
            "```text",
            f"behavior_no_descriptor weak/mixed/structured = {weak}/{mixed}/{structured}",
            "If behavior_no_descriptor is weak while descriptor_positive_control is strong,",
            "the hand descriptor is geometrically valid by construction but weakly reflected in the available non-descriptor behavior summaries.",
            "That means the next fix should target descriptor/gene/behavior mapping, not another scalar reward-weight sweep.",
            "",
            "This audit can prune or challenge descriptor axes, but it does not license task-quality leakage.",
            "Do not promote communication_load x coverage_rate or communication_load x targets_covered to formal archive axes.",
            "coverage_rate / targets_covered remain quality and diagnostic projections only.",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = build_argparser().parse_args()
    patterns = args.input_glob or DEFAULT_GLOBS
    bins_values = [int(item.strip()) for item in str(args.bins).split(",") if item.strip()]
    records = _load_records(patterns)
    if not records:
        raise RuntimeError("no records matched Patch204 input globs")
    contract = _audit_contract(records)
    if not (
        contract["records"]
        == contract["uses_rl_policy_true"]
        == contract["uses_analytic_trajectory_false"]
        == contract["uses_handwritten_controller_false"]
        == contract["policy_input_excludes_descriptor_target"]
    ):
        raise RuntimeError(f"contract failed; refusing descriptor audit over mixed/non-RL records: {contract}")

    by_run: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in records:
        by_run.setdefault((row["_family"], row["_run_id"]), []).append(row)

    detail_rows = []
    embeddings = ["behavior_no_descriptor", "gene", "expected_descriptor", "descriptor_positive_control"]
    for (family, run_id), rows in sorted(by_run.items()):
        for bins in bins_values:
            for embedding in embeddings:
                detail_rows.append(
                    _summarize_group(
                        records=rows,
                        bins=bins,
                        embedding=embedding,
                        family=family,
                        run_id=run_id,
                        knn_k=int(args.knn_k),
                    )
                )

    aggregate_rows = _aggregate(detail_rows)
    descriptor_audit = _descriptor_audit(records)
    pca_audit = _pca_audit(records)
    metric_corr = _metric_corr(records)
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "md_qd_swarm_patch204_autoqd_descriptor_audit_v1",
        "description": "AutoQD-style descriptor legitimacy audit over real RL rollout records.",
        "input_patterns": patterns,
        "contract": contract,
        "behavior_features": [f"{section}.{key}" for section, key in BEHAVIOR_FEATURES],
        "excluded_direct_descriptor_names": sorted(DESCRIPTOR_NAMES | DIRECT_DESCRIPTOR_ALIASES),
        "detail": detail_rows,
        "aggregate": aggregate_rows,
        "descriptor_audit": descriptor_audit,
        "pca_audit": pca_audit,
        "metric_descriptor_spearman": metric_corr,
    }
    _write_json(output_dir / "patch204_autoqd_descriptor_audit.json", payload)
    _write_csv(output_dir / "detail_by_run.csv", detail_rows)
    _write_csv(output_dir / "aggregate.csv", aggregate_rows)
    _write_csv(output_dir / "descriptor_corr.csv", descriptor_audit["realized_corr_rows"])
    _write_csv(output_dir / "expected_realized_ranges.csv", descriptor_audit["expected_vs_realized_ranges"])
    _write_csv(output_dir / "metric_descriptor_spearman.csv", metric_corr)
    pca_rows = []
    for component in pca_audit.get("components", []):
        for loading in component.get("top_loadings", []):
            pca_rows.append(
                {
                    "pc": component["pc"],
                    "explained_variance_ratio": component["explained_variance_ratio"],
                    "cumulative_variance_ratio": component["cumulative_variance_ratio"],
                    **loading,
                }
            )
    _write_csv(output_dir / "behavior_pca_top_loadings.csv", pca_rows)
    report = _markdown_report_full(contract, aggregate_rows, detail_rows, descriptor_audit, pca_audit, metric_corr)
    (output_dir / "patch204_autoqd_descriptor_audit.md").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
