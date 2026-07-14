"""Patch138 inverse-proposal support shadow.

Patch137 repaired seed-held-out gene-to-realized descriptor prediction, but
selection still lost to actual random on high-fidelity archive regret.  This
patch audits the next structural question without changing the optimizer:
whether descriptor-local inverse/prototype support exists, and whether a
deployable prototype-supported ranker can find useful held-out candidates
without seeing their realized descriptors or official outcomes.

The online archive remains the original hard 4D descriptor archive.  The
prototype oracle is an upper-bound diagnostic; the prototype rankers are the
deployable-style tests.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np

from mdqd.io import read_jsonl, write_json
from scripts.analyze_descriptor_prediction_repair_patch137 import (
    SeedHoldoutDescriptorPredictor,
    _cell_label_from_tuple,
    _cell_tuple,
    _old_cell_center,
    _prediction_metrics,
    _soft_selector_with_descriptor_fn,
)
from scripts.analyze_guarded_learned_descriptor_shadow_patch135 import (
    DEFAULT_INPUT_GLOBS,
    DEFAULT_PATCH134_DATASET,
    DEFAULT_PATCH134_MODEL,
    Patch134GenePredictor,
    _actual_pvoi_oracle,
    _aggregate,
    _archive_from_records,
    _audit_subset,
    _build_patch134_stats,
    _cell_id,
    _cheap_features,
    _descriptor_values,
    _expand_inputs,
    _is_portfolio_component_path,
    _load_records,
    _safe_float,
    _stable_key,
)
from scripts.analyze_soft_archive_shadow_patch136 import _cell_centers, _soft_selector, _soft_weights
from scripts.build_learned_descriptor_dataset import feature_dict


DEFAULT_OUTPUT_DIR = "paper_notes/patch138_inverse_proposal_support_shadow_b36"
warnings.filterwarnings(
    "ignore",
    message="`sklearn.utils.parallel.delayed` should be used with `sklearn.utils.parallel.Parallel`.*",
    category=UserWarning,
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-glob", action="append", default=None)
    parser.add_argument("--patch134-model", default=DEFAULT_PATCH134_MODEL)
    parser.add_argument("--patch134-dataset", default=DEFAULT_PATCH134_DATASET)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--selection-budget", type=int, default=36)
    parser.add_argument("--bins", type=int, default=6)
    parser.add_argument("--sigma", type=float, default=0.28)
    parser.add_argument("--prototype-radius", type=int, default=2)
    parser.add_argument("--prototype-limit-per-cell", type=int, default=12)
    parser.add_argument("--random-repeats", type=int, default=32)
    parser.add_argument("--seed", type=int, default=138)
    parser.add_argument("--include-component-runs", action="store_true")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _cell_label_from_descriptor(descriptor: np.ndarray, bins: int) -> str:
    coords = [min(bins - 1, int(math.floor(_clip01(float(value)) * bins))) for value in descriptor[:4]]
    return "_".join(str(item) for item in coords)


def _cell_center(label: str, bins: int) -> np.ndarray:
    try:
        coords = [int(part) for part in str(label).split("_")[:4]]
        if len(coords) == 4:
            return np.asarray([(coord + 0.5) / bins for coord in coords], dtype=np.float32)
    except ValueError:
        pass
    return np.full((4,), 0.5, dtype=np.float32)


def _cell_l1(a: str, b: str) -> int:
    try:
        left = [int(part) for part in str(a).split("_")[:4]]
        right = [int(part) for part in str(b).split("_")[:4]]
        if len(left) == 4 and len(right) == 4:
            return int(sum(abs(x - y) for x, y in zip(left, right)))
    except ValueError:
        pass
    return 999


def _nearby_cells(label: str, bins: int, radius: int) -> list[str]:
    try:
        coords = [int(part) for part in str(label).split("_")[:4]]
        if len(coords) != 4:
            return []
    except ValueError:
        return []
    out: list[tuple[int, str]] = []
    for da in range(-radius, radius + 1):
        for db in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                for dd in range(-radius, radius + 1):
                    delta = [da, db, dc, dd]
                    distance = sum(abs(item) for item in delta)
                    if distance > radius:
                        continue
                    mutable = [coord + item for coord, item in zip(coords, delta)]
                    if all(0 <= item < bins for item in mutable):
                        out.append((distance, "_".join(str(item) for item in mutable)))
    return [cell for _distance, cell in sorted(set(out), key=lambda item: (item[0], item[1]))]


def _record_feature_dict(
    record: dict[str, Any],
    predictor: Patch134GenePredictor,
    stats: dict[str, Any],
) -> dict[str, float]:
    values = record.get("values") or {}
    features = {f"gene.{key}": float(value) for key, value in feature_dict(values).items()}
    cheap = _cheap_features(record, predictor, stats)
    old_center = _old_cell_center(str(cheap.get("predicted_old_cell", "")), bins=6)
    for key in [
        "patch134_score",
        "prior_norm",
        "coarse_mean",
        "old_mean",
        "coarse_support",
        "old_support",
        "learned_quality",
    ]:
        features[f"patch134.{key}"] = float(cheap.get(key, 0.0))
    for index, value in enumerate(old_center):
        features[f"patch134.old_center_{index}"] = float(value)
    return features


class FeatureScaler:
    def __init__(
        self,
        records: list[dict[str, Any]],
        predictor: Patch134GenePredictor,
        stats: dict[str, Any],
    ) -> None:
        keys = sorted(
            {
                key
                for record in records
                for key in _record_feature_dict(record, predictor, stats).keys()
            }
        )
        self.keys = keys
        matrix = np.asarray(
            [
                [float(_record_feature_dict(record, predictor, stats).get(key, 0.0)) for key in keys]
                for record in records
            ],
            dtype=np.float32,
        )
        if matrix.size == 0:
            matrix = np.zeros((1, len(keys)), dtype=np.float32)
        self.mean = matrix.mean(axis=0)
        self.std = matrix.std(axis=0)
        self.std[self.std < 1e-6] = 1.0
        self.predictor = predictor
        self.stats = stats
        self._cache: dict[str, np.ndarray] = {}

    def vector(self, record: dict[str, Any]) -> np.ndarray:
        key = _stable_key(record)
        if key not in self._cache:
            features = _record_feature_dict(record, self.predictor, self.stats)
            raw = np.asarray([float(features.get(name, 0.0)) for name in self.keys], dtype=np.float32)
            self._cache[key] = (raw - self.mean) / self.std
        return self._cache[key]


def _actual_likelihood(record: dict[str, Any]) -> float:
    return _safe_float((record.get("metrics") or {}).get("official_likelihood"), 0.0)


def _prototype_quality(record: dict[str, Any]) -> float:
    return _clip01(0.56 * _safe_float(record.get("quality"), 0.0) + 0.44 * _clip01(_actual_likelihood(record) / 0.024))


def _build_prototype_bank(
    records: list[dict[str, Any]],
    *,
    bins: int,
    scaler: FeatureScaler,
    limit_per_cell: int,
) -> dict[str, Any]:
    cells: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        cell = _cell_id(record, bins)
        item = {
            "cell_id": cell,
            "candidate_id": record.get("candidate_id"),
            "source_run": record.get("_run_name"),
            "quality": _safe_float(record.get("quality"), 0.0),
            "official_likelihood": _actual_likelihood(record),
            "prototype_quality": _prototype_quality(record),
            "record": record,
            "vector": scaler.vector(record),
        }
        cells[cell].append(item)
    trimmed: dict[str, list[dict[str, Any]]] = {}
    for cell, items in cells.items():
        ranked = sorted(
            items,
            key=lambda row: (
                float(row["prototype_quality"]),
                float(row["quality"]),
                float(row["official_likelihood"]),
            ),
            reverse=True,
        )
        trimmed[cell] = ranked[: max(1, int(limit_per_cell))]
    return {
        "cells": trimmed,
        "cell_count": len(trimmed),
        "prototype_count": sum(len(items) for items in trimmed.values()),
        "limit_per_cell": int(limit_per_cell),
    }


def _best_prototype_match(
    record: dict[str, Any],
    pred_cell: str,
    bank: dict[str, Any],
    scaler: FeatureScaler,
    *,
    bins: int,
    radius: int,
) -> dict[str, Any]:
    cells = bank.get("cells") or {}
    candidates: list[dict[str, Any]] = []
    for cell in _nearby_cells(pred_cell, bins=bins, radius=radius):
        for item in cells.get(cell, []) or []:
            candidates.append(item)
    if not candidates:
        return {
            "has_support": False,
            "support_score": 0.0,
            "prototype_quality": 0.0,
            "prototype_cell_distance": 999,
            "feature_distance": 999.0,
            "matched_cell_id": None,
        }
    vector = scaler.vector(record)
    dim_scale = math.sqrt(max(1, len(vector)))
    best: dict[str, Any] | None = None
    best_score = -1.0
    for item in candidates:
        feature_distance = float(np.linalg.norm(vector - item["vector"]) / dim_scale)
        cell_distance = _cell_l1(str(item["cell_id"]), pred_cell)
        feature_similarity = math.exp(-(feature_distance * feature_distance) / (2.0 * 1.15 * 1.15))
        cell_similarity = 1.0 / (1.0 + float(cell_distance))
        quality = float(item.get("prototype_quality", 0.0))
        support_score = cell_similarity * (0.56 * feature_similarity + 0.44 * quality)
        if support_score > best_score:
            best_score = support_score
            best = {
                "has_support": True,
                "support_score": float(support_score),
                "prototype_quality": quality,
                "prototype_cell_distance": int(cell_distance),
                "feature_distance": feature_distance,
                "matched_cell_id": item.get("cell_id"),
                "matched_candidate_id": item.get("candidate_id"),
                "matched_quality": item.get("quality"),
                "matched_official_likelihood": item.get("official_likelihood"),
            }
    return best or {"has_support": False, "support_score": 0.0}


def _prototype_supported_selector(
    records: list[dict[str, Any]],
    budget: int,
    predictor: Patch134GenePredictor,
    stats: dict[str, Any],
    descriptor_fn: Any,
    bank: dict[str, Any],
    scaler: FeatureScaler,
    *,
    bins: int,
    sigma: float,
    radius: int,
    mode: str,
    rng: random.Random,
) -> list[dict[str, Any]]:
    centers = _cell_centers(bins)
    remaining = list(records)
    rng.shuffle(remaining)
    selected: list[dict[str, Any]] = []
    selected_predicted_cells: Counter[str] = Counter()
    selected_coarse_cells: Counter[str] = Counter()
    soft_coverage = np.zeros((len(centers),), dtype=np.float32)
    cache: dict[int, tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any], str]] = {}

    def prepared(record: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any], str]:
        key = id(record)
        if key not in cache:
            descriptor = np.asarray(np.clip(descriptor_fn(record), 0.0, 1.0), dtype=np.float32)
            pred_cell = _cell_label_from_descriptor(descriptor, bins)
            idx, weights = _soft_weights(descriptor, centers, sigma=sigma)
            cheap = _cheap_features(record, predictor, stats)
            match = _best_prototype_match(record, pred_cell, bank, scaler, bins=bins, radius=radius)
            cache[key] = (idx, weights, cheap, match, pred_cell)
        return cache[key]

    def score(record: dict[str, Any]) -> float:
        idx, weights, cheap, match, pred_cell = prepared(record)
        coarse_cell = str(cheap.get("coarse_cell", ""))
        prior_norm = float(cheap.get("prior_norm", 0.0))
        cheap_quality = float(cheap.get("learned_quality", 0.0))
        support_score = float(match.get("support_score", 0.0))
        prototype_quality = float(match.get("prototype_quality", 0.0))
        soft_missing_gain = float(np.sum(weights * np.maximum(0.0, 1.0 - soft_coverage[idx])))
        redundancy = float(np.sum(weights * soft_coverage[idx]))
        pred_novelty = 1.0 / math.sqrt(1.0 + selected_predicted_cells[pred_cell])
        coarse_novelty = 1.0 / math.sqrt(1.0 + selected_coarse_cells[coarse_cell])
        unsupported_penalty = 0.22 if not bool(match.get("has_support", False)) else 0.0
        quality_floor_penalty = max(0.0, 0.34 - prior_norm)
        if mode == "coverage":
            return (
                0.62 * soft_missing_gain
                + 0.34 * support_score
                + 0.18 * pred_novelty
                + 0.10 * coarse_novelty
                + 0.10 * cheap_quality
                - 0.22 * redundancy
                - unsupported_penalty
            )
        if mode == "quality_guard":
            return (
                0.48 * soft_missing_gain
                + 0.42 * support_score
                + 0.24 * prototype_quality
                + 0.18 * cheap_quality
                + 0.16 * pred_novelty
                - 0.18 * redundancy
                - 0.38 * quality_floor_penalty
                - unsupported_penalty
            )
        return (
            0.54 * soft_missing_gain
            + 0.42 * support_score
            + 0.16 * prototype_quality
            + 0.18 * pred_novelty
            + 0.12 * coarse_novelty
            + 0.14 * cheap_quality
            - 0.20 * redundancy
            - 0.18 * quality_floor_penalty
            - unsupported_penalty
        )

    while remaining and len(selected) < budget:
        best = max(remaining, key=score)
        remaining.remove(best)
        selected.append(best)
        idx, weights, cheap, _match, pred_cell = prepared(best)
        soft_coverage[idx] = np.maximum(soft_coverage[idx], weights)
        selected_predicted_cells[pred_cell] += 1
        selected_coarse_cells[str(cheap.get("coarse_cell", ""))] += 1
    return selected


def _realized_inverse_support_oracle(
    records: list[dict[str, Any]],
    budget: int,
    bank: dict[str, Any],
    *,
    bins: int,
    radius: int,
) -> list[dict[str, Any]]:
    cells = bank.get("cells") or {}

    def support(record: dict[str, Any]) -> tuple[bool, int, float]:
        cell = _cell_id(record, bins)
        best_distance = 999
        best_quality = 0.0
        for candidate_cell in _nearby_cells(cell, bins=bins, radius=radius):
            for item in cells.get(candidate_cell, []) or []:
                distance = _cell_l1(str(item.get("cell_id")), cell)
                if distance < best_distance:
                    best_distance = distance
                best_quality = max(best_quality, float(item.get("prototype_quality", 0.0)))
        return best_distance <= radius, best_distance, best_quality

    ranked = []
    for record in records:
        has_support, distance, proto_quality = support(record)
        if not has_support:
            continue
        ranked.append(
            (
                _cell_id(record, bins),
                -distance,
                proto_quality,
                _safe_float(record.get("quality"), 0.0),
                _actual_likelihood(record),
                record,
            )
        )
    selected: list[dict[str, Any]] = []
    seen_cells: set[str] = set()
    for _cell, _neg_dist, _proto_quality, _quality, _likelihood, record in sorted(
        ranked,
        key=lambda row: (row[0] in seen_cells, row[1], row[2], row[3], row[4]),
        reverse=True,
    ):
        cell = _cell_id(record, bins)
        if cell in seen_cells:
            continue
        selected.append(record)
        seen_cells.add(cell)
        if len(selected) >= budget:
            return selected
    for _cell, _neg_dist, _proto_quality, _quality, _likelihood, record in sorted(
        ranked,
        key=lambda row: (row[3], row[4], row[2]),
        reverse=True,
    ):
        if record in selected:
            continue
        selected.append(record)
        if len(selected) >= budget:
            break
    return selected


def _support_metrics(
    records: list[dict[str, Any]],
    ideal_archive: dict[str, dict[str, Any]],
    descriptor_fn: Any,
    bank: dict[str, Any],
    scaler: FeatureScaler,
    *,
    bins: int,
    radius: int,
) -> dict[str, Any]:
    cells = bank.get("cells") or {}

    def cell_supported(cell: str, max_radius: int) -> bool:
        return any(cells.get(item) for item in _nearby_cells(cell, bins=bins, radius=max_radius))

    ideal_cells = list(ideal_archive.keys())
    pred_labels = [_cell_label_from_descriptor(np.asarray(descriptor_fn(record), dtype=np.float32), bins) for record in records]
    pred_match = [
        _best_prototype_match(record, pred_cell, bank, scaler, bins=bins, radius=radius)
        for record, pred_cell in zip(records, pred_labels)
    ]
    realized_cells = [_cell_id(record, bins) for record in records]
    realized_supported = [cell_supported(cell, radius) for cell in realized_cells]
    return {
        "ideal_cell_count": len(ideal_cells),
        "prototype_cell_count": int(bank.get("cell_count", 0)),
        "prototype_count": int(bank.get("prototype_count", 0)),
        "ideal_exact_support_rate": float(mean([1.0 if cell_supported(cell, 0) else 0.0 for cell in ideal_cells])) if ideal_cells else 0.0,
        "ideal_radius1_support_rate": float(mean([1.0 if cell_supported(cell, 1) else 0.0 for cell in ideal_cells])) if ideal_cells else 0.0,
        "ideal_radius2_support_rate": float(mean([1.0 if cell_supported(cell, 2) else 0.0 for cell in ideal_cells])) if ideal_cells else 0.0,
        "candidate_realized_support_rate": float(mean([1.0 if item else 0.0 for item in realized_supported])) if realized_supported else 0.0,
        "candidate_predicted_support_rate": float(mean([1.0 if item.get("has_support") else 0.0 for item in pred_match])) if pred_match else 0.0,
        "candidate_predicted_support_score_mean": float(mean([float(item.get("support_score", 0.0)) for item in pred_match])) if pred_match else 0.0,
        "candidate_predicted_support_score_max": float(max([float(item.get("support_score", 0.0)) for item in pred_match], default=0.0)),
    }


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row if key != "selected_ids"})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: value for key, value in row.items() if key in fields})


def _summary_by_model(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["model"])].append(row)
    out: list[dict[str, Any]] = []
    for model, model_rows in sorted(grouped.items()):
        payload: dict[str, Any] = {"model": model, "seed_count": len(model_rows)}
        for key in [
            "exact_cell_accuracy",
            "neighbor_l1_le_1_accuracy",
            "neighbor_l1_le_2_accuracy",
            "mean_l1_cell_distance",
            "mean_descriptor_l1",
        ]:
            values = [float(row[key]) for row in model_rows]
            payload[f"{key}_mean"] = mean(values) if values else 0.0
            payload[f"{key}_std"] = stdev(values) if len(values) > 1 else 0.0
        out.append(payload)
    out.sort(
        key=lambda row: (
            float(row["neighbor_l1_le_1_accuracy_mean"]),
            -float(row["mean_l1_cell_distance_mean"]),
        ),
        reverse=True,
    )
    return out


def _support_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    summary: dict[str, Any] = {"seed_count": len(rows)}
    for key in [
        "ideal_cell_count",
        "prototype_cell_count",
        "prototype_count",
        "ideal_exact_support_rate",
        "ideal_radius1_support_rate",
        "ideal_radius2_support_rate",
        "candidate_realized_support_rate",
        "candidate_predicted_support_rate",
        "candidate_predicted_support_score_mean",
        "candidate_predicted_support_score_max",
    ]:
        values = [float(row.get(key, 0.0)) for row in rows]
        summary[f"{key}_mean"] = mean(values) if values else 0.0
        summary[f"{key}_std"] = stdev(values) if len(values) > 1 else 0.0
    return summary


def _decision(aggregate: list[dict[str, Any]], support_summary: dict[str, Any]) -> dict[str, Any]:
    by_policy = {str(row.get("policy")): row for row in aggregate}
    deployable_names = [
        "shadow_patch138_prototype_supported_ranker",
        "shadow_patch138_prototype_quality_guard_ranker",
        "shadow_patch138_prototype_coverage_ranker",
    ]
    deployable_rows = [by_policy[name] for name in deployable_names if name in by_policy]
    if not deployable_rows:
        return {"passes_guard": False, "reason": "patch138_deployable_policy_missing"}
    best = min(deployable_rows, key=lambda row: float(row.get("regret_qd_observable_mean", 999.0)))
    shadow_random = by_policy.get("shadow_random") or {}
    actual_random = by_policy.get("actual_random") or {}
    patch137 = by_policy.get("shadow_patch137_hybrid_soft_coverage") or {}
    oracle = by_policy.get("shadow_patch138_realized_inverse_support_oracle") or {}
    best_regret = float(best.get("regret_qd_observable_mean", 999.0))
    best_entropy = float(best.get("descriptor_entropy_norm_mean", 0.0))
    shadow_random_regret = float(shadow_random.get("regret_qd_observable_mean", -999.0))
    actual_random_regret = float(actual_random.get("regret_qd_observable_mean", -999.0))
    patch137_regret = float(patch137.get("regret_qd_observable_mean", -999.0))
    oracle_regret = float(oracle.get("regret_qd_observable_mean", 999.0))
    random_entropy = float(shadow_random.get("descriptor_entropy_norm_mean", 0.0))
    support_ok = float(support_summary.get("ideal_radius2_support_rate_mean", 0.0)) >= 0.65
    deployable_pass = (
        best_regret < shadow_random_regret
        and best_regret < patch137_regret
        and best_regret <= actual_random_regret
        and best_entropy >= random_entropy - 0.03
        and support_ok
    )
    oracle_promising = oracle_regret < actual_random_regret
    wins = []
    losses = []
    for name in ["shadow_random", "actual_random", "shadow_patch137_hybrid_soft_coverage"]:
        row = by_policy.get(name)
        if not row:
            continue
        if best_regret < float(row.get("regret_qd_observable_mean", 999.0)):
            wins.append(name)
        else:
            losses.append(name)
    if deployable_pass:
        recommendation = "authorize a small online inverse-proposal official-driver probe"
    elif oracle_promising and support_ok:
        recommendation = "inverse support exists, but deployable ranker is insufficient; implement actual proposal generation rather than more selector tuning"
    elif support_ok:
        recommendation = "prototype support exists but candidate-pool ranker fails; collect/generate landing-aware variants before online adoption"
    else:
        recommendation = "candidate pools lack enough descriptor-local inverse support; collect larger trajectory-backed landing data"
    return {
        "passes_guard": bool(deployable_pass),
        "best_deployable_policy": best.get("policy"),
        "best_deployable_regret_qd_observable_mean": best_regret,
        "best_deployable_descriptor_entropy_norm_mean": best_entropy,
        "shadow_random_regret_qd_observable_mean": shadow_random_regret,
        "actual_random_regret_qd_observable_mean": actual_random_regret,
        "patch137_hybrid_regret_qd_observable_mean": patch137_regret,
        "oracle_regret_qd_observable_mean": oracle_regret,
        "support_ok": bool(support_ok),
        "oracle_promising": bool(oracle_promising),
        "wins_against": wins,
        "losses_or_ties_against": losses,
        "recommended_next_step": recommendation,
    }


def _fmt(row: dict[str, Any], field: str, precision: int = 4) -> str:
    mean_value = float(row.get(f"{field}_mean", row.get(field, 0.0)))
    std_value = float(row.get(f"{field}_std", 0.0))
    return f"{mean_value:.{precision}f} +/- {std_value:.{precision}f}"


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Patch138 Inverse-Proposal Support Shadow",
        "",
        "The official 4D archive remains unchanged. Each seed is held out while descriptor predictors and prototype banks are trained on the other seeds.",
        "",
        f"Selection budget: `{report['selection_budget']}`",
        f"Seeds: `{report['seeds']}`",
        f"Input records: `{report['record_count']}` from `{report['input_path_count']}` files",
        "",
        "## Prediction Summary",
        "",
        "| Model | L1<=1 acc | L1<=2 acc | Mean L1 cell distance | Mean descriptor L1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in report["prediction_summary"]:
        lines.append(
            f"| {row['model']} | {_fmt(row, 'neighbor_l1_le_1_accuracy')} | "
            f"{_fmt(row, 'neighbor_l1_le_2_accuracy')} | {_fmt(row, 'mean_l1_cell_distance')} | "
            f"{_fmt(row, 'mean_descriptor_l1')} |"
        )
    support = report["support_summary"]
    lines.extend(["", "## Prototype Support", ""])
    lines.append(
        f"- Ideal radius-2 support rate: `{float(support.get('ideal_radius2_support_rate_mean', 0.0)):.4f}`"
    )
    lines.append(
        f"- Candidate predicted support rate: `{float(support.get('candidate_predicted_support_rate_mean', 0.0)):.4f}`"
    )
    lines.append(
        f"- Candidate realized support rate: `{float(support.get('candidate_realized_support_rate_mean', 0.0)):.4f}`"
    )
    lines.extend(["", "## Aggregate", ""])
    lines.append(
        "| Policy | Cells | QD_H | Regret_QD obs | Coverage regret | Cell-quality regret | 4D entropy | Coarse entropy |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in sorted(report["aggregate"], key=lambda item: float(item.get("regret_qd_observable_mean", 0.0))):
        lines.append(
            f"| {row['policy']} | {_fmt(row, 'archive_cells')} | {_fmt(row, 'qd_h_observable')} | "
            f"{_fmt(row, 'regret_qd_observable')} | {_fmt(row, 'coverage_regret')} | "
            f"{_fmt(row, 'cell_quality_regret')} | {_fmt(row, 'descriptor_entropy_norm')} | "
            f"{_fmt(row, 'learned_coarse_entropy_norm')} |"
        )
    decision = report["decision"]
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"- Guard passed: `{decision.get('passes_guard')}`",
            f"- Best deployable policy: `{decision.get('best_deployable_policy')}`",
            f"- Support ok: `{decision.get('support_ok')}`",
            f"- Oracle promising: `{decision.get('oracle_promising')}`",
            f"- Wins against: `{decision.get('wins_against')}`",
            f"- Losses/ties against: `{decision.get('losses_or_ties_against')}`",
            f"- Recommendation: {decision.get('recommended_next_step')}",
            "",
            "## Interpretation Guard",
            "",
            "- This is a seed-held-out shadow over existing official-driver pools, not a new candidate-generation run.",
            "- The realized-support oracle may use held-out realized cells and outcomes only as an upper-bound diagnostic.",
            "- A pass requires deployable prototype-supported selection to beat shadow random, actual random, and Patch137 without entropy collapse.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    input_patterns = args.input_glob or DEFAULT_INPUT_GLOBS
    paths = _expand_inputs(root, input_patterns)
    paths = [path for path in paths if args.include_component_runs or not _is_portfolio_component_path(path)]
    records = _load_records(root, paths, include_component_runs=bool(args.include_component_runs))
    records = [record for record in records if record.get("_seed") is not None]
    if not records:
        raise SystemExit("No candidate records found for Patch138 inverse-proposal support audit.")

    predictor = Patch134GenePredictor(root / args.patch134_model)
    stats = _build_patch134_stats(read_jsonl(root / args.patch134_dataset), predictor)
    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_seed_run: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        seed = int(record["_seed"])
        by_seed[seed].append(record)
        by_seed_run[(seed, str(record["_algorithm"]), str(record["_run_dir"]))].append(record)

    rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    support_rows: list[dict[str, Any]] = []
    bins = int(args.bins)
    budget_arg = int(args.selection_budget)
    for seed, seed_records in sorted(by_seed.items()):
        train_records = [
            record
            for other_seed, seed_rows in by_seed.items()
            if other_seed != seed
            for record in seed_rows
        ]
        holdout_model = SeedHoldoutDescriptorPredictor(
            train_records,
            predictor,
            stats,
            bins=bins,
            seed=int(args.seed) * 100 + seed,
        )
        scaler = FeatureScaler(train_records, predictor, stats)
        bank = _build_prototype_bank(
            train_records,
            bins=bins,
            scaler=scaler,
            limit_per_cell=int(args.prototype_limit_per_cell),
        )
        descriptor_fns = {
            "patch134_old_cell": lambda record: _old_cell_center(
                str(_cheap_features(record, predictor, stats).get("predicted_old_cell", "")),
                bins,
            ),
            "extra_trees_regressor": holdout_model.regressed_descriptor,
            "extra_trees_hybrid": holdout_model.hybrid_descriptor,
        }
        for model_name, descriptor_fn in descriptor_fns.items():
            metrics = _prediction_metrics(seed_records, descriptor_fn, bins)
            prediction_rows.append({"seed": seed, "model": model_name, **metrics})

        ideal_archive = _archive_from_records(seed_records, bins)
        budget = max(1, min(budget_arg, len(seed_records)))
        support_rows.append(
            {
                "seed": seed,
                **_support_metrics(
                    seed_records,
                    ideal_archive,
                    holdout_model.hybrid_descriptor,
                    bank,
                    scaler,
                    bins=bins,
                    radius=int(args.prototype_radius),
                ),
            }
        )
        for (run_seed, algorithm, _run_dir), run_records in sorted(by_seed_run.items()):
            if run_seed != seed:
                continue
            selected = sorted(run_records, key=lambda item: int(item.get("_row_index", 0)))[:budget]
            rows.append(
                _audit_subset(
                    policy=f"actual_{algorithm}",
                    source="actual_run",
                    seed=seed,
                    repeat=None,
                    records=selected,
                    ideal_archive=ideal_archive,
                    bins=bins,
                    predictor=predictor,
                )
            )

        rows.append(
            _audit_subset(
                policy="shadow_patch137_hybrid_soft_coverage",
                source="seed_holdout_descriptor_predictor",
                seed=seed,
                repeat=None,
                records=_soft_selector_with_descriptor_fn(
                    seed_records,
                    budget,
                    predictor,
                    stats,
                    bins=bins,
                    sigma=float(args.sigma),
                    mode="coverage_only",
                    descriptor_fn=holdout_model.hybrid_descriptor,
                    rng=random.Random(args.seed * 2027 + seed * 97),
                ),
                ideal_archive=ideal_archive,
                bins=bins,
                predictor=predictor,
            )
        )
        rows.append(
            _audit_subset(
                policy="shadow_patch136_predicted_soft_coverage_only",
                source="cheap_selector",
                seed=seed,
                repeat=None,
                records=_soft_selector(
                    seed_records,
                    budget,
                    predictor,
                    stats,
                    bins=bins,
                    sigma=float(args.sigma),
                    mode="soft_coverage_only",
                    descriptor_source="predicted_old_cell",
                    rng=random.Random(args.seed * 1009 + seed * 53),
                ),
                ideal_archive=ideal_archive,
                bins=bins,
                predictor=predictor,
            )
        )
        for label, mode in [
            ("shadow_patch138_prototype_supported_ranker", "balanced"),
            ("shadow_patch138_prototype_quality_guard_ranker", "quality_guard"),
            ("shadow_patch138_prototype_coverage_ranker", "coverage"),
        ]:
            rows.append(
                _audit_subset(
                    policy=label,
                    source="seed_holdout_inverse_prototype_ranker",
                    seed=seed,
                    repeat=None,
                    records=_prototype_supported_selector(
                        seed_records,
                        budget,
                        predictor,
                        stats,
                        holdout_model.hybrid_descriptor,
                        bank,
                        scaler,
                        bins=bins,
                        sigma=float(args.sigma),
                        radius=int(args.prototype_radius),
                        mode=mode,
                        rng=random.Random(args.seed * 4099 + seed * 131 + len(label)),
                    ),
                    ideal_archive=ideal_archive,
                    bins=bins,
                    predictor=predictor,
                )
            )
        rows.append(
            _audit_subset(
                policy="shadow_patch138_realized_inverse_support_oracle",
                source="oracle_upper_bound",
                seed=seed,
                repeat=None,
                records=_realized_inverse_support_oracle(
                    seed_records,
                    budget,
                    bank,
                    bins=bins,
                    radius=int(args.prototype_radius),
                ),
                ideal_archive=ideal_archive,
                bins=bins,
                predictor=predictor,
            )
        )
        rows.append(
            _audit_subset(
                policy="shadow_actual_pvoi_oracle",
                source="oracle_upper_bound",
                seed=seed,
                repeat=None,
                records=_actual_pvoi_oracle(seed_records, budget, bins),
                ideal_archive=ideal_archive,
                bins=bins,
                predictor=predictor,
            )
        )
        for repeat in range(max(1, int(args.random_repeats))):
            local_rng = random.Random(args.seed * 2003 + seed * 101 + repeat)
            shuffled = list(seed_records)
            local_rng.shuffle(shuffled)
            rows.append(
                _audit_subset(
                    policy="shadow_random",
                    source="cheap_selector",
                    seed=seed,
                    repeat=repeat,
                    records=shuffled[:budget],
                    ideal_archive=ideal_archive,
                    bins=bins,
                    predictor=predictor,
                )
            )

    aggregate = _aggregate(rows)
    prediction_summary = _summary_by_model(prediction_rows)
    support_summary = _support_summary(support_rows)
    report = {
        "schema": "md_qd_swarm_patch138_inverse_proposal_support_shadow_v1",
        "input_globs": input_patterns,
        "input_path_count": len(paths),
        "record_count": len(records),
        "seeds": sorted(by_seed),
        "selection_budget": budget_arg,
        "bins": bins,
        "sigma": float(args.sigma),
        "prototype_radius": int(args.prototype_radius),
        "prototype_limit_per_cell": int(args.prototype_limit_per_cell),
        "rows": rows,
        "prediction_rows": prediction_rows,
        "prediction_summary": prediction_summary,
        "support_rows": support_rows,
        "support_summary": support_summary,
        "aggregate": aggregate,
        "decision": _decision(aggregate, support_summary),
        "limits": [
            "Retrospective official-driver pool only; not an online optimizer run.",
            "Prototype banks are trained only on non-held-out seeds; held-out outcomes are used for scoring.",
            "The realized-support oracle is an upper-bound diagnostic, not a deployable policy.",
            "A pass authorizes only a small online inverse-proposal probe, not archive replacement.",
        ],
    }
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "patch138_inverse_proposal_support_shadow.json", report)
    _write_csv(rows, output_dir / "patch138_shadow_rows.csv")
    _write_csv(aggregate, output_dir / "patch138_shadow_aggregate.csv")
    _write_csv(prediction_rows, output_dir / "patch138_prediction_rows.csv")
    _write_csv(prediction_summary, output_dir / "patch138_prediction_summary.csv")
    _write_csv(support_rows, output_dir / "patch138_support_rows.csv")
    _write_csv([support_summary], output_dir / "patch138_support_summary.csv")
    _write_markdown(report, output_dir / "patch138_inverse_proposal_support_shadow.md")
    print(json.dumps({"output_dir": str(output_dir), "rows": len(rows), "records": len(records)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
