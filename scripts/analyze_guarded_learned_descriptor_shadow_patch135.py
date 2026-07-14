"""Patch135 guarded learned-descriptor shadow selection audit.

Patch134 found a useful coarse learned descriptor layer, but the fine learned
cells were not controllable enough to replace the online archive.  This audit
therefore keeps the paper's official 4D archive unchanged and asks a narrower
question:

Can the Patch134 coarse learned cells help allocate a fixed high-fidelity
selection budget from already evaluated official-driver candidate pools?

The learned selector is deliberately cheap-feature only.  It uses candidate
genes, the Patch134 gene branch, coarse-cell priors learned from the Patch134
telemetry dataset, and the SAREnv official parameter prior.  Actual official
outcomes are used only for retrospective scoring and oracle upper bounds.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np
import torch

from mdqd.io import read_json, read_jsonl, write_json
from mdqd.official_alignment import sarenv_official_prior_score
from scripts.analyze_telemetry_learned_descriptor_patch134 import (
    TelemetryDescriptorEncoder,
    nearest_labels,
)
from scripts.build_learned_descriptor_dataset import feature_dict


DEFAULT_INPUT_GLOBS = [
    "results/patch120_active_pvoi_response_b36_20260621_*_b36_s*/evaluations.jsonl",
    "results/patch100_official_response_surrogate_b36_20260620_*_b36_s*/evaluations.jsonl",
    "results/patch103_pvoi_response_b36_20260620_*_b36_s*/evaluations.jsonl",
    "results/patch104_lcb_response_b36_20260620_*_b36_s*/evaluations.jsonl",
    "results/patch42_sarenv_official_outer_b36_20260620_random_b36_s*/evaluations.jsonl",
    "results/patch42_sarenv_official_outer_b36_20260620_mdqd_b36_s*/evaluations.jsonl",
]
DEFAULT_PATCH134_MODEL = "paper_notes/patch134_telemetry_learned_descriptor/telemetry_learned_descriptor.pt"
DEFAULT_PATCH134_DATASET = (
    "paper_notes/patch134_telemetry_collect_b72_s134_dataset/"
    "learned_descriptor_dataset.jsonl"
)
DEFAULT_OUTPUT_DIR = "paper_notes/patch135_guarded_learned_descriptor_shadow_b36"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-glob", action="append", default=None)
    parser.add_argument("--patch134-model", default=DEFAULT_PATCH134_MODEL)
    parser.add_argument("--patch134-dataset", default=DEFAULT_PATCH134_DATASET)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--selection-budget", type=int, default=36)
    parser.add_argument("--bins", type=int, default=6)
    parser.add_argument("--random-repeats", type=int, default=24)
    parser.add_argument("--seed", type=int, default=135)
    parser.add_argument("--include-component-runs", action="store_true")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _safe_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return default


def _expand_inputs(root: Path, patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(root.glob(pattern))
    return sorted({path for path in paths if path.exists()})


def _is_portfolio_component_path(path: Path) -> bool:
    parent_name = path.parent.name
    if "__" not in parent_name:
        return False
    base_name = parent_name.split("__", 1)[0]
    return (path.parent.parent / base_name / "component_runs.json").exists()


def _seed_from_path_or_config(path: Path) -> int | None:
    config_path = path.parent / "run_config.json"
    if config_path.exists():
        try:
            seed = read_json(config_path).get("seed")
            if seed is not None:
                return int(seed)
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            pass
    match = re.search(r"_s(\d+)(?:__|\\|/|$)", str(path.parent))
    return int(match.group(1)) if match else None


def _algorithm_from_path(path: Path, records: list[dict[str, Any]]) -> str:
    config_path = path.parent / "run_config.json"
    if config_path.exists():
        try:
            config = read_json(config_path)
            algorithm = str((config.get("algorithm") or {}).get("name") or "unknown")
            mode = str((config.get("algorithm") or {}).get("official_alignment_mode") or "")
            if algorithm == "md_qd_swarm" and mode and mode not in {"quality", "local_quality", "none"}:
                return f"{algorithm}:{mode}"
            return algorithm
        except (OSError, json.JSONDecodeError):
            pass
    name = path.parent.name
    if "_random_" in name:
        return "random"
    if "_pymooage2_" in name or "pymoo_age2" in name:
        return "pymoo_age2"
    if "_mdqd_" in name or "_md_qd_" in name:
        return "md_qd_swarm"
    if records:
        return str(records[0].get("source", "unknown"))
    return "unknown"


def _descriptor_values(record: dict[str, Any]) -> list[float]:
    descriptor = record.get("descriptor") or {}
    values = descriptor.get("values") if isinstance(descriptor, dict) else None
    if not values:
        metrics = record.get("metrics") or {}
        values = [
            metrics.get("formation_compactness", 0.5),
            metrics.get("search_dispersion", 0.5),
            metrics.get("communication_load", 0.5),
            metrics.get("path_aggressiveness", 0.5),
        ]
    out = [_clip01(_safe_float(value, 0.5)) for value in list(values)[:4]]
    while len(out) < 4:
        out.append(0.5)
    return out


def _cell_id(record: dict[str, Any], bins: int) -> str:
    coords = []
    for value in _descriptor_values(record):
        coords.append(str(min(bins - 1, int(math.floor(_clip01(value) * bins)))))
    return "_".join(coords)


def _archive_from_records(records: list[dict[str, Any]], bins: int) -> dict[str, dict[str, Any]]:
    archive: dict[str, dict[str, Any]] = {}
    for record in records:
        cell = _cell_id(record, bins)
        quality = _safe_float(record.get("quality"), 0.0)
        if cell not in archive or quality > _safe_float(archive[cell].get("quality"), 0.0):
            archive[cell] = record
    return archive


def _entropy(labels: list[str]) -> tuple[float, float]:
    if not labels:
        return 0.0, 0.0
    counts = np.asarray(list(Counter(labels).values()), dtype=float)
    probs = counts / max(1.0, float(counts.sum()))
    value = float(-np.sum(probs * np.log(probs + 1e-12)))
    norm = value / max(1e-12, math.log(len(counts))) if len(counts) > 1 else 0.0
    return value, norm


def _stable_key(record: dict[str, Any]) -> str:
    raw = json.dumps(
        {
            "run_dir": record.get("_run_dir", ""),
            "candidate_id": record.get("candidate_id", ""),
            "values": record.get("values") or {},
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Patch134Prediction:
    coarse_cell: str
    fine_cell: str
    old_cell: str
    predicted_score: float
    descriptor_mean: tuple[float, float, float, float]
    gene_latent_norm: float


class Patch134GenePredictor:
    def __init__(self, model_path: Path) -> None:
        try:
            payload = torch.load(model_path, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(model_path, map_location="cpu")
        args = dict(payload.get("args") or {})
        self.gene_names = list(payload["gene_feature_names"])
        self.gene_mean = np.asarray(payload["gene_mean"], dtype=np.float32).reshape(1, -1)
        self.gene_std = np.asarray(payload["gene_std"], dtype=np.float32).reshape(1, -1)
        self.gene_std[self.gene_std < 1e-6] = 1.0
        self.behavior_mean = np.asarray(payload["behavior_mean"], dtype=np.float32)
        self.trajectory_mean = np.asarray(payload["trajectory_mean"], dtype=np.float32)
        self.coarse_centers = np.asarray(payload["coarse_kmeans_centers"], dtype=float)
        self.fine_centers = np.asarray(payload["fine_kmeans_centers"], dtype=float)
        self.old_label_names = [str(item) for item in payload["old_label_names"]]
        seq_len = int(args.get("seq_len", self.trajectory_mean.shape[1]))
        self.model = TelemetryDescriptorEncoder(
            seq_len=seq_len,
            seq_dim=int(self.trajectory_mean.shape[2]),
            behavior_dim=int(self.behavior_mean.shape[1]),
            gene_dim=len(self.gene_names),
            hidden_dim=int(args.get("hidden_dim", 160)),
            latent_dim=int(args.get("latent_dim", self.coarse_centers.shape[1])),
            old_cell_count=len(self.old_label_names),
        )
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()
        self.zero_trajectory = torch.zeros(
            (1, seq_len, int(self.trajectory_mean.shape[2])),
            dtype=torch.float32,
        )
        self.zero_behavior = torch.zeros((1, int(self.behavior_mean.shape[1])), dtype=torch.float32)
        self._cache: dict[str, Patch134Prediction] = {}

    def predict(self, record: dict[str, Any]) -> Patch134Prediction:
        key = _stable_key(record)
        if key in self._cache:
            return self._cache[key]
        values = record.get("values") or {}
        features = feature_dict(values)
        x = np.asarray([[features.get(name, 0.0) for name in self.gene_names]], dtype=np.float32)
        x = (x - self.gene_mean) / self.gene_std
        gene_x = torch.tensor(x, dtype=torch.float32)
        with torch.no_grad():
            _behavior_z, gene_z, score, descriptor, old_logits = self.model(
                self.zero_trajectory,
                self.zero_behavior,
                gene_x,
            )
        gene_latent = torch.tanh(gene_z).detach().cpu().numpy()
        coarse = int(nearest_labels(gene_latent, self.coarse_centers)[0])
        fine = int(nearest_labels(gene_latent, self.fine_centers)[0])
        old_idx = int(torch.argmax(old_logits, dim=1).detach().cpu().numpy()[0])
        old_label = self.old_label_names[max(0, min(old_idx, len(self.old_label_names) - 1))]
        desc_values = tuple(float(item) for item in descriptor.detach().cpu().numpy()[0][:4])
        result = Patch134Prediction(
            coarse_cell=f"coarse_{coarse:03d}",
            fine_cell=f"fine_{fine:03d}",
            old_cell=old_label,
            predicted_score=_clip01(float(score.detach().cpu().numpy()[0])),
            descriptor_mean=desc_values,  # type: ignore[arg-type]
            gene_latent_norm=float(np.linalg.norm(gene_latent[0])),
        )
        self._cache[key] = result
        return result


def _prior_score(record: dict[str, Any]) -> float:
    value = record.get("sarenv_official_prior_score")
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(sarenv_official_prior_score(record.get("values") or {}))
    except Exception:
        return 0.0


def _actual_likelihood(record: dict[str, Any]) -> float:
    return _safe_float((record.get("metrics") or {}).get("official_likelihood"), 0.0)


def _actual_victim(record: dict[str, Any]) -> float:
    metrics = record.get("metrics") or {}
    return _safe_float(metrics.get("official_victim_found_rate", metrics.get("victim_found_rate")), 0.0)


def _actual_area(record: dict[str, Any]) -> float:
    return _safe_float((record.get("metrics") or {}).get("official_area_km2"), 0.0)


def _load_records(root: Path, paths: list[Path], include_component_runs: bool) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in paths:
        if not include_component_runs and _is_portfolio_component_path(path):
            continue
        rows = read_jsonl(path)
        seed = _seed_from_path_or_config(path)
        algorithm = _algorithm_from_path(path, rows)
        for index, record in enumerate(rows):
            copied = dict(record)
            copied["_path"] = str(path)
            copied["_run_dir"] = str(path.parent)
            copied["_run_name"] = path.parent.name
            copied["_seed"] = seed
            copied["_algorithm"] = algorithm
            copied["_row_index"] = index
            key = json.dumps(
                {
                    "path": str(path),
                    "candidate_id": copied.get("candidate_id"),
                    "values": copied.get("values") or {},
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            if key in seen:
                continue
            seen.add(key)
            records.append(copied)
    return records


def _stat_summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0.0, "mean": 0.0, "max": 0.0, "std": 0.0}
    return {
        "count": float(len(values)),
        "mean": float(mean(values)),
        "max": float(max(values)),
        "std": float(stdev(values)) if len(values) > 1 else 0.0,
    }


def _build_patch134_stats(
    dataset_rows: list[dict[str, Any]],
    predictor: Patch134GenePredictor,
) -> dict[str, Any]:
    coarse: defaultdict[str, list[float]] = defaultdict(list)
    old_cell: defaultdict[str, list[float]] = defaultdict(list)
    all_scores: list[float] = []
    for row in dataset_rows:
        score = row.get("official_score")
        if not isinstance(score, (int, float)):
            continue
        copied = dict(row)
        copied["_run_dir"] = row.get("run_dir", "")
        pred = predictor.predict(copied)
        value = _clip01(float(score))
        coarse[pred.coarse_cell].append(value)
        old_cell[pred.old_cell].append(value)
        all_scores.append(value)
    global_stats = _stat_summary(all_scores)
    return {
        "global": global_stats,
        "coarse": {cell: _stat_summary(values) for cell, values in sorted(coarse.items())},
        "old_cell": {cell: _stat_summary(values) for cell, values in sorted(old_cell.items())},
        "dataset_record_count": len(dataset_rows),
        "dataset_scored_count": len(all_scores),
    }


def _cheap_features(
    record: dict[str, Any],
    predictor: Patch134GenePredictor,
    stats: dict[str, Any],
) -> dict[str, Any]:
    pred = predictor.predict(record)
    prior_norm = _clip01(_prior_score(record) / 1.5)
    coarse_stats = (stats.get("coarse") or {}).get(pred.coarse_cell) or stats.get("global") or {}
    old_stats = (stats.get("old_cell") or {}).get(pred.old_cell) or stats.get("global") or {}
    coarse_mean = _clip01(_safe_float(coarse_stats.get("mean"), _safe_float((stats.get("global") or {}).get("mean"), 0.5)))
    old_mean = _clip01(_safe_float(old_stats.get("mean"), _safe_float((stats.get("global") or {}).get("mean"), 0.5)))
    coarse_support = _safe_float(coarse_stats.get("count"), 0.0)
    old_support = _safe_float(old_stats.get("count"), 0.0)
    learned_quality = _clip01(0.46 * prior_norm + 0.34 * coarse_mean + 0.20 * old_mean)
    return {
        "coarse_cell": pred.coarse_cell,
        "fine_cell": pred.fine_cell,
        "predicted_old_cell": pred.old_cell,
        "patch134_score": pred.predicted_score,
        "prior_norm": prior_norm,
        "coarse_mean": coarse_mean,
        "old_mean": old_mean,
        "coarse_support": coarse_support,
        "old_support": old_support,
        "learned_quality": learned_quality,
    }


def _sequential_selector(
    records: list[dict[str, Any]],
    budget: int,
    predictor: Patch134GenePredictor,
    stats: dict[str, Any],
    *,
    mode: str,
    rng: random.Random | None = None,
) -> list[dict[str, Any]]:
    remaining = list(records)
    selected: list[dict[str, Any]] = []
    predicted_archive: dict[str, float] = {}
    selected_coarse: Counter[str] = Counter()
    if rng is not None:
        rng.shuffle(remaining)

    def score(record: dict[str, Any]) -> float:
        cheap = _cheap_features(record, predictor, stats)
        old_cell = str(cheap["predicted_old_cell"])
        coarse_cell = str(cheap["coarse_cell"])
        prior_norm = float(cheap["prior_norm"])
        old_base = predicted_archive.get(old_cell, 0.0)
        if mode == "patch134_no_coarse":
            cheap_quality = _clip01(0.72 * prior_norm + 0.28 * float(cheap["old_mean"]))
            coarse_bonus = 0.0
        elif mode == "patch134_no_quality_guard":
            cheap_quality = _clip01(0.22 * prior_norm + 0.54 * float(cheap["coarse_mean"]) + 0.24 * float(cheap["old_mean"]))
            coarse_bonus = 0.32 / math.sqrt(1.0 + selected_coarse[coarse_cell])
        elif mode == "patch134_no_archive_gain":
            cheap_quality = float(cheap["learned_quality"])
            return (
                0.70 * cheap_quality
                + 0.34 / math.sqrt(1.0 + selected_coarse[coarse_cell])
                + 0.20 * (1.0 if old_cell not in predicted_archive else 0.0)
                - 0.16 * max(0.0, 0.34 - prior_norm)
            )
        else:
            cheap_quality = float(cheap["learned_quality"])
            coarse_bonus = 0.28 / math.sqrt(1.0 + selected_coarse[coarse_cell])
        gain = max(0.0, cheap_quality - old_base)
        old_novelty = 1.0 if old_cell not in predicted_archive else 0.0
        support_uncertainty = 0.5 / math.sqrt(1.0 + float(cheap["coarse_support"]))
        quality_guard_penalty = 0.0 if mode == "patch134_no_quality_guard" else 0.42 * max(0.0, 0.34 - prior_norm)
        ranking_regret = 0.0 if mode == "patch134_no_quality_guard" else 0.12 * max(0.0, 0.64 - prior_norm)
        return (
            1.18 * gain
            + 0.36 * old_novelty
            + coarse_bonus
            + 0.18 * support_uncertainty
            + 0.14 * cheap_quality
            - quality_guard_penalty
            - ranking_regret
        )

    while remaining and len(selected) < budget:
        best = max(remaining, key=score)
        remaining.remove(best)
        selected.append(best)
        cheap = _cheap_features(best, predictor, stats)
        old_cell = str(cheap["predicted_old_cell"])
        selected_coarse[str(cheap["coarse_cell"])] += 1
        predicted_archive[old_cell] = max(predicted_archive.get(old_cell, 0.0), float(cheap["learned_quality"]))
    return selected


def _actual_pvoi_oracle(records: list[dict[str, Any]], budget: int, bins: int) -> list[dict[str, Any]]:
    remaining = list(records)
    selected: list[dict[str, Any]] = []
    archive: dict[str, float] = {}
    while remaining and len(selected) < budget:
        def score(record: dict[str, Any]) -> float:
            cell = _cell_id(record, bins)
            quality = _safe_float(record.get("quality"), 0.0)
            gain = quality if cell not in archive else max(0.0, quality - archive[cell])
            novelty = 1.0 if cell not in archive else 0.0
            return 1.20 * gain + 0.35 * novelty + 0.10 * _actual_likelihood(record)

        best = max(remaining, key=score)
        remaining.remove(best)
        selected.append(best)
        cell = _cell_id(best, bins)
        archive[cell] = max(archive.get(cell, 0.0), _safe_float(best.get("quality"), 0.0))
    return selected


def _audit_subset(
    *,
    policy: str,
    seed: int | None,
    records: list[dict[str, Any]],
    ideal_archive: dict[str, dict[str, Any]],
    bins: int,
    predictor: Patch134GenePredictor,
    source: str,
    repeat: int | None = None,
) -> dict[str, Any]:
    archive = _archive_from_records(records, bins)
    ideal_qd = sum(_safe_float(row.get("quality"), 0.0) for row in ideal_archive.values())
    run_qd = sum(_safe_float(row.get("quality"), 0.0) for row in archive.values())
    coverage_regret = 0.0
    cell_quality_regret = 0.0
    missing = 0
    for cell, ideal_record in ideal_archive.items():
        ideal_quality = _safe_float(ideal_record.get("quality"), 0.0)
        if cell not in archive:
            missing += 1
            coverage_regret += ideal_quality
        else:
            cell_quality_regret += max(0.0, ideal_quality - _safe_float(archive[cell].get("quality"), 0.0))
    descriptor_entropy, descriptor_entropy_norm = _entropy([_cell_id(record, bins) for record in records])
    coarse_labels = [predictor.predict(record).coarse_cell for record in records]
    coarse_entropy, coarse_entropy_norm = _entropy(coarse_labels)
    likelihoods = [_actual_likelihood(record) for record in records]
    victims = [_actual_victim(record) for record in records]
    areas = [_actual_area(record) for record in records]
    qualities = [_safe_float(record.get("quality"), 0.0) for record in records]
    best_quality_record = max(records, key=lambda row: _safe_float(row.get("quality"), 0.0)) if records else {}
    return {
        "policy": policy,
        "source": source,
        "seed": seed,
        "repeat": repeat,
        "selected_count": len(records),
        "archive_cells": len(archive),
        "ideal_cells": len(ideal_archive),
        "missing_ideal_cells": missing,
        "qd_h_observable": run_qd,
        "qd_h_observable_star": ideal_qd,
        "regret_qd_observable": max(0.0, ideal_qd - run_qd),
        "coverage_regret": coverage_regret,
        "cell_quality_regret": cell_quality_regret,
        "descriptor_entropy": descriptor_entropy,
        "descriptor_entropy_norm": descriptor_entropy_norm,
        "learned_coarse_entropy": coarse_entropy,
        "learned_coarse_entropy_norm": coarse_entropy_norm,
        "best_official_likelihood": max(likelihoods) if likelihoods else 0.0,
        "mean_official_likelihood": mean(likelihoods) if likelihoods else 0.0,
        "best_victim_rate": max(victims) if victims else 0.0,
        "mean_area_km2": mean(areas) if areas else 0.0,
        "best_quality": max(qualities) if qualities else 0.0,
        "mean_quality": mean(qualities) if qualities else 0.0,
        "quality_selected_official_likelihood": _actual_likelihood(best_quality_record) if best_quality_record else 0.0,
        "selected_ids": [str(record.get("candidate_id", "")) for record in records[:12]],
    }


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    return mean(values), stdev(values) if len(values) > 1 else 0.0


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = [
        "selected_count",
        "archive_cells",
        "ideal_cells",
        "missing_ideal_cells",
        "qd_h_observable",
        "qd_h_observable_star",
        "regret_qd_observable",
        "coverage_regret",
        "cell_quality_regret",
        "descriptor_entropy_norm",
        "learned_coarse_entropy_norm",
        "best_official_likelihood",
        "mean_official_likelihood",
        "quality_selected_official_likelihood",
        "best_victim_rate",
        "mean_area_km2",
        "best_quality",
        "mean_quality",
    ]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["policy"])].append(row)
    out: list[dict[str, Any]] = []
    for policy, items in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "policy": policy,
            "row_count": len(items),
            "source": items[0].get("source", ""),
        }
        seeds = sorted({int(item["seed"]) for item in items if item.get("seed") is not None})
        summary["seeds"] = seeds
        for field in fields:
            values = [_safe_float(item.get(field), 0.0) for item in items]
            avg, sd = _mean_std(values)
            summary[f"{field}_mean"] = avg
            summary[f"{field}_std"] = sd
        out.append(summary)
    return out


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row if key != "selected_ids"})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: value for key, value in row.items() if key in fields})


def _fmt(row: dict[str, Any], field: str, precision: int = 4) -> str:
    return f"{float(row.get(field + '_mean', 0.0)):.{precision}f} +/- {float(row.get(field + '_std', 0.0)):.{precision}f}"


def _decision(aggregate: list[dict[str, Any]]) -> dict[str, Any]:
    by_policy = {str(row["policy"]): row for row in aggregate}
    guarded = by_policy.get("shadow_patch134_guarded")
    if guarded is None:
        return {"passes_guard": False, "reason": "guarded_policy_missing"}
    guarded_regret = float(guarded.get("regret_qd_observable_mean", 0.0))
    guarded_entropy = float(guarded.get("descriptor_entropy_norm_mean", 0.0))
    comparators = [
        "shadow_official_prior",
        "shadow_random",
        "shadow_patch134_no_coarse",
        "shadow_patch134_no_quality_guard",
        "shadow_patch134_no_archive_gain",
    ]
    wins = []
    losses = []
    for name in comparators:
        row = by_policy.get(name)
        if row is None:
            continue
        other_regret = float(row.get("regret_qd_observable_mean", 0.0))
        if guarded_regret < other_regret:
            wins.append(name)
        else:
            losses.append(name)
    entropy_floor = 0.92 * max(
        float((by_policy.get("shadow_official_prior") or {}).get("descriptor_entropy_norm_mean", 0.0)),
        float((by_policy.get("shadow_random") or {}).get("descriptor_entropy_norm_mean", 0.0)),
    )
    passes = bool(len(wins) >= 3 and not losses and guarded_entropy >= entropy_floor)
    return {
        "passes_guard": passes,
        "guarded_regret_qd_observable_mean": guarded_regret,
        "guarded_descriptor_entropy_norm_mean": guarded_entropy,
        "wins_against": wins,
        "losses_or_ties_against": losses,
        "descriptor_entropy_floor": entropy_floor,
        "recommended_next_step": (
            "run a small online official-driver Patch135 continuation if the guard passes"
            if passes
            else "keep Patch134 coarse descriptors in shadow only; do not replace archive or generation"
        ),
    }


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Patch135 Guarded Learned-Descriptor Shadow Audit",
        "",
        "This audit keeps the official 4D archive unchanged and tests Patch134 learned coarse cells only as a budget-allocation shadow signal.",
        "",
        f"Selection budget: `{report['selection_budget']}`",
        f"Seeds: `{report['seeds']}`",
        f"Input records: `{report['record_count']}` from `{report['input_path_count']}` evaluation files",
        "",
        "## Aggregate",
        "",
        "| Policy | Rows | Cells | QD_H | Regret_QD obs | Coverage regret | Cell-quality regret | 4D entropy | Coarse entropy | Best likelihood | Mean likelihood |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(report["aggregate"], key=lambda item: float(item.get("regret_qd_observable_mean", 0.0))):
        lines.append(
            f"| {row['policy']} | {row['row_count']} | "
            f"{_fmt(row, 'archive_cells')} | {_fmt(row, 'qd_h_observable')} | "
            f"{_fmt(row, 'regret_qd_observable')} | {_fmt(row, 'coverage_regret')} | "
            f"{_fmt(row, 'cell_quality_regret')} | {_fmt(row, 'descriptor_entropy_norm')} | "
            f"{_fmt(row, 'learned_coarse_entropy_norm')} | "
            f"{_fmt(row, 'best_official_likelihood', 6)} | {_fmt(row, 'mean_official_likelihood', 6)} |"
        )
    decision = report["decision"]
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"- Guard passed: `{decision.get('passes_guard')}`",
            f"- Wins against: `{decision.get('wins_against')}`",
            f"- Losses/ties against: `{decision.get('losses_or_ties_against')}`",
            f"- Recommendation: {decision.get('recommended_next_step')}",
            "",
            "## Interpretation Guard",
            "",
            "- This is a retrospective shadow-selection audit over already evaluated official-driver pools.",
            "- `shadow_quality_oracle` and `shadow_actual_pvoi_oracle` use actual outcomes and are upper bounds, not deployable methods.",
            "- The deployable Patch134 selectors use candidate genes, the saved Patch134 gene branch, Patch134 coarse-cell priors, and SAREnv official parameter priors.",
            "- Passing this audit would justify a small online official-driver run, not direct learned-descriptor archive replacement.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    input_patterns = args.input_glob or DEFAULT_INPUT_GLOBS
    paths = _expand_inputs(root, input_patterns)
    records = _load_records(root, paths, include_component_runs=bool(args.include_component_runs))
    records = [record for record in records if record.get("_seed") is not None]
    if not records:
        raise SystemExit("No candidate records found for Patch135 shadow audit.")

    predictor = Patch134GenePredictor(root / args.patch134_model)
    dataset_rows = read_jsonl(root / args.patch134_dataset)
    stats = _build_patch134_stats(dataset_rows, predictor)
    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_seed_run: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        seed = int(record["_seed"])
        by_seed[seed].append(record)
        by_seed_run[(seed, str(record["_algorithm"]), str(record["_run_dir"]))].append(record)

    rows: list[dict[str, Any]] = []
    rng_master = random.Random(args.seed)
    for seed, seed_records in sorted(by_seed.items()):
        ideal_archive = _archive_from_records(seed_records, args.bins)
        budget = max(1, min(int(args.selection_budget), len(seed_records)))

        for (run_seed, algorithm, run_dir), run_records in sorted(by_seed_run.items()):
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
                    bins=args.bins,
                    predictor=predictor,
                )
            )

        rows.append(
            _audit_subset(
                policy="shadow_official_prior",
                source="cheap_selector",
                seed=seed,
                repeat=None,
                records=sorted(seed_records, key=_prior_score, reverse=True)[:budget],
                ideal_archive=ideal_archive,
                bins=args.bins,
                predictor=predictor,
            )
        )
        rows.append(
            _audit_subset(
                policy="shadow_quality_oracle",
                source="oracle_upper_bound",
                seed=seed,
                repeat=None,
                records=sorted(seed_records, key=lambda item: _safe_float(item.get("quality"), 0.0), reverse=True)[:budget],
                ideal_archive=ideal_archive,
                bins=args.bins,
                predictor=predictor,
            )
        )
        rows.append(
            _audit_subset(
                policy="shadow_actual_pvoi_oracle",
                source="oracle_upper_bound",
                seed=seed,
                repeat=None,
                records=_actual_pvoi_oracle(seed_records, budget, args.bins),
                ideal_archive=ideal_archive,
                bins=args.bins,
                predictor=predictor,
            )
        )
        for mode in [
            "patch134_guarded",
            "patch134_no_coarse",
            "patch134_no_quality_guard",
            "patch134_no_archive_gain",
        ]:
            selected = _sequential_selector(
                seed_records,
                budget,
                predictor,
                stats,
                mode=mode,
                rng=random.Random(rng_master.randrange(2**30) + seed),
            )
            rows.append(
                _audit_subset(
                    policy=f"shadow_{mode}",
                    source="cheap_selector",
                    seed=seed,
                    repeat=None,
                    records=selected,
                    ideal_archive=ideal_archive,
                    bins=args.bins,
                    predictor=predictor,
                )
            )
        for repeat in range(max(1, int(args.random_repeats))):
            local_rng = random.Random(args.seed * 1009 + seed * 97 + repeat)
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
                    bins=args.bins,
                    predictor=predictor,
                )
            )

    aggregate = _aggregate(rows)
    report = {
        "schema": "md_qd_swarm_patch135_guarded_learned_descriptor_shadow_v1",
        "input_globs": input_patterns,
        "input_path_count": len(paths),
        "record_count": len(records),
        "seeds": sorted(by_seed),
        "selection_budget": int(args.selection_budget),
        "bins": int(args.bins),
        "patch134_model": str((root / args.patch134_model).resolve()),
        "patch134_dataset": str((root / args.patch134_dataset).resolve()),
        "patch134_stats": stats,
        "rows": rows,
        "aggregate": aggregate,
        "decision": _decision(aggregate),
        "limits": [
            "Retrospective official-driver pool only; not an online optimizer run.",
            "The official 4D descriptor archive remains the scoring archive.",
            "Patch134 fine learned cells are not used for archive replacement.",
            "Oracle rows use actual outcomes and must not be described as deployable acquisition functions.",
        ],
    }
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "patch135_guarded_learned_descriptor_shadow.json", report)
    _write_csv(rows, output_dir / "patch135_shadow_rows.csv")
    _write_csv(aggregate, output_dir / "patch135_shadow_aggregate.csv")
    _write_markdown(report, output_dir / "patch135_guarded_learned_descriptor_shadow.md")
    print(json.dumps({"output_dir": str(output_dir), "rows": len(rows), "records": len(records)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
