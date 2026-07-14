"""Patch132 hierarchical learned descriptor shadow audit.

Patch131 showed a structural trade-off: fine learned cells calibrate official
score better, while coarse learned cells are more controllable from genes.  This
audit tests the next conservative design without changing the online archive:

* coarse latent cells are evaluated as a proposal/generation layer;
* fine latent cells are evaluated as a promotion/shadow-archive layer;
* the report measures representation regret, coarse-to-fine consistency, a
  shadow PVOI selector, and whether communication telemetry is actually
  measured rather than inferred from static topology genes.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import ExtraTreesClassifier

from mdqd.io import write_json


DEFAULT_DATASET = (
    "paper_notes/patch130_trajectory_collect_b72_s130_dataset/"
    "learned_descriptor_dataset.jsonl"
)
DEFAULT_OUTPUT_DIR = "paper_notes/patch132_hierarchical_learned_descriptor"
DESCRIPTOR_NAMES = [
    "formation_compactness",
    "search_dispersion",
    "communication_load",
    "path_aggressiveness",
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--latent-dim", type=int, default=8)
    parser.add_argument("--coarse-cells", type=int, default=12)
    parser.add_argument("--fine-cells", type=int, default=24)
    parser.add_argument("--hidden-dim", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=360)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--score-weight", type=float, default=1.0)
    parser.add_argument("--descriptor-weight", type=float, default=0.20)
    parser.add_argument("--align-weight", type=float, default=0.40)
    parser.add_argument("--landing-weight", type=float, default=0.20)
    parser.add_argument("--ranking-weight", type=float, default=0.22)
    parser.add_argument("--variance-weight", type=float, default=0.015)
    parser.add_argument("--pvoi-top-k", type=int, default=8)
    parser.add_argument("--seed", type=int, default=132)
    parser.add_argument("--device", default="auto")
    return parser


class HierarchicalDescriptorEncoder(torch.nn.Module):
    def __init__(
        self,
        behavior_dim: int,
        gene_dim: int,
        hidden_dim: int,
        latent_dim: int,
        old_cell_count: int,
    ) -> None:
        super().__init__()
        self.behavior_trunk = torch.nn.Sequential(
            torch.nn.Linear(behavior_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.SiLU(),
        )
        self.gene_trunk = torch.nn.Sequential(
            torch.nn.Linear(gene_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.SiLU(),
        )
        self.behavior_latent = torch.nn.Linear(hidden_dim, latent_dim)
        self.gene_latent = torch.nn.Linear(hidden_dim, latent_dim)
        self.score_head = torch.nn.Linear(latent_dim, 1)
        self.descriptor_head = torch.nn.Linear(latent_dim, len(DESCRIPTOR_NAMES))
        self.old_cell_head = torch.nn.Linear(latent_dim, old_cell_count)

    def forward(
        self, behavior_x: torch.Tensor, gene_x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        behavior_h = self.behavior_trunk(behavior_x)
        gene_h = self.gene_trunk(gene_x)
        behavior_z = self.behavior_latent(behavior_h)
        gene_z = self.gene_latent(gene_h)
        bounded_behavior = torch.tanh(behavior_z)
        score = self.score_head(bounded_behavior).squeeze(-1)
        descriptor = torch.sigmoid(self.descriptor_head(bounded_behavior))
        old_cell_logits = self.old_cell_head(torch.tanh(gene_z))
        return behavior_z, gene_z, score, descriptor, old_cell_logits


def read_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("official_score") is not None:
                rows.append(row)
    return rows


def numeric_feature_names(rows: list[dict[str, Any]], key: str) -> list[str]:
    names: set[str] = set()
    for row in rows:
        payload = row.get(key) or {}
        for name, value in payload.items():
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                names.add(str(name))
    return sorted(names)


def feature_matrix(rows: list[dict[str, Any]], key: str, names: list[str]) -> np.ndarray:
    matrix: list[list[float]] = []
    for row in rows:
        payload = row.get(key) or {}
        values: list[float] = []
        for name in names:
            value = payload.get(name, 0.0)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                value = 0.0
            values.append(float(value))
        matrix.append(values)
    return np.asarray(matrix, dtype=np.float32)


def normalize_train_val(
    x: np.ndarray, train_idx: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x[train_idx].mean(axis=0, keepdims=True)
    std = x[train_idx].std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return ((x - mean) / std).astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def make_batches(indices: np.ndarray, batch_size: int, rng: np.random.Generator) -> list[np.ndarray]:
    shuffled = np.array(indices, copy=True)
    rng.shuffle(shuffled)
    return [shuffled[start : start + batch_size] for start in range(0, len(shuffled), batch_size)]


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return ranks


def spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) != len(b) or len(a) < 3:
        return None
    ar = rankdata(np.asarray(a, dtype=float))
    br = rankdata(np.asarray(b, dtype=float))
    if float(np.std(ar)) <= 1e-12 or float(np.std(br)) <= 1e-12:
        return None
    value = float(np.corrcoef(ar, br)[0, 1])
    return value if math.isfinite(value) else None


def abs_pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) != len(b) or len(a) < 3:
        return None
    if float(np.std(a)) <= 1e-12 or float(np.std(b)) <= 1e-12:
        return None
    value = abs(float(np.corrcoef(a, b)[0, 1]))
    return value if math.isfinite(value) else None


def nearest_labels(points: np.ndarray, centers: np.ndarray) -> np.ndarray:
    diff = points[:, None, :] - centers[None, :, :]
    dist = np.sum(diff * diff, axis=2)
    return np.argmin(dist, axis=1).astype(int)


def old_cell_landing_holdout(
    gene_x: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    counts = Counter(labels[train_idx].tolist())
    majority = counts.most_common(1)[0][0]
    if len(counts) < 2:
        pred = np.asarray([majority] * len(val_idx), dtype=object)
    else:
        model = ExtraTreesClassifier(
            n_estimators=96,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        )
        model.fit(gene_x[train_idx], labels[train_idx])
        pred = model.predict(gene_x[val_idx])
    truth = labels[val_idx]
    return {
        "exact_accuracy": float(np.mean(pred == truth)) if len(truth) else 0.0,
        "majority_baseline": float(np.mean(np.asarray([majority] * len(truth), dtype=object) == truth))
        if len(truth)
        else 0.0,
        "train_unique_cells": int(len(counts)),
        "validation_unique_cells": int(len(set(truth.tolist()))),
    }


def archive_summary(labels: np.ndarray, quality: np.ndarray, official: np.ndarray, capacity: int) -> dict[str, Any]:
    grouped_quality: defaultdict[str, list[float]] = defaultdict(list)
    grouped_official: defaultdict[str, list[float]] = defaultdict(list)
    for index, label in enumerate(labels.tolist()):
        key = str(label)
        grouped_quality[key].append(float(quality[index]))
        grouped_official[key].append(float(official[index]))
    counts = np.asarray([len(values) for values in grouped_quality.values()], dtype=float)
    probs = counts / max(1.0, float(np.sum(counts)))
    entropy = float(-np.sum(probs * np.log(probs + 1e-12))) if len(probs) else 0.0
    entropy_occupied_norm = entropy / max(1e-12, math.log(len(probs))) if len(probs) > 1 else 0.0
    entropy_capacity_norm = entropy / max(1e-12, math.log(max(2, int(capacity)))) if len(probs) else 0.0
    quality_elites = [max(values) for values in grouped_quality.values()]
    official_elites = [max(values) for values in grouped_official.values()]
    return {
        "capacity": int(capacity),
        "occupied": int(len(grouped_quality)),
        "occupancy_ratio": float(len(grouped_quality) / max(1, int(capacity))),
        "entropy": entropy,
        "entropy_norm": entropy_occupied_norm,
        "entropy_capacity_norm": entropy_capacity_norm,
        "mean_cell_size": float(len(labels) / max(1, len(grouped_quality))),
        "max_cell_size": int(max(counts)) if len(counts) else 0,
        "quality_qd_sum": float(np.sum(quality_elites)) if quality_elites else 0.0,
        "official_qd_sum": float(np.sum(official_elites)) if official_elites else 0.0,
        "official_elite_mean": float(np.mean(official_elites)) if official_elites else 0.0,
    }


def ranking_reversal(labels: np.ndarray, reference: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    usable = 0
    reversed_pairs = 0
    grouped: defaultdict[str, list[int]] = defaultdict(list)
    for index, label in enumerate(labels.tolist()):
        grouped[str(label)].append(index)
    for indices in grouped.values():
        if len(indices) < 2:
            continue
        for left_pos, left in enumerate(indices):
            for right in indices[left_pos + 1 :]:
                ref_delta = float(reference[left] - reference[right])
                pred_delta = float(predicted[left] - predicted[right])
                if abs(ref_delta) <= 1e-12 or abs(pred_delta) <= 1e-12:
                    continue
                usable += 1
                if ref_delta * pred_delta < 0.0:
                    reversed_pairs += 1
    return {
        "usable_pairs": int(usable),
        "reversed_pairs": int(reversed_pairs),
        "ranking_reversal_rate": float(reversed_pairs / usable) if usable else None,
    }


def merge_gap(labels: np.ndarray, official: np.ndarray) -> dict[str, Any]:
    pair_count = 0
    total_gap = 0.0
    max_gap = 0.0
    grouped: defaultdict[str, list[int]] = defaultdict(list)
    for index, label in enumerate(labels.tolist()):
        grouped[str(label)].append(index)
    for indices in grouped.values():
        if len(indices) < 2:
            continue
        for left_pos, left in enumerate(indices):
            for right in indices[left_pos + 1 :]:
                gap = abs(float(official[left] - official[right]))
                pair_count += 1
                total_gap += gap
                max_gap = max(max_gap, gap)
    return {
        "same_cell_pair_count": int(pair_count),
        "mean_same_cell_official_gap": float(total_gap / pair_count) if pair_count else 0.0,
        "max_same_cell_official_gap": float(max_gap),
    }


def conditional_purity(child_labels: np.ndarray, parent_labels: np.ndarray) -> dict[str, Any]:
    grouped: defaultdict[str, list[int]] = defaultdict(list)
    for index, child in enumerate(child_labels.tolist()):
        grouped[str(child)].append(index)
    correct = 0
    total = 0
    entropies: list[float] = []
    child_to_parent: dict[str, int] = {}
    for child, indices in grouped.items():
        parents = [int(parent_labels[index]) for index in indices]
        counts = Counter(parents)
        parent, count = counts.most_common(1)[0]
        child_to_parent[child] = int(parent)
        correct += int(count)
        total += len(indices)
        probs = np.asarray(list(counts.values()), dtype=float) / max(1, len(indices))
        entropies.append(float(-np.sum(probs * np.log(probs + 1e-12))))
    return {
        "fine_to_coarse_majority_consistency": float(correct / total) if total else 0.0,
        "mean_conditional_entropy": float(np.mean(entropies)) if entropies else 0.0,
        "fine_cell_count": int(len(grouped)),
        "coarse_parent_count": int(len(set(child_to_parent.values()))),
        "child_to_parent": child_to_parent,
    }


def runtime_communication_proxy(rows: list[dict[str, Any]]) -> np.ndarray:
    values: list[float] = []
    for row in rows:
        genes = row.get("value_features") or {}
        behavior = row.get("behavior_features") or {}
        top_k = float(genes.get("neighbor_top_k", 0.0))
        radius = float(genes.get("communication_radius", 0.0))
        dropout = float(genes.get("dropout_rate", 0.0))
        delay = float(genes.get("message_delay", 0.0))
        relay = float(genes.get("relay_ratio", 0.0))
        leader = float(genes.get("leader_ratio", 0.0))
        pair_risk = float(behavior.get("metrics.pair_proximity_risk", 0.0))
        dispersion = float(behavior.get("metrics.team_dispersion", 0.0))
        action_delta = float(behavior.get("metrics.action_delta_mean", 0.0))
        topology = (top_k / 6.0) * min(1.0, radius / 24.0) * max(0.0, 1.0 - dropout)
        freshness = max(0.0, 1.0 - min(1.0, delay))
        role_mix = min(1.0, max(0.0, relay + leader))
        contact = pair_risk / max(1e-6, pair_risk + dispersion)
        value = 0.40 * topology + 0.20 * freshness + 0.20 * role_mix + 0.15 * contact + 0.05 * action_delta
        values.append(float(max(0.0, min(1.0, value))))
    return np.asarray(values, dtype=float)


def communication_telemetry_audit(
    rows: list[dict[str, Any]], descriptor: np.ndarray, official: np.ndarray, quality: np.ndarray
) -> dict[str, Any]:
    measured_patterns = (
        "packet",
        "message_count",
        "messages_sent",
        "messages_received",
        "dropped_message",
        "delivered_message",
        "neighbor_count_runtime",
        "runtime_neighbor",
    )
    candidate_fields: Counter[str] = Counter()
    for row in rows:
        for field in (row.get("behavior_features") or {}):
            lowered = str(field).lower()
            if any(pattern in lowered for pattern in measured_patterns):
                candidate_fields[str(field)] += 1
    runtime_proxy = runtime_communication_proxy(rows)
    static_comm = descriptor[:, 2].astype(float)
    has_measured = bool(candidate_fields)
    return {
        "has_measured_packet_or_neighbor_telemetry": has_measured,
        "measured_field_count": int(len(candidate_fields)),
        "measured_field_examples": [name for name, _ in candidate_fields.most_common(12)],
        "static_communication_load_abs_pearson_official": abs_pearson(static_comm, official.astype(float)),
        "static_communication_load_abs_pearson_quality": abs_pearson(static_comm, quality.astype(float)),
        "runtime_proxy_abs_pearson_official": abs_pearson(runtime_proxy, official.astype(float)),
        "runtime_proxy_abs_pearson_quality": abs_pearson(runtime_proxy, quality.astype(float)),
        "runtime_proxy_boundary": (
            "Topology genes plus proximity/dispersion/action-change opportunity; "
            "not packet telemetry and not a final communication descriptor."
        ),
        "instrumentation_contract": [
            "record per-step delivered message count per agent",
            "record top-k neighbor ids or runtime neighbor count per agent",
            "record message dropout/delay realizations, not only requested rates",
            "aggregate mean, p90, and temporal entropy into behavior_features",
        ],
    }


def pvoi_shadow_eval(
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    fine_labels: np.ndarray,
    coarse_labels: np.ndarray,
    official: np.ndarray,
    quality: np.ndarray,
    predicted: np.ndarray,
    top_k: int,
    seed: int,
) -> dict[str, Any]:
    fine_train_counts: Counter[str] = Counter(str(fine_labels[index]) for index in train_idx.tolist())
    coarse_train_counts: Counter[str] = Counter(str(coarse_labels[index]) for index in train_idx.tolist())
    train_official_elite: dict[str, float] = {}
    train_pred_elite: dict[str, float] = {}
    train_abs_residual: defaultdict[str, list[float]] = defaultdict(list)
    for index in train_idx.tolist():
        key = str(fine_labels[index])
        train_official_elite[key] = max(train_official_elite.get(key, -1e9), float(official[index]))
        train_pred_elite[key] = max(train_pred_elite.get(key, -1e9), float(predicted[index]))
        train_abs_residual[key].append(abs(float(predicted[index] - official[index])))
    global_residual = float(np.mean(np.abs(predicted[train_idx] - official[train_idx])))
    rows: list[dict[str, Any]] = []
    for index in val_idx.tolist():
        fine_key = str(fine_labels[index])
        coarse_key = str(coarse_labels[index])
        pred_elite = train_pred_elite.get(fine_key, -1e9)
        official_elite = train_official_elite.get(fine_key, -1e9)
        predicted_gain = float(predicted[index] - pred_elite) if pred_elite > -1e8 else float(predicted[index])
        actual_gain = float(official[index] - official_elite) if official_elite > -1e8 else float(official[index])
        expected_gain = max(0.0, predicted_gain)
        actual_archive_gain = max(0.0, actual_gain)
        residuals = train_abs_residual.get(fine_key) or [global_residual]
        uncertainty = float(np.std(residuals) + 1.0 / math.sqrt(1 + fine_train_counts.get(fine_key, 0)))
        novelty = float(
            0.5 / math.sqrt(1 + fine_train_counts.get(fine_key, 0))
            + 0.5 / math.sqrt(1 + coarse_train_counts.get(coarse_key, 0))
        )
        ranking_regret = float(np.mean(residuals))
        pvoi = expected_gain + 0.15 * uncertainty + 0.10 * novelty - 0.25 * ranking_regret - 0.02
        rows.append(
            {
                "index": int(index),
                "fine_label": fine_key,
                "coarse_label": coarse_key,
                "predicted_score": float(predicted[index]),
                "official_score": float(official[index]),
                "quality": float(quality[index]),
                "expected_gain": float(expected_gain),
                "actual_archive_gain": float(actual_archive_gain),
                "uncertainty_reduction_proxy": float(uncertainty),
                "descriptor_novelty": float(novelty),
                "ranking_regret_proxy": float(ranking_regret),
                "pvoi_score": float(pvoi),
            }
        )
    if not rows:
        return {"top_k": 0, "rows": []}
    k = max(1, min(int(top_k), len(rows)))

    def gain_sum(selected: list[dict[str, Any]]) -> float:
        return float(sum(float(row["actual_archive_gain"]) for row in selected))

    def mean_official(selected: list[dict[str, Any]]) -> float:
        return float(np.mean([float(row["official_score"]) for row in selected])) if selected else 0.0

    by_pvoi = sorted(rows, key=lambda row: float(row["pvoi_score"]), reverse=True)[:k]
    by_quality = sorted(rows, key=lambda row: float(row["quality"]), reverse=True)[:k]
    by_oracle = sorted(rows, key=lambda row: float(row["actual_archive_gain"]), reverse=True)[:k]
    rng = np.random.default_rng(seed)
    random_gains: list[float] = []
    random_officials: list[float] = []
    for _ in range(256):
        picked = rng.choice(len(rows), size=k, replace=False)
        selected = [rows[int(index)] for index in picked.tolist()]
        random_gains.append(gain_sum(selected))
        random_officials.append(mean_official(selected))
    pvoi_gain = gain_sum(by_pvoi)
    random_gain = float(np.mean(random_gains))
    return {
        "top_k": int(k),
        "candidate_count": int(len(rows)),
        "pvoi_actual_gain_sum": pvoi_gain,
        "quality_topk_actual_gain_sum": gain_sum(by_quality),
        "oracle_topk_actual_gain_sum": gain_sum(by_oracle),
        "random_expected_gain_sum": random_gain,
        "random_expected_gain_std": float(np.std(random_gains)),
        "pvoi_gain_vs_random": float(pvoi_gain - random_gain),
        "pvoi_mean_official": mean_official(by_pvoi),
        "quality_topk_mean_official": mean_official(by_quality),
        "random_expected_mean_official": float(np.mean(random_officials)),
        "selected_fine_cells": int(len({row["fine_label"] for row in by_pvoi})),
        "selected_coarse_cells": int(len({row["coarse_label"] for row in by_pvoi})),
        "top_rows": by_pvoi,
        "boundary": "Offline shadow selection: official scores are used only after selection for audit.",
    }


def main() -> int:
    args = build_argparser().parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    root = Path.cwd()
    dataset_path = root / args.dataset
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_rows(dataset_path)
    if len(rows) < 24:
        raise SystemExit(f"Need at least 24 rows for Patch132, got {len(rows)}")
    behavior_names = numeric_feature_names(rows, "behavior_features")
    gene_names = numeric_feature_names(rows, "value_features")
    if not behavior_names or not gene_names:
        raise SystemExit("Patch132 needs both behavior and gene numeric features.")

    behavior_x = feature_matrix(rows, "behavior_features", behavior_names)
    gene_x = feature_matrix(rows, "value_features", gene_names)
    official = np.asarray([float(row["official_score"]) for row in rows], dtype=np.float32)
    quality = np.asarray([float(row.get("quality", row["official_score"])) for row in rows], dtype=np.float32)
    descriptor = np.asarray([row.get("descriptor_values") or [0.0, 0.0, 0.0, 0.0] for row in rows], dtype=np.float32)
    descriptor = np.clip(descriptor, 0.0, 1.0)
    old_labels = np.asarray([str(row.get("descriptor_cell_id", "")) for row in rows], dtype=object)
    old_label_names = sorted(set(old_labels.tolist()))
    old_label_to_int = {label: index for index, label in enumerate(old_label_names)}
    old_label_y = np.asarray([old_label_to_int[str(label)] for label in old_labels], dtype=np.int64)

    rng = np.random.default_rng(args.seed)
    indices = np.arange(len(rows))
    rng.shuffle(indices)
    val_count = max(12, int(round(0.22 * len(rows))))
    val_idx = np.sort(indices[:val_count])
    train_idx = np.sort(indices[val_count:])
    if len(train_idx) < 16:
        raise SystemExit("Not enough training rows after split.")

    behavior_norm, behavior_mean, behavior_std = normalize_train_val(behavior_x, train_idx)
    gene_norm, gene_mean, gene_std = normalize_train_val(gene_x, train_idx)
    old_landing_ref = old_cell_landing_holdout(gene_norm, old_labels, train_idx, val_idx, args.seed + 31)

    device = choose_device(args.device)
    model = HierarchicalDescriptorEncoder(
        behavior_dim=behavior_norm.shape[1],
        gene_dim=gene_norm.shape[1],
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        old_cell_count=len(old_label_names),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    behavior_t = torch.tensor(behavior_norm, dtype=torch.float32, device=device)
    gene_t = torch.tensor(gene_norm, dtype=torch.float32, device=device)
    official_t = torch.tensor(official, dtype=torch.float32, device=device)
    descriptor_t = torch.tensor(descriptor, dtype=torch.float32, device=device)
    old_label_t = torch.tensor(old_label_y, dtype=torch.long, device=device)

    history: list[dict[str, Any]] = []
    for epoch in range(args.epochs):
        model.train()
        losses: list[float] = []
        for batch_np in make_batches(train_idx, args.batch_size, rng):
            batch = torch.tensor(batch_np, dtype=torch.long, device=device)
            behavior_z, gene_z, score_pred, desc_pred, old_cell_logits = model(behavior_t[batch], gene_t[batch])
            score_loss = torch.nn.functional.mse_loss(score_pred, official_t[batch])
            desc_loss = torch.nn.functional.mse_loss(desc_pred, descriptor_t[batch])
            align_loss = torch.nn.functional.smooth_l1_loss(torch.tanh(gene_z), torch.tanh(behavior_z.detach()))
            landing_loss = torch.nn.functional.cross_entropy(old_cell_logits, old_label_t[batch])
            ranking_loss = torch.zeros((), device=device)
            if len(batch_np) >= 2:
                left = torch.arange(len(batch_np), device=device)
                right = torch.roll(left, shifts=1)
                label_delta = official_t[batch][left] - official_t[batch][right]
                pred_delta = score_pred[left] - score_pred[right]
                mask = torch.abs(label_delta) > 1e-4
                if torch.any(mask):
                    ranking_loss = torch.relu(0.025 - torch.sign(label_delta[mask]) * pred_delta[mask]).mean()
            variance_penalty = torch.relu(0.25 - torch.std(torch.tanh(behavior_z), dim=0)).mean()
            loss = (
                args.score_weight * score_loss
                + args.descriptor_weight * desc_loss
                + args.align_weight * align_loss
                + args.landing_weight * landing_loss
                + args.ranking_weight * ranking_loss
                + args.variance_weight * variance_penalty
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        if epoch % max(1, args.epochs // 12) == 0 or epoch == args.epochs - 1:
            model.eval()
            with torch.no_grad():
                behavior_z, gene_z, score_pred, desc_pred, old_cell_logits = model(behavior_t, gene_t)
                val_score_mae = torch.mean(torch.abs(score_pred[val_idx] - official_t[val_idx])).item()
                val_desc_mae = torch.mean(torch.abs(desc_pred[val_idx] - descriptor_t[val_idx])).item()
                val_old_cell_acc = (
                    torch.argmax(old_cell_logits[val_idx], dim=1) == old_label_t[val_idx]
                ).float().mean().item()
                val_align = torch.nn.functional.smooth_l1_loss(
                    torch.tanh(gene_z[val_idx]), torch.tanh(behavior_z[val_idx])
                ).item()
            history.append(
                {
                    "epoch": int(epoch),
                    "loss_mean": float(np.mean(losses)) if losses else 0.0,
                    "validation_official_mae": val_score_mae,
                    "validation_descriptor_mae": val_desc_mae,
                    "validation_old_cell_head_accuracy": val_old_cell_acc,
                    "validation_gene_behavior_alignment_loss": val_align,
                }
            )

    model.eval()
    with torch.no_grad():
        behavior_z_t, gene_z_t, score_pred_t, desc_pred_t, old_cell_logits_t = model(behavior_t, gene_t)
    behavior_z = torch.tanh(behavior_z_t).detach().cpu().numpy()
    gene_z = torch.tanh(gene_z_t).detach().cpu().numpy()
    score_pred = score_pred_t.detach().cpu().numpy()
    desc_pred = desc_pred_t.detach().cpu().numpy()
    old_cell_pred = torch.argmax(old_cell_logits_t, dim=1).detach().cpu().numpy()

    coarse_cells = max(2, min(args.coarse_cells, len(train_idx)))
    fine_cells = max(coarse_cells + 1, min(args.fine_cells, len(train_idx)))
    coarse_kmeans = MiniBatchKMeans(
        n_clusters=coarse_cells,
        random_state=args.seed,
        batch_size=max(16, coarse_cells),
        n_init=10,
    )
    fine_kmeans = MiniBatchKMeans(
        n_clusters=fine_cells,
        random_state=args.seed + 1,
        batch_size=max(16, fine_cells),
        n_init=10,
    )
    coarse_kmeans.fit(behavior_z[train_idx])
    fine_kmeans.fit(behavior_z[train_idx])
    coarse_centers = np.asarray(coarse_kmeans.cluster_centers_, dtype=float)
    fine_centers = np.asarray(fine_kmeans.cluster_centers_, dtype=float)
    coarse_realized = nearest_labels(behavior_z, coarse_centers)
    fine_realized = nearest_labels(behavior_z, fine_centers)
    coarse_gene = nearest_labels(gene_z, coarse_centers)
    fine_gene = nearest_labels(gene_z, fine_centers)

    old_cell_head_val_accuracy = float(np.mean(old_cell_pred[val_idx] == old_label_y[val_idx]))
    coarse_train_landing = float(np.mean(coarse_realized[train_idx] == coarse_gene[train_idx]))
    coarse_val_landing = float(np.mean(coarse_realized[val_idx] == coarse_gene[val_idx]))
    fine_train_landing = float(np.mean(fine_realized[train_idx] == fine_gene[train_idx]))
    fine_val_landing = float(np.mean(fine_realized[val_idx] == fine_gene[val_idx]))

    old_archive = archive_summary(old_labels, quality.astype(float), official.astype(float), 6**4)
    old_reversal = ranking_reversal(old_labels, official.astype(float), quality.astype(float))
    old_merge = merge_gap(old_labels, official.astype(float))
    coarse_labels_str = np.asarray([f"hcoarse_{int(label):03d}" for label in coarse_realized], dtype=object)
    fine_labels_str = np.asarray([f"hfine_{int(label):03d}" for label in fine_realized], dtype=object)
    coarse_archive = archive_summary(coarse_labels_str, quality.astype(float), official.astype(float), coarse_cells)
    fine_archive = archive_summary(fine_labels_str, quality.astype(float), official.astype(float), fine_cells)
    fine_predicted_reversal = ranking_reversal(
        fine_labels_str, official.astype(float), score_pred.astype(float)
    )
    fine_quality_reversal = ranking_reversal(
        fine_labels_str, official.astype(float), quality.astype(float)
    )
    fine_merge = merge_gap(fine_labels_str, official.astype(float))
    hierarchy = conditional_purity(fine_realized, coarse_realized)
    pvoi_shadow = pvoi_shadow_eval(
        train_idx=train_idx,
        val_idx=val_idx,
        fine_labels=fine_realized,
        coarse_labels=coarse_realized,
        official=official.astype(float),
        quality=quality.astype(float),
        predicted=score_pred.astype(float),
        top_k=args.pvoi_top_k,
        seed=args.seed + 71,
    )
    communication_audit = communication_telemetry_audit(
        rows, descriptor=descriptor, official=official, quality=quality
    )

    val_score_mae = float(np.mean(np.abs(score_pred[val_idx] - official[val_idx])))
    train_score_mae = float(np.mean(np.abs(score_pred[train_idx] - official[train_idx])))
    val_desc_mae = float(np.mean(np.abs(desc_pred[val_idx] - descriptor[val_idx])))
    fine_reversal_rate = fine_predicted_reversal["ranking_reversal_rate"]
    old_landing = float(old_landing_ref["exact_accuracy"])
    coarse_landing_ratio = coarse_val_landing / max(1e-12, old_landing)
    fine_landing_ratio = fine_val_landing / max(1e-12, old_landing)
    coarse_landing_shortfall = max(0.0, 0.90 * old_landing - coarse_val_landing)
    fine_entropy_shortfall = max(0.0, 0.80 - float(fine_archive["entropy_norm"]))
    pvoi_shortfall = max(0.0, -float(pvoi_shadow.get("pvoi_gain_vs_random", 0.0)))
    representation_regret_proxy = (
        float(fine_merge["mean_same_cell_official_gap"])
        + float(fine_reversal_rate or 0.0)
        + coarse_landing_shortfall
        + 0.25 * fine_entropy_shortfall
        + 0.25 * pvoi_shortfall
    )
    old_representation_proxy = (
        float(old_merge["mean_same_cell_official_gap"])
        + float(old_reversal["ranking_reversal_rate"] or 0.0)
    )
    passes_shadow_gate = bool(
        coarse_val_landing >= 0.90 * old_landing
        and val_score_mae <= 0.04
        and float(fine_archive["entropy_norm"]) >= 0.80
        and (fine_reversal_rate is None or float(fine_reversal_rate) <= 0.06)
        and float(pvoi_shadow.get("pvoi_gain_vs_random", 0.0)) >= 0.0
    )

    report = {
        "schema": "md_qd_swarm_patch132_hierarchical_learned_descriptor_v1",
        "dataset": str(dataset_path.resolve()),
        "record_count": int(len(rows)),
        "train_count": int(len(train_idx)),
        "validation_count": int(len(val_idx)),
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "behavior_feature_count": int(len(behavior_names)),
        "gene_feature_count": int(len(gene_names)),
        "old_descriptor_cell_count": int(len(old_label_names)),
        "latent_dim": int(args.latent_dim),
        "coarse_cells": int(coarse_cells),
        "fine_cells": int(fine_cells),
        "metrics": {
            "train_official_mae": train_score_mae,
            "validation_official_mae": val_score_mae,
            "validation_descriptor_mae": val_desc_mae,
            "validation_official_spearman": spearman(official[val_idx], score_pred[val_idx]),
            "all_official_spearman": spearman(official, score_pred),
            "old_gene_to_cell_validation_accuracy": old_landing,
            "old_gene_to_cell_majority_baseline": old_landing_ref["majority_baseline"],
            "old_cell_head_validation_accuracy": old_cell_head_val_accuracy,
            "coarse_gene_to_realized_train_accuracy": coarse_train_landing,
            "coarse_gene_to_realized_validation_accuracy": coarse_val_landing,
            "coarse_landing_ratio_vs_old": coarse_landing_ratio,
            "fine_gene_to_realized_train_accuracy": fine_train_landing,
            "fine_gene_to_realized_validation_accuracy": fine_val_landing,
            "fine_landing_ratio_vs_old": fine_landing_ratio,
            "coarse_landing_shortfall_vs_90pct_old": coarse_landing_shortfall,
            "representation_regret_proxy": representation_regret_proxy,
            "old_representation_proxy": old_representation_proxy,
        },
        "old_descriptor": {
            "archive": old_archive,
            "quality_vs_official_ranking_reversal": old_reversal,
            "merge_gap": old_merge,
            "landing_predictability": old_landing_ref,
        },
        "coarse_proposal_layer": {
            "archive": coarse_archive,
            "gene_to_realized": {
                "train_exact_accuracy": coarse_train_landing,
                "validation_exact_accuracy": coarse_val_landing,
                "ratio_vs_old": coarse_landing_ratio,
            },
        },
        "fine_promotion_layer": {
            "archive": fine_archive,
            "predicted_score_vs_official_ranking_reversal": fine_predicted_reversal,
            "quality_vs_official_ranking_reversal": fine_quality_reversal,
            "merge_gap": fine_merge,
            "gene_to_realized": {
                "train_exact_accuracy": fine_train_landing,
                "validation_exact_accuracy": fine_val_landing,
                "ratio_vs_old": fine_landing_ratio,
            },
        },
        "coarse_to_fine_consistency": hierarchy,
        "pvoi_shadow_acquisition": pvoi_shadow,
        "communication_descriptor_audit": communication_audit,
        "decision": {
            "replace_online_archive_now": False,
            "adopt_phase": "A2-shadow: hierarchical learned descriptor acquisition audit",
            "passes_shadow_gate": passes_shadow_gate,
            "status": (
                "ready_for_guarded_outer_loop_shadow"
                if passes_shadow_gate
                else "diagnostic_only_needs_outer_regret_or_telemetry_repair"
            ),
            "gate_thresholds": {
                "coarse_landing_accuracy_at_least_90pct_old": 0.90 * old_landing,
                "validation_official_mae_max": 0.04,
                "fine_entropy_norm_min": 0.80,
                "fine_ranking_reversal_max": 0.06,
                "pvoi_gain_vs_random_min": 0.0,
            },
            "required_before_online_replacement": [
                "budgeted outer-loop high-fidelity Regret_QD improvement",
                "runtime packet/message telemetry for communication descriptor",
                "leakage-controlled multi-seed confirmation",
            ],
            "safe_feedback_principle": (
                "High-fidelity feedback may calibrate promotion and cell-local uncertainty, "
                "but must not globally dominate offspring generation."
            ),
        },
        "history": history,
        "feature_names": {
            "behavior": behavior_names,
            "gene": gene_names,
        },
    }

    model_path = output_dir / "hierarchical_learned_descriptor.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "behavior_feature_names": behavior_names,
            "gene_feature_names": gene_names,
            "behavior_mean": behavior_mean,
            "behavior_std": behavior_std,
            "gene_mean": gene_mean,
            "gene_std": gene_std,
            "coarse_kmeans_centers": coarse_centers,
            "fine_kmeans_centers": fine_centers,
            "old_label_names": old_label_names,
            "args": vars(args),
        },
        model_path,
    )
    report["model_path"] = str(model_path.resolve())
    write_json(output_dir / "hierarchical_learned_descriptor.json", report)
    md_lines = [
        "# Patch132 Hierarchical Learned Descriptor Shadow Audit",
        "",
        f"- Records: `{len(rows)}`",
        f"- Device: `{device}`",
        f"- Coarse/fine cells: `{coarse_archive['occupied']}/{coarse_archive['capacity']}` / "
        f"`{fine_archive['occupied']}/{fine_archive['capacity']}`",
        f"- Validation official MAE: `{val_score_mae:.6f}`",
        f"- All official Spearman: `{report['metrics']['all_official_spearman']}`",
        f"- Old gene-to-cell validation accuracy: `{old_landing:.4f}`",
        f"- Coarse gene-to-realized validation accuracy: `{coarse_val_landing:.4f}` "
        f"(ratio `{coarse_landing_ratio:.4f}`)",
        f"- Fine gene-to-realized validation accuracy: `{fine_val_landing:.4f}` "
        f"(ratio `{fine_landing_ratio:.4f}`)",
        f"- Fine predicted-score ranking reversal: `{fine_reversal_rate}`",
        f"- Fine merge gap: `{float(fine_merge['mean_same_cell_official_gap']):.6f}`",
        f"- Representation regret proxy: `{representation_regret_proxy:.6f}`",
        f"- PVOI gain vs random: `{float(pvoi_shadow.get('pvoi_gain_vs_random', 0.0)):.6f}`",
        "",
        "## Communication Telemetry",
        "",
        f"- Measured packet/neighbor telemetry present: "
        f"`{communication_audit['has_measured_packet_or_neighbor_telemetry']}`",
        f"- Static communication abs Pearson with official: "
        f"`{communication_audit['static_communication_load_abs_pearson_official']}`",
        f"- Runtime proxy abs Pearson with official: "
        f"`{communication_audit['runtime_proxy_abs_pearson_official']}`",
        "- Boundary: the runtime proxy is not measured packet telemetry.",
        "",
        "## Decision",
        "",
        f"- Replace online archive now: `{report['decision']['replace_online_archive_now']}`",
        f"- Passes shadow gate: `{passes_shadow_gate}`",
        f"- Status: `{report['decision']['status']}`",
        "- Online adoption still requires an outer-loop high-fidelity Regret_QD win.",
        "",
    ]
    (output_dir / "hierarchical_learned_descriptor.md").write_text(
        "\n".join(md_lines), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
