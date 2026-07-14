"""Patch131 landing-aware learned descriptor shadow audit.

This patch does not replace the online archive.  It tests whether a learned
descriptor can close the missing representation-to-control loop by aligning a
realized behavior embedding with a gene-conditioned embedding before high
fidelity evaluation is spent.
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
DEFAULT_OUTPUT_DIR = "paper_notes/patch131_landing_aware_learned_descriptor"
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
    parser.add_argument("--latent-cells", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=420)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--score-weight", type=float, default=1.0)
    parser.add_argument("--descriptor-weight", type=float, default=0.22)
    parser.add_argument("--align-weight", type=float, default=0.42)
    parser.add_argument("--landing-weight", type=float, default=0.18)
    parser.add_argument("--ranking-weight", type=float, default=0.18)
    parser.add_argument("--variance-weight", type=float, default=0.015)
    parser.add_argument("--seed", type=int, default=131)
    parser.add_argument("--device", default="auto")
    return parser


class LandingAwareDescriptorEncoder(torch.nn.Module):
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
        self.descriptor_head = torch.nn.Linear(latent_dim, 4)
        self.old_cell_head = torch.nn.Linear(latent_dim, old_cell_count)

    def forward(
        self, behavior_x: torch.Tensor, gene_x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        behavior_h = self.behavior_trunk(behavior_x)
        gene_h = self.gene_trunk(gene_x)
        behavior_z = self.behavior_latent(behavior_h)
        gene_z = self.gene_latent(gene_h)
        z_view = torch.tanh(behavior_z)
        score = self.score_head(z_view).squeeze(-1)
        descriptor = torch.sigmoid(self.descriptor_head(z_view))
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
                names.add(name)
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


def normalize_train_val(x: np.ndarray, train_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    entropy_norm = entropy / max(1e-12, math.log(len(probs))) if len(probs) > 1 else 0.0
    quality_elites = [max(values) for values in grouped_quality.values()]
    official_elites = [max(values) for values in grouped_official.values()]
    return {
        "capacity": int(capacity),
        "occupied": int(len(grouped_quality)),
        "occupancy_ratio": float(len(grouped_quality) / max(1, int(capacity))),
        "entropy": entropy,
        "entropy_norm": entropy_norm,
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
        "usable_pairs": usable,
        "reversed_pairs": reversed_pairs,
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
        "same_cell_pair_count": pair_count,
        "mean_same_cell_official_gap": float(total_gap / pair_count) if pair_count else 0.0,
        "max_same_cell_official_gap": float(max_gap),
    }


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
        raise SystemExit(f"Need at least 24 rows for Patch131, got {len(rows)}")

    behavior_names = numeric_feature_names(rows, "behavior_features")
    gene_names = numeric_feature_names(rows, "value_features")
    if not behavior_names or not gene_names:
        raise SystemExit("Patch131 needs both behavior and gene numeric features.")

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
    model = LandingAwareDescriptorEncoder(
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

    latent_cells = max(2, min(args.latent_cells, len(train_idx)))
    kmeans = MiniBatchKMeans(
        n_clusters=latent_cells,
        random_state=args.seed,
        batch_size=max(16, latent_cells),
        n_init=10,
    )
    train_realized_labels = kmeans.fit_predict(behavior_z[train_idx])
    centers = np.asarray(kmeans.cluster_centers_, dtype=float)
    realized_labels = nearest_labels(behavior_z, centers)
    gene_predicted_labels = nearest_labels(gene_z, centers)
    val_realized = realized_labels[val_idx]
    val_gene_predicted = gene_predicted_labels[val_idx]
    val_landing_accuracy = float(np.mean(val_realized == val_gene_predicted)) if len(val_idx) else 0.0
    train_landing_accuracy = float(
        np.mean(realized_labels[train_idx] == gene_predicted_labels[train_idx])
    )
    old_cell_head_val_accuracy = float(np.mean(old_cell_pred[val_idx] == old_label_y[val_idx]))

    runtime_comm = runtime_communication_proxy(rows)
    static_comm = descriptor[:, 2].astype(float)
    communication_audit = {
        "static_communication_load_abs_pearson_official": abs_pearson(static_comm, official.astype(float)),
        "static_communication_load_abs_pearson_quality": abs_pearson(static_comm, quality.astype(float)),
        "runtime_proxy_abs_pearson_official": abs_pearson(runtime_comm, official.astype(float)),
        "runtime_proxy_abs_pearson_quality": abs_pearson(runtime_comm, quality.astype(float)),
        "runtime_proxy_definition": (
            "Topology gene pressure plus observed proximity/dispersion/action-change opportunity; "
            "this is still a proxy, not measured packet telemetry."
        ),
    }

    learned_labels_str = np.asarray([f"la_{int(label):03d}" for label in realized_labels], dtype=object)
    old_archive = archive_summary(old_labels, quality.astype(float), official.astype(float), 6**4)
    learned_archive = archive_summary(
        learned_labels_str, quality.astype(float), official.astype(float), latent_cells
    )
    old_predicted_reversal = ranking_reversal(old_labels, official.astype(float), quality.astype(float))
    learned_predicted_reversal = ranking_reversal(
        learned_labels_str, official.astype(float), score_pred.astype(float)
    )
    learned_quality_reversal = ranking_reversal(
        learned_labels_str, official.astype(float), quality.astype(float)
    )
    old_merge = merge_gap(old_labels, official.astype(float))
    learned_merge = merge_gap(learned_labels_str, official.astype(float))
    landing_ratio = val_landing_accuracy / max(1e-12, float(old_landing_ref["exact_accuracy"]))
    landing_shortfall = max(0.0, 0.90 * float(old_landing_ref["exact_accuracy"]) - val_landing_accuracy)
    learned_reversal_rate = learned_predicted_reversal["ranking_reversal_rate"]
    representation_regret_proxy = (
        float(learned_merge["mean_same_cell_official_gap"])
        + landing_shortfall
        + float(learned_reversal_rate or 0.0)
    )
    old_representation_proxy = (
        float(old_merge["mean_same_cell_official_gap"])
        + float(old_predicted_reversal["ranking_reversal_rate"] or 0.0)
    )

    val_score_mae = float(np.mean(np.abs(score_pred[val_idx] - official[val_idx])))
    train_score_mae = float(np.mean(np.abs(score_pred[train_idx] - official[train_idx])))
    val_desc_mae = float(np.mean(np.abs(desc_pred[val_idx] - descriptor[val_idx])))
    report = {
        "schema": "md_qd_swarm_patch131_landing_aware_learned_descriptor_v1",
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
        "latent_cells": int(latent_cells),
        "metrics": {
            "train_official_mae": train_score_mae,
            "validation_official_mae": val_score_mae,
            "validation_descriptor_mae": val_desc_mae,
            "validation_official_spearman": spearman(official[val_idx], score_pred[val_idx]),
            "all_official_spearman": spearman(official, score_pred),
            "old_gene_to_cell_validation_accuracy": old_landing_ref["exact_accuracy"],
            "old_gene_to_cell_majority_baseline": old_landing_ref["majority_baseline"],
            "old_cell_head_validation_accuracy": old_cell_head_val_accuracy,
            "landing_aware_gene_to_latent_train_accuracy": train_landing_accuracy,
            "landing_aware_gene_to_latent_validation_accuracy": val_landing_accuracy,
            "landing_accuracy_ratio_vs_old": landing_ratio,
            "landing_shortfall_vs_90pct_old": landing_shortfall,
            "representation_regret_proxy": representation_regret_proxy,
            "old_representation_proxy": old_representation_proxy,
        },
        "old_descriptor": {
            "archive": old_archive,
            "quality_vs_official_ranking_reversal": old_predicted_reversal,
            "merge_gap": old_merge,
            "landing_predictability": old_landing_ref,
        },
        "landing_aware_learned_descriptor": {
            "archive": learned_archive,
            "predicted_score_vs_official_ranking_reversal": learned_predicted_reversal,
            "quality_vs_official_ranking_reversal": learned_quality_reversal,
            "merge_gap": learned_merge,
            "gene_to_realized_latent": {
                "validation_exact_accuracy": val_landing_accuracy,
                "train_exact_accuracy": train_landing_accuracy,
            },
        },
        "communication_descriptor_audit": communication_audit,
        "decision": {
            "replace_online_archive_now": False,
            "adopt_phase": "A-shadow: landing-aware representation audit",
            "passes_shadow_gate": bool(
                val_landing_accuracy >= 0.90 * float(old_landing_ref["exact_accuracy"])
                and val_score_mae <= 0.04
                and float(learned_archive["entropy_norm"]) >= 0.80
                and (learned_reversal_rate is None or float(learned_reversal_rate) <= 0.06)
            ),
            "gate_thresholds": {
                "landing_accuracy_at_least_90pct_old": 0.90 * float(old_landing_ref["exact_accuracy"]),
                "validation_official_mae_max": 0.04,
                "latent_entropy_norm_min": 0.80,
                "latent_ranking_reversal_max": 0.06,
            },
            "reason": (
                "Use learned descriptors for calibration and shadow archive diagnostics only. "
                "Online replacement still requires improved high-fidelity Regret_QD in an outer-loop run."
            ),
        },
        "history": history,
        "feature_names": {
            "behavior": behavior_names,
            "gene": gene_names,
        },
    }

    model_path = output_dir / "landing_aware_learned_descriptor.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "behavior_feature_names": behavior_names,
            "gene_feature_names": gene_names,
            "behavior_mean": behavior_mean,
            "behavior_std": behavior_std,
            "gene_mean": gene_mean,
            "gene_std": gene_std,
            "kmeans_centers": centers,
            "old_label_names": old_label_names,
            "args": vars(args),
        },
        model_path,
    )
    report["model_path"] = str(model_path.resolve())
    write_json(output_dir / "landing_aware_learned_descriptor.json", report)
    md_lines = [
        "# Patch131 Landing-Aware Learned Descriptor Shadow Audit",
        "",
        f"- Records: `{len(rows)}`",
        f"- Device: `{device}`",
        f"- Behavior/gene features: `{len(behavior_names)}` / `{len(gene_names)}`",
        f"- Latent cells: `{learned_archive['occupied']}` / `{learned_archive['capacity']}`",
        f"- Latent entropy norm: `{float(learned_archive['entropy_norm']):.4f}`",
        f"- Validation official MAE: `{val_score_mae:.6f}`",
        f"- All official Spearman: `{report['metrics']['all_official_spearman']}`",
        f"- Old gene-to-cell validation accuracy: `{float(old_landing_ref['exact_accuracy']):.4f}`",
        f"- Landing-aware gene-to-latent validation accuracy: `{val_landing_accuracy:.4f}`",
        f"- Landing ratio vs old: `{landing_ratio:.4f}`",
        f"- Learned predicted-score ranking reversal: `{learned_reversal_rate}`",
        f"- Representation regret proxy: `{representation_regret_proxy:.6f}`",
        "",
        "## Communication Descriptor Audit",
        "",
        f"- Static communication abs Pearson with official: "
        f"`{communication_audit['static_communication_load_abs_pearson_official']}`",
        f"- Runtime proxy abs Pearson with official: "
        f"`{communication_audit['runtime_proxy_abs_pearson_official']}`",
        "- Boundary: the runtime proxy is not packet telemetry; it only marks the next instrumentation target.",
        "",
        "## Decision",
        "",
        f"- Replace online archive now: `{report['decision']['replace_online_archive_now']}`",
        f"- Passes shadow gate: `{report['decision']['passes_shadow_gate']}`",
        f"- Adopt phase: `{report['decision']['adopt_phase']}`",
        "",
    ]
    (output_dir / "landing_aware_learned_descriptor.md").write_text(
        "\n".join(md_lines), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
