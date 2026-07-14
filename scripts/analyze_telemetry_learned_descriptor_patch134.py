"""Patch134 telemetry-backed learned descriptor shadow audit.

Patch132 rejected online learned descriptors because the representation was
calibrated but not controllable, and because communication was still only a
weak proxy.  Patch133 repaired local runtime communication telemetry.  This
audit uses the Patch134 trajectory-backed telemetry dataset to test the next
gate:

* raw trajectory artifacts are encoded by a small Transformer;
* runtime communication telemetry is consumed as behavior evidence;
* a gene branch is trained to land in the trajectory-derived latent cells;
* online archive replacement remains disabled until the shadow gates and an
  outer-loop high-fidelity Regret_QD comparison both pass.
"""

from __future__ import annotations

import argparse
import glob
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
    "paper_notes/patch134_telemetry_collect_b72_s134_dataset/"
    "learned_descriptor_dataset.jsonl"
)
DEFAULT_OUTPUT_DIR = "paper_notes/patch134_telemetry_learned_descriptor"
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
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--max-agents", type=int, default=6)
    parser.add_argument("--latent-dim", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=160)
    parser.add_argument("--coarse-cells", type=int, default=8)
    parser.add_argument("--fine-cells", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=260)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--score-weight", type=float, default=1.0)
    parser.add_argument("--descriptor-weight", type=float, default=0.20)
    parser.add_argument("--align-weight", type=float, default=0.28)
    parser.add_argument("--landing-weight", type=float, default=0.18)
    parser.add_argument("--ranking-weight", type=float, default=0.24)
    parser.add_argument("--similarity-weight", type=float, default=0.08)
    parser.add_argument("--variance-weight", type=float, default=0.015)
    parser.add_argument("--pvoi-top-k", type=int, default=8)
    parser.add_argument("--seed", type=int, default=134)
    parser.add_argument("--device", default="auto")
    return parser


class TelemetryDescriptorEncoder(torch.nn.Module):
    def __init__(
        self,
        seq_len: int,
        seq_dim: int,
        behavior_dim: int,
        gene_dim: int,
        hidden_dim: int,
        latent_dim: int,
        old_cell_count: int,
    ) -> None:
        super().__init__()
        self.positional = torch.nn.Parameter(torch.zeros(1, seq_len, hidden_dim))
        self.trajectory_in = torch.nn.Sequential(
            torch.nn.Linear(seq_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.SiLU(),
        )
        layer = torch.nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 2,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.trajectory_encoder = torch.nn.TransformerEncoder(layer, num_layers=2)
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
        self.fusion = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim * 2, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.SiLU(),
        )
        self.behavior_latent = torch.nn.Linear(hidden_dim, latent_dim)
        self.gene_latent = torch.nn.Linear(hidden_dim, latent_dim)
        self.score_head = torch.nn.Linear(latent_dim, 1)
        self.descriptor_head = torch.nn.Linear(latent_dim, len(DESCRIPTOR_NAMES))
        self.old_cell_head = torch.nn.Linear(latent_dim, old_cell_count)

    def forward(
        self,
        trajectory_x: torch.Tensor,
        behavior_x: torch.Tensor,
        gene_x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        traj = self.trajectory_in(trajectory_x) + self.positional[:, : trajectory_x.shape[1], :]
        traj_h = self.trajectory_encoder(traj).mean(dim=1)
        behavior_h = self.behavior_trunk(behavior_x)
        fused = self.fusion(torch.cat([traj_h, behavior_h], dim=1))
        gene_h = self.gene_trunk(gene_x)
        behavior_z = self.behavior_latent(fused)
        gene_z = self.gene_latent(gene_h)
        bounded = torch.tanh(behavior_z)
        score = self.score_head(bounded).squeeze(-1)
        descriptor = torch.sigmoid(self.descriptor_head(bounded))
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
        values = []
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


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def make_batches(indices: np.ndarray, batch_size: int, rng: np.random.Generator) -> list[np.ndarray]:
    shuffled = np.array(indices, copy=True)
    rng.shuffle(shuffled)
    return [shuffled[start : start + batch_size] for start in range(0, len(shuffled), batch_size)]


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def trajectory_artifact_paths(row: dict[str, Any]) -> list[Path]:
    run_dir = Path(str(row.get("run_dir") or ""))
    candidate_id = str(row.get("candidate_id") or "")
    if not run_dir.exists() or not candidate_id:
        return []
    pattern = str(run_dir / "trajectories" / f"{candidate_id}_*.json")
    return sorted(Path(item) for item in glob.glob(pattern))


def resample_indices(length: int, count: int) -> np.ndarray:
    if length <= 0:
        return np.zeros(count, dtype=int)
    if count <= 1:
        return np.asarray([0], dtype=int)
    return np.clip(np.round(np.linspace(0, length - 1, count)).astype(int), 0, length - 1)


def mission_bits(payload: dict[str, Any]) -> tuple[float, float]:
    name = str(payload.get("task_type") or payload.get("mission_id") or "").lower()
    return (
        1.0 if "rescue" in name or "search" in name else 0.0,
        1.0 if "formation" in name else 0.0,
    )


def trajectory_tensor_for_row(
    row: dict[str, Any],
    seq_len: int,
    max_agents: int,
) -> tuple[np.ndarray, bool, int]:
    feature_dim = max_agents * 4 + 6
    out = np.zeros((seq_len, feature_dim), dtype=np.float32)
    paths = trajectory_artifact_paths(row)
    if not paths:
        return out, False, 0
    artifacts: list[dict[str, Any]] = []
    for path in paths[:4]:
        payload = _load_json(path)
        if isinstance(payload, dict) and isinstance(payload.get("trajectory"), list):
            artifacts.append(payload)
    if not artifacts:
        return out, False, 0
    per_artifact = max(2, seq_len // max(1, len(artifacts)))
    cursor = 0
    for artifact in artifacts:
        traj = artifact.get("trajectory") or []
        if not isinstance(traj, list) or not traj:
            continue
        rescue_bit, formation_bit = mission_bits(artifact)
        indices = resample_indices(len(traj), per_artifact)
        previous: np.ndarray | None = None
        for local_step, idx in enumerate(indices.tolist()):
            if cursor >= seq_len:
                break
            frame = np.asarray(traj[idx], dtype=np.float32)
            if frame.ndim != 2 or frame.shape[1] < 2:
                continue
            agents = min(max_agents, frame.shape[0])
            xy = np.zeros((max_agents, 2), dtype=np.float32)
            xy[:agents] = frame[:agents, :2]
            if previous is None:
                delta = np.zeros_like(xy)
            else:
                delta = xy - previous
            previous = xy.copy()
            center = xy[:agents].mean(axis=0) if agents else np.zeros(2, dtype=np.float32)
            centered = xy - center[None, :]
            agent_features = np.concatenate([centered / 30.0, delta / 2.0], axis=1).reshape(-1)
            if agents >= 2:
                diffs = xy[:agents, None, :] - xy[None, :agents, :]
                pair_dist = np.sqrt(np.sum(diffs * diffs, axis=2))
                mean_pair = float(np.sum(pair_dist) / max(1, agents * (agents - 1)))
            else:
                mean_pair = 0.0
            tail = np.asarray(
                [
                    float(center[0] / 50.0),
                    float(center[1] / 50.0),
                    float(mean_pair / 30.0),
                    float(local_step / max(1, len(indices) - 1)),
                    rescue_bit,
                    formation_bit,
                ],
                dtype=np.float32,
            )
            out[cursor] = np.concatenate([agent_features, tail]).astype(np.float32)
            cursor += 1
    return out, cursor > 0, len(artifacts)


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
    truth = labels[val_idx]
    if len(counts) < 2:
        pred = np.asarray([majority] * len(val_idx), dtype=object)
    else:
        model = ExtraTreesClassifier(
            n_estimators=128,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        )
        model.fit(gene_x[train_idx], labels[train_idx])
        pred = model.predict(gene_x[val_idx])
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
    quality_elites = [max(values) for values in grouped_quality.values()]
    official_elites = [max(values) for values in grouped_official.values()]
    return {
        "capacity": int(capacity),
        "occupied": int(len(grouped_quality)),
        "occupancy_ratio": float(len(grouped_quality) / max(1, int(capacity))),
        "entropy": entropy,
        "entropy_norm": entropy / max(1e-12, math.log(len(probs))) if len(probs) > 1 else 0.0,
        "entropy_capacity_norm": entropy / max(1e-12, math.log(max(2, int(capacity)))) if len(probs) else 0.0,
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
    train_counts: Counter[str] = Counter(str(fine_labels[index]) for index in train_idx.tolist())
    coarse_counts: Counter[str] = Counter(str(coarse_labels[index]) for index in train_idx.tolist())
    train_elite: dict[str, float] = {}
    pred_elite: dict[str, float] = {}
    residuals: defaultdict[str, list[float]] = defaultdict(list)
    for index in train_idx.tolist():
        key = str(fine_labels[index])
        train_elite[key] = max(train_elite.get(key, -1e9), float(official[index]))
        pred_elite[key] = max(pred_elite.get(key, -1e9), float(predicted[index]))
        residuals[key].append(abs(float(predicted[index] - official[index])))
    global_residual = float(np.mean(np.abs(predicted[train_idx] - official[train_idx])))
    rows: list[dict[str, Any]] = []
    for index in val_idx.tolist():
        fine_key = str(fine_labels[index])
        coarse_key = str(coarse_labels[index])
        pred_base = pred_elite.get(fine_key, -1e9)
        official_base = train_elite.get(fine_key, -1e9)
        expected_gain = max(0.0, float(predicted[index] - pred_base)) if pred_base > -1e8 else float(predicted[index])
        actual_gain = max(0.0, float(official[index] - official_base)) if official_base > -1e8 else float(official[index])
        local_residuals = residuals.get(fine_key) or [global_residual]
        uncertainty = float(np.std(local_residuals) + 1.0 / math.sqrt(1 + train_counts.get(fine_key, 0)))
        novelty = float(
            0.5 / math.sqrt(1 + train_counts.get(fine_key, 0))
            + 0.5 / math.sqrt(1 + coarse_counts.get(coarse_key, 0))
        )
        ranking_regret = float(np.mean(local_residuals))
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
                "actual_archive_gain": float(actual_gain),
                "pvoi_score": float(pvoi),
            }
        )
    if not rows:
        return {"candidate_count": 0, "pvoi_gain_vs_random": 0.0}
    k = min(max(1, top_k), len(rows))
    by_pvoi = sorted(rows, key=lambda row: row["pvoi_score"], reverse=True)[:k]
    by_quality = sorted(rows, key=lambda row: row["quality"], reverse=True)[:k]
    by_oracle = sorted(rows, key=lambda row: row["actual_archive_gain"], reverse=True)[:k]

    def gain_sum(items: list[dict[str, Any]]) -> float:
        return float(sum(float(item["actual_archive_gain"]) for item in items))

    def mean_official(items: list[dict[str, Any]]) -> float:
        return float(np.mean([float(item["official_score"]) for item in items])) if items else 0.0

    rng = np.random.default_rng(seed)
    random_gains: list[float] = []
    random_officials: list[float] = []
    for _ in range(256):
        picked = rng.choice(len(rows), size=k, replace=False)
        selected = [rows[int(index)] for index in picked.tolist()]
        random_gains.append(gain_sum(selected))
        random_officials.append(mean_official(selected))
    pvoi_gain = gain_sum(by_pvoi)
    return {
        "top_k": int(k),
        "candidate_count": int(len(rows)),
        "pvoi_actual_gain_sum": pvoi_gain,
        "quality_topk_actual_gain_sum": gain_sum(by_quality),
        "oracle_topk_actual_gain_sum": gain_sum(by_oracle),
        "random_expected_gain_sum": float(np.mean(random_gains)),
        "random_expected_gain_std": float(np.std(random_gains)),
        "pvoi_gain_vs_random": float(pvoi_gain - float(np.mean(random_gains))),
        "pvoi_mean_official": mean_official(by_pvoi),
        "quality_topk_mean_official": mean_official(by_quality),
        "random_expected_mean_official": float(np.mean(random_officials)),
        "selected_fine_cells": int(len({row["fine_label"] for row in by_pvoi})),
        "selected_coarse_cells": int(len({row["coarse_label"] for row in by_pvoi})),
        "top_rows": by_pvoi,
    }


def communication_telemetry_audit(
    rows: list[dict[str, Any]],
    descriptor: np.ndarray,
    official: np.ndarray,
    quality: np.ndarray,
) -> dict[str, Any]:
    measured_patterns = (
        "communication_delivered_message_count",
        "communication_requested_message_count",
        "communication_dropped_message_count",
        "communication_runtime_neighbor_count",
        "communication_temporal_entropy",
        "communication_measured_runtime_telemetry",
    )
    field_counts: Counter[str] = Counter()
    measured_values: defaultdict[str, list[float]] = defaultdict(list)
    for row in rows:
        for field, value in (row.get("behavior_features") or {}).items():
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                continue
            lowered = str(field).lower()
            if any(pattern in lowered for pattern in measured_patterns):
                field_counts[str(field)] += 1
                measured_values[str(field)].append(float(value))
    delivered = np.asarray(
        [
            float((row.get("behavior_features") or {}).get("metrics.communication_delivered_message_count_mean", 0.0))
            for row in rows
        ],
        dtype=float,
    )
    runtime_load = np.asarray(
        [
            float((row.get("behavior_features") or {}).get("metrics.communication_load", descriptor[index, 2]))
            for index, row in enumerate(rows)
        ],
        dtype=float,
    )
    gene_profile = np.asarray(
        [
            float((row.get("behavior_features") or {}).get("metrics.communication_gene_profile_load", 0.0))
            for row in rows
        ],
        dtype=float,
    )
    telemetry_flag = np.asarray(
        [
            float((row.get("behavior_features") or {}).get("metrics.communication_measured_runtime_telemetry", 0.0))
            for row in rows
        ],
        dtype=float,
    )
    return {
        "has_measured_packet_or_neighbor_telemetry": bool(field_counts),
        "measured_field_count": int(len(field_counts)),
        "measured_field_examples": [name for name, _ in field_counts.most_common(16)],
        "measured_runtime_telemetry_rate": float(np.mean(telemetry_flag > 0.5)) if len(telemetry_flag) else 0.0,
        "runtime_communication_load_abs_pearson_official": abs_pearson(runtime_load, official.astype(float)),
        "runtime_communication_load_abs_pearson_quality": abs_pearson(runtime_load, quality.astype(float)),
        "delivered_message_count_abs_pearson_official": abs_pearson(delivered, official.astype(float)),
        "delivered_message_count_abs_pearson_quality": abs_pearson(delivered, quality.astype(float)),
        "gene_profile_abs_pearson_official": abs_pearson(gene_profile, official.astype(float)),
        "static_descriptor_abs_pearson_official": abs_pearson(descriptor[:, 2].astype(float), official.astype(float)),
        "boundary": (
            "This is local rollout message/neighbor telemetry. External official "
            "SAREnv/MARVEL packet-level instrumentation is still a separate gate."
        ),
    }


def pairwise_similarity_loss(z: torch.Tensor, descriptor: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
    if z.shape[0] < 3:
        return torch.zeros((), device=z.device)
    z_norm = torch.nn.functional.normalize(torch.tanh(z), dim=1)
    pred_sim = z_norm @ z_norm.T
    desc_dist = torch.cdist(descriptor, descriptor, p=2)
    score_dist = torch.abs(score[:, None] - score[None, :])
    target_sim = torch.exp(-2.0 * desc_dist - 4.0 * score_dist)
    eye = torch.eye(z.shape[0], dtype=torch.bool, device=z.device)
    return torch.nn.functional.mse_loss(pred_sim[~eye], target_sim[~eye])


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
    if len(rows) < 48:
        raise SystemExit(f"Need at least 48 rows for Patch134, got {len(rows)}")

    behavior_names = numeric_feature_names(rows, "behavior_features")
    gene_names = numeric_feature_names(rows, "value_features")
    if not behavior_names or not gene_names:
        raise SystemExit("Patch134 needs behavior and gene numeric features.")

    trajectory_rows: list[np.ndarray] = []
    trajectory_ok: list[bool] = []
    artifact_counts: list[int] = []
    for row in rows:
        tensor, ok, artifact_count = trajectory_tensor_for_row(row, args.seq_len, args.max_agents)
        trajectory_rows.append(tensor)
        trajectory_ok.append(ok)
        artifact_counts.append(artifact_count)
    trajectory_x = np.asarray(trajectory_rows, dtype=np.float32)
    trajectory_coverage = float(np.mean(np.asarray(trajectory_ok, dtype=float)))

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
    val_count = max(24, int(round(0.22 * len(rows))))
    val_idx = np.sort(indices[:val_count])
    train_idx = np.sort(indices[val_count:])
    if len(train_idx) < 32:
        raise SystemExit("Not enough training rows after split.")

    behavior_norm, behavior_mean, behavior_std = normalize_train_val(behavior_x, train_idx)
    gene_norm, gene_mean, gene_std = normalize_train_val(gene_x, train_idx)
    traj_mean = trajectory_x[train_idx].mean(axis=(0, 1), keepdims=True)
    traj_std = trajectory_x[train_idx].std(axis=(0, 1), keepdims=True)
    traj_std[traj_std < 1e-6] = 1.0
    trajectory_norm = ((trajectory_x - traj_mean) / traj_std).astype(np.float32)

    old_landing_ref = old_cell_landing_holdout(gene_norm, old_labels, train_idx, val_idx, args.seed + 17)
    device = choose_device(args.device)
    model = TelemetryDescriptorEncoder(
        seq_len=args.seq_len,
        seq_dim=trajectory_norm.shape[2],
        behavior_dim=behavior_norm.shape[1],
        gene_dim=gene_norm.shape[1],
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        old_cell_count=len(old_label_names),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    trajectory_t = torch.tensor(trajectory_norm, dtype=torch.float32, device=device)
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
            behavior_z, gene_z, score_pred, desc_pred, old_cell_logits = model(
                trajectory_t[batch],
                behavior_t[batch],
                gene_t[batch],
            )
            score_loss = torch.nn.functional.mse_loss(score_pred, official_t[batch])
            desc_loss = torch.nn.functional.mse_loss(desc_pred, descriptor_t[batch])
            align_loss = torch.nn.functional.smooth_l1_loss(torch.tanh(gene_z), torch.tanh(behavior_z.detach()))
            landing_loss = torch.nn.functional.cross_entropy(old_cell_logits, old_label_t[batch])
            sim_loss = pairwise_similarity_loss(behavior_z, descriptor_t[batch], official_t[batch])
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
                + args.similarity_weight * sim_loss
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
                behavior_z, gene_z, score_pred, desc_pred, old_cell_logits = model(
                    trajectory_t,
                    behavior_t,
                    gene_t,
                )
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
        behavior_z_t, gene_z_t, score_pred_t, desc_pred_t, old_cell_logits_t = model(
            trajectory_t,
            behavior_t,
            gene_t,
        )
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
    coarse_labels_str = np.asarray([f"tcoarse_{int(label):03d}" for label in coarse_realized], dtype=object)
    fine_labels_str = np.asarray([f"tfine_{int(label):03d}" for label in fine_realized], dtype=object)
    coarse_archive = archive_summary(coarse_labels_str, quality.astype(float), official.astype(float), coarse_cells)
    fine_archive = archive_summary(fine_labels_str, quality.astype(float), official.astype(float), fine_cells)
    fine_pred_reversal = ranking_reversal(fine_labels_str, official.astype(float), score_pred.astype(float))
    fine_quality_reversal = ranking_reversal(fine_labels_str, official.astype(float), quality.astype(float))
    fine_merge = merge_gap(fine_labels_str, official.astype(float))
    pvoi_shadow = pvoi_shadow_eval(
        train_idx=train_idx,
        val_idx=val_idx,
        fine_labels=fine_realized,
        coarse_labels=coarse_realized,
        official=official.astype(float),
        quality=quality.astype(float),
        predicted=score_pred.astype(float),
        top_k=args.pvoi_top_k,
        seed=args.seed + 91,
    )
    communication_audit = communication_telemetry_audit(
        rows, descriptor=descriptor, official=official, quality=quality
    )

    val_score_mae = float(np.mean(np.abs(score_pred[val_idx] - official[val_idx])))
    train_score_mae = float(np.mean(np.abs(score_pred[train_idx] - official[train_idx])))
    val_desc_mae = float(np.mean(np.abs(desc_pred[val_idx] - descriptor[val_idx])))
    fine_reversal_rate = fine_pred_reversal["ranking_reversal_rate"]
    old_landing = float(old_landing_ref["exact_accuracy"])
    coarse_landing_ratio = coarse_val_landing / max(1e-12, old_landing)
    fine_landing_ratio = fine_val_landing / max(1e-12, old_landing)
    coarse_landing_shortfall = max(0.0, 0.90 * old_landing - coarse_val_landing)
    fine_entropy_shortfall = max(0.0, 0.80 - float(fine_archive["entropy_norm"]))
    pvoi_shortfall = max(0.0, -float(pvoi_shadow.get("pvoi_gain_vs_random", 0.0)))
    telemetry_shortfall = max(0.0, 0.95 - float(communication_audit["measured_runtime_telemetry_rate"]))
    representation_regret_proxy = (
        float(fine_merge["mean_same_cell_official_gap"])
        + float(fine_reversal_rate or 0.0)
        + coarse_landing_shortfall
        + 0.25 * fine_entropy_shortfall
        + 0.25 * pvoi_shortfall
        + 0.10 * telemetry_shortfall
    )
    old_representation_proxy = (
        float(old_merge["mean_same_cell_official_gap"])
        + float(old_reversal["ranking_reversal_rate"] or 0.0)
    )
    passes_shadow_gate = bool(
        trajectory_coverage >= 0.95
        and communication_audit["measured_runtime_telemetry_rate"] >= 0.95
        and coarse_val_landing >= 0.90 * old_landing
        and val_score_mae <= 0.04
        and float(fine_archive["entropy_norm"]) >= 0.80
        and (fine_reversal_rate is None or float(fine_reversal_rate) <= 0.06)
        and float(pvoi_shadow.get("pvoi_gain_vs_random", 0.0)) >= 0.0
    )

    report = {
        "schema": "md_qd_swarm_patch134_telemetry_learned_descriptor_v1",
        "dataset": str(dataset_path.resolve()),
        "record_count": int(len(rows)),
        "train_count": int(len(train_idx)),
        "validation_count": int(len(val_idx)),
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "trajectory_coverage": trajectory_coverage,
        "trajectory_artifact_count_mean": float(np.mean(artifact_counts)) if artifact_counts else 0.0,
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
            "predicted_score_vs_official_ranking_reversal": fine_pred_reversal,
            "quality_vs_official_ranking_reversal": fine_quality_reversal,
            "merge_gap": fine_merge,
            "gene_to_realized": {
                "train_exact_accuracy": fine_train_landing,
                "validation_exact_accuracy": fine_val_landing,
                "ratio_vs_old": fine_landing_ratio,
            },
        },
        "pvoi_shadow_acquisition": pvoi_shadow,
        "communication_descriptor_audit": communication_audit,
        "decision": {
            "replace_online_archive_now": False,
            "adopt_phase": (
                "A3-guarded-outer-loop-shadow"
                if passes_shadow_gate
                else "A3-diagnostic-only"
            ),
            "passes_shadow_gate": passes_shadow_gate,
            "status": (
                "ready_for_guarded_outer_loop_shadow"
                if passes_shadow_gate
                else "needs_landing_or_ranking_or_outer_regret_repair"
            ),
            "gate_thresholds": {
                "trajectory_coverage_min": 0.95,
                "runtime_communication_telemetry_rate_min": 0.95,
                "coarse_landing_accuracy_at_least_90pct_old": 0.90 * old_landing,
                "validation_official_mae_max": 0.04,
                "fine_entropy_norm_min": 0.80,
                "fine_ranking_reversal_max": 0.06,
                "pvoi_gain_vs_random_min": 0.0,
            },
            "required_before_online_replacement": [
                "guarded outer-loop high-fidelity Regret_QD comparison",
                "multi-seed leakage-controlled confirmation",
                "external official SAREnv/MARVEL packet-level communication instrumentation",
            ],
            "selected_modifications": {
                "learned_descriptors": "adopt now as gated Phase A",
                "structure_conditioned_policy_branches": "defer to Phase B after guarded outer-loop shadow win",
                "value_decomposition_marl": (
                    "defer/modify to topology-conditioned CTDE or FACMAC-style critics; "
                    "do not claim QMIX for continuous drones without a separate learner benchmark"
                ),
            },
        },
        "history": history,
        "feature_names": {
            "behavior": behavior_names,
            "gene": gene_names,
        },
    }

    model_path = output_dir / "telemetry_learned_descriptor.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "behavior_feature_names": behavior_names,
            "gene_feature_names": gene_names,
            "behavior_mean": behavior_mean,
            "behavior_std": behavior_std,
            "gene_mean": gene_mean,
            "gene_std": gene_std,
            "trajectory_mean": traj_mean,
            "trajectory_std": traj_std,
            "coarse_kmeans_centers": coarse_centers,
            "fine_kmeans_centers": fine_centers,
            "old_label_names": old_label_names,
            "args": vars(args),
        },
        model_path,
    )
    report["model_path"] = str(model_path.resolve())
    write_json(output_dir / "telemetry_learned_descriptor.json", report)
    md_lines = [
        "# Patch134 Telemetry-Backed Learned Descriptor Shadow Audit",
        "",
        f"- Records: `{len(rows)}`",
        f"- Device: `{device}`",
        f"- Trajectory coverage: `{trajectory_coverage:.4f}`",
        f"- Runtime communication telemetry rate: "
        f"`{communication_audit['measured_runtime_telemetry_rate']:.4f}`",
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
        f"- Measured telemetry fields: `{communication_audit['measured_field_count']}`",
        f"- Runtime communication load abs Pearson with official: "
        f"`{communication_audit['runtime_communication_load_abs_pearson_official']}`",
        f"- Delivered message count abs Pearson with official: "
        f"`{communication_audit['delivered_message_count_abs_pearson_official']}`",
        f"- Boundary: {communication_audit['boundary']}",
        "",
        "## Decision",
        "",
        f"- Replace online archive now: `{report['decision']['replace_online_archive_now']}`",
        f"- Passes shadow gate: `{passes_shadow_gate}`",
        f"- Status: `{report['decision']['status']}`",
        "- Learned descriptors are the only adopted immediate modification; structure branches and value-decomposition MARL remain gated follow-ups.",
        "",
    ]
    (output_dir / "telemetry_learned_descriptor.md").write_text(
        "\n".join(md_lines), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
