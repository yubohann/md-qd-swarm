"""Collect tiny official MARVEL replay for O/P/Q-lite warmstart.

This script is a replay collector, not a trainer. It runs short official
TestWorker episodes with the pretrained MARVEL checkpoint and records the
observation/action-mask/action-semantics contract needed by O/P/Q-lite
supervised warmstart checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence


CANDIDATE_FEATURE_ORDER = (
    "predicted_compactness_delta",
    "predicted_dispersion_delta",
    "predicted_communication_margin_delta",
    "predicted_aggressiveness_delta",
    "frontier_cluster_id",
    "relative_agent_centroid_offset",
    "relative_neighbor_connectivity",
    "candidate_step_length",
    "candidate_heading_change",
)


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _add_project_path() -> None:
    root = project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marvel-root", default="external/public_benchmarks/MARVEL")
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260626_lite_replay")
    parser.add_argument("--descriptor-grounding-dir", default="paper_notes/marvel_opq_20260626_descriptor_grounding_m3")
    parser.add_argument("--map-indices", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--max-episode-step", type=int, default=16)
    parser.add_argument("--num-sim-steps", type=int, default=1)
    parser.add_argument("--n-agent", type=int, default=6)
    parser.add_argument("--fov", type=int, default=120)
    parser.add_argument("--sensor-range", type=float, default=10.0)
    parser.add_argument("--utility-range", type=float, default=9.0)
    parser.add_argument("--seed", type=int, default=20260626)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--save-gifs", action="store_true")
    parser.add_argument("--max-transitions-per-episode", type=int, default=0, help="0 keeps all policy calls.")
    parser.add_argument("--strict", action="store_true")
    return parser


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "detach"):
        return _jsonable(value.detach().cpu())
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        return float(value)
    except Exception:
        return str(value)


def _safe_mean(values: Sequence[Any]) -> float:
    rows: list[float] = []
    for value in values:
        try:
            number = float(value)
        except Exception:
            continue
        if math.isfinite(number):
            rows.append(number)
    return float(sum(rows) / len(rows)) if rows else 0.0


def _clip01(value: Any) -> float:
    try:
        number = float(value)
    except Exception:
        number = 0.0
    return max(0.0, min(1.0, number))


def _pairwise_distances(locations: Any) -> list[float]:
    import numpy as np

    arr = np.asarray(locations, dtype=float).reshape(-1, 2)
    distances: list[float] = []
    for i in range(len(arr)):
        for j in range(i + 1, len(arr)):
            distances.append(float(np.linalg.norm(arr[i] - arr[j])))
    return distances


def _communication_proxy(locations: Any, radius: float) -> dict[str, float]:
    import numpy as np

    arr = np.asarray(locations, dtype=float).reshape(-1, 2)
    n = int(len(arr))
    if n <= 1:
        return {
            "communication_connected_rate": 1.0,
            "communication_graph_density": 1.0,
            "communication_margin": 1.0,
            "communication_components": 1.0,
            "agent_pairwise_distance_mean": 0.0,
            "agent_spread_on_graph": 0.0,
        }
    distances = _pairwise_distances(arr)
    parent = list(range(n))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(a: int, b: int) -> None:
        ra = find(a)
        rb = find(b)
        if ra != rb:
            parent[rb] = ra

    edges = 0
    for i in range(n):
        for j in range(i + 1, n):
            if float(np.linalg.norm(arr[i] - arr[j])) <= radius:
                edges += 1
                union(i, j)
    components = len({find(i) for i in range(n)})
    max_edges = max(1.0, n * (n - 1) / 2)
    mean_distance = _safe_mean(distances)
    min_margin = min((float(radius) - distance for distance in distances), default=float(radius))
    return {
        "communication_connected_rate": 1.0 if components == 1 else 0.0,
        "communication_graph_density": float(edges / max_edges),
        "communication_margin": _clip01((min_margin + radius) / max(1.0e-9, 2.0 * radius)),
        "communication_components": float(components),
        "agent_pairwise_distance_mean": _clip01(mean_distance / max(1.0e-9, radius * 3.0)),
        "agent_spread_on_graph": _clip01(mean_distance / max(1.0e-9, radius * 3.0)),
    }


def _frontier_entropy(cluster_ids: Sequence[Any]) -> float:
    counts = Counter(str(item) for item in cluster_ids if item is not None)
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * math.log(max(1.0e-12, p))
    return _clip01(entropy / math.log(max(2, len(counts))))


def _sha256(path: Path) -> str:
    if not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_grounding_report(path: Path) -> dict[str, Any]:
    if not path.is_absolute():
        path = project_root() / path
    report_path = path / "descriptor_distribution_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"missing descriptor grounding report: {report_path}")
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"descriptor grounding report is not an object: {report_path}")
    return payload


def _landing_error(target: Sequence[float], realized: Sequence[float]) -> tuple[float, tuple[float, float, float, float]]:
    errors: list[float] = []
    for idx in range(4):
        try:
            errors.append(abs(float(target[idx]) - float(realized[idx])))
        except Exception:
            errors.append(0.0)
    l2 = math.sqrt(sum(value * value for value in errors) / max(1, len(errors)))
    return float(l2), (float(errors[0]), float(errors[1]), float(errors[2]), float(errors[3]))


def _transition_feature_rows(actions: Sequence[Any]) -> list[dict[str, Any]]:
    from method.marvel_descriptor_grounding import candidate_descriptor_features

    rows: list[dict[str, Any]] = []
    for item in actions:
        if isinstance(item, Mapping):
            rows.append(dict(candidate_descriptor_features(item)))
    return rows


def _candidate_feature_matrix(torch: Any, rows: Sequence[Mapping[str, Any]], *, device: Any) -> Any:
    matrix: list[list[float]] = []
    for row in rows:
        values: list[float] = []
        for key in CANDIDATE_FEATURE_ORDER:
            value = row.get(key, 0.0)
            try:
                values.append(float(value) if value is not None else 0.0)
            except Exception:
                values.append(0.0)
        matrix.append(values)
    if not matrix:
        matrix = [[0.0 for _ in CANDIDATE_FEATURE_ORDER]]
    return torch.tensor(matrix, dtype=torch.float32, device=device)


def _official_policy_with_pointer_features(policy: Any, observation: Sequence[Any]) -> tuple[Any, Any, Any]:
    import torch

    (
        node_inputs,
        node_padding_mask,
        edge_mask,
        current_index,
        current_edge,
        edge_padding_mask,
        frontier_distribution,
        headings_visited,
        neighbor_best_headings,
    ) = observation
    enhanced_node_feature = policy.encode_graph(node_inputs, node_padding_mask, edge_mask, frontier_distribution)
    current_node_feature, enhanced_current_node_feature = policy.decode_state(
        enhanced_node_feature,
        current_index,
        node_padding_mask,
    )
    embedding_dim = enhanced_node_feature.size()[2]
    batch_size = enhanced_node_feature.size()[0]
    num_best_headings = neighbor_best_headings.size()[2]
    current_state_feature = policy.current_embedding(
        torch.cat((enhanced_current_node_feature, current_node_feature), dim=-1)
    )
    neighboring_feature = torch.gather(
        enhanced_node_feature,
        1,
        current_edge.repeat(1, 1, embedding_dim),
    )
    enhanced_neighbor_best_headings = policy.best_headings_embedding(neighbor_best_headings)
    all_headings_visited = policy.visited_headings_embedding(headings_visited)
    all_neighbor_headings_visited = torch.gather(
        all_headings_visited,
        1,
        current_edge.repeat(1, 1, embedding_dim),
    )
    neighboring_nodes_feature = neighboring_feature.unsqueeze(2).repeat(1, 1, num_best_headings, 1)
    neighbor_headings_visited = all_neighbor_headings_visited.unsqueeze(2).repeat(1, 1, num_best_headings, 1)
    enhanced_neighbor_features = policy.neighboring_node_embedding(
        torch.cat(
            (neighboring_nodes_feature, neighbor_headings_visited, enhanced_neighbor_best_headings),
            dim=-1,
        )
    ).reshape(batch_size, -1, embedding_dim)
    current_mask = edge_padding_mask.unsqueeze(-1).repeat(1, 1, 1, num_best_headings).reshape(batch_size, 1, -1)
    logp = policy.pointer(current_state_feature, enhanced_neighbor_features, current_mask).squeeze(1)
    return logp, current_state_feature, enhanced_neighbor_features


def _episode_metric_payload(
    metrics: Mapping[str, Any],
    *,
    selected_locations: Any,
    candidate_feature_samples: Sequence[Mapping[str, Any]],
    sensor_range: float,
    previous_explored_rate: float,
) -> dict[str, Any]:
    overlap_hist = metrics.get("overlap_ratio_history") or []
    explored_hist = metrics.get("explored_rate_history") or []
    final_explored = float(metrics.get("explored_rate", explored_hist[-1] if isinstance(explored_hist, list) and explored_hist else 0.0))
    frontier_gains = [
        max(0.0, float(explored_hist[i]) - float(explored_hist[i - 1]))
        for i in range(1, len(explored_hist))
    ] if isinstance(explored_hist, list) else []
    fallback_gain = max(0.0, final_explored - float(previous_explored_rate)) / max(1, len(candidate_feature_samples))
    cluster_ids = [row.get("frontier_cluster_id") for row in candidate_feature_samples if isinstance(row, Mapping)]
    step_lengths = [float(row.get("candidate_step_length", 0.0)) for row in candidate_feature_samples if isinstance(row, Mapping)]
    heading_changes = [abs(float(row.get("candidate_heading_change", 0.0))) for row in candidate_feature_samples if isinstance(row, Mapping)]
    return {
        "travel_dist": float(metrics.get("travel_dist", 0.0)),
        "travel_dist_normalized": _clip01(float(metrics.get("travel_dist", 0.0)) / 520.0),
        "explored_rate": final_explored,
        "success_rate": 1.0 if bool(metrics.get("success_rate", False)) else 0.0,
        "mean_overlap_ratio": _safe_mean(overlap_hist if isinstance(overlap_hist, list) else []),
        "overlap_ratio_mean": _safe_mean(overlap_hist if isinstance(overlap_hist, list) else []),
        "final_overlap_ratio": float(overlap_hist[-1]) if isinstance(overlap_hist, list) and overlap_hist else 0.0,
        "explored_rate_history_len": len(explored_hist) if isinstance(explored_hist, list) else 0,
        "overlap_ratio_history_len": len(overlap_hist) if isinstance(overlap_hist, list) else 0,
        "frontier_cluster_entropy": _frontier_entropy(cluster_ids),
        "coverage_cluster_entropy": _frontier_entropy(cluster_ids),
        "frontier_advance_rate": _clip01((_safe_mean(frontier_gains) if frontier_gains else fallback_gain) * 128.0),
        "exploration_gain_per_step": _clip01(_safe_mean(frontier_gains) if frontier_gains else fallback_gain),
        "heading_change_rate": _clip01(_safe_mean(heading_changes) / 36.0),
        "candidate_step_length_mean": _safe_mean(step_lengths),
        "safety_correction_rate": 0.0,
        "collision_adjacent_rate": 0.0,
        **_communication_proxy(selected_locations, radius=float(sensor_range) * 0.9),
    }


class OPQLiteReplayRecorder:
    def __init__(
        self,
        *,
        torch: Any,
        base_policy: Any,
        episode_id: str,
        map_id: str,
        map_file: str,
        seed: int,
        desc_prime: Sequence[float],
        desc_source: str,
        descriptor_ood_status: str,
        checkpoint_hash: str,
        config_hash: str,
        n_agent: int,
        max_transitions: int = 0,
    ) -> None:
        self.torch = torch
        self.base_policy = base_policy
        self.episode_id = str(episode_id)
        self.map_id = str(map_id)
        self.map_file = str(map_file)
        self.seed = int(seed)
        self.desc_prime = tuple(float(x) for x in list(desc_prime)[:4])
        self.desc_source = str(desc_source)
        self.descriptor_ood_status = str(descriptor_ood_status)
        self.checkpoint_hash = str(checkpoint_hash)
        self.config_hash = str(config_hash)
        self.n_agent = int(n_agent)
        self.max_transitions = int(max_transitions)
        self.transitions: list[dict[str, Any]] = []
        self.tensor_rows: list[dict[str, Any]] = []
        self.prefix_rows: list[dict[str, Any]] = []
        self.call_count = 0
        self.mask_violation_count = 0
        self.entropies: list[float] = []
        self.valid_counts: list[int] = []
        self.action_counts: list[int] = []
        self.selected_candidate_features: list[dict[str, Any]] = []

    def __call__(self, *observation):
        from method.marvel_descriptor_replay import action_semantics_contract, observation_contract
        from method.marvel_opq_replay_schema import summarize_official_observation

        with self.torch.no_grad():
            logp, base_current_state, base_candidate_keys = _official_policy_with_pointer_features(self.base_policy, observation)
            valid = logp > -1.0e7
            prob = logp.exp()
            entropy = -(prob * logp).sum(dim=1)
            selected = logp.argmax(dim=1)
            batch_size = int(logp.shape[0])
            action_count = int(logp.shape[1])
            for batch_index in range(batch_size):
                valid_mask = [bool(value) for value in valid[batch_index].detach().cpu().tolist()]
                action = int(selected[batch_index].detach().cpu().item())
                if action >= len(valid_mask) or not valid_mask[action]:
                    self.mask_violation_count += 1
                semantics = action_semantics_contract(observation, valid_mask)
                actions = semantics.get("actions", []) if isinstance(semantics, dict) else []
                candidate_features = _transition_feature_rows(actions if isinstance(actions, list) else [])
                selected_features = candidate_features[action] if 0 <= action < len(candidate_features) else {}
                self.selected_candidate_features.append(dict(selected_features))
                candidate_feature_tensor = _candidate_feature_matrix(
                    self.torch,
                    candidate_features,
                    device=logp.device,
                )
                if int(candidate_feature_tensor.shape[0]) < action_count:
                    pad = self.torch.zeros(
                        action_count - int(candidate_feature_tensor.shape[0]),
                        len(CANDIDATE_FEATURE_ORDER),
                        dtype=candidate_feature_tensor.dtype,
                        device=candidate_feature_tensor.device,
                    )
                    candidate_feature_tensor = self.torch.cat((candidate_feature_tensor, pad), dim=0)
                if int(candidate_feature_tensor.shape[0]) > action_count:
                    candidate_feature_tensor = candidate_feature_tensor[:action_count]
                step_index = int(self.call_count // max(1, self.n_agent))
                agent_id = int(self.call_count % max(1, self.n_agent))
                entropy_value = float(entropy[batch_index].detach().cpu().item())
                official_logp_prefix = [
                    float(value)
                    for value in logp[batch_index].detach().cpu().reshape(-1)[:128].tolist()
                ]
                legacy_action_contract = {
                    "action_count": action_count,
                    "valid_action_count": int(sum(valid_mask)),
                    "valid_action_mask": valid_mask,
                    "official_action_index": action,
                    "candidate_action_index": None,
                    "target_action_index": None,
                    "residual_action_index": None,
                    "executed_action_index": action,
                    "executed_action_source": "official_checkpoint_greedy",
                }
                legacy_logit_contract = {
                    "official_logp_prefix": official_logp_prefix,
                    "candidate_logp_prefix": [],
                    "target_prob_prefix": [],
                    "residual_logp_prefix": [],
                    "official_entropy": entropy_value,
                    "candidate_entropy": None,
                    "residual_entropy": None,
                }
                self.entropies.append(entropy_value)
                self.valid_counts.append(int(sum(valid_mask)))
                self.action_counts.append(action_count)
                row = {
                    "schema": "md_qd_swarm_marvel_opq_replay_v1",
                    "descriptor_axes": ["compactness", "dispersion", "communication", "aggressiveness"],
                    "episode_id": self.episode_id,
                    "map_id": self.map_id,
                    "map_id_original": self.map_id,
                    "map_rotation_id": "original",
                    "split_id": "official_test",
                    "seed": self.seed,
                    "route_id": "official",
                    "agent_id": agent_id,
                    "step_index": step_index,
                    "map_file": self.map_file,
                    "desc_prime": list(self.desc_prime),
                    "descriptor_prime": list(self.desc_prime),
                    "desc_source": self.desc_source,
                    "descriptor_prime_source": self.desc_source,
                    "descriptor_ood_status": self.descriptor_ood_status,
                    "action": action,
                    "action_source": "official_checkpoint_greedy",
                    "route": "official",
                    "policy_id": "official_checkpoint",
                    "candidate_id": self.episode_id,
                    "map_index": int(self.map_id),
                    "call_index": int(self.call_count),
                    "obs_graph": summarize_official_observation(observation),
                    "observation_contract": observation_contract(observation),
                    "frontier_distribution": {
                        "shape": list(observation[6].shape) if len(observation) > 6 and hasattr(observation[6], "shape") else [],
                    },
                    "heading_features": {
                        "headings_visited_shape": list(observation[7].shape) if len(observation) > 7 and hasattr(observation[7], "shape") else [],
                        "neighbor_best_headings_shape": list(observation[8].shape) if len(observation) > 8 and hasattr(observation[8], "shape") else [],
                    },
                    "valid_action_mask": valid_mask,
                    "candidate_waypoint_heading_features": candidate_features,
                    "candidate_descriptor_features": candidate_features,
                    "action_contract": legacy_action_contract,
                    "action_semantics_contract": _jsonable(semantics),
                    "logit_contract": legacy_logit_contract,
                    "z_budget": 0.0,
                    "desired_snd": 0.0,
                    "archive_cell_target": "neutral_official",
                    "reward_components": {},
                    "official_metrics_step": {
                        "step_index": step_index,
                        "policy_call_index": int(self.call_count),
                        "action_count": action_count,
                        "valid_action_count": int(sum(valid_mask)),
                        "official_entropy": entropy_value,
                        "official_logp_prefix": official_logp_prefix,
                        "action_semantics_contract": _jsonable(semantics),
                    },
                    "official_metrics_episode": {},
                    "realized_descriptor_step": (0.0, 0.0, 0.0, 0.0),
                    "realized_descriptor_episode": (0.0, 0.0, 0.0, 0.0),
                    "landing_error": 0.0,
                    "landing_error_by_dimension": (0.0, 0.0, 0.0, 0.0),
                    "safety_correction": 0.0,
                    "overlap_delta": 0.0,
                    "travel_delta": 0.0,
                    "model_uncertainty": 0.0,
                    "policy_entropy": entropy_value,
                    "neutral_retention_score": 1.0,
                    "desc_ablation_effect": 0.0,
                    "generalization_gap_train_to_heldout": 0.0,
                    "log_alpha": 0.0,
                    "checkpoint_hash": self.checkpoint_hash,
                    "config_hash": self.config_hash,
                    "baseline_leakage_flag": False,
                    "map_morphology_tag": "",
                    "map_morphology_features": {},
                    "heldout_flag": False,
                    "collector_boundary": "official checkpoint replay for OPQ-lite supervised warmstart only; no training and no OPQ policy execution",
                }
                should_keep = self.max_transitions <= 0 or len(self.transitions) < self.max_transitions
                if should_keep:
                    self.transitions.append(row)
                    self.tensor_rows.append(
                        {
                            "episode_id": self.episode_id,
                            "map_id": self.map_id,
                            "seed": self.seed,
                            "call_index": int(self.call_count),
                            "step_index": step_index,
                            "agent_id": agent_id,
                            "action_count": action_count,
                            "base_current_state": base_current_state[batch_index].detach().cpu().float(),
                            "base_candidate_keys": base_candidate_keys[batch_index].detach().cpu().float(),
                            "base_logits": logp[batch_index].detach().cpu().float(),
                            "valid_action_mask": self.torch.tensor(valid_mask, dtype=self.torch.bool),
                            "candidate_descriptor_features": candidate_feature_tensor.detach().cpu().float(),
                            "official_action": self.torch.tensor(action, dtype=self.torch.long),
                            "desc_prime": self.torch.tensor(self.desc_prime, dtype=self.torch.float32),
                        }
                    )
                if len(self.prefix_rows) < 32:
                    self.prefix_rows.append(
                        {
                            "call_index": int(self.call_count),
                            "step_index": step_index,
                            "agent_id": agent_id,
                            "action_count": action_count,
                            "valid_action_count": int(sum(valid_mask)),
                            "selected_action": action,
                            "entropy": entropy_value,
                        }
                    )
                self.call_count += 1
            return logp

    def finalize(self, *, official_metrics_episode: Mapping[str, Any], realized_descriptor_episode: Sequence[float]) -> None:
        landing_l2, landing_by_dim = _landing_error(self.desc_prime, realized_descriptor_episode)
        episode_metrics = dict(_jsonable(official_metrics_episode))
        realized = tuple(float(x) for x in list(realized_descriptor_episode)[:4])
        for row in self.transitions:
            row["official_metrics_episode"] = episode_metrics
            row["realized_descriptor_episode"] = realized
            row["realized_descriptor_step"] = realized
            row["landing_error"] = landing_l2
            row["landing_error_by_dimension"] = landing_by_dim


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL OPQ-Lite Replay Collection",
        "",
        f"OK: `{report.get('ok')}`",
        f"training_started: `{report.get('training_started')}`",
        f"official_rollouts_started: `{report.get('official_rollouts_started')}`",
        f"transition rows: `{report.get('transition_count')}`",
        f"episode rows: `{report.get('episode_count')}`",
        f"tensor cache rows: `{report.get('tensor_cache_count')}`",
        f"schema validation ok: `{(report.get('validation') or {}).get('ok')}`",
        "",
        "## Descriptor Boundary",
        "",
        f"accepted dimensions: `{report.get('accepted_descriptor_dimensions')}`",
        f"rejected/diagnostic dimensions: `{report.get('diagnostic_descriptor_dimensions')}`",
        "",
        "## Episodes",
        "",
        "| Episode | Map | Calls | Transitions | Explored | Success | Landing L2 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report.get("episode_summaries", []):
        metrics = row.get("metrics", {}) if isinstance(row, dict) else {}
        lines.append(
            "| "
            f"`{row.get('episode_id')}` | "
            f"{row.get('map_id')} | "
            f"{row.get('policy_call_count')} | "
            f"{row.get('transition_count')} | "
            f"{float(metrics.get('explored_rate', 0.0)):.4f} | "
            f"{float(metrics.get('success_rate', 0.0)):.1f} | "
            f"{float(row.get('landing_error', 0.0)):.4f} |"
        )
    lines.extend(
        [
            "",
            "Boundary: replay collection only. These rows are suitable for tiny O/P/Q-lite supervised warmstart checks, not weak/strong gates or paper claims.",
        ]
    )
    if report.get("error"):
        lines.extend(["", f"Error: `{report.get('error')}`"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    _add_project_path()
    from method.marvel_descriptor_grounding import realized_descriptor_from_episode
    from method.marvel_opq_replay_schema import MarvelOPQEpisode, validate_replay_rows, write_jsonl

    args = build_argparser().parse_args()
    root = project_root()
    marvel_root = Path(args.marvel_root)
    if not marvel_root.is_absolute():
        marvel_root = root / marvel_root
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    grounding_report = _load_grounding_report(Path(args.descriptor_grounding_dir))
    if not bool(grounding_report.get("g0_pass", False)):
        raise SystemExit(f"G0 descriptor grounding has not passed: {args.descriptor_grounding_dir}")
    neutral_desc = grounding_report.get("neutral_desc") or [0.0, 0.0, 0.0, 0.0]
    accepted_dims = [
        str(row.get("name"))
        for row in grounding_report.get("dimensions", [])
        if isinstance(row, dict) and bool(row.get("accepted", False))
    ]
    diagnostic_dims = [
        str(row.get("name"))
        for row in grounding_report.get("dimensions", [])
        if isinstance(row, dict) and not bool(row.get("accepted", False))
    ]

    config_payload = vars(args).copy()
    config_payload["neutral_desc"] = neutral_desc
    config_hash = hashlib.sha256(json.dumps(config_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    transitions: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    tensor_rows: list[dict[str, Any]] = []
    episode_summaries: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "schema": "md_qd_swarm_marvel_opq_lite_replay_collection_v1",
        "purpose": "opq_lite_supervised_warmstart_replay_only",
        "training_started": False,
        "official_rollouts_started": True,
        "b80_b120_b160_allowed": False,
        "paper_table_eligible": False,
        "marvel_root": str(marvel_root),
        "config": vars(args),
        "descriptor_grounding_dir": str(Path(args.descriptor_grounding_dir)),
        "neutral_desc": neutral_desc,
        "accepted_descriptor_dimensions": accepted_dims,
        "diagnostic_descriptor_dimensions": diagnostic_dims,
        "ok": False,
    }
    old_cwd = Path.cwd()
    try:
        os.environ.setdefault("MPLBACKEND", "Agg")
        os.chdir(marvel_root)
        sys.path.insert(0, str(marvel_root))

        import numpy as np
        import torch
        import test_parameter as tp
        import utils.test_worker as tw
        from utils.model import PolicyNet

        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
        device = torch.device(args.device)
        checkpoint_path = marvel_root / tp.load_path / "checkpoint.pth"
        checkpoint = torch.load(checkpoint_path, map_location=device)
        checkpoint_hash = _sha256(checkpoint_path)
        map_order = list(os.listdir("maps_test"))
        for map_index in args.map_indices:
            if int(map_index) < 0 or int(map_index) >= len(map_order):
                raise ValueError(f"map index {map_index} outside maps_test size {len(map_order)}")

        tw.SAVE_GIFS = bool(args.save_gifs)
        tp.SAVE_GIFS = bool(args.save_gifs)
        tw.MAX_EPISODE_STEP = int(args.max_episode_step)
        tw.NUM_SIM_STEPS = int(args.num_sim_steps)
        tp.MAX_EPISODE_STEP = int(args.max_episode_step)
        tp.NUM_SIM_STEPS = int(args.num_sim_steps)

        start = time.time()
        for map_index in args.map_indices:
            episode_seed = int(args.seed) + int(map_index) * 1009
            random.seed(episode_seed)
            np.random.seed(episode_seed)
            torch.manual_seed(episode_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(episode_seed)
            policy = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
            policy.load_state_dict(checkpoint["policy_model"])
            policy.eval()
            episode_id = f"official_map{int(map_index):04d}_seed{episode_seed}"
            recorder = OPQLiteReplayRecorder(
                torch=torch,
                base_policy=policy,
                episode_id=episode_id,
                map_id=str(map_index),
                map_file=str(map_order[int(map_index)]),
                seed=episode_seed,
                desc_prime=neutral_desc,
                desc_source="neutral",
                descriptor_ood_status="inside_feasible_envelope",
                checkpoint_hash=checkpoint_hash,
                config_hash=config_hash,
                n_agent=int(args.n_agent),
                max_transitions=int(args.max_transitions_per_episode),
            )
            worker = tw.TestWorker(
                meta_agent_id=0,
                policy_net=recorder,
                global_step=int(map_index),
                n_agent=int(args.n_agent),
                fov=int(args.fov),
                sensor_range=float(args.sensor_range),
                utility_range=float(args.utility_range),
                device=device,
                save_image=bool(args.save_gifs),
                greedy=True,
            )
            initial_explored_rate = float(worker.env.explored_rate)
            worker.run_episode()
            raw_metrics = _jsonable(worker.perf_metrics)
            compact_metrics = _episode_metric_payload(
                raw_metrics if isinstance(raw_metrics, Mapping) else {},
                selected_locations=_jsonable(worker.env.robot_locations),
                candidate_feature_samples=recorder.selected_candidate_features,
                sensor_range=float(args.sensor_range),
                previous_explored_rate=initial_explored_rate,
            )
            descriptor_payload = dict(compact_metrics)
            descriptor_payload["overlap_ratio_mean"] = compact_metrics.get("mean_overlap_ratio", 0.0)
            realized = realized_descriptor_from_episode({"episode": descriptor_payload})
            recorder.finalize(official_metrics_episode=raw_metrics, realized_descriptor_episode=realized)
            transitions.extend(recorder.transitions)
            tensor_rows.extend(recorder.tensor_rows)
            landing_l2, landing_by_dim = _landing_error(neutral_desc, realized)
            episode = MarvelOPQEpisode(
                episode_id=episode_id,
                map_id=str(map_index),
                map_id_original=str(map_index),
                map_rotation_id="original",
                split_id="official_test",
                seed=episode_seed,
                route_id="official",
                desc_prime=tuple(float(x) for x in list(neutral_desc)[:4]),
                desc_source="neutral",
                descriptor_ood_status="inside_feasible_envelope",
                official_metrics_episode=raw_metrics if isinstance(raw_metrics, dict) else {},
                realized_descriptor_episode=tuple(float(x) for x in realized),
                transitions_path=str(output_dir / "marvel_opq_lite_transitions.jsonl"),
                checkpoint_hash=checkpoint_hash,
                config_hash=config_hash,
                repeated_eval_count=1,
                corrected_archive_eligible=False,
                baseline_leakage_flag=False,
            )
            episode_payload = episode.to_dict()
            episode_payload["map_file"] = str(map_order[int(map_index)])
            episode_payload["landing_error"] = landing_l2
            episode_payload["landing_error_by_dimension"] = list(landing_by_dim)
            episode_payload["policy_call_count"] = int(recorder.call_count)
            episode_payload["transition_count"] = int(len(recorder.transitions))
            episode_payload["compact_metrics"] = compact_metrics
            episodes.append(episode_payload)
            episode_summaries.append(
                {
                    "episode_id": episode_id,
                    "map_id": str(map_index),
                    "map_file": str(map_order[int(map_index)]),
                    "seed": episode_seed,
                    "policy_call_count": int(recorder.call_count),
                    "transition_count": int(len(recorder.transitions)),
                    "mask_violation_count": int(recorder.mask_violation_count),
                    "mean_entropy": _safe_mean(recorder.entropies),
                    "mean_valid_action_count": _safe_mean(recorder.valid_counts),
                    "mean_action_count": _safe_mean(recorder.action_counts),
                    "metrics": compact_metrics,
                    "realized_descriptor_episode": list(realized),
                    "landing_error": landing_l2,
                    "landing_error_by_dimension": list(landing_by_dim),
                    "action_prefix": recorder.prefix_rows,
                }
            )

        validation = validate_replay_rows(transitions)
        tensor_cache_path = output_dir / "marvel_opq_lite_tensor_cache.pt"
        torch.save(
            {
                "schema": "md_qd_swarm_marvel_opq_lite_tensor_cache_v1",
                "purpose": "exact_pointer_layer_tensors_for_o_lite_neutral_retention_warmstart",
                "candidate_feature_order": list(CANDIDATE_FEATURE_ORDER),
                "desc_prime": [float(x) for x in list(neutral_desc)[:4]],
                "accepted_descriptor_dimensions": accepted_dims,
                "diagnostic_descriptor_dimensions": diagnostic_dims,
                "config_hash": config_hash,
                "checkpoint_hash": checkpoint_hash,
                "rows": tensor_rows,
            },
            tensor_cache_path,
        )
        report.update(
            {
                "ok": bool(validation.get("ok", False)),
                "elapsed_s": time.time() - start,
                "transition_count": len(transitions),
                "episode_count": len(episodes),
                "tensor_cache_count": len(tensor_rows),
                "validation": validation,
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_hash": checkpoint_hash,
                "checkpoint_episode": int(checkpoint.get("episode", -1)),
                "config_hash": config_hash,
                "episode_summaries": episode_summaries,
                "transitions_jsonl": str(output_dir / "marvel_opq_lite_transitions.jsonl"),
                "episodes_jsonl": str(output_dir / "marvel_opq_lite_episodes.jsonl"),
                "tensor_cache_pt": str(tensor_cache_path),
            }
        )
    except Exception as exc:
        report.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        os.chdir(old_cwd)

    write_jsonl(output_dir / "marvel_opq_lite_transitions.jsonl", transitions)
    write_jsonl(output_dir / "marvel_opq_lite_episodes.jsonl", episodes)
    (output_dir / "marvel_opq_lite_replay_report.json").write_text(
        json.dumps(_jsonable(report), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_opq_lite_replay_report.md", _jsonable(report))
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "ok": bool(report.get("ok", False)),
                "transitions": len(transitions),
                "episodes": len(episodes),
                "validation_ok": bool((report.get("validation") or {}).get("ok", False)),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if bool(report.get("ok", False)) or not args.strict else 1


if __name__ == "__main__":
    raise SystemExit(main())
