"""Replay schema helpers for official MARVEL A/B/C experiments.

The goal is to keep one dataset-adaptation contract across A residual SAC,
B sequence executor, and C robust archive. Records are intentionally explicit:
official MARVEL graph/action-mask tensors are summarized or serialized, while
official descriptors are computed from the official TestWorker metrics.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from method.marvel_official_contract import (
    OFFICIAL_DESCRIPTOR_NAMES,
    OFFICIAL_NATIVE_METRIC_KEYS,
    official_cell_id,
    official_descriptor,
    official_metric_quality,
)


MARVEL_REPLAY_SCHEMA = "md_qd_swarm_marvel_abc_replay_v1"
MARVEL_EPISODE_SCHEMA = "md_qd_swarm_marvel_abc_episode_v1"


def _to_list(value: Any) -> list[Any]:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list):
        return value
    return [value]


def _shape(value: Any) -> list[int]:
    if hasattr(value, "shape"):
        return [int(dim) for dim in value.shape]
    return []


def _flatten_prefix(value: Any, *, max_items: int = 256) -> list[float]:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "reshape"):
        value = value.reshape(-1)
    items = _to_list(value)
    out: list[float] = []
    for item in items[:max_items]:
        try:
            out.append(float(item))
        except Exception:
            out.append(float("nan"))
    return out


def _safe_mean(values: Iterable[float]) -> float:
    rows = [float(value) for value in values if math.isfinite(float(value))]
    return float(sum(rows) / len(rows)) if rows else 0.0


def _prob_entropy_from_logp(logp: Any, *, batch_index: int = 0) -> float:
    if not hasattr(logp, "detach"):
        return 0.0
    row = logp[batch_index].detach().cpu()
    prob = row.exp()
    entropy = -(prob * row).sum()
    return float(entropy.item())


def _argmax(logp: Any, *, batch_index: int = 0) -> int:
    if not hasattr(logp, "detach"):
        return 0
    return int(logp[batch_index].detach().cpu().argmax().item())


def _valid_mask(logp: Any, *, batch_index: int = 0) -> list[bool]:
    if not hasattr(logp, "detach"):
        return []
    row = logp[batch_index].detach().cpu()
    return [bool(value > -1.0e7) for value in row.tolist()]


def _row_prefix(logp: Any, *, batch_index: int = 0, max_items: int = 256) -> list[float]:
    if not hasattr(logp, "detach"):
        return []
    return _flatten_prefix(logp[batch_index], max_items=max_items)


def observation_contract(observation: tuple[Any, ...] | list[Any]) -> dict[str, Any]:
    """Summarize official MARVEL observation tensors without losing dimensions."""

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
    return {
        "node_inputs_shape": _shape(node_inputs),
        "node_padding_mask_shape": _shape(node_padding_mask),
        "edge_mask_shape": _shape(edge_mask),
        "current_index_shape": _shape(current_index),
        "current_edge_shape": _shape(current_edge),
        "edge_padding_mask_shape": _shape(edge_padding_mask),
        "frontier_distribution_shape": _shape(frontier_distribution),
        "headings_visited_shape": _shape(headings_visited),
        "neighbor_best_headings_shape": _shape(neighbor_best_headings),
        "node_inputs_prefix": _flatten_prefix(node_inputs, max_items=64),
        "current_index": _flatten_prefix(current_index, max_items=8),
        "current_edge_prefix": _flatten_prefix(current_edge, max_items=64),
        "edge_padding_mask_prefix": _flatten_prefix(edge_padding_mask, max_items=64),
        "frontier_distribution_prefix": _flatten_prefix(frontier_distribution, max_items=64),
        "headings_visited_prefix": _flatten_prefix(headings_visited, max_items=64),
        "neighbor_best_headings_prefix": _flatten_prefix(neighbor_best_headings, max_items=64),
    }


def _to_nested_list(value: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def action_semantics_contract(
    observation: tuple[Any, ...] | list[Any],
    valid_mask: list[bool],
) -> dict[str, Any]:
    """Record MARVEL action semantics needed for rotation/action audits.

    Official MARVEL flattens actions as:

    ``action_index = waypoint_slot * num_heading_candidates + heading_candidate_rank``.

    The rotation-equivariance audit cannot validate an action permutation from
    raw action indices alone. It needs each action's neighbor slot, neighbor node
    id, and candidate heading bins. This contract stores those compact semantics
    for every action in the current policy output.
    """

    (
        node_inputs,
        _node_padding_mask,
        _edge_mask,
        _current_index,
        current_edge,
        _edge_padding_mask,
        _frontier_distribution,
        _headings_visited,
        neighbor_best_headings,
    ) = observation
    node_rows = _to_nested_list(node_inputs)
    edge_rows = _to_nested_list(current_edge)
    heading_rows = _to_nested_list(neighbor_best_headings)
    try:
        node_feature_rows = node_rows[0]
    except Exception:
        node_feature_rows = []
    try:
        edge_slots = edge_rows[0]
    except Exception:
        edge_slots = []
    try:
        heading_slots = heading_rows[0]
    except Exception:
        heading_slots = []

    num_heading_candidates = len(heading_slots[0]) if heading_slots else 0
    actions: list[dict[str, Any]] = []
    if num_heading_candidates <= 0:
        return {
            "schema": "md_qd_swarm_marvel_action_semantics_v1",
            "available": False,
            "reason": "neighbor_best_headings unavailable",
            "num_waypoint_slots": len(edge_slots),
            "num_heading_candidates": 0,
            "actions": actions,
        }

    num_heading_bins = 0
    for action_index, is_valid in enumerate(valid_mask):
        waypoint_slot = int(action_index // max(1, num_heading_candidates))
        heading_candidate_rank = int(action_index % max(1, num_heading_candidates))
        neighbor_node_index = None
        if waypoint_slot < len(edge_slots):
            slot_value = edge_slots[waypoint_slot]
            if isinstance(slot_value, list):
                slot_value = slot_value[0] if slot_value else None
            try:
                neighbor_node_index = int(slot_value) if slot_value is not None else None
            except Exception:
                neighbor_node_index = None
        neighbor_relative_xy_norm = None
        neighbor_node_features_prefix = []
        if neighbor_node_index is not None and 0 <= int(neighbor_node_index) < len(node_feature_rows):
            features = node_feature_rows[int(neighbor_node_index)]
            if isinstance(features, list):
                try:
                    neighbor_relative_xy_norm = [float(features[0]), float(features[1])]
                except Exception:
                    neighbor_relative_xy_norm = None
                neighbor_node_features_prefix = [
                    float(item)
                    for item in features[:6]
                    if isinstance(item, (int, float))
                ]

        heading_bins: list[int] = []
        heading_center_bin = None
        heading_bin_count = 0
        if waypoint_slot < len(heading_slots) and heading_candidate_rank < len(heading_slots[waypoint_slot]):
            raw_bins = heading_slots[waypoint_slot][heading_candidate_rank]
            if isinstance(raw_bins, list):
                num_heading_bins = max(num_heading_bins, len(raw_bins))
                heading_bins = [int(i) for i, value in enumerate(raw_bins) if float(value) > 0.5]
                heading_bin_count = len(heading_bins)
                if heading_bins:
                    # Store a deterministic proxy center. A true heading-center
                    # contract can replace this with circular geometry later.
                    heading_center_bin = int(heading_bins[len(heading_bins) // 2])

        actions.append(
            {
                "action_index": int(action_index),
                "valid": bool(is_valid),
                "waypoint_slot": waypoint_slot,
                "heading_candidate_rank": heading_candidate_rank,
                "neighbor_node_index": neighbor_node_index,
                "neighbor_relative_xy_norm": neighbor_relative_xy_norm,
                "neighbor_node_features_prefix": neighbor_node_features_prefix,
                "heading_bins": heading_bins,
                "heading_center_bin_proxy": heading_center_bin,
                "heading_bin_count": heading_bin_count,
            }
        )

    return {
        "schema": "md_qd_swarm_marvel_action_semantics_v1",
        "available": True,
        "flattening": "action_index = waypoint_slot * num_heading_candidates + heading_candidate_rank",
        "num_waypoint_slots": len(edge_slots),
        "num_heading_candidates": int(num_heading_candidates),
        "num_heading_bins": int(num_heading_bins),
        "node_feature_contract": "node_inputs[:,0:2] are neighbor coordinates relative to current node, normalized by UPDATING_MAP_SIZE/2",
        "actions": actions,
        "boundary": (
            "heading_center_bin_proxy is derived from stored heading bins. "
            "A rotation-equivariance paper claim still requires validating "
            "MARVEL's heading convention and action permutation."
        ),
    }


def build_transition_record(
    *,
    route: str,
    policy_id: str,
    candidate_id: str,
    map_index: int | None,
    map_file: str | None,
    map_metadata: dict[str, Any] | None = None,
    seed: int | None,
    call_index: int,
    n_agent: int,
    descriptor_prime: list[float] | tuple[float, ...],
    descriptor_prime_source: str | None = None,
    observation: tuple[Any, ...] | list[Any],
    official_logp: Any,
    candidate_logp: Any | None = None,
    target_prob: Any | None = None,
    residual_logp: Any | None = None,
    executed_logp: Any | None = None,
    executed_action_source: str = "official",
    policy_embedding: dict[str, Any] | None = None,
    reward_components: dict[str, float] | None = None,
    batch_index: int = 0,
) -> dict[str, Any]:
    valid_mask = _valid_mask(official_logp, batch_index=batch_index)
    action_count = len(valid_mask)
    official_action = _argmax(official_logp, batch_index=batch_index)
    candidate_action = _argmax(candidate_logp, batch_index=batch_index) if candidate_logp is not None else None
    residual_action = _argmax(residual_logp, batch_index=batch_index) if residual_logp is not None else None
    target_action = _argmax(target_prob.log(), batch_index=batch_index) if target_prob is not None and hasattr(target_prob, "log") else None
    executed_action = _argmax(executed_logp, batch_index=batch_index) if executed_logp is not None else official_action
    step_index = int(call_index // max(1, int(n_agent)))
    agent_id = int(call_index % max(1, int(n_agent)))
    return {
        "schema": MARVEL_REPLAY_SCHEMA,
        "route": str(route),
        "policy_id": str(policy_id),
        "candidate_id": str(candidate_id),
        "map_index": None if map_index is None else int(map_index),
        "map_file": map_file,
        "map_metadata": dict(map_metadata or {}),
        "seed": None if seed is None else int(seed),
        "call_index": int(call_index),
        "step_index": step_index,
        "agent_id": agent_id,
        "descriptor_prime": [float(x) for x in descriptor_prime[:4]],
        "descriptor_prime_source": descriptor_prime_source,
        "official_descriptor_target_names": list(OFFICIAL_DESCRIPTOR_NAMES),
        "observation_contract": observation_contract(observation),
        "action_contract": {
            "action_count": int(action_count),
            "valid_action_count": int(sum(1 for value in valid_mask if value)),
            "valid_action_mask": valid_mask,
            "official_action_index": official_action,
            "candidate_action_index": candidate_action,
            "target_action_index": target_action,
            "residual_action_index": residual_action,
            "executed_action_index": executed_action,
            "executed_action_source": str(executed_action_source),
        },
        "action_semantics_contract": action_semantics_contract(observation, valid_mask),
        "logit_contract": {
            "official_logp_prefix": _row_prefix(official_logp, batch_index=batch_index),
            "candidate_logp_prefix": _row_prefix(candidate_logp, batch_index=batch_index) if candidate_logp is not None else [],
            "target_prob_prefix": _row_prefix(target_prob, batch_index=batch_index) if target_prob is not None else [],
            "residual_logp_prefix": _row_prefix(residual_logp, batch_index=batch_index) if residual_logp is not None else [],
            "official_entropy": _prob_entropy_from_logp(official_logp, batch_index=batch_index),
            "candidate_entropy": _prob_entropy_from_logp(candidate_logp, batch_index=batch_index) if candidate_logp is not None else None,
            "residual_entropy": _prob_entropy_from_logp(residual_logp, batch_index=batch_index) if residual_logp is not None else None,
        },
        "policy_embedding_contract": dict(policy_embedding or {}),
        "reward_components": dict(reward_components or {}),
    }


def build_episode_record(
    *,
    route: str,
    policy_id: str,
    candidate_id: str,
    map_index: int,
    map_file: str,
    map_metadata: dict[str, Any] | None = None,
    seed: int,
    descriptor_prime: list[float] | tuple[float, ...],
    descriptor_prime_source: str | None = None,
    metrics: dict[str, Any],
    transition_count: int,
    source_quality: float | None = None,
) -> dict[str, Any]:
    metric_payload = dict(metrics)
    descriptor = official_descriptor(
        {
            "travel_dist": metric_payload.get("travel_dist", 0.0),
            "explored_rate": metric_payload.get("explored_rate", 0.0),
            "success_rate": bool(metric_payload.get("success_rate", False)),
            "overlap_ratio_mean": metric_payload.get(
                "mean_overlap_ratio",
                metric_payload.get("overlap_ratio_mean", metric_payload.get("overlap_ratio", 0.0)),
            ),
            "dist_to_0_90": metric_payload.get("dist_to_0_90"),
        }
    )
    quality = official_metric_quality(
        {
            "travel_dist": metric_payload.get("travel_dist", 0.0),
            "explored_rate": metric_payload.get("explored_rate", 0.0),
            "success_rate": bool(metric_payload.get("success_rate", False)),
            "overlap_ratio_mean": metric_payload.get(
                "mean_overlap_ratio",
                metric_payload.get("overlap_ratio_mean", metric_payload.get("overlap_ratio", 0.0)),
            ),
        }
    )
    return {
        "schema": MARVEL_EPISODE_SCHEMA,
        "route": str(route),
        "policy_id": str(policy_id),
        "candidate_id": str(candidate_id),
        "map_index": int(map_index),
        "map_file": str(map_file),
        "map_metadata": dict(map_metadata or {}),
        "seed": int(seed),
        "descriptor_prime": [float(x) for x in descriptor_prime[:4]],
        "descriptor_prime_source": descriptor_prime_source,
        "official_descriptor_names": list(OFFICIAL_DESCRIPTOR_NAMES),
        "official_descriptor": list(descriptor),
        "official_cell_id": official_cell_id(descriptor),
        "official_quality": quality,
        "source_quality": source_quality,
        "transition_count": int(transition_count),
        "official_native_metric_keys": list(OFFICIAL_NATIVE_METRIC_KEYS),
        "official_metrics": metric_payload,
    }


def validate_transition_record(record: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    required = [
        "schema",
        "route",
        "policy_id",
        "candidate_id",
        "descriptor_prime",
        "observation_contract",
        "action_contract",
        "logit_contract",
    ]
    for key in required:
        if key not in record:
            errors.append(f"missing:{key}")
    if record.get("schema") != MARVEL_REPLAY_SCHEMA:
        errors.append("schema_mismatch")
    desc = record.get("descriptor_prime")
    if not isinstance(desc, list) or len(desc) < 4:
        errors.append("descriptor_prime_not_4d")
    action = record.get("action_contract") or {}
    if int(action.get("action_count", 0)) <= 0:
        errors.append("empty_action_count")
    if len(action.get("valid_action_mask", [])) != int(action.get("action_count", -1)):
        errors.append("valid_mask_length_mismatch")
    return errors


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def replay_episode_key(record: dict[str, Any]) -> tuple[str, str, str, int, int]:
    return (
        str(record.get("route", "")),
        str(record.get("policy_id", "")),
        str(record.get("candidate_id", "")),
        int(record.get("map_index", -1)),
        int(record.get("seed", -1)),
    )


def descriptor_landing_error(record: dict[str, Any]) -> dict[str, Any]:
    target = record.get("descriptor_prime")
    realized = record.get("official_descriptor")
    if not isinstance(target, list) or not isinstance(realized, list) or len(target) < 4 or len(realized) < 4:
        return {
            "ok": False,
            "l1": 0.0,
            "l2": 0.0,
            "abs_errors": [],
            "target_cell": "",
            "realized_cell": str(record.get("official_cell_id") or ""),
            "exact_cell_hit": False,
            "adjacent_cell_hit": False,
        }
    target4 = tuple(float(x) for x in target[:4])
    realized4 = tuple(float(x) for x in realized[:4])
    abs_errors = [abs(a - b) for a, b in zip(target4, realized4)]
    target_cell = official_cell_id(target4)
    realized_cell = str(record.get("official_cell_id") or official_cell_id(realized4))
    target_parts = [int(part) for part in target_cell.split("_")]
    realized_parts = [int(part) for part in realized_cell.split("_")]
    adjacent = len(target_parts) == len(realized_parts) and max(abs(a - b) for a, b in zip(target_parts, realized_parts)) <= 1
    return {
        "ok": True,
        "l1": float(sum(abs_errors) / len(abs_errors)),
        "l2": float(math.sqrt(sum(value * value for value in abs_errors) / len(abs_errors))),
        "abs_errors": abs_errors,
        "target_cell": target_cell,
        "realized_cell": realized_cell,
        "exact_cell_hit": target_cell == realized_cell,
        "adjacent_cell_hit": bool(adjacent),
    }


def build_qd_aware_replay_index(
    *,
    transition_rows: list[dict[str, Any]],
    episode_rows: list[dict[str, Any]],
    rare_cell_weight: float = 1.0,
    landing_error_weight: float = 1.0,
    miss_weight: float = 0.5,
    quality_weight: float = 0.25,
) -> list[dict[str, Any]]:
    """Join transition replay with episode outcomes and produce sampling weights."""

    episodes_by_key = {replay_episode_key(row): row for row in episode_rows}
    realized_cells = [str(row.get("official_cell_id") or "") for row in episode_rows if row.get("official_cell_id")]
    cell_counts = Counter(realized_cells)
    indexed: list[dict[str, Any]] = []
    for index, transition in enumerate(transition_rows):
        episode = episodes_by_key.get(replay_episode_key(transition))
        if episode is None:
            continue
        landing = descriptor_landing_error(episode)
        realized_cell = str(landing.get("realized_cell") or episode.get("official_cell_id") or "")
        cell_count = max(1, int(cell_counts.get(realized_cell, 1)))
        rarity = 1.0 / math.sqrt(float(cell_count))
        miss = 0.0 if bool(landing.get("adjacent_cell_hit")) else 1.0
        quality = max(0.0, float(episode.get("official_quality", 0.0)))
        sample_weight = (
            1.0
            + float(rare_cell_weight) * rarity
            + float(landing_error_weight) * float(landing.get("l2", 0.0))
            + float(miss_weight) * miss
            + float(quality_weight) * quality
        )
        indexed.append(
            {
                "schema": "md_qd_swarm_marvel_a1_replay_index_v1",
                "transition_index": int(index),
                "episode_key": list(replay_episode_key(transition)),
                "route": str(transition.get("route", "")),
                "policy_id": str(transition.get("policy_id", "")),
                "candidate_id": str(transition.get("candidate_id", "")),
                "map_index": transition.get("map_index"),
                "seed": transition.get("seed"),
                "step_index": transition.get("step_index"),
                "agent_id": transition.get("agent_id"),
                "descriptor_prime_source": transition.get("descriptor_prime_source"),
                "target_cell": landing.get("target_cell"),
                "realized_cell": realized_cell,
                "exact_cell_hit": bool(landing.get("exact_cell_hit")),
                "adjacent_cell_hit": bool(landing.get("adjacent_cell_hit")),
                "landing_l2": float(landing.get("l2", 0.0)),
                "landing_abs_errors": landing.get("abs_errors", []),
                "cell_count": int(cell_count),
                "rarity_weight": float(rarity),
                "official_quality": float(quality),
                "sample_weight": float(sample_weight),
            }
        )
    return indexed
