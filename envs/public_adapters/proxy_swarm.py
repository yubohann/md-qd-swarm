"""Deterministic public-benchmark proxy evaluator.

This is not a paper-result evaluator. It exists to test MissionSpec, descriptor,
archive, and search plumbing before VMAS/POGEMA/IsaacLab are connected.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

from envs.mission_spec import MissionSpec


def _stable_noise(candidate_id: str, key: str, scale: float = 0.04) -> float:
    digest = hashlib.sha1(f"{candidate_id}:{key}".encode("utf-8")).hexdigest()
    value = int(digest[:8], 16) / 0xFFFFFFFF
    return (value - 0.5) * 2.0 * scale


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def evaluate_proxy(mission: MissionSpec, candidate_id: str, values: dict[str, Any], *, fidelity: str) -> dict[str, float]:
    rescue_mix = float(values.get("task_mix_rescue", 0.5))
    formation_mix = float(values.get("task_mix_formation", 0.5))
    obstacle_density = float(values.get("obstacle_density", mission.obstacle_density))
    target_density = float(values.get("target_density", mission.target_density))
    top_k = float(values.get("neighbor_top_k", mission.communication_top_k))
    comm_radius = float(values.get("communication_radius", 12.0))
    dropout = float(values.get("dropout_rate", 0.1))
    scout_ratio = float(values.get("scout_ratio", 0.2))
    relay_ratio = float(values.get("relay_ratio", 0.15))
    leader_ratio = float(values.get("leader_ratio", 0.15))
    coverage_weight = float(values.get("coverage_weight", 1.0))
    formation_weight = float(values.get("formation_weight", 1.0))
    time_penalty = float(values.get("time_penalty", 0.1))
    success_weight = float(values.get("success_weight", 1.0))
    agent_scale = _clip((mission.agent_count - 2) / 14.0)

    communication_load = _clip(0.08 * top_k + 0.025 * comm_radius + 0.25 * (1.0 - dropout))
    search_dispersion = _clip(0.20 + 1.7 * scout_ratio + 0.35 * rescue_mix - 0.18 * leader_ratio)
    formation_compactness = _clip(0.20 + 1.5 * leader_ratio + 0.9 * formation_weight - 0.45 * scout_ratio)
    path_aggressiveness = _clip(0.50 + 0.25 * success_weight - 0.55 * time_penalty - 0.25 * obstacle_density)

    if mission.task_type == "rescue_search":
        task_fit = 0.55 * search_dispersion + 0.20 * communication_load + 0.25 * coverage_weight
    elif mission.task_type == "formation_passage":
        task_fit = 0.60 * formation_compactness + 0.20 * path_aggressiveness + 0.20 * communication_load
    elif mission.task_type == "logistics":
        task_fit = 0.45 * path_aggressiveness + 0.30 * communication_load + 0.25 * (1.0 - agent_scale)
    else:
        task_fit = 0.40 * search_dispersion + 0.35 * formation_compactness + 0.25 * path_aggressiveness

    density_penalty = 0.25 * obstacle_density + 0.08 * target_density
    dropout_penalty = 0.25 * dropout * (1.0 - relay_ratio)
    success_rate = _clip(0.18 + 0.62 * task_fit - density_penalty - dropout_penalty + _stable_noise(candidate_id, "success"))
    coverage_rate = _clip(0.25 + 0.55 * search_dispersion + 0.20 * coverage_weight - 0.12 * obstacle_density + _stable_noise(candidate_id, "coverage"))
    formation_error = _clip(1.0 - formation_compactness + 0.15 * scout_ratio + _stable_noise(candidate_id, "formation", 0.03))
    constraint_violation = _clip(0.08 + 0.35 * path_aggressiveness * obstacle_density + 0.12 * dropout - 0.08 * relay_ratio + _stable_noise(candidate_id, "constraint", 0.025))
    generalization_score = _clip(0.35 + 0.25 * min(search_dispersion, formation_compactness) + 0.20 * relay_ratio + 0.12 * (1.0 - dropout) - 0.10 * abs(rescue_mix - formation_mix))

    fidelity_cost = {
        "F0_proxy": 1.0,
        "F1_short_rollout": 2.0,
        "F2_short_finetune": 6.0,
        "F3_full_train": 18.0,
        "F4_isaaclab": 40.0,
    }.get(fidelity, 1.0)

    return {
        "success_rate": success_rate,
        "coverage_rate": coverage_rate,
        "formation_error": formation_error,
        "formation_compactness": formation_compactness,
        "search_dispersion": search_dispersion,
        "communication_load": communication_load,
        "path_aggressiveness": path_aggressiveness,
        "constraint_violation": constraint_violation,
        "generalization_score": generalization_score,
        "evaluation_cost": fidelity_cost,
        "episode_return": _clip(success_rate - 0.25 * constraint_violation + 0.15 * coverage_rate),
        "completion_time": _clip(1.0 - path_aggressiveness + 0.3 * obstacle_density),
        "path_cost": _clip(1.0 - path_aggressiveness + 0.2 * communication_load),
        "target_density": target_density,
        "obstacle_density": obstacle_density,
        "agent_scale": agent_scale,
    }

