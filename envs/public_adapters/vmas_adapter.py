"""VMAS Discovery adapter.

This adapter runs the public VMAS `discovery` scenario and converts its
rollout telemetry into the metric contract used by MD-QD-Swarm. It is a real
public benchmark bridge, but it is still a 2-D particle-world task rather than
quadrotor dynamics.
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import Any

import numpy as np

from envs.mission_spec import MissionSpec
from envs.public_adapters.proxy_swarm import evaluate_proxy


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _seed(candidate_id: str) -> int:
    return int(hashlib.sha1(candidate_id.encode("utf-8")).hexdigest()[:8], 16)


def _pairwise(points: np.ndarray) -> np.ndarray:
    values: list[float] = []
    for i in range(points.shape[0]):
        for j in range(i + 1, points.shape[0]):
            values.append(float(np.linalg.norm(points[i] - points[j])))
    return np.asarray(values, dtype=float)


def _scenario_kwargs(mission: MissionSpec, values: dict[str, Any], fidelity: str) -> dict[str, Any]:
    n_agents = max(2, min(12, int(values.get("agent_count", mission.agent_count))))
    target_density = _clip(float(values.get("target_density", mission.target_density)))
    obstacle_density = _clip(float(values.get("obstacle_density", mission.obstacle_density)))
    n_targets = max(4, min(16, int(round(5 + 10 * target_density))))
    comm_radius = float(values.get("communication_radius", 12.0))
    top_k = max(1, int(round(float(values.get("neighbor_top_k", mission.communication_top_k)))))
    agents_per_target = 1 if float(values.get("scout_ratio", 0.25)) >= 0.45 else 2
    if n_agents <= 3:
        agents_per_target = 1
    scale = 1.0 + 0.35 * obstacle_density
    return {
        "n_agents": n_agents,
        "n_targets": n_targets,
        "x_semidim": scale,
        "y_semidim": scale,
        "lidar_range": max(0.25, min(0.75, 0.20 + comm_radius / 55.0)),
        "covering_range": max(0.12, min(0.42, 0.17 + 0.012 * top_k)),
        "agents_per_target": agents_per_target,
        "targets_respawn": False,
        "shared_reward": True,
        "agent_collision_penalty": -0.05,
        "covering_rew_coeff": 1.0 + 0.5 * float(values.get("success_weight", 1.0)),
        "time_penalty": -0.002 * max(0.0, float(values.get("time_penalty", 0.1))),
    }


def _actions_from_obs(obs_list: list[Any], values: dict[str, Any], step: int) -> tuple[list[Any], dict[str, float]]:
    """Legacy hand-written controller.

    This is retained only for backward-compatible diagnostics.  Paper-facing
    VMAS Discovery results after the 2026-06-22 scope reset must use an RL
    controller runner, not this analytic/heuristic action generator.
    """
    import torch

    n_agents = len(obs_list)
    positions = torch.cat([obs[:, 0:2] for obs in obs_list], dim=0)
    target_gain = 0.55 + 0.35 * float(values.get("success_weight", 1.0)) + 0.20 * float(values.get("progress_weight", 1.0))
    scout_gain = 0.15 + 0.85 * _clip(float(values.get("scout_ratio", 0.25)))
    cohesion_gain = 0.08 + 0.22 * float(values.get("formation_weight", 1.0))
    aggression = 0.45 + 0.45 * _clip(float(values.get("deadline_pressure", 0.35))) + 0.30 * _clip(float(values.get("aggressiveness_factor", 0.55)))
    swirl = 0.10 + 0.20 * float(values.get("task_mix_explore", 0.5))
    centroid = positions.mean(dim=0, keepdim=True)
    actions = []
    action_norms = []
    for index, obs in enumerate(obs_list):
        pos = obs[:, 0:2]
        vel = obs[:, 2:4]
        lidar = obs[:, 4:19]
        visible = torch.any(lidar < 0.32, dim=1)
        best = torch.argmin(lidar, dim=1).to(torch.float32)
        angle = best / max(1, lidar.shape[1]) * 2.0 * math.pi
        target_vec = torch.stack([torch.cos(angle), torch.sin(angle)], dim=1)
        phase = 2.0 * math.pi * (index / max(1, n_agents)) + 0.04 * step
        explore_vec = torch.tensor([[math.cos(phase), math.sin(phase)]], dtype=pos.dtype, device=pos.device)
        away_centroid = pos - centroid
        norm = torch.linalg.norm(away_centroid, dim=1, keepdim=True).clamp_min(1e-4)
        dispersion_vec = away_centroid / norm
        cohesion_vec = -dispersion_vec
        desired = scout_gain * explore_vec + 0.45 * scout_gain * dispersion_vec + cohesion_gain * cohesion_vec - 0.20 * vel
        desired = torch.where(visible.unsqueeze(1), target_gain * target_vec - 0.12 * vel, desired)
        action = torch.clamp(aggression * desired + swirl * explore_vec, -1.0, 1.0)
        actions.append(action)
        action_norms.append(float(torch.linalg.norm(action, dim=1).mean().detach().cpu()))
    return actions, {
        "mean_action_norm": float(np.mean(action_norms)) if action_norms else 0.0,
        "max_action_norm": float(np.max(action_norms)) if action_norms else 0.0,
    }


def _run_vmas_discovery(mission: MissionSpec, candidate_id: str, values: dict[str, Any], *, fidelity: str) -> dict[str, float]:
    import torch
    from vmas import make_env

    seed = _seed(candidate_id)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    kwargs = _scenario_kwargs(mission, values, fidelity)
    horizon_cap = 96 if fidelity.startswith("F1") else 160
    horizon = max(24, min(horizon_cap, int(mission.time_limit)))
    env = make_env(scenario="discovery", num_envs=1, device="cpu", **kwargs)
    obs = env.reset()
    total_reward = 0.0
    max_targets_covered = 0.0
    collision_penalty = 0.0
    action_norms: list[float] = []
    positions_history: list[np.ndarray] = []
    velocity_history: list[np.ndarray] = []
    edge_density_history: list[float] = []
    top_k = max(1, int(round(float(values.get("neighbor_top_k", mission.communication_top_k)))))
    dropout = _clip(float(values.get("dropout_rate", mission.raw.get("communication_spec", {}).get("dropout_rate", 0.1))))
    comm_radius = max(0.05, min(2.5, float(values.get("communication_radius", 12.0)) / 14.0))
    done_step = horizon
    for step in range(horizon):
        positions = np.stack([obs_i[0, 0:2].detach().cpu().numpy() for obs_i in obs], axis=0)
        velocities = np.stack([obs_i[0, 2:4].detach().cpu().numpy() for obs_i in obs], axis=0)
        positions_history.append(positions)
        velocity_history.append(velocities)
        distances = _pairwise(positions)
        if distances.size:
            reachable = float(np.mean(distances <= comm_radius))
            requested = min(1.0, top_k / max(1, len(obs) - 1))
            edge_density_history.append(reachable * requested * (1.0 - dropout))
        actions, action_info = _actions_from_obs(obs, values, step)
        action_norms.append(action_info["mean_action_norm"])
        obs, rewards, dones, infos = env.step(actions)
        total_reward += float(sum(r.detach().cpu().item() for r in rewards))
        for info in infos:
            if "targets_covered" in info:
                max_targets_covered = max(max_targets_covered, float(info["targets_covered"].detach().cpu().item()))
            if "collision_rew" in info:
                collision_penalty += abs(float(info["collision_rew"].detach().cpu().item()))
        if bool(dones.detach().cpu().item()):
            done_step = step + 1
            break
    if not positions_history:
        positions_history.append(np.zeros((kwargs["n_agents"], 2), dtype=float))
        velocity_history.append(np.zeros((kwargs["n_agents"], 2), dtype=float))
    final_positions = positions_history[-1]
    all_positions = np.concatenate(positions_history, axis=0)
    pair_final = _pairwise(final_positions)
    mean_pair = float(np.mean(pair_final)) if pair_final.size else 0.0
    min_pair = float(np.min(pair_final)) if pair_final.size else 1.0
    spread = float(np.mean(np.linalg.norm(all_positions - np.mean(all_positions, axis=0, keepdims=True), axis=1)))
    velocity_arr = np.concatenate(velocity_history, axis=0)
    mean_speed = float(np.mean(np.linalg.norm(velocity_arr, axis=1))) if velocity_arr.size else 0.0
    coverage_rate = _clip(max_targets_covered / max(1.0, float(kwargs["n_targets"])))
    success_rate = _clip(1.0 if max_targets_covered >= kwargs["n_targets"] else coverage_rate * (1.0 - 0.35 * collision_penalty / max(1.0, done_step)))
    search_dispersion = _clip(spread / max(0.3, 0.75 * kwargs["x_semidim"]))
    formation_compactness = _clip(1.0 - mean_pair / max(0.35, 1.55 * kwargs["x_semidim"]))
    communication_load = _clip(float(np.mean(edge_density_history)) if edge_density_history else 0.0)
    path_aggressiveness = _clip(0.55 * (float(np.mean(action_norms)) / math.sqrt(2.0)) + 0.45 * mean_speed / 0.65)
    collision_proxy = _clip((0.08 - min_pair) / 0.08 if min_pair < 0.08 else 0.0)
    constraint_violation = _clip(collision_proxy + 0.04 * collision_penalty / max(1.0, done_step))
    completion_time = _clip(done_step / max(1, horizon))
    path_cost = _clip(0.45 * path_aggressiveness + 0.25 * search_dispersion + 0.30 * completion_time)
    generalization_score = _clip(0.35 * success_rate + 0.30 * coverage_rate + 0.20 * search_dispersion + 0.15 * (1.0 - constraint_violation))
    return {
        "success_rate": success_rate,
        "coverage_rate": coverage_rate,
        "formation_error": _clip(1.0 - formation_compactness),
        "formation_compactness": formation_compactness,
        "search_dispersion": search_dispersion,
        "communication_load": communication_load,
        "path_aggressiveness": path_aggressiveness,
        "constraint_violation": constraint_violation,
        "generalization_score": generalization_score,
        "evaluation_cost": 3.0 if fidelity.startswith("F1") else 5.0,
        "episode_return": _clip((total_reward / max(1.0, horizon * kwargs["n_agents"]) + 0.2) / 1.2),
        "completion_time": completion_time,
        "path_cost": path_cost,
        "vmas_real_adapter": 1.0,
        "vmas_legacy_heuristic_controller": 1.0,
        "vmas_rl_controller": 0.0,
        "formal_result_allowed_after_20260622_scope_reset": 0.0,
        "vmas_targets_covered": max_targets_covered,
        "vmas_n_targets": float(kwargs["n_targets"]),
        "runtime_message_density": communication_load,
        "communication_runtime_neighbor_count_mean": communication_load * max(1.0, kwargs["n_agents"] - 1),
        "min_pairwise_distance": min_pair,
    }


def evaluate(mission: MissionSpec, candidate_id: str, values: dict[str, Any], *, fidelity: str) -> dict[str, float]:
    try:
        return _run_vmas_discovery(mission, candidate_id, values, fidelity=fidelity)
    except Exception as exc:
        metrics = evaluate_proxy(mission, candidate_id, values, fidelity=fidelity)
        metrics["vmas_real_adapter"] = 0.0
        metrics["vmas_fallback_used"] = 1.0
        metrics["vmas_fallback_error_hash"] = float(int(hashlib.sha1(str(exc).encode("utf-8")).hexdigest()[:6], 16))
        return metrics
