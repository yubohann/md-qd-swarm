"""Trajectory-level cf2x formation adapter.

This adapter is intentionally lightweight: it evaluates candidate-conditioned
formation targets and a simple bounded tracker before expensive IsaacLab
rotor-level replay.  It should be used for descriptor controllability audits and
candidate triage, not as a final rotor-level quadrotor result.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

from envs.mission_spec import MissionSpec


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _stable_noise(candidate_id: str, key: str, scale: float = 0.015) -> float:
    digest = hashlib.sha1(f"cf2x_formation:{candidate_id}:{key}".encode("utf-8")).hexdigest()
    value = int(digest[:10], 16) / float(0xFFFFFFFFFF)
    return (value - 0.5) * 2.0 * scale


def _pairwise_mean(points: np.ndarray) -> float:
    values = []
    for i in range(points.shape[0]):
        for j in range(i + 1, points.shape[0]):
            values.append(float(np.linalg.norm(points[i] - points[j])))
    return float(np.mean(values)) if values else 0.0


def _pairwise_min(points: np.ndarray) -> float:
    values = []
    for i in range(points.shape[0]):
        for j in range(i + 1, points.shape[0]):
            values.append(float(np.linalg.norm(points[i] - points[j])))
    return float(np.min(values)) if values else 0.0


def _formation_offsets(count: int, spacing: float, shape: str) -> np.ndarray:
    idx = np.arange(count, dtype=float) - 0.5 * (count - 1)
    if shape == "column":
        return np.stack([idx * 0.18 * spacing, idx * spacing], axis=1)
    if shape == "wedge":
        side = np.sign(idx)
        return np.stack([-np.abs(idx) * 0.65 * spacing, side * np.abs(idx) * spacing], axis=1)
    if shape == "v":
        return np.stack([-np.abs(idx) * 0.55 * spacing, idx * spacing], axis=1)
    return np.stack([np.zeros(count, dtype=float), idx * spacing], axis=1)


def _trajectory(
    mission: MissionSpec,
    values: dict[str, Any],
    candidate_id: str,
    *,
    horizon: int,
) -> tuple[np.ndarray, dict[str, float]]:
    rng = np.random.default_rng(int(hashlib.sha1(candidate_id.encode("utf-8")).hexdigest()[:8], 16))
    n_agents = max(2, int(values.get("agent_count", mission.agent_count)))
    spacing = float(values.get("formation_spacing_m", mission.raw.get("formation_spec", {}).get("spacing_m", 2.0)))
    spacing = max(0.45, min(5.0, spacing))
    speed = max(0.05, min(2.8, float(values.get("target_speed_mps", values.get("target_speed", 0.65)))))
    aggression = max(0.05, min(1.5, float(values.get("aggressiveness_factor", values.get("deadline_pressure", 0.45)))))
    formation_weight = max(0.05, min(3.0, float(values.get("formation_weight", 1.0))))
    scout = _clip(float(values.get("scout_ratio", 0.24)))
    leader = _clip(float(values.get("leader_ratio", 0.18)))
    shape = str(values.get("formation_shape", "line"))
    if shape not in {"line", "v", "wedge", "column"}:
        shape = "line"

    start_offsets = _formation_offsets(n_agents, max(0.8, min(2.0, spacing)), "line")
    starts = np.zeros((n_agents, 2), dtype=float)
    starts[:, 0] = -5.0 + rng.normal(0.0, 0.08, size=n_agents)
    starts[:, 1] = start_offsets[:, 1] + rng.normal(0.0, 0.05, size=n_agents)

    offsets = _formation_offsets(n_agents, spacing, shape)
    positions = starts.copy()
    frames = [positions.copy()]
    dt = 0.08
    max_step = max(0.02, speed * dt * (0.55 + 0.75 * aggression))
    tracking_gain = _clip(0.22 + 0.20 * formation_weight + 0.14 * leader - 0.10 * scout)
    lateral_jitter = 0.006 + 0.014 * scout + 0.008 * aggression
    for step in range(1, horizon + 1):
        center = np.array([speed * dt * step, 0.0], dtype=float)
        targets = center[None, :] + offsets
        error = targets - positions
        step_vec = tracking_gain * error
        norms = np.linalg.norm(step_vec, axis=1, keepdims=True)
        step_vec = np.where(norms > max_step, step_vec / np.maximum(norms, 1e-9) * max_step, step_vec)
        positions = positions + step_vec + rng.normal(0.0, lateral_jitter, size=positions.shape)
        frames.append(positions.copy())
    trajectory = np.stack(frames, axis=0)
    final = trajectory[-1]
    target_final = np.array([speed * dt * horizon, 0.0], dtype=float)[None, :] + offsets
    tracking_error = float(np.linalg.norm(final - target_final, axis=1).mean())
    return trajectory, {
        "formation_spacing_m": spacing,
        "target_speed_mps": speed,
        "aggressiveness_factor": aggression,
        "formation_tracking_gain": tracking_gain,
        "mean_tracking_error_m": tracking_error,
        "final_pairwise_mean_m": _pairwise_mean(final),
        "final_pairwise_min_m": _pairwise_min(final),
    }


def evaluate_with_artifacts(
    mission: MissionSpec,
    candidate_id: str,
    values: dict[str, Any],
    *,
    fidelity: str,
) -> tuple[dict[str, float], dict[str, Any]]:
    horizon = min(int(values.get("formation_horizon", 120)), max(40, int(mission.time_limit)))
    trajectory, telemetry = _trajectory(mission, values, candidate_id, horizon=horizon)
    spacing = telemetry["formation_spacing_m"]
    target_speed = telemetry["target_speed_mps"]
    aggression = telemetry["aggressiveness_factor"]
    final_pairwise = telemetry["final_pairwise_mean_m"]
    min_pairwise = telemetry["final_pairwise_min_m"]
    tracking_error = telemetry["mean_tracking_error_m"]
    n_agents = max(2, int(values.get("agent_count", mission.agent_count)))

    top_k = max(0.0, float(values.get("neighbor_top_k", mission.communication_top_k)))
    radius = max(0.0, float(values.get("communication_radius", 12.0)))
    dropout = _clip(float(values.get("dropout_rate", 0.10)))
    delay = max(0.0, float(values.get("message_delay", 0.02)))
    possible_edges = max(1.0, float(n_agents * max(1, n_agents - 1)))
    radius_reach = _clip(radius / max(1.0, 2.5 * spacing * n_agents))
    requested_density = _clip(top_k * n_agents / possible_edges)
    communication_load = _clip(
        0.52 * requested_density + 0.30 * radius_reach + 0.18 * (1.0 - dropout) - 0.06 * delay
        + _stable_noise(candidate_id, "comm")
    )

    spacing_norm = _clip((spacing - 0.45) / 4.55)
    tracking_norm = _clip(tracking_error / max(0.5, 1.6 * spacing))
    final_spread_norm = _clip(final_pairwise / 8.0)
    min_sep_norm = _clip(min_pairwise / max(0.6, spacing))
    speed_norm = _clip(target_speed / 2.8)
    aggression_norm = _clip(aggression / 1.5)

    formation_compactness = _clip(
        0.12 + 0.76 * (1.0 - spacing_norm) + 0.08 * min_sep_norm - 0.16 * tracking_norm
        + _stable_noise(candidate_id, "compact", 0.010)
    )
    search_dispersion = _clip(
        0.08 + 0.75 * final_spread_norm + 0.10 * float(values.get("scout_ratio", 0.24))
        + _stable_noise(candidate_id, "dispersion", 0.012)
    )
    path_aggressiveness = _clip(
        0.06 + 0.52 * speed_norm + 0.34 * aggression_norm + 0.08 * tracking_norm
        + _stable_noise(candidate_id, "aggression", 0.012)
    )
    collision_proxy = _clip(max(0.0, 0.55 - min_pairwise) / 0.55 + 0.10 * tracking_norm)
    success_rate = _clip(
        0.20 + 0.42 * (1.0 - tracking_norm) + 0.18 * communication_load + 0.16 * formation_compactness
        - 0.20 * collision_proxy
    )
    coverage_rate = _clip(0.18 + 0.48 * search_dispersion + 0.22 * success_rate + 0.08 * speed_norm)
    constraint_violation = _clip(0.12 * collision_proxy + 0.05 * tracking_norm)
    generalization_score = _clip(0.35 * success_rate + 0.25 * coverage_rate + 0.25 * communication_load + 0.15 * (1.0 - constraint_violation))

    metrics = {
        "success_rate": success_rate,
        "coverage_rate": coverage_rate,
        "formation_error": _clip(1.0 - formation_compactness),
        "formation_compactness": formation_compactness,
        "search_dispersion": search_dispersion,
        "communication_load": communication_load,
        "path_aggressiveness": path_aggressiveness,
        "constraint_violation": constraint_violation,
        "generalization_score": generalization_score,
        "evaluation_cost": 2.0 if fidelity.startswith("F1") else 1.0,
        "episode_return": _clip(success_rate + 0.15 * coverage_rate - 0.25 * constraint_violation),
        "completion_time": _clip(1.0 - speed_norm + 0.15 * tracking_norm),
        "path_cost": _clip(0.45 * speed_norm + 0.25 * final_spread_norm + 0.30 * tracking_norm),
        "cf2x_formation_trajectory_level": 1.0,
        "rotor_level_claim": 0.0,
        "formation_spacing_m": spacing,
        "target_speed_mps": target_speed,
        "formation_tracking_error_m": tracking_error,
        "final_pairwise_mean_m": final_pairwise,
        "final_pairwise_min_m": min_pairwise,
        "runtime_message_density": communication_load,
        "communication_runtime_neighbor_count_mean": min(float(n_agents - 1), top_k * radius_reach),
    }
    artifact = {
        "schema": "md_qd_swarm_cf2x_formation_trajectory_adapter_v1",
        "candidate_id": candidate_id,
        "fidelity": fidelity,
        "trajectory": trajectory[:, :, :2].tolist(),
        "telemetry": telemetry,
        "limitation": "Trajectory-level cf2x-compatible formation bridge; use IsaacLab rotor replay before any final high-fidelity claim.",
    }
    return metrics, artifact


def evaluate(mission: MissionSpec, candidate_id: str, values: dict[str, Any], *, fidelity: str) -> dict[str, float]:
    metrics, _artifact = evaluate_with_artifacts(mission, candidate_id, values, fidelity=fidelity)
    return metrics

