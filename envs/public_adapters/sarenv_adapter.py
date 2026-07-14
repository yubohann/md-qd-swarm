"""SAREnv-facing SAR evaluator entry point.

The real SAREnv package/dataset is an external dependency. This adapter first
provides the paper-facing metric contract and a deterministic local SAR rollout
fallback, so the MD-QD-Swarm pipeline can be checked before the external
benchmark is installed.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from envs.mission_spec import MissionSpec
from envs.public_adapters.proxy_swarm import evaluate_proxy
from envs.public_adapters.simple_swarm_env import rollout_policy


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _sar_policy(values: dict[str, Any], mission: MissionSpec):
    def policy(obs: np.ndarray) -> np.ndarray:
        target_vec = obs[:, 4:6]
        obstacle_vec = obs[:, 6:8]
        away_center = obs[:, 0:2] - 0.5
        coverage_gain = 1.0 + 0.42 * float(values.get("coverage_weight", 1.0))
        scout_gain = 0.10 + 0.55 * float(values.get("scout_ratio", 0.24))
        relay_gain = 0.06 + 0.20 * float(values.get("relay_ratio", 0.16))
        obstacle_gain = 0.18 + 0.50 * float(values.get("obstacle_density", mission.obstacle_density))
        urgency = 0.74 + 0.32 * float(values.get("deadline_pressure", 0.30))
        avoid = -obstacle_gain * obstacle_vec / np.maximum(0.08, np.linalg.norm(obstacle_vec, axis=1, keepdims=True))
        action = urgency * (coverage_gain * target_vec + scout_gain * away_center + relay_gain * obs[:, 2:4] + avoid)
        return np.clip(action, -1.0, 1.0)

    return policy


def _add_sar_metrics(metrics: dict[str, float], mission: MissionSpec, values: dict[str, Any], *, fidelity: str) -> dict[str, float]:
    coverage = float(metrics.get("coverage_rate", 0.0))
    success = float(metrics.get("success_rate", 0.0))
    dispersion = float(metrics.get("search_dispersion", 0.0))
    top_k = float(values.get("neighbor_top_k", mission.communication_top_k))
    radius = float(values.get("communication_radius", 12.0))
    dropout = float(values.get("dropout_rate", 0.10))
    delay = float(values.get("message_delay", 0.02))
    relay = float(values.get("relay_ratio", 0.16))
    comm_prior = _clip(0.10 + 0.075 * top_k + 0.010 * radius + 0.20 * (1.0 - dropout) + 0.08 * relay - 0.10 * delay)
    comm = _clip(float(metrics.get("communication_load", comm_prior)))
    violation = float(metrics.get("constraint_violation", 0.0))
    duplicate_coverage = _clip(0.35 * (1.0 - dispersion) + 0.12 * comm + 0.08 * float(values.get("leader_ratio", 0.18)))
    first_detection_time = _clip(1.0 - 0.62 * success - 0.20 * coverage + 0.18 * mission.obstacle_density)
    fov_utilization = _clip(0.30 + 0.55 * coverage + 0.15 * dispersion - 0.10 * duplicate_coverage)
    search_efficiency = _clip((0.55 * success + 0.35 * coverage + 0.10 * fov_utilization) * (1.0 - 0.25 * violation))
    enriched = dict(metrics)
    enriched["communication_load"] = comm
    enriched["communication_gene_profile_load"] = comm_prior
    enriched.update(
        {
            "victim_found_rate": success,
            "first_detection_time": first_detection_time,
            "duplicate_coverage": duplicate_coverage,
            "search_efficiency": search_efficiency,
            "fov_utilization": fov_utilization,
            "team_dispersion": dispersion,
            "adapter_external_backend": 0.0,
        }
    )
    if fidelity == "F4_isaaclab":
        enriched["evaluation_cost"] = max(float(enriched.get("evaluation_cost", 1.0)), 40.0)
    return enriched


def evaluate_with_artifacts(
    mission: MissionSpec,
    candidate_id: str,
    values: dict[str, Any],
    *,
    fidelity: str,
) -> tuple[dict[str, float], dict[str, Any]]:
    if fidelity.startswith("F0"):
        metrics = _add_sar_metrics(
            evaluate_proxy(mission, candidate_id, values, fidelity=fidelity),
            mission,
            values,
            fidelity=fidelity,
        )
        return metrics, {}
    result = rollout_policy(
        mission,
        _sar_policy(values, mission),
        seed=abs(hash(("sarenv", candidate_id))) % (2**32),
        horizon=min(180, mission.time_limit),
        communication_values=values,
    )
    metrics = _add_sar_metrics(result.metrics, mission, values, fidelity=fidelity)
    return metrics, {
        "trajectory": result.trajectory,
        "steps": result.steps,
        "total_reward": result.total_reward,
    }


def evaluate(mission: MissionSpec, candidate_id: str, values: dict[str, Any], *, fidelity: str) -> dict[str, float]:
    metrics, _artifacts = evaluate_with_artifacts(mission, candidate_id, values, fidelity=fidelity)
    return metrics
