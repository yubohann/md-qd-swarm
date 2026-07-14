"""MARVEL-style constrained-FoV exploration evaluator entry point."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from envs.mission_spec import MissionSpec
from envs.public_adapters.proxy_swarm import evaluate_proxy
from envs.public_adapters.simple_swarm_env import rollout_policy


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _descriptor_target(values: dict[str, Any]) -> tuple[float, float, float, float] | None:
    raw = values.get("policy_descriptor_target")
    if not isinstance(raw, (list, tuple)) or len(raw) < 4:
        return None
    return tuple(_clip(float(item)) for item in raw[:4])  # type: ignore[return-value]


def _mean_pair_distance_norm(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    dists: list[float] = []
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            dists.append(float(np.linalg.norm(points[i] - points[j])))
    return _clip(float(np.mean(dists)) if dists else 0.0)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _stable_index(key: str, size: int) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) % max(1, size)


@lru_cache(maxsize=512)
def _official_map_stats(candidate_id: str) -> dict[str, float] | None:
    maps_dir = _project_root() / "external" / "public_benchmarks" / "MARVEL" / "maps_test"
    if not maps_dir.exists():
        return None
    maps = sorted(maps_dir.glob("*.png"), key=lambda path: int(path.stem) if path.stem.isdigit() else path.stem)
    if not maps:
        return None
    map_path = maps[_stable_index(candidate_id, len(maps))]
    try:
        from PIL import Image
    except Exception:
        return None
    try:
        image = Image.open(map_path).convert("L")
        raw_grid = np.asarray(image, dtype=np.float32)
        grid = raw_grid / 255.0
    except Exception:
        return None
    # MARVEL converts ground-truth maps with:
    # free = (pixel > 150) | ((pixel <= 80) & (pixel >= 50)); occupied otherwise.
    free_mask = (raw_grid > 150.0) | ((raw_grid <= 80.0) & (raw_grid >= 50.0))
    free = float(np.mean(free_mask))
    occupied = float(np.mean(~free_mask))
    unknown = 0.0
    dx = np.abs(np.diff(grid, axis=1)).mean() if grid.shape[1] > 1 else 0.0
    dy = np.abs(np.diff(grid, axis=0)).mean() if grid.shape[0] > 1 else 0.0
    edge_complexity = _clip(2.8 * (float(dx) + float(dy)))
    return {
        "official_map_backed": 1.0,
        "official_map_obstacle_density": _clip(occupied),
        "official_map_free_ratio": _clip(free),
        "official_map_unknown_ratio": _clip(unknown),
        "official_map_edge_complexity": edge_complexity,
    }


def _marvel_policy(values: dict[str, Any], mission: MissionSpec):
    descriptor_target = _descriptor_target(values)

    def policy(obs: np.ndarray) -> np.ndarray:
        target_vec = obs[:, 4:6]
        obstacle_vec = obs[:, 6:8]
        neighbor_pressure = obs[:, 8:9]
        fov_deg = float(mission.raw.get("sensing_spec", {}).get("fov_deg", 70.0))
        fov_tightness = _clip((110.0 - fov_deg) / 80.0)
        coverage_gain = 0.92 + 0.35 * float(values.get("coverage_weight", 1.0))
        formation_bias = 0.12 + 0.28 * float(values.get("formation_weight", 1.0))
        spread_gain = 0.18 + 0.42 * float(values.get("scout_ratio", 0.24)) + 0.18 * fov_tightness
        obstacle_gain = 0.22 + 0.44 * float(values.get("obstacle_density", mission.obstacle_density))
        avoid = -obstacle_gain * obstacle_vec / np.maximum(0.08, np.linalg.norm(obstacle_vec, axis=1, keepdims=True))
        lateral_scan = np.stack([-target_vec[:, 1], target_vec[:, 0]], axis=1)
        action = coverage_gain * target_vec + spread_gain * lateral_scan - formation_bias * neighbor_pressure * obs[:, 0:2] + avoid
        if descriptor_target is not None:
            compactness_target, dispersion_target, communication_target, aggressiveness_target = descriptor_target
            xy = obs[:, 0:2]
            center = np.mean(xy, axis=0, keepdims=True)
            radial = xy - center
            radial_norm = np.maximum(0.05, np.linalg.norm(radial, axis=1, keepdims=True))
            radial_unit = radial / radial_norm
            current_dispersion = _mean_pair_distance_norm(xy)

            # desc_prime now acts at the executor/action layer, not only at the
            # emitter layer. The terms below intentionally control the same axes
            # that are later measured by the archive descriptor.
            spread_error = dispersion_target - current_dispersion
            spread_drive = (
                1.35 * spread_error
                + 0.52 * (0.72 - compactness_target)
                + 0.42 * (0.48 - communication_target)
            )
            cohesion_drive = 0.62 * (compactness_target - 0.76) + 0.48 * (communication_target - 0.52)
            swirl = np.stack([-radial_unit[:, 1], radial_unit[:, 0]], axis=1)
            scan_phase = np.linspace(-1.0, 1.0, len(obs), dtype=float).reshape(-1, 1)
            scan = np.concatenate([0.35 * scan_phase, -0.18 * scan_phase], axis=1)
            action += spread_drive * radial_unit - cohesion_drive * radial_unit
            action += (0.20 + 0.82 * aggressiveness_target) * swirl
            action += (aggressiveness_target - 0.35) * scan
            action *= 0.42 + 1.20 * aggressiveness_target
        return np.clip(action, -1.0, 1.0)

    return policy


def _add_marvel_metrics(
    metrics: dict[str, float],
    mission: MissionSpec,
    values: dict[str, Any],
    *,
    fidelity: str,
    candidate_id: str,
) -> dict[str, float]:
    coverage = float(metrics.get("coverage_rate", 0.0))
    success = float(metrics.get("success_rate", 0.0))
    dispersion = float(metrics.get("search_dispersion", 0.0))
    map_stats = _official_map_stats(candidate_id)
    if map_stats:
        map_difficulty = _clip(
            0.55 * map_stats["official_map_obstacle_density"]
            + 0.30 * map_stats["official_map_edge_complexity"]
            + 0.15 * map_stats["official_map_unknown_ratio"]
        )
        coverage = _clip(coverage * (1.0 - 0.16 * map_difficulty) + 0.08 * map_stats["official_map_free_ratio"])
        success = _clip(success * (1.0 - 0.10 * map_difficulty) + 0.05 * map_stats["official_map_free_ratio"])
    else:
        map_difficulty = 0.0
    top_k = float(values.get("neighbor_top_k", mission.communication_top_k))
    radius = float(values.get("communication_radius", 12.0))
    dropout = float(values.get("dropout_rate", 0.10))
    delay = float(values.get("message_delay", 0.02))
    comm_prior = _clip(0.09 + 0.070 * top_k + 0.012 * radius + 0.18 * (1.0 - dropout) - 0.10 * delay)
    comm = _clip(float(metrics.get("communication_load", comm_prior)))
    violation = _clip(float(metrics.get("constraint_violation", 0.0)) + 0.035 * map_difficulty)
    fov_deg = float(mission.raw.get("sensing_spec", {}).get("fov_deg", 70.0))
    fov_difficulty = _clip((120.0 - fov_deg) / 90.0)
    fov_utilization = _clip(0.24 + 0.52 * coverage + 0.18 * dispersion - 0.16 * fov_difficulty - 0.08 * map_difficulty)
    duplicate_coverage = _clip(0.18 + 0.28 * (1.0 - dispersion) + 0.10 * comm)
    constrained_exploration_score = _clip(0.45 * coverage + 0.25 * success + 0.25 * fov_utilization - 0.18 * violation)
    enriched = dict(metrics)
    enriched["success_rate"] = success
    enriched["coverage_rate"] = coverage
    enriched["constraint_violation"] = violation
    enriched["communication_load"] = comm
    enriched["communication_gene_profile_load"] = comm_prior
    enriched.update(
        {
            "victim_found_rate": success,
            "first_detection_time": _clip(1.0 - 0.50 * success - 0.25 * fov_utilization + 0.12 * mission.obstacle_density),
            "duplicate_coverage": duplicate_coverage,
            "search_efficiency": constrained_exploration_score,
            "fov_utilization": fov_utilization,
            "team_dispersion": dispersion,
            "constrained_fov_score": constrained_exploration_score,
            "adapter_external_backend": 0.5 if map_stats else 0.0,
            "official_map_backed": 1.0 if map_stats else 0.0,
            "official_map_obstacle_density": float(map_stats["official_map_obstacle_density"]) if map_stats else 0.0,
            "official_map_free_ratio": float(map_stats["official_map_free_ratio"]) if map_stats else 0.0,
            "official_map_unknown_ratio": float(map_stats["official_map_unknown_ratio"]) if map_stats else 0.0,
            "official_map_edge_complexity": float(map_stats["official_map_edge_complexity"]) if map_stats else 0.0,
        }
    )
    target = _descriptor_target(values)
    if target is not None:
        realized = (
            _clip(enriched.get("formation_compactness", 0.5)),
            _clip(enriched.get("search_dispersion", 0.5)),
            _clip(enriched.get("communication_load", 0.5)),
            _clip(enriched.get("path_aggressiveness", 0.5)),
        )
        landing_error = float(np.linalg.norm(np.asarray(realized) - np.asarray(target)))
        enriched.update(
            {
                "marvel_direct_executor_active": 1.0,
                "marvel_target_compactness": target[0],
                "marvel_target_dispersion": target[1],
                "marvel_target_communication": target[2],
                "marvel_target_aggressiveness": target[3],
                "marvel_target_landing_error": landing_error,
            }
        )
    else:
        enriched["marvel_direct_executor_active"] = 0.0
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
        metrics = _add_marvel_metrics(
            evaluate_proxy(mission, candidate_id, values, fidelity=fidelity),
            mission,
            values,
            fidelity=fidelity,
            candidate_id=candidate_id,
        )
        return metrics, {}
    result = rollout_policy(
        mission,
        _marvel_policy(values, mission),
        seed=abs(hash(("marvel", candidate_id))) % (2**32),
        horizon=min(180, mission.time_limit),
        communication_values=values,
    )
    metrics = _add_marvel_metrics(result.metrics, mission, values, fidelity=fidelity, candidate_id=candidate_id)
    return metrics, {
        "trajectory": result.trajectory,
        "steps": result.steps,
        "total_reward": result.total_reward,
    }


def evaluate(mission: MissionSpec, candidate_id: str, values: dict[str, Any], *, fidelity: str) -> dict[str, float]:
    metrics, _artifacts = evaluate_with_artifacts(mission, candidate_id, values, fidelity=fidelity)
    return metrics
