"""Standalone DSSE evaluator runner.

This file is executed inside ``external/dsse_venv`` because DSSE pins packages
that conflict with the IsaacLab/IsaacSim Python environment.  Keep it free of
project-local imports so the subprocess boundary stays clean.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import random
import sys
from typing import Any

import numpy as np

from DSSE.environment.constants import Actions
from DSSE.environment.env import DroneSwarmSearch


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _norm(value: Any, lo: float, hi: float, default: float = 0.5) -> float:
    try:
        return _clamp((float(value) - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    except (TypeError, ValueError):
        return default


def _stable_seed(candidate_id: str, values: dict[str, Any]) -> int:
    text = json.dumps({"candidate_id": candidate_id, "values": values}, sort_keys=True)
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def _action_towards(src: tuple[int, int], dst: tuple[int, int]) -> int:
    dx = 0 if dst[0] == src[0] else (1 if dst[0] > src[0] else -1)
    dy = 0 if dst[1] == src[1] else (1 if dst[1] > src[1] else -1)
    if dx < 0 and dy < 0:
        return Actions.UP_LEFT.value
    if dx > 0 and dy < 0:
        return Actions.UP_RIGHT.value
    if dx < 0 and dy > 0:
        return Actions.DOWN_LEFT.value
    if dx > 0 and dy > 0:
        return Actions.DOWN_RIGHT.value
    if dx < 0:
        return Actions.LEFT.value
    if dx > 0:
        return Actions.RIGHT.value
    if dy < 0:
        return Actions.UP.value
    if dy > 0:
        return Actions.DOWN.value
    return Actions.SEARCH.value


def _pairwise_mean(points: list[tuple[int, int]]) -> float:
    if len(points) < 2:
        return 0.0
    values = []
    for i, a in enumerate(points):
        for b in points[i + 1 :]:
            values.append(math.hypot(float(a[0] - b[0]), float(a[1] - b[1])))
    return float(sum(values) / max(1, len(values)))


def _top_targets(
    prob_matrix: np.ndarray,
    visited: set[tuple[int, int]],
    assigned: set[tuple[int, int]],
    *,
    scout_ratio: float,
    coverage_weight: float,
    success_weight: float,
) -> list[tuple[int, int]]:
    rows: list[tuple[float, tuple[int, int]]] = []
    height, width = prob_matrix.shape
    for y in range(height):
        for x in range(width):
            pos = (x, y)
            novelty = 0.0 if pos in visited else 1.0
            assigned_penalty = 0.25 if pos in assigned else 0.0
            score = (
                (0.55 + 0.45 * success_weight) * float(prob_matrix[y, x])
                + (0.10 + 0.45 * coverage_weight + 0.25 * scout_ratio) * novelty
                - assigned_penalty
            )
            rows.append((score, pos))
    rows.sort(key=lambda item: item[0], reverse=True)
    return [pos for _, pos in rows]


def evaluate(payload: dict[str, Any]) -> dict[str, float]:
    candidate_id = str(payload.get("candidate_id", "dsse_candidate"))
    values = dict(payload.get("values") or {})
    fidelity = str(payload.get("fidelity", "F1_short_rollout"))
    seed = _stable_seed(candidate_id, values)
    random.seed(seed)
    np.random.seed(seed & 0xFFFF_FFFF)

    scout_ratio = _norm(values.get("scout_ratio", 0.24), 0.0, 0.65, 0.35)
    coverage_weight = _norm(values.get("coverage_weight", 1.0), 0.2, 2.5, 0.35)
    success_weight = _norm(values.get("success_weight", 1.0), 0.2, 2.5, 0.35)
    deadline_pressure = _norm(values.get("deadline_pressure", 0.30), 0.0, 1.0, 0.30)
    agent_schedule = _norm(values.get("agent_count_schedule", 0.50), 0.0, 1.0, 0.50)
    map_schedule = _norm(values.get("map_size_schedule", 0.50), 0.0, 1.0, 0.50)
    target_density = _norm(values.get("target_density", 0.30), 0.05, 0.70, 0.30)
    comm_radius_gene = _norm(values.get("communication_radius", 12.0), 4.0, 25.0, 0.40)
    dropout = _norm(values.get("dropout_rate", 0.10), 0.0, 0.45, 0.20)
    delay = _norm(values.get("message_delay", 0.02), 0.0, 0.30, 0.10)

    fidelity_scale = 1.0 if fidelity.startswith("F1") else 0.65
    grid_size = int(round(10 + 8 * map_schedule * fidelity_scale))
    grid_size = max(8, min(18, grid_size))
    drone_amount = int(round(3 + 3 * agent_schedule))
    drone_amount = max(3, min(6, drone_amount))
    person_amount = int(round(1 + 2 * target_density))
    person_amount = max(1, min(3, person_amount))
    timestep_limit = int(round(18 + 20 * (1.0 - deadline_pressure) * fidelity_scale))
    timestep_limit = max(12, min(40, timestep_limit))
    pod = _clamp(0.55 + 0.35 * success_weight - 0.10 * dropout, 0.35, 0.98)
    disaster = (grid_size // 2, grid_size // 2)
    vector = (1.0 + 0.35 * deadline_pressure, 1.0 + 0.25 * target_density)

    stdout_buffer = io.StringIO()
    with contextlib.redirect_stdout(stdout_buffer):
        env = DroneSwarmSearch(
            grid_size=grid_size,
            render_mode="ansi",
            render_grid=False,
            render_gradient=False,
            vector=vector,
            dispersion_inc=0.08 + 0.08 * target_density,
            dispersion_start=0.35 + 0.35 * target_density,
            timestep_limit=timestep_limit,
            person_amount=person_amount,
            person_initial_position=disaster,
            drone_amount=drone_amount,
            drone_speed=10,
            probability_of_detection=pod,
            pre_render_time=0,
            grid_cell_size=130,
        )
        obs, _ = env.reset(seed=seed)

    visited: set[tuple[int, int]] = set(tuple(pos) for pos in env.agents_positions)
    searched: set[tuple[int, int]] = set()
    trajectory: list[list[tuple[int, int]]] = [list(map(tuple, env.agents_positions))]
    total_reward = 0.0
    collision_events = 0
    message_densities: list[float] = []
    step_distances: list[float] = []
    diagonal_moves = 0
    search_actions = 0
    found_any = False
    comm_radius_cells = 1.0 + comm_radius_gene * max(2.0, grid_size / 3.0)

    for step_index in range(timestep_limit):
        if not env.agents:
            break
        active_agents = list(env.agents)
        assigned: set[tuple[int, int]] = set()
        actions: dict[str, int] = {}
        positions_before = list(map(tuple, env.agents_positions))
        prob_matrix = None
        for obs_value in obs.values():
            if isinstance(obs_value, tuple) and len(obs_value) >= 2:
                prob_matrix = np.asarray(obs_value[1], dtype=float)
                break
        if prob_matrix is None:
            prob_matrix = np.zeros((grid_size, grid_size), dtype=float)

        ranked_targets = _top_targets(
            prob_matrix,
            visited,
            assigned,
            scout_ratio=scout_ratio,
            coverage_weight=coverage_weight,
            success_weight=success_weight,
        )
        for agent_idx, agent in enumerate(active_agents):
            current = tuple(env.agents_positions[agent_idx])
            if not ranked_targets:
                target = current
            else:
                stride = 1 + int(round(4 * scout_ratio))
                target = ranked_targets[min(len(ranked_targets) - 1, (agent_idx * stride + step_index) % len(ranked_targets))]
            assigned.add(target)
            current_prob = float(prob_matrix[current[1], current[0]]) if prob_matrix.size else 0.0
            target_prob = float(prob_matrix[target[1], target[0]]) if prob_matrix.size else 0.0
            search_threshold = max(0.02, np.quantile(prob_matrix, 0.80 - 0.30 * success_weight)) if prob_matrix.size else 1.0
            should_search = (
                current == target
                or current_prob >= search_threshold
                or (current not in searched and current_prob >= 0.65 * max(target_prob, 1e-12))
            )
            if should_search:
                actions[agent] = Actions.SEARCH.value
                searched.add(current)
                search_actions += 1
            else:
                actions[agent] = _action_towards(current, target)

        with contextlib.redirect_stdout(stdout_buffer):
            obs, rewards, terminations, truncations, infos = env.step(actions)
        total_reward += float(sum(float(v) for v in rewards.values()))
        found_any = found_any or any(bool(info.get("Found", False)) for info in infos.values())
        positions_after = list(map(tuple, env.agents_positions))
        visited.update(positions_after)
        trajectory.append(positions_after)

        if len(set(positions_after)) < len(positions_after):
            collision_events += len(positions_after) - len(set(positions_after))
        for before, after in zip(positions_before, positions_after):
            dist = math.hypot(float(after[0] - before[0]), float(after[1] - before[1]))
            step_distances.append(dist)
            if abs(after[0] - before[0]) == 1 and abs(after[1] - before[1]) == 1:
                diagonal_moves += 1
        if len(positions_after) >= 2:
            possible_edges = len(positions_after) * (len(positions_after) - 1) / 2.0
            edges = 0
            for i, a in enumerate(positions_after):
                for b in positions_after[i + 1 :]:
                    if math.hypot(float(a[0] - b[0]), float(a[1] - b[1])) <= comm_radius_cells:
                        edges += 1
            message_densities.append(edges / max(1.0, possible_edges))
        if any(terminations.values()) or any(truncations.values()):
            break

    remaining = len(env.persons_set)
    found_count = max(0, person_amount - remaining)
    success_rate = _clamp(found_count / max(1, person_amount), 0.0, 1.0)
    coverage_rate = _clamp(len(visited) / float(grid_size * grid_size), 0.0, 1.0)
    mean_pairwise = float(np.mean([_pairwise_mean(frame) for frame in trajectory if frame])) if trajectory else 0.0
    diag = math.sqrt(2.0) * max(1, grid_size - 1)
    formation_compactness = _clamp(1.0 - mean_pairwise / max(diag, 1e-12), 0.0, 1.0)
    search_dispersion = _clamp(len(visited) / max(1.0, drone_amount * max(1, len(trajectory))), 0.0, 1.0)
    communication_load = _clamp(
        (float(np.mean(message_densities)) if message_densities else 0.0) * (1.0 - 0.45 * dropout) * (1.0 - 0.25 * delay),
        0.0,
        1.0,
    )
    path_aggressiveness = _clamp(float(np.mean(step_distances)) / math.sqrt(2.0) if step_distances else 0.0, 0.0, 1.0)
    collision_proxy = _clamp(collision_events / max(1.0, drone_amount * max(1, len(trajectory))), 0.0, 1.0)
    generalization_score = _clamp(0.45 * coverage_rate + 0.35 * success_rate + 0.20 * (1.0 - collision_proxy), 0.0, 1.0)
    completion_time = _clamp(len(trajectory) / max(1.0, timestep_limit), 0.0, 1.0)

    return {
        "success_rate": success_rate,
        "coverage_rate": coverage_rate,
        "formation_error": 1.0 - formation_compactness,
        "formation_compactness": formation_compactness,
        "search_dispersion": search_dispersion,
        "communication_load": communication_load,
        "path_aggressiveness": path_aggressiveness,
        "constraint_violation": collision_proxy,
        "generalization_score": generalization_score,
        "evaluation_cost": float(max(1.0, len(trajectory) / 12.0)),
        "episode_return": float(total_reward),
        "completion_time": completion_time,
        "path_cost": _clamp(float(np.mean(step_distances)) if step_distances else 0.0, 0.0, 1.0),
        "dsse_real_adapter": 1.0,
        "dsse_grid_size": float(grid_size),
        "dsse_drone_amount": float(drone_amount),
        "dsse_person_amount": float(person_amount),
        "dsse_persons_found": float(found_count),
        "dsse_target_found": 1.0 if found_any or found_count > 0 else 0.0,
        "dsse_unique_visited_cells": float(len(visited)),
        "dsse_search_action_rate": _clamp(search_actions / max(1.0, drone_amount * max(1, len(trajectory))), 0.0, 1.0),
        "dsse_diagonal_move_rate": _clamp(diagonal_moves / max(1.0, len(step_distances)), 0.0, 1.0),
        "runtime_message_density": communication_load,
        "communication_runtime_neighbor_count_mean": communication_load * max(0.0, drone_amount - 1.0),
        "collision_proxy": collision_proxy,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", default="-")
    args = parser.parse_args()
    if args.payload == "-":
        payload = json.loads(sys.stdin.read())
    else:
        payload = json.loads(args.payload)
    result = evaluate(payload)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
