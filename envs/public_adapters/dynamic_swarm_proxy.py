"""Offline rigid-body proxy used for dynamics-aware checkpoint selection.

The IsaacSim dynamic replay script exports USD and uses the same high-level
acceleration-limited controller idea. This module keeps the selection pass cheap:
it evaluates candidate checkpoints without launching Omni, then the selected
checkpoint can be replayed in IsaacSim as the auditable 3D artifact.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from envs.mission_spec import MissionSpec
from envs.public_adapters.simple_swarm_env import SimpleSwarmEnv


PolicyFn = Callable[[np.ndarray], np.ndarray]


@dataclass
class DynamicProxyResult:
    metrics: dict[str, float]
    steps: int
    trajectory: list[list[list[float]]]


def evaluate_dynamic_proxy(
    mission: MissionSpec,
    policy: PolicyFn,
    *,
    seed: int = 2701,
    horizon: int | None = None,
    dt: float = 0.1,
    max_acc_scale: float = 2.25,
    drag: float = 0.16,
    altitude: float = 2.0,
    obstacle_avoidance_gain: float = 0.0,
    obstacle_avoidance_margin: float = 0.12,
) -> DynamicProxyResult:
    """Evaluate a policy through the acceleration-limited rigid-body proxy."""

    env = SimpleSwarmEnv(mission, seed=seed, horizon=horizon)
    env.reset()
    rollout_horizon = int(horizon or env.horizon)
    pos = np.zeros((env.n_agents, 3), dtype=float)
    pos[:, :2] = env.pos.copy()
    pos[:, 2] = altitude
    vel = np.zeros_like(pos)
    dt = max(0.02, float(dt))
    max_speed = float(env.max_speed)
    max_acc = max(0.25, float(max_acc_scale)) * max_speed
    drag = max(0.0, float(drag))
    z_kp = 2.5
    z_kd = 1.2
    trajectory: list[list[list[float]]] = [pos.tolist()]
    action_norm_sum = 0.0
    collision_events = 0
    pair_collision_events = 0
    obstacle_collision_events = 0
    constraint_integral = 0.0
    success = 0.0
    coverage = 0.0
    steps = 0

    for step in range(rollout_horizon):
        env.t = step
        obs = _observe_from_state(env, pos, vel)
        action_2d = np.asarray(policy(obs), dtype=float)
        action_2d = np.clip(action_2d.reshape(env.n_agents, SimpleSwarmEnv.action_dim), -1.0, 1.0)
        action_2d = apply_dynamic_safety_filter(
            action_2d,
            env,
            pos,
            vel,
            gain=float(obstacle_avoidance_gain),
            margin=float(obstacle_avoidance_margin),
            dt=dt,
            max_speed=max_speed,
        )
        desired_vel = np.zeros_like(vel)
        desired_vel[:, :2] = action_2d * max_speed
        desired_vel[:, 2] = z_kp * (altitude - pos[:, 2]) - z_kd * vel[:, 2]
        acc = np.clip((desired_vel - vel) / dt, -max_acc, max_acc)
        vel = (vel + acc * dt) * (1.0 - drag * dt)
        speed_xy = np.linalg.norm(vel[:, :2], axis=1, keepdims=True)
        scale = np.minimum(1.0, max_speed / np.maximum(speed_xy, 1e-9))
        vel[:, :2] *= scale
        pos += vel * dt
        pos[:, 0] = np.clip(pos[:, 0], 0.0, env.map_x)
        pos[:, 1] = np.clip(pos[:, 1], 0.0, env.map_y)
        pos[:, 2] = np.clip(pos[:, 2], 0.8, max(3.8, mission.map_size[2] - 0.3))

        collisions, pair_collisions, obstacle_collisions, violation = _collision_metrics(env, pos)
        collision_events += collisions
        pair_collision_events += pair_collisions
        obstacle_collision_events += obstacle_collisions
        constraint_integral += violation
        success, coverage = _nearest_target_metrics(env, pos)
        action_norm_sum += float(np.linalg.norm(action_2d, axis=1).mean())
        trajectory.append(pos.tolist())
        steps = step + 1
        if success >= 0.999 and mission.task_type == "formation_passage":
            break

    communication_load = min(1.0, mission.communication_top_k / max(1, env.n_agents - 1))
    path_aggressiveness = min(1.0, action_norm_sum / max(1, steps))
    constraint_violation = min(1.0, constraint_integral / max(1, steps))
    metrics = {
        "success_rate": float(success),
        "coverage_rate": float(coverage),
        "communication_load": float(communication_load),
        "path_aggressiveness": float(path_aggressiveness),
        "constraint_violation": float(constraint_violation),
        "collision_events": int(collision_events),
        "pair_collision_events": int(pair_collision_events),
        "obstacle_collision_events": int(obstacle_collision_events),
        "mean_altitude_m": float(np.mean(pos[:, 2])),
        "altitude_error_m": float(np.mean(np.abs(pos[:, 2] - altitude))),
        "completion_time": float(steps / max(1, rollout_horizon)),
        "evaluation_cost": 4.5,
        "generalization_score": float(np.clip(0.55 * success + 0.30 * coverage + 0.15 * (1.0 - constraint_violation), 0.0, 1.0)),
    }
    return DynamicProxyResult(metrics=metrics, steps=steps, trajectory=trajectory)


def _observe_from_state(env: SimpleSwarmEnv, pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
    old_pos = env.pos.copy()
    old_vel = env.vel.copy()
    try:
        env.pos = pos[:, :2].copy()
        env.vel = vel[:, :2].copy()
        return env.observe()
    finally:
        env.pos = old_pos
        env.vel = old_vel


def apply_dynamic_safety_filter(
    actions: np.ndarray,
    env: SimpleSwarmEnv,
    pos: np.ndarray,
    vel: np.ndarray,
    *,
    gain: float,
    margin: float,
    dt: float,
    max_speed: float,
) -> np.ndarray:
    """Project high-level actions away from imminent obstacle and pair collisions."""

    if gain <= 0.0:
        return actions

    filtered = np.clip(np.asarray(actions, dtype=float).copy(), -1.0, 1.0)
    xy = np.asarray(pos[:, :2], dtype=float)
    vel_xy = np.asarray(vel[:, :2], dtype=float)
    margin_world = _safety_margin_world(env, margin)
    gain = float(gain)

    if len(env.obstacles):
        obstacle_delta = xy[:, None, :] - env.obstacles[None, :, :]
        obstacle_dist = np.linalg.norm(obstacle_delta, axis=2)
        nearest_idx = np.argmin(obstacle_dist, axis=1)
        nearest_dist = obstacle_dist[np.arange(env.n_agents), nearest_idx]
        nearest_delta = obstacle_delta[np.arange(env.n_agents), nearest_idx]
        away = nearest_delta / np.maximum(nearest_dist[:, None], 1e-9)
        guard_radius = env.obstacle_radius + margin_world
        strength = np.clip((guard_radius - nearest_dist) / max(margin_world, 1e-9), 0.0, 1.0)
        inward = np.maximum(0.0, -np.sum(filtered * away, axis=1))
        filtered += (gain * strength + (1.0 + gain) * inward * strength)[:, None] * away

        tangent_a = np.stack([-away[:, 1], away[:, 0]], axis=1)
        tangent_b = -tangent_a
        progress_axis = np.array([1.0, 0.0], dtype=float)
        tangent = np.where(
            (tangent_a @ progress_axis)[:, None] >= (tangent_b @ progress_axis)[:, None],
            tangent_a,
            tangent_b,
        )
        predicted_xy = xy + (0.55 * vel_xy + filtered * float(max_speed)) * max(0.02, float(dt))
        predicted_dist = np.linalg.norm(predicted_xy[:, None, :] - env.obstacles[None, :, :], axis=2)
        predicted_min = np.min(predicted_dist, axis=1)
        predicted_risk = predicted_min < (env.obstacle_radius + 0.35 * margin_world)
        tangent_strength = np.where(predicted_risk, 0.35 + 0.25 * gain, 0.15 * strength)
        filtered += tangent_strength[:, None] * tangent

        emergency = predicted_min < (env.obstacle_radius + 0.08 * margin_world)
        if np.any(emergency):
            emergency_action = 0.78 * away[emergency] + 0.22 * tangent[emergency]
            norm = np.linalg.norm(emergency_action, axis=1, keepdims=True)
            filtered[emergency] = emergency_action / np.maximum(norm, 1e-9)

    if env.n_agents > 1:
        pair_guard = env.min_sep + 0.45 * margin_world
        pair_band = max(pair_guard - env.min_sep, 1e-9)
        for i in range(env.n_agents):
            for j in range(i + 1, env.n_agents):
                delta = xy[i] - xy[j]
                dist = float(np.linalg.norm(delta))
                predicted_i = xy[i] + (0.55 * vel_xy[i] + filtered[i] * float(max_speed)) * max(0.02, float(dt))
                predicted_j = xy[j] + (0.55 * vel_xy[j] + filtered[j] * float(max_speed)) * max(0.02, float(dt))
                predicted_delta = predicted_i - predicted_j
                predicted_dist = float(np.linalg.norm(predicted_delta))
                if dist >= pair_guard and predicted_dist >= pair_guard:
                    continue
                active_delta = delta if dist <= predicted_dist else predicted_delta
                away = active_delta / max(float(np.linalg.norm(active_delta)), 1e-9)
                current_risk = float(np.clip((pair_guard - dist) / pair_band, 0.0, 1.0))
                predicted_risk = float(np.clip((pair_guard - predicted_dist) / pair_band, 0.0, 1.0))
                strength = gain * 0.75 * max(current_risk, predicted_risk)
                relative_action = filtered[i] - filtered[j]
                relative_velocity = vel_xy[i] - vel_xy[j]
                closing = max(0.0, -float(np.dot(relative_action, away)))
                closing_velocity = max(0.0, -float(np.dot(relative_velocity, away)) / max(float(max_speed), 1e-9))
                impulse = strength * (1.0 + closing + closing_velocity) * away
                if predicted_dist < env.min_sep + 0.08 * margin_world:
                    impulse += (0.35 + 0.15 * gain) * away
                filtered[i] += impulse
                filtered[j] -= impulse

    return np.clip(filtered, -1.0, 1.0)


def _safety_margin_world(env: SimpleSwarmEnv, margin: float) -> float:
    margin = max(0.0, float(margin))
    if margin <= 1.0:
        return margin * min(float(env.map_x), float(env.map_y))
    return margin


def _nearest_target_metrics(env: SimpleSwarmEnv, pos: np.ndarray) -> tuple[float, float]:
    old_pos = env.pos.copy()
    try:
        env.pos = pos[:, :2].copy()
        if env.mission.task_type == "formation_passage":
            return env.success_rate(), env.coverage_rate()
        dists = np.linalg.norm(pos[:, None, :2] - env.targets[None, :, :], axis=2)
        visible = np.any(dists <= env.sensor_range, axis=0)
        found = float(np.mean(visible)) if len(visible) else 0.0
        return found, found
    finally:
        env.pos = old_pos


def _collision_metrics(env: SimpleSwarmEnv, pos: np.ndarray) -> tuple[int, int, int, float]:
    pair_collisions = 0
    for i in range(env.n_agents):
        for j in range(i + 1, env.n_agents):
            if np.linalg.norm(pos[i, :2] - pos[j, :2]) < env.min_sep:
                pair_collisions += 1
    obstacle_collisions = 0
    if len(env.obstacles):
        dists = np.linalg.norm(pos[:, None, :2] - env.obstacles[None, :, :], axis=2)
        obstacle_collisions = int(np.sum(dists < env.obstacle_radius))
    total = pair_collisions + obstacle_collisions
    possible = max(1.0, env.n_agents * (env.n_agents - 1) / 2 + env.n_agents * max(1, len(env.obstacles)))
    return total, pair_collisions, obstacle_collisions, total / possible
