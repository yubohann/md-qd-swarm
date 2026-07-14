"""A lightweight continuous multi-agent swarm environment.

This is the Phase-2 executable bridge before VMAS/POGEMA/IsaacLab are wired in.
It uses real rollouts, continuous actions, obstacles, target discovery, and
formation passage metrics, but it is still a local proxy environment rather than
a public benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from envs.mission_spec import MissionSpec


PolicyFn = Callable[[np.ndarray], np.ndarray]


@dataclass
class RolloutResult:
    metrics: dict[str, float]
    total_reward: float
    steps: int
    trajectory: list[list[list[float]]]


class SimpleSwarmEnv:
    obs_dim = 10
    action_dim = 2

    def __init__(
        self,
        mission: MissionSpec,
        *,
        seed: int = 0,
        horizon: int | None = None,
        communication_values: dict[str, Any] | None = None,
    ) -> None:
        self.mission = mission
        self.rng = np.random.default_rng(seed)
        self.n_agents = max(2, mission.agent_count)
        self.map_x = float(mission.map_size[0])
        self.map_y = float(mission.map_size[1])
        self.horizon = int(horizon or mission.time_limit)
        self.max_speed = max(0.65, min(1.4, self.map_x / max(45.0, self.horizon * 0.75)))
        self.sensor_range = float(mission.raw.get("sensing_spec", {}).get("range_m", max(self.map_x, self.map_y) * 0.16))
        self.min_sep = max(0.8, min(self.map_x, self.map_y) * 0.035)
        self.obstacle_radius = max(0.8, min(self.map_x, self.map_y) * 0.045)
        self.target_count = max(1, int(round(3 + mission.target_density * 9)))
        self.obstacle_count = max(1, int(round(2 + mission.obstacle_density * 10)))
        self.communication_values = dict(communication_values or {})
        self._configure_communication()
        self.reset()

    def _configure_communication(self) -> None:
        spec = self.mission.raw.get("communication_spec", {})
        if not isinstance(spec, dict):
            spec = {}
        radius = float(self.communication_values.get("communication_radius", spec.get("radius_m", 12.0)))
        top_k = float(self.communication_values.get("neighbor_top_k", spec.get("top_k", self.mission.communication_top_k)))
        dropout = float(self.communication_values.get("dropout_rate", spec.get("dropout_rate", 0.10)))
        delay = float(self.communication_values.get("message_delay", spec.get("message_delay", 0.02)))
        max_extent = max(self.map_x, self.map_y)
        self.communication_radius = float(np.clip(radius, 0.0, 2.0 * max_extent))
        self.communication_top_k = int(np.clip(int(round(top_k)), 0, max(0, self.n_agents - 1)))
        self.communication_dropout_rate = float(np.clip(dropout, 0.0, 0.95))
        self.communication_message_delay = float(max(0.0, delay))

    def reset(self) -> np.ndarray:
        y0 = np.linspace(0.2 * self.map_y, 0.8 * self.map_y, self.n_agents)
        self.pos = np.stack([np.full(self.n_agents, 0.08 * self.map_x), y0], axis=1)
        self.pos += self.rng.normal(0.0, 0.35, size=self.pos.shape)
        self._repair_initial_spacing()
        self.vel = np.zeros((self.n_agents, 2), dtype=float)
        self.t = 0
        self.collision_events = 0
        self.action_norm_sum = 0.0
        self.action_delta_sum = 0.0
        self.pair_proximity_risk_sum = 0.0
        self.obstacle_proximity_risk_sum = 0.0
        self.path_length_sum = 0.0
        self.previous_actions = np.zeros((self.n_agents, self.action_dim), dtype=float)
        self.trajectory: list[list[list[float]]] = [self.pos.tolist()]
        self.communication_requested_message_sum = 0.0
        self.communication_delivered_message_sum = 0.0
        self.communication_dropped_message_sum = 0.0
        self.communication_neighbor_count_samples: list[float] = []
        self.communication_requested_count_samples: list[float] = []
        self.communication_delivered_count_samples: list[float] = []
        self.communication_delay_sum = 0.0
        self.communication_delay_count = 0
        self.communication_step_delivered_totals: list[float] = []

        self.obstacles = self._sample_points(self.obstacle_count, low=0.2, high=0.82)
        if self.mission.task_type == "formation_passage":
            self.targets = self._formation_slots(final_x=0.90 * self.map_x)
        else:
            self.targets = self._sample_points(self.target_count, low=0.28, high=0.90)
        self.target_found = np.zeros(len(self.targets), dtype=bool)
        return self.observe()

    def _sample_points(self, count: int, *, low: float, high: float) -> np.ndarray:
        xs = self.rng.uniform(low * self.map_x, high * self.map_x, size=count)
        ys = self.rng.uniform(0.12 * self.map_y, 0.88 * self.map_y, size=count)
        return np.stack([xs, ys], axis=1)

    def _repair_initial_spacing(self) -> None:
        for _ in range(12):
            repaired = False
            for i in range(self.n_agents):
                for j in range(i + 1, self.n_agents):
                    delta = self.pos[i] - self.pos[j]
                    dist = float(np.linalg.norm(delta))
                    if dist >= self.min_sep:
                        continue
                    if dist < 1e-9:
                        delta = np.array([0.0, 1.0], dtype=float)
                        dist = 1.0
                    direction = delta / dist
                    push = 0.5 * (self.min_sep - dist + 1e-3) * direction
                    self.pos[i] += push
                    self.pos[j] -= push
                    repaired = True
            self.pos[:, 0] = np.clip(self.pos[:, 0], 0.0, self.map_x)
            self.pos[:, 1] = np.clip(self.pos[:, 1], 0.0, self.map_y)
            if not repaired:
                break

    def _formation_slots(self, *, final_x: float) -> np.ndarray:
        center = 0.5 * self.map_y
        offsets = np.linspace(-0.22 * self.map_y, 0.22 * self.map_y, self.n_agents)
        return np.stack([np.full(self.n_agents, final_x), center + offsets], axis=1)

    def observe(self) -> np.ndarray:
        obs = np.zeros((self.n_agents, self.obs_dim), dtype=float)
        center = self.pos.mean(axis=0)
        if self.mission.task_type != "formation_passage":
            unseen = self.targets[~self.target_found]
            active_targets = unseen if len(unseen) else self.targets

        for i in range(self.n_agents):
            p = self.pos[i]
            if self.mission.task_type == "formation_passage":
                nearest_target = self.targets[min(i, len(self.targets) - 1)]
            else:
                nearest_target = active_targets[np.argmin(np.linalg.norm(active_targets - p, axis=1))]
            if len(self.obstacles):
                nearest_obstacle = self.obstacles[np.argmin(np.linalg.norm(self.obstacles - p, axis=1))]
            else:
                nearest_obstacle = p
            neighbor_dist = np.linalg.norm(self.pos - p, axis=1)
            neighbor_dist = neighbor_dist[neighbor_dist > 1e-9]
            mean_neighbor = float(np.mean(neighbor_dist)) if len(neighbor_dist) else 0.0
            obs[i] = np.array(
                [
                    p[0] / self.map_x,
                    p[1] / self.map_y,
                    self.vel[i, 0] / self.max_speed,
                    self.vel[i, 1] / self.max_speed,
                    (nearest_target[0] - p[0]) / self.map_x,
                    (nearest_target[1] - p[1]) / self.map_y,
                    (nearest_obstacle[0] - p[0]) / self.map_x,
                    (nearest_obstacle[1] - p[1]) / self.map_y,
                    mean_neighbor / max(self.map_x, self.map_y),
                    1.0 - self.t / max(1, self.horizon),
                ],
                dtype=float,
            )
        return obs

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, float]]:
        actions = np.asarray(actions, dtype=float).reshape(self.n_agents, self.action_dim)
        actions = np.clip(actions, -1.0, 1.0)
        action_delta = float(np.linalg.norm(actions - self.previous_actions, axis=1).mean())
        self.previous_actions = actions.copy()
        prev_pos = self.pos.copy()
        self.vel = actions * self.max_speed
        self.pos = self.pos + self.vel
        self.pos[:, 0] = np.clip(self.pos[:, 0], 0.0, self.map_x)
        self.pos[:, 1] = np.clip(self.pos[:, 1], 0.0, self.map_y)
        self.t += 1

        step_path = float(np.linalg.norm(self.pos - prev_pos, axis=1).sum())
        self.path_length_sum += step_path
        self.action_norm_sum += float(np.linalg.norm(actions, axis=1).mean())
        self.action_delta_sum += action_delta
        collisions = self._collision_count()
        self.collision_events += collisions
        pair_risk, obstacle_risk = self._proximity_risk()
        self.pair_proximity_risk_sum += pair_risk
        self.obstacle_proximity_risk_sum += obstacle_risk
        self._update_communication_telemetry()
        newly_found = self._update_targets()

        if self.mission.task_type == "formation_passage":
            progress = float(np.mean((self.pos[:, 0] - prev_pos[:, 0]) / max(1e-9, self.map_x)))
            formation_error = self._formation_error()
            finish_bonus = 1.0 if self._formation_success() else 0.0
            reward = 2.5 * progress + finish_bonus - 0.20 * formation_error - 0.05 * collisions
        else:
            coverage = self.coverage_rate()
            dispersion = self.search_dispersion()
            forward = float(np.mean((self.pos[:, 0] - prev_pos[:, 0]) / max(1e-9, self.map_x)))
            reward = 0.85 * newly_found + 0.18 * coverage + 0.04 * dispersion + 0.10 * forward - 0.05 * collisions

        reward -= 0.003 * float(np.square(actions).sum(axis=1).mean())
        done = self.t >= self.horizon or self.success_rate() >= 0.999
        self.trajectory.append(self.pos.tolist())
        return self.observe(), float(reward), bool(done), self.metrics()

    def _update_communication_telemetry(self) -> None:
        if self.n_agents <= 1:
            self.communication_step_delivered_totals.append(0.0)
            return
        if self.communication_top_k <= 0 or self.communication_radius <= 0.0:
            self.communication_neighbor_count_samples.extend([0.0 for _ in range(self.n_agents)])
            self.communication_requested_count_samples.extend([0.0 for _ in range(self.n_agents)])
            self.communication_delivered_count_samples.extend([0.0 for _ in range(self.n_agents)])
            self.communication_step_delivered_totals.append(0.0)
            return

        diff = self.pos[:, None, :] - self.pos[None, :, :]
        dists = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(dists, np.inf)
        step_requested = 0.0
        step_delivered = 0.0
        step_dropped = 0.0
        for agent_idx in range(self.n_agents):
            reachable = np.flatnonzero(dists[agent_idx] <= self.communication_radius)
            neighbor_count = float(len(reachable))
            self.communication_neighbor_count_samples.append(neighbor_count)
            if len(reachable):
                ordered = reachable[np.argsort(dists[agent_idx, reachable])]
                selected = ordered[: self.communication_top_k]
            else:
                selected = np.asarray([], dtype=int)
            requested = float(len(selected))
            if len(selected):
                delivered_mask = self.rng.random(len(selected)) >= self.communication_dropout_rate
                delivered = float(np.sum(delivered_mask))
            else:
                delivered = 0.0
            dropped = requested - delivered
            if delivered > 0.0:
                jitter = self.rng.uniform(0.5, 1.5, size=int(delivered))
                self.communication_delay_sum += float(np.sum(self.communication_message_delay * jitter))
                self.communication_delay_count += int(delivered)
            self.communication_requested_count_samples.append(requested)
            self.communication_delivered_count_samples.append(delivered)
            step_requested += requested
            step_delivered += delivered
            step_dropped += dropped

        self.communication_requested_message_sum += step_requested
        self.communication_delivered_message_sum += step_delivered
        self.communication_dropped_message_sum += step_dropped
        self.communication_step_delivered_totals.append(step_delivered)

    def _communication_metrics(self) -> dict[str, float]:
        possible_per_step = max(1.0, float(self.n_agents * max(1, self.n_agents - 1)))
        requested_total = max(0.0, self.communication_requested_message_sum)
        delivered_total = max(0.0, self.communication_delivered_message_sum)
        neighbor_samples = np.asarray(self.communication_neighbor_count_samples, dtype=float)
        requested_samples = np.asarray(self.communication_requested_count_samples, dtype=float)
        delivered_samples = np.asarray(self.communication_delivered_count_samples, dtype=float)
        temporal = np.asarray(self.communication_step_delivered_totals, dtype=float)
        if len(temporal) and float(np.sum(temporal)) > 0.0:
            hist = np.bincount(np.maximum(0, np.rint(temporal).astype(int)))
            probs = hist[hist > 0].astype(float) / max(1.0, float(np.sum(hist)))
            entropy = float(-np.sum(probs * np.log(probs + 1e-12)))
            temporal_entropy = entropy / max(1e-12, float(np.log(len(probs)))) if len(probs) > 1 else 0.0
        else:
            temporal_entropy = 0.0
        delivered_density = delivered_total / max(1.0, float(self.t) * possible_per_step)
        return {
            "communication_measured_runtime_telemetry": 1.0,
            "communication_load": float(np.clip(delivered_density, 0.0, 1.0)),
            "communication_runtime_neighbor_count_mean": float(np.mean(neighbor_samples)) if len(neighbor_samples) else 0.0,
            "communication_runtime_neighbor_count_p90": float(np.percentile(neighbor_samples, 90)) if len(neighbor_samples) else 0.0,
            "communication_requested_message_count_mean": float(np.mean(requested_samples)) if len(requested_samples) else 0.0,
            "communication_delivered_message_count_mean": float(np.mean(delivered_samples)) if len(delivered_samples) else 0.0,
            "communication_dropped_message_count_mean": float(
                self.communication_dropped_message_sum / max(1.0, float(self.t * self.n_agents))
            ),
            "communication_delivery_ratio": float(delivered_total / max(1e-9, requested_total)) if requested_total else 0.0,
            "communication_delay_realized_mean": float(
                self.communication_delay_sum / max(1, self.communication_delay_count)
            ),
            "communication_temporal_entropy": float(np.clip(temporal_entropy, 0.0, 1.0)),
            "communication_radius_used": float(self.communication_radius),
            "communication_top_k_used": float(self.communication_top_k),
            "communication_dropout_rate_used": float(self.communication_dropout_rate),
            "communication_message_delay_used": float(self.communication_message_delay),
            "communication_possible_directed_edges": float(possible_per_step),
        }

    def _collision_count(self) -> int:
        count = 0
        for i in range(self.n_agents):
            for j in range(i + 1, self.n_agents):
                if np.linalg.norm(self.pos[i] - self.pos[j]) < self.min_sep:
                    count += 1
        if len(self.obstacles):
            dists = np.linalg.norm(self.pos[:, None, :] - self.obstacles[None, :, :], axis=2)
            count += int(np.sum(dists < self.obstacle_radius))
        return count

    def _proximity_risk(self) -> tuple[float, float]:
        pair_risks = []
        pair_margin = max(1e-9, 1.8 * self.min_sep)
        for i in range(self.n_agents):
            for j in range(i + 1, self.n_agents):
                dist = float(np.linalg.norm(self.pos[i] - self.pos[j]))
                pair_risks.append(float(np.clip((pair_margin - dist) / pair_margin, 0.0, 1.0)))
        pair_risk = float(np.mean(pair_risks)) if pair_risks else 0.0
        obstacle_risk = 0.0
        if len(self.obstacles):
            dists = np.linalg.norm(self.pos[:, None, :] - self.obstacles[None, :, :], axis=2)
            nearest = np.min(dists, axis=1)
            obstacle_margin = max(1e-9, 1.8 * self.obstacle_radius)
            obstacle_risk = float(np.mean(np.clip((obstacle_margin - nearest) / obstacle_margin, 0.0, 1.0)))
        return pair_risk, obstacle_risk

    def _update_targets(self) -> float:
        if self.mission.task_type == "formation_passage":
            return 0.0
        dists = np.linalg.norm(self.pos[:, None, :] - self.targets[None, :, :], axis=2)
        visible = np.any(dists <= self.sensor_range, axis=0)
        newly_found = np.logical_and(visible, ~self.target_found)
        self.target_found = np.logical_or(self.target_found, visible)
        return float(np.sum(newly_found)) / max(1, len(self.targets))

    def _formation_error(self) -> float:
        slots = self.targets
        ordered = self.pos[np.argsort(self.pos[:, 1])]
        slot_ordered = slots[np.argsort(slots[:, 1])]
        err = np.linalg.norm(ordered - slot_ordered, axis=1)
        return float(np.mean(err) / max(self.map_x, self.map_y))

    def _formation_success(self) -> bool:
        return bool(np.all(self.pos[:, 0] >= 0.86 * self.map_x) and self._formation_error() < 0.12)

    def coverage_rate(self) -> float:
        if self.mission.task_type == "formation_passage":
            progress = np.clip(np.mean(self.pos[:, 0]) / max(1e-9, 0.90 * self.map_x), 0.0, 1.0)
            return float(progress)
        return float(np.mean(self.target_found)) if len(self.target_found) else 0.0

    def success_rate(self) -> float:
        if self.mission.task_type == "formation_passage":
            if self._formation_success():
                return 1.0
            progress = np.clip(np.mean(self.pos[:, 0]) / max(1e-9, 0.90 * self.map_x), 0.0, 1.0)
            return float(0.70 * progress + 0.30 * max(0.0, 1.0 - self._formation_error() / 0.25))
        return self.coverage_rate()

    def search_dispersion(self) -> float:
        if self.n_agents < 2:
            return 0.0
        dists = []
        for i in range(self.n_agents):
            for j in range(i + 1, self.n_agents):
                dists.append(float(np.linalg.norm(self.pos[i] - self.pos[j])))
        return float(np.clip(np.mean(dists) / max(self.map_x, self.map_y), 0.0, 1.0))

    def metrics(self) -> dict[str, float]:
        formation_error = self._formation_error() if self.mission.task_type == "formation_passage" else 0.0
        communication_metrics = self._communication_metrics()
        possible_pair_conflicts = self.n_agents * (self.n_agents - 1) / 2
        possible_obstacle_conflicts = self.n_agents * max(1, len(self.obstacles))
        possible_conflicts = max(1.0, possible_pair_conflicts + possible_obstacle_conflicts)
        constraint_violation = min(1.0, self.collision_events / max(1.0, self.t * possible_conflicts))
        path_aggressiveness = min(1.0, self.action_norm_sum / max(1.0, self.t))
        action_delta_mean = min(1.0, self.action_delta_sum / max(1.0, self.t))
        pair_proximity_risk = min(1.0, self.pair_proximity_risk_sum / max(1.0, self.t))
        obstacle_proximity_risk = min(1.0, self.obstacle_proximity_risk_sum / max(1.0, self.t))
        proximity_risk = min(1.0, 0.5 * pair_proximity_risk + 0.5 * obstacle_proximity_risk)
        dynamics_risk_score = min(
            1.0,
            0.30 * path_aggressiveness
            + 0.30 * action_delta_mean
            + 0.25 * proximity_risk
            + 0.15 * constraint_violation,
        )
        success = self.success_rate()
        coverage = self.coverage_rate()
        metrics = {
            "success_rate": float(np.clip(success, 0.0, 1.0)),
            "coverage_rate": float(np.clip(coverage, 0.0, 1.0)),
            "formation_error": float(np.clip(formation_error, 0.0, 1.0)),
            "formation_compactness": float(np.clip(1.0 - formation_error / 0.35, 0.0, 1.0)),
            "search_dispersion": self.search_dispersion(),
            "path_aggressiveness": float(path_aggressiveness),
            "action_delta_mean": float(action_delta_mean),
            "pair_proximity_risk": float(pair_proximity_risk),
            "obstacle_proximity_risk": float(obstacle_proximity_risk),
            "dynamics_risk_score": float(dynamics_risk_score),
            "constraint_violation": float(constraint_violation),
            "generalization_score": float(np.clip(0.55 * success + 0.30 * coverage + 0.15 * (1.0 - constraint_violation), 0.0, 1.0)),
            "evaluation_cost": float(self.t / max(1, self.horizon)),
            "episode_return": 0.0,
            "completion_time": float(self.t / max(1, self.horizon)),
            "path_cost": float(self.path_length_sum / max(1.0, self.n_agents * max(self.map_x, self.map_y))),
        }
        metrics.update(communication_metrics)
        return metrics


def rollout_policy(
    mission: MissionSpec,
    policy: PolicyFn,
    *,
    seed: int = 0,
    horizon: int | None = None,
    communication_values: dict[str, Any] | None = None,
) -> RolloutResult:
    env = SimpleSwarmEnv(mission, seed=seed, horizon=horizon, communication_values=communication_values)
    obs = env.reset()
    total_reward = 0.0
    done = False
    info: dict[str, float] = {}
    while not done:
        actions = policy(obs)
        obs, reward, done, info = env.step(actions)
        total_reward += reward
    metrics = env.metrics()
    metrics["episode_return"] = float(total_reward / max(1, env.t))
    return RolloutResult(metrics=metrics, total_reward=float(total_reward), steps=env.t, trajectory=env.trajectory)
