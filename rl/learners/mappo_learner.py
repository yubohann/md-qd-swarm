"""Lightweight parameter-shared PPO-style learner.

This is an executable Phase-2 learner for the local simple-swarm environment.
It is not a full MAPPO implementation: there is no centralized critic yet. The
interface and artifacts are designed so a PyTorch MAPPO implementation can
replace it without changing the outer MD-QD-Swarm loop.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from envs.mission_spec import MissionSpec
from envs.public_adapters.simple_swarm_env import SimpleSwarmEnv, rollout_policy
from mdqd.io import load_structured_config, write_json
from rl.learners.base import BaseLearner, LearnerResult


class MAPPOLearner(BaseLearner):
    learner_name = "mappo"

    def train(self, config: dict[str, Any]) -> LearnerResult:
        seed = int(config.get("seed", 0))
        rng = np.random.default_rng(seed)
        mission_payload = _load_mission_payload(config)
        mission = MissionSpec.from_dict(mission_payload)
        output_dir = Path(str(config.get("output_dir", "results/inner_rl/mappo_smoke")))
        output_dir.mkdir(parents=True, exist_ok=True)

        episodes = int(config.get("episodes", 80))
        horizon = int(config.get("horizon", min(160, mission.time_limit)))
        gamma = float(config.get("gamma", 0.97))
        lr = float(config.get("learning_rate", 0.035))
        clip_eps = float(config.get("clip_epsilon", 0.20))
        std = float(config.get("action_std", 0.35))
        eval_interval = max(1, int(config.get("eval_interval", 10)))

        obs_dim = SimpleSwarmEnv.obs_dim + 1
        action_dim = SimpleSwarmEnv.action_dim
        weights = rng.normal(0.0, 0.08, size=(obs_dim, action_dim))
        if bool(config.get("warm_start", True)):
            weights[4, 0] += 2.2
            weights[5, 1] += 2.2
            weights[6, 0] -= 0.28
            weights[7, 1] -= 0.28
            weights[8, :] += 0.04
        training_curve: list[dict[str, float]] = []

        for episode in range(1, episodes + 1):
            env = SimpleSwarmEnv(mission, seed=seed * 1000 + episode, horizon=horizon)
            obs = env.reset()
            batch_obs: list[np.ndarray] = []
            batch_actions: list[np.ndarray] = []
            batch_logp: list[np.ndarray] = []
            rewards: list[float] = []
            done = False
            while not done:
                obs_aug = _augment(obs)
                mean = np.clip(obs_aug @ weights, -1.0, 1.0)
                actions = np.clip(mean + rng.normal(0.0, std, size=mean.shape), -1.0, 1.0)
                old_logp = _gaussian_logp(actions, mean, std)
                next_obs, reward, done, _ = env.step(actions)
                batch_obs.append(obs_aug)
                batch_actions.append(actions)
                batch_logp.append(old_logp)
                rewards.append(float(reward))
                obs = next_obs

            returns = _discounted_returns(rewards, gamma)
            advantages = returns - float(np.mean(returns))
            adv_scale = float(np.std(advantages) + 1e-8)
            advantages = advantages / adv_scale
            weights += lr * _ppo_gradient(weights, batch_obs, batch_actions, batch_logp, advantages, std, clip_eps)

            if episode == 1 or episode % eval_interval == 0 or episode == episodes:
                eval_result = rollout_policy(
                    mission,
                    lambda eval_obs: np.clip(_augment(eval_obs) @ weights, -1.0, 1.0),
                    seed=seed + 99 + episode,
                    horizon=horizon,
                )
                row = {
                    "episode": float(episode),
                    "train_return": float(sum(rewards) / max(1, len(rewards))),
                    "eval_return": float(eval_result.metrics["episode_return"]),
                    "success_rate": float(eval_result.metrics["success_rate"]),
                    "coverage_rate": float(eval_result.metrics["coverage_rate"]),
                    "constraint_violation": float(eval_result.metrics["constraint_violation"]),
                }
                training_curve.append(row)

        checkpoint = {
            "schema": "md_qd_swarm_linear_shared_policy_v1",
            "learner_name": self.learner_name,
            "mission_id": mission.mission_id,
            "obs_dim": SimpleSwarmEnv.obs_dim,
            "action_dim": SimpleSwarmEnv.action_dim,
            "weights": weights.tolist(),
            "action_std": std,
        }
        checkpoint_path = output_dir / "checkpoint.json"
        curve_path = output_dir / "training_curve.json"
        write_json(checkpoint_path, checkpoint)
        write_json(curve_path, training_curve)
        metadata = {
            "status": "trained_simple_swarm",
            "mission_id": mission.mission_id,
            "episodes": episodes,
            "horizon": horizon,
            "checkpoint_path": str(checkpoint_path),
            "training_curve_path": str(curve_path),
            "final_eval": training_curve[-1] if training_curve else {},
            "limitation": "PPO-style shared linear policy without centralized critic; not paper-grade MAPPO.",
        }
        return LearnerResult(checkpoint_path=str(checkpoint_path), training_curve=training_curve, metadata=metadata)


def _load_mission_payload(config: dict[str, Any]) -> dict[str, Any]:
    if "mission" in config and isinstance(config["mission"], dict):
        return config["mission"]
    if "mission_path" in config:
        return load_structured_config(config["mission_path"])
    raise ValueError("MAPPOLearner config requires mission or mission_path")


def _augment(obs: np.ndarray) -> np.ndarray:
    return np.concatenate([obs, np.ones((obs.shape[0], 1), dtype=float)], axis=1)


def _gaussian_logp(actions: np.ndarray, mean: np.ndarray, std: float) -> np.ndarray:
    var = std * std
    return -0.5 * np.sum(((actions - mean) ** 2) / var + np.log(2.0 * np.pi * var), axis=1)


def _discounted_returns(rewards: list[float], gamma: float) -> np.ndarray:
    out = np.zeros(len(rewards), dtype=float)
    running = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        running = rewards[i] + gamma * running
        out[i] = running
    return out


def _ppo_gradient(
    weights: np.ndarray,
    batch_obs: list[np.ndarray],
    batch_actions: list[np.ndarray],
    batch_logp: list[np.ndarray],
    advantages: np.ndarray,
    std: float,
    clip_eps: float,
) -> np.ndarray:
    grad = np.zeros_like(weights)
    var = std * std
    sample_count = 0
    for obs_aug, actions, old_logp, advantage in zip(batch_obs, batch_actions, batch_logp, advantages):
        mean = np.clip(obs_aug @ weights, -1.0, 1.0)
        new_logp = _gaussian_logp(actions, mean, std)
        ratio = np.exp(np.clip(new_logp - old_logp, -5.0, 5.0))
        active = np.ones_like(ratio, dtype=bool)
        active = np.logical_and(active, ~np.logical_and(advantage > 0.0, ratio > 1.0 + clip_eps))
        active = np.logical_and(active, ~np.logical_and(advantage < 0.0, ratio < 1.0 - clip_eps))
        coeff = (advantage * ratio * active).reshape(-1, 1)
        grad += obs_aug.T @ (coeff * (actions - mean) / var)
        sample_count += obs_aug.shape[0]
    if sample_count:
        grad /= float(sample_count)
    return np.clip(grad, -0.25, 0.25)
