"""GPU-capable centralized-critic MAPPO bridge.

This learner keeps the linear shared-policy checkpoint contract used by the
IsaacSim replay scripts, but trains it with a small centralized critic over
team-level observation statistics. It is still a bridge for the local
simple-swarm environment, not a final rotor-level MAPPO stack.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from envs.mission_spec import MissionSpec
from envs.public_adapters.simple_swarm_env import SimpleSwarmEnv, rollout_policy
from mdqd.io import load_structured_config, write_json
from rl.learners.base import BaseLearner, LearnerResult


class TorchMAPPOLearner(BaseLearner):
    learner_name = "torch_mappo"

    def train(self, config: dict[str, Any]) -> LearnerResult:
        import torch

        seed = int(config.get("seed", 0))
        np.random.seed(seed)
        torch.manual_seed(seed)
        requested_device = str(config.get("device", "cuda"))
        device = torch.device(requested_device if requested_device == "cpu" or torch.cuda.is_available() else "cpu")
        mission_payload = _load_mission_payload(config)
        mission = MissionSpec.from_dict(mission_payload)
        output_dir = Path(str(config.get("output_dir", "results/inner_rl/torch_mappo_smoke")))
        output_dir.mkdir(parents=True, exist_ok=True)

        episodes = int(config.get("episodes", 50))
        horizon = int(config.get("horizon", min(140, mission.time_limit)))
        gamma = float(config.get("gamma", 0.97))
        raw_fine_tune_lr = config.get("fine_tune_lr")
        if config.get("learning_rate") is not None:
            lr = float(config["learning_rate"])
            lr_source = "learning_rate"
        elif raw_fine_tune_lr is not None:
            lr = _effective_lr_from_gene(float(raw_fine_tune_lr))
            lr_source = "fine_tune_lr_gene"
        else:
            lr = 0.028
            lr_source = "default"
        std = float(config.get("action_std", 0.32))
        entropy_weight = float(config.get("entropy_weight", 0.01))
        value_loss_weight = float(config.get("value_loss_weight", 0.45))
        critic_lr_scale = float(config.get("critic_lr_scale", 1.0))
        return_normalization = bool(config.get("return_normalization", False))
        value_clip_raw = config.get("value_clip")
        value_clip = float(value_clip_raw) if value_clip_raw is not None else None
        select_best_checkpoint = bool(config.get("select_best_checkpoint", False))
        save_eval_checkpoints = bool(config.get("save_eval_checkpoints", False))
        dynamics_smoothness_weight = float(config.get("dynamics_smoothness_weight", 0.0))
        dynamics_risk_weight = float(config.get("dynamics_risk_weight", 0.0))
        checkpoint_dynamics_weight = float(config.get("checkpoint_dynamics_weight", 0.0))
        policy_smoothing_alpha = float(config.get("policy_smoothing_alpha", 1.0))
        policy_smoothing_alpha = max(0.05, min(1.0, policy_smoothing_alpha))
        centralized_critic = bool(config.get("centralized_critic", True))
        eval_interval = max(1, int(config.get("eval_interval", 10)))
        communication_values = _communication_values_from_config(config)
        stress_size = int(config.get("gpu_stress_size", 0))
        stress_iters = int(config.get("gpu_stress_iters", 0))
        stress_a = stress_b = None
        if stress_size > 0 and stress_iters > 0 and device.type == "cuda":
            stress_a = torch.randn(stress_size, stress_size, device=device, dtype=torch.float16)
            stress_b = torch.randn(stress_size, stress_size, device=device, dtype=torch.float16)

        obs_dim = SimpleSwarmEnv.obs_dim + 1
        action_dim = SimpleSwarmEnv.action_dim
        central_dim = obs_dim * 4 + 1
        weights = torch.randn(obs_dim, action_dim, device=device, dtype=torch.float32) * 0.08
        weights.requires_grad_(True)
        critic_weights = torch.randn(central_dim, 1, device=device, dtype=torch.float32) * 0.03
        critic_weights.requires_grad_(True)
        with torch.no_grad():
            weights[4, 0] += 2.2
            weights[5, 1] += 2.2
            weights[6, 0] -= 0.28
            weights[7, 1] -= 0.28
        optimizer = torch.optim.Adam(
            [
                {"params": [weights], "lr": lr},
                {"params": [critic_weights], "lr": lr * max(0.05, critic_lr_scale)},
            ]
        )
        training_curve: list[dict[str, float]] = []
        best_score = float("-inf")
        best_weights = None
        best_critic_weights = None
        best_eval: dict[str, float] | None = None
        eval_snapshots: list[dict[str, Any]] = []

        for episode in range(1, episodes + 1):
            env = SimpleSwarmEnv(
                mission,
                seed=seed * 1000 + episode,
                horizon=horizon,
                communication_values=communication_values,
            )
            obs = env.reset()
            logps: list[torch.Tensor] = []
            entropies: list[torch.Tensor] = []
            central_features: list[torch.Tensor] = []
            rewards: list[float] = []
            done = False
            prev_action_tensor = torch.zeros((env.n_agents, action_dim), device=device, dtype=torch.float32)
            while not done:
                obs_aug = torch.as_tensor(_augment(obs), device=device, dtype=torch.float32)
                mean = torch.clamp(obs_aug @ weights, -1.0, 1.0)
                dist = torch.distributions.Normal(mean, std)
                raw_action_tensor = torch.clamp(dist.sample(), -1.0, 1.0)
                action_tensor = torch.clamp(
                    policy_smoothing_alpha * raw_action_tensor + (1.0 - policy_smoothing_alpha) * prev_action_tensor,
                    -1.0,
                    1.0,
                )
                action_delta = float(torch.linalg.norm(action_tensor.detach() - prev_action_tensor, dim=1).mean().cpu().item())
                logps.append(dist.log_prob(raw_action_tensor).sum(dim=1).mean())
                entropies.append(dist.entropy().sum(dim=1).mean())
                central_features.append(_central_features(obs_aug))
                actions = action_tensor.detach().cpu().numpy()
                obs, reward, done, info = env.step(actions)
                reward -= dynamics_smoothness_weight * action_delta
                reward -= dynamics_risk_weight * float(info.get("dynamics_risk_score", 0.0))
                prev_action_tensor = action_tensor.detach()
                rewards.append(float(reward))

            returns = torch.as_tensor(_discounted_returns(rewards, gamma), device=device, dtype=torch.float32)
            value_targets = returns
            if return_normalization and value_targets.numel() > 1:
                value_targets = (value_targets - value_targets.mean()) / (value_targets.std(unbiased=False) + 1e-8)
            if value_clip is not None and value_clip > 0.0:
                value_targets = torch.clamp(value_targets, -value_clip, value_clip)
            feature_stack = torch.stack(central_features)
            if centralized_critic:
                values = (feature_stack @ critic_weights).squeeze(-1)
                raw_advantages = value_targets - values.detach()
                value_loss = torch.nn.functional.smooth_l1_loss(values, value_targets)
            else:
                values = torch.zeros_like(value_targets)
                raw_advantages = value_targets
                value_loss = torch.zeros((), device=device, dtype=torch.float32)
            if raw_advantages.numel() > 1:
                advantages = (raw_advantages - raw_advantages.mean()) / (raw_advantages.std(unbiased=False) + 1e-8)
            else:
                advantages = raw_advantages
            logp_stack = torch.stack(logps)
            entropy_stack = torch.stack(entropies)
            actor_loss = -(logp_stack * advantages.detach()).mean()
            entropy_bonus = entropy_stack.mean()
            loss = actor_loss + value_loss_weight * value_loss - entropy_weight * entropy_bonus
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([weights, critic_weights], 1.0)
            optimizer.step()
            if stress_a is not None and stress_b is not None:
                scratch = None
                for _ in range(stress_iters):
                    scratch = stress_a @ stress_b
                if scratch is not None:
                    loss = loss + scratch.float().mean() * 0.0

            if episode == 1 or episode % eval_interval == 0 or episode == episodes:
                weights_np = weights.detach().cpu().numpy()
                eval_result = rollout_policy(
                    mission,
                    _make_policy_from_weights(weights_np, policy_smoothing_alpha),
                    seed=seed + 99 + episode,
                    horizon=horizon,
                    communication_values=communication_values,
                )
                row = {
                    "episode": float(episode),
                    "train_return": float(sum(rewards) / max(1, len(rewards))),
                    "eval_return": float(eval_result.metrics["episode_return"]),
                    "success_rate": float(eval_result.metrics["success_rate"]),
                    "coverage_rate": float(eval_result.metrics["coverage_rate"]),
                    "constraint_violation": float(eval_result.metrics["constraint_violation"]),
                    "path_aggressiveness": float(eval_result.metrics.get("path_aggressiveness", 0.0)),
                    "action_delta_mean": float(eval_result.metrics.get("action_delta_mean", 0.0)),
                    "dynamics_risk_score": float(eval_result.metrics.get("dynamics_risk_score", 0.0)),
                    "pair_proximity_risk": float(eval_result.metrics.get("pair_proximity_risk", 0.0)),
                    "obstacle_proximity_risk": float(eval_result.metrics.get("obstacle_proximity_risk", 0.0)),
                    "loss": float(loss.detach().cpu().item()),
                    "actor_loss": float(actor_loss.detach().cpu().item()),
                    "value_loss": float(value_loss.detach().cpu().item()),
                    "entropy": float(entropy_bonus.detach().cpu().item()),
                    "mean_value": float(values.detach().mean().cpu().item()) if values.numel() else 0.0,
                    "effective_learning_rate": float(lr),
                    "critic_learning_rate": float(lr * max(0.05, critic_lr_scale)),
                    "entropy_weight": float(entropy_weight),
                    "return_normalization": float(return_normalization),
                    "value_clip": float(value_clip) if value_clip is not None else 0.0,
                    "dynamics_smoothness_weight": float(dynamics_smoothness_weight),
                    "dynamics_risk_weight": float(dynamics_risk_weight),
                    "checkpoint_dynamics_weight": float(checkpoint_dynamics_weight),
                    "policy_smoothing_alpha": float(policy_smoothing_alpha),
                }
                training_curve.append(row)
                if save_eval_checkpoints:
                    eval_snapshots.append(
                        {
                            "episode": int(episode),
                            "row": dict(row),
                            "weights": weights_np.tolist(),
                            "critic_weights": critic_weights.detach().cpu().numpy().tolist(),
                        }
                    )
                if select_best_checkpoint:
                    score = _checkpoint_score(row, checkpoint_dynamics_weight=checkpoint_dynamics_weight)
                    if score > best_score:
                        best_score = score
                        best_weights = weights.detach().clone()
                        best_critic_weights = critic_weights.detach().clone()
                        best_eval = dict(row)

        selected_eval = training_curve[-1] if training_curve else {}
        selected_episode = None
        if select_best_checkpoint and best_weights is not None and best_critic_weights is not None and best_eval is not None:
            with torch.no_grad():
                weights.copy_(best_weights)
                critic_weights.copy_(best_critic_weights)
            selected_eval = best_eval
            selected_episode = int(float(best_eval.get("episode", 0.0)))

        cuda_available = bool(torch.cuda.is_available())
        checkpoint = {
            "schema": "md_qd_swarm_torch_centralized_critic_mappo_bridge_v1",
            "learner_name": self.learner_name,
            "mission_id": mission.mission_id,
            "obs_dim": SimpleSwarmEnv.obs_dim,
            "action_dim": SimpleSwarmEnv.action_dim,
            "weights": weights.detach().cpu().numpy().tolist(),
            "critic_weights": critic_weights.detach().cpu().numpy().tolist(),
            "critic_feature_dim": central_dim,
            "centralized_critic": centralized_critic,
            "action_std": std,
            "effective_learning_rate": lr,
            "learning_rate_source": lr_source,
            "fine_tune_lr_gene": float(raw_fine_tune_lr) if raw_fine_tune_lr is not None else None,
            "entropy_weight": entropy_weight,
            "value_loss_weight": value_loss_weight,
            "critic_lr_scale": critic_lr_scale,
            "critic_learning_rate": lr * max(0.05, critic_lr_scale),
            "return_normalization": return_normalization,
            "value_clip": value_clip,
            "select_best_checkpoint": select_best_checkpoint,
            "save_eval_checkpoints": save_eval_checkpoints,
            "dynamics_smoothness_weight": dynamics_smoothness_weight,
            "dynamics_risk_weight": dynamics_risk_weight,
            "checkpoint_dynamics_weight": checkpoint_dynamics_weight,
            "policy_smoothing_alpha": policy_smoothing_alpha,
            "selected_checkpoint_episode": selected_episode,
            "selected_checkpoint_score": best_score if select_best_checkpoint and selected_episode is not None else None,
            "candidate_values": dict(config.get("candidate_values", {})) if isinstance(config.get("candidate_values", {}), dict) else {},
            "communication_values": communication_values,
            "device": str(device),
            "torch_version": torch.__version__,
            "cuda_available": cuda_available,
            "cuda_device_name": torch.cuda.get_device_name(0) if cuda_available else None,
            "gpu_stress_size": stress_size,
            "gpu_stress_iters": stress_iters,
        }
        checkpoint_path = output_dir / "checkpoint.json"
        curve_path = output_dir / "training_curve.json"
        write_json(checkpoint_path, checkpoint)
        write_json(curve_path, training_curve)
        eval_checkpoint_manifest = None
        if save_eval_checkpoints:
            eval_checkpoint_dir = output_dir / "eval_checkpoints"
            manifest_entries: list[dict[str, Any]] = []
            for snapshot in eval_snapshots:
                episode_id = int(snapshot["episode"])
                candidate_checkpoint = dict(checkpoint)
                candidate_checkpoint["weights"] = snapshot["weights"]
                candidate_checkpoint["critic_weights"] = snapshot["critic_weights"]
                candidate_checkpoint["selection_role"] = "eval_candidate"
                candidate_checkpoint["selected_checkpoint_episode"] = episode_id
                candidate_checkpoint["source_eval"] = snapshot["row"]
                candidate_path = eval_checkpoint_dir / f"checkpoint_ep{episode_id:04d}.json"
                write_json(candidate_path, candidate_checkpoint)
                manifest_entries.append(
                    {
                        "episode": episode_id,
                        "checkpoint_path": str(candidate_path),
                        "source_eval": snapshot["row"],
                    }
                )
            manifest = {
                "schema": "md_qd_swarm_eval_checkpoint_manifest_v1",
                "mission_id": mission.mission_id,
                "mission_path": str(config.get("mission_path", "")),
                "seed": seed,
                "horizon": horizon,
                "learner_name": self.learner_name,
                "checkpoint_dir": str(eval_checkpoint_dir),
                "entries": manifest_entries,
                "limitation": "Eval-time checkpoint candidates for post-training selection; not a substitute for independent official benchmark evaluation.",
            }
            eval_checkpoint_manifest = output_dir / "checkpoint_candidates.json"
            write_json(eval_checkpoint_manifest, manifest)
        metadata = {
            "status": "trained_simple_swarm_torch",
            "mission_id": mission.mission_id,
            "episodes": episodes,
            "horizon": horizon,
            "checkpoint_path": str(checkpoint_path),
            "training_curve_path": str(curve_path),
            "final_eval": selected_eval,
            "last_eval": training_curve[-1] if training_curve else {},
            "device": str(device),
            "torch_version": torch.__version__,
            "cuda_available": cuda_available,
            "cuda_device_name": torch.cuda.get_device_name(0) if cuda_available else None,
            "gpu_stress_size": stress_size,
            "gpu_stress_iters": stress_iters,
            "centralized_critic": centralized_critic,
            "effective_learning_rate": lr,
            "learning_rate_source": lr_source,
            "fine_tune_lr_gene": float(raw_fine_tune_lr) if raw_fine_tune_lr is not None else None,
            "entropy_weight": entropy_weight,
            "value_loss_weight": value_loss_weight,
            "critic_lr_scale": critic_lr_scale,
            "critic_learning_rate": lr * max(0.05, critic_lr_scale),
            "return_normalization": return_normalization,
            "value_clip": value_clip,
            "select_best_checkpoint": select_best_checkpoint,
            "save_eval_checkpoints": save_eval_checkpoints,
            "eval_checkpoint_manifest": str(eval_checkpoint_manifest) if eval_checkpoint_manifest else None,
            "dynamics_smoothness_weight": dynamics_smoothness_weight,
            "dynamics_risk_weight": dynamics_risk_weight,
            "checkpoint_dynamics_weight": checkpoint_dynamics_weight,
            "policy_smoothing_alpha": policy_smoothing_alpha,
            "selected_checkpoint_episode": selected_episode,
            "selected_checkpoint_score": best_score if select_best_checkpoint and selected_episode is not None else None,
            "candidate_values": dict(config.get("candidate_values", {})) if isinstance(config.get("candidate_values", {}), dict) else {},
            "communication_values": communication_values,
            "limitation": "Centralized-critic MAPPO bridge for local simple-swarm training; not yet a paper-grade rotor-level MAPPO/FPO/ReinFlow stack.",
        }
        return LearnerResult(checkpoint_path=str(checkpoint_path), training_curve=training_curve, metadata=metadata)


def _load_mission_payload(config: dict[str, Any]) -> dict[str, Any]:
    if "mission" in config and isinstance(config["mission"], dict):
        return config["mission"]
    if "mission_path" in config:
        return load_structured_config(config["mission_path"])
    raise ValueError("TorchMAPPOLearner config requires mission or mission_path")


def _communication_values_from_config(config: dict[str, Any]) -> dict[str, Any]:
    candidate_values = config.get("candidate_values", {})
    if not isinstance(candidate_values, dict):
        candidate_values = {}
    values: dict[str, Any] = {}
    for key in ("communication_radius", "neighbor_top_k", "dropout_rate", "message_delay"):
        if key in config:
            values[key] = config[key]
        elif key in candidate_values:
            values[key] = candidate_values[key]
    return values


def _augment(obs: np.ndarray) -> np.ndarray:
    return np.concatenate([obs, np.ones((obs.shape[0], 1), dtype=float)], axis=1)


def _central_features(obs_aug: "Any") -> "Any":
    import torch

    mean = obs_aug.mean(dim=0)
    std = obs_aug.std(dim=0, unbiased=False)
    min_values = obs_aug.amin(dim=0)
    max_values = obs_aug.amax(dim=0)
    count = torch.as_tensor([obs_aug.shape[0] / 16.0], device=obs_aug.device, dtype=obs_aug.dtype)
    return torch.cat([mean, std, min_values, max_values, count], dim=0)


def _effective_lr_from_gene(fine_tune_lr: float) -> float:
    clipped = max(0.00005, min(0.003, float(fine_tune_lr)))
    return 0.004 + 14.5 * clipped


def _make_policy_from_weights(weights: np.ndarray, smoothing_alpha: float) -> Any:
    alpha = max(0.05, min(1.0, float(smoothing_alpha)))
    previous: np.ndarray | None = None

    def policy(obs: np.ndarray) -> np.ndarray:
        nonlocal previous
        raw = np.clip(_augment(obs) @ weights, -1.0, 1.0)
        if alpha >= 0.999:
            previous = raw.copy()
            return raw
        if previous is None or previous.shape != raw.shape:
            previous = np.zeros_like(raw)
        action = np.clip(alpha * raw + (1.0 - alpha) * previous, -1.0, 1.0)
        previous = action.copy()
        return action

    return policy


def _checkpoint_score(row: dict[str, float], *, checkpoint_dynamics_weight: float = 0.0) -> float:
    return (
        10.0 * float(row.get("success_rate", 0.0))
        + 2.0 * float(row.get("coverage_rate", 0.0))
        + float(row.get("eval_return", 0.0))
        - 2.0 * float(row.get("constraint_violation", 0.0))
        - float(checkpoint_dynamics_weight) * float(row.get("dynamics_risk_score", 0.0))
    )


def _discounted_returns(rewards: list[float], gamma: float) -> np.ndarray:
    out = np.zeros(len(rewards), dtype=float)
    running = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        running = rewards[i] + gamma * running
        out[i] = running
    return out
