"""Train and audit a descriptor-conditioned shared actor.

This is the DCDRG-HFAR Phase-1/B1 smoke. It asks a narrow question:
does giving a shared actor a descriptor target improve descriptor landing over
the same policy with the target hidden? It is not a final B1R decentralized
role-specialized method.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from envs.mission_spec import MissionSpec
from envs.public_adapters.simple_swarm_env import SimpleSwarmEnv
from mdqd.archive import QDArchive
from mdqd.descriptors import Descriptor, extract_descriptor
from mdqd.io import load_structured_config, write_json


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mission", default="configs/missions/formation_passage_3d.yaml")
    parser.add_argument("--train-episodes", type=int, default=48)
    parser.add_argument("--eval-targets", type=int, default=24)
    parser.add_argument("--horizon", type=int, default=80)
    parser.add_argument("--seed", type=int, default=1641)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bins", type=int, default=6)
    parser.add_argument("--descriptor-weight", type=float, default=1.4)
    parser.add_argument("--learning-rate", type=float, default=0.035)
    parser.add_argument("--action-std", type=float, default=0.34)
    parser.add_argument("--reward-mode", choices=["terminal", "miqd_lite"], default="terminal")
    parser.add_argument("--fragment-weight", type=float, default=0.75)
    parser.add_argument("--terminal-weight", type=float, default=1.0)
    parser.add_argument("--task-reward-weight", type=float, default=0.15)
    parser.add_argument("--discount", type=float, default=0.96)
    parser.add_argument("--entropy-coef", type=float, default=0.004)
    parser.add_argument("--target-mode", choices=["uniform", "support"], default="uniform")
    parser.add_argument("--support-glob", action="append", default=[])
    parser.add_argument("--support-noise", type=float, default=0.045)
    parser.add_argument("--run-name", default=None)
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _load_support_descriptors(patterns: list[str], root: Path) -> np.ndarray:
    rows: list[list[float]] = []
    for pattern in patterns:
        resolved_pattern = str((root / pattern).resolve()) if not Path(pattern).is_absolute() else pattern
        for path_text in glob.glob(resolved_pattern):
            path = Path(path_text)
            if not path.is_file():
                continue
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    descriptor = payload.get("descriptor", {})
                    values = descriptor.get("values", []) if isinstance(descriptor, dict) else []
                    if len(values) >= 4:
                        rows.append([float(value) for value in values[:4]])
    if not rows:
        return np.empty((0, 4), dtype=np.float32)
    return np.clip(np.asarray(rows, dtype=np.float32), 0.0, 1.0)


def _target_descriptor(
    rng: np.random.Generator,
    *,
    support: np.ndarray | None = None,
    support_noise: float = 0.045,
) -> np.ndarray:
    if support is not None and support.size:
        base = support[int(rng.integers(0, support.shape[0]))]
        noise = rng.normal(0.0, support_noise, size=4).astype(np.float32)
        return np.clip(base + noise, 0.02, 0.98).astype(np.float32)
    # Avoid extreme cells in the first smoke; exact corner landing is usually
    # uninformative for a short policy-gradient run.
    return rng.uniform(0.12, 0.88, size=4).astype(np.float32)


def _communication_values_from_target(target: np.ndarray) -> dict[str, float]:
    comm = float(np.clip(target[2], 0.0, 1.0))
    return {
        "communication_radius": 4.0 + 21.0 * comm,
        "neighbor_top_k": int(round(1.0 + 7.0 * comm)),
        "dropout_rate": 0.45 * (1.0 - comm),
        "message_delay": 0.30 * (1.0 - comm),
    }


def _descriptor_l2_from_metrics(metrics: dict[str, float], target: np.ndarray) -> float:
    descriptor = extract_descriptor(metrics)
    return float(math.sqrt(sum((a - b) ** 2 for a, b in zip(descriptor.values, target))))


def _augment(obs: Any, target: Any) -> Any:
    import torch

    if not torch.is_tensor(obs):
        obs = torch.as_tensor(obs, dtype=torch.float32)
    if not torch.is_tensor(target):
        target = torch.as_tensor(target, dtype=torch.float32, device=obs.device)
    target_batch = target.reshape(1, -1).repeat(obs.shape[0], 1)
    bias = torch.ones((obs.shape[0], 1), dtype=obs.dtype, device=obs.device)
    return torch.cat([obs, target_batch, bias], dim=1)


def _policy_rollout(
    *,
    mission: MissionSpec,
    weights: Any,
    target: np.ndarray,
    seed: int,
    horizon: int,
    std: float,
    train: bool,
    hidden_target: bool = False,
) -> dict[str, Any]:
    import torch

    device = weights.device
    policy_target = np.full(4, 0.5, dtype=np.float32) if hidden_target else target
    env = SimpleSwarmEnv(
        mission,
        seed=seed,
        horizon=horizon,
        communication_values=_communication_values_from_target(target),
    )
    obs = env.reset()
    logps: list[Any] = []
    entropies: list[Any] = []
    env_rewards: list[float] = []
    fragment_l2s: list[float] = []
    fragment_matches: list[float] = []
    fragment_constraint_violations: list[float] = []
    fragment_dynamics_risks: list[float] = []
    done = False
    while not done:
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device)
        target_tensor = torch.as_tensor(policy_target, dtype=torch.float32, device=device)
        mean = torch.tanh(_augment(obs_tensor, target_tensor) @ weights)
        if train:
            dist = torch.distributions.Normal(mean, std)
            raw = dist.sample()
            actions_tensor = torch.clamp(raw, -1.0, 1.0)
            logps.append(dist.log_prob(raw).sum(dim=1).mean())
            entropies.append(dist.entropy().sum(dim=1).mean())
        else:
            actions_tensor = mean
        obs, reward, done, info = env.step(actions_tensor.detach().cpu().numpy())
        fragment_l2 = _descriptor_l2_from_metrics(info, target)
        env_rewards.append(float(reward))
        fragment_l2s.append(float(fragment_l2))
        fragment_matches.append(float(1.0 - min(1.0, fragment_l2 / 2.0)))
        fragment_constraint_violations.append(float(info.get("constraint_violation", 0.0)))
        fragment_dynamics_risks.append(float(info.get("dynamics_risk_score", 0.0)))
    metrics = env.metrics()
    descriptor = extract_descriptor(metrics)
    target_descriptor = Descriptor(names=descriptor.names, values=tuple(float(x) for x in target))
    distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(descriptor.values, target_descriptor.values)))
    return {
        "metrics": metrics,
        "descriptor": descriptor,
        "target_descriptor": target_descriptor,
        "descriptor_l2": float(distance),
        "logps": logps,
        "entropies": entropies,
        "env_rewards": env_rewards,
        "fragment_l2s": fragment_l2s,
        "fragment_matches": fragment_matches,
        "fragment_constraint_violations": fragment_constraint_violations,
        "fragment_dynamics_risks": fragment_dynamics_risks,
    }


def _cell_coords(values: tuple[float, ...], bins: int) -> tuple[int, ...]:
    return tuple(int(max(0, min(bins - 1, value * bins))) for value in values)


def _landing_stats(rows: list[dict[str, Any]], bins: int) -> dict[str, float]:
    same = 0
    adjacent = 0
    distances = []
    target_values: list[list[float]] = []
    realized_values: list[list[float]] = []
    for row in rows:
        target = tuple(float(x) for x in row["target_descriptor"].values)
        realized = tuple(float(x) for x in row["descriptor"].values)
        target_cell = _cell_coords(target, bins)
        realized_cell = _cell_coords(realized, bins)
        cell_l1 = sum(abs(a - b) for a, b in zip(target_cell, realized_cell))
        same += int(cell_l1 == 0)
        adjacent += int(cell_l1 <= 1)
        distances.append(float(row["descriptor_l2"]))
        target_values.append(list(target))
        realized_values.append(list(realized))
    target_arr = np.asarray(target_values, dtype=float)
    realized_arr = np.asarray(realized_values, dtype=float)
    corrs = []
    for dim in range(target_arr.shape[1] if target_arr.size else 0):
        if np.std(target_arr[:, dim]) < 1e-12 or np.std(realized_arr[:, dim]) < 1e-12:
            corrs.append(0.0)
        else:
            corrs.append(float(np.corrcoef(target_arr[:, dim], realized_arr[:, dim])[0, 1]))
    return {
        "same_cell_hit_rate": same / max(1, len(rows)),
        "adjacent_cell_hit_rate": adjacent / max(1, len(rows)),
        "descriptor_l2_mean": float(np.mean(distances)) if distances else 0.0,
        "descriptor_l2_median": float(np.median(distances)) if distances else 0.0,
        "target_realized_corr_mean": float(np.mean(corrs)) if corrs else 0.0,
        "target_realized_corr_min": float(np.min(corrs)) if corrs else 0.0,
    }


def _jsonable_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "target_descriptor": row["target_descriptor"].to_dict(),
        "descriptor": row["descriptor"].to_dict(),
        "descriptor_l2": row["descriptor_l2"],
        "metrics": row["metrics"],
    }


def _discounted_returns(rewards: list[float], gamma: float) -> np.ndarray:
    returns = np.zeros(len(rewards), dtype=np.float32)
    running = 0.0
    for idx in range(len(rewards) - 1, -1, -1):
        running = float(rewards[idx]) + gamma * running
        returns[idx] = running
    if len(returns) > 1:
        std = float(np.std(returns))
        if std > 1e-8:
            returns = (returns - float(np.mean(returns))) / std
    return returns


def main() -> int:
    args = build_argparser().parse_args()
    import torch

    root = project_root()
    run_name = args.run_name or f"patch164_b1_descriptor_conditioned_actor_s{args.seed}"
    output_dir = root / "results" / "b1_descriptor_conditioned_actor_smoke" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    mission = MissionSpec.from_dict(load_structured_config(root / args.mission))
    support = _load_support_descriptors(args.support_glob, root) if args.target_mode == "support" else np.empty((0, 4), dtype=np.float32)
    obs_dim = SimpleSwarmEnv.obs_dim + 4 + 1
    weights = torch.randn(obs_dim, SimpleSwarmEnv.action_dim, device=device, dtype=torch.float32) * 0.07
    weights.requires_grad_(True)
    optimizer = torch.optim.Adam([weights], lr=float(args.learning_rate))
    baseline = 0.0
    training_curve = []

    for episode in range(1, args.train_episodes + 1):
        target = _target_descriptor(rng, support=support, support_noise=args.support_noise)
        rollout = _policy_rollout(
            mission=mission,
            weights=weights,
            target=target,
            seed=args.seed * 1000 + episode,
            horizon=args.horizon,
            std=args.action_std,
            train=True,
        )
        descriptor_match = 1.0 - min(1.0, rollout["descriptor_l2"] / 2.0)
        metrics = rollout["metrics"]
        if args.reward_mode == "miqd_lite":
            step_rewards = [
                float(args.task_reward_weight) * float(env_reward)
                + float(args.fragment_weight) * float(fragment_match)
                - 0.20 * float(constraint_violation)
                - 0.05 * float(dynamics_risk)
                for env_reward, fragment_match, constraint_violation, dynamics_risk in zip(
                    rollout["env_rewards"],
                    rollout["fragment_matches"],
                    rollout["fragment_constraint_violations"],
                    rollout["fragment_dynamics_risks"],
                )
            ]
            if step_rewards:
                step_rewards[-1] += float(args.terminal_weight) * descriptor_match
            score = float(np.mean(step_rewards) if step_rewards else descriptor_match)
            returns = _discounted_returns(step_rewards, float(args.discount))
            return_tensor = torch.as_tensor(returns, dtype=torch.float32, device=device)
            logp_tensor = torch.stack(rollout["logps"]) if rollout["logps"] else torch.zeros((0,), device=device)
            if len(logp_tensor) != len(return_tensor):
                horizon = min(len(logp_tensor), len(return_tensor))
                logp_tensor = logp_tensor[:horizon]
                return_tensor = return_tensor[:horizon]
            policy_loss = -(logp_tensor * return_tensor).mean() if len(logp_tensor) else torch.zeros((), device=device)
            mean_fragment_l2 = float(np.mean(rollout["fragment_l2s"])) if rollout["fragment_l2s"] else float(rollout["descriptor_l2"])
        else:
            score = (
                0.55 * float(metrics.get("success_rate", 0.0))
                + 0.25 * float(metrics.get("coverage_rate", 0.0))
                + float(args.descriptor_weight) * descriptor_match
                - 0.25 * float(metrics.get("constraint_violation", 0.0))
            )
            baseline = 0.92 * baseline + 0.08 * score if episode > 1 else score
            advantage = float(score - baseline)
            logp = torch.stack(rollout["logps"]).mean() if rollout["logps"] else torch.zeros((), device=device)
            policy_loss = -(logp * advantage)
            mean_fragment_l2 = float(np.mean(rollout["fragment_l2s"])) if rollout["fragment_l2s"] else float(rollout["descriptor_l2"])
        entropy = torch.stack(rollout["entropies"]).mean() if rollout["entropies"] else torch.zeros((), device=device)
        if args.reward_mode == "miqd_lite":
            baseline = 0.92 * baseline + 0.08 * score if episode > 1 else score
        loss = policy_loss - float(args.entropy_coef) * entropy
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([weights], 1.0)
        optimizer.step()
        if episode == 1 or episode % max(1, args.train_episodes // 6) == 0 or episode == args.train_episodes:
            training_curve.append(
                {
                    "episode": episode,
                    "score": float(score),
                    "baseline": float(baseline),
                    "descriptor_l2": float(rollout["descriptor_l2"]),
                    "fragment_l2_mean": float(mean_fragment_l2),
                    "success_rate": float(metrics.get("success_rate", 0.0)),
                    "communication_load": float(metrics.get("communication_load", 0.0)),
                    "path_aggressiveness": float(metrics.get("path_aggressiveness", 0.0)),
                    "loss": float(loss.detach().cpu().item()),
                }
            )

    targets = [_target_descriptor(rng, support=support, support_noise=args.support_noise) for _ in range(args.eval_targets)]
    conditioned_rows = [
        _policy_rollout(
            mission=mission,
            weights=weights,
            target=target,
            seed=args.seed * 3000 + idx,
            horizon=args.horizon,
            std=args.action_std,
            train=False,
            hidden_target=False,
        )
        for idx, target in enumerate(targets)
    ]
    hidden_rows = [
        _policy_rollout(
            mission=mission,
            weights=weights,
            target=target,
            seed=args.seed * 3000 + idx,
            horizon=args.horizon,
            std=args.action_std,
            train=False,
            hidden_target=True,
        )
        for idx, target in enumerate(targets)
    ]
    conditioned_stats = _landing_stats(conditioned_rows, args.bins)
    hidden_stats = _landing_stats(hidden_rows, args.bins)
    archive = QDArchive(bins=args.bins)
    for idx, row in enumerate(conditioned_rows):
        archive.update(
            descriptor=row["descriptor"],
            quality=1.0 - min(1.0, row["descriptor_l2"] / 2.0),
            record={
                "candidate_id": f"b1_eval_{idx:04d}",
                "constraint_report": {"feasible": True, "constraint_violation": row["metrics"].get("constraint_violation", 0.0)},
            },
        )

    legacy_pass_conditions = {
        "conditioned_l2_better_than_hidden": conditioned_stats["descriptor_l2_mean"] < hidden_stats["descriptor_l2_mean"],
        "conditioned_adjacent_not_worse": conditioned_stats["adjacent_cell_hit_rate"] >= hidden_stats["adjacent_cell_hit_rate"],
        "target_correlation_nonnegative": conditioned_stats["target_realized_corr_mean"] >= 0.0,
        "archive_nonempty": bool(archive.cells),
    }
    l2_improvement = hidden_stats["descriptor_l2_mean"] - conditioned_stats["descriptor_l2_mean"]
    pass_conditions = {
        "conditioned_l2_materially_better": l2_improvement >= max(0.05, 0.05 * hidden_stats["descriptor_l2_mean"]),
        "conditioned_adjacent_positive": conditioned_stats["adjacent_cell_hit_rate"] > 0.0,
        "conditioned_correlation_better_than_hidden": conditioned_stats["target_realized_corr_mean"]
        > hidden_stats["target_realized_corr_mean"],
        "target_correlation_nonnegative": conditioned_stats["target_realized_corr_mean"] >= 0.0,
        "archive_nonempty": bool(archive.cells),
    }
    summary = {
        "schema": "md_qd_swarm_b1_descriptor_conditioned_actor_smoke_v1",
        "run_name": run_name,
        "run_dir": str(output_dir),
        "method_stage": "Phase1_B1_descriptor_conditioned_shared_actor_smoke",
        "mission": str(root / args.mission),
        "train_episodes": args.train_episodes,
        "eval_targets": args.eval_targets,
        "reward_mode": args.reward_mode,
        "fragment_weight": float(args.fragment_weight),
        "terminal_weight": float(args.terminal_weight),
        "task_reward_weight": float(args.task_reward_weight),
        "discount": float(args.discount),
        "entropy_coef": float(args.entropy_coef),
        "target_mode": args.target_mode,
        "support_glob": args.support_glob,
        "support_count": int(support.shape[0]) if support.size else 0,
        "support_noise": float(args.support_noise),
        "device": str(device),
        "training_curve": training_curve,
        "conditioned_stats": conditioned_stats,
        "hidden_target_stats": hidden_stats,
        "legacy_pass_conditions": legacy_pass_conditions,
        "pass_conditions": pass_conditions,
        "passed": all(pass_conditions.values()),
        "archive": archive.to_dict(),
        "limitation": "B1 smoke only. This is a shared actor with descriptor target input, not B1R role-conditioned decentralized execution.",
    }
    write_json(output_dir / "run_summary.json", summary)
    write_json(output_dir / "conditioned_rows.json", [_jsonable_row(row) for row in conditioned_rows])
    write_json(output_dir / "hidden_target_rows.json", [_jsonable_row(row) for row in hidden_rows])
    write_json(output_dir / "checkpoint.json", {"weights": weights.detach().cpu().numpy().tolist(), "obs_dim": obs_dim})
    print(summary)
    return 0 if summary["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
