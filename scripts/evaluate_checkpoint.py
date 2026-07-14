"""Replay a saved inner-RL checkpoint in the simple-swarm environment."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import numpy as np

from envs.mission_spec import MissionSpec
from envs.public_adapters.simple_swarm_env import rollout_policy
from mdqd.io import load_structured_config, read_json, write_json


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mission", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--horizon", type=int, default=120)
    return parser


def _augment(obs: np.ndarray) -> np.ndarray:
    return np.concatenate([obs, np.ones((obs.shape[0], 1), dtype=float)], axis=1)


def _policy_from_checkpoint(checkpoint: dict) -> tuple[str, Callable[[np.ndarray], np.ndarray]]:
    weights = np.asarray(checkpoint["weights"], dtype=float)
    alpha = max(0.05, min(1.0, float(checkpoint.get("policy_smoothing_alpha", 1.0))))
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

    return str(checkpoint.get("learner_name", checkpoint.get("schema", "unknown"))), policy


def main() -> int:
    args = build_argparser().parse_args()
    checkpoint = read_json(args.checkpoint)
    mission = MissionSpec.from_dict(load_structured_config(args.mission))
    schema = str(checkpoint.get("schema", ""))
    learner_name, policy = _policy_from_checkpoint(checkpoint)

    result = rollout_policy(mission, policy, seed=args.seed, horizon=args.horizon)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        output_dir / "checkpoint_eval.json",
        {
            "schema": "md_qd_swarm_checkpoint_eval_v1",
            "checkpoint_schema": schema,
            "learner_name": learner_name,
            "checkpoint_device": checkpoint.get("device"),
            "checkpoint_cuda_available": checkpoint.get("cuda_available"),
            "policy_smoothing_alpha": checkpoint.get("policy_smoothing_alpha", 1.0),
            "checkpoint": str(args.checkpoint),
            "mission": mission.to_dict(),
            "seed": args.seed,
            "horizon": args.horizon,
            "metrics": result.metrics,
            "steps": result.steps,
            "total_reward": result.total_reward,
        },
    )
    write_json(output_dir / "trajectory.json", {"trajectory": result.trajectory})
    print({"output_dir": str(output_dir), "metrics": result.metrics, "steps": result.steps})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
