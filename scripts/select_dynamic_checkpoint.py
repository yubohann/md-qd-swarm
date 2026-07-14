"""Select an eval-time checkpoint with an offline dynamic proxy.

This script turns Patch29's dynamic-sim gap into a selection signal. It consumes
the `checkpoint_candidates.json` manifest produced by `run_inner_rl_train
--save-eval-checkpoints`, evaluates each candidate with an acceleration-limited
rigid-body proxy, writes a ranked report, and emits a selected checkpoint for the
IsaacSim dynamic replay tier.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import numpy as np

from envs.mission_spec import MissionSpec
from envs.public_adapters.dynamic_swarm_proxy import evaluate_dynamic_proxy
from mdqd.io import load_structured_config, read_json, write_json


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--mission", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=3101)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=180)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--max-acc-scale", type=float, default=2.25)
    parser.add_argument("--drag", type=float, default=0.16)
    parser.add_argument("--altitude", type=float, default=2.0)
    parser.add_argument("--obstacle-avoidance-gain", type=float, default=0.0)
    parser.add_argument("--obstacle-avoidance-margin", type=float, default=0.12)
    parser.add_argument("--collision-weight", type=float, default=0.018)
    parser.add_argument("--constraint-weight", type=float, default=2.0)
    parser.add_argument("--aggressiveness-weight", type=float, default=0.35)
    parser.add_argument("--min-success", type=float, default=0.0)
    parser.add_argument("--max-candidates", type=int, default=0, help="0 evaluates every manifest entry.")
    return parser


def _augment(obs: np.ndarray) -> np.ndarray:
    return np.concatenate([obs, np.ones((obs.shape[0], 1), dtype=float)], axis=1)


def _policy_from_checkpoint(checkpoint: dict) -> Callable[[np.ndarray], np.ndarray]:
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

    return policy


def _score(metrics: dict[str, float], args: argparse.Namespace) -> float:
    success = float(metrics.get("success_rate", 0.0))
    coverage = float(metrics.get("coverage_rate", 0.0))
    generalization = float(metrics.get("generalization_score", 0.0))
    collision_events = float(metrics.get("collision_events", 0.0))
    constraint = float(metrics.get("constraint_violation", 0.0))
    aggressiveness = float(metrics.get("path_aggressiveness", 0.0))
    if success + 1e-9 < float(args.min_success):
        return -1e6 + success + coverage
    return (
        5.0 * success
        + 2.0 * coverage
        + generalization
        - float(args.collision_weight) * collision_events
        - float(args.constraint_weight) * constraint
        - float(args.aggressiveness_weight) * aggressiveness
    )


def _aggregate_metrics(metrics_list: list[dict[str, float]]) -> dict[str, float]:
    keys = sorted({key for metrics in metrics_list for key in metrics})
    aggregate: dict[str, float] = {}
    for key in keys:
        values = [float(metrics.get(key, 0.0)) for metrics in metrics_list]
        aggregate[key] = float(np.mean(values)) if values else 0.0
    collisions = [float(metrics.get("collision_events", 0.0)) for metrics in metrics_list]
    aggregate["max_collision_events"] = float(max(collisions)) if collisions else 0.0
    aggregate["total_collision_events"] = float(sum(collisions))
    return aggregate


def main() -> int:
    args = build_argparser().parse_args()
    manifest_path = Path(args.manifest)
    mission_path = Path(args.mission)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_json(manifest_path)
    mission = MissionSpec.from_dict(load_structured_config(mission_path))
    entries = list(manifest.get("entries", []))
    if args.max_candidates and args.max_candidates > 0:
        entries = entries[-int(args.max_candidates) :]
    if not entries:
        raise ValueError(f"No checkpoint entries found in {manifest_path}")
    eval_seeds = [int(seed) for seed in (args.seeds if args.seeds else [args.seed])]

    ranked: list[dict[str, object]] = []
    for entry in entries:
        checkpoint_path = Path(str(entry["checkpoint_path"]))
        checkpoint = read_json(checkpoint_path)
        per_seed: list[dict[str, object]] = []
        scores: list[float] = []
        metrics_list: list[dict[str, float]] = []
        for eval_seed in eval_seeds:
            result = evaluate_dynamic_proxy(
                mission,
                _policy_from_checkpoint(checkpoint),
                seed=eval_seed,
                horizon=int(args.horizon),
                dt=float(args.dt),
                max_acc_scale=float(args.max_acc_scale),
                drag=float(args.drag),
                altitude=float(args.altitude),
                obstacle_avoidance_gain=float(args.obstacle_avoidance_gain),
                obstacle_avoidance_margin=float(args.obstacle_avoidance_margin),
            )
            seed_score = _score(result.metrics, args)
            scores.append(float(seed_score))
            metrics_list.append(result.metrics)
            per_seed.append(
                {
                    "seed": eval_seed,
                    "dynamic_metrics": result.metrics,
                    "dynamic_steps": result.steps,
                    "selection_score": float(seed_score),
                }
            )
        aggregate_metrics = _aggregate_metrics(metrics_list)
        selection_score = float(np.mean(scores)) if scores else float("-inf")
        if len(eval_seeds) > 1:
            selection_score -= float(args.collision_weight) * float(aggregate_metrics.get("max_collision_events", 0.0))
        ranked.append(
            {
                "episode": entry.get("episode"),
                "checkpoint_path": str(checkpoint_path),
                "source_eval": entry.get("source_eval", {}),
                "dynamic_metrics": aggregate_metrics,
                "per_seed": per_seed,
                "selection_score": float(selection_score),
            }
        )
    ranked.sort(key=lambda item: float(item["selection_score"]), reverse=True)
    best = ranked[0]
    selected_checkpoint = read_json(str(best["checkpoint_path"]))
    selected_checkpoint["selection_role"] = "dynamic_proxy_selected"
    selected_checkpoint["dynamic_selection"] = {
        "selector_schema": "md_qd_swarm_dynamic_checkpoint_selection_v1",
        "manifest": str(manifest_path),
        "mission": str(mission_path),
        "seed": int(args.seed),
        "seeds": eval_seeds,
        "horizon": int(args.horizon),
        "dt": float(args.dt),
        "controller": {
            "max_acc_scale": float(args.max_acc_scale),
            "drag": float(args.drag),
            "altitude": float(args.altitude),
        },
        "safety_filter": {
            "obstacle_avoidance_gain": float(args.obstacle_avoidance_gain),
            "obstacle_avoidance_margin": float(args.obstacle_avoidance_margin),
        },
        "score": float(best["selection_score"]),
        "metrics": best["dynamic_metrics"],
        "source_checkpoint": str(best["checkpoint_path"]),
        "limitation": "Offline acceleration-limited proxy selection; final selected checkpoint still requires IsaacSim dynamic replay.",
    }
    selected_path = output_dir / "dynamic_selected_checkpoint.json"
    write_json(selected_path, selected_checkpoint)
    report = {
        "schema": "md_qd_swarm_dynamic_checkpoint_selection_v1",
        "manifest": str(manifest_path),
        "mission": str(mission_path),
        "seed": int(args.seed),
        "seeds": eval_seeds,
        "horizon": int(args.horizon),
        "dt": float(args.dt),
        "controller": {
            "max_acc_scale": float(args.max_acc_scale),
            "drag": float(args.drag),
            "altitude": float(args.altitude),
        },
        "safety_filter": {
            "obstacle_avoidance_gain": float(args.obstacle_avoidance_gain),
            "obstacle_avoidance_margin": float(args.obstacle_avoidance_margin),
        },
        "selection_weights": {
            "collision_weight": float(args.collision_weight),
            "constraint_weight": float(args.constraint_weight),
            "aggressiveness_weight": float(args.aggressiveness_weight),
            "min_success": float(args.min_success),
        },
        "candidate_count": len(ranked),
        "selected_checkpoint": str(selected_path),
        "selected_source_checkpoint": str(best["checkpoint_path"]),
        "selected_episode": best.get("episode"),
        "selected_score": float(best["selection_score"]),
        "selected_metrics": best["dynamic_metrics"],
        "ranked": ranked,
        "limitation": "This is a low-cost dynamics-aware checkpoint selector, not a rotor-level IsaacLab controller.",
    }
    write_json(output_dir / "dynamic_checkpoint_selection.json", report)
    print({"selected_checkpoint": str(selected_path), "selected_metrics": best["dynamic_metrics"], "score": best["selection_score"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
