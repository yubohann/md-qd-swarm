"""Run a minimal RL-in-QD plumbing smoke.

This is the DCDRG-HFAR Phase-0 gate. It proves that a QD candidate can configure
an inner learner, produce a checkpoint, be replayed as a policy, and update a
QD archive. It is intentionally small and should not be reported as algorithmic
superiority.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from random import Random
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms.md_qd_swarm import initial_population
from envs.mission_spec import MissionSpec
from envs.public_adapters.simple_swarm_env import rollout_policy
from mdqd.archive import QDArchive
from mdqd.descriptors import extract_descriptor
from mdqd.io import append_jsonl, load_experiment_config, load_structured_config, read_json, write_json
from mdqd.metrics import compute_quality, constraint_report, objective_vector
from mdqd.search_space import SearchSpace
from rl.learners.torch_mappo_learner import TorchMAPPOLearner


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/algorithms/md_qd_swarm.yaml")
    parser.add_argument("--mission", default="configs/missions/rescue_search_3d.yaml")
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=60)
    parser.add_argument("--seed", type=int, default=164)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--eval-seed-offset", type=int, default=9000)
    parser.add_argument("--run-name", default=None)
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _augment(obs: np.ndarray) -> np.ndarray:
    return np.concatenate([obs, np.ones((obs.shape[0], 1), dtype=float)], axis=1)


def _policy_from_checkpoint(checkpoint: dict[str, Any]) -> Callable[[np.ndarray], np.ndarray]:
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


def _communication_values(values: dict[str, Any]) -> dict[str, Any]:
    return {
        key: values[key]
        for key in ("communication_radius", "neighbor_top_k", "dropout_rate", "message_delay")
        if key in values
    }


def _learner_gene_presence(candidate_values: dict[str, Any], checkpoint: dict[str, Any]) -> dict[str, bool]:
    communication_values = checkpoint.get("communication_values", {})
    return {
        "fine_tune_lr": "fine_tune_lr" in candidate_values and checkpoint.get("fine_tune_lr_gene") is not None,
        "entropy_weight": "entropy_weight" in candidate_values and "entropy_weight" in checkpoint,
        "policy_head_type": "policy_head_type" in candidate_values and "policy_head_type" in checkpoint.get("candidate_values", {}),
        "communication_values": bool(communication_values),
    }


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    run_name = args.run_name or f"patch164_rl_in_qd_plumbing_s{args.seed}"
    output_dir = root / "results" / "rl_in_qd_plumbing_smoke" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    config = load_experiment_config(root / args.config)
    space = SearchSpace.from_config(config)
    archive = QDArchive(bins=int(config.get("archive", {}).get("bins", 6)))
    mission_path = root / args.mission
    mission = MissionSpec.from_dict(load_structured_config(mission_path))
    rng = Random(args.seed)
    candidates = initial_population(space, population_size=max(1, args.budget), rng=rng)[: args.budget]
    learner = TorchMAPPOLearner()

    records: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    gene_presence_counts = {"fine_tune_lr": 0, "entropy_weight": 0, "policy_head_type": 0, "communication_values": 0}

    for idx, candidate in enumerate(candidates):
        learner_dir = output_dir / "learners" / candidate.candidate_id
        learner_config = {
            "mission_path": str(mission_path),
            "episodes": int(args.episodes),
            "horizon": int(args.horizon),
            "seed": int(args.seed * 100 + idx),
            "device": args.device,
            "candidate_values": dict(candidate.values),
            "fine_tune_lr": candidate.values.get("fine_tune_lr"),
            "entropy_weight": candidate.values.get("entropy_weight"),
            "communication_radius": candidate.values.get("communication_radius"),
            "neighbor_top_k": candidate.values.get("neighbor_top_k"),
            "dropout_rate": candidate.values.get("dropout_rate"),
            "message_delay": candidate.values.get("message_delay"),
            "centralized_critic": True,
            "return_normalization": True,
            "value_clip": 3.0,
            "critic_lr_scale": 0.35,
            "select_best_checkpoint": True,
            "eval_interval": max(1, int(args.episodes)),
            "output_dir": str(learner_dir),
        }
        try:
            result = learner.train(learner_config)
            if result.checkpoint_path is None:
                raise RuntimeError("learner did not emit a checkpoint")
            checkpoint = read_json(result.checkpoint_path)
            presence = _learner_gene_presence(candidate.values, checkpoint)
            for key, present in presence.items():
                gene_presence_counts[key] += int(bool(present))
            policy = _policy_from_checkpoint(checkpoint)
            rollout = rollout_policy(
                mission,
                policy,
                seed=int(args.seed + args.eval_seed_offset + idx),
                horizon=int(args.horizon),
                communication_values=_communication_values(candidate.values),
            )
            metrics = rollout.metrics
            descriptor = extract_descriptor(metrics)
            quality = compute_quality(metrics)
            constraint = constraint_report(metrics, max_violation=float(config.get("constraints", {}).get("max_violation", 0.18)))
            record = {
                "schema": "md_qd_swarm_rl_in_qd_plumbing_record_v1",
                "candidate_id": candidate.candidate_id,
                "generation": candidate.generation,
                "source": candidate.source,
                "values": candidate.values,
                "learner_checkpoint_path": result.checkpoint_path,
                "learner_metadata": result.metadata,
                "gene_presence": presence,
                "metrics": metrics,
                "quality": quality,
                "descriptor": descriptor.to_dict(),
                "objective_vector": objective_vector(metrics),
                "constraint_report": constraint,
            }
            record["archive_updated"] = archive.update(descriptor=descriptor, quality=quality, record=record)
            append_jsonl(output_dir / "evaluations.jsonl", record)
            records.append(record)
        except Exception as exc:  # noqa: BLE001 - smoke report should preserve failures.
            failure = {"candidate_id": candidate.candidate_id, "error": repr(exc), "values": candidate.values}
            failed.append(failure)
            append_jsonl(output_dir / "failures.jsonl", failure)

    pass_conditions = {
        "all_candidates_trained": len(records) == len(candidates),
        "no_failures": not failed,
        "archive_nonempty": bool(archive.cells),
        "learner_gene_wired": gene_presence_counts["fine_tune_lr"] >= 1
        and gene_presence_counts["entropy_weight"] >= 1
        and gene_presence_counts["communication_values"] >= 1,
        "checkpoint_paths_exist": all(Path(str(record["learner_checkpoint_path"])).exists() for record in records),
    }
    summary = {
        "schema": "md_qd_swarm_rl_in_qd_plumbing_summary_v1",
        "run_name": run_name,
        "run_dir": str(output_dir),
        "method_stage": "Phase0_RL_in_QD_plumbing_smoke",
        "budget": len(candidates),
        "trained_records": len(records),
        "failures": failed,
        "pass_conditions": pass_conditions,
        "passed": all(pass_conditions.values()),
        "archive": archive.to_dict(),
        "gene_presence_counts": gene_presence_counts,
        "best": archive.best(5),
        "limitation": "Plumbing smoke only: verifies QD gene to learner to checkpoint to rollout to archive. Not a B1/B1R method win.",
    }
    write_json(output_dir / "run_summary.json", summary)
    write_json(output_dir / "archive.json", archive.to_dict())
    print(summary)
    return 0 if summary["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
