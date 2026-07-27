"""Multi-seed, mechanically scored learnability probe for the neural route selector."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch

from md_qd_swarm.contracts import EpisodeSpec, MethodSpec, ScenarioSpec
from md_qd_swarm.experiment_runtime import write_json_atomic
from md_qd_swarm.method.neural_selector import ReceiptGroundedNeuralSelector
from md_qd_swarm.method.policy_contract import (
    bind_rb_sf_sac_policy_abi,
    default_rb_sf_sac_config,
)
from md_qd_swarm.method.qdr import PublicContext, RouteCandidate
from md_qd_swarm.runtime.receipts import (
    LIFECYCLE,
    ReceiptBuilder,
    authorize_action,
    project_outcome,
)


def _specs(*, replay_capacity: int, batch_size: int) -> tuple[EpisodeSpec, MethodSpec]:
    scenario = ScenarioSpec(
        "rl-competence-fixture",
        "layout",
        "overlay",
        "a" * 64,
        11,
        16,
        "dispersed",
        "medium",
        "balanced-3d",
        0,
        0.0,
        0.0,
    )
    episode = EpisodeSpec.from_scenario(
        scenario,
        fleet_size=2,
        agent_start_pose_ids=("start-0", "start-1"),
        recognition_range_m=10.0,
        camera_pitch_deg=15.0,
        time_budget_s=300.0,
        communication="delayed",
    )
    method = bind_rb_sf_sac_policy_abi(
        MethodSpec(episode.public_hash, "rb-sf-sac", "Q1R1"),
        replay_capacity=replay_capacity,
        batch_size=batch_size,
    )
    return episode, method


def _candidate(index: int) -> RouteCandidate:
    return RouteCandidate(
        candidate_id=f"route-{index}",
        expected_cost_s=20.0,
        descriptor=((0.15, 0.2, 0.2), (0.65, 0.8, 0.3), (0.4, 0.4, 0.85))[index],
        agent_route_pose_ids=(
            (f"route-{index}-a0", f"route-{index}-a1"),
            (f"route-{index}-b0", f"route-{index}-b1"),
        ),
        agent_route_headings_deg=((0.0, 45.0), (180.0, 135.0)),
        agent_region_subtask_ids=(f"region-{index}-a", f"region-{index}-b"),
        agent_communication_pose_ids=(
            (f"route-{index}-a1",),
            (f"route-{index}-b1",),
        ),
    )


def _outcome(episode, method, proposal, incremental_confirmations: int):
    token = authorize_action(episode, method, proposal)
    builder = ReceiptBuilder(token, test_only_allow_direct_ids=True)
    for stage in LIFECYCLE:
        builder.advance(stage)
    target_ids = {f"synthetic-anonymous-{index}" for index in range(incremental_confirmations)}
    receipt = builder.observe(target_ids, target_ids, 10.0).build()
    return project_outcome(
        proposal,
        token,
        receipt,
        admissible_inside_ids=frozenset(target_ids),
        detector_track_count=incremental_confirmations,
        detector_confirmed_track_count=incremental_confirmations,
        detector_new_confirmed_track_count=incremental_confirmations,
        detector_evidence_sha256="d" * 64,
    )


def _normalized_entropy(probabilities: tuple[float, ...]) -> float:
    return -sum(value * math.log(max(value, 1.0e-12)) for value in probabilities) / math.log(
        len(probabilities)
    )


def evaluate(*, seeds: tuple[int, ...], updates: int) -> dict:
    if not seeds or updates < 1:
        raise ValueError("the competence probe requires seeds and positive updates")
    replay_capacity = 512
    batch_size = 16
    episode, method = _specs(
        replay_capacity=replay_capacity,
        batch_size=batch_size,
    )
    candidates = tuple(_candidate(index) for index in range(3))
    context = PublicContext.from_episode(episode.public_spec, 250.0, 0.6, 0.8)
    rows = []
    for seed in seeds:
        selector = ReceiptGroundedNeuralSelector(
            episode.public_spec,
            method,
            config=default_rb_sf_sac_config(),
            seed=seed,
            replay_capacity=replay_capacity,
            batch_size=batch_size,
        )
        before = selector.action_probabilities(context, candidates)
        for _ in range(updates):
            proposal = selector.propose(context, candidates, training=True)
            selected = next(
                index
                for index, candidate in enumerate(candidates)
                if proposal.agent_route_pose_ids == candidate.agent_route_pose_ids
            )
            incremental = (0, 4, 1)[selected]
            selector.update_from_outcome(
                proposal,
                _outcome(episode, method, proposal, incremental),
            )
        after = selector.action_probabilities(context, candidates)
        rows.append(
            {
                "seed": seed,
                "before": before,
                "after": after,
                "before_normalized_entropy": _normalized_entropy(before),
                "after_normalized_entropy": _normalized_entropy(after),
                "selected_best_route": max(range(3), key=after.__getitem__) == 1,
                "best_route_probability_gain": after[1] - before[1],
                "realized_archive_occupancy": selector.realized_archive_occupancy,
            }
        )
    best_probabilities = [row["after"][1] for row in rows]
    gains = [row["best_route_probability_gain"] for row in rows]
    passed = bool(
        all(row["selected_best_route"] for row in rows)
        and min(best_probabilities) >= 0.70
        and min(gains) >= 0.25
        and max(row["after_normalized_entropy"] for row in rows) <= 0.80
    )
    return {
        "schema": "md-qd-swarm.rl-search-competence-probe.v1",
        "formal": False,
        "scope": "synthetic-candidate-selection-learnability-only",
        "episode_public_hash": episode.public_hash,
        "method": asdict(method),
        "seeds": seeds,
        "updates_per_seed": updates,
        "criteria": {
            "all_seeds_select_known_best_route": True,
            "minimum_best_route_probability": 0.70,
            "minimum_best_route_probability_gain": 0.25,
            "maximum_normalized_entropy": 0.80,
        },
        "rows": rows,
        "passed": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="11,19,29")
    parser.add_argument("--updates", type=int, default=180)
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=1,
        help="CPU worker threads; keep this bounded while Isaac is running",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="optional JSON evidence path; an existing file is never overwritten",
    )
    args = parser.parse_args()
    if args.torch_threads < 1:
        parser.error("--torch-threads must be positive")
    seeds = tuple(int(value) for value in args.seeds.split(",") if value.strip())
    torch.set_num_threads(args.torch_threads)
    result = evaluate(seeds=seeds, updates=args.updates)
    result["torch_threads"] = args.torch_threads
    if args.output is not None:
        output = args.output.resolve()
        if output.exists():
            parser.error(f"refusing to overwrite existing evidence: {output}")
        write_json_atomic(output, result)
    print(json.dumps(result, sort_keys=True))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
