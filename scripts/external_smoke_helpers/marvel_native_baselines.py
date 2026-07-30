"""Run four transparent diagnostic selectors inside the upstream MARVEL simulator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _angular_distance(left: float, right: float) -> float:
    return abs((left - right + 180.0) % 360.0 - 180.0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--agents", type=int, default=2)
    parser.add_argument("--episode", type=int, default=0)
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    checkout = args.checkout.resolve()
    sys.path.insert(0, str(project_root / "src"))
    sys.path.insert(0, str(checkout))

    import numpy as np
    import torch
    from test_parameter import EMBEDDING_DIM, NODE_INPUT_DIM, NUM_ANGLES_BIN
    from utils.agent import Agent
    from utils.model import PolicyNet
    from utils.test_worker import TestWorker

    from aerocity_method.adapters.marvel import (
        MarvelCandidate,
        MarvelEpisodeMetrics,
        select_marvel_candidate,
    )

    original = Agent.select_next_waypoint
    strategies = ("random", "frontier", "greedy", "sweep")
    results = []

    for strategy_index, strategy in enumerate(strategies):
        calls: dict[int, int] = {}

        def select_next_waypoint(
            self, observation, greedy=False, *, _strategy=strategy, _calls=calls
        ):
            del greedy
            node_inputs, _, _, _, current_edge, _, _, _, _ = observation
            action_rows = []
            action_lookup = {}
            for waypoint_rank in range(current_edge.shape[1]):
                node_index = int(current_edge[0, waypoint_rank, 0].item())
                location = self.node_coords[node_index]
                distance = float(np.linalg.norm(location - self.location))
                utility = float(node_inputs[0, node_index, 2].item())
                for heading_rank, heading_index in enumerate(
                    self.neighbor_best_indices[waypoint_rank]
                ):
                    action_index = waypoint_rank * self.num_heading_candidates + heading_rank
                    heading_degrees = float(heading_index) * 360.0 / self.num_angles_bin
                    candidate = MarvelCandidate(
                        candidate_id=f"a{action_index}",
                        utility=utility,
                        distance=distance,
                        heading_change_degrees=_angular_distance(heading_degrees, self.heading),
                        valid=distance > 1e-9,
                    )
                    action_rows.append(candidate)
                    action_lookup[candidate.candidate_id] = (
                        location,
                        node_index,
                        action_index,
                        int(heading_index),
                    )
            if not any(row.valid for row in action_rows):
                action_rows = [
                    MarvelCandidate(
                        row.candidate_id,
                        row.utility,
                        row.distance,
                        row.heading_change_degrees,
                        valid=True,
                    )
                    for row in action_rows
                ]
            count = _calls.get(self.id, 0)
            _calls[self.id] = count + 1
            selected = select_marvel_candidate(
                _strategy,
                tuple(action_rows),
                seed=args.episode * 1_000_003 + self.id * 10_007 + count,
            )
            return action_lookup[selected.candidate_id]

        np.random.seed(17)
        torch.manual_seed(17)
        network = PolicyNet(NODE_INPUT_DIM, EMBEDDING_DIM, NUM_ANGLES_BIN).to("cpu")
        Agent.select_next_waypoint = select_next_waypoint
        try:
            worker = TestWorker(
                strategy_index,
                network,
                args.episode,
                args.agents,
                120,
                10,
                9,
                device="cpu",
                save_image=False,
                greedy=True,
            )
            with torch.no_grad():
                worker.run_episode()
        finally:
            Agent.select_next_waypoint = original
        metrics = MarvelEpisodeMetrics.from_upstream(worker.perf_metrics)
        results.append(
            {
                "baseline": strategy,
                "episode": args.episode,
                "agents": args.agents,
                "raw_metrics": worker.perf_metrics,
                "adapted_metrics": metrics.to_dict(),
            }
        )

    payload = {
        "schema_version": "marvel-native-baseline-smoke-v1",
        "status": "PASS",
        "strategies": list(strategies),
        "results": results,
        "claim_limit": (
            "One common-map diagnostic smoke. The transparent local rules are not claimed "
            "as canonical paper implementations or as a formal comparative experiment."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "strategies": list(strategies)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
