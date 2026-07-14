"""Causal-credit operator swarm skeleton."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random

from .search_space import SearchSpace


GENE_GROUPS: dict[str, set[str]] = {
    "mission": {
        "task_mix_rescue",
        "task_mix_formation",
        "target_density",
        "obstacle_density",
        "deadline_pressure",
        "formation_spacing_m",
        "target_speed_mps",
        "aggressiveness_factor",
        "formation_shape",
        "formation_horizon",
    },
    "topology": {"neighbor_top_k", "communication_radius", "dropout_rate", "message_delay"},
    "role": {"leader_ratio", "scout_ratio", "relay_ratio", "role_switch_threshold"},
    "reward": {"success_weight", "progress_weight", "coverage_weight", "formation_weight", "communication_penalty", "time_penalty"},
    "curriculum": {"agent_count_schedule", "obstacle_density_schedule", "map_size_schedule", "difficulty_schedule"},
    "policy": {"policy_head_type", "latent_condition_dim", "adapter_rank", "fine_tune_lr", "entropy_weight"},
}


@dataclass
class SearchOperator:
    operator_id: str
    target_group: str
    mutation_scale: float
    probability: float
    historical_credit: float = 0.0
    uses: int = 0

    def apply(self, values: dict[str, object], space: SearchSpace, rng: Random) -> dict[str, object]:
        names = GENE_GROUPS.get(self.target_group, set())
        return space.mutate_group(values, names, rng, probability=self.probability, scale=self.mutation_scale)

    def update_credit(self, delta_quality: float, evaluation_cost: float) -> None:
        reward = float(delta_quality) - 0.05 * float(evaluation_cost)
        self.uses += 1
        rate = 1.0 / self.uses
        self.historical_credit = (1.0 - rate) * self.historical_credit + rate * reward


class OperatorSwarm:
    def __init__(self, operators: list[SearchOperator]) -> None:
        if not operators:
            raise ValueError("OperatorSwarm requires at least one operator")
        self.operators = operators

    @classmethod
    def default(cls) -> "OperatorSwarm":
        operators = [
            SearchOperator("op_mission", "mission", 0.12, 0.45),
            SearchOperator("op_topology", "topology", 0.12, 0.45),
            SearchOperator("op_role", "role", 0.10, 0.45),
            SearchOperator("op_reward", "reward", 0.14, 0.40),
            SearchOperator("op_curriculum", "curriculum", 0.12, 0.40),
            SearchOperator("op_policy", "policy", 0.10, 0.35),
        ]
        return cls(operators)

    def choose(self, rng: Random) -> SearchOperator:
        min_credit = min(item.historical_credit for item in self.operators)
        weights = [(item.historical_credit - min_credit + 0.25) for item in self.operators]
        total = sum(weights)
        pick = rng.random() * total
        running = 0.0
        for operator, weight in zip(self.operators, weights):
            running += weight
            if running >= pick:
                return operator
        return self.operators[-1]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "md_qd_swarm_operator_swarm_v1",
            "operators": [
                {
                    "operator_id": item.operator_id,
                    "target_group": item.target_group,
                    "mutation_scale": item.mutation_scale,
                    "probability": item.probability,
                    "historical_credit": item.historical_credit,
                    "uses": item.uses,
                }
                for item in self.operators
            ],
        }
