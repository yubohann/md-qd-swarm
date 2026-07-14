"""NSGA-II baseline for MD-QD-Swarm smoke comparisons."""

from __future__ import annotations

from random import Random

from baselines.common import select_nsga2_survivors
from mdqd.candidate import Candidate
from mdqd.search_space import SearchSpace


def make_offspring(records: list[dict], space: SearchSpace, *, generation: int, count: int, rng: Random) -> list[Candidate]:
    parents = select_nsga2_survivors(records, max(2, min(len(records), count * 2)))
    children: list[Candidate] = []
    for idx in range(count):
        parent_a = rng.choice(parents)
        parent_b = rng.choice(parents)
        values = space.crossover(parent_a["values"], parent_b["values"], rng)
        values = space.mutate(values, rng, probability=0.20, scale=0.10)
        children.append(
            Candidate.build(
                values=values,
                generation=generation,
                source="nsga2_offspring",
                index=idx,
                parent_ids=(parent_a["candidate_id"], parent_b["candidate_id"]),
            )
        )
    return children

