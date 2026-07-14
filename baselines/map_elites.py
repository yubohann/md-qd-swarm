"""MAP-Elites style baseline helpers."""

from __future__ import annotations

from random import Random

from mdqd.candidate import Candidate
from mdqd.search_space import SearchSpace


def make_offspring(parent_records: list[dict], space: SearchSpace, *, generation: int, count: int, rng: Random) -> list[Candidate]:
    children: list[Candidate] = []
    for idx in range(count):
        parent = rng.choice(parent_records)
        values = space.mutate(parent["values"], rng, probability=0.25, scale=0.12)
        children.append(
            Candidate.build(
                values=values,
                generation=generation,
                source="map_elites_offspring",
                index=idx,
                parent_ids=(parent["candidate_id"],),
            )
        )
    return children

