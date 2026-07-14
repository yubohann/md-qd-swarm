"""Random-search baseline."""

from __future__ import annotations

from random import Random

from mdqd.candidate import Candidate
from mdqd.search_space import SearchSpace


def initial_population(space: SearchSpace, *, population_size: int, rng: Random) -> list[Candidate]:
    return [
        Candidate.build(
            values=space.defaults() if idx == 0 else space.sample(rng),
            generation=0,
            source="baseline" if idx == 0 else "random",
            index=idx,
        )
        for idx in range(population_size)
    ]

