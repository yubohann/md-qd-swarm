"""Surrogate-assisted RVEA-style baseline scaffold.

This smoke implementation uses reference-direction scalarization and proxy
evaluation history. It is not yet a faithful K-RVEA/SA-RVEA implementation.
"""

from __future__ import annotations

from math import sqrt
from random import Random

from mdqd.candidate import Candidate
from mdqd.search_space import SearchSpace


REFERENCE_DIRECTIONS = (
    (1.0, 0.2, 0.2, 0.2, 0.2),
    (0.2, 1.0, 0.2, 0.2, 0.2),
    (0.2, 0.2, 1.0, 0.2, 0.2),
    (0.2, 0.2, 0.2, 1.0, 0.2),
    (0.2, 0.2, 0.2, 0.2, 1.0),
    (0.5, 0.5, 0.5, 0.5, 0.5),
)


def _normalize(vector: tuple[float, ...]) -> tuple[float, ...]:
    norm = sqrt(sum(v * v for v in vector)) or 1.0
    return tuple(v / norm for v in vector)


def _angle_penalized_score(record: dict, direction: tuple[float, ...]) -> float:
    values = tuple(float(v) for v in record["objective_vector"]["values"])
    direction = _normalize(direction)
    norm = sqrt(sum(v * v for v in values)) or 1.0
    normalized = tuple(v / norm for v in values)
    cosine = sum(v * d for v, d in zip(normalized, direction))
    return norm * (1.0 + 0.35 * (1.0 - cosine))


def _select_reference_parents(records: list[dict], count: int) -> list[dict]:
    selected = []
    for direction in REFERENCE_DIRECTIONS:
        selected.append(min(records, key=lambda item: _angle_penalized_score(item, direction)))
        if len(selected) >= count:
            break
    ranked = sorted(records, key=lambda item: float(item.get("quality", 0.0)), reverse=True)
    for item in ranked:
        if len(selected) >= count:
            break
        if item not in selected:
            selected.append(item)
    return selected


def make_offspring(records: list[dict], space: SearchSpace, *, generation: int, count: int, rng: Random) -> list[Candidate]:
    parents = _select_reference_parents(records, max(2, min(len(records), count * 2)))
    children: list[Candidate] = []
    for idx in range(count):
        parent_a = rng.choice(parents)
        parent_b = rng.choice(parents)
        values = space.crossover(parent_a["values"], parent_b["values"], rng)
        values = space.mutate(values, rng, probability=0.16, scale=0.09)
        children.append(
            Candidate.build(
                values=values,
                generation=generation,
                source="sa_rvea_style_offspring",
                index=idx,
                parent_ids=(parent_a["candidate_id"], parent_b["candidate_id"]),
            )
        )
    return children

