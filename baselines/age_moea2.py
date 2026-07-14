"""AGE-MOEA2-style geometry-aware baseline.

This is a lightweight smoke-test approximation. The paper-facing implementation
must be replaced by a faithful AGE-MOEA2 implementation or a vetted library.
"""

from __future__ import annotations

from random import Random

from mdqd.candidate import Candidate
from mdqd.search_space import SearchSpace


def _descriptor_tuple(record: dict) -> tuple[float, ...]:
    return tuple(float(v) for v in record["descriptor"]["values"])


def _distance(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def _select_geometry_diverse(records: list[dict], count: int) -> list[dict]:
    ranked = sorted(records, key=lambda item: float(item.get("quality", 0.0)), reverse=True)
    if not ranked:
        return []
    selected = [ranked[0]]
    while len(selected) < min(count, len(ranked)):
        remaining = [item for item in ranked if item not in selected]
        selected_desc = [_descriptor_tuple(item) for item in selected]
        best = max(
            remaining,
            key=lambda item: min(_distance(_descriptor_tuple(item), desc) for desc in selected_desc)
            + 0.25 * float(item.get("quality", 0.0)),
        )
        selected.append(best)
    return selected


def make_offspring(records: list[dict], space: SearchSpace, *, generation: int, count: int, rng: Random) -> list[Candidate]:
    parents = _select_geometry_diverse(records, max(2, min(len(records), count * 2)))
    children: list[Candidate] = []
    for idx in range(count):
        parent_a = rng.choice(parents)
        parent_b = rng.choice(parents)
        values = space.crossover(parent_a["values"], parent_b["values"], rng)
        values = space.mutate(values, rng, probability=0.18, scale=0.11)
        children.append(
            Candidate.build(
                values=values,
                generation=generation,
                source="age_moea2_style_offspring",
                index=idx,
                parent_ids=(parent_a["candidate_id"], parent_b["candidate_id"]),
            )
        )
    return children

