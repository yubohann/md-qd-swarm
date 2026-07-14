"""CMA-ME style baseline helper.

This lightweight implementation samples offspring around high-quality archive
records with per-variable Gaussian statistics. It is a runnable scaffold, not a
drop-in replacement for a full CMA-ME implementation.
"""

from __future__ import annotations

from random import Random
from typing import Any

from mdqd.candidate import Candidate
from mdqd.search_space import SearchSpace, Variable


def _elite_records(records: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    return sorted(records, key=lambda item: float(item.get("quality", 0.0)), reverse=True)[: max(1, count)]


def _numeric_stats(elites: list[dict[str, Any]], var: Variable) -> tuple[float, float]:
    assert var.bounds is not None
    values = [float(item["values"].get(var.name, var.default)) for item in elites]
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / max(1, len(values) - 1)
    lo, hi = var.bounds
    min_std = 0.03 * max(hi - lo, 1e-9)
    return mean, max(min_std, variance ** 0.5)


def _sample_from_elite_distribution(elites: list[dict[str, Any]], space: SearchSpace, rng: Random) -> dict[str, Any]:
    parent = rng.choice(elites)
    child: dict[str, Any] = {}
    for var in space.variables:
        if var.bounds is not None and var.choices is None:
            mean, std = _numeric_stats(elites, var)
            child[var.name] = var.repair(rng.gauss(mean, 0.65 * std))
        elif var.choices is not None:
            if rng.random() < 0.75:
                child[var.name] = parent["values"].get(var.name, var.default)
            else:
                child[var.name] = var.sample(rng)
        else:
            child[var.name] = parent["values"].get(var.name, var.default)
    return space.repair(child)


def make_offspring(parent_records: list[dict[str, Any]], space: SearchSpace, *, generation: int, count: int, rng: Random) -> list[Candidate]:
    elites = _elite_records(parent_records, max(4, min(len(parent_records), count * 2)))
    children: list[Candidate] = []
    for idx in range(count):
        values = _sample_from_elite_distribution(elites, space, rng)
        if rng.random() < 0.35:
            values = space.mutate(values, rng, probability=0.12, scale=0.05)
        parent = rng.choice(elites)
        children.append(
            Candidate.build(
                values=values,
                generation=generation,
                source="cma_me_offspring",
                index=idx,
                parent_ids=(parent["candidate_id"],),
            )
        )
    return children
