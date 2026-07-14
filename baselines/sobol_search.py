"""Quasi-random Sobol sampling baseline."""

from __future__ import annotations

from math import ceil, log2
from random import Random
from typing import Any

from mdqd.candidate import Candidate
from mdqd.search_space import SearchSpace, Variable


def _decode_unit(var: Variable, unit_value: float) -> Any:
    u = max(0.0, min(1.0, float(unit_value)))
    if var.choices is not None:
        index = min(len(var.choices) - 1, int(u * len(var.choices)))
        return var.choices[index]
    if var.bounds is None:
        return var.default
    lo, hi = var.bounds
    return var.repair(lo + u * (hi - lo))


def _van_der_corput(index: int, base: int) -> float:
    denom = 1.0
    value = 0.0
    i = index
    while i > 0:
        i, remainder = divmod(i, base)
        denom *= base
        value += remainder / denom
    return value


def _halton_points(count: int, dim: int, rng: Random) -> list[list[float]]:
    primes = [
        2, 3, 5, 7, 11, 13, 17, 19,
        23, 29, 31, 37, 41, 43, 47, 53,
        59, 61, 67, 71, 73, 79, 83, 89,
        97, 101, 103, 107, 109, 113, 127, 131,
    ]
    shifts = [rng.random() for _ in range(dim)]
    rows: list[list[float]] = []
    for index in range(1, count + 1):
        rows.append([(_van_der_corput(index, primes[d]) + shifts[d]) % 1.0 for d in range(dim)])
    return rows


def _sobol_points(count: int, dim: int, rng: Random) -> tuple[list[list[float]], str]:
    try:
        from scipy.stats import qmc

        sampler = qmc.Sobol(d=dim, scramble=True, seed=rng.randrange(1, 2**31 - 1))
        m = max(1, ceil(log2(max(1, count))))
        points = sampler.random_base2(m=m)[:count]
        return points.tolist(), "sobol"
    except Exception:
        return _halton_points(count, dim, rng), "halton_fallback"


def initial_population(space: SearchSpace, *, population_size: int, rng: Random) -> list[Candidate]:
    if population_size <= 0:
        return []
    points, source = _sobol_points(max(0, population_size - 1), len(space.variables), rng)
    candidates = [Candidate.build(values=space.defaults(), generation=0, source="baseline", index=0)]
    for idx, point in enumerate(points, start=1):
        values = {var.name: _decode_unit(var, point[var_idx]) for var_idx, var in enumerate(space.variables)}
        candidates.append(Candidate.build(values=space.repair(values), generation=0, source=source, index=idx))
    return candidates[:population_size]
