"""Shared baseline selection helpers."""

from __future__ import annotations

from math import inf


def _objective_values(record: dict) -> list[float]:
    return [float(value) for value in record["objective_vector"]["values"]]


def _feasible(record: dict) -> bool:
    return bool(record["constraint_report"].get("feasible", False))


def dominates(a: dict, b: dict) -> bool:
    if _feasible(a) and not _feasible(b):
        return True
    if not _feasible(a) and _feasible(b):
        return False
    av = _objective_values(a)
    bv = _objective_values(b)
    return all(x <= y + 1e-12 for x, y in zip(av, bv)) and any(x < y - 1e-12 for x, y in zip(av, bv))


def non_dominated(records: list[dict]) -> list[dict]:
    front = []
    for idx, record in enumerate(records):
        if not any(other_idx != idx and dominates(other, record) for other_idx, other in enumerate(records)):
            front.append(record)
    return front


def fast_non_dominated_sort(records: list[dict]) -> list[list[dict]]:
    remaining = list(records)
    fronts: list[list[dict]] = []
    while remaining:
        front = non_dominated(remaining)
        fronts.append(front)
        front_ids = {item["candidate_id"] for item in front}
        remaining = [item for item in remaining if item["candidate_id"] not in front_ids]
    return fronts


def crowding_distance(front: list[dict]) -> dict[str, float]:
    if len(front) <= 2:
        return {item["candidate_id"]: inf for item in front}
    distances = {item["candidate_id"]: 0.0 for item in front}
    width = len(front[0]["objective_vector"]["values"])
    for idx in range(width):
        ordered = sorted(front, key=lambda item: float(item["objective_vector"]["values"][idx]))
        distances[ordered[0]["candidate_id"]] = inf
        distances[ordered[-1]["candidate_id"]] = inf
        lo = float(ordered[0]["objective_vector"]["values"][idx])
        hi = float(ordered[-1]["objective_vector"]["values"][idx])
        denom = max(hi - lo, 1e-12)
        for pos in range(1, len(ordered) - 1):
            prev_value = float(ordered[pos - 1]["objective_vector"]["values"][idx])
            next_value = float(ordered[pos + 1]["objective_vector"]["values"][idx])
            distances[ordered[pos]["candidate_id"]] += (next_value - prev_value) / denom
    return distances


def select_nsga2_survivors(records: list[dict], count: int) -> list[dict]:
    survivors = []
    for front in fast_non_dominated_sort(records):
        if len(survivors) + len(front) <= count:
            survivors.extend(front)
            continue
        distances = crowding_distance(front)
        survivors.extend(sorted(front, key=lambda item: distances[item["candidate_id"]], reverse=True)[: count - len(survivors)])
        break
    return survivors

