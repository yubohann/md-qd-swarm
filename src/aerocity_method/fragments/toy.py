"""Exact additive, interaction and context-shift RFG toy experiments."""

from __future__ import annotations

from dataclasses import dataclass

from aerocity_method.evaluation.metrics import cpe_lca


@dataclass(frozen=True, slots=True)
class ToyFragment:
    instance_id: str
    type_id: str
    context: str
    value: float


@dataclass(frozen=True, slots=True)
class ToyCandidate:
    candidate_id: str
    fragments: tuple[ToyFragment, ...]
    residual: float = 0.0

    @property
    def truth(self) -> float:
        return sum(fragment.value for fragment in self.fragments) + self.residual


class _Memory:
    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.fragment_values: dict[object, list[float]] = {}
        self.residual_values: dict[str, float] = {}
        self.candidate_values: dict[str, float] = {}

    def _key(self, candidate: ToyCandidate, fragment: ToyFragment) -> object:
        if self.mode == "similarity":
            return fragment.type_id
        if self.mode == "graph_no_reuse":
            return (candidate.candidate_id, fragment.instance_id)
        if self.mode == "exact_rfg":
            return (fragment.instance_id, fragment.context)
        raise ValueError("whole candidate mode has no fragment key")

    def update(self, candidate: ToyCandidate) -> None:
        self.candidate_values[candidate.candidate_id] = candidate.truth
        if self.mode == "whole_candidate":
            return
        for fragment in candidate.fragments:
            self.fragment_values.setdefault(self._key(candidate, fragment), []).append(
                fragment.value
            )
        self.residual_values[candidate.candidate_id] = candidate.residual

    def predict(self, candidate: ToyCandidate) -> float:
        if self.mode == "whole_candidate":
            return self.candidate_values.get(candidate.candidate_id, 0.0)
        value = 0.0
        for fragment in candidate.fragments:
            observations = self.fragment_values.get(self._key(candidate, fragment), ())
            if observations:
                value += sum(observations) / len(observations)
        return value + self.residual_values.get(candidate.candidate_id, 0.0)


def toy_cases() -> tuple[ToyCandidate, ...]:
    shared = ToyFragment("shared-door", "transit-door", "nominal", 1.0)
    return (
        ToyCandidate(
            "T-additive-A",
            (shared, ToyFragment("observe-A", "observation", "nominal", 2.0)),
        ),
        ToyCandidate(
            "T-interaction-B",
            (shared, ToyFragment("observe-B", "observation", "nominal", 3.0)),
            residual=-1.0,
        ),
        ToyCandidate(
            "T-shift-C",
            (
                ToyFragment("shared-door-shift", "transit-door", "communication-loss", -2.0),
                ToyFragment("observe-C", "observation", "communication-loss", 1.0),
            ),
        ),
    )


def evaluate_toy_strategies() -> dict[str, dict[str, object]]:
    cases = toy_cases()
    strategies = {
        name: _Memory(name)
        for name in ("whole_candidate", "similarity", "graph_no_reuse", "exact_rfg")
    }
    checkpoints = [0.0]
    errors: dict[str, list[float]] = {name: [] for name in strategies}

    def measure() -> None:
        for name, strategy in strategies.items():
            squared = [(strategy.predict(case) - case.truth) ** 2 for case in cases]
            errors[name].append(sum(squared) / len(squared))

    measure()
    for index, case in enumerate(cases, start=1):
        for strategy in strategies.values():
            strategy.update(case)
        checkpoints.append(float(index))
        measure()
    report = {
        name: {
            "checkpoints": tuple(checkpoints),
            "mse": tuple(values),
            "cpe_lca": cpe_lca(checkpoints, values),
        }
        for name, values in errors.items()
    }
    report["oracle"] = {
        "checkpoints": tuple(checkpoints),
        "mse": tuple(0.0 for _ in checkpoints),
        "cpe_lca": 0.0,
    }
    return report
