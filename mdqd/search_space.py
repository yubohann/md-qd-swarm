"""Mixed-variable search space for policy-repertoire candidates."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import Any


@dataclass(frozen=True)
class Variable:
    name: str
    kind: str
    default: Any
    bounds: tuple[float, float] | None = None
    choices: tuple[Any, ...] | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Variable":
        bounds = None
        if "bounds" in payload:
            lo, hi = payload["bounds"]
            bounds = (float(lo), float(hi))
        choices = tuple(payload["choices"]) if "choices" in payload else None
        return cls(
            name=str(payload["name"]),
            kind=str(payload["type"]),
            default=payload["default"],
            bounds=bounds,
            choices=choices,
        )

    def sample(self, rng: Random) -> Any:
        if self.choices is not None:
            return rng.choice(list(self.choices))
        if self.bounds is None:
            return self.default
        lo, hi = self.bounds
        if self.kind == "int":
            return int(round(rng.uniform(lo, hi)))
        return float(rng.uniform(lo, hi))

    def repair(self, value: Any) -> Any:
        if self.choices is not None:
            if value in self.choices:
                return value
            return self.choices[0]
        if self.bounds is None:
            return value
        lo, hi = self.bounds
        value = max(lo, min(hi, float(value)))
        if self.kind == "int":
            return int(round(value))
        return float(value)

    def mutate(self, value: Any, rng: Random, *, probability: float, scale: float) -> Any:
        if rng.random() > probability:
            return self.repair(value)
        if self.choices is not None:
            alternatives = [choice for choice in self.choices if choice != value]
            return rng.choice(alternatives or list(self.choices))
        if self.bounds is None:
            return value
        lo, hi = self.bounds
        span = max(hi - lo, 1e-12)
        return self.repair(float(value) + rng.gauss(0.0, span * scale))


class SearchSpace:
    def __init__(self, variables: list[Variable]) -> None:
        if not variables:
            raise ValueError("SearchSpace requires at least one variable")
        self.variables = variables
        self.by_name = {item.name: item for item in variables}

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "SearchSpace":
        return cls([Variable.from_dict(item) for item in config["search_space"]["variables"]])

    def defaults(self) -> dict[str, Any]:
        return {item.name: item.default for item in self.variables}

    def sample(self, rng: Random) -> dict[str, Any]:
        return {item.name: item.sample(rng) for item in self.variables}

    def repair(self, values: dict[str, Any]) -> dict[str, Any]:
        repaired = self.defaults()
        for name, value in values.items():
            if name in self.by_name:
                repaired[name] = self.by_name[name].repair(value)
        return repaired

    def mutate_group(self, values: dict[str, Any], names: set[str], rng: Random, *, probability: float, scale: float) -> dict[str, Any]:
        child = self.repair(values)
        for var in self.variables:
            if var.name in names:
                child[var.name] = var.mutate(child.get(var.name, var.default), rng, probability=probability, scale=scale)
        return self.repair(child)

    def mutate(self, values: dict[str, Any], rng: Random, *, probability: float, scale: float) -> dict[str, Any]:
        return {
            var.name: var.mutate(values.get(var.name, var.default), rng, probability=probability, scale=scale)
            for var in self.variables
        }

    def crossover(self, a: dict[str, Any], b: dict[str, Any], rng: Random) -> dict[str, Any]:
        child: dict[str, Any] = {}
        for var in self.variables:
            av = a.get(var.name, var.default)
            bv = b.get(var.name, var.default)
            if var.bounds is not None and var.choices is None and rng.random() < 0.5:
                alpha = rng.random()
                child[var.name] = alpha * float(av) + (1.0 - alpha) * float(bv)
            else:
                child[var.name] = av if rng.random() < 0.5 else bv
        return self.repair(child)

