"""Public candidate-plan contract for real HM3D exploration execution.

The plan is the narrow boundary between public online exploration and the
Isaac evaluator.  It may contain only candidate routes produced from public
range receipts and delivered map state.  Collision geometry, ESDF values and
the evaluator's explored-volume denominator stay outside this contract.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

from aerocity_method.contracts.io import canonical_sha256, finite_number, require_identifier
from aerocity_method.contracts.privacy import walk_public_payload

Point3 = tuple[float, float, float]
EXPLORATION_PLAN_SCHEMA_VERSION = "hm3d-public-exploration-plan-v1"
EXECUTION_STRATEGIES = (
    "random_public_candidate",
    "auction_cost_utility",
    "fixed_altitude",
)


def _point(values: object, name: str) -> Point3:
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise ValueError(f"{name} must contain exactly three coordinates")
    return tuple(finite_number(value, f"{name}[{index}]") for index, value in enumerate(values))  # type: ignore[return-value]


def _points(values: object, name: str) -> tuple[Point3, ...]:
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{name} must be an ordered coordinate list")
    points = tuple(_point(value, f"{name}[{index}]") for index, value in enumerate(values))
    if len(points) < 2:
        raise ValueError(f"{name} needs a non-zero route")
    if any(math.dist(left, right) <= 1.0e-9 for left, right in zip(points[:-1], points[1:], strict=True)):
        raise ValueError(f"{name} cannot contain repeated adjacent points")
    return points


def _nonnegative(value: object, name: str) -> float:
    number = finite_number(value, name)
    if number < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return number


@dataclass(frozen=True, slots=True)
class PublicRoutePlan:
    """One publicly generated route for one CF2X.

    ``expected_free_gain_m3`` is a candidate-generator estimate from public
    beliefs, not an evaluator result.  It is deliberately recorded so every
    baseline can rank exactly the same candidate set.
    """

    agent_id: str
    route_m: tuple[Point3, ...]
    expected_free_gain_m3: float
    energy_hint_j: float

    def __post_init__(self) -> None:
        require_identifier(self.agent_id, "agent_id")
        object.__setattr__(self, "route_m", _points(self.route_m, "route_m"))
        object.__setattr__(
            self, "expected_free_gain_m3", _nonnegative(self.expected_free_gain_m3, "expected_free_gain_m3")
        )
        object.__setattr__(self, "energy_hint_j", _nonnegative(self.energy_hint_j, "energy_hint_j"))
        walk_public_payload(self.to_dict())

    @property
    def path_length_m(self) -> float:
        return sum(math.dist(left, right) for left, right in zip(self.route_m[:-1], self.route_m[1:], strict=True))

    def to_dict(self) -> dict[str, object]:
        return {
            "agent_id": self.agent_id,
            "route_m": self.route_m,
            "expected_free_gain_m3": self.expected_free_gain_m3,
            "energy_hint_j": self.energy_hint_j,
        }


@dataclass(frozen=True, slots=True)
class PublicTeamCandidatePlan:
    """A candidate issued to every selector under equal action authority."""

    candidate_id: str
    routes: tuple[PublicRoutePlan, ...]
    fixed_altitude_control: bool = False

    def __post_init__(self) -> None:
        require_identifier(self.candidate_id, "candidate_id")
        routes = tuple(sorted(self.routes, key=lambda row: row.agent_id))
        if len(routes) < 2 or len({row.agent_id for row in routes}) != len(routes):
            raise ValueError("team candidate needs at least two uniquely identified routes")
        if not isinstance(self.fixed_altitude_control, bool):
            raise ValueError("fixed_altitude_control must be boolean")
        object.__setattr__(self, "routes", routes)
        walk_public_payload(self.to_dict())

    @property
    def expected_free_gain_m3(self) -> float:
        return sum(route.expected_free_gain_m3 for route in self.routes)

    @property
    def energy_hint_j(self) -> float:
        return sum(route.energy_hint_j for route in self.routes)

    @property
    def route_length_m(self) -> float:
        return sum(route.path_length_m for route in self.routes)

    @property
    def digest(self) -> str:
        return canonical_sha256(self.to_dict())

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "routes": [route.to_dict() for route in self.routes],
            "fixed_altitude_control": self.fixed_altitude_control,
        }


@dataclass(frozen=True, slots=True)
class PublicExplorationExecutionPlan:
    """Frozen public action set for one real-physics exploration decision."""

    plan_id: str
    scene_id: str
    episode_id: str
    decision_duration_s: float
    candidates: tuple[PublicTeamCandidatePlan, ...]
    schema_version: str = EXPLORATION_PLAN_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != EXPLORATION_PLAN_SCHEMA_VERSION:
            raise ValueError("exploration plan schema version mismatch")
        for name in ("plan_id", "scene_id", "episode_id"):
            require_identifier(getattr(self, name), name)
        duration = finite_number(self.decision_duration_s, "decision_duration_s")
        if duration <= 0.0:
            raise ValueError("decision_duration_s must be positive")
        candidates = tuple(sorted(self.candidates, key=lambda row: row.candidate_id))
        if len(candidates) < 2 or len({row.candidate_id for row in candidates}) != len(candidates):
            raise ValueError("execution plan needs at least two uniquely identified candidates")
        expected_agents = tuple(route.agent_id for route in candidates[0].routes)
        expected_starts = tuple(route.route_m[0] for route in candidates[0].routes)
        for candidate in candidates[1:]:
            if tuple(route.agent_id for route in candidate.routes) != expected_agents:
                raise ValueError("all public candidates must cover the same ordered fleet")
            if tuple(route.route_m[0] for route in candidate.routes) != expected_starts:
                raise ValueError("all public candidates must share identical initial poses")
        if not any(candidate.fixed_altitude_control for candidate in candidates):
            raise ValueError("execution plan needs an explicit fixed-altitude counterfactual")
        object.__setattr__(self, "decision_duration_s", duration)
        object.__setattr__(self, "candidates", candidates)
        walk_public_payload(self.to_dict())

    @property
    def agent_ids(self) -> tuple[str, ...]:
        return tuple(route.agent_id for route in self.candidates[0].routes)

    @property
    def initial_positions_m(self) -> tuple[Point3, ...]:
        return tuple(route.route_m[0] for route in self.candidates[0].routes)

    @property
    def digest(self) -> str:
        return canonical_sha256(self.to_dict())

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PublicExplorationExecutionPlan:
        expected = {
            "schema_version",
            "plan_id",
            "scene_id",
            "episode_id",
            "decision_duration_s",
            "candidates",
        }
        if set(payload) != expected:
            raise ValueError("exploration plan fields mismatch")
        raw_candidates = payload["candidates"]
        if not isinstance(raw_candidates, list):
            raise ValueError("candidates must be a list")
        candidates: list[PublicTeamCandidatePlan] = []
        for raw_candidate in raw_candidates:
            if not isinstance(raw_candidate, dict) or set(raw_candidate) != {
                "candidate_id", "routes", "fixed_altitude_control"
            }:
                raise ValueError("candidate fields mismatch")
            raw_routes = raw_candidate["routes"]
            if not isinstance(raw_routes, list):
                raise ValueError("candidate routes must be a list")
            candidates.append(
                PublicTeamCandidatePlan(
                    candidate_id=str(raw_candidate["candidate_id"]),
                    routes=tuple(
                        PublicRoutePlan(
                            agent_id=str(raw_route["agent_id"]),
                            route_m=tuple(raw_route["route_m"]),
                            expected_free_gain_m3=raw_route["expected_free_gain_m3"],
                            energy_hint_j=raw_route["energy_hint_j"],
                        )
                        for raw_route in raw_routes
                        if isinstance(raw_route, dict)
                        and set(raw_route)
                        == {"agent_id", "route_m", "expected_free_gain_m3", "energy_hint_j"}
                    ),
                    fixed_altitude_control=raw_candidate["fixed_altitude_control"],
                )
            )
        if any(not isinstance(value, dict) for candidate in raw_candidates for value in candidate.get("routes", [])):
            raise ValueError("candidate route must be an object")
        return cls(
            schema_version=str(payload["schema_version"]),
            plan_id=str(payload["plan_id"]),
            scene_id=str(payload["scene_id"]),
            episode_id=str(payload["episode_id"]),
            decision_duration_s=payload["decision_duration_s"],
            candidates=tuple(candidates),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "plan_id": self.plan_id,
            "scene_id": self.scene_id,
            "episode_id": self.episode_id,
            "decision_duration_s": self.decision_duration_s,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
        }


def select_public_candidate(
    plan: PublicExplorationExecutionPlan,
    strategy: str,
) -> tuple[PublicTeamCandidatePlan, dict[str, object]]:
    """Select exclusively from the frozen public candidate set."""

    if strategy not in EXECUTION_STRATEGIES:
        raise ValueError(f"unsupported exploration execution strategy: {strategy!r}")
    candidates = plan.candidates
    exploration_candidates = tuple(
        candidate for candidate in candidates if not candidate.fixed_altitude_control
    )
    if not exploration_candidates:
        raise ValueError("execution plan has no free-height exploration candidate")
    if strategy == "random_public_candidate":
        index = (
            int(hashlib.sha256(plan.digest.encode("ascii")).hexdigest()[:16], 16)
            % len(exploration_candidates)
        )
        selected = exploration_candidates[index]
        scores = [(candidate.candidate_id, 1.0) for candidate in exploration_candidates]
    elif strategy == "auction_cost_utility":
        scores = [
            (
                candidate.candidate_id,
                candidate.expected_free_gain_m3
                / max(1.0, candidate.energy_hint_j + candidate.route_length_m),
            )
            for candidate in exploration_candidates
        ]
        selected = max(
            exploration_candidates,
            key=lambda candidate: (
                candidate.expected_free_gain_m3
                / max(1.0, candidate.energy_hint_j + candidate.route_length_m),
                candidate.candidate_id,
            ),
        )
    else:
        controls = tuple(candidate for candidate in candidates if candidate.fixed_altitude_control)
        selected = max(
            controls,
            key=lambda candidate: (
                candidate.expected_free_gain_m3
                / max(1.0, candidate.energy_hint_j + candidate.route_length_m),
                candidate.candidate_id,
            ),
        )
        scores = [
            (
                candidate.candidate_id,
                candidate.expected_free_gain_m3
                / max(1.0, candidate.energy_hint_j + candidate.route_length_m),
            )
            for candidate in controls
        ]
    selection = {
        "strategy": strategy,
        "selected_candidate_id": selected.candidate_id,
        "selected_candidate_sha256": selected.digest,
        "candidate_scores": sorted(scores),
    }
    walk_public_payload(selection)
    return selected, selection


__all__ = [
    "EXECUTION_STRATEGIES",
    "EXPLORATION_PLAN_SCHEMA_VERSION",
    "Point3",
    "PublicExplorationExecutionPlan",
    "PublicRoutePlan",
    "PublicTeamCandidatePlan",
    "select_public_candidate",
]
