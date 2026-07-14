"""Replaceable route-planning interface for T32.

Dijkstra is one registered planner, not the pipeline contract.  The live runner
should depend on RoutePlanner and RoutePlanResult, so A*, JPS, visibility-graph,
RRT*, learned graph search, or diffusion proposals can replace Dijkstra later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
from typing import Mapping, Protocol, Sequence


ROUTE_PLANNER_CONTRACT = "md_qd_swarm_t32_route_planner_contract_v1"


@dataclass(frozen=True)
class RouteGraph:
    """Sparse public-cell graph.

    adjacency maps cell id to (neighbor cell id, edge cost) pairs.
    """

    adjacency: Mapping[int, Sequence[tuple[int, float]]]
    graph_hash: str = ""
    geometry_contract: str = "public_opening_aware_route_graph"


@dataclass(frozen=True)
class RoutePlanRequest:
    start_cell: int
    goal_cell: int
    agent_id: int = -1
    decision_context: str = ""
    max_cost: float | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class RoutePlanResult:
    planner_name: str
    planner_version: str
    route_found: bool
    route_cells: tuple[int, ...]
    route_cost: float
    failure_reason: str = ""


class RoutePlanner(Protocol):
    name: str
    version: str

    def plan(self, graph: RouteGraph, request: RoutePlanRequest) -> RoutePlanResult:
        ...


class DijkstraRoutePlanner:
    name = "dijkstra"
    version = "1.0"

    def plan(self, graph: RouteGraph, request: RoutePlanRequest) -> RoutePlanResult:
        start = int(request.start_cell)
        goal = int(request.goal_cell)
        if start == goal:
            return RoutePlanResult(self.name, self.version, True, (start,), 0.0)

        frontier: list[tuple[float, int]] = [(0.0, start)]
        came_from: dict[int, int | None] = {start: None}
        cost_so_far: dict[int, float] = {start: 0.0}

        while frontier:
            cost, current = heapq.heappop(frontier)
            if current == goal:
                break
            if cost > cost_so_far.get(current, float("inf")):
                continue
            for neighbor, edge_cost in graph.adjacency.get(current, ()):
                next_cost = cost + float(edge_cost)
                if request.max_cost is not None and next_cost > float(request.max_cost):
                    continue
                if next_cost < cost_so_far.get(int(neighbor), float("inf")):
                    cost_so_far[int(neighbor)] = next_cost
                    came_from[int(neighbor)] = current
                    heapq.heappush(frontier, (next_cost, int(neighbor)))

        if goal not in came_from:
            return RoutePlanResult(self.name, self.version, False, tuple(), float("inf"), "no_path")

        route = [goal]
        cursor = goal
        while came_from[cursor] is not None:
            cursor = int(came_from[cursor])
            route.append(cursor)
        route.reverse()
        return RoutePlanResult(self.name, self.version, True, tuple(route), float(cost_so_far[goal]))


class DirectRoutePlanner:
    """A simple contract-test planner.

    It is not a safety planner.  It exists to prove that downstream code can
    switch planners without changing candidate or QD logic.
    """

    name = "direct"
    version = "1.0"

    def plan(self, graph: RouteGraph, request: RoutePlanRequest) -> RoutePlanResult:
        start = int(request.start_cell)
        goal = int(request.goal_cell)
        if start == goal:
            cells = (start,)
        else:
            cells = (start, goal)
        return RoutePlanResult(self.name, self.version, True, cells, float(max(0, len(cells) - 1)))


class PlannerRegistry:
    def __init__(self) -> None:
        self._planners: dict[str, RoutePlanner] = {}

    def register(self, planner: RoutePlanner) -> None:
        if not getattr(planner, "name", ""):
            raise ValueError("planner must expose a non-empty name")
        self._planners[str(planner.name)] = planner

    def get(self, name: str) -> RoutePlanner:
        try:
            return self._planners[str(name)]
        except KeyError as exc:
            available = ", ".join(sorted(self._planners)) or "<none>"
            raise KeyError(f"Unknown route planner {name!r}; available: {available}") from exc

    def names(self) -> list[str]:
        return sorted(self._planners)

    @classmethod
    def with_defaults(cls) -> "PlannerRegistry":
        registry = cls()
        registry.register(DijkstraRoutePlanner())
        registry.register(DirectRoutePlanner())
        return registry
