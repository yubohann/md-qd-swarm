"""Public-only counterfactual team-route regret for C3 candidate actions.

This module deliberately consumes only the public route graph, public cells,
public observation state, and the eight current route chains.  Evaluator-hidden
targets and realized outcomes are not part of the interface.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
from typing import Any, Callable, Mapping, Sequence

from .camera_viewpoint_route import (
    SCHEMA as CAMERA_VIEWPOINT_ROUTE_SCHEMA,
    SEMANTIC_CAMERA_MOUNT_OFFSET_M,
    ViewPose,
    build_view_poses,
    viewpoint_coverage_key,
    viewpoint_route_payload,
)
from .route_candidate_selection import ROUTE_RANKING_POLICY_V3


PUBLIC_ROUTE_REGRET_SCHEMA = "md_qd_swarm_t32_public_counterfactual_team_route_regret_v1"


def _hash_payload(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _xyz_distance(left: Sequence[float], right: Sequence[float]) -> float:
    return math.sqrt(sum((float(left[index]) - float(right[index])) ** 2 for index in range(3)))


def _clean_route(route: Sequence[int] | None, cell_count: int) -> list[int]:
    cleaned: list[int] = []
    for raw in route or ():
        value = int(raw)
        if not 0 <= value < int(cell_count):
            continue
        if not cleaned or cleaned[-1] != value:
            cleaned.append(value)
    return cleaned


def route_length_m(
    route_cells: Sequence[int],
    *,
    public_cell_xyz: Sequence[Sequence[float]],
    start_xyz: Sequence[float] | None = None,
) -> float:
    route = _clean_route(route_cells, len(public_cell_xyz))
    if not route:
        return 0.0
    total = 0.0
    previous = tuple(float(value) for value in start_xyz[:3]) if start_xyz is not None else None
    for cell in route:
        current = public_cell_xyz[int(cell)]
        if previous is not None:
            total += _xyz_distance(previous, current)
        previous = current
    return float(total)


def route_hash(
    *,
    agent_id: int,
    route_cells: Sequence[int],
    route_length: float,
    route_cost: float,
    goal_cell: int,
) -> str:
    return _hash_payload(
        {
            "schema": PUBLIC_ROUTE_REGRET_SCHEMA,
            "agent_id": int(agent_id),
            "proposal_route_cells": [int(value) for value in route_cells],
            "route_length_m": round(float(route_length), 6),
            "route_cost_m": round(float(route_cost), 6),
            "goal_cell": int(goal_cell),
            "public_only": True,
        }
    )


def bound_candidate_public_route(
    authority_report: Mapping[str, Any],
    *,
    selected_agent: int,
    selected_goal: int,
) -> tuple[list[int], dict[str, Any]]:
    """Recover a CandidateSet-bound route and reject endpoint substitution.

    This pure helper intentionally lives outside the Isaac runner so CPU tests
    can prove the route-hash bridge without launching Kit.
    """

    contract = dict(authority_report.get("actor_selected_public_route_contract") or {})
    route_cells = [int(value) for value in list(contract.get("proposal_route_cells") or [])]
    route_report = dict(contract.get("proposal_route_report") or {})
    if (
        contract.get("public_route_contract_schema") != PUBLIC_ROUTE_REGRET_SCHEMA
        or contract.get("public_only") is not True
        or contract.get("evaluator_hidden_state_used") is not False
        or contract.get("route_executable") is not True
        or not route_cells
        or int(route_cells[-1]) != int(selected_goal)
    ):
        raise ValueError("Selected candidate lacks a complete executable public route contract")
    expected_hash = route_hash(
        agent_id=int(selected_agent),
        route_cells=route_cells,
        route_length=float(contract.get("route_length_m", 0.0) or 0.0),
        route_cost=float(contract.get("route_cost_m", contract.get("route_length_m", 0.0)) or 0.0),
        goal_cell=int(selected_goal),
    )
    if expected_hash != str(contract.get("proposal_route_hash") or ""):
        raise ValueError("Selected candidate public route hash does not match its bound route chain")
    route_report.update(
        {
            "route_found": True,
            "route_length_m": float(contract.get("route_length_m", 0.0) or 0.0),
            "route_cost_m": float(contract.get("route_cost_m", contract.get("route_length_m", 0.0)) or 0.0),
            "route_mode": "candidate_set_bound_public_route_chain",
            "candidate_set_bound_proposal_route_hash": expected_hash,
            "candidate_set_bound_route_reused_without_replanning": True,
            "target_coordinates_used": False,
        }
    )
    return route_cells, route_report


def shortest_graph_route(
    graph: Mapping[int, Sequence[Sequence[Any]]],
    *,
    start_cell: int,
    goal_cells: Sequence[int],
) -> tuple[list[int], float]:
    goals = {int(value) for value in goal_cells}
    if int(start_cell) in goals:
        return [int(start_cell)], 0.0
    frontier: list[tuple[float, int]] = [(0.0, int(start_cell))]
    cost: dict[int, float] = {int(start_cell): 0.0}
    parent: dict[int, int | None] = {int(start_cell): None}
    reached: int | None = None
    while frontier:
        current_cost, current = heapq.heappop(frontier)
        if current_cost > cost.get(current, float("inf")):
            continue
        if current in goals:
            reached = int(current)
            break
        for edge in graph.get(int(current), ()):
            if not edge:
                continue
            neighbor = int(edge[0])
            edge_cost = float(edge[2]) if len(edge) > 2 else float(edge[1])
            proposed = float(current_cost + edge_cost)
            if proposed + 1.0e-12 >= cost.get(neighbor, float("inf")):
                continue
            cost[neighbor] = proposed
            parent[neighbor] = int(current)
            heapq.heappush(frontier, (proposed, neighbor))
    if reached is None:
        return [], float("inf")
    path: list[int] = []
    cursor: int | None = int(reached)
    while cursor is not None:
        path.append(int(cursor))
        cursor = parent.get(int(cursor))
    path.reverse()
    return path, float(cost[int(reached)])


def _route_prefix_for_distance(
    route_cells: Sequence[int],
    *,
    public_cell_xyz: Sequence[Sequence[float]],
    distance_budget_m: float,
    start_xyz: Sequence[float] | None = None,
) -> list[int]:
    route = _clean_route(route_cells, len(public_cell_xyz))
    if not route or float(distance_budget_m) <= 0.0:
        return []
    prefix: list[int] = []
    consumed = 0.0
    previous = tuple(float(value) for value in start_xyz[:3]) if start_xyz is not None else None
    for cell in route:
        current = public_cell_xyz[int(cell)]
        edge = 0.0 if previous is None else _xyz_distance(previous, current)
        if prefix and consumed + edge > float(distance_budget_m):
            break
        if not prefix and edge > float(distance_budget_m):
            break
        consumed += edge
        prefix.append(int(cell))
        previous = current
    return prefix


def _coverage_cells(
    route_cells: Sequence[int],
    *,
    public_cell_xyz: Sequence[Sequence[float]],
    sensor_radius_m: float,
    public_visibility_relation: Mapping[int, Sequence[int]] | None = None,
) -> set[int]:
    """Return public query cells visible from a route's public viewpoints.

    The legacy radius proxy is kept only for historical/offline compatibility.
    A live C3 CandidateSet supplies the explicit public range/FOV/LoS relation
    produced by the runner, so all coverage, debt and overlap quantities use
    the same visibility geometry as the evaluator without reading a target.
    """
    route = _clean_route(route_cells, len(public_cell_xyz))
    if not route:
        return set()
    if public_visibility_relation is not None:
        visible: set[int] = set()
        for route_cell in route:
            visible.update(int(value) for value in public_visibility_relation[int(route_cell)])
        return visible
    radius = max(0.0, float(sensor_radius_m))
    covered: set[int] = set()
    for position, xyz in enumerate(public_cell_xyz):
        if any(_xyz_distance(xyz, public_cell_xyz[int(route_cell)]) <= radius for route_cell in route):
            covered.add(int(position))
    return covered


def _normalize_public_visibility_relation(
    public_visibility_relation: Mapping[int, Sequence[int]] | None,
    *,
    cell_count: int,
) -> tuple[dict[int, tuple[int, ...]] | None, str, str]:
    """Validate/hash a public viewpoint-to-query visibility relation.

    All viewpoint rows are required when a relation is supplied.  An absent row
    is ambiguous (no visibility versus a partially built cache), so it fails
    closed rather than silently falling back to the old radius calculation.
    """
    if public_visibility_relation is None:
        return None, "radius_only_legacy", ""
    normalized: dict[int, tuple[int, ...]] = {}
    for viewpoint in range(int(cell_count)):
        if int(viewpoint) not in public_visibility_relation:
            raise ValueError("public visibility relation is missing a viewpoint row")
        values: set[int] = set()
        for raw in public_visibility_relation[int(viewpoint)]:
            value = int(raw)
            if not 0 <= value < int(cell_count):
                raise ValueError("public visibility relation contains an invalid query-cell position")
            values.add(value)
        normalized[int(viewpoint)] = tuple(sorted(values))
    return (
        normalized,
        "public_range_vertical_fov_line_of_sight_v1",
        _hash_payload(
            {
                "schema": PUBLIC_ROUTE_REGRET_SCHEMA,
                "utility_mode": "public_range_vertical_fov_line_of_sight_v1",
                "visibility_relation": {
                    str(viewpoint): list(values)
                    for viewpoint, values in sorted(normalized.items())
                },
            }
        ),
    )


def build_public_route_contract(
    *,
    agent_id: int,
    candidate_route_cells: Sequence[int],
    candidate_route_report: Mapping[str, Any],
    current_route_chains: Sequence[Sequence[int]],
    counterfactual_default_route_chains: Sequence[Sequence[int]] | None = None,
    starts: Sequence[Sequence[float]],
    public_cell_xyz: Sequence[Sequence[float]],
    public_route_graph: Mapping[int, Sequence[Sequence[Any]]],
    observed_cell_positions: set[int],
    sensor_radius_m: float,
    max_distance_per_policy_update_m: float,
    decision_update_index: int,
    primary_horizon_update: int = 220,
    terminal_horizon_update: int = 500,
    source_sampled_route_cells: Sequence[int] | None = None,
    public_visibility_relation: Mapping[int, Sequence[int]] | None = None,
    public_viewpoint_visibility_query: Callable[[ViewPose], Sequence[int]] | None = None,
    camera_frames_per_policy_update: int = 1,
    camera_yaw_rate_deg_per_policy_update: float = 90.0,
    camera_mount_offset_body_m: Sequence[float] = SEMANTIC_CAMERA_MOUNT_OFFSET_M,
    camera_optical_yaw_offset_deg: float = 0.0,
) -> dict[str, Any]:
    """Build the hash-bound route and public counterfactual team audit."""

    cell_count = len(public_cell_xyz)
    if int(camera_frames_per_policy_update) < 1:
        raise ValueError("camera_frames_per_policy_update must be at least one")
    if not math.isfinite(float(camera_yaw_rate_deg_per_policy_update)) or float(
        camera_yaw_rate_deg_per_policy_update
    ) <= 0.0:
        raise ValueError("camera_yaw_rate_deg_per_policy_update must be positive and finite")
    visibility_relation, visibility_utility_mode, visibility_relation_hash = _normalize_public_visibility_relation(
        public_visibility_relation,
        cell_count=cell_count,
    )
    if public_viewpoint_visibility_query is not None:
        if public_visibility_relation is not None:
            raise ValueError(
                "camera-viewpoint coverage cannot be combined with the legacy cell visibility relation"
            )
        visibility_relation = None
        visibility_utility_mode = "public_camera_intrinsic_frustum_yaw_los_v1"
    selected_agent = int(agent_id)
    candidate_route = _clean_route(candidate_route_cells, cell_count)
    base_routes = [
        _clean_route(route, cell_count)
        for route in current_route_chains
    ]
    while len(base_routes) < len(starts):
        base_routes.append([])
    default_routes = [
        _clean_route(route, cell_count)
        for route in (
            counterfactual_default_route_chains
            if counterfactual_default_route_chains is not None
            else base_routes
        )
    ]
    while len(default_routes) < len(starts):
        default_routes.append([])
    default_route = list(default_routes[selected_agent]) if 0 <= selected_agent < len(default_routes) else []
    start_xyz = starts[selected_agent] if 0 <= selected_agent < len(starts) else None
    candidate_length = float(
        candidate_route_report.get(
            "route_length_m",
            route_length_m(candidate_route, public_cell_xyz=public_cell_xyz, start_xyz=start_xyz),
        )
        or 0.0
    )
    candidate_cost = float(candidate_route_report.get("route_cost_m", candidate_length) or candidate_length)
    default_length = route_length_m(default_route, public_cell_xyz=public_cell_xyz, start_xyz=start_xyz)
    executable = bool(candidate_route_report.get("route_found", False)) and bool(candidate_route)
    endpoint_only = bool(len(candidate_route) <= 1 and candidate_length > max(0.5, float(max_distance_per_policy_update_m)))
    candidate_viewpoint_payload = viewpoint_route_payload(
        build_view_poses(
            route_cells=candidate_route,
            public_cell_xyz=public_cell_xyz,
            start_xyz=start_xyz,
            camera_mount_offset_body_m=camera_mount_offset_body_m,
            camera_optical_yaw_offset_deg=float(camera_optical_yaw_offset_deg),
        )
    )
    viewpoint_visibility_rows: dict[str, tuple[int, ...]] = {}

    def route_poses(route: Sequence[int], *, route_start_xyz: Sequence[float] | None) -> list[ViewPose]:
        return build_view_poses(
            route_cells=route,
            public_cell_xyz=public_cell_xyz,
            start_xyz=route_start_xyz,
            camera_mount_offset_body_m=camera_mount_offset_body_m,
            camera_optical_yaw_offset_deg=float(camera_optical_yaw_offset_deg),
        )

    def route_coverage(route: Sequence[int], *, route_start_xyz: Sequence[float] | None) -> set[int]:
        if public_viewpoint_visibility_query is None:
            return _coverage_cells(
                route,
                public_cell_xyz=public_cell_xyz,
                sensor_radius_m=sensor_radius_m,
                public_visibility_relation=visibility_relation,
            )
        covered: set[int] = set()
        for pose in route_poses(route, route_start_xyz=route_start_xyz):
            key = viewpoint_coverage_key(pose)
            if key not in viewpoint_visibility_rows:
                values = tuple(sorted({int(value) for value in public_viewpoint_visibility_query(pose)}))
                if any(value < 0 or value >= cell_count for value in values):
                    raise ValueError("camera-viewpoint coverage query returned an invalid public cell")
                viewpoint_visibility_rows[key] = values
            covered.update(viewpoint_visibility_rows[key])
        return covered

    def route_viewpoint_update_cost(route: Sequence[int], *, route_start_xyz: Sequence[float] | None) -> dict[str, int]:
        poses = route_poses(route, route_start_xyz=route_start_xyz)
        dwell_frames = sum(int(pose.dwell_camera_frames) for pose in poses)
        dwell_updates = int(math.ceil(dwell_frames / float(camera_frames_per_policy_update)))
        previous_yaw = 0.0
        yaw_motion_deg = 0.0
        for pose in poses:
            yaw_motion_deg += abs(((float(pose.yaw_deg) - previous_yaw + 180.0) % 360.0) - 180.0)
            previous_yaw = float(pose.transition_heading_deg)
        yaw_updates = int(math.ceil(yaw_motion_deg / float(camera_yaw_rate_deg_per_policy_update)))
        return {
            "dwell_camera_frames": int(dwell_frames),
            "dwell_updates": int(dwell_updates),
            "yaw_motion_deg": float(yaw_motion_deg),
            "yaw_rotation_updates": int(yaw_updates),
        }

    def route_prefix_for_update_budget(
        route: Sequence[int],
        *,
        route_start_xyz: Sequence[float] | None,
        update_budget: int,
    ) -> list[int]:
        """Take a route prefix using travel, camera-dwell, and yaw costs."""

        if int(update_budget) <= 0:
            return []
        prefix: list[int] = []
        consumed = 0
        previous_xyz = (
            tuple(float(value) for value in route_start_xyz[:3])
            if route_start_xyz is not None
            else None
        )
        previous_yaw = 0.0
        for pose in route_poses(route, route_start_xyz=route_start_xyz):
            travel_m = 0.0 if previous_xyz is None else _xyz_distance(previous_xyz, pose.xyz_m)
            travel_updates = int(math.ceil(travel_m / speed))
            turn_deg = abs(((float(pose.yaw_deg) - previous_yaw + 180.0) % 360.0) - 180.0)
            yaw_updates = int(math.ceil(turn_deg / float(camera_yaw_rate_deg_per_policy_update)))
            dwell_updates = int(
                math.ceil(int(pose.dwell_camera_frames) / float(camera_frames_per_policy_update))
            )
            pose_updates = travel_updates + yaw_updates + dwell_updates
            if consumed + pose_updates > int(update_budget):
                break
            prefix.append(int(pose.public_cell))
            consumed += pose_updates
            previous_xyz = pose.xyz_m
            previous_yaw = float(pose.transition_heading_deg)
        return prefix

    rejoin_route: list[int] = []
    rejoin_cost = 0.0
    if candidate_route and default_route and candidate_route[-1] not in set(default_route):
        rejoin_route, rejoin_cost = shortest_graph_route(
            public_route_graph,
            start_cell=int(candidate_route[-1]),
            goal_cells=default_route,
        )
    elif candidate_route and default_route:
        rejoin_route = [int(candidate_route[-1])]
    if not math.isfinite(float(rejoin_cost)):
        rejoin_route = []

    speed = max(1.0e-6, float(max_distance_per_policy_update_m))
    candidate_motion = route_viewpoint_update_cost(
        candidate_route, route_start_xyz=start_xyz
    )
    default_motion = route_viewpoint_update_cost(default_route, route_start_xyz=start_xyz)
    candidate_travel_updates = int(math.ceil(candidate_length / speed))
    default_travel_updates = int(math.ceil(default_length / speed))
    candidate_updates = int(candidate_travel_updates) + int(
        candidate_motion["dwell_updates"]
    ) + int(candidate_motion["yaw_rotation_updates"])
    default_updates = int(default_travel_updates) + int(
        default_motion["dwell_updates"]
    ) + int(default_motion["yaw_rotation_updates"])
    rejoin_length = route_length_m(rejoin_route, public_cell_xyz=public_cell_xyz)
    rejoin_updates = int(math.ceil(rejoin_length / speed))
    projected_rejoined_route = list(candidate_route)
    if rejoin_route:
        rejoin_start_index = int(
            bool(projected_rejoined_route and projected_rejoined_route[-1] == rejoin_route[0])
        )
        projected_rejoined_route.extend(
            int(value)
            for value in rejoin_route[rejoin_start_index:]
        )
        rejoin_cell = int(rejoin_route[-1])
        if rejoin_cell in default_route:
            rejoin_index = default_route.index(rejoin_cell)
            projected_rejoined_route.extend(int(value) for value in default_route[rejoin_index + 1 :])

    observed = {int(value) for value in observed_cell_positions if 0 <= int(value) < cell_count}
    default_selected_coverage = route_coverage(
        default_route, route_start_xyz=start_xyz
    ).difference(observed)
    candidate_other_coverages = [
        route_coverage(
            route,
            route_start_xyz=starts[index] if index < len(starts) else None,
        ).difference(observed)
        for index, route in enumerate(default_routes)
        if int(index) != selected_agent
    ]
    default_other_coverages = [
        route_coverage(
            route,
            route_start_xyz=starts[index] if index < len(starts) else None,
        ).difference(observed)
        for index, route in enumerate(default_routes)
        if int(index) != selected_agent
    ]
    candidate_other_union: set[int] = (
        set().union(*candidate_other_coverages) if candidate_other_coverages else set()
    )
    default_other_union: set[int] = (
        set().union(*default_other_coverages) if default_other_coverages else set()
    )
    candidate_coverage = route_coverage(
        candidate_route, route_start_xyz=start_xyz
    ).difference(observed)
    abandoned_unique = default_selected_coverage.difference(default_other_union).difference(candidate_coverage)
    candidate_overlap = candidate_coverage.intersection(candidate_other_union)
    default_overlap = default_selected_coverage.intersection(default_other_union)

    def projected_team(horizon: int, team_routes: Sequence[Sequence[int]]) -> int:
        remaining_updates = max(0, int(horizon) - max(0, int(decision_update_index)))
        team_coverage: set[int] = set()
        for index, route in enumerate(team_routes):
            route_start = starts[index] if index < len(starts) else None
            route_prefix = route_prefix_for_update_budget(
                route,
                route_start_xyz=route_start,
                update_budget=remaining_updates,
            )
            team_coverage.update(
                route_coverage(
                    route_prefix, route_start_xyz=route_start
                ).difference(observed)
            )
        return int(len(team_coverage))

    candidate_routes = [list(route) for route in default_routes]
    if 0 <= selected_agent < len(candidate_routes):
        candidate_routes[selected_agent] = list(projected_rejoined_route)
    default_u220 = projected_team(int(primary_horizon_update), default_routes)
    candidate_u220 = projected_team(int(primary_horizon_update), candidate_routes)
    default_u500 = projected_team(int(terminal_horizon_update), default_routes)
    candidate_u500 = projected_team(int(terminal_horizon_update), candidate_routes)

    default_workloads = [
        route_length_m(route, public_cell_xyz=public_cell_xyz, start_xyz=starts[index] if index < len(starts) else None)
        for index, route in enumerate(default_routes)
    ]
    candidate_workloads = [
        route_length_m(route, public_cell_xyz=public_cell_xyz, start_xyz=starts[index] if index < len(starts) else None)
        for index, route in enumerate(default_routes)
    ]
    if 0 <= selected_agent < len(candidate_workloads):
        candidate_workloads[selected_agent] = float(candidate_length + rejoin_length)

    def imbalance(values: Sequence[float]) -> float:
        if not values:
            return 0.0
        mean = sum(float(value) for value in values) / len(values)
        return math.sqrt(sum((float(value) - mean) ** 2 for value in values) / len(values))

    default_imbalance = imbalance(default_workloads)
    candidate_imbalance = imbalance(candidate_workloads)
    default_team_coverage = default_selected_coverage.union(default_other_union)
    incremental_route_coverage = candidate_coverage.difference(default_team_coverage)
    incremental_u220 = int(max(0, candidate_u220 - default_u220))
    gain_per_update = float(incremental_u220 / max(1, candidate_updates))
    regret_components = {
        "extra_travel_updates": int(max(0, candidate_travel_updates - default_travel_updates)),
        "camera_dwell_updates": int(
            max(0, int(candidate_motion["dwell_updates"]) - int(default_motion["dwell_updates"]))
        ),
        "camera_yaw_rotation_updates": int(
            max(
                0,
                int(candidate_motion["yaw_rotation_updates"])
                - int(default_motion["yaw_rotation_updates"]),
            )
        ),
        "abandoned_unobserved_route_debt_cells": int(len(abandoned_unique)),
        "rejoin_updates": int(rejoin_updates),
        "team_route_overlap_delta_cells": int(len(candidate_overlap) - len(default_overlap)),
        "team_workload_imbalance_delta_m": float(candidate_imbalance - default_imbalance),
    }
    regret_scalar = (
        float(regret_components["extra_travel_updates"])
        + float(regret_components["camera_dwell_updates"])
        + float(regret_components["camera_yaw_rotation_updates"])
        + float(regret_components["abandoned_unobserved_route_debt_cells"])
        + float(regret_components["rejoin_updates"])
        + float(max(0, regret_components["team_route_overlap_delta_cells"]))
        + float(max(0.0, regret_components["team_workload_imbalance_delta_m"])) / speed
    )
    effective_opportunity_cost_updates = float(
        max(
            1.0,
            float(candidate_updates)
            + float(regret_scalar)
            - float(regret_components["extra_travel_updates"]),
        )
    )
    regret_adjusted_gain_per_update = float(
        incremental_u220 / effective_opportunity_cost_updates
    )
    goal = int(candidate_route[-1]) if candidate_route else -1
    proposal_hash = route_hash(
        agent_id=selected_agent,
        route_cells=candidate_route,
        route_length=candidate_length,
        route_cost=candidate_cost,
        goal_cell=goal,
    )
    default_hash = route_hash(
        agent_id=selected_agent,
        route_cells=default_route,
        route_length=default_length,
        route_cost=default_length,
        goal_cell=int(default_route[-1]) if default_route else -1,
    )
    default_team_hash = _hash_payload(
        {
            "schema": PUBLIC_ROUTE_REGRET_SCHEMA,
            "team_routes": [[int(value) for value in route] for route in default_routes],
            "public_only": True,
        }
    )
    semantic_report_keys = (
        "route_found",
        "route_mode",
        "route_start_cell_index",
        "route_goal_cell_index",
        "route_edge_count",
        "route_length_m",
        "route_cost_m",
        "route_inflation_cost_m",
        "route_opening_cost_m",
        "route_unknown_cost_m",
        "route_narrow_passage_cost_m",
        "route_min_clearance_m",
        "route_geometry_source",
        "route_edge_report_hash",
        "fallback_used",
        "failure_reason",
    )
    semantic_route_report = {
        key: candidate_route_report[key]
        for key in semantic_report_keys
        if key in candidate_route_report
    }
    if public_viewpoint_visibility_query is not None:
        visibility_relation_hash = _hash_payload(
            {
                "schema": PUBLIC_ROUTE_REGRET_SCHEMA,
                "utility_mode": visibility_utility_mode,
                "viewpoint_visibility_rows": {
                    key: list(values) for key, values in sorted(viewpoint_visibility_rows.items())
                },
            }
        )
    return {
        "public_route_contract_schema": PUBLIC_ROUTE_REGRET_SCHEMA,
        "public_only": True,
        "evaluator_hidden_state_used": False,
        "public_visibility_utility_mode": visibility_utility_mode,
        "public_visibility_relation_hash": visibility_relation_hash,
        "public_visibility_relation_viewpoint_count": int(
            len(viewpoint_visibility_rows)
            if public_viewpoint_visibility_query is not None
            else 0 if visibility_relation is None else len(visibility_relation)
        ),
        "public_visibility_relation_visible_pair_count": int(
            sum(len(values) for values in viewpoint_visibility_rows.values())
            if public_viewpoint_visibility_query is not None
            else 0 if visibility_relation is None else sum(len(values) for values in visibility_relation.values())
        ),
        "route_executable": bool(executable),
        "endpoint_only_route_semantics": bool(endpoint_only),
        "camera_viewpoint_route_schema": CAMERA_VIEWPOINT_ROUTE_SCHEMA,
        "proposal_route_cells": candidate_route,
        "proposal_route_hash": proposal_hash,
        **candidate_viewpoint_payload,
        "proposal_route_report": semantic_route_report,
        "proposal_route_report_semantic": semantic_route_report,
        "source_sampled_route_cells": _clean_route(source_sampled_route_cells, cell_count),
        "route_length_m": float(candidate_length),
        "route_cost_m": float(candidate_cost),
        "expected_travel_updates": int(candidate_updates),
        "camera_viewpoint_dwell_camera_frames": int(candidate_motion["dwell_camera_frames"]),
        "camera_viewpoint_dwell_updates": int(candidate_motion["dwell_updates"]),
        "camera_viewpoint_yaw_motion_deg": float(candidate_motion["yaw_motion_deg"]),
        "camera_viewpoint_yaw_rotation_updates": int(candidate_motion["yaw_rotation_updates"]),
        "camera_frames_per_policy_update": int(camera_frames_per_policy_update),
        "camera_yaw_rate_deg_per_policy_update": float(camera_yaw_rate_deg_per_policy_update),
        "camera_mount_offset_body_m": [
            round(float(value), 6) for value in list(camera_mount_offset_body_m)[:3]
        ],
        "camera_optical_yaw_offset_deg": round(float(camera_optical_yaw_offset_deg), 6),
        "counterfactual_default_route_cells": default_route,
        "counterfactual_default_route_hash": default_hash,
        "counterfactual_default_team_route_hash": default_team_hash,
        "counterfactual_default_route_length_m": float(default_length),
        "rejoin_route_cells": rejoin_route,
        "projected_rejoined_route_cells": projected_rejoined_route,
        "rejoin_route_cost_m": float(rejoin_cost if math.isfinite(float(rejoin_cost)) else 0.0),
        "rejoin_route_length_m": float(rejoin_length),
        "candidate_unique_public_coverage_cells": int(len(incremental_route_coverage)),
        "candidate_incremental_public_coverage_cells_u220": int(incremental_u220),
        "candidate_gain_per_expected_update": float(gain_per_update),
        "candidate_effective_opportunity_cost_updates": effective_opportunity_cost_updates,
        "candidate_regret_adjusted_gain_per_update": regret_adjusted_gain_per_update,
        "projected_team_unique_coverage_u220": int(candidate_u220),
        "counterfactual_default_team_unique_coverage_u220": int(default_u220),
        "projected_team_unique_coverage_delta_u220": int(candidate_u220 - default_u220),
        "projected_team_unique_coverage_u500": int(candidate_u500),
        "counterfactual_default_team_unique_coverage_u500": int(default_u500),
        "projected_team_unique_coverage_delta_u500": int(candidate_u500 - default_u500),
        "terminal_public_coverage_non_regression": bool(candidate_u500 >= default_u500),
        "candidate_team_overlap_cells": int(len(candidate_overlap)),
        "counterfactual_default_team_overlap_cells": int(len(default_overlap)),
        "candidate_team_workload_imbalance_m": float(candidate_imbalance),
        "counterfactual_default_team_workload_imbalance_m": float(default_imbalance),
        "public_route_regret_components": regret_components,
        "public_route_regret": float(regret_scalar),
        "ranking_policy": ROUTE_RANKING_POLICY_V3,
    }
