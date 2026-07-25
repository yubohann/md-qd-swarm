"""Auditable multi-agent route diversity and coordination checks.

The benchmark must not count a fleet as cooperative when every vehicle follows
the same geometric trace translated to another part of the map.  This module
uses only public ViewPose geometry and the episode communication range; it does
not inspect target IDs or private evaluator outcomes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .contracts import EpisodeSpec, Vec3
from .scene.catalogue import SceneCatalogue

ROUTE_SAMPLE_COUNT = 16
ROUTE_TRANSLATION_RMS_TOLERANCE_M = 0.75
ROUTE_TRANSLATION_MAX_TOLERANCE_M = 1.50
ROUTE_EXCLUSIVE_WORK_TOLERANCE_M = 0.75


@dataclass(frozen=True, slots=True)
class RouteCooperationAudit:
    """Evidence that a multi-agent route set is diverse and coordinated."""

    planned_cooperation_admitted: bool
    route_diversity: bool
    coverage_decomposition: bool
    coordination_graph_connected: bool
    translated_similar_pairs: tuple[tuple[int, int], ...]
    reversed_alignment_pairs: tuple[tuple[int, int], ...]
    pairwise_translation_rms_m: tuple[tuple[float, ...], ...]
    pairwise_translation_max_m: tuple[tuple[float, ...], ...]
    pairwise_contact_counts: tuple[tuple[int, ...], ...]
    failure_reasons: tuple[str, ...]

    def as_solver_metadata(self) -> dict[str, object]:
        """Return flat metadata whose values remain immutable after a shallow copy."""
        return {
            "cooperation_translated_similar_pairs": self.translated_similar_pairs,
            "cooperation_reversed_alignment_pairs": self.reversed_alignment_pairs,
            "cooperation_pairwise_translation_rms_m": self.pairwise_translation_rms_m,
            "cooperation_pairwise_translation_max_m": self.pairwise_translation_max_m,
            "cooperation_pairwise_contact_counts": self.pairwise_contact_counts,
            "cooperation_failure_reasons": self.failure_reasons,
            "cooperation_sample_count": ROUTE_SAMPLE_COUNT,
            "cooperation_translation_rms_tolerance_m": (
                ROUTE_TRANSLATION_RMS_TOLERANCE_M
            ),
            "cooperation_translation_max_tolerance_m": (
                ROUTE_TRANSLATION_MAX_TOLERANCE_M
            ),
            "cooperation_exclusive_work_tolerance_m": ROUTE_EXCLUSIVE_WORK_TOLERANCE_M,
        }

    def as_dict(self) -> dict[str, object]:
        return {
            "planned_cooperation_admitted": self.planned_cooperation_admitted,
            "route_diversity": self.route_diversity,
            "coverage_decomposition": self.coverage_decomposition,
            "coordination_graph_connected": self.coordination_graph_connected,
            "translated_similar_pairs": [list(pair) for pair in self.translated_similar_pairs],
            "reversed_alignment_pairs": [list(pair) for pair in self.reversed_alignment_pairs],
            "pairwise_translation_rms_m": [list(row) for row in self.pairwise_translation_rms_m],
            "pairwise_translation_max_m": [list(row) for row in self.pairwise_translation_max_m],
            "pairwise_contact_counts": [list(row) for row in self.pairwise_contact_counts],
            "failure_reasons": list(self.failure_reasons),
            "sample_count": ROUTE_SAMPLE_COUNT,
            "translation_rms_tolerance_m": ROUTE_TRANSLATION_RMS_TOLERANCE_M,
            "translation_max_tolerance_m": ROUTE_TRANSLATION_MAX_TOLERANCE_M,
            "exclusive_work_tolerance_m": ROUTE_EXCLUSIVE_WORK_TOLERANCE_M,
        }


def _interpolate(first: Vec3, second: Vec3, fraction: float) -> Vec3:
    return Vec3(
        first.x + fraction * (second.x - first.x),
        first.y + fraction * (second.y - first.y),
        first.z + fraction * (second.z - first.z),
    )


def _resample_polyline(points: tuple[Vec3, ...], count: int) -> tuple[Vec3, ...]:
    if not points:
        raise ValueError("route geometry must contain at least one point")
    if len(points) == 1:
        return points * count
    lengths = [0.0]
    for first, second in zip(points[:-1], points[1:], strict=True):
        lengths.append(lengths[-1] + first.distance(second))
    total = lengths[-1]
    if total <= 1e-9:
        return points[:1] * count
    samples: list[Vec3] = []
    segment = 0
    for index in range(count):
        distance = total * index / (count - 1)
        while segment + 1 < len(lengths) - 1 and lengths[segment + 1] < distance:
            segment += 1
        begin = lengths[segment]
        end = lengths[segment + 1]
        fraction = 0.0 if end <= begin else (distance - begin) / (end - begin)
        samples.append(_interpolate(points[segment], points[segment + 1], fraction))
    return tuple(samples)


def _translation_residual(first: tuple[Vec3, ...], second: tuple[Vec3, ...]) -> tuple[float, float]:
    if len(first) != len(second):
        raise ValueError("route samples must have equal length")
    offsets = tuple(
        Vec3(
            second_item.x - first_item.x,
            second_item.y - first_item.y,
            second_item.z - first_item.z,
        )
        for first_item, second_item in zip(first, second, strict=True)
    )
    offset = Vec3(
        sum(item.x for item in offsets) / len(offsets),
        sum(item.y for item in offsets) / len(offsets),
        sum(item.z for item in offsets) / len(offsets),
    )
    residuals = tuple(item.distance(offset) for item in offsets)
    return math.sqrt(sum(value * value for value in residuals) / len(residuals)), max(residuals)


def _connected(graph: tuple[set[int], ...]) -> bool:
    if not graph:
        return True
    visited = {0}
    frontier = [0]
    while frontier:
        current = frontier.pop()
        for neighbor in graph[current] - visited:
            visited.add(neighbor)
            frontier.append(neighbor)
    return len(visited) == len(graph)


def audit_route_cooperation(
    episode: EpisodeSpec,
    catalogue: SceneCatalogue,
    agent_route_pose_ids: tuple[tuple[str, ...], ...],
) -> RouteCooperationAudit:
    """Audit public route geometry for non-duplicated, connected cooperation.

    Similarity is tested after translation only.  No rotation, scaling, target
    lookup, or evaluator-private information is allowed.  Post-departure
    samples within the episode radio range form the coordination graph; the
    graph must be connected for a multi-agent route to be admitted.
    """
    routes = tuple(tuple(route) for route in agent_route_pose_ids)
    if len(routes) != episode.fleet_size:
        raise ValueError("cooperation audit requires one route per fleet member")
    if episode.fleet_size <= 1:
        return RouteCooperationAudit(True, True, True, True, (), (), (), (), (), ())

    pose_map = {pose.pose_id: pose for pose in catalogue.legal_viewposes()}
    paths: list[tuple[Vec3, ...]] = []
    reasons: list[str] = []
    for index, (start_id, route) in enumerate(
        zip(episode.agent_start_pose_ids, routes, strict=True)
    ):
        start = pose_map.get(start_id)
        if start is None:
            raise ValueError(f"unknown public start ViewPose ID: {start_id}")
        if not route:
            reasons.append(f"empty_route:{index}")
        unknown = set(route) - pose_map.keys()
        if unknown:
            raise ValueError(f"unknown public ViewPose IDs in route: {sorted(unknown)}")
        paths.append((start.position, *(pose_map[pose_id].position for pose_id in route)))

    samples = tuple(_resample_polyline(path, ROUTE_SAMPLE_COUNT) for path in paths)
    rms_matrix = [[0.0 for _ in routes] for _ in routes]
    max_matrix = [[0.0 for _ in routes] for _ in routes]
    contact_matrix = [[0 for _ in routes] for _ in routes]
    graph = [set() for _ in routes]
    similar_pairs: list[tuple[int, int]] = []
    reversed_pairs: list[tuple[int, int]] = []
    for first in range(len(routes)):
        for second in range(first + 1, len(routes)):
            forward = _translation_residual(samples[first], samples[second])
            reverse = _translation_residual(samples[first], tuple(reversed(samples[second])))
            rms, maximum = min(forward, reverse)
            if reverse < forward:
                reversed_pairs.append((first, second))
            rms_matrix[first][second] = rms_matrix[second][first] = rms
            max_matrix[first][second] = max_matrix[second][first] = maximum
            if (
                rms <= ROUTE_TRANSLATION_RMS_TOLERANCE_M
                and maximum <= ROUTE_TRANSLATION_MAX_TOLERANCE_M
            ):
                similar_pairs.append((first, second))
                reasons.append(f"translated_similar_routes:{first}-{second}")

            contacts = sum(
                point.distance(other) <= episode.communication_range_m
                for point in samples[first][1:]
                for other in samples[second][1:]
            )
            contact_matrix[first][second] = contact_matrix[second][first] = contacts
            if contacts:
                graph[first].add(second)
                graph[second].add(first)

    graph_connected = _connected(tuple(graph))
    if not graph_connected:
        reasons.append("coordination_graph_disconnected")
    coverage_decomposition = True
    route_waypoints = tuple(
        tuple(pose_map[pose_id].position for pose_id in route) for route in routes
    )
    for index, points in enumerate(route_waypoints):
        other_points = tuple(
            point
            for other_index, other_waypoints in enumerate(route_waypoints)
            if other_index != index
            for point in other_waypoints
        )
        has_exclusive_work = any(
            all(
                point.distance(other) > ROUTE_EXCLUSIVE_WORK_TOLERANCE_M
                for other in other_points
            )
            for point in points
        )
        if not has_exclusive_work:
            coverage_decomposition = False
            reasons.append(f"no_exclusive_route_work:{index}")
    route_diversity = not similar_pairs and not any(not route for route in routes)
    return RouteCooperationAudit(
        planned_cooperation_admitted=(
            route_diversity
            and coverage_decomposition
            and graph_connected
            and not reasons
        ),
        route_diversity=route_diversity,
        coverage_decomposition=coverage_decomposition,
        coordination_graph_connected=graph_connected,
        translated_similar_pairs=tuple(similar_pairs),
        reversed_alignment_pairs=tuple(reversed_pairs),
        pairwise_translation_rms_m=tuple(tuple(row) for row in rms_matrix),
        pairwise_translation_max_m=tuple(tuple(row) for row in max_matrix),
        pairwise_contact_counts=tuple(tuple(row) for row in contact_matrix),
        failure_reasons=tuple(dict.fromkeys(reasons)),
    )
