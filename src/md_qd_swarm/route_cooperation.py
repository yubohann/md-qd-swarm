"""Public geometric preflight for non-duplicated multi-agent routes.

The benchmark must not count a fleet as cooperative merely because the same
trace was translated to another part of the map.  This module intentionally
checks *geometry only*: it rejects copied routes and requires a material amount
of spatially exclusive work.  A geometric encounter is only a potential radio
contact, not proof that vehicles met at the same time or exchanged information.
Time-aligned contact and realised packet evidence are evaluated by the runtime
admission/execution path.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

from .contracts import EpisodeSpec, PublicEpisodeSpec, Vec3
from .scene.catalogue import SceneCatalogue

ROUTE_SAMPLE_COUNT = 64
ROUTE_TRANSLATION_RMS_TOLERANCE_M = 0.75
ROUTE_TRANSLATION_MAX_TOLERANCE_M = 1.50
ROUTE_TRANSLATION_INLIER_FRACTION_MIN = 0.80
ROUTE_TRANSLATION_OVERLAP_FRACTION_MIN = 0.80
ROUTE_TRANSLATION_OVERLAP_TOLERANCE_M = 0.75
ROUTE_EXCLUSIVE_WORK_TOLERANCE_M = 0.75
ROUTE_EXCLUSIVE_WORK_FRACTION_MIN = 0.25


@dataclass(frozen=True, slots=True)
class RouteCooperationAudit:
    """Geometry-only evidence that a route set is not a copied sweep."""

    geometry_preflight_admitted: bool
    route_diversity: bool
    coverage_decomposition: bool
    potential_contact_graph_connected: bool
    translated_similar_pairs: tuple[tuple[int, int], ...]
    rigid_shape_similar_pairs: tuple[tuple[int, int], ...]
    reversed_alignment_pairs: tuple[tuple[int, int], ...]
    pairwise_translation_rms_m: tuple[tuple[float, ...], ...]
    pairwise_translation_max_m: tuple[tuple[float, ...], ...]
    pairwise_translation_median_m: tuple[tuple[float, ...], ...]
    pairwise_translation_inlier_fractions: tuple[tuple[float, ...], ...]
    pairwise_translation_overlap_fractions: tuple[tuple[float, ...], ...]
    exclusive_work_fractions: tuple[float, ...]
    pairwise_potential_contact_counts: tuple[tuple[int, ...], ...]
    failure_reasons: tuple[str, ...]

    def as_solver_metadata(self) -> dict[str, object]:
        """Return flat metadata whose values remain immutable after a shallow copy."""
        return {
            "cooperation_geometry_preflight_admitted": self.geometry_preflight_admitted,
            "cooperation_translated_similar_pairs": self.translated_similar_pairs,
            "cooperation_rigid_shape_similar_pairs": self.rigid_shape_similar_pairs,
            "cooperation_reversed_alignment_pairs": self.reversed_alignment_pairs,
            "cooperation_pairwise_translation_rms_m": self.pairwise_translation_rms_m,
            "cooperation_pairwise_translation_max_m": self.pairwise_translation_max_m,
            "cooperation_pairwise_translation_median_m": self.pairwise_translation_median_m,
            "cooperation_pairwise_translation_inlier_fractions": (
                self.pairwise_translation_inlier_fractions
            ),
            "cooperation_pairwise_translation_overlap_fractions": (
                self.pairwise_translation_overlap_fractions
            ),
            "cooperation_exclusive_work_fractions": self.exclusive_work_fractions,
            "cooperation_pairwise_potential_contact_counts": (
                self.pairwise_potential_contact_counts
            ),
            "cooperation_failure_reasons": self.failure_reasons,
            "cooperation_sample_count": ROUTE_SAMPLE_COUNT,
            "cooperation_translation_rms_tolerance_m": (
                ROUTE_TRANSLATION_RMS_TOLERANCE_M
            ),
            "cooperation_translation_max_tolerance_m": (
                ROUTE_TRANSLATION_MAX_TOLERANCE_M
            ),
            "cooperation_translation_inlier_fraction_min": (
                ROUTE_TRANSLATION_INLIER_FRACTION_MIN
            ),
            "cooperation_translation_overlap_fraction_min": (
                ROUTE_TRANSLATION_OVERLAP_FRACTION_MIN
            ),
            "cooperation_translation_overlap_tolerance_m": (
                ROUTE_TRANSLATION_OVERLAP_TOLERANCE_M
            ),
            "cooperation_exclusive_work_tolerance_m": ROUTE_EXCLUSIVE_WORK_TOLERANCE_M,
            "cooperation_exclusive_work_fraction_min": ROUTE_EXCLUSIVE_WORK_FRACTION_MIN,
        }

    def as_dict(self) -> dict[str, object]:
        return {
            "geometry_preflight_admitted": self.geometry_preflight_admitted,
            "route_diversity": self.route_diversity,
            "coverage_decomposition": self.coverage_decomposition,
            "potential_contact_graph_connected": self.potential_contact_graph_connected,
            "translated_similar_pairs": [list(pair) for pair in self.translated_similar_pairs],
            "rigid_shape_similar_pairs": [
                list(pair) for pair in self.rigid_shape_similar_pairs
            ],
            "reversed_alignment_pairs": [list(pair) for pair in self.reversed_alignment_pairs],
            "pairwise_translation_rms_m": [list(row) for row in self.pairwise_translation_rms_m],
            "pairwise_translation_max_m": [list(row) for row in self.pairwise_translation_max_m],
            "pairwise_translation_median_m": [
                list(row) for row in self.pairwise_translation_median_m
            ],
            "pairwise_translation_inlier_fractions": [
                list(row) for row in self.pairwise_translation_inlier_fractions
            ],
            "pairwise_translation_overlap_fractions": [
                list(row) for row in self.pairwise_translation_overlap_fractions
            ],
            "exclusive_work_fractions": list(self.exclusive_work_fractions),
            "pairwise_potential_contact_counts": [
                list(row) for row in self.pairwise_potential_contact_counts
            ],
            "failure_reasons": list(self.failure_reasons),
            "sample_count": ROUTE_SAMPLE_COUNT,
            "translation_rms_tolerance_m": ROUTE_TRANSLATION_RMS_TOLERANCE_M,
            "translation_max_tolerance_m": ROUTE_TRANSLATION_MAX_TOLERANCE_M,
            "translation_inlier_fraction_min": ROUTE_TRANSLATION_INLIER_FRACTION_MIN,
            "translation_overlap_fraction_min": ROUTE_TRANSLATION_OVERLAP_FRACTION_MIN,
            "translation_overlap_tolerance_m": ROUTE_TRANSLATION_OVERLAP_TOLERANCE_M,
            "exclusive_work_tolerance_m": ROUTE_EXCLUSIVE_WORK_TOLERANCE_M,
            "exclusive_work_fraction_min": ROUTE_EXCLUSIVE_WORK_FRACTION_MIN,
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


def _translation_residual(
    first: tuple[Vec3, ...], second: tuple[Vec3, ...]
) -> tuple[float, float, float, float]:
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
    # A median translation makes the copied-route check robust to one small
    # detour: a local deviation cannot shift the alignment enough to evade it.
    offset = Vec3(
        statistics.median(item.x for item in offsets),
        statistics.median(item.y for item in offsets),
        statistics.median(item.z for item in offsets),
    )
    residuals = tuple(item.distance(offset) for item in offsets)
    return (
        math.sqrt(sum(value * value for value in residuals) / len(residuals)),
        max(residuals),
        statistics.median(residuals),
        sum(value <= ROUTE_TRANSLATION_RMS_TOLERANCE_M for value in residuals)
        / len(residuals),
    )


def _path_overlap(
    first: tuple[Vec3, ...], second: tuple[Vec3, ...]
) -> tuple[float, float, float]:
    """Measure symmetric overlap after aligning route starts by translation."""
    offset = Vec3(
        second[0].x - first[0].x,
        second[0].y - first[0].y,
        second[0].z - first[0].z,
    )
    aligned_second = tuple(
        Vec3(point.x - offset.x, point.y - offset.y, point.z - offset.z)
        for point in second
    )
    distances = tuple(
        min(point.distance(other) for other in aligned_second) for point in first
    ) + tuple(
        min(point.distance(other) for other in first) for point in aligned_second
    )
    return (
        statistics.median(distances),
        sum(value <= ROUTE_TRANSLATION_OVERLAP_TOLERANCE_M for value in distances)
        / len(distances),
        max(distances),
    )


def _rigid_shape_residual(
    first: tuple[Vec3, ...], second: tuple[Vec3, ...]
) -> tuple[float, float]:
    """Compare intrinsic path geometry, invariant to translation and rotation.

    Pairwise distances are unchanged by any rigid transform.  Mirrored copies
    are also rejected deliberately: assigning reflected copies of one sweep is
    still template duplication rather than role-complementary collaboration.
    """
    if len(first) != len(second):
        raise ValueError("route samples must have equal length")
    residuals = tuple(
        abs(first[left].distance(first[right]) - second[left].distance(second[right]))
        for left in range(len(first))
        for right in range(left + 1, len(first))
    )
    if not residuals:
        return 0.0, 0.0
    return (
        math.sqrt(sum(value * value for value in residuals) / len(residuals)),
        max(residuals),
    )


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
    episode: EpisodeSpec | PublicEpisodeSpec,
    catalogue: SceneCatalogue,
    agent_route_pose_ids: tuple[tuple[str, ...], ...],
) -> RouteCooperationAudit:
    """Audit public route geometry before time-aware execution admission.

    Similarity is tested after translation only. No rotation, scaling, target
    lookup, or evaluator-private information is allowed. Potential contacts
    intentionally ignore time and are diagnostic only; they are never used to
    assert that a team is coordinated or to admit a physical result.
    """
    routes = tuple(tuple(route) for route in agent_route_pose_ids)
    if len(routes) != episode.fleet_size:
        raise ValueError("cooperation audit requires one route per fleet member")
    if episode.fleet_size <= 1:
        return RouteCooperationAudit(
            geometry_preflight_admitted=True,
            route_diversity=True,
            coverage_decomposition=True,
            potential_contact_graph_connected=True,
            translated_similar_pairs=(),
            rigid_shape_similar_pairs=(),
            reversed_alignment_pairs=(),
            pairwise_translation_rms_m=(),
            pairwise_translation_max_m=(),
            pairwise_translation_median_m=(),
            pairwise_translation_inlier_fractions=(),
            pairwise_translation_overlap_fractions=(),
            exclusive_work_fractions=(1.0,),
            pairwise_potential_contact_counts=(),
            failure_reasons=(),
        )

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
    median_matrix = [[0.0 for _ in routes] for _ in routes]
    inlier_matrix = [[0.0 for _ in routes] for _ in routes]
    overlap_matrix = [[0.0 for _ in routes] for _ in routes]
    potential_contact_matrix = [[0 for _ in routes] for _ in routes]
    potential_contact_graph = [set() for _ in routes]
    similar_pairs: list[tuple[int, int]] = []
    rigid_shape_pairs: list[tuple[int, int]] = []
    reversed_pairs: list[tuple[int, int]] = []
    for first in range(len(routes)):
        for second in range(first + 1, len(routes)):
            forward = _translation_residual(samples[first], samples[second])
            reverse = _translation_residual(samples[first], tuple(reversed(samples[second])))
            if (forward[2], -forward[3], forward[0], forward[1]) <= (
                reverse[2],
                -reverse[3],
                reverse[0],
                reverse[1],
            ):
                rms, maximum, median, inlier_fraction = forward
            else:
                rms, maximum, median, inlier_fraction = reverse
                reversed_pairs.append((first, second))
            rms_matrix[first][second] = rms_matrix[second][first] = rms
            max_matrix[first][second] = max_matrix[second][first] = maximum
            median_matrix[first][second] = median_matrix[second][first] = median
            inlier_matrix[first][second] = inlier_matrix[second][first] = inlier_fraction
            overlap_forward = _path_overlap(samples[first], samples[second])
            overlap_reverse = _path_overlap(samples[first], tuple(reversed(samples[second])))
            overlap = max(
                (overlap_forward, overlap_reverse),
                key=lambda item: (item[1], -item[0], -item[2]),
            )
            overlap_matrix[first][second] = overlap_matrix[second][first] = overlap[1]
            copied_by_strict_alignment = (
                rms <= ROUTE_TRANSLATION_RMS_TOLERANCE_M
                and maximum <= ROUTE_TRANSLATION_MAX_TOLERANCE_M
            )
            copied_by_robust_alignment = (
                median <= ROUTE_TRANSLATION_RMS_TOLERANCE_M
                and inlier_fraction >= ROUTE_TRANSLATION_INLIER_FRACTION_MIN
            )
            copied_by_path_overlap = (
                overlap[0] <= ROUTE_TRANSLATION_OVERLAP_TOLERANCE_M
                and overlap[1] >= ROUTE_TRANSLATION_OVERLAP_FRACTION_MIN
            )
            if (
                copied_by_strict_alignment
                or copied_by_robust_alignment
                or copied_by_path_overlap
            ):
                similar_pairs.append((first, second))
                reasons.append(f"translated_similar_routes:{first}-{second}")
            rigid_forward = _rigid_shape_residual(samples[first], samples[second])
            rigid_reverse = _rigid_shape_residual(
                samples[first], tuple(reversed(samples[second]))
            )
            rigid_rms, rigid_max = min(
                (rigid_forward, rigid_reverse), key=lambda item: (item[0], item[1])
            )
            if (
                len(routes[first]) >= 2
                and len(routes[second]) >= 2
                and rigid_rms <= ROUTE_TRANSLATION_RMS_TOLERANCE_M
                and rigid_max <= ROUTE_TRANSLATION_MAX_TOLERANCE_M
            ):
                rigid_shape_pairs.append((first, second))
                reasons.append(f"rigid_shape_similar_routes:{first}-{second}")

            contacts = sum(
                point.distance(other) <= episode.communication_range_m
                for point in samples[first][1:]
                for other in samples[second][1:]
            )
            potential_contact_matrix[first][second] = potential_contact_matrix[second][
                first
            ] = contacts
            if contacts:
                potential_contact_graph[first].add(second)
                potential_contact_graph[second].add(first)

    potential_contact_graph_connected = _connected(tuple(potential_contact_graph))
    coverage_decomposition = True
    exclusive_work_fractions: list[float] = []
    for index, path in enumerate(paths):
        # Coverage work is the commanded sensing waypoint set, not transit from
        # the start. Two agents converging on the same waypoint therefore do
        # not receive exclusive-work credit merely because their approaches
        # differ.
        own_work = path[1:]
        other_work = tuple(
            point
            for other_index, other_path in enumerate(paths)
            if other_index != index
            for point in other_path[1:]
        )
        exclusive_fraction = (
            sum(
                all(
                    point.distance(other) > ROUTE_EXCLUSIVE_WORK_TOLERANCE_M
                    for other in other_work
                )
                for point in own_work
            )
            / len(own_work)
            if own_work
            else 0.0
        )
        exclusive_work_fractions.append(exclusive_fraction)
        if exclusive_fraction < ROUTE_EXCLUSIVE_WORK_FRACTION_MIN:
            coverage_decomposition = False
            reasons.append(f"insufficient_exclusive_route_work:{index}")
    route_diversity = (
        not similar_pairs
        and not rigid_shape_pairs
        and not any(not route for route in routes)
    )
    return RouteCooperationAudit(
        geometry_preflight_admitted=(
            route_diversity
            and coverage_decomposition
            and not reasons
        ),
        route_diversity=route_diversity,
        coverage_decomposition=coverage_decomposition,
        potential_contact_graph_connected=potential_contact_graph_connected,
        translated_similar_pairs=tuple(similar_pairs),
        rigid_shape_similar_pairs=tuple(rigid_shape_pairs),
        reversed_alignment_pairs=tuple(reversed_pairs),
        pairwise_translation_rms_m=tuple(tuple(row) for row in rms_matrix),
        pairwise_translation_max_m=tuple(tuple(row) for row in max_matrix),
        pairwise_translation_median_m=tuple(tuple(row) for row in median_matrix),
        pairwise_translation_inlier_fractions=tuple(tuple(row) for row in inlier_matrix),
        pairwise_translation_overlap_fractions=tuple(tuple(row) for row in overlap_matrix),
        exclusive_work_fractions=tuple(exclusive_work_fractions),
        pairwise_potential_contact_counts=tuple(
            tuple(row) for row in potential_contact_matrix
        ),
        failure_reasons=tuple(dict.fromkeys(reasons)),
    )
