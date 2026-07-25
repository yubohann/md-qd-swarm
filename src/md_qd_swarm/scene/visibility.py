"""Shared CPU visibility evidence used by generation and N1 diagnostics."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..contracts import Vec3, VisibilityContract
from .catalogue import SceneCatalogue


def _azimuth_span_deg(point: Vec3, origins: tuple[Vec3, ...]) -> float:
    if len(origins) < 2:
        return 0.0
    angles = sorted(
        math.degrees(math.atan2(origin.y - point.y, origin.x - point.x)) % 360.0
        for origin in origins
    )
    gaps = [right - left for left, right in zip(angles, angles[1:], strict=False)]
    gaps.append(angles[0] + 360.0 - angles[-1])
    return 360.0 - max(gaps)


@dataclass(frozen=True, slots=True)
class VisibilityEvidence:
    eligible_pose_ids: tuple[str, ...]
    visible_pose_ids: tuple[str, ...]
    blocked_pose_ids: tuple[str, ...]
    occlusion_ratio: float
    visible_azimuth_span_deg: float
    nearest_witness_distance_m: float | None
    evidence_kind: str

    @property
    def difficulty_score(self) -> float:
        witness_term = 1.0 - min(1.0, len(self.visible_pose_ids) / 8.0)
        azimuth_term = 1.0 - min(1.0, self.visible_azimuth_span_deg / 180.0)
        return 0.55 * self.occlusion_ratio + 0.30 * witness_term + 0.15 * azimuth_term


def measure_visibility(
    point: Vec3,
    catalogue: SceneCatalogue,
    visibility: VisibilityContract,
) -> VisibilityEvidence:
    eligible = tuple(
        pose
        for pose in catalogue.legal_viewposes()
        if pose.visible_at_any_heading(point, visibility)
    )
    visible = tuple(
        pose for pose in eligible if catalogue.line_of_sight_clear(pose.position, point)
    )
    visible_ids = tuple(pose.pose_id for pose in visible)
    visible_id_set = set(visible_ids)
    eligible_ids = tuple(pose.pose_id for pose in eligible)
    blocked_ids = tuple(pose.pose_id for pose in eligible if pose.pose_id not in visible_id_set)
    occlusion_ratio = 0.0 if not eligible else len(blocked_ids) / len(eligible)
    nearest = min((pose.position.distance(point) for pose in visible), default=None)
    return VisibilityEvidence(
        eligible_ids,
        visible_ids,
        blocked_ids,
        occlusion_ratio,
        _azimuth_span_deg(point, tuple(pose.position for pose in visible)),
        nearest,
        catalogue.geometry_evidence_kind,
    )


def measure_generation_exposure(
    point: Vec3, catalogue: SceneCatalogue
) -> VisibilityEvidence:
    """Measure sensor-independent structural exposure for N0 generation.

    N0 must not be pre-filtered by an episode camera. Every legal public
    ViewPose is therefore an eligible geometric witness; only the frozen CPU
    line-of-sight approximation distinguishes visible from blocked poses. A
    native mesh/raycast implementation must replace this fixture evidence while
    keeping the same sensor-independent boundary.
    """
    eligible = catalogue.legal_viewposes()
    visible = tuple(
        pose for pose in eligible if catalogue.line_of_sight_clear(pose.position, point)
    )
    visible_ids = tuple(pose.pose_id for pose in visible)
    visible_id_set = set(visible_ids)
    eligible_ids = tuple(pose.pose_id for pose in eligible)
    blocked_ids = tuple(pose.pose_id for pose in eligible if pose.pose_id not in visible_id_set)
    occlusion_ratio = 0.0 if not eligible else len(blocked_ids) / len(eligible)
    nearest = min((pose.position.distance(point) for pose in visible), default=None)
    return VisibilityEvidence(
        eligible_ids,
        visible_ids,
        blocked_ids,
        occlusion_ratio,
        _azimuth_span_deg(point, tuple(pose.position for pose in visible)),
        nearest,
        f"{catalogue.geometry_evidence_kind}:generation-exposure-v1",
    )
