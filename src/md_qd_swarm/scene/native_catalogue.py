"""Target-free planning catalogue derived from a frozen native geometry scan."""

from __future__ import annotations

import math

from ..contracts import Vec3, ViewPose
from ..native_evidence import NativeBox, NativeGeometryScan
from .catalogue import SceneCatalogue, SupportSite


def _box_distance(point: Vec3, box: NativeBox) -> float:
    return math.sqrt(
        sum(
            max(box.minimum[axis] - value, 0.0, value - box.maximum[axis]) ** 2
            for axis, value in enumerate(point.as_tuple())
        )
    )


def _region(point: Vec3, centre: Vec3) -> str:
    dx, dy = point.x - centre.x, point.y - centre.y
    if abs(dx) > abs(dy):
        return "east" if dx >= 0.0 else "west"
    return "north" if dy >= 0.0 else "south"


def catalogue_from_native_scan(
    scan: NativeGeometryScan,
    *,
    obstacle_clearance_m: float = 0.75,
    view_standoff_m: float = 3.0,
    azimuth_count: int = 8,
) -> SceneCatalogue:
    """Build public planning poses from native AABBs without reading any target.

    The AABB-derived cylinders are conservative CPU planning proxies. Native
    raycast, guard, and physics execution remain authoritative for admission.
    """

    if not math.isfinite(obstacle_clearance_m) or obstacle_clearance_m <= 0.0:
        raise ValueError("obstacle_clearance_m must be finite and positive")
    if not math.isfinite(view_standoff_m) or view_standoff_m <= 0.0:
        raise ValueError("view_standoff_m must be finite and positive")
    if not isinstance(azimuth_count, int) or isinstance(azimuth_count, bool):
        raise ValueError("azimuth_count must be an integer")
    if azimuth_count < 4:
        raise ValueError("azimuth_count must be at least four")

    low = Vec3(*scan.bounds.minimum)
    high = Vec3(*scan.bounds.maximum)
    centre = Vec3(
        (low.x + high.x) / 2.0,
        (low.y + high.y) / 2.0,
        (low.z + high.z) / 2.0,
    )
    usable_vertical_span = high.z - low.z - 2.0 * obstacle_clearance_m
    if usable_vertical_span <= 0.0:
        raise ValueError("native flight bounds have no vertically usable planning volume")
    altitude_values = tuple(
        low.z + obstacle_clearance_m + usable_vertical_span * band / 3.0
        for band in range(4)
    )

    sites: list[SupportSite] = []
    poses: list[ViewPose] = []
    pose_geometry: set[tuple[float, ...]] = set()
    for domain in scan.domains:
        minimum, maximum = domain.geometry.minimum, domain.geometry.maximum
        domain_centre = Vec3(
            (minimum[0] + maximum[0]) / 2.0,
            (minimum[1] + maximum[1]) / 2.0,
            (minimum[2] + maximum[2]) / 2.0,
        )
        half_x = (maximum[0] - minimum[0]) / 2.0
        half_y = (maximum[1] - minimum[1]) / 2.0
        radius = max(0.5, math.hypot(half_x, half_y))
        region = _region(domain_centre, centre)
        sites.append(
            SupportSite(
                domain.domain_id,
                region,
                domain.structure_type,
                domain_centre,
                radius,
                max(0.5, maximum[2] - minimum[2]),
                domain.occupancy_fraction,
            )
        )
        ring_radius = radius + view_standoff_m
        for band, z_value in enumerate(altitude_values):
            for azimuth in range(azimuth_count):
                angle = 2.0 * math.pi * azimuth / azimuth_count
                position = Vec3(
                    domain_centre.x + ring_radius * math.cos(angle),
                    domain_centre.y + ring_radius * math.sin(angle),
                    z_value,
                )
                if not (
                    low.x + obstacle_clearance_m <= position.x <= high.x - obstacle_clearance_m
                    and low.y + obstacle_clearance_m
                    <= position.y
                    <= high.y - obstacle_clearance_m
                ):
                    continue
                if any(
                    _box_distance(position, protected) < obstacle_clearance_m
                    for protected in scan.protected_boxes
                ):
                    continue
                look_at = Vec3(domain_centre.x, domain_centre.y, z_value)
                geometry = (*position.as_tuple(), *look_at.as_tuple())
                key = tuple(round(value, 6) for value in geometry)
                if key in pose_geometry:
                    continue
                pose_geometry.add(key)
                poses.append(
                    ViewPose(
                        f"{domain.domain_id}-vp-{band}-{azimuth}",
                        position,
                        look_at,
                        region,
                        band,
                    )
                )

    occupied_bands = {pose.altitude_band for pose in poses}
    if len(poses) < 32 or len(occupied_bands) < 3:
        raise ValueError("native scan cannot supply a sufficiently 3-D public planning catalogue")
    return SceneCatalogue(
        scan.scene_id,
        scan.scan_sha256,
        scan.scene_content_sha256,
        tuple(sites),
        tuple(poses),
        "native-mesh-voxel-derived-planning-proxy",
        low,
        high,
    )
