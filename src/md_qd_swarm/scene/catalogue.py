"""Small CPU representation of the frozen Rivermark City-Lite support geometry."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

from ..contracts import Vec3, ViewPose


@dataclass(frozen=True, slots=True)
class SupportSite:
    site_id: str
    region: str
    structure_type: str
    center: Vec3
    radius_m: float
    height_m: float
    occupancy: float = 0.25

    def __post_init__(self) -> None:
        if not self.site_id or not self.region or not self.structure_type:
            raise ValueError("support-site ID, region, and structure type must be non-empty")
        for name in ("radius_m", "height_m", "occupancy"):
            value = float(getattr(self, name))
            object.__setattr__(self, name, 0.0 if value == 0.0 else value)
        if not math.isfinite(self.radius_m) or self.radius_m <= 0.0:
            raise ValueError("support-site radius must be finite and positive")
        if not math.isfinite(self.height_m) or self.height_m <= 0.0:
            raise ValueError("support-site height must be finite and positive")
        if not math.isfinite(self.occupancy) or not 0.0 <= self.occupancy <= 1.0:
            raise ValueError("support-site occupancy must be finite and in [0, 1]")


@dataclass(frozen=True, slots=True)
class SceneCatalogue:
    scene_id: str
    layout_hash: str
    overlay_hash: str
    support_sites: tuple[SupportSite, ...]
    viewposes: tuple[ViewPose, ...]
    geometry_evidence_kind: str = "cpu-cylinder-ray-v2"
    bounds_min: Vec3 = Vec3(-30.0, -30.0, 0.0)
    bounds_max: Vec3 = Vec3(30.0, 30.0, 20.0)

    def __post_init__(self) -> None:
        if not self.scene_id or not self.layout_hash or not self.overlay_hash:
            raise ValueError("scene identity fields must be non-empty")
        if not self.geometry_evidence_kind:
            raise ValueError("geometry_evidence_kind must be non-empty")
        object.__setattr__(self, "support_sites", tuple(self.support_sites))
        object.__setattr__(self, "viewposes", tuple(self.viewposes))
        if not self.support_sites or not self.viewposes:
            raise ValueError("scene catalogue requires support sites and ViewPoses")
        site_ids = tuple(site.site_id for site in self.support_sites)
        pose_ids = tuple(pose.pose_id for pose in self.viewposes)
        if len(set(site_ids)) != len(site_ids):
            raise ValueError("support-site IDs must be unique")
        if len(set(pose_ids)) != len(pose_ids):
            raise ValueError("ViewPose IDs must be unique")
        if not (
            self.bounds_min.x < self.bounds_max.x
            and self.bounds_min.y < self.bounds_max.y
            and self.bounds_min.z < self.bounds_max.z
        ):
            raise ValueError("scene bounds must have positive extent in all dimensions")

    def legal_viewposes(self) -> tuple[ViewPose, ...]:
        return tuple(pose for pose in self.viewposes if pose.legal)

    def nearest_support(self, point: Vec3) -> tuple[SupportSite, float]:
        site, distance = min(
            ((site, site.center.distance(point)) for site in self.support_sites),
            key=lambda item: item[1],
        )
        return site, distance

    @staticmethod
    def support_surface_clearance(site: SupportSite, point: Vec3) -> float:
        """Signed Euclidean clearance from a finite cylindrical support surface."""
        radial = math.hypot(point.x - site.center.x, point.y - site.center.y) - site.radius_m
        vertical = abs(point.z - site.center.z) - site.height_m / 2.0
        if radial <= 0.0 and vertical <= 0.0:
            return -min(-radial, -vertical)
        if radial <= 0.0:
            return vertical
        if vertical <= 0.0:
            return radial
        return math.hypot(radial, vertical)

    def nearest_support_surface(self, point: Vec3) -> tuple[SupportSite, float]:
        return min(
            ((site, self.support_surface_clearance(site, point)) for site in self.support_sites),
            key=lambda item: item[1],
        )

    def local_structural_occupancy(self, point: Vec3, probe_radius_m: float = 8.0) -> float:
        """Geometry-derived fixture proxy for nearby occupied structure.

        Native catalogues must replace this bounded proxy with mesh/voxel evidence and
        identify that source through ``geometry_evidence_kind``.
        """
        if not math.isfinite(probe_radius_m) or probe_radius_m <= 0.0:
            raise ValueError("probe_radius_m must be finite and positive")
        remaining_open_fraction = 1.0
        for site in self.support_sites:
            clearance = max(0.0, self.support_surface_clearance(site, point))
            proximity = max(0.0, 1.0 - clearance / probe_radius_m)
            contribution = min(1.0, site.occupancy * proximity)
            remaining_open_fraction *= 1.0 - contribution
        return min(1.0, max(0.0, 1.0 - remaining_open_fraction))

    def line_of_sight_clear(self, origin: Vec3, target: Vec3) -> bool:
        """Conservative CPU ray test against support-site cylinders.

        Native Isaac validation must replace this approximation with rendered
        depth/raycast evidence. The fixture nevertheless rejects targets that
        are hidden behind an occupied support site instead of treating range
        alone as visibility.
        """
        for site in self.support_sites:
            dx = target.x - origin.x
            dy = target.y - origin.y
            length_sq = dx * dx + dy * dy
            if length_sq == 0.0:
                closest_t = 0.0
            else:
                closest_t = (
                    (site.center.x - origin.x) * dx + (site.center.y - origin.y) * dy
                ) / length_sq
                closest_t = max(0.0, min(1.0, closest_t))
            closest_x = origin.x + closest_t * dx
            closest_y = origin.y + closest_t * dy
            horizontal_distance = math.hypot(closest_x - site.center.x, closest_y - site.center.y)
            z_at_closest = origin.z + closest_t * (target.z - origin.z)
            bottom = site.center.z - site.height_m / 2.0
            top = site.center.z + site.height_m / 2.0
            if horizontal_distance < site.radius_m and bottom <= z_at_closest <= top:
                return False
        return True

    def as_dict(self) -> dict:
        return {
            "scene_id": self.scene_id,
            "layout_hash": self.layout_hash,
            "overlay_hash": self.overlay_hash,
            "geometry_evidence_kind": self.geometry_evidence_kind,
            "bounds_min": self.bounds_min.as_tuple(),
            "bounds_max": self.bounds_max.as_tuple(),
            "support_sites": [
                {
                    "site_id": s.site_id,
                    "region": s.region,
                    "structure_type": s.structure_type,
                    "center": s.center.as_tuple(),
                    "radius_m": s.radius_m,
                    "height_m": s.height_m,
                    "occupancy": s.occupancy,
                }
                for s in self.support_sites
            ],
            "viewposes": [
                {
                    "pose_id": p.pose_id,
                    "position": p.position.as_tuple(),
                    "look_at": p.look_at.as_tuple(),
                    "region": p.region,
                    "altitude_band": p.altitude_band,
                    "legal": p.legal,
                }
                for p in self.viewposes
            ],
        }

    @property
    def content_hash(self) -> str:
        payload = json.dumps(
            self.as_dict(), sort_keys=True, separators=(",", ":")
        ).encode()
        return hashlib.sha256(payload).hexdigest()


def default_citylite_catalogue() -> SceneCatalogue:
    """Return a deterministic, genuinely 3-D SAR support catalogue."""
    sites: list[SupportSite] = []
    # The fixture deliberately contains different structural heights.  Target
    # generation uses each site's vertical envelope, so low rubble/alley
    # supports cannot receive high-rise targets by accident.
    for index, (region, x, y, centre_z, height_m) in enumerate(
        (
            ("north", -12.0, 10.0, 5.5, 11.0),
            ("east", 12.0, 10.0, 9.0, 18.0),
            ("south", 12.0, -10.0, 3.0, 6.0),
            ("west", -12.0, -10.0, 1.5, 3.0),
        )
    ):
        structure_type = ("facade", "roof", "alley", "rubble-edge")[index]
        sites.append(
            SupportSite(
                f"site-{index}",
                region,
                structure_type,
                Vec3(x, y, centre_z),
                2.2,
                height_m,
                0.22,
            )
        )

    poses: list[ViewPose] = []
    for site in sites:
        for band, z in enumerate((2.5, 6.5, 10.5, 14.5)):
            for angle_index in range(8):
                angle = angle_index * 3.141592653589793 / 4.0
                position = Vec3(
                    site.center.x + 7.5 * math.cos(angle),
                    site.center.y + 7.5 * math.sin(angle),
                    z,
                )
                poses.append(
                    ViewPose(
                        f"{site.site_id}-vp-{band}-{angle_index}",
                        position,
                        Vec3(site.center.x, site.center.y, z),
                        site.region,
                        band,
                    )
                )
    return SceneCatalogue(
        "rivermark-city-lite",
        "layout-citylite-v1",
        "overlay-sar-v2",
        tuple(sites),
        tuple(poses),
        "cpu-cylinder-ray-v2",
    )


def load_catalogue(path: str | Path) -> SceneCatalogue:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    sites = tuple(
        SupportSite(
            item["site_id"],
            item["region"],
            item["structure_type"],
            Vec3(*item["center"]),
            float(item["radius_m"]),
            float(item["height_m"]),
            float(item.get("occupancy", 0.22)),
        )
        for item in payload["support_sites"]
    )
    poses = tuple(
        ViewPose(
            item["pose_id"],
            Vec3(*item["position"]),
            Vec3(*item["look_at"]),
            item["region"],
            int(item["altitude_band"]),
            bool(item.get("legal", True)),
        )
        for item in payload["viewposes"]
    )
    return SceneCatalogue(
        payload["scene_id"],
        payload["layout_hash"],
        payload["overlay_hash"],
        sites,
        poses,
        payload.get("geometry_evidence_kind", "cpu-cylinder-ray-v2"),
        Vec3(*payload.get("bounds_min", (-30.0, -30.0, 0.0))),
        Vec3(*payload.get("bounds_max", (30.0, 30.0, 20.0))),
    )
