"""Target-free local voxel belief and rolling joint-route candidates.

The method is never given the simulator collision mesh.  An evaluator-side
sensor adapter converts public depth images into world-frame rays, and this
module deterministically integrates only those rays.  Hidden search objects,
oracle reachability, and evaluator witnesses are outside this ABI.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import product
from typing import Literal, TypeAlias

from ..contracts import PublicEpisodeSpec
from ..method.qdr import (
    ONLINE_QD_FAMILIES,
    RealizedArchiveFeedback,
    RouteCandidate,
    realized_archive_feedback_digest,
)
from .probabilistic_frontier import FrontierViewpoint, PublicFrontierBelief

Cell: TypeAlias = tuple[int, int, int]
Point3: TypeAlias = tuple[float, float, float]
ONLINE_COORDINATION_PACKET_BYTES = 512
ONLINE_CANDIDATE_GENERATOR_ID = "online-public-belief-joint-route-v3"
HorizonEndpointMode = Literal["return-to-horizon-start", "rolling-frontier"]


class OnlineCandidatePoolUnavailable(ValueError):
    """A fixed-budget candidate pool cannot be produced from public belief."""

    def __init__(self, reason: str, diagnostics: dict[str, object]) -> None:
        self.reason = reason
        self.diagnostics = dict(diagnostics)
        super().__init__(
            reason
            + "; diagnostics="
            + json.dumps(self.diagnostics, sort_keys=True, separators=(",", ":"))
        )


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _point(value: tuple[float, float, float], label: str) -> Point3:
    if len(value) != 3:
        raise ValueError(f"{label} must contain three coordinates")
    resolved = tuple(float(item) for item in value)
    if any(not math.isfinite(item) for item in resolved):
        raise ValueError(f"{label} must contain finite coordinates")
    return resolved


def _distance(first: Point3, second: Point3) -> float:
    return math.dist(first, second)


@dataclass(frozen=True, slots=True)
class PublicDepthRay:
    """One world-frame depth ray derived from a public sensor pixel."""

    direction_w: Point3
    distance_m: float
    hit: bool

    def __post_init__(self) -> None:
        direction = _point(self.direction_w, "depth-ray direction")
        norm = math.sqrt(sum(value * value for value in direction))
        if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1.0e-5):
            raise ValueError("depth-ray direction must be unit length")
        distance_m = float(self.distance_m)
        if not math.isfinite(distance_m) or distance_m <= 0.0:
            raise ValueError("depth-ray distance must be finite and positive")
        if not isinstance(self.hit, bool):
            raise ValueError("depth-ray hit flag must be boolean")
        object.__setattr__(self, "direction_w", direction)
        object.__setattr__(self, "distance_m", distance_m)


@dataclass(frozen=True, slots=True)
class PublicDepthRayBatch:
    """Content-addressed public depth evidence from one vehicle and frame."""

    agent_index: int
    timestamp_ns: int
    origin_w_m: Point3
    frame_sha256: str
    rays: tuple[PublicDepthRay, ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.agent_index, int)
            or isinstance(self.agent_index, bool)
            or self.agent_index < 0
        ):
            raise ValueError("depth-ray agent index must be non-negative")
        if (
            not isinstance(self.timestamp_ns, int)
            or isinstance(self.timestamp_ns, bool)
            or self.timestamp_ns < 0
        ):
            raise ValueError("depth-ray timestamp must be non-negative")
        if not _is_sha256(self.frame_sha256):
            raise ValueError("depth-ray batch requires a frame SHA-256")
        object.__setattr__(self, "origin_w_m", _point(self.origin_w_m, "ray origin"))
        object.__setattr__(self, "rays", tuple(self.rays))
        if not self.rays:
            raise ValueError("depth-ray batch cannot be empty")

    @property
    def digest(self) -> str:
        return _canonical_sha256(asdict(self))


@dataclass(frozen=True, slots=True)
class LocalVoxelMapConfig:
    bounds_min_w_m: Point3
    bounds_max_w_m: Point3
    voxel_size_m: float = 1.0
    maximum_ray_range_m: float = 14.0
    minimum_viewpoint_clearance_m: float = 1.0
    maximum_viewpoints: int = 128
    information_radius_cells: int = 2
    hit_probability: float = 0.7
    miss_probability: float = 0.4
    occupied_probability_threshold: float = 0.5

    def __post_init__(self) -> None:
        lower = _point(self.bounds_min_w_m, "voxel lower bound")
        upper = _point(self.bounds_max_w_m, "voxel upper bound")
        if any(low >= high for low, high in zip(lower, upper, strict=True)):
            raise ValueError("voxel bounds must have positive extent")
        object.__setattr__(self, "bounds_min_w_m", lower)
        object.__setattr__(self, "bounds_max_w_m", upper)
        for name in (
            "voxel_size_m",
            "maximum_ray_range_m",
            "minimum_viewpoint_clearance_m",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)
        for name in ("maximum_viewpoints", "information_radius_cells"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "hit_probability",
            "miss_probability",
            "occupied_probability_threshold",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be a finite open probability")
            object.__setattr__(self, name, value)
        if self.hit_probability <= 0.5:
            raise ValueError("hit_probability must provide positive occupancy evidence")
        if self.miss_probability >= 0.5:
            raise ValueError("miss_probability must provide negative occupancy evidence")

    @property
    def digest(self) -> str:
        return _canonical_sha256(asdict(self))


@dataclass(frozen=True, slots=True)
class OnlineViewPose:
    pose_id: str
    position_w_m: Point3
    look_at_w_m: Point3
    altitude_band: int
    expected_information_gain: float
    source_frontier_cell: Cell
    viewpoint_kind: str = "frontier"

    def __post_init__(self) -> None:
        if not self.pose_id:
            raise ValueError("online ViewPose ID cannot be empty")
        object.__setattr__(self, "position_w_m", _point(self.position_w_m, "ViewPose"))
        object.__setattr__(self, "look_at_w_m", _point(self.look_at_w_m, "look-at"))
        if self.position_w_m == self.look_at_w_m:
            raise ValueError("online ViewPose requires a nonzero viewing direction")
        if (
            not isinstance(self.altitude_band, int)
            or isinstance(self.altitude_band, bool)
            or self.altitude_band < 0
        ):
            raise ValueError("online altitude band must be non-negative")
        if self.viewpoint_kind not in ("frontier", "transit", "start", "hold"):
            raise ValueError("online ViewPose kind must be frontier, transit, start, or hold")
        gain = float(self.expected_information_gain)
        if not math.isfinite(gain) or gain < 0.0:
            raise ValueError("online information gain must be finite and non-negative")
        if self.viewpoint_kind == "frontier" and gain <= 0.0:
            raise ValueError("online frontier information gain must be positive")
        if self.viewpoint_kind != "frontier" and gain != 0.0:
            raise ValueError("online transit/start/hold poses cannot claim information gain")
        object.__setattr__(self, "expected_information_gain", gain)

    @property
    def heading_deg(self) -> float:
        dx = self.look_at_w_m[0] - self.position_w_m[0]
        dy = self.look_at_w_m[1] - self.position_w_m[1]
        return math.degrees(math.atan2(dy, dx)) % 360.0


@dataclass(frozen=True, slots=True)
class PublicLocalMapState:
    config_sha256: str
    source_batch_sha256: tuple[str, ...]
    observed_at_ns: int
    free_cells: tuple[Cell, ...]
    occupied_cells: tuple[Cell, ...]
    frontier_cells: tuple[Cell, ...]
    viewpoints: tuple[OnlineViewPose, ...]
    evidence_sha256: str

    def __post_init__(self) -> None:
        if not _is_sha256(self.config_sha256) or not _is_sha256(self.evidence_sha256):
            raise ValueError("local map state requires valid evidence digests")
        if not self.source_batch_sha256 or any(
            not _is_sha256(item) for item in self.source_batch_sha256
        ):
            raise ValueError("local map state requires source batch digests")
        if tuple(sorted(self.source_batch_sha256)) != self.source_batch_sha256:
            raise ValueError("local map source digests must be canonically ordered")
        if self.observed_at_ns < 0:
            raise ValueError("local map timestamp must be non-negative")
        for name in ("free_cells", "occupied_cells", "frontier_cells"):
            values = tuple(getattr(self, name))
            if tuple(sorted(set(values))) != values:
                raise ValueError(f"{name} must be unique and canonically ordered")
            object.__setattr__(self, name, values)
        if set(self.free_cells) & set(self.occupied_cells):
            raise ValueError("free and occupied voxel evidence cannot overlap")
        if not set(self.frontier_cells) <= set(self.free_cells):
            raise ValueError("frontiers must be observed-free cells")
        object.__setattr__(self, "viewpoints", tuple(self.viewpoints))
        if not self.viewpoints:
            raise ValueError("local map state requires at least one safe frontier ViewPose")
        pose_ids = tuple(row.pose_id for row in self.viewpoints)
        if len(set(pose_ids)) != len(pose_ids):
            raise ValueError("online ViewPose IDs must be unique")

    @property
    def digest(self) -> str:
        return _canonical_sha256(asdict(self))

    @property
    def belief_entropy(self) -> float:
        observed = len(self.free_cells) + len(self.occupied_cells)
        frontier_pressure = len(self.frontier_cells) / max(1, observed)
        return min(1.0, frontier_pressure)

    def as_frontier_belief(self) -> PublicFrontierBelief:
        return PublicFrontierBelief(
            map_state_sha256=self.digest,
            observed_at_s=self.observed_at_ns / 1_000_000_000.0,
            viewpoints=tuple(
                FrontierViewpoint(row.pose_id, row.expected_information_gain)
                for row in self.viewpoints
            ),
        )


@dataclass(frozen=True, slots=True)
class PublicAgentState:
    agent_index: int
    start_pose_id: str
    position_w_m: Point3

    def __post_init__(self) -> None:
        if (
            not isinstance(self.agent_index, int)
            or isinstance(self.agent_index, bool)
            or self.agent_index < 0
        ):
            raise ValueError("agent index must be non-negative")
        if not self.start_pose_id:
            raise ValueError("agent state requires a public start pose ID")
        object.__setattr__(self, "position_w_m", _point(self.position_w_m, "agent position"))


@dataclass(frozen=True, slots=True)
class OnlineCandidateConfig:
    candidate_count: int = 32
    waypoints_per_agent: int = 2
    cruise_speed_mps: float = 1.0
    acceleration_mps2: float = 0.35
    waypoint_settle_time_s: float = 0.25
    waypoint_arrival_tolerance_m: float = 0.35
    dwell_time_s: float = 1.0
    selection_window: int = 24
    timing_model_id: str = "stop-to-stop-trapezoidal-v1"
    endpoint_mode: HorizonEndpointMode = "return-to-horizon-start"

    def __post_init__(self) -> None:
        for name in ("candidate_count", "waypoints_per_agent", "selection_window"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "cruise_speed_mps",
            "acceleration_mps2",
            "waypoint_arrival_tolerance_m",
            "dwell_time_s",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)
        settle = float(self.waypoint_settle_time_s)
        if not math.isfinite(settle) or settle < 0.0:
            raise ValueError("waypoint_settle_time_s must be finite and non-negative")
        object.__setattr__(self, "waypoint_settle_time_s", settle)
        if self.timing_model_id != "stop-to-stop-trapezoidal-v1":
            raise ValueError("unsupported online motion timing model")
        if self.endpoint_mode not in {
            "return-to-horizon-start",
            "rolling-frontier",
        }:
            raise ValueError("unsupported online horizon endpoint mode")

    @property
    def digest(self) -> str:
        return _canonical_sha256(asdict(self))


@dataclass(frozen=True, slots=True)
class OnlineCandidateBundle:
    map_state_sha256: str
    config_sha256: str
    candidates: tuple[RouteCandidate, ...]
    pose_table: tuple[OnlineViewPose, ...]
    archive_feedback_sha256: str | None = None
    family_schedule: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not _is_sha256(self.map_state_sha256) or not _is_sha256(self.config_sha256):
            raise ValueError("online candidate bundle requires map/config digests")
        object.__setattr__(self, "candidates", tuple(self.candidates))
        object.__setattr__(self, "pose_table", tuple(self.pose_table))
        object.__setattr__(self, "family_schedule", tuple(self.family_schedule))
        if not self.candidates or not self.pose_table:
            raise ValueError("online candidate bundle cannot be empty")
        if self.archive_feedback_sha256 is not None and not _is_sha256(
            self.archive_feedback_sha256
        ):
            raise ValueError("online candidate bundle feedback digest is invalid")
        if self.family_schedule and (
            len(self.family_schedule) != len(self.candidates)
            or any(family not in ONLINE_QD_FAMILIES for family in self.family_schedule)
        ):
            raise ValueError("online candidate bundle family schedule is invalid")
        known = {row.pose_id for row in self.pose_table}
        if any(
            pose_id not in known
            for candidate in self.candidates
            for route in candidate.agent_route_pose_ids
            for pose_id in route
        ):
            raise ValueError("online route references an unbound temporary ViewPose")

    @property
    def digest(self) -> str:
        return _canonical_sha256(
            {
                "map_state_sha256": self.map_state_sha256,
                "config_sha256": self.config_sha256,
                "candidate_sha256": [row.digest() for row in self.candidates],
                "pose_table": [asdict(row) for row in self.pose_table],
                "archive_feedback_sha256": self.archive_feedback_sha256,
                "family_schedule": self.family_schedule,
            }
        )


_NEIGHBOURS: tuple[Cell, ...] = (
    (-1, 0, 0),
    (1, 0, 0),
    (0, -1, 0),
    (0, 1, 0),
    (0, 0, -1),
    (0, 0, 1),
)

_PATH_NEIGHBOURS: tuple[Cell, ...] = tuple(
    offset for offset in product((-1, 0, 1), repeat=3) if offset != (0, 0, 0)
)


def _cell(point_w_m: Point3, config: LocalVoxelMapConfig) -> Cell:
    return tuple(
        math.floor((coordinate - lower) / config.voxel_size_m)
        for coordinate, lower in zip(point_w_m, config.bounds_min_w_m, strict=True)
    )  # type: ignore[return-value]


def _shape(config: LocalVoxelMapConfig) -> Cell:
    return tuple(
        math.ceil((upper - lower) / config.voxel_size_m)
        for lower, upper in zip(config.bounds_min_w_m, config.bounds_max_w_m, strict=True)
    )  # type: ignore[return-value]


def _inside(cell: Cell, shape: Cell) -> bool:
    return all(0 <= value < limit for value, limit in zip(cell, shape, strict=True))


def _centre(cell: Cell, config: LocalVoxelMapConfig) -> Point3:
    return tuple(
        0.5
        * (
            lower
            + index * config.voxel_size_m
            + min(lower + (index + 1) * config.voxel_size_m, upper)
        )
        for lower, upper, index in zip(
            config.bounds_min_w_m,
            config.bounds_max_w_m,
            cell,
            strict=True,
        )
    )  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class PublicSegmentAssessment:
    observed_free: bool
    minimum_obstacle_centre_clearance_m: float | None
    clearance_satisfied: bool

    @property
    def admitted(self) -> bool:
        return self.observed_free and self.clearance_satisfied


def assess_public_segment(
    first: Point3,
    second: Point3,
    *,
    known_free_cells: frozenset[Cell],
    occupied_centres_w_m: tuple[Point3, ...],
    config: LocalVoxelMapConfig,
    minimum_clearance_m: float | None = None,
) -> PublicSegmentAssessment:
    """Apply the same continuous public-belief clearance test in planning and N3.

    ``minimum_clearance_m`` is used for a rolling-horizon terminal pose.  A
    physical controller may finish within the configured arrival tolerance of
    that pose, so merely meeting the nominal clearance at the commanded point
    can strand the next horizon inside the public-belief safety margin.
    """

    required_clearance = (
        config.minimum_viewpoint_clearance_m
        if minimum_clearance_m is None
        else float(minimum_clearance_m)
    )
    if not math.isfinite(required_clearance) or required_clearance <= 0.0:
        raise ValueError("minimum clearance must be finite and positive")

    distance = _distance(first, second)
    sample_count = max(1, math.ceil(distance / (0.25 * config.voxel_size_m)))
    samples = tuple(
        tuple(
            start + (end - start) * index / sample_count
            for start, end in zip(first, second, strict=True)
        )
        for index in range(sample_count + 1)
    )
    observed_free = all(_cell(point, config) in known_free_cells for point in samples)
    minimum_clearance = (
        min(_distance(point, obstacle) for point in samples for obstacle in occupied_centres_w_m)
        if occupied_centres_w_m
        else None
    )
    clearance_satisfied = (
        minimum_clearance is None
        or minimum_clearance + 1.0e-9 >= required_clearance
    )
    return PublicSegmentAssessment(
        observed_free=observed_free,
        minimum_obstacle_centre_clearance_m=minimum_clearance,
        clearance_satisfied=clearance_satisfied,
    )


def rolling_terminal_clearance_m(
    map_config: LocalVoxelMapConfig,
    candidate_config: OnlineCandidateConfig,
) -> float:
    """Return the clearance required at a rolling-horizon endpoint.

    The extra reserve is not a relaxed safety threshold.  It is the maximum
    admitted position error at a settled waypoint, so the actual terminal pose
    still satisfies ``minimum_viewpoint_clearance_m`` by the triangle
    inequality.  Generator and N3 both call this function.
    """

    return (
        map_config.minimum_viewpoint_clearance_m
        + candidate_config.waypoint_arrival_tolerance_m
    )


def _unknown_neighbours(cell: Cell, observed: set[Cell], shape: Cell) -> tuple[Cell, ...]:
    return tuple(
        neighbour
        for delta in _NEIGHBOURS
        if _inside(
            neighbour := tuple(value + offset for value, offset in zip(cell, delta, strict=True)),  # type: ignore[arg-type]
            shape,
        )
        and neighbour not in observed
    )


def _information_gain(
    cell: Cell,
    observed: set[Cell],
    shape: Cell,
    radius: int,
) -> int:
    return sum(
        1
        for dx, dy, dz in product(range(-radius, radius + 1), repeat=3)
        if abs(dx) + abs(dy) + abs(dz) <= radius
        and _inside(candidate := (cell[0] + dx, cell[1] + dy, cell[2] + dz), shape)
        and candidate not in observed
    )


def build_public_local_map_state(
    batches: tuple[PublicDepthRayBatch, ...],
    *,
    config: LocalVoxelMapConfig,
) -> PublicLocalMapState:
    """Fuse public rays into a deterministic local map and safe frontiers."""

    batches = tuple(batches)
    if not batches:
        raise ValueError("local map integration requires at least one depth batch")
    if len({batch.digest for batch in batches}) != len(batches):
        raise ValueError("duplicate depth evidence cannot be fused twice")
    shape = _shape(config)
    free_evidence: Counter[Cell] = Counter()
    hit_evidence: Counter[Cell] = Counter()
    for batch in sorted(batches, key=lambda item: item.digest):
        for ray in sorted(batch.rays, key=lambda item: repr(asdict(item))):
            distance_m = min(ray.distance_m, config.maximum_ray_range_m)
            endpoint = tuple(
                origin + direction * distance_m
                for origin, direction in zip(batch.origin_w_m, ray.direction_w, strict=True)
            )
            sample_count = max(1, math.ceil(distance_m / (0.5 * config.voxel_size_m)))
            samples = tuple(
                tuple(
                    origin + (end - origin) * step / sample_count
                    for origin, end in zip(batch.origin_w_m, endpoint, strict=True)
                )
                for step in range(sample_count + 1)
            )
            endpoint_cell = _cell(endpoint, config)
            cells = tuple(dict.fromkeys(_cell(sample, config) for sample in samples))
            cells = tuple(cell for cell in cells if _inside(cell, shape))
            endpoint_is_hit = (
                ray.hit
                and ray.distance_m <= config.maximum_ray_range_m
                and _inside(endpoint_cell, shape)
            )
            free_evidence.update(cells[:-1] if endpoint_is_hit else cells)
            if endpoint_is_hit:
                hit_evidence[endpoint_cell] += 1
    observed = set(free_evidence) | set(hit_evidence)
    hit_log_odds = math.log(config.hit_probability / (1.0 - config.hit_probability))
    miss_log_odds = math.log(config.miss_probability / (1.0 - config.miss_probability))
    threshold_log_odds = math.log(
        config.occupied_probability_threshold / (1.0 - config.occupied_probability_threshold)
    )
    occupied = {
        cell
        for cell in observed
        if hit_evidence[cell] > 0
        and hit_evidence[cell] * hit_log_odds + free_evidence[cell] * miss_log_odds
        >= threshold_log_odds
    }
    free = observed - occupied
    frontier = {cell for cell in free if _unknown_neighbours(cell, observed, shape)}
    safe_frontier = {
        cell
        for cell in frontier
        if all(
            _distance(_centre(cell, config), _centre(obstacle, config))
            >= config.minimum_viewpoint_clearance_m
            for obstacle in occupied
        )
    }
    ranked = sorted(
        (
            _information_gain(
                cell,
                observed,
                shape,
                config.information_radius_cells,
            ),
            cell,
        )
        for cell in safe_frontier
    )
    ranked.reverse()
    ranked = ranked[: config.maximum_viewpoints]
    if not ranked:
        raise ValueError("public depth evidence produced no safe frontier")
    evidence = {
        "config_sha256": config.digest,
        "source_batch_sha256": sorted(batch.digest for batch in batches),
        "free_cells": sorted(free),
        "occupied_cells": sorted(occupied),
        "frontier_cells": sorted(frontier),
    }
    evidence_sha256 = _canonical_sha256(evidence)
    z_count = shape[2]
    viewpoints: list[OnlineViewPose] = []
    for gain, cell in ranked:
        unknown = _unknown_neighbours(cell, observed, shape)
        position = _centre(cell, config)
        # A symmetric unknown neighbourhood can have its centroid exactly at
        # the free cell centre.  Bind the heading to one deterministic unknown
        # neighbour so every generated observation pose has a real direction.
        look_at = _centre(min(unknown), config)
        viewpoints.append(
            OnlineViewPose(
                pose_id=f"online-{evidence_sha256[:12]}-{cell[0]}-{cell[1]}-{cell[2]}",
                position_w_m=position,
                look_at_w_m=look_at,
                altitude_band=min(3, max(0, 4 * cell[2] // max(1, z_count))),
                expected_information_gain=float(max(1, gain)),
                source_frontier_cell=cell,
            )
        )
    return PublicLocalMapState(
        config_sha256=config.digest,
        source_batch_sha256=tuple(sorted(batch.digest for batch in batches)),
        observed_at_ns=max(batch.timestamp_ns for batch in batches),
        free_cells=tuple(sorted(free)),
        occupied_cells=tuple(sorted(occupied)),
        frontier_cells=tuple(sorted(frontier)),
        viewpoints=tuple(viewpoints),
        evidence_sha256=evidence_sha256,
    )


def audit_public_cell_evidence(
    batches: tuple[PublicDepthRayBatch, ...],
    *,
    config: LocalVoxelMapConfig,
    query_points_w_m: tuple[Point3, ...],
) -> tuple[dict[str, object], ...]:
    """Explain hit/free evidence for selected cells without changing map fusion."""

    batches = tuple(batches)
    query_points = tuple(_point(point, "cell-evidence query point") for point in query_points_w_m)
    shape = _shape(config)
    rows: list[dict[str, object]] = []
    for query_index, query_point in enumerate(query_points):
        query_cell = _cell(query_point, config)
        hit_distances: list[float] = []
        hit_source_agents: set[int] = set()
        free_traversal_count = 0
        origin_count = 0
        for batch in batches:
            if _cell(batch.origin_w_m, config) == query_cell:
                origin_count += 1
            for ray in batch.rays:
                distance_m = min(ray.distance_m, config.maximum_ray_range_m)
                endpoint = tuple(
                    origin + direction * distance_m
                    for origin, direction in zip(batch.origin_w_m, ray.direction_w, strict=True)
                )
                sample_count = max(1, math.ceil(distance_m / (0.5 * config.voxel_size_m)))
                samples = tuple(
                    tuple(
                        origin + (end - origin) * step / sample_count
                        for origin, end in zip(batch.origin_w_m, endpoint, strict=True)
                    )
                    for step in range(sample_count + 1)
                )
                endpoint_cell = _cell(endpoint, config)
                cells = tuple(dict.fromkeys(_cell(sample, config) for sample in samples))
                cells = tuple(cell for cell in cells if _inside(cell, shape))
                endpoint_is_hit = (
                    ray.hit
                    and ray.distance_m <= config.maximum_ray_range_m
                    and _inside(endpoint_cell, shape)
                )
                free_cells = cells[:-1] if endpoint_is_hit else cells
                free_traversal_count += int(query_cell in free_cells)
                if endpoint_is_hit and endpoint_cell == query_cell:
                    hit_distances.append(_distance(endpoint, query_point))
                    hit_source_agents.add(batch.agent_index)
        rows.append(
            {
                "query_index": query_index,
                "query_point_w_m": query_point,
                "cell": query_cell,
                "hit_endpoint_count": len(hit_distances),
                "free_traversal_count": free_traversal_count,
                "ray_origin_batch_count": origin_count,
                "hit_source_agent_indices": tuple(sorted(hit_source_agents)),
                "minimum_hit_endpoint_distance_to_query_m": (
                    min(hit_distances) if hit_distances else None
                ),
                "maximum_hit_endpoint_distance_to_query_m": (
                    max(hit_distances) if hit_distances else None
                ),
            }
        )
    return tuple(rows)


def conservative_segment_motion_duration_s(
    distance_m: float,
    config: OnlineCandidateConfig,
) -> float:
    """Return the frozen acceleration-bounded motion time for one segment."""

    distance = float(distance_m)
    if not math.isfinite(distance) or distance < 0.0:
        raise ValueError("segment distance must be finite and non-negative")
    if distance <= 1.0e-12:
        return 0.0
    speed = config.cruise_speed_mps
    acceleration = config.acceleration_mps2
    acceleration_distance = speed * speed / acceleration
    if distance <= acceleration_distance:
        return 2.0 * math.sqrt(distance / acceleration)
    return 2.0 * speed / acceleration + (distance - acceleration_distance) / speed


def conservative_segment_duration_s(
    distance_m: float,
    config: OnlineCandidateConfig,
) -> float:
    """Return the motion plus waypoint-settle deadline for one segment."""

    motion_time = conservative_segment_motion_duration_s(distance_m, config)
    if motion_time <= 1.0e-12:
        return 0.0
    return motion_time + config.waypoint_settle_time_s


def conservative_route_duration_s(
    start: Point3,
    route: tuple[OnlineViewPose, ...],
    config: OnlineCandidateConfig,
) -> float:
    points = (start, *(row.position_w_m for row in route))
    travel_time_s = sum(
        conservative_segment_duration_s(_distance(first, second), config)
        for first, second in zip(points[:-1], points[1:], strict=True)
    )
    sensing_count = sum(row.viewpoint_kind == "frontier" for row in route)
    return travel_time_s + sensing_count * config.dwell_time_s


def communication_transfer_duration_s(
    episode: PublicEpisodeSpec,
    events_per_sender: int,
) -> float:
    """Return a conservative sequential transfer window for one sender."""

    if (
        not isinstance(events_per_sender, int)
        or isinstance(events_per_sender, bool)
        or events_per_sender < 1
    ):
        raise ValueError("communication events per sender must be a positive integer")
    packet_s = ONLINE_COORDINATION_PACKET_BYTES / (
        episode.communication_bandwidth_kbps * 1000.0 / 8.0
    )
    return events_per_sender * (episode.communication_latency_ms / 1000.0 + packet_s)


def _traversable_cells(
    state: PublicLocalMapState, map_config: LocalVoxelMapConfig
) -> frozenset[Cell]:
    obstacle_centres = tuple(_centre(cell, map_config) for cell in state.occupied_cells)
    return frozenset(
        cell
        for cell in state.free_cells
        if not obstacle_centres
        or min(_distance(_centre(cell, map_config), obstacle) for obstacle in obstacle_centres)
        + 1.0e-9
        >= map_config.minimum_viewpoint_clearance_m
    )


def _safe_cell_edge(
    first: Cell,
    second: Cell,
    traversable: frozenset[Cell],
    occupied_centres_w_m: tuple[Point3, ...],
    map_config: LocalVoxelMapConfig,
) -> bool:
    return assess_public_segment(
        _centre(first, map_config),
        _centre(second, map_config),
        known_free_cells=traversable,
        occupied_centres_w_m=occupied_centres_w_m,
        config=map_config,
    ).admitted


def _shortest_safe_cell_path(
    start: Cell,
    goal: Cell,
    traversable: frozenset[Cell],
    occupied_centres_w_m: tuple[Point3, ...],
    map_config: LocalVoxelMapConfig,
    safe_edge_cache: dict[tuple[Cell, Cell], bool],
) -> tuple[Cell, ...]:
    if start not in traversable or goal not in traversable:
        return ()
    pending: list[tuple[float, float, Cell]] = [(0.0, 0.0, start)]
    parent: dict[Cell, Cell] = {}
    cost = {start: 0.0}
    while pending:
        _priority, current_cost, current = heapq.heappop(pending)
        if current_cost > cost.get(current, math.inf) + 1.0e-9:
            continue
        if current == goal:
            path = [goal]
            while path[-1] != start:
                path.append(parent[path[-1]])
            path.reverse()
            return tuple(path)
        for offset in _PATH_NEIGHBOURS:
            neighbour = tuple(value + delta for value, delta in zip(current, offset, strict=True))
            if neighbour not in traversable:
                continue
            edge_key = tuple(sorted((current, neighbour)))
            edge_is_safe = safe_edge_cache.get(edge_key)
            if edge_is_safe is None:
                edge_is_safe = _safe_cell_edge(
                    current,
                    neighbour,
                    traversable,
                    occupied_centres_w_m,
                    map_config,
                )
                safe_edge_cache[edge_key] = edge_is_safe
            if not edge_is_safe:
                continue
            step_cost = math.sqrt(sum(delta * delta for delta in offset))
            new_cost = current_cost + step_cost
            if new_cost + 1.0e-9 >= cost.get(neighbour, math.inf):
                continue
            cost[neighbour] = new_cost
            parent[neighbour] = current
            heuristic = math.sqrt(
                sum((first - second) ** 2 for first, second in zip(neighbour, goal, strict=True))
            )
            heapq.heappush(pending, (new_cost + heuristic, new_cost, neighbour))
    return ()


def _transit_pose(
    *,
    state: PublicLocalMapState,
    cell: Cell,
    next_cell: Cell,
    goal_cell: Cell,
    map_config: LocalVoxelMapConfig,
) -> OnlineViewPose:
    z_count = _shape(map_config)[2]
    return OnlineViewPose(
        pose_id=(
            f"online-transit-{state.evidence_sha256[:12]}-"
            f"{cell[0]}-{cell[1]}-{cell[2]}-to-"
            f"{next_cell[0]}-{next_cell[1]}-{next_cell[2]}-goal-"
            f"{goal_cell[0]}-{goal_cell[1]}-{goal_cell[2]}"
        ),
        position_w_m=_centre(cell, map_config),
        look_at_w_m=_centre(next_cell, map_config),
        altitude_band=min(3, max(0, 4 * cell[2] // max(1, z_count))),
        expected_information_gain=0.0,
        source_frontier_cell=goal_cell,
        viewpoint_kind="transit",
    )


def _start_pose(
    *,
    state: PublicLocalMapState,
    agent: PublicAgentState,
    map_config: LocalVoxelMapConfig,
) -> OnlineViewPose:
    """Bind an exact public vehicle start as the final rendezvous waypoint."""

    start_cell = _cell(agent.position_w_m, map_config)
    look_at = (
        agent.position_w_m[0] + map_config.voxel_size_m,
        agent.position_w_m[1],
        agent.position_w_m[2],
    )
    identity = _canonical_sha256(
        {
            "agent_index": agent.agent_index,
            "start_pose_id": agent.start_pose_id,
            "position_w_m": agent.position_w_m,
        }
    )[:12]
    z_count = _shape(map_config)[2]
    return OnlineViewPose(
        pose_id=f"online-start-{state.evidence_sha256[:12]}-{identity}",
        position_w_m=agent.position_w_m,
        look_at_w_m=look_at,
        altitude_band=min(3, max(0, 4 * start_cell[2] // max(1, z_count))),
        expected_information_gain=0.0,
        source_frontier_cell=start_cell,
        viewpoint_kind="start",
    )


def _hold_pose(
    *,
    state: PublicLocalMapState,
    agent: PublicAgentState,
    position_w_m: Point3,
    map_config: LocalVoxelMapConfig,
) -> OnlineViewPose:
    """Bind an exact stationary endpoint for a temporarily stranded agent."""

    cell = _cell(position_w_m, map_config)
    look_step = map_config.voxel_size_m
    if position_w_m[0] + look_step >= map_config.bounds_max_w_m[0]:
        look_step = -look_step
    look_at = (position_w_m[0] + look_step, position_w_m[1], position_w_m[2])
    identity = _canonical_sha256(
        {
            "agent_index": agent.agent_index,
            "position_w_m": position_w_m,
            "cell": cell,
        }
    )[:12]
    z_count = _shape(map_config)[2]
    return OnlineViewPose(
        pose_id=f"online-hold-{state.evidence_sha256[:12]}-{identity}",
        position_w_m=position_w_m,
        look_at_w_m=look_at,
        altitude_band=min(3, max(0, 4 * cell[2] // max(1, z_count))),
        expected_information_gain=0.0,
        source_frontier_cell=cell,
        viewpoint_kind="hold",
    )


def _rendezvous_anchor_pose(
    *,
    state: PublicLocalMapState,
    agent: PublicAgentState,
    cell: Cell,
    map_config: LocalVoxelMapConfig,
) -> OnlineViewPose:
    position = _centre(cell, map_config)
    identity = _canonical_sha256(
        {
            "agent_index": agent.agent_index,
            "position_w_m": agent.position_w_m,
            "cell": cell,
        }
    )[:12]
    z_count = _shape(map_config)[2]
    return OnlineViewPose(
        pose_id=f"online-rendezvous-anchor-{state.evidence_sha256[:12]}-{identity}",
        position_w_m=position,
        look_at_w_m=agent.position_w_m,
        altitude_band=min(3, max(0, 4 * cell[2] // max(1, z_count))),
        expected_information_gain=0.0,
        source_frontier_cell=cell,
        viewpoint_kind="transit",
    )


def _planned_descriptor(
    map_config: LocalVoxelMapConfig,
    selected: tuple[tuple[OnlineViewPose, ...], ...],
) -> tuple[float, float, float]:
    table = tuple(row for route in selected for row in route)
    lower = map_config.bounds_min_w_m
    upper = map_config.bounds_max_w_m
    spans = tuple(upper[index] - lower[index] for index in range(3))
    return tuple(
        sum((row.position_w_m[axis] - lower[axis]) / spans[axis] for row in table) / len(table)
        for axis in range(3)
    )  # type: ignore[return-value]


_ONLINE_CANDIDATE_FAMILIES = ONLINE_QD_FAMILIES

_MACRO_DIRECTION_FAMILIES = frozenset({"east", "west", "north", "south"})


def _emitter_family_schedule(
    candidate_count: int,
    archive_feedback: tuple[RealizedArchiveFeedback, ...],
) -> tuple[str, ...]:
    """Keep an exploration floor while conditioning Q1 proposals on receipts.

    The feedback contains no target coordinates or old ViewPose IDs. It only
    changes which abstract family is instantiated from the *current* frontier
    set. With no feedback this returns the legacy deterministic
    family cycle exactly.  With feedback, at least one third of the finite
    candidate budget remains a fixed coverage cycle so QD cannot collapse to a
    single lucky route family.
    """

    baseline = tuple(
        _ONLINE_CANDIDATE_FAMILIES[index % len(_ONLINE_CANDIDATE_FAMILIES)]
        for index in range(candidate_count)
    )
    if not archive_feedback:
        return baseline
    preference = tuple(row.family for row in archive_feedback)
    exploration_count = max(1, math.ceil(candidate_count / 3.0))
    return tuple(
        baseline[index]
        if index < exploration_count
        else preference[(index - exploration_count) % len(preference)]
        for index in range(candidate_count)
    )


def _macro_direction(position: Point3, team_centre: Point3) -> str | None:
    """Assign a public frontier to one horizontal expansion branch.

    The frame is intentionally the public team centre, not a target, private
    map witness, or evaluator coordinate.  Ties go to x deterministically so
    every noncentral frontier belongs to exactly one branch.
    """

    dx = position[0] - team_centre[0]
    dy = position[1] - team_centre[1]
    if abs(dx) <= 1.0e-9 and abs(dy) <= 1.0e-9:
        return None
    if abs(dx) >= abs(dy):
        return "east" if dx > 0.0 else "west"
    return "north" if dy > 0.0 else "south"


def _communication_repetitions(family: str) -> int:
    if family == "relay":
        return 3
    if family in {"spatial-spread", "vertical-complement"}:
        return 2
    return 1


def _candidate_family_key(
    *,
    family: str,
    row: OnlineViewPose,
    current: Point3,
    selected_positions: tuple[Point3, ...],
    team_centre: Point3,
    desired_altitude_band: int,
) -> tuple[float | str, ...]:
    """Return an interpretable, deterministic ranking for one route family."""

    distance = _distance(current, row.position_w_m)
    relay_distance = _distance(team_centre, row.position_w_m)
    separation = min(
        (_distance(position, row.position_w_m) for position in selected_positions),
        default=0.0,
    )
    common = (row.pose_id,)
    if family == "information":
        return (-row.expected_information_gain, distance, row.altitude_band, *common)
    if family == "near":
        return (distance, -row.expected_information_gain, row.altitude_band, *common)
    if family == "far":
        return (-distance, -row.expected_information_gain, -row.altitude_band, *common)
    if family == "low":
        return (row.altitude_band, -row.expected_information_gain, distance, *common)
    if family == "high":
        return (-row.altitude_band, -row.expected_information_gain, distance, *common)
    if family == "spatial-spread":
        return (-separation, -row.expected_information_gain, distance, *common)
    if family == "relay":
        return (relay_distance, -row.expected_information_gain, distance, *common)
    if family == "vertical-complement":
        return (
            abs(row.altitude_band - desired_altitude_band),
            -row.expected_information_gain,
            distance,
            *common,
        )
    if family == "east":
        return (-row.position_w_m[0], -row.expected_information_gain, distance, *common)
    if family == "west":
        return (row.position_w_m[0], -row.expected_information_gain, distance, *common)
    if family == "north":
        return (-row.position_w_m[1], -row.expected_information_gain, distance, *common)
    if family == "south":
        return (row.position_w_m[1], -row.expected_information_gain, distance, *common)
    raise ValueError(f"unsupported online candidate family: {family}")


def generate_online_candidate_bundle(
    *,
    episode: PublicEpisodeSpec,
    state: PublicLocalMapState,
    agents: tuple[PublicAgentState, ...],
    map_config: LocalVoxelMapConfig,
    config: OnlineCandidateConfig | None = None,
    archive_feedback: tuple[RealizedArchiveFeedback, ...] = (),
) -> OnlineCandidateBundle:
    """Generate a fixed-size pool of short target-free joint route options."""

    config = config or OnlineCandidateConfig()
    archive_feedback = tuple(archive_feedback)
    if any(not isinstance(row, RealizedArchiveFeedback) for row in archive_feedback):
        raise ValueError("online candidate archive feedback is malformed")
    if map_config.digest != state.config_sha256:
        raise ValueError("candidate map configuration differs from the public belief")
    agents = tuple(sorted(agents, key=lambda row: row.agent_index))
    if len(agents) != episode.fleet_size:
        raise ValueError("online candidate agents do not match the fleet size")
    if tuple(row.agent_index for row in agents) != tuple(range(episode.fleet_size)):
        raise ValueError("online candidate agent indices must be contiguous")
    if tuple(row.start_pose_id for row in agents) != episode.agent_start_pose_ids:
        raise ValueError("online candidate starts contradict the public episode")
    required = episode.fleet_size * config.waypoints_per_agent
    if len(state.viewpoints) < required:
        raise OnlineCandidatePoolUnavailable(
            "local map has too few frontiers for a complete joint route",
            {
                "available_frontier_count": len(state.viewpoints),
                "required_frontier_count": required,
                "fleet_size": episode.fleet_size,
                "waypoints_per_agent": config.waypoints_per_agent,
            },
        )
    accepted: list[RouteCandidate] = []
    accepted_families: list[str] = []
    digests: set[str] = set()
    agent_start_cells = frozenset(_cell(agent.position_w_m, map_config) for agent in agents)
    conflicting_start_cells = agent_start_cells & set(state.occupied_cells)
    # The camera optical centre can fall in the voxel above the vehicle body.
    # A contact-free reset proves only the exact body cells are currently free;
    # it does not justify revealing any neighbouring unknown cell.
    # If a newly observed surface shares a coarse cell with the exact current
    # pose, preserve that cell as occupied and permit only a zero-motion hold.
    traversable = _traversable_cells(state, map_config) | (
        agent_start_cells - conflicting_start_cells
    )
    occupied_centres_w_m = tuple(_centre(cell, map_config) for cell in state.occupied_cells)
    terminal_clearance_m = rolling_terminal_clearance_m(map_config, config)
    path_cache: dict[tuple[Cell, Cell], tuple[Cell, ...]] = {}
    safe_edge_cache: dict[tuple[Cell, Cell], bool] = {}
    pose_registry = {row.pose_id: row for row in state.viewpoints}
    initial_reachability: list[dict[str, object]] = []
    initial_connector_assessments: dict[int, PublicSegmentAssessment] = {}
    for agent in agents:
        start_cell = _cell(agent.position_w_m, map_config)
        start_connector = assess_public_segment(
            agent.position_w_m,
            _centre(start_cell, map_config),
            known_free_cells=traversable,
            occupied_centres_w_m=occupied_centres_w_m,
            config=map_config,
        )
        initial_connector_assessments[agent.agent_index] = start_connector
        reachable_count = 0
        for row in state.viewpoints:
            key = (start_cell, row.source_frontier_cell)
            path = _shortest_safe_cell_path(
                start_cell,
                row.source_frontier_cell,
                traversable,
                occupied_centres_w_m,
                map_config,
                safe_edge_cache,
            )
            path_cache[key] = path
            reachable_count += bool(path) and start_connector.admitted
        initial_reachability.append(
            {
                "agent_index": agent.agent_index,
                "start_cell": start_cell,
                "start_cell_free": start_cell in state.free_cells,
                "start_cell_occupied": start_cell in state.occupied_cells,
                "start_cell_traversable": start_cell in traversable,
                "start_connector_observed_free": start_connector.observed_free,
                "start_connector_clearance_satisfied": (start_connector.clearance_satisfied),
                "start_connector_minimum_clearance_m": (
                    start_connector.minimum_obstacle_centre_clearance_m
                ),
                "start_connector_admitted": start_connector.admitted,
                "reachable_frontier_count": reachable_count,
            }
        )
    maximum_attempts = max(config.candidate_count * 20, config.candidate_count)
    rejection_counts = {
        "frontier_allocation_failed": 0,
        "return_path_missing": 0,
        "continuous_segment_rejected": 0,
        "time_budget_exceeded": 0,
        "duplicate_candidate": 0,
        "macro_direction_unreachable": 0,
    }
    team_centre = tuple(
        sum(agent.position_w_m[axis] for agent in agents) / len(agents) for axis in range(3)
    )
    altitude_band_count = max(row.altitude_band for row in state.viewpoints) + 1
    # A historical macro family may not exist in the newly observed local map.
    # Drop only that bias, never synthesize a route or reuse an obsolete pose.
    effective_feedback = tuple(
        row
        for row in archive_feedback
        if row.family not in _MACRO_DIRECTION_FAMILIES
        or any(
            _macro_direction(viewpoint.position_w_m, team_centre) == row.family
            for viewpoint in state.viewpoints
        )
    )
    family_schedule = _emitter_family_schedule(config.candidate_count, effective_feedback)
    family_occurrences: Counter[str] = Counter()
    for attempt in range(maximum_attempts):
        family_index = attempt % len(family_schedule)
        family = family_schedule[family_index]
        generation = family_occurrences[family]
        family_occurrences[family] += 1
        used: set[str] = set()
        routes: list[tuple[OnlineViewPose, ...]] = []
        sensing_routes: list[tuple[OnlineViewPose, ...]] = []
        allocation_failed = False
        for agent in agents:
            current = agent.position_w_m
            route: list[OnlineViewPose] = []
            sensing_route: list[OnlineViewPose] = []
            for step in range(config.waypoints_per_agent):
                selected_positions = tuple(
                    row.position_w_m for selected_route in sensing_routes for row in selected_route
                ) + tuple(row.position_w_m for row in sensing_route)
                desired_altitude_band = (
                    agent.agent_index + step + generation
                ) % altitude_band_count
                current_cell = _cell(current, map_config)
                reachable: list[OnlineViewPose] = []
                connector_admitted = (
                    initial_connector_assessments[agent.agent_index].admitted if step == 0 else True
                )
                if connector_admitted:
                    for row in state.viewpoints:
                        if row.pose_id in used:
                            continue
                        key = (current_cell, row.source_frontier_cell)
                        path = path_cache.get(key)
                        if path is None:
                            path = _shortest_safe_cell_path(
                                current_cell,
                                row.source_frontier_cell,
                                traversable,
                                occupied_centres_w_m,
                                map_config,
                                safe_edge_cache,
                            )
                            path_cache[key] = path
                        if path:
                            reachable.append(row)
                if (
                    config.endpoint_mode == "rolling-frontier"
                    and step == config.waypoints_per_agent - 1
                ):
                    reachable = [
                        row
                        for row in reachable
                        if assess_public_segment(
                            row.position_w_m,
                            row.position_w_m,
                            known_free_cells=traversable,
                            occupied_centres_w_m=occupied_centres_w_m,
                            config=map_config,
                            minimum_clearance_m=terminal_clearance_m,
                        ).admitted
                    ]
                reachable_before_direction_filter = bool(reachable)
                if family in _MACRO_DIRECTION_FAMILIES:
                    reachable = [
                        row
                        for row in reachable
                        if _macro_direction(row.position_w_m, team_centre) == family
                    ]
                ranked = sorted(
                    reachable,
                    key=lambda row: _candidate_family_key(
                        family=family,
                        row=row,
                        current=current,
                        selected_positions=selected_positions,
                        team_centre=team_centre,
                        desired_altitude_band=desired_altitude_band,
                    ),
                )
                if not ranked:
                    if family in _MACRO_DIRECTION_FAMILIES and reachable_before_direction_filter:
                        rejection_counts["macro_direction_unreachable"] += 1
                        allocation_failed = True
                        break
                    if config.endpoint_mode != "rolling-frontier":
                        rejection_counts["frontier_allocation_failed"] += 1
                        allocation_failed = True
                        break
                    hold = _hold_pose(
                        state=state,
                        agent=agent,
                        position_w_m=current,
                        map_config=map_config,
                    )
                    previous = pose_registry.get(hold.pose_id)
                    if previous is not None and previous != hold:
                        raise ValueError("online hold pose identity collision")
                    pose_registry[hold.pose_id] = hold
                    route.append(hold)
                    break
                window = min(len(ranked), config.selection_window)
                offset = (
                    generation * (2 * agent.agent_index + 1)
                    + 3 * agent.agent_index
                    + 5 * step
                    + family_index
                ) % window
                chosen = ranked[offset]
                path = path_cache[(current_cell, chosen.source_frontier_cell)]
                if len(path) > 1 and _distance(current, _centre(path[0], map_config)) > 1.0e-9:
                    anchor = _transit_pose(
                        state=state,
                        cell=path[0],
                        next_cell=path[1],
                        goal_cell=chosen.source_frontier_cell,
                        map_config=map_config,
                    )
                    previous = pose_registry.get(anchor.pose_id)
                    if previous is not None and previous != anchor:
                        raise ValueError("online transit pose identity collision")
                    pose_registry[anchor.pose_id] = anchor
                    route.append(anchor)
                if len(path) == 1:
                    route.append(chosen)
                else:
                    for path_index, cell in enumerate(path[1:], start=1):
                        if path_index == len(path) - 1:
                            route.append(chosen)
                            continue
                        transit = _transit_pose(
                            state=state,
                            cell=cell,
                            next_cell=path[path_index + 1],
                            goal_cell=chosen.source_frontier_cell,
                            map_config=map_config,
                        )
                        previous = pose_registry.get(transit.pose_id)
                        if previous is not None and previous != transit:
                            raise ValueError("online transit pose identity collision")
                        pose_registry[transit.pose_id] = transit
                        route.append(transit)
                sensing_route.append(chosen)
                used.add(chosen.pose_id)
                current = chosen.position_w_m
            if allocation_failed:
                break
            if config.endpoint_mode == "return-to-horizon-start":
                start_cell = _cell(agent.position_w_m, map_config)
                current_cell = _cell(current, map_config)
                return_path = _shortest_safe_cell_path(
                    current_cell,
                    start_cell,
                    traversable,
                    occupied_centres_w_m,
                    map_config,
                    safe_edge_cache,
                )
                if not return_path:
                    rejection_counts["return_path_missing"] += 1
                    allocation_failed = True
                    break
                for path_index, cell in enumerate(return_path[1:], start=1):
                    if path_index == len(return_path) - 1:
                        if _distance(_centre(cell, map_config), agent.position_w_m) <= 1.0e-9:
                            continue
                        transit = _rendezvous_anchor_pose(
                            state=state,
                            agent=agent,
                            cell=cell,
                            map_config=map_config,
                        )
                    else:
                        next_cell = return_path[path_index + 1]
                        transit = _transit_pose(
                            state=state,
                            cell=cell,
                            next_cell=next_cell,
                            goal_cell=start_cell,
                            map_config=map_config,
                        )
                    previous = pose_registry.get(transit.pose_id)
                    if previous is not None and previous != transit:
                        raise ValueError("online return transit pose identity collision")
                    pose_registry[transit.pose_id] = transit
                    route.append(transit)
                start_pose = _start_pose(
                    state=state,
                    agent=agent,
                    map_config=map_config,
                )
                previous = pose_registry.get(start_pose.pose_id)
                if previous is not None and previous != start_pose:
                    raise ValueError("online start pose identity collision")
                pose_registry[start_pose.pose_id] = start_pose
                route.append(start_pose)
            points = (agent.position_w_m, *(row.position_w_m for row in route))
            unsafe_segment = False
            for first, second, waypoint in zip(points[:-1], points[1:], route, strict=True):
                if waypoint.viewpoint_kind == "hold" and _distance(first, second) <= 1.0e-9:
                    continue
                if not assess_public_segment(
                    first,
                    second,
                    known_free_cells=traversable,
                    occupied_centres_w_m=occupied_centres_w_m,
                    config=map_config,
                ).admitted:
                    unsafe_segment = True
                    break
            if unsafe_segment:
                rejection_counts["continuous_segment_rejected"] += 1
                allocation_failed = True
                break
            routes.append(tuple(route))
            sensing_routes.append(tuple(sensing_route))
        if allocation_failed:
            continue
        if not any(pose.viewpoint_kind == "frontier" for route in routes for pose in route):
            rejection_counts["frontier_allocation_failed"] += 1
            continue
        repetitions = _communication_repetitions(family)
        durations = tuple(
            conservative_route_duration_s(agent.position_w_m, route, config)
            for agent, route in zip(agents, routes, strict=True)
        )
        expected_cost_s = max(durations) + communication_transfer_duration_s(episode, repetitions)
        if expected_cost_s > episode.time_budget_s:
            rejection_counts["time_budget_exceeded"] += 1
            continue
        communication = tuple(
            tuple(route[-1].pose_id for _ in range(repetitions)) for route in routes
        )
        route_ids = tuple(tuple(row.pose_id for row in route) for route in routes)
        candidate_id = (
            "online-route-"
            + _canonical_sha256(
                {
                    "map_state_sha256": state.digest,
                    "config_sha256": config.digest,
                    "routes": route_ids,
                }
            )[:16]
        )
        candidate = RouteCandidate(
            candidate_id=candidate_id,
            expected_cost_s=expected_cost_s,
            descriptor=_planned_descriptor(
                map_config,
                tuple(routes),
            ),
            agent_route_pose_ids=route_ids,
            agent_route_headings_deg=tuple(
                tuple(row.heading_deg for row in route) for route in routes
            ),
            agent_region_subtask_ids=tuple(
                (
                    "hold:stationary-safe-relay"
                    if not any(row.viewpoint_kind == "frontier" for row in route)
                    else family
                    + ("+hold" if route[-1].viewpoint_kind == "hold" else "")
                    + ":"
                    + "+".join(
                        f"online-alt-{row.altitude_band}"
                        for row in route
                        if row.viewpoint_kind == "frontier"
                    )
                )
                for route in routes
            ),
            agent_communication_pose_ids=communication,
        )
        digest = candidate.digest()
        if digest in digests:
            rejection_counts["duplicate_candidate"] += 1
            continue
        accepted.append(candidate)
        accepted_families.append(family)
        digests.add(digest)
        if len(accepted) == config.candidate_count:
            break
    if len(accepted) != config.candidate_count:
        raise OnlineCandidatePoolUnavailable(
            "online frontier pool cannot satisfy the fixed candidate budget",
            {
                "accepted_candidate_count": len(accepted),
                "required_candidate_count": config.candidate_count,
                "maximum_attempts": maximum_attempts,
                "initial_reachability": initial_reachability,
                "rejection_counts": rejection_counts,
                "endpoint_mode": config.endpoint_mode,
            },
        )
    return OnlineCandidateBundle(
        map_state_sha256=state.digest,
        config_sha256=config.digest,
        candidates=tuple(accepted),
        pose_table=tuple(sorted(pose_registry.values(), key=lambda row: row.pose_id)),
        archive_feedback_sha256=(
            None
            if not archive_feedback
            else realized_archive_feedback_digest(archive_feedback)
        ),
        family_schedule=tuple(accepted_families),
    )
