"""Conservative evaluator-side safety checks for real HM3D CF2X execution."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

Point3 = tuple[float, float, float]


def _point(values: Sequence[float], name: str) -> Point3:
    if len(values) != 3:
        raise ValueError(f"{name} must contain three coordinates")
    point = tuple(float(value) for value in values)
    if not all(math.isfinite(value) for value in point):
        raise ValueError(f"{name} must be finite")
    return point  # type: ignore[return-value]


def required_segment_sample_clearance_m(
    required_clearance_m: float, maximum_sample_spacing_m: float
) -> float:
    """Return the point-clearance threshold that proves a linear segment safe.

    Distance to a fixed collision mesh is 1-Lipschitz.  If samples are at
    most ``maximum_sample_spacing_m`` apart, every point on a line segment is
    within half that spacing of one sample.  Requiring this returned value at
    every sample therefore proves the requested continuous centreline
    clearance without assuming that the ESDF is exact.
    """

    required = float(required_clearance_m)
    spacing = float(maximum_sample_spacing_m)
    if not math.isfinite(required) or required < 0.0:
        raise ValueError("required clearance must be finite and non-negative")
    if not math.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("maximum sample spacing must be finite and positive")
    return required + spacing / 2.0


@dataclass(frozen=True, slots=True)
class ClearanceAssessment:
    """One conservative point-clearance result without exposing the field."""

    in_field_bounds: bool
    sampled_distance_m: float | None
    conservative_distance_m: float | None
    discretization_margin_m: float

    def admits(self, required_clearance_m: float) -> bool:
        required = float(required_clearance_m)
        if not math.isfinite(required) or required < 0.0:
            raise ValueError("required clearance must be finite and non-negative")
        return bool(
            self.in_field_bounds
            and self.conservative_distance_m is not None
            and self.conservative_distance_m + 1.0e-12 >= required
        )


@dataclass(frozen=True, slots=True)
class ConservativeVoxelClearance:
    """A lower-bound distance query over an evaluator-private collision ESDF.

    The input distance grid is derived from the exact collision mesh used by
    PhysX.  A query takes the minimum of the local lattice cells and subtracts
    one voxel diagonal, covering both the query-to-grid-centre and the
    surface-to-occupied-voxel discretization error.  It is therefore a
    conservative admission test, rather than a method-visible map feature.
    """

    collision_distance_m: np.ndarray
    origin_center_m: Point3
    resolution_m: float

    def __post_init__(self) -> None:
        distance = np.asarray(self.collision_distance_m, dtype=np.float64)
        if distance.ndim != 3 or min(distance.shape) < 1 or not np.all(np.isfinite(distance)):
            raise ValueError("collision distance field must be a finite non-empty 3-D array")
        resolution = float(self.resolution_m)
        if not math.isfinite(resolution) or resolution <= 0.0:
            raise ValueError("ESDF resolution must be finite and positive")
        object.__setattr__(self, "collision_distance_m", distance)
        object.__setattr__(self, "origin_center_m", _point(self.origin_center_m, "origin_center_m"))
        object.__setattr__(self, "resolution_m", resolution)

    @property
    def discretization_margin_m(self) -> float:
        return math.sqrt(3.0) * self.resolution_m

    def assess(self, point: Sequence[float]) -> ClearanceAssessment:
        query = _point(point, "clearance_query_point")
        relative = tuple(
            (query[axis] - self.origin_center_m[axis]) / self.resolution_m for axis in range(3)
        )
        shape = self.collision_distance_m.shape
        if any(relative[axis] < -0.5 or relative[axis] > shape[axis] - 0.5 for axis in range(3)):
            return ClearanceAssessment(False, None, None, self.discretization_margin_m)
        neighboring_indices: list[tuple[int, int, int]] = []
        for ix in {math.floor(relative[0]), math.ceil(relative[0])}:
            for iy in {math.floor(relative[1]), math.ceil(relative[1])}:
                for iz in {math.floor(relative[2]), math.ceil(relative[2])}:
                    if 0 <= ix < shape[0] and 0 <= iy < shape[1] and 0 <= iz < shape[2]:
                        neighboring_indices.append((ix, iy, iz))
        if not neighboring_indices:
            return ClearanceAssessment(False, None, None, self.discretization_margin_m)
        sampled = min(float(self.collision_distance_m[index]) for index in neighboring_indices)
        return ClearanceAssessment(
            True,
            sampled,
            max(0.0, sampled - self.discretization_margin_m),
            self.discretization_margin_m,
        )


@dataclass(frozen=True, slots=True)
class TimedPolyline:
    """A transit centreline with an explicit planned time window."""

    agent_id: str
    path_m: tuple[Point3, ...]
    start_s: float
    end_s: float

    def __post_init__(self) -> None:
        if not self.agent_id:
            raise ValueError("timed polyline agent ID must be non-empty")
        path = tuple(_point(point, "timed_polyline_point") for point in self.path_m)
        if len(path) < 2:
            raise ValueError("timed polyline needs at least two points")
        if any(
            math.dist(left, right) <= 1.0e-9
            for left, right in zip(path[:-1], path[1:], strict=True)
        ):
            raise ValueError("timed polyline cannot contain zero-length segments")
        start = float(self.start_s)
        end = float(self.end_s)
        if not math.isfinite(start) or not math.isfinite(end) or start < 0.0 or end <= start:
            raise ValueError("timed polyline requires 0 <= start < end")
        object.__setattr__(self, "path_m", path)
        object.__setattr__(self, "start_s", start)
        object.__setattr__(self, "end_s", end)

    @property
    def _segment_lengths(self) -> tuple[float, ...]:
        return tuple(
            math.dist(left, right)
            for left, right in zip(self.path_m[:-1], self.path_m[1:], strict=True)
        )

    @property
    def _total_length_m(self) -> float:
        return sum(self._segment_lengths)

    def _breakpoints(self) -> tuple[float, ...]:
        elapsed = 0.0
        times = [self.start_s]
        for length in self._segment_lengths:
            elapsed += length / self._total_length_m * (self.end_s - self.start_s)
            times.append(self.start_s + elapsed)
        times[-1] = self.end_s
        return tuple(times)

    def position_at(self, timestamp_s: float) -> Point3:
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp):
            raise ValueError("trajectory timestamp must be finite")
        if timestamp <= self.start_s:
            return self.path_m[0]
        if timestamp >= self.end_s:
            return self.path_m[-1]
        times = self._breakpoints()
        for index, (start, end) in enumerate(zip(times[:-1], times[1:], strict=True)):
            if timestamp <= end + 1.0e-12:
                fraction = (timestamp - start) / (end - start)
                left, right = self.path_m[index], self.path_m[index + 1]
                return tuple(
                    left[axis] + fraction * (right[axis] - left[axis]) for axis in range(3)
                )  # type: ignore[return-value]
        raise RuntimeError("trajectory position lookup exhausted its own segments")


@dataclass(frozen=True, slots=True)
class TimedStationary:
    """A stationary agent that still occupies space over a planned interval."""

    agent_id: str
    position_m: Point3
    start_s: float
    end_s: float

    def __post_init__(self) -> None:
        if not self.agent_id:
            raise ValueError("timed stationary agent ID must be non-empty")
        position = _point(self.position_m, "timed_stationary_position")
        start = float(self.start_s)
        end = float(self.end_s)
        if not math.isfinite(start) or not math.isfinite(end) or start < 0.0 or end <= start:
            raise ValueError("timed stationary route requires 0 <= start < end")
        object.__setattr__(self, "position_m", position)
        object.__setattr__(self, "start_s", start)
        object.__setattr__(self, "end_s", end)

    def _breakpoints(self) -> tuple[float, float]:
        return (self.start_s, self.end_s)

    def position_at(self, timestamp_s: float) -> Point3:
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp):
            raise ValueError("trajectory timestamp must be finite")
        return self.position_m


@dataclass(frozen=True, slots=True)
class SynchronizedSeparationAssessment:
    """Exact piecewise-linear minimum separation over all simultaneous routes."""

    required_separation_m: float
    minimum_separation_m: float
    minimum_time_s: float
    closest_agent_pair: tuple[str, str]

    @property
    def admitted(self) -> bool:
        return self.minimum_separation_m + 1.0e-12 >= self.required_separation_m

    def to_public_dict(self) -> dict[str, object]:
        return {
            "required_separation_m": self.required_separation_m,
            "minimum_separation_m": self.minimum_separation_m,
            "minimum_time_s": self.minimum_time_s,
            "closest_agent_pair": list(self.closest_agent_pair),
            "admitted": self.admitted,
        }


def assess_synchronized_separation(
    routes: Sequence[TimedPolyline | TimedStationary], *, minimum_separation_m: float
) -> SynchronizedSeparationAssessment:
    """Check continuous planned separation, including wait-at-endpoint intervals."""

    required = float(minimum_separation_m)
    if not math.isfinite(required) or required <= 0.0:
        raise ValueError("minimum separation must be finite and positive")
    rows = tuple(routes)
    if len(rows) < 2:
        raise ValueError("separation admission requires at least two routes")
    if len({row.agent_id for row in rows}) != len(rows):
        raise ValueError("separation admission requires distinct agent IDs")

    best_distance = math.inf
    best_time = 0.0
    best_pair = ("", "")
    for left_index, left in enumerate(rows):
        for right in rows[left_index + 1 :]:
            timeline = sorted(
                {
                    *left._breakpoints(),
                    *right._breakpoints(),
                    left.start_s,
                    right.start_s,
                    max(left.end_s, right.end_s),
                }
            )
            for start, end in zip(timeline[:-1], timeline[1:], strict=True):
                if end <= start:
                    continue
                left_start = left.position_at(start)
                left_end = left.position_at(end)
                right_start = right.position_at(start)
                right_end = right.position_at(end)
                relative_start = tuple(left_start[axis] - right_start[axis] for axis in range(3))
                relative_delta = tuple(
                    (left_end[axis] - left_start[axis]) - (right_end[axis] - right_start[axis])
                    for axis in range(3)
                )
                denominator = sum(value * value for value in relative_delta)
                fraction = (
                    0.0
                    if denominator <= 1.0e-18
                    else min(
                        1.0,
                        max(
                            0.0,
                            -sum(relative_start[axis] * relative_delta[axis] for axis in range(3))
                            / denominator,
                        ),
                    )
                )
                distance = math.sqrt(
                    sum(
                        (relative_start[axis] + fraction * relative_delta[axis]) ** 2
                        for axis in range(3)
                    )
                )
                if distance < best_distance:
                    best_distance = distance
                    best_time = start + fraction * (end - start)
                    best_pair = tuple(sorted((left.agent_id, right.agent_id)))
    if not math.isfinite(best_distance):
        raise RuntimeError("separation admission did not examine an overlapping time interval")
    return SynchronizedSeparationAssessment(required, best_distance, best_time, best_pair)


__all__ = [
    "ClearanceAssessment",
    "ConservativeVoxelClearance",
    "SynchronizedSeparationAssessment",
    "TimedPolyline",
    "TimedStationary",
    "assess_synchronized_separation",
    "required_segment_sample_clearance_m",
]
