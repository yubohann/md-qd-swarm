"""Dependency-free velocity evidence for the C2 runtime qualification probe."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


def nearest_rank_percentile(values: list[float], probability: float) -> float:
    if not values:
        return 0.0
    if not 0.0 <= probability <= 1.0:
        raise ValueError("percentile probability must be in [0, 1]")
    ordered = sorted(values)
    index = max(0, math.ceil(probability * len(ordered)) - 1)
    return ordered[index]


@dataclass
class VelocityEvidence:
    configured_max_component_mps: float
    hard_tolerance_ratio: float = 1.5
    hard_tolerance_mps: float = 0.25
    _vector_speeds: list[float] = field(default_factory=list)
    _absolute_components: list[float] = field(default_factory=list)
    _hard_exceedance_count: int = 0
    _hard_exceedance_started_at: float | None = None
    _last_timestamp: float | None = None
    _longest_hard_exceedance_s: float = 0.0

    def __post_init__(self) -> None:
        if self.configured_max_component_mps <= 0.0:
            raise ValueError("configured velocity limit must be positive")
        if self.hard_tolerance_ratio < 1.0 or self.hard_tolerance_mps < 0.0:
            raise ValueError("velocity tolerances are invalid")

    @property
    def hard_component_limit_mps(self) -> float:
        return (
            self.configured_max_component_mps * self.hard_tolerance_ratio
            + self.hard_tolerance_mps
        )

    @property
    def emergency_vector_limit_mps(self) -> float:
        return math.sqrt(3.0) * self.hard_component_limit_mps

    def reset(self) -> None:
        self._vector_speeds.clear()
        self._absolute_components.clear()
        self._hard_exceedance_count = 0
        self._hard_exceedance_started_at = None
        self._last_timestamp = None
        self._longest_hard_exceedance_s = 0.0

    def add(self, vx: float, vy: float, vz: float, timestamp_s: float) -> None:
        if not all(math.isfinite(value) for value in (vx, vy, vz, timestamp_s)):
            raise ValueError("velocity evidence must be finite")
        vector_speed = math.sqrt(vx**2 + vy**2 + vz**2)
        maximum_component = max(abs(vx), abs(vy), abs(vz))
        self._vector_speeds.append(vector_speed)
        self._absolute_components.append(maximum_component)
        self._last_timestamp = timestamp_s
        if maximum_component > self.hard_component_limit_mps:
            self._hard_exceedance_count += 1
            if self._hard_exceedance_started_at is None:
                self._hard_exceedance_started_at = timestamp_s
            self._longest_hard_exceedance_s = max(
                self._longest_hard_exceedance_s,
                timestamp_s - self._hard_exceedance_started_at,
            )
        else:
            self._hard_exceedance_started_at = None

    def summary(self) -> dict[str, float | int | bool]:
        sample_count = len(self._vector_speeds)
        ratio = self._hard_exceedance_count / sample_count if sample_count else 0.0
        emergency = bool(
            self._vector_speeds
            and max(self._vector_speeds) > self.emergency_vector_limit_mps
        )
        sustained = ratio > 0.01 or self._longest_hard_exceedance_s > 0.25
        return {
            "velocity_sample_count": sample_count,
            "maximum_vector_speed_mps": round(max(self._vector_speeds, default=0.0), 6),
            "p95_vector_speed_mps": round(
                nearest_rank_percentile(self._vector_speeds, 0.95), 6
            ),
            "p99_vector_speed_mps": round(
                nearest_rank_percentile(self._vector_speeds, 0.99), 6
            ),
            "maximum_absolute_component_mps": round(
                max(self._absolute_components, default=0.0), 6
            ),
            "p99_absolute_component_mps": round(
                nearest_rank_percentile(self._absolute_components, 0.99), 6
            ),
            "hard_component_limit_mps": round(self.hard_component_limit_mps, 6),
            "emergency_vector_limit_mps": round(self.emergency_vector_limit_mps, 6),
            "hard_component_exceedance_count": self._hard_exceedance_count,
            "hard_component_exceedance_ratio": round(ratio, 9),
            "longest_hard_component_exceedance_s": round(
                self._longest_hard_exceedance_s, 6
            ),
            "emergency_vector_speed": emergency,
            "sustained_component_overspeed": sustained,
        }


@dataclass
class TrackingEvidence:
    """Compare commanded, simulated, and pose-derived velocity evidence."""

    configured_max_component_mps: float
    hard_tolerance_ratio: float = 1.5
    hard_tolerance_mps: float = 0.25
    maximum_events: int = 512
    recent_context_size: int = 32
    maximum_timing_events: int = 128
    timing_interval_threshold_s: float = 0.02
    command_velocity: VelocityEvidence = field(init=False)
    pose_delta_velocity: VelocityEvidence = field(init=False)
    _latest_command_position: tuple[float, float, float] | None = None
    _latest_command_velocity: tuple[float, float, float] | None = None
    _latest_command_acceleration: tuple[float, float, float] | None = None
    _latest_command_timestamp_s: float | None = None
    _last_position: tuple[float, float, float] | None = None
    _last_odom_timestamp_s: float | None = None
    _last_received_monotonic_s: float | None = None
    _odom_intervals_s: list[float] = field(default_factory=list)
    _receive_intervals_s: list[float] = field(default_factory=list)
    _nonpositive_odom_intervals: int = 0
    _maximum_command_acceleration_component_mps2: float = 0.0
    _maximum_position_tracking_error_m: float = 0.0
    _maximum_velocity_tracking_error_mps: float = 0.0
    _overspeed_events: list[dict[str, Any]] = field(default_factory=list)
    _recent_context: list[dict[str, Any]] = field(default_factory=list)
    _pre_overspeed_context: list[dict[str, Any]] = field(default_factory=list)
    _timing_events: list[dict[str, Any]] = field(default_factory=list)
    _maximum_odom_interval_event: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        kwargs = {
            "configured_max_component_mps": self.configured_max_component_mps,
            "hard_tolerance_ratio": self.hard_tolerance_ratio,
            "hard_tolerance_mps": self.hard_tolerance_mps,
        }
        self.command_velocity = VelocityEvidence(**kwargs)
        self.pose_delta_velocity = VelocityEvidence(**kwargs)
        if self.maximum_events < 1 or self.recent_context_size < 1:
            raise ValueError("event and context limits must be positive")
        if self.maximum_timing_events < 1 or self.timing_interval_threshold_s <= 0.0:
            raise ValueError("timing event configuration is invalid")

    def reset(self) -> None:
        self.command_velocity.reset()
        self.pose_delta_velocity.reset()
        self._latest_command_position = None
        self._latest_command_velocity = None
        self._latest_command_acceleration = None
        self._latest_command_timestamp_s = None
        self._last_position = None
        self._last_odom_timestamp_s = None
        self._last_received_monotonic_s = None
        self._odom_intervals_s.clear()
        self._receive_intervals_s.clear()
        self._nonpositive_odom_intervals = 0
        self._maximum_command_acceleration_component_mps2 = 0.0
        self._maximum_position_tracking_error_m = 0.0
        self._maximum_velocity_tracking_error_mps = 0.0
        self._overspeed_events.clear()
        self._recent_context.clear()
        self._pre_overspeed_context.clear()
        self._timing_events.clear()
        self._maximum_odom_interval_event = None

    def add_command(
        self,
        position: tuple[float, float, float],
        velocity: tuple[float, float, float],
        acceleration: tuple[float, float, float],
        timestamp_s: float,
    ) -> None:
        values = (*position, *velocity, *acceleration, timestamp_s)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("tracking command evidence must be finite")
        self.command_velocity.add(*velocity, timestamp_s)
        self._latest_command_position = position
        self._latest_command_velocity = velocity
        self._latest_command_acceleration = acceleration
        self._latest_command_timestamp_s = timestamp_s
        self._maximum_command_acceleration_component_mps2 = max(
            self._maximum_command_acceleration_component_mps2,
            max(abs(value) for value in acceleration),
        )

    def add_odometry(
        self,
        position: tuple[float, float, float],
        velocity: tuple[float, float, float],
        timestamp_s: float,
        received_monotonic_s: float,
    ) -> None:
        values = (*position, *velocity, timestamp_s, received_monotonic_s)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("tracking odometry evidence must be finite")

        odom_interval_s: float | None = None
        pose_velocity: tuple[float, float, float] | None = None
        if self._last_odom_timestamp_s is not None:
            odom_interval_s = timestamp_s - self._last_odom_timestamp_s
            if odom_interval_s > 0.0 and self._last_position is not None:
                self._odom_intervals_s.append(odom_interval_s)
                pose_velocity = tuple(
                    (position[index] - self._last_position[index]) / odom_interval_s
                    for index in range(3)
                )
                self.pose_delta_velocity.add(*pose_velocity, timestamp_s)
            else:
                self._nonpositive_odom_intervals += 1

        receive_interval_s: float | None = None
        if self._last_received_monotonic_s is not None:
            receive_interval_s = received_monotonic_s - self._last_received_monotonic_s
            if receive_interval_s >= 0.0:
                self._receive_intervals_s.append(receive_interval_s)

        command_age_s: float | None = None
        position_error_m: float | None = None
        velocity_error_mps: float | None = None
        if self._latest_command_timestamp_s is not None:
            command_age_s = timestamp_s - self._latest_command_timestamp_s
        if self._latest_command_position is not None:
            position_error_m = math.dist(position, self._latest_command_position)
            self._maximum_position_tracking_error_m = max(
                self._maximum_position_tracking_error_m,
                position_error_m,
            )
        if self._latest_command_velocity is not None:
            velocity_error_mps = math.dist(velocity, self._latest_command_velocity)
            self._maximum_velocity_tracking_error_mps = max(
                self._maximum_velocity_tracking_error_mps,
                velocity_error_mps,
            )

        event = {
            "timestamp_s": timestamp_s,
            "position": position,
            "odom_velocity": velocity,
            "pose_delta_velocity": pose_velocity,
            "command_position": self._latest_command_position,
            "command_velocity": self._latest_command_velocity,
            "command_acceleration": self._latest_command_acceleration,
            "command_age_s": command_age_s,
            "position_tracking_error_m": position_error_m,
            "velocity_tracking_error_mps": velocity_error_mps,
            "odom_interval_s": odom_interval_s,
            "receive_interval_s": receive_interval_s,
        }

        if odom_interval_s is not None and odom_interval_s > 0.0:
            previous_maximum = (
                self._maximum_odom_interval_event["odom_interval_s"]
                if self._maximum_odom_interval_event is not None
                else -math.inf
            )
            if odom_interval_s > previous_maximum:
                self._maximum_odom_interval_event = dict(event)
            if (
                odom_interval_s >= self.timing_interval_threshold_s
                and len(self._timing_events) < self.maximum_timing_events
            ):
                self._timing_events.append(dict(event))

        if (
            max(abs(value) for value in velocity)
            > self.command_velocity.hard_component_limit_mps
            and len(self._overspeed_events) < self.maximum_events
        ):
            if not self._overspeed_events:
                self._pre_overspeed_context = list(self._recent_context)
            self._overspeed_events.append(dict(event))

        self._recent_context.append(event)
        if len(self._recent_context) > self.recent_context_size:
            del self._recent_context[0]

        self._last_position = position
        self._last_odom_timestamp_s = timestamp_s
        self._last_received_monotonic_s = received_monotonic_s

    @staticmethod
    def _interval_summary(values: list[float]) -> dict[str, float]:
        return {
            "minimum_s": round(min(values, default=0.0), 9),
            "p50_s": round(nearest_rank_percentile(values, 0.5), 9),
            "p99_s": round(nearest_rank_percentile(values, 0.99), 9),
            "maximum_s": round(max(values, default=0.0), 9),
        }

    def summary(self) -> dict[str, Any]:
        return {
            "command_velocity": self.command_velocity.summary(),
            "pose_delta_velocity": self.pose_delta_velocity.summary(),
            "maximum_command_acceleration_component_mps2": round(
                self._maximum_command_acceleration_component_mps2,
                6,
            ),
            "maximum_position_tracking_error_m": round(
                self._maximum_position_tracking_error_m,
                6,
            ),
            "maximum_velocity_tracking_error_mps": round(
                self._maximum_velocity_tracking_error_mps,
                6,
            ),
            "odom_timestamp_intervals": self._interval_summary(
                self._odom_intervals_s
            ),
            "receive_intervals": self._interval_summary(self._receive_intervals_s),
            "nonpositive_odom_interval_count": self._nonpositive_odom_intervals,
            "maximum_odom_interval_event": self._maximum_odom_interval_event,
            "timing_events_truncated": (
                len(self._timing_events) >= self.maximum_timing_events
            ),
            "timing_events": self._timing_events,
            "pre_overspeed_context": self._pre_overspeed_context,
            "overspeed_events_truncated": (
                len(self._overspeed_events) >= self.maximum_events
            ),
            "overspeed_events": self._overspeed_events,
        }
