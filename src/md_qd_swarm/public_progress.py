"""Target-free rolling-search progress contract shared with the method process."""

from __future__ import annotations

import math
from dataclasses import dataclass


def finite_fraction(value: float, name: str) -> float:
    """Validate a public normalized progress feature."""

    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be a finite fraction")
    return result


@dataclass(frozen=True, slots=True)
class PublicSearchProgress:
    """Anonymous, target-free episode progress visible to the method process."""

    visited_spatial_histogram: tuple[float, ...] = (0.0,) * 64
    visited_altitude_histogram: tuple[float, ...] = (0.0,) * 4
    cumulative_spatial_coverage_fraction: float = 0.0
    cumulative_vertical_coverage_fraction: float = 0.0
    cumulative_duplicate_coverage_fraction: float = 0.0
    anonymous_confirmed_track_count: int = 0
    active_fleet_fraction: float = 1.0
    horizon_fraction: float = 0.0
    elapsed_budget_fraction: float = 0.0

    def __post_init__(self) -> None:
        for name, expected in (
            ("visited_spatial_histogram", 64),
            ("visited_altitude_histogram", 4),
        ):
            values = tuple(float(value) for value in getattr(self, name))
            if len(values) != expected or any(
                not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in values
            ):
                raise ValueError(f"{name} must contain {expected} finite fractions")
            object.__setattr__(self, name, values)
        for name in (
            "cumulative_spatial_coverage_fraction",
            "cumulative_vertical_coverage_fraction",
            "cumulative_duplicate_coverage_fraction",
            "active_fleet_fraction",
            "horizon_fraction",
            "elapsed_budget_fraction",
        ):
            object.__setattr__(self, name, finite_fraction(getattr(self, name), name))
        if (
            not isinstance(self.anonymous_confirmed_track_count, int)
            or isinstance(self.anonymous_confirmed_track_count, bool)
            or self.anonymous_confirmed_track_count < 0
        ):
            raise ValueError("anonymous confirmed track count must be a non-negative integer")
