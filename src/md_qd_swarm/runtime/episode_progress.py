"""Evaluator-owned cumulative search progress with a target-free public projection."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..public_progress import PublicSearchProgress

Cell = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class EpisodeProgressUpdate:
    """One evaluator update and its public, target-ID-free projection."""

    new_confirmed_track_count: int
    duplicate_confirmed_track_count: int
    public_progress: PublicSearchProgress


class EpisodeProgressLedger:
    """Accumulate confirmations and applied coverage across rolling horizons.

    Confirmed target IDs remain private in this evaluator-side object. Only counts and
    target-free coverage summaries cross the method boundary.
    """

    def __init__(self, *, episode_budget_s: float, total_fleet_size: int) -> None:
        budget = float(episode_budget_s)
        if not math.isfinite(budget) or budget <= 0.0:
            raise ValueError("episode budget must be finite and positive")
        if (
            not isinstance(total_fleet_size, int)
            or isinstance(total_fleet_size, bool)
            or total_fleet_size < 1
        ):
            raise ValueError("total fleet size must be a positive integer")
        self._episode_budget_s = budget
        self._total_fleet_size = total_fleet_size
        self._confirmed_ids: set[str] = set()
        self._visited_cells: set[Cell] = set()
        self._reference_cells: set[Cell] = set()
        self._visit_occurrence_count = 0
        self._horizon_count = 0
        self._elapsed_s = 0.0

    @staticmethod
    def _cells(rows: Iterable[Sequence[int]], name: str) -> set[Cell]:
        output: set[Cell] = set()
        for row in rows:
            values = tuple(row)
            if len(values) != 3 or any(
                not isinstance(value, int) or isinstance(value, bool) or value < 0
                for value in values
            ):
                raise ValueError(f"{name} must contain non-negative integer 3-D cells")
            output.add((values[0], values[1], values[2]))
        return output

    @staticmethod
    def _occupied_histograms(
        visited: set[Cell], reference: set[Cell]
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        if not visited or not reference:
            return (0.0,) * 64, (0.0,) * 4
        maximum = tuple(max(row[axis] for row in reference) + 1 for axis in range(3))
        spatial = [0.0] * 64
        altitude = [0.0] * 4
        for x, y, z in visited:
            x_bin = min(3, int(4.0 * (x + 0.5) / maximum[0]))
            y_bin = min(3, int(4.0 * (y + 0.5) / maximum[1]))
            z_bin = min(3, int(4.0 * (z + 0.5) / maximum[2]))
            spatial[16 * x_bin + 4 * y_bin + z_bin] = 1.0
            altitude[z_bin] = 1.0
        return tuple(spatial), tuple(altitude)

    def record_horizon(
        self,
        *,
        confirmed_track_ids: Iterable[str],
        coverage_evidence: Mapping[str, Any],
        elapsed_s: float,
        active_agent_count: int,
        planned_horizon_count: int,
    ) -> EpisodeProgressUpdate:
        """Record one completed horizon and return an anonymous public summary."""

        confirmed = set(confirmed_track_ids)
        if any(not isinstance(value, str) or not value for value in confirmed):
            raise ValueError("confirmed track IDs must be non-empty evaluator-private strings")
        if (
            not isinstance(active_agent_count, int)
            or isinstance(active_agent_count, bool)
            or not 0 <= active_agent_count <= self._total_fleet_size
        ):
            raise ValueError("active agent count contradicts the fleet size")
        if (
            not isinstance(planned_horizon_count, int)
            or isinstance(planned_horizon_count, bool)
            or planned_horizon_count < 1
        ):
            raise ValueError("planned horizon count must be a positive integer")
        duration = float(elapsed_s)
        if not math.isfinite(duration) or duration < 0.0:
            raise ValueError("horizon elapsed time must be finite and non-negative")
        visited_by_agent = coverage_evidence.get("visited_cells_by_agent")
        reference_rows = coverage_evidence.get("reference_free_cells")
        if not isinstance(visited_by_agent, (tuple, list)) or not isinstance(
            reference_rows, (tuple, list)
        ):
            raise ValueError("coverage evidence lacks visited and reference cell rows")
        per_agent = tuple(self._cells(rows, "visited cells") for rows in visited_by_agent)
        if not per_agent or any(not cells for cells in per_agent):
            raise ValueError("coverage evidence requires one non-empty route per agent")
        reference = self._cells(reference_rows, "reference free cells")
        if not reference:
            raise ValueError("coverage evidence requires non-empty reference free cells")

        new_ids = confirmed - self._confirmed_ids
        duplicates = confirmed & self._confirmed_ids
        self._confirmed_ids.update(confirmed)
        self._reference_cells.update(reference)
        self._visit_occurrence_count += sum(len(cells) for cells in per_agent)
        self._visited_cells.update(*per_agent)
        self._horizon_count += 1
        self._elapsed_s += duration

        spatial_histogram, altitude_histogram = self._occupied_histograms(
            self._visited_cells, self._reference_cells
        )
        reference_xy = {(x, y) for x, y, _z in self._reference_cells}
        visited_xy = {(x, y) for x, y, _z in self._visited_cells}
        reference_z = {z for _x, _y, z in self._reference_cells}
        visited_z = {z for _x, _y, z in self._visited_cells}
        duplicate_fraction = (
            (self._visit_occurrence_count - len(self._visited_cells)) / self._visit_occurrence_count
            if self._visit_occurrence_count
            else 0.0
        )
        public = PublicSearchProgress(
            visited_spatial_histogram=spatial_histogram,
            visited_altitude_histogram=altitude_histogram,
            cumulative_spatial_coverage_fraction=(
                len(visited_xy & reference_xy) / len(reference_xy)
            ),
            cumulative_vertical_coverage_fraction=(len(visited_z & reference_z) / len(reference_z)),
            cumulative_duplicate_coverage_fraction=duplicate_fraction,
            anonymous_confirmed_track_count=len(self._confirmed_ids),
            active_fleet_fraction=active_agent_count / self._total_fleet_size,
            horizon_fraction=min(1.0, self._horizon_count / planned_horizon_count),
            elapsed_budget_fraction=min(1.0, self._elapsed_s / self._episode_budget_s),
        )
        return EpisodeProgressUpdate(len(new_ids), len(duplicates), public)
