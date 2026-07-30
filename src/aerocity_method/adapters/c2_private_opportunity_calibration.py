"""Evaluator-only LOS and synthetic opportunity calibration for C2.

The synthetic witnesses exercise the generic target-search contract.  They are
not C2 runtime observations and cannot close the benchmark opportunity gate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from aerocity_method.adapters.c2_private_target_candidates import C2OccupancyGrid
from aerocity_method.evaluation.target_search import (
    ObservationWitness,
    OpportunityAudit,
    PrivateSearchTask,
    compile_opportunities,
)


@dataclass(frozen=True, slots=True)
class C2PcdLineOfSight:
    grid: C2OccupancyGrid
    sample_step_m: float | None = None

    def __post_init__(self) -> None:
        step = self.sample_step_m
        if step is None:
            step = self.grid.resolution_m * 0.5
        if not math.isfinite(step) or step <= 0.0:
            raise ValueError("LOS sample_step_m must be positive and finite")
        object.__setattr__(self, "sample_step_m", step)

    def __call__(
        self,
        sensor_position: tuple[float, float, float],
        target_position: tuple[float, float, float],
    ) -> bool:
        distance = math.sqrt(
            sum((sensor_position[index] - target_position[index]) ** 2 for index in range(3))
        )
        if distance <= 1e-12:
            return False
        steps = max(1, math.ceil(distance / self.sample_step_m))
        for index in range(1, steps):
            fraction = index / steps
            point = tuple(
                sensor_position[axis]
                + fraction * (target_position[axis] - sensor_position[axis])
                for axis in range(3)
            )
            cell = tuple(round(value / self.grid.resolution_m) for value in point)
            if cell in self.grid.cells:
                return False
        return True


def synthetic_observation_witnesses(
    task: PrivateSearchTask, *, samples_per_target: int = 3, sample_gap_seconds: float = 0.5
) -> tuple[ObservationWitness, ...]:
    if samples_per_target < 2:
        raise ValueError("synthetic opportunity calibration needs at least two samples")
    if not math.isfinite(sample_gap_seconds) or sample_gap_seconds <= 0.0:
        raise ValueError("sample_gap_seconds must be positive and finite")
    witnesses: list[ObservationWitness] = []
    for target in task.targets:
        for index in range(samples_per_target):
            sensor_position = tuple(
                target.position[axis] + 2.0 * target.surface_normal[axis]
                for axis in range(3)
            )
            forward_axis = tuple(-value for value in target.surface_normal)
            witnesses.append(
                ObservationWitness(
                    source_observation_id=f"synthetic-{target.target_id}-{index:03d}",
                    episode_id=task.episode_id,
                    agent_id=f"synthetic-uav-{target.target_id}",
                    timestamp_seconds=index * sample_gap_seconds,
                    sensor_position=sensor_position,
                    forward_axis=forward_axis,
                    up_axis=(0.0, 0.0, 1.0),
                )
            )
    return tuple(witnesses)


def compile_synthetic_opportunities(
    task: PrivateSearchTask,
    grid: C2OccupancyGrid,
    *,
    samples_per_target: int = 3,
    sample_gap_seconds: float = 0.5,
) -> OpportunityAudit:
    witnesses = synthetic_observation_witnesses(
        task,
        samples_per_target=samples_per_target,
        sample_gap_seconds=sample_gap_seconds,
    )
    return compile_opportunities(task, witnesses, C2PcdLineOfSight(grid))
