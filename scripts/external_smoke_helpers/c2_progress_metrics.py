"""Pure accounting for C2's publicly emitted occupied-surface map view."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

# ROS Noetic's Python 3.8 cannot evaluate ``tuple[int, int, int]`` at import time.
Voxel = tuple
STREAM_NAMES = frozenset({"occupied_surface"})


def quantize_point(x: float, y: float, z: float, voxel_size_m: float) -> Voxel:
    if voxel_size_m <= 0.0 or not math.isfinite(voxel_size_m):
        raise ValueError("voxel_size_m must be finite and positive")
    if not all(math.isfinite(value) for value in (x, y, z)):
        raise ValueError("point coordinates must be finite")

    def quantize(value: float) -> int:
        scaled = value / voxel_size_m
        return math.floor(scaled + 0.5) if scaled >= 0.0 else math.ceil(scaled - 0.5)

    return (quantize(x), quantize(y), quantize(z))


def voxelize_points(
    points: Iterable[tuple[float, float, float]], voxel_size_m: float
) -> set[Voxel]:
    return {quantize_point(x, y, z, voxel_size_m) for x, y, z in points}


@dataclass
class StreamObservation:
    messages: int = 0
    first_raw_points: int | None = None
    last_raw_points: int | None = None
    first_voxels: int | None = None
    last_voxels: int | None = None
    current_voxels: set[Voxel] = field(default_factory=set)

    def update(self, voxels: set[Voxel], raw_points: int) -> None:
        if raw_points < 0:
            raise ValueError("raw_points must be non-negative")
        self.messages += 1
        if self.first_raw_points is None:
            self.first_raw_points = raw_points
            self.first_voxels = len(voxels)
        self.last_raw_points = raw_points
        self.last_voxels = len(voxels)
        self.current_voxels = voxels

    def summary(self) -> dict[str, int | None]:
        return {
            "messages": self.messages,
            "first_raw_points": self.first_raw_points,
            "last_raw_points": self.last_raw_points,
            "first_voxels": self.first_voxels,
            "last_voxels": self.last_voxels,
        }


class TeamOccupiedSurfaceVoxelLedger:
    """Keep emitted occupied-surface views and a frozen post-warmup baseline."""

    def __init__(self, agent_ids: Iterable[int]) -> None:
        identifiers = tuple(agent_ids)
        if not identifiers or len(identifiers) != len(set(identifiers)):
            raise ValueError("agent_ids must be non-empty and unique")
        self._streams = {
            agent_id: {name: StreamObservation() for name in sorted(STREAM_NAMES)}
            for agent_id in identifiers
        }
        self._baseline: set[Voxel] | None = None

    def record(self, agent_id: int, stream: str, voxels: set[Voxel], raw_points: int) -> None:
        if agent_id not in self._streams:
            raise ValueError(f"unknown agent_id {agent_id}")
        if stream not in STREAM_NAMES:
            raise ValueError(f"unsupported map stream {stream!r}")
        self._streams[agent_id][stream].update(voxels, raw_points)
        if self._baseline is None and self.ready:
            self._baseline = self.current_union()

    @property
    def ready(self) -> bool:
        return all(
            observation.messages > 0
            for streams in self._streams.values()
            for observation in streams.values()
        )

    def current_union(self) -> set[Voxel]:
        union: set[Voxel] = set()
        for streams in self._streams.values():
            for observation in streams.values():
                union.update(observation.current_voxels)
        return union

    def summary(self) -> dict[str, object]:
        final_union = self.current_union()
        baseline_size = None if self._baseline is None else len(self._baseline)
        final_size = len(final_union)
        return {
            "all_streams_ready": self.ready,
            "baseline_team_occupied_surface_voxel_union": baseline_size,
            "final_team_occupied_surface_voxel_union": final_size,
            "team_occupied_surface_voxel_union_growth": (
                None if baseline_size is None else final_size - baseline_size
            ),
            "agents": {
                str(agent_id): {
                    stream: observation.summary()
                    for stream, observation in sorted(streams.items())
                }
                for agent_id, streams in sorted(self._streams.items())
            },
        }
