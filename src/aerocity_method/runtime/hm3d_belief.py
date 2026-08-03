"""Public sparse 3D occupancy belief for HM3D exploration.

The evaluator may own a complete mesh or ESDF.  This module only stores voxels
that were produced by public sensor receipts.  Replaying the same receipt is
idempotent, which is required for receipt-grounded replay and fragment reuse.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from aerocity_method.contracts.exploration import BeliefVersion
from aerocity_method.contracts.io import canonical_sha256, finite_number, require_identifier

Point3 = tuple[float, float, float]
VoxelKey = tuple[int, int, int]
UNKNOWN = 0
FREE = 1
OCCUPIED = 2
_STATE_NAMES = {UNKNOWN: "unknown", FREE: "free", OCCUPIED: "occupied"}


def _point(values: tuple[float, float, float], name: str) -> Point3:
    if len(values) != 3:
        raise ValueError(f"{name} must contain three coordinates")
    return tuple(finite_number(value, f"{name}[{index}]") for index, value in enumerate(values))  # type: ignore[return-value]


def _distance(left: Point3, right: Point3) -> float:
    return math.sqrt(sum((left[index] - right[index]) ** 2 for index in range(3)))


def free_voxel_set_delta(
    before: set[VoxelKey] | frozenset[VoxelKey],
    after: set[VoxelKey] | frozenset[VoxelKey],
) -> tuple[frozenset[VoxelKey], frozenset[VoxelKey]]:
    """Return newly free and retracted-free public voxels for one update."""

    before_set = frozenset(before)
    after_set = frozenset(after)
    return after_set - before_set, before_set - after_set


@dataclass(frozen=True, slots=True)
class PublicRangeRayReceipt:
    """One public range/depth ray update with a stable source observation ID."""

    observation_id: str
    agent_id: str
    timestamp_s: float
    origin_m: Point3
    endpoint_m: Point3
    hit_occupied: bool

    def __post_init__(self) -> None:
        require_identifier(self.observation_id, "observation_id")
        require_identifier(self.agent_id, "agent_id")
        timestamp = finite_number(self.timestamp_s, "timestamp_s")
        if timestamp < 0.0:
            raise ValueError("timestamp_s must be non-negative")
        object.__setattr__(self, "timestamp_s", timestamp)
        object.__setattr__(self, "origin_m", _point(self.origin_m, "origin_m"))
        object.__setattr__(self, "endpoint_m", _point(self.endpoint_m, "endpoint_m"))
        if _distance(self.origin_m, self.endpoint_m) <= 1.0e-9:
            raise ValueError("range ray must have non-zero length")
        if not isinstance(self.hit_occupied, bool):
            raise ValueError("hit_occupied must be boolean")

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            "agent_id": self.agent_id,
            "timestamp_s": self.timestamp_s,
            "origin_m": self.origin_m,
            "endpoint_m": self.endpoint_m,
            "hit_occupied": self.hit_occupied,
        }


@dataclass(slots=True)
class SparseVoxelBelief:
    """Method-visible sparse occupancy map derived only from public receipts."""

    scene_id: str
    agent_id: str
    resolution_m: float
    reset_epoch: int = 0
    origin_m: Point3 = (0.0, 0.0, 0.0)
    _states: dict[VoxelKey, int] = field(default_factory=dict, init=False, repr=False)
    _receipts: set[str] = field(default_factory=set, init=False, repr=False)
    _voxel_receipts: dict[VoxelKey, set[str]] = field(
        default_factory=dict, init=False, repr=False
    )
    _last_timestamp_s: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        require_identifier(self.scene_id, "scene_id")
        require_identifier(self.agent_id, "agent_id")
        resolution = finite_number(self.resolution_m, "resolution_m")
        if resolution <= 0.0:
            raise ValueError("resolution_m must be positive")
        if (
            not isinstance(self.reset_epoch, int)
            or isinstance(self.reset_epoch, bool)
            or self.reset_epoch < 0
        ):
            raise ValueError("reset_epoch must be a non-negative integer")
        self.resolution_m = resolution
        self.origin_m = _point(self.origin_m, "origin_m")

    def world_to_voxel(self, point_m: Point3) -> VoxelKey:
        point = _point(point_m, "point_m")
        return tuple(
            math.floor((point[index] - self.origin_m[index]) / self.resolution_m)
            for index in range(3)
        )  # type: ignore[return-value]

    def voxel_center(self, key: VoxelKey) -> Point3:
        if len(key) != 3:
            raise ValueError("voxel key must be 3D")
        return tuple(
            self.origin_m[index] + (int(key[index]) + 0.5) * self.resolution_m
            for index in range(3)
        )  # type: ignore[return-value]

    def state(self, key: VoxelKey) -> int:
        return self._states.get(tuple(key), UNKNOWN)

    def set_state(self, key: VoxelKey, state: int) -> None:
        if state not in {FREE, OCCUPIED}:
            raise ValueError("public belief only stores observed free/occupied voxels")
        frozen_key = tuple(int(value) for value in key)
        current = self._states.get(frozen_key, UNKNOWN)
        if current == OCCUPIED and state == FREE:
            return
        self._states[frozen_key] = state

    def _ray_voxels(self, origin_m: Point3, endpoint_m: Point3) -> tuple[VoxelKey, ...]:
        distance_m = _distance(origin_m, endpoint_m)
        steps = max(1, int(math.ceil(distance_m / (self.resolution_m * 0.5))))
        keys: list[VoxelKey] = []
        seen: set[VoxelKey] = set()
        for step in range(steps + 1):
            alpha = step / steps
            point = tuple(
                origin_m[index] + alpha * (endpoint_m[index] - origin_m[index])
                for index in range(3)
            )  # type: ignore[assignment]
            key = self.world_to_voxel(point)
            if key not in seen:
                seen.add(key)
                keys.append(key)
        return tuple(keys)

    def integrate_ray(self, receipt: PublicRangeRayReceipt) -> bool:
        """Integrate one public ray.  Returns False for an idempotent replay."""

        if receipt.observation_id in self._receipts:
            return False
        if receipt.agent_id != self.agent_id:
            raise ValueError("receipt agent_id does not match this local belief")
        keys = self._ray_voxels(receipt.origin_m, receipt.endpoint_m)
        terminal = keys[-1]
        free_keys = keys[:-1] if receipt.hit_occupied else keys
        for key in free_keys:
            self.set_state(key, FREE)
            self._voxel_receipts.setdefault(key, set()).add(receipt.observation_id)
        if receipt.hit_occupied:
            self.set_state(terminal, OCCUPIED)
            self._voxel_receipts.setdefault(terminal, set()).add(receipt.observation_id)
        self._receipts.add(receipt.observation_id)
        self._last_timestamp_s = max(self._last_timestamp_s, receipt.timestamp_s)
        return True

    def merge_public(self, other: SparseVoxelBelief) -> None:
        """Merge another public belief without importing private evaluator state."""

        if (
            self.scene_id != other.scene_id
            or self.resolution_m != other.resolution_m
            or self.reset_epoch != other.reset_epoch
            or self.origin_m != other.origin_m
        ):
            raise ValueError("belief maps are not compatible for public merge")
        for key, state in other._states.items():
            self.set_state(key, state)
        for key, observation_ids in other._voxel_receipts.items():
            self._voxel_receipts.setdefault(key, set()).update(observation_ids)
        self._receipts.update(other._receipts)
        self._last_timestamp_s = max(self._last_timestamp_s, other._last_timestamp_s)

    @property
    def observed_free_count(self) -> int:
        return sum(state == FREE for state in self._states.values())

    @property
    def observed_occupied_count(self) -> int:
        return sum(state == OCCUPIED for state in self._states.values())

    @property
    def receipt_count(self) -> int:
        return len(self._receipts)

    def occupied_keys(self) -> tuple[VoxelKey, ...]:
        return tuple(sorted(key for key, state in self._states.items() if state == OCCUPIED))

    def free_keys(self) -> tuple[VoxelKey, ...]:
        return tuple(sorted(key for key, state in self._states.items() if state == FREE))

    def source_observation_ids(self, key: VoxelKey) -> tuple[str, ...]:
        """Return public receipts that support one observed voxel.

        This is intentionally provenance only: it exposes no mesh, ESDF, or
        unobserved-voxel information.  Candidate emitters use it to prove a
        frontier came from actual range sensing rather than a hand-written
        waypoint list.
        """

        frozen_key = tuple(int(value) for value in key)
        return tuple(sorted(self._voxel_receipts.get(frozen_key, set())))

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "agent_id": self.agent_id,
            "reset_epoch": self.reset_epoch,
            "resolution_m": self.resolution_m,
            "origin_m": self.origin_m,
            "last_timestamp_s": self._last_timestamp_s,
            "receipt_count": self.receipt_count,
            "voxels": [
                {"key": key, "state": _STATE_NAMES[state]}
                for key, state in sorted(self._states.items())
            ],
        }

    @property
    def content_sha256(self) -> str:
        return canonical_sha256(self.to_public_dict())

    def version(self) -> BeliefVersion:
        return BeliefVersion(
            scene_id=self.scene_id,
            agent_id=self.agent_id,
            reset_epoch=self.reset_epoch,
            timestamp_s=self._last_timestamp_s,
            resolution_m=self.resolution_m,
            content_sha256=self.content_sha256,
        )


__all__ = [
    "FREE",
    "OCCUPIED",
    "UNKNOWN",
    "free_voxel_set_delta",
    "Point3",
    "PublicRangeRayReceipt",
    "SparseVoxelBelief",
    "VoxelKey",
]
