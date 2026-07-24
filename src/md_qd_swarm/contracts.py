"""Shared immutable contracts.

The public task contains enough information to reproduce the mission conditions,
but never exposes the evaluator seed or hidden target coordinates.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Density = Literal["dispersed", "mixed", "clustered"]
Occlusion = Literal["low", "medium", "high"]
Communication = Literal["full", "delayed", "limited"]
SplitRole = Literal["train", "validation", "test"]


@dataclass(frozen=True, slots=True)
class Vec3:
    x: float
    y: float
    z: float

    def distance(self, other: Vec3) -> float:
        return ((self.x - other.x) ** 2 + (self.y - other.y) ** 2 + (self.z - other.z) ** 2) ** 0.5

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)


@dataclass(frozen=True, slots=True)
class TaskSpec:
    scene_id: str
    layout_hash: str
    overlay_hash: str
    seed: int
    target_count: int
    density: Density
    occlusion: Occlusion
    vertical_profile: str
    fleet_size: int
    recognition_range_m: float
    camera_pitch_deg: float
    time_budget_s: float
    communication: Communication
    confirmation_frames: int = 3
    split_role: SplitRole = "train"
    generator_version: str = "taskgen-1"
    viewpose_version: str = "viewpose-1"
    controller_version: str = "controller-1"
    guard_version: str = "guard-1"

    def __post_init__(self) -> None:
        if self.target_count not in (8, 16, 32, 48):
            raise ValueError("target_count must be one of 8, 16, 32, 48")
        if self.fleet_size not in (2, 4, 8):
            raise ValueError("fleet_size must be one of 2, 4, 8")
        if self.recognition_range_m not in (6.0, 10.0, 14.0):
            raise ValueError("recognition_range_m must be one of 6, 10, 14")
        if self.camera_pitch_deg not in (0.0, 15.0, 30.0):
            raise ValueError("camera_pitch_deg must be one of 0, 15, 30 degrees")
        if self.time_budget_s not in (120.0, 300.0, 600.0):
            raise ValueError("time_budget_s must be one of 120, 300, 600 seconds")
        if self.confirmation_frames not in (1, 3, 5):
            raise ValueError("confirmation_frames must be one of 1, 3, 5")
        if self.vertical_profile != "stratified-4":
            raise ValueError("only the stratified-4 vertical profile is supported")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")

    def canonical_dict(self, *, public: bool = False) -> dict[str, Any]:
        data = asdict(self)
        if public:
            data.pop("seed", None)
        return data

    @property
    def task_hash(self) -> str:
        payload = json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(payload).hexdigest()

    @property
    def public_hash(self) -> str:
        payload = json.dumps(
            self.canonical_dict(public=True), sort_keys=True, separators=(",", ":")
        ).encode()
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class ViewPose:
    pose_id: str
    position: Vec3
    look_at: Vec3
    region: str
    altitude_band: int
    legal: bool = True


@dataclass(frozen=True, slots=True)
class Target:
    target_id: str
    position: Vec3
    region: str
    altitude_band: int
    occlusion_level: Occlusion
    obstacle_clearance_m: float
    structural_distance_m: float
    local_occupancy: float
    witness_pose_ids: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class TargetManifest:
    task_hash: str
    targets: tuple[Target, ...]
    generator_version: str
    private: bool = True

    def ids(self) -> frozenset[str]:
        return frozenset(target.target_id for target in self.targets)

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_hash": self.task_hash,
            "generator_version": self.generator_version,
            "private": self.private,
            "targets": [
                {
                    **asdict(target),
                    "position": asdict(target.position),
                    "witness_pose_ids": list(target.witness_pose_ids),
                }
                for target in self.targets
            ],
        }
