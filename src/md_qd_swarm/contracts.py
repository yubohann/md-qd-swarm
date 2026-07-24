"""Shared immutable contracts.

The public task contains enough information to reproduce the mission conditions,
but never exposes the evaluator seed or hidden target coordinates.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Density = Literal["dispersed", "mixed", "clustered"]
Occlusion = Literal["low", "medium", "high"]
Communication = Literal["full", "delayed", "limited"]
SplitRole = Literal["train", "validation", "test"]
FleetProfile = Literal["homogeneous-cf2x"]

_COMMUNICATION_DEFAULTS: dict[str, tuple[float, float, float, float]] = {
    # bandwidth (kb/s), one-way latency (ms), packet loss, radio range (m)
    "full": (2048.0, 0.0, 0.0, 60.0),
    "delayed": (512.0, 250.0, 0.05, 40.0),
    "limited": (64.0, 1000.0, 0.25, 20.0),
}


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
    camera_horizontal_fov_deg: float = 90.0
    camera_vertical_fov_deg: float = 60.0
    fleet_profile: FleetProfile = "homogeneous-cf2x"
    communication_bandwidth_kbps: float | None = None
    communication_latency_ms: float | None = None
    communication_packet_loss_rate: float | None = None
    communication_range_m: float | None = None

    def __post_init__(self) -> None:
        if self.target_count not in (8, 16, 32, 48):
            raise ValueError("target_count must be one of 8, 16, 32, 48")
        if self.fleet_size not in (2, 4, 8):
            raise ValueError("fleet_size must be one of 2, 4, 8")
        if self.recognition_range_m not in (6.0, 10.0, 14.0):
            raise ValueError("recognition_range_m must be one of 6, 10, 14")
        if self.camera_pitch_deg not in (0.0, 15.0, 30.0):
            raise ValueError("camera_pitch_deg must be one of 0, 15, 30 degrees")
        if not 30.0 <= self.camera_horizontal_fov_deg <= 150.0:
            raise ValueError("camera_horizontal_fov_deg must be in [30, 150]")
        if not 30.0 <= self.camera_vertical_fov_deg <= 120.0:
            raise ValueError("camera_vertical_fov_deg must be in [30, 120]")
        if self.time_budget_s not in (120.0, 300.0, 600.0):
            raise ValueError("time_budget_s must be one of 120, 300, 600 seconds")
        if self.confirmation_frames not in (1, 3, 5):
            raise ValueError("confirmation_frames must be one of 1, 3, 5")
        if self.vertical_profile != "stratified-4":
            raise ValueError("only the stratified-4 vertical profile is supported")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.fleet_profile != "homogeneous-cf2x":
            raise ValueError("unsupported fleet_profile")
        if self.communication not in _COMMUNICATION_DEFAULTS:
            raise ValueError("unsupported communication mode")
        defaults = _COMMUNICATION_DEFAULTS[self.communication]
        values = (
            self.communication_bandwidth_kbps,
            self.communication_latency_ms,
            self.communication_packet_loss_rate,
            self.communication_range_m,
        )
        resolved = tuple(
            default if value is None else float(value)
            for value, default in zip(values, defaults, strict=True)
        )
        if (
            resolved[0] <= 0.0
            or resolved[1] < 0.0
            or not 0.0 <= resolved[2] < 1.0
            or resolved[3] <= 0.0
        ):
            raise ValueError("communication parameters are outside their physical ranges")
        object.__setattr__(self, "communication_bandwidth_kbps", resolved[0])
        object.__setattr__(self, "communication_latency_ms", resolved[1])
        object.__setattr__(self, "communication_packet_loss_rate", resolved[2])
        object.__setattr__(self, "communication_range_m", resolved[3])

    @property
    def communication_contract(self) -> dict[str, float | str]:
        """Resolved public radio assumptions; runtime receipts measure outcomes."""
        return {
            "mode": self.communication,
            "bandwidth_kbps": self.communication_bandwidth_kbps,
            "latency_ms": self.communication_latency_ms,
            "packet_loss_rate": self.communication_packet_loss_rate,
            "range_m": self.communication_range_m,
        }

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

    def _base_angles(self) -> tuple[float, float]:
        delta = Vec3(
            self.look_at.x - self.position.x,
            self.look_at.y - self.position.y,
            self.look_at.z - self.position.z,
        )
        horizontal = math.hypot(delta.x, delta.y)
        if horizontal == 0.0 and delta.z == 0.0:
            raise ValueError(f"ViewPose {self.pose_id} has no viewing direction")
        return math.atan2(delta.y, delta.x), math.atan2(delta.z, horizontal)

    def visible_from(self, point: Vec3, task: TaskSpec) -> bool:
        """Check range and a rectangular 3-D camera cone, without target truth."""
        if not self.legal:
            return False
        delta = Vec3(
            point.x - self.position.x,
            point.y - self.position.y,
            point.z - self.position.z,
        )
        distance = delta.distance(Vec3(0.0, 0.0, 0.0))
        if distance == 0.0 or distance > task.recognition_range_m:
            return False
        yaw, base_pitch = self._base_angles()
        target_yaw = math.atan2(delta.y, delta.x)
        target_pitch = math.atan2(delta.z, math.hypot(delta.x, delta.y))
        yaw_error = abs((target_yaw - yaw + math.pi) % (2.0 * math.pi) - math.pi)
        pitch_error = abs(target_pitch - (base_pitch - math.radians(task.camera_pitch_deg)))
        return (
            yaw_error <= math.radians(task.camera_horizontal_fov_deg) / 2.0
            and pitch_error <= math.radians(task.camera_vertical_fov_deg) / 2.0
        )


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
