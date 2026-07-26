"""Immutable scenario, episode, geometry, and hidden-target contracts.

`ScenarioSpec` freezes what is hidden in the world. `EpisodeSpec` freezes the
method-independent physical trial. `MethodSpec` binds one treatment arm to the
public episode without changing scenario, reachability, or physics identity.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol

SpatialPattern = Literal["dispersed", "mixed", "clustered"]
VerticalProfile = Literal["low-heavy", "balanced-3d", "high-access", "stratified-4"]
Occlusion = Literal["low", "medium", "high"]
Communication = Literal["full", "delayed", "limited"]
SplitRole = Literal["train", "validation", "test"]
FleetProfile = Literal["homogeneous-cf2x"]
FactorArm = Literal["Q1R1", "Q1R0", "Q0R1", "Q0R0"]
CooperationRequirement = Literal["required", "diagnostic-only"]
VisibilityProfile = Literal["clear", "haze", "smoke"]

_COMMUNICATION_DEFAULTS: dict[str, tuple[float, float, float, float]] = {
    # bandwidth (kb/s), one-way latency (ms), packet loss, radio range (m)
    "full": (2048.0, 0.0, 0.0, 60.0),
    "delayed": (512.0, 250.0, 0.05, 40.0),
    "limited": (64.0, 1000.0, 0.25, 20.0),
}


def _canonical_hash(data: dict[str, Any]) -> str:
    payload = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _finite(value: float, name: str) -> float:
    resolved = float(value)
    if not math.isfinite(resolved):
        raise ValueError(f"{name} must be finite")
    return 0.0 if resolved == 0.0 else resolved


def _integer(value: int, name: str, *, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return value


class VisibilityContract(Protocol):
    recognition_range_m: float
    camera_pitch_deg: float
    camera_horizontal_fov_deg: float
    camera_vertical_fov_deg: float


@dataclass(frozen=True, slots=True)
class VisibilitySpec:
    recognition_range_m: float
    camera_pitch_deg: float
    camera_horizontal_fov_deg: float
    camera_vertical_fov_deg: float

    def __post_init__(self) -> None:
        for name in (
            "recognition_range_m",
            "camera_pitch_deg",
            "camera_horizontal_fov_deg",
            "camera_vertical_fov_deg",
        ):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        if self.recognition_range_m <= 0.0:
            raise ValueError("recognition_range_m must be positive")
        if not 30.0 <= self.camera_horizontal_fov_deg <= 150.0:
            raise ValueError("camera_horizontal_fov_deg must be in [30, 150]")
        if not 30.0 <= self.camera_vertical_fov_deg <= 120.0:
            raise ValueError("camera_vertical_fov_deg must be in [30, 120]")


@dataclass(frozen=True, slots=True)
class Vec3:
    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        for name in ("x", "y", "z"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))

    def distance(self, other: Vec3) -> float:
        return ((self.x - other.x) ** 2 + (self.y - other.y) ** 2 + (self.z - other.z) ** 2) ** 0.5

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)


@dataclass(frozen=True, slots=True)
class PublicScenarioSpec:
    scene_id: str
    layout_hash: str
    overlay_hash: str
    catalogue_hash: str
    target_count: int
    spatial_pattern: SpatialPattern
    occlusion: Occlusion
    vertical_profile: VerticalProfile
    cluster_count: int
    cluster_radius_m: float
    cluster_fraction: float
    min_target_separation_m: float
    max_structure_clearance_m: float
    split_role: SplitRole
    generator_version: str
    viewpose_version: str

    def __post_init__(self) -> None:
        for name in ("scene_id", "layout_hash", "overlay_hash"):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"{name} must be non-empty")
        if not _is_sha256(self.catalogue_hash):
            raise ValueError("catalogue_hash must be a lowercase SHA-256 digest")
        _integer(self.target_count, "target_count")
        if self.target_count not in (8, 16, 24, 32, 48, 64):
            raise ValueError("target_count must be one of 8, 16, 24, 32, 48, 64")
        if self.spatial_pattern not in ("dispersed", "mixed", "clustered"):
            raise ValueError("unsupported spatial_pattern")
        if self.occlusion not in ("low", "medium", "high"):
            raise ValueError("unsupported occlusion")
        if self.vertical_profile not in (
            "low-heavy",
            "balanced-3d",
            "high-access",
            "stratified-4",
        ):
            raise ValueError("unsupported vertical_profile")
        _integer(self.cluster_count, "cluster_count")
        for name in (
            "cluster_radius_m",
            "cluster_fraction",
            "min_target_separation_m",
            "max_structure_clearance_m",
        ):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        if self.spatial_pattern == "dispersed":
            if (self.cluster_count, self.cluster_radius_m, self.cluster_fraction) != (0, 0.0, 0.0):
                raise ValueError("dispersed scenarios must disable cluster parameters")
        else:
            if self.cluster_count not in (2, 4, 8):
                raise ValueError("cluster_count must be one of 2, 4, 8")
            if self.cluster_radius_m not in (2.0, 4.0, 6.0):
                raise ValueError("cluster_radius_m must be one of 2, 4, 6")
            expected_fractions = (0.25, 0.5, 0.75) if self.spatial_pattern == "mixed" else (1.0,)
            if self.cluster_fraction not in expected_fractions:
                raise ValueError("cluster_fraction contradicts spatial_pattern")
        if self.min_target_separation_m not in (1.75, 2.5, 3.5):
            raise ValueError("min_target_separation_m must be one of 1.75, 2.5, 3.5")
        if self.max_structure_clearance_m not in (4.0, 6.0):
            raise ValueError("max_structure_clearance_m must be one of 4, 6")
        if self.split_role not in ("train", "validation", "test"):
            raise ValueError("unsupported split_role")
        if not self.generator_version or not self.viewpose_version:
            raise ValueError("generator and ViewPose versions must be non-empty")
    def canonical_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def public_hash(self) -> str:
        return _canonical_hash(self.canonical_dict())


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    scene_id: str
    layout_hash: str
    overlay_hash: str
    catalogue_hash: str
    seed: int
    target_count: int
    spatial_pattern: SpatialPattern
    occlusion: Occlusion
    vertical_profile: VerticalProfile
    cluster_count: int
    cluster_radius_m: float
    cluster_fraction: float
    min_target_separation_m: float = 1.75
    max_structure_clearance_m: float = 6.0
    split_role: SplitRole = "train"
    generator_version: str = "taskgen-4"
    viewpose_version: str = "viewpose-1"

    def __post_init__(self) -> None:
        for name in ("scene_id", "layout_hash", "overlay_hash"):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"{name} must be non-empty")
        if not _is_sha256(self.catalogue_hash):
            raise ValueError("catalogue_hash must be a lowercase SHA-256 digest")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        _integer(self.target_count, "target_count")
        if self.target_count not in (8, 16, 24, 32, 48, 64):
            raise ValueError("target_count must be one of 8, 16, 24, 32, 48, 64")
        if self.spatial_pattern not in ("dispersed", "mixed", "clustered"):
            raise ValueError("unsupported spatial_pattern")
        if self.occlusion not in ("low", "medium", "high"):
            raise ValueError("unsupported occlusion")
        if self.vertical_profile not in (
            "low-heavy",
            "balanced-3d",
            "high-access",
            "stratified-4",
        ):
            raise ValueError("unsupported vertical_profile")
        _integer(self.cluster_count, "cluster_count")
        for name in (
            "cluster_radius_m",
            "cluster_fraction",
            "min_target_separation_m",
            "max_structure_clearance_m",
        ):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        if self.spatial_pattern == "dispersed":
            if (self.cluster_count, self.cluster_radius_m, self.cluster_fraction) != (0, 0.0, 0.0):
                raise ValueError("dispersed scenarios must disable cluster parameters")
        else:
            if self.cluster_count not in (2, 4, 8):
                raise ValueError("cluster_count must be one of 2, 4, 8")
            if self.cluster_radius_m not in (2.0, 4.0, 6.0):
                raise ValueError("cluster_radius_m must be one of 2, 4, 6")
            expected_fractions = (0.25, 0.5, 0.75) if self.spatial_pattern == "mixed" else (1.0,)
            if self.cluster_fraction not in expected_fractions:
                raise ValueError("cluster_fraction contradicts spatial_pattern")
        if self.min_target_separation_m not in (1.75, 2.5, 3.5):
            raise ValueError("min_target_separation_m must be one of 1.75, 2.5, 3.5")
        if self.max_structure_clearance_m not in (4.0, 6.0):
            raise ValueError("max_structure_clearance_m must be one of 4, 6")
        if self.split_role not in ("train", "validation", "test"):
            raise ValueError("unsupported split_role")
        if not self.generator_version or not self.viewpose_version:
            raise ValueError("generator and ViewPose versions must be non-empty")
    def canonical_dict(self, *, public: bool = False) -> dict[str, Any]:
        if public:
            return self.public_spec.canonical_dict()
        return asdict(self)

    @property
    def public_spec(self) -> PublicScenarioSpec:
        return PublicScenarioSpec(
            self.scene_id,
            self.layout_hash,
            self.overlay_hash,
            self.catalogue_hash,
            self.target_count,
            self.spatial_pattern,
            self.occlusion,
            self.vertical_profile,
            self.cluster_count,
            self.cluster_radius_m,
            self.cluster_fraction,
            self.min_target_separation_m,
            self.max_structure_clearance_m,
            self.split_role,
            self.generator_version,
            self.viewpose_version,
        )

    @property
    def scenario_hash(self) -> str:
        return _canonical_hash(self.canonical_dict())

    @property
    def public_hash(self) -> str:
        return self.public_spec.public_hash


@dataclass(frozen=True, slots=True)
class PublicEpisodeSpec:
    scenario_public_hash: str
    fleet_size: int
    agent_start_pose_ids: tuple[str, ...]
    recognition_range_m: float
    camera_pitch_deg: float
    time_budget_s: float
    communication: Communication
    confirmation_frames: int
    camera_horizontal_fov_deg: float
    camera_vertical_fov_deg: float
    fleet_profile: FleetProfile
    communication_bandwidth_kbps: float
    communication_latency_ms: float
    communication_packet_loss_rate: float
    communication_range_m: float
    controller_version: str
    guard_version: str
    energy_budget_j: float = 1.0
    visibility_profile: VisibilityProfile = "clear"
    minimum_rgb_contrast: float = 0.05

    def __post_init__(self) -> None:
        if not _is_sha256(self.scenario_public_hash):
            raise ValueError("scenario_public_hash must be a lowercase SHA-256 digest")
        _integer(self.fleet_size, "fleet_size", minimum=1)
        object.__setattr__(self, "agent_start_pose_ids", tuple(self.agent_start_pose_ids))
        if self.fleet_size not in (1, 2, 4, 8):
            raise ValueError("fleet_size must be one of 1, 2, 4, 8")
        if len(self.agent_start_pose_ids) != self.fleet_size:
            raise ValueError("agent_start_pose_ids must contain one start per fleet member")
        if any(not pose_id for pose_id in self.agent_start_pose_ids):
            raise ValueError("agent start pose IDs must be non-empty")
        if len(set(self.agent_start_pose_ids)) != len(self.agent_start_pose_ids):
            raise ValueError("agent start pose IDs must be unique")
        for name in (
            "recognition_range_m",
            "camera_pitch_deg",
            "time_budget_s",
            "camera_horizontal_fov_deg",
            "camera_vertical_fov_deg",
            "communication_bandwidth_kbps",
            "communication_latency_ms",
            "communication_packet_loss_rate",
            "communication_range_m",
            "energy_budget_j",
            "minimum_rgb_contrast",
        ):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        if self.recognition_range_m not in (6.0, 10.0, 14.0):
            raise ValueError("recognition_range_m must be one of 6, 10, 14")
        if self.visibility_profile not in ("clear", "haze", "smoke"):
            raise ValueError("visibility_profile must be clear, haze, or smoke")
        if not 0.0 < self.minimum_rgb_contrast <= 1.0:
            raise ValueError("minimum_rgb_contrast must be in (0, 1]")
        if self.camera_pitch_deg not in (0.0, 15.0, 30.0):
            raise ValueError("camera_pitch_deg must be one of 0, 15, 30 degrees")
        VisibilitySpec(
            self.recognition_range_m,
            self.camera_pitch_deg,
            self.camera_horizontal_fov_deg,
            self.camera_vertical_fov_deg,
        )
        if self.time_budget_s not in (120.0, 300.0, 600.0):
            raise ValueError("time_budget_s must be one of 120, 300, 600 seconds")
        _integer(self.confirmation_frames, "confirmation_frames", minimum=1)
        if self.confirmation_frames not in (1, 3, 5):
            raise ValueError("confirmation_frames must be one of 1, 3, 5")
        if self.fleet_profile != "homogeneous-cf2x":
            raise ValueError("unsupported fleet_profile")
        if self.communication not in _COMMUNICATION_DEFAULTS:
            raise ValueError("unsupported communication mode")
        if not self.controller_version or not self.guard_version:
            raise ValueError("controller and guard versions must be non-empty")
        communication_values = (
            self.communication_bandwidth_kbps,
            self.communication_latency_ms,
            self.communication_packet_loss_rate,
            self.communication_range_m,
        )
        if any(not math.isfinite(float(value)) for value in communication_values):
            raise ValueError("communication parameters must be finite")
        if (
            self.communication_bandwidth_kbps <= 0.0
            or self.communication_latency_ms < 0.0
            or not 0.0 <= self.communication_packet_loss_rate < 1.0
            or self.communication_range_m <= 0.0
            or self.energy_budget_j <= 0.0
        ):
            raise ValueError("communication or energy parameters are outside their physical ranges")

    def canonical_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def public_hash(self) -> str:
        return _canonical_hash(self.canonical_dict())


@dataclass(frozen=True, slots=True)
class MethodSpec:
    """Public treatment identity, separate from the paired physical episode."""

    episode_public_hash: str
    method_id: str
    factor_arm: FactorArm
    method_version: str = "contextual-qdr-1"
    descriptor_bins: int = 8
    context_bins: int = 8
    cooperation_requirement: CooperationRequirement = "required"
    candidate_budget: int = 32
    archive_parent_fraction: float = 0.5
    rl_discount: float = 0.95
    rl_learning_rate: float = 0.20

    def __post_init__(self) -> None:
        if not _is_sha256(self.episode_public_hash):
            raise ValueError("episode_public_hash must be a lowercase SHA-256 digest")
        if not self.method_id or not self.method_version:
            raise ValueError("method ID and version must be non-empty")
        if self.factor_arm not in ("Q1R1", "Q1R0", "Q0R1", "Q0R0"):
            raise ValueError("unsupported factor_arm")
        if self.cooperation_requirement not in ("required", "diagnostic-only"):
            raise ValueError("unsupported cooperation_requirement")
        for name in ("descriptor_bins", "context_bins"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 2:
                raise ValueError(f"{name} must be an integer of at least two")
        if (
            not isinstance(self.candidate_budget, int)
            or isinstance(self.candidate_budget, bool)
            or self.candidate_budget < 2
        ):
            raise ValueError("candidate_budget must be an integer of at least two")
        for name in ("archive_parent_fraction", "rl_discount", "rl_learning_rate"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        if not 0.0 <= self.archive_parent_fraction <= 1.0:
            raise ValueError("archive_parent_fraction must be in [0, 1]")
        if not 0.0 <= self.rl_discount < 1.0:
            raise ValueError("rl_discount must be in [0, 1)")
        if not 0.0 < self.rl_learning_rate <= 1.0:
            raise ValueError("rl_learning_rate must be in (0, 1]")

    def canonical_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def method_hash(self) -> str:
        return _canonical_hash(self.canonical_dict())


@dataclass(frozen=True, slots=True)
class EpisodeSpec:
    scenario_hash: str
    scenario_public_hash: str
    episode_seed: int
    fleet_size: int
    agent_start_pose_ids: tuple[str, ...]
    recognition_range_m: float
    camera_pitch_deg: float
    time_budget_s: float
    communication: Communication
    confirmation_frames: int = 3
    # The wide 90x60 default made one fixed flight height see 28/32 native
    # targets in the centre task. The frozen 60x45 sensor keeps the same N0
    # while preserving a measurable vertical-search requirement.
    camera_horizontal_fov_deg: float = 60.0
    camera_vertical_fov_deg: float = 45.0
    fleet_profile: FleetProfile = "homogeneous-cf2x"
    communication_bandwidth_kbps: float | None = None
    communication_latency_ms: float | None = None
    communication_packet_loss_rate: float | None = None
    communication_range_m: float | None = None
    controller_version: str = "controller-1"
    guard_version: str = "guard-1"
    energy_budget_j: float | None = None
    visibility_profile: VisibilityProfile = "clear"
    minimum_rgb_contrast: float = 0.05

    def __post_init__(self) -> None:
        if not _is_sha256(self.scenario_hash):
            raise ValueError("scenario_hash must be a lowercase SHA-256 digest")
        if not _is_sha256(self.scenario_public_hash):
            raise ValueError("scenario_public_hash must be a lowercase SHA-256 digest")
        if (
            not isinstance(self.episode_seed, int)
            or isinstance(self.episode_seed, bool)
            or self.episode_seed < 0
        ):
            raise ValueError("episode_seed must be a non-negative integer")
        _integer(self.fleet_size, "fleet_size", minimum=1)
        object.__setattr__(self, "agent_start_pose_ids", tuple(self.agent_start_pose_ids))
        if self.fleet_size not in (1, 2, 4, 8):
            raise ValueError("fleet_size must be one of 1, 2, 4, 8")
        if len(self.agent_start_pose_ids) != self.fleet_size:
            raise ValueError("agent_start_pose_ids must contain one start per fleet member")
        if any(not pose_id for pose_id in self.agent_start_pose_ids):
            raise ValueError("agent start pose IDs must be non-empty")
        if len(set(self.agent_start_pose_ids)) != len(self.agent_start_pose_ids):
            raise ValueError("agent start pose IDs must be unique")
        for name in (
            "recognition_range_m",
            "camera_pitch_deg",
            "time_budget_s",
            "camera_horizontal_fov_deg",
            "camera_vertical_fov_deg",
            "minimum_rgb_contrast",
        ):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        if self.recognition_range_m not in (6.0, 10.0, 14.0):
            raise ValueError("recognition_range_m must be one of 6, 10, 14")
        if self.visibility_profile not in ("clear", "haze", "smoke"):
            raise ValueError("visibility_profile must be clear, haze, or smoke")
        if not 0.0 < self.minimum_rgb_contrast <= 1.0:
            raise ValueError("minimum_rgb_contrast must be in (0, 1]")
        if self.camera_pitch_deg not in (0.0, 15.0, 30.0):
            raise ValueError("camera_pitch_deg must be one of 0, 15, 30 degrees")
        if self.time_budget_s not in (120.0, 300.0, 600.0):
            raise ValueError("time_budget_s must be one of 120, 300, 600 seconds")
        _integer(self.confirmation_frames, "confirmation_frames", minimum=1)
        if self.confirmation_frames not in (1, 3, 5):
            raise ValueError("confirmation_frames must be one of 1, 3, 5")
        if self.fleet_profile != "homogeneous-cf2x":
            raise ValueError("unsupported fleet_profile")
        if self.communication not in _COMMUNICATION_DEFAULTS:
            raise ValueError("unsupported communication mode")
        if not self.controller_version or not self.guard_version:
            raise ValueError("controller and guard versions must be non-empty")
        VisibilitySpec(
            self.recognition_range_m,
            self.camera_pitch_deg,
            self.camera_horizontal_fov_deg,
            self.camera_vertical_fov_deg,
        )
        defaults = _COMMUNICATION_DEFAULTS[self.communication]
        values = (
            self.communication_bandwidth_kbps,
            self.communication_latency_ms,
            self.communication_packet_loss_rate,
            self.communication_range_m,
        )
        resolved = tuple(
            _finite(default if value is None else value, name)
            for value, default, name in zip(
                values,
                defaults,
                (
                    "communication_bandwidth_kbps",
                    "communication_latency_ms",
                    "communication_packet_loss_rate",
                    "communication_range_m",
                ),
                strict=True,
            )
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
        resolved_energy = _finite(
            self.fleet_size * self.time_budget_s * 25.0
            if self.energy_budget_j is None
            else self.energy_budget_j,
            "energy_budget_j",
        )
        if resolved_energy <= 0.0:
            raise ValueError("energy_budget_j must be positive")
        object.__setattr__(self, "energy_budget_j", resolved_energy)

    @classmethod
    def from_scenario(
        cls,
        scenario: ScenarioSpec,
        *,
        fleet_size: int,
        recognition_range_m: float,
        camera_pitch_deg: float,
        time_budget_s: float,
        communication: Communication,
        agent_start_pose_ids: tuple[str, ...],
        episode_seed: int = 0,
        **options: Any,
    ) -> EpisodeSpec:
        return cls(
            scenario_hash=scenario.scenario_hash,
            scenario_public_hash=scenario.public_hash,
            episode_seed=episode_seed,
            fleet_size=fleet_size,
            agent_start_pose_ids=tuple(agent_start_pose_ids),
            recognition_range_m=float(recognition_range_m),
            camera_pitch_deg=float(camera_pitch_deg),
            time_budget_s=float(time_budget_s),
            communication=communication,
            **options,
        )

    @property
    def visibility(self) -> VisibilitySpec:
        return VisibilitySpec(
            self.recognition_range_m,
            self.camera_pitch_deg,
            self.camera_horizontal_fov_deg,
            self.camera_vertical_fov_deg,
        )

    @property
    def communication_contract(self) -> dict[str, float | str | None]:
        return {
            "mode": self.communication,
            "bandwidth_kbps": self.communication_bandwidth_kbps,
            "latency_ms": self.communication_latency_ms,
            "packet_loss_rate": self.communication_packet_loss_rate,
            "range_m": self.communication_range_m,
        }

    def canonical_dict(self, *, public: bool = False) -> dict[str, Any]:
        if public:
            return self.public_spec.canonical_dict()
        return asdict(self)

    @property
    def public_spec(self) -> PublicEpisodeSpec:
        return PublicEpisodeSpec(
            self.scenario_public_hash,
            self.fleet_size,
            self.agent_start_pose_ids,
            self.recognition_range_m,
            self.camera_pitch_deg,
            self.time_budget_s,
            self.communication,
            self.confirmation_frames,
            self.camera_horizontal_fov_deg,
            self.camera_vertical_fov_deg,
            self.fleet_profile,
            float(self.communication_bandwidth_kbps),
            float(self.communication_latency_ms),
            float(self.communication_packet_loss_rate),
            float(self.communication_range_m),
            self.controller_version,
            self.guard_version,
            float(self.energy_budget_j),
            self.visibility_profile,
            self.minimum_rgb_contrast,
        )

    @property
    def episode_hash(self) -> str:
        return _canonical_hash(self.canonical_dict())

    @property
    def public_hash(self) -> str:
        return self.public_spec.public_hash


@dataclass(frozen=True, slots=True)
class ViewPose:
    pose_id: str
    position: Vec3
    look_at: Vec3
    region: str
    altitude_band: int
    legal: bool = True

    def __post_init__(self) -> None:
        if not self.pose_id or not self.region:
            raise ValueError("ViewPose ID and region must be non-empty")
        if not isinstance(self.altitude_band, int) or isinstance(self.altitude_band, bool):
            raise ValueError("ViewPose altitude_band must be an integer")
        if not isinstance(self.legal, bool):
            raise ValueError("ViewPose legal must be a boolean")
        _ = self._base_angles()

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

    @property
    def heading_deg(self) -> float:
        yaw, _pitch = self._base_angles()
        return math.degrees(yaw) % 360.0

    def heading_to_deg(self, point: Vec3) -> float:
        return math.degrees(
            math.atan2(point.y - self.position.y, point.x - self.position.x)
        ) % 360.0

    def visible_at_any_heading(
        self, point: Vec3, visibility: VisibilityContract
    ) -> bool:
        """Visibility union over the yaw command available at this ViewPose."""
        return self.visible_from(
            point, visibility, heading_deg=self.heading_to_deg(point)
        )

    def visible_from(
        self,
        point: Vec3,
        visibility: VisibilityContract,
        *,
        heading_deg: float | None = None,
    ) -> bool:
        if not self.legal:
            return False
        delta = Vec3(
            point.x - self.position.x,
            point.y - self.position.y,
            point.z - self.position.z,
        )
        distance = delta.distance(Vec3(0.0, 0.0, 0.0))
        if distance == 0.0 or distance > visibility.recognition_range_m:
            return False
        base_yaw, base_pitch = self._base_angles()
        yaw = base_yaw if heading_deg is None else math.radians(float(heading_deg))
        target_yaw = math.atan2(delta.y, delta.x)
        target_pitch = math.atan2(delta.z, math.hypot(delta.x, delta.y))
        yaw_error = abs((target_yaw - yaw + math.pi) % (2.0 * math.pi) - math.pi)
        pitch_error = abs(
            target_pitch - (base_pitch - math.radians(visibility.camera_pitch_deg))
        )
        return (
            yaw_error <= math.radians(visibility.camera_horizontal_fov_deg) / 2.0
            and pitch_error <= math.radians(visibility.camera_vertical_fov_deg) / 2.0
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
    structure_type: str
    spatial_component: Literal["dispersed", "clustered"]
    cluster_id: str | None
    eligible_pose_count: int
    blocked_pose_count: int
    occlusion_ratio: float
    visible_azimuth_span_deg: float
    nearest_witness_distance_m: float
    visibility_evidence_kind: str
    occupancy_evidence_kind: str
    witness_pose_ids: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.target_id or not self.region or not self.structure_type:
            raise ValueError("target ID, region, and structure type must be non-empty")
        if not isinstance(self.altitude_band, int) or isinstance(self.altitude_band, bool):
            raise ValueError("target altitude_band must be an integer")
        if self.altitude_band not in range(4):
            raise ValueError("target altitude_band must be in [0, 3]")
        if self.occlusion_level not in ("low", "medium", "high"):
            raise ValueError("unsupported target occlusion_level")
        if self.spatial_component not in ("dispersed", "clustered"):
            raise ValueError("unsupported target spatial_component")
        if self.spatial_component == "dispersed" and self.cluster_id is not None:
            raise ValueError("dispersed target cannot carry cluster_id")
        if self.spatial_component == "clustered" and not self.cluster_id:
            raise ValueError("clustered target requires cluster_id")
        _integer(self.eligible_pose_count, "eligible_pose_count")
        _integer(self.blocked_pose_count, "blocked_pose_count")
        if self.blocked_pose_count > self.eligible_pose_count:
            raise ValueError("blocked_pose_count cannot exceed eligible_pose_count")
        object.__setattr__(self, "witness_pose_ids", tuple(self.witness_pose_ids))
        for name in (
            "obstacle_clearance_m",
            "structural_distance_m",
            "local_occupancy",
            "occlusion_ratio",
            "visible_azimuth_span_deg",
            "nearest_witness_distance_m",
        ):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        if not 0.0 <= self.local_occupancy <= 1.0:
            raise ValueError("local_occupancy must be in [0, 1]")
        if not 0.0 <= self.occlusion_ratio <= 1.0:
            raise ValueError("occlusion_ratio must be in [0, 1]")
        if not 0.0 <= self.visible_azimuth_span_deg <= 360.0:
            raise ValueError("visible_azimuth_span_deg must be in [0, 360]")
        if self.nearest_witness_distance_m <= 0.0:
            raise ValueError("nearest_witness_distance_m must be positive")
        if not self.visibility_evidence_kind or not self.occupancy_evidence_kind:
            raise ValueError("target geometry evidence kinds must be non-empty")
        if len(set(self.witness_pose_ids)) != len(self.witness_pose_ids):
            raise ValueError("target witness pose IDs must be unique")
        if any(not isinstance(pose_id, str) or not pose_id for pose_id in self.witness_pose_ids):
            raise ValueError("target witness pose IDs must be non-empty strings")


@dataclass(frozen=True, slots=True)
class TargetManifest:
    scenario_hash: str
    targets: tuple[Target, ...]
    generator_version: str
    private: bool = True

    def __post_init__(self) -> None:
        if not _is_sha256(self.scenario_hash):
            raise ValueError("manifest scenario_hash must be a lowercase SHA-256 digest")
        object.__setattr__(self, "targets", tuple(self.targets))
        if any(not isinstance(target, Target) for target in self.targets):
            raise ValueError("manifest targets must be Target instances")
        if len(self.ids()) != len(self.targets):
            raise ValueError("target IDs must be unique")
        if not self.generator_version:
            raise ValueError("generator_version must be non-empty")
        if not isinstance(self.private, bool):
            raise ValueError("manifest private flag must be a boolean")

    def ids(self) -> frozenset[str]:
        return frozenset(target.target_id for target in self.targets)

    @property
    def manifest_hash(self) -> str:
        return _canonical_hash(self.as_dict())

    def as_dict(self) -> dict[str, Any]:
        return {
            "scenario_hash": self.scenario_hash,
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
