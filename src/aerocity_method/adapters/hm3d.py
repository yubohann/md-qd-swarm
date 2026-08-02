"""Fail-closed contracts for a multi-UAV task protocol derived from HM3D.

HM3D supplies scanned building geometry and official scene splits.  The
multi-UAV flight, sensing, target-confirmation and failure protocol is owned
by this project and must not be confused with an HM3D-native benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from aerocity_method.contracts.io import (
    canonical_sha256,
    finite_number,
    read_json_object,
    require_identifier,
    require_sha256,
)
from aerocity_method.contracts.privacy import walk_public_payload

HM3D_PROTOCOL_SCHEMA_VERSION = "hm3d-multi-uav-search-v1"
_SPLITS = frozenset({"train", "validation", "test"})
_FLIGHT_REPRESENTATIONS = frozenset({"voxel_esdf_3d", "mesh_distance_field_3d"})
_ASSET_ORIGINS = frozenset({"official_hm3d"})
_SUITABILITY_VERDICTS = frozenset({"pending", "eligible", "ineligible"})
_FIXED_ALTITUDE_COMPARISONS = frozenset(
    {"not_run", "no_material_difference", "material_3d_pressure"}
)
_TASK_INTERFACE = "hm3d-derived-multi-uav-active-search-3d"


def _positive(value: float, name: str) -> float:
    value = finite_number(value, name)
    if value <= 0.0:
        raise ValueError(f"{name} must be positive")
    return value


def _vec3(values: tuple[float, float, float], name: str) -> tuple[float, float, float]:
    if len(values) != 3:
        raise ValueError(f"{name} must contain three values")
    return tuple(finite_number(value, name) for value in values)  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class HM3DSceneRecord:
    """Auditable source scene metadata; it does not claim the asset is local."""

    scene_id: str
    split: str
    asset_sha256: str
    source_version: str
    coordinate_frame: str
    bounds_m: tuple[float, float, float]
    flight_space_manifest_hash: str
    flight_space_status: str = "pending"
    scene_path: str | None = None
    asset_origin: str = "official_hm3d"

    def __post_init__(self) -> None:
        scene_id = require_identifier(self.scene_id.strip(), "scene_id")
        object.__setattr__(self, "scene_id", scene_id)
        if self.split not in _SPLITS:
            raise ValueError(f"unsupported HM3D split {self.split!r}")
        require_sha256(self.asset_sha256, "asset_sha256")
        require_identifier(self.source_version, "source_version")
        require_identifier(self.coordinate_frame, "coordinate_frame")
        bounds = _vec3(self.bounds_m, "bounds_m")
        if any(value <= 0.0 for value in bounds):
            raise ValueError("bounds_m must be positive")
        object.__setattr__(self, "bounds_m", bounds)
        require_sha256(self.flight_space_manifest_hash, "flight_space_manifest_hash")
        if self.flight_space_status not in {"pending", "validated_3d"}:
            raise ValueError("flight_space_status must be pending or validated_3d")
        if self.scene_path is not None:
            require_identifier(self.scene_path, "scene_path")
        if self.asset_origin not in _ASSET_ORIGINS:
            raise ValueError(
                "an HM3D manifest may only contain official_hm3d assets; "
                "procedural scenes belong to a separately labelled pretraining suite"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "split": self.split,
            "asset_sha256": self.asset_sha256,
            "source_version": self.source_version,
            "coordinate_frame": self.coordinate_frame,
            "bounds_m": self.bounds_m,
            "flight_space_manifest_hash": self.flight_space_manifest_hash,
            "flight_space_status": self.flight_space_status,
            "scene_path": self.scene_path,
            "asset_origin": self.asset_origin,
        }


@dataclass(frozen=True, slots=True)
class HM3DFlightSpaceRecord:
    """Three-dimensional free-flight representation derived from one scene."""

    scene_id: str
    source_geometry_sha256: str
    manifest_hash: str
    representation: str
    dimension: int
    resolution_m: float
    collision_geometry_sha256: str
    free_flight_validated: bool
    generator_version: str

    def __post_init__(self) -> None:
        require_identifier(self.scene_id, "scene_id")
        require_sha256(self.source_geometry_sha256, "source_geometry_sha256")
        require_sha256(self.manifest_hash, "manifest_hash")
        if self.representation not in _FLIGHT_REPRESENTATIONS:
            raise ValueError(
                "HM3D flight space must be a 3D distance/occupancy representation;"
                " a 2D navmesh cannot authorize free flight"
            )
        if self.dimension != 3:
            raise ValueError("HM3D flight space dimension must be 3")
        _positive(self.resolution_m, "resolution_m")
        require_sha256(self.collision_geometry_sha256, "collision_geometry_sha256")
        if not self.free_flight_validated:
            raise ValueError("unvalidated flight space cannot enter an experiment")
        require_identifier(self.generator_version, "generator_version")

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "source_geometry_sha256": self.source_geometry_sha256,
            "manifest_hash": self.manifest_hash,
            "representation": self.representation,
            "dimension": self.dimension,
            "resolution_m": self.resolution_m,
            "collision_geometry_sha256": self.collision_geometry_sha256,
            "free_flight_validated": self.free_flight_validated,
            "generator_version": self.generator_version,
        }


@dataclass(frozen=True, slots=True)
class HM3DThreeDSuitabilityAudit:
    """Evidence that one official HM3D scene supplies genuine UAV 3D pressure.

    HM3D meshes are three-dimensional, but a particular scene can still be a
    poor *free-flight* task after vehicle clearance is applied.  This record
    prevents floor count or a Habitat 2D navmesh from being used as a proxy.
    ``eligible`` is intentionally demanding: it requires both 3D free-space
    evidence and a frozen comparison against a fixed-altitude control.
    """

    scene_id: str
    source_geometry_sha256: str
    flight_space_manifest_hash: str
    vehicle_clearance_m: float
    vertical_span_m: float | None
    free_flight_volume_m3: float | None
    connected_height_band_count: int | None
    vertical_opportunity_fraction: float | None
    fixed_altitude_control_delta: float | None
    fixed_altitude_comparison: str
    verdict: str
    audit_version: str
    evidence_sha256: str
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        require_identifier(self.scene_id, "scene_id")
        require_sha256(self.source_geometry_sha256, "source_geometry_sha256")
        require_sha256(self.flight_space_manifest_hash, "flight_space_manifest_hash")
        _positive(self.vehicle_clearance_m, "vehicle_clearance_m")
        if self.fixed_altitude_comparison not in _FIXED_ALTITUDE_COMPARISONS:
            raise ValueError("unsupported fixed-altitude comparison verdict")
        if self.verdict not in _SUITABILITY_VERDICTS:
            raise ValueError("unsupported HM3D 3D suitability verdict")
        require_identifier(self.audit_version, "audit_version")
        require_sha256(self.evidence_sha256, "evidence_sha256")
        reasons = tuple(self.reasons)
        if any(not isinstance(reason, str) or not reason.strip() for reason in reasons):
            raise ValueError("audit reasons must be non-empty strings")
        object.__setattr__(self, "reasons", reasons)

        optional_nonnegative = {
            "vertical_span_m": self.vertical_span_m,
            "free_flight_volume_m3": self.free_flight_volume_m3,
            "vertical_opportunity_fraction": self.vertical_opportunity_fraction,
        }
        for name, value in optional_nonnegative.items():
            if value is not None and finite_number(value, name) < 0.0:
                raise ValueError(f"{name} must be non-negative when measured")
        if self.connected_height_band_count is not None and (
            not isinstance(self.connected_height_band_count, int)
            or isinstance(self.connected_height_band_count, bool)
            or self.connected_height_band_count < 0
        ):
            raise ValueError("connected_height_band_count must be a non-negative integer")
        if self.fixed_altitude_control_delta is not None:
            finite_number(
                self.fixed_altitude_control_delta, "fixed_altitude_control_delta"
            )

        if self.verdict == "pending":
            if self.fixed_altitude_comparison != "not_run":
                raise ValueError("a pending audit cannot claim a control comparison")
            return
        if self.verdict == "ineligible":
            if not reasons:
                raise ValueError("an ineligible audit must state its reason")
            return

        required = {
            "vertical_span_m": self.vertical_span_m,
            "free_flight_volume_m3": self.free_flight_volume_m3,
            "connected_height_band_count": self.connected_height_band_count,
            "vertical_opportunity_fraction": self.vertical_opportunity_fraction,
            "fixed_altitude_control_delta": self.fixed_altitude_control_delta,
        }
        if any(value is None for value in required.values()):
            raise ValueError("an eligible audit requires every 3D measurement")
        if self.vertical_span_m <= 0.0 or self.free_flight_volume_m3 <= 0.0:
            raise ValueError("an eligible audit requires positive vertical span and volume")
        if self.connected_height_band_count < 2:
            raise ValueError("an eligible audit requires at least two connected height bands")
        if self.vertical_opportunity_fraction <= 0.0:
            raise ValueError("an eligible audit requires vertical observation opportunities")
        if self.fixed_altitude_comparison != "material_3d_pressure":
            raise ValueError("an eligible audit requires a material fixed-altitude gap")
        if self.fixed_altitude_control_delta <= 0.0:
            raise ValueError("an eligible audit requires a positive 3D control delta")

    @property
    def qd_3d_admitted(self) -> bool:
        """Whether the scene may enter a QD 3D-pressure training/evaluation set."""

        return self.verdict == "eligible"

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "source_geometry_sha256": self.source_geometry_sha256,
            "flight_space_manifest_hash": self.flight_space_manifest_hash,
            "vehicle_clearance_m": self.vehicle_clearance_m,
            "vertical_span_m": self.vertical_span_m,
            "free_flight_volume_m3": self.free_flight_volume_m3,
            "connected_height_band_count": self.connected_height_band_count,
            "vertical_opportunity_fraction": self.vertical_opportunity_fraction,
            "fixed_altitude_control_delta": self.fixed_altitude_control_delta,
            "fixed_altitude_comparison": self.fixed_altitude_comparison,
            "verdict": self.verdict,
            "audit_version": self.audit_version,
            "evidence_sha256": self.evidence_sha256,
            "reasons": self.reasons,
        }


@dataclass(frozen=True, slots=True)
class HM3DThreeDAdmission:
    """Bind official source scenes, 3D collision fields and audits before a run.

    This deliberately has no ``force`` flag.  It makes a scene with a 2D
    navigation proxy, a synthetic asset, an asset-hash mismatch, or no proven
    fixed-altitude gap ineligible for the claimed HM3D 3D QD experiment.
    """

    scenes: tuple[HM3DSceneRecord, ...]
    flight_spaces: tuple[HM3DFlightSpaceRecord, ...]
    suitability_audits: tuple[HM3DThreeDSuitabilityAudit, ...]
    run_partition: str

    def __post_init__(self) -> None:
        if self.run_partition not in {"development", "holdout"}:
            raise ValueError("run_partition must be development or holdout")
        scenes = tuple(self.scenes)
        flight_spaces = tuple(self.flight_spaces)
        audits = tuple(self.suitability_audits)
        if not scenes:
            raise ValueError("3D admission requires at least one HM3D scene")
        scene_by_id = {scene.scene_id: scene for scene in scenes}
        flight_by_id = {record.scene_id: record for record in flight_spaces}
        audit_by_id = {audit.scene_id: audit for audit in audits}
        if len(scene_by_id) != len(scenes):
            raise ValueError("3D admission scene IDs must be unique")
        if len(flight_by_id) != len(flight_spaces):
            raise ValueError("3D admission flight-space IDs must be unique")
        if len(audit_by_id) != len(audits):
            raise ValueError("3D admission audit IDs must be unique")
        if set(scene_by_id) != set(flight_by_id) or set(scene_by_id) != set(audit_by_id):
            raise ValueError("each admitted scene needs exactly one field and one audit")
        permitted_splits = (
            {"train", "validation"}
            if self.run_partition == "development"
            else {"test"}
        )
        for scene_id, scene in scene_by_id.items():
            if scene.asset_origin != "official_hm3d":
                raise ValueError("HM3D 3D admission forbids non-official assets")
            if scene.split not in permitted_splits:
                raise ValueError("scene split is not allowed in this run partition")
            flight = flight_by_id[scene_id]
            audit = audit_by_id[scene_id]
            if scene.flight_space_status != "validated_3d":
                raise ValueError("scene must be marked validated_3d before admission")
            if not flight.free_flight_validated:
                raise ValueError("flight space is not validated")
            if flight.source_geometry_sha256 != scene.asset_sha256:
                raise ValueError("flight space asset hash does not match scene asset")
            if flight.manifest_hash != scene.flight_space_manifest_hash:
                raise ValueError("flight space manifest hash does not match scene")
            if audit.source_geometry_sha256 != scene.asset_sha256:
                raise ValueError("suitability audit asset hash does not match scene asset")
            if audit.flight_space_manifest_hash != scene.flight_space_manifest_hash:
                raise ValueError("suitability audit field hash does not match scene")
            if not audit.qd_3d_admitted:
                raise ValueError("scene lacks evidence of material 3D QD pressure")

    def scene_ids(self) -> tuple[str, ...]:
        return tuple(sorted(scene.scene_id for scene in self.scenes))


@dataclass(frozen=True, slots=True)
class HM3DSplitManifest:
    """Frozen train/validation/test scene assignment with no overlap."""

    dataset_id: str
    dataset_version: str
    manifest_version: str
    scenes: tuple[HM3DSceneRecord, ...]

    def __post_init__(self) -> None:
        if self.dataset_id != "HM3D":
            raise ValueError("dataset_id must be HM3D")
        require_identifier(self.dataset_version, "dataset_version")
        require_identifier(self.manifest_version, "manifest_version")
        scenes = tuple(self.scenes)
        if not scenes:
            raise ValueError("HM3D split manifest cannot be empty")
        ids = [scene.scene_id for scene in scenes]
        if len(ids) != len(set(ids)):
            raise ValueError("HM3D scene IDs must be unique after canonicalization")
        object.__setattr__(self, "scenes", tuple(sorted(scenes, key=lambda scene: scene.scene_id)))

    @classmethod
    def load(cls, path: str) -> HM3DSplitManifest:
        payload = read_json_object(path)
        expected = {"schema_version", "dataset_id", "dataset_version", "manifest_version", "scenes"}
        if set(payload) != expected:
            raise ValueError("HM3D split manifest fields mismatch")
        if payload["schema_version"] != HM3D_PROTOCOL_SCHEMA_VERSION:
            raise ValueError("HM3D split manifest schema version mismatch")
        raw_scenes = payload["scenes"]
        if not isinstance(raw_scenes, list):
            raise ValueError("HM3D scenes must be a list")
        scenes = tuple(HM3DSceneRecord(**scene) for scene in raw_scenes)
        return cls(
            dataset_id=str(payload["dataset_id"]),
            dataset_version=str(payload["dataset_version"]),
            manifest_version=str(payload["manifest_version"]),
            scenes=scenes,
        )

    @property
    def manifest_hash(self) -> str:
        return canonical_sha256(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": HM3D_PROTOCOL_SCHEMA_VERSION,
            "dataset_id": self.dataset_id,
            "dataset_version": self.dataset_version,
            "manifest_version": self.manifest_version,
            "scenes": [scene.to_dict() for scene in self.scenes],
        }

    def scene_ids(self, split: str) -> tuple[str, ...]:
        if split not in _SPLITS:
            raise ValueError(f"unsupported HM3D split {split!r}")
        return tuple(scene.scene_id for scene in self.scenes if scene.split == split)

    def validate_disjoint(self) -> None:
        buckets = [set(self.scene_ids(split)) for split in ("train", "validation", "test")]
        if any(
            left & right
            for index, left in enumerate(buckets)
            for right in buckets[index + 1 :]
        ):
            raise ValueError("HM3D train/validation/test scenes overlap")


@dataclass(frozen=True, slots=True)
class HM3DOpportunityRecord:
    """Evaluator-side opportunity; only the evidence summary is public."""

    opportunity_id: str
    scene_id: str
    source_observation_id: str
    range_m: float
    fov_ok: bool
    los_ok: bool
    surface_facing_cosine: float
    dwell_seconds: float
    min_range_m: float = 0.0
    max_range_m: float = 0.0
    min_surface_facing_cosine: float = 0.0

    def __post_init__(self) -> None:
        for name in ("opportunity_id", "scene_id", "source_observation_id"):
            require_identifier(getattr(self, name), name)
        range_m = _positive(self.range_m, "range_m")
        dwell = _positive(self.dwell_seconds, "dwell_seconds")
        object.__setattr__(self, "range_m", range_m)
        object.__setattr__(self, "dwell_seconds", dwell)
        if not isinstance(self.fov_ok, bool) or not isinstance(self.los_ok, bool):
            raise ValueError("fov_ok and los_ok must be boolean evidence")
        facing = finite_number(self.surface_facing_cosine, "surface_facing_cosine")
        if not -1.0 <= facing <= 1.0:
            raise ValueError("surface_facing_cosine must be in [-1, 1]")
        object.__setattr__(self, "surface_facing_cosine", facing)
        min_range = finite_number(self.min_range_m, "min_range_m")
        max_range = finite_number(self.max_range_m, "max_range_m")
        min_facing = finite_number(
            self.min_surface_facing_cosine, "min_surface_facing_cosine"
        )
        if min_range < 0.0 or max_range < min_range:
            raise ValueError("opportunity range bounds are invalid")
        if not -1.0 <= min_facing <= 1.0:
            raise ValueError("min_surface_facing_cosine must be in [-1, 1]")
        object.__setattr__(self, "min_range_m", min_range)
        object.__setattr__(self, "max_range_m", max_range)
        object.__setattr__(self, "min_surface_facing_cosine", min_facing)

    @property
    def valid(self) -> bool:
        return (
            self.fov_ok
            and self.los_ok
            and (self.min_range_m == 0.0 or self.range_m >= self.min_range_m)
            and (self.max_range_m == 0.0 or self.range_m <= self.max_range_m)
            and self.surface_facing_cosine >= self.min_surface_facing_cosine
        )

    def to_public_evidence(self) -> dict[str, Any]:
        payload = {
            "opportunity_id": self.opportunity_id,
            "scene_id": self.scene_id,
            "source_observation_id": self.source_observation_id,
            "range_m": self.range_m,
            "fov_ok": self.fov_ok,
            "los_ok": self.los_ok,
            "surface_facing_cosine": self.surface_facing_cosine,
            "dwell_seconds": self.dwell_seconds,
            "valid": self.valid,
        }
        walk_public_payload(payload)
        return payload


@dataclass(frozen=True, slots=True)
class HM3DTaskEpisodeRecord:
    """Episode provenance and the target-free method bootstrap."""

    episode_id: str
    scene_id: str
    split: str
    episode_seed: int
    generator_version: str
    generator_sha256: str
    flight_space_manifest_hash: str
    dynamics_version: str
    sensor_version: str
    target_generator_version: str
    fleet_sizes: tuple[int, ...] = (2, 4, 6)
    task_interface: str = _TASK_INTERFACE

    def __post_init__(self) -> None:
        for name in (
            "episode_id",
            "scene_id",
            "generator_version",
            "dynamics_version",
            "sensor_version",
            "target_generator_version",
        ):
            require_identifier(getattr(self, name), name)
        if self.split not in _SPLITS:
            raise ValueError(f"unsupported HM3D split {self.split!r}")
        if (
            not isinstance(self.episode_seed, int)
            or isinstance(self.episode_seed, bool)
            or self.episode_seed < 0
        ):
            raise ValueError("episode_seed must be a non-negative integer")
        require_sha256(self.generator_sha256, "generator_sha256")
        require_sha256(self.flight_space_manifest_hash, "flight_space_manifest_hash")
        if self.task_interface != _TASK_INTERFACE:
            raise ValueError("HM3D task interface mismatch")
        if not self.fleet_sizes or any(
            not isinstance(size, int) or size < 2 for size in self.fleet_sizes
        ):
            raise ValueError("fleet_sizes must contain integer teams of at least two UAVs")
        if len(set(self.fleet_sizes)) != len(self.fleet_sizes):
            raise ValueError("fleet_sizes must not contain duplicates")

    def to_method_bootstrap(self) -> dict[str, Any]:
        """Return only data allowed into policy code; split/seed/targets stay private."""

        payload = {
            "schema_version": HM3D_PROTOCOL_SCHEMA_VERSION,
            "task_interface": self.task_interface,
            "scene_id": self.scene_id,
            "dynamics_version": self.dynamics_version,
            "sensor_version": self.sensor_version,
            "fleet_sizes": self.fleet_sizes,
            "observation_contract": {
                "range": True,
                "fov": True,
                "los": True,
                "surface_orientation": True,
                "dwell": True,
                "source_observation_id": True,
            },
        }
        walk_public_payload(payload)
        return payload


def load_hm3d_protocol(path: str) -> dict[str, Any]:
    payload = read_json_object(path)
    expected = {
        "schema_version",
        "dataset",
        "task_interface",
        "official_split_policy",
        "fleet_sizes",
        "sensor_contract",
        "three_d_admission",
        "status",
    }
    if set(payload) != expected:
        raise ValueError("HM3D protocol fields mismatch")
    if payload["schema_version"] != HM3D_PROTOCOL_SCHEMA_VERSION:
        raise ValueError("HM3D protocol schema version mismatch")
    if payload["dataset"] != "HM3D":
        raise ValueError("HM3D protocol dataset mismatch")
    if payload["task_interface"] != _TASK_INTERFACE:
        raise ValueError("HM3D task interface mismatch")
    if payload["official_split_policy"] != "official_scene_split_no_overlap":
        raise ValueError("HM3D split policy must remain official and disjoint")
    sizes = payload["fleet_sizes"]
    if not isinstance(sizes, list) or tuple(sizes) != (2, 4, 6):
        raise ValueError("HM3D development fleet sizes must be [2, 4, 6]")
    sensor = payload["sensor_contract"]
    required_sensor = {
        "range",
        "fov",
        "los",
        "surface_orientation",
        "dwell",
        "source_observation_id",
    }
    if not isinstance(sensor, dict) or set(sensor) != required_sensor or not all(sensor.values()):
        raise ValueError("HM3D sensor contract is incomplete")
    admission = payload["three_d_admission"]
    if not isinstance(admission, dict) or set(admission) != {
        "official_assets_only",
        "requires_3d_collision_field",
        "requires_suitability_audit",
        "requires_fixed_altitude_control",
    }:
        raise ValueError("HM3D 3D admission contract is incomplete")
    if not all(admission.values()):
        raise ValueError("HM3D 3D admission contract cannot be weakened")
    if payload["status"] not in {"protocol_only", "runtime_admitted"}:
        raise ValueError("HM3D protocol status is invalid")
    return payload


__all__ = [
    "HM3D_PROTOCOL_SCHEMA_VERSION",
    "HM3DSceneRecord",
    "HM3DFlightSpaceRecord",
    "HM3DThreeDSuitabilityAudit",
    "HM3DThreeDAdmission",
    "HM3DSplitManifest",
    "HM3DOpportunityRecord",
    "HM3DTaskEpisodeRecord",
    "load_hm3d_protocol",
]
