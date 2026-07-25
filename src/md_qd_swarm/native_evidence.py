"""Fail-closed adapters for native City-Lite N0/N1 evidence.

The CPU ``SceneCatalogue`` is deliberately not used here.  A native scan is
a project-local artifact produced by Isaac and must bind scene content, mesh/voxel
occupancy, and protected geometry before it can mint private targets.  This
module only performs deterministic projection and validation; it does not
claim that a scan is a formal benchmark episode.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

NATIVE_SCAN_SCHEMA = "md-qd-swarm.native-geometry-scan.v1"
NATIVE_MANIFEST_SCHEMA = "md-qd-swarm.native-private-target-manifest.v1"
NATIVE_RECEIPT_SCHEMA = "md-qd-swarm.native-n0-n1-receipt.v1"
NATIVE_N1_DIAGNOSTIC_SCHEMA = "md-qd-swarm.native-n1-diagnostic-sweep.v2"
NATIVE_N1_DIAGNOSTIC_SCHEMA_V3 = "md-qd-swarm.native-n1-diagnostic-sweep.v3"
NATIVE_N1_NORMALIZED_SCHEMA = "md-qd-swarm.native-n1-rendered-diagnostic.v1"
# A geometry scan only proves native USD mesh/voxel extraction.  Raycast and
# rendered-depth evidence is a separate N1 artifact and must not be implied by
# the scan's kind string.
NATIVE_GEOMETRY_KIND = "native-mesh-voxel-v1"
NATIVE_RAYCAST_GEOMETRY_KIND = "native-mesh-voxel-raycast-v1"
_HEX = frozenset("0123456789abcdef")
_V3_WITNESS_ID = re.compile(r"^(coarse|medium|fine)-p[0-9]{5,}-y[0-9]{3,}$")
_FORBIDDEN_DEPENDENCIES = frozenset(
    {"method", "route", "policy", "evaluator", "discovery", "episode_sensor", "target_ids"}
)


class NativeEvidenceError(ValueError):
    """Raised when native evidence is missing, malformed, or contaminated."""


def _sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(char not in _HEX for char in value):
        raise NativeEvidenceError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise NativeEvidenceError(f"{label} must be finite")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise NativeEvidenceError(f"{label} must be finite") from exc
    if not math.isfinite(result):
        raise NativeEvidenceError(f"{label} must be finite")
    return result


def _vec3(value: Any, label: str) -> tuple[float, float, float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        raise NativeEvidenceError(f"{label} must contain three coordinates")
    return tuple(
        _finite(component, f"{label}[{index}]") for index, component in enumerate(value)
    )  # type: ignore[return-value]


def _box_distance(point: tuple[float, float, float], box: NativeBox) -> float:
    squared = 0.0
    for axis, coordinate in enumerate(point):
        if coordinate < box.minimum[axis]:
            squared += (box.minimum[axis] - coordinate) ** 2
        elif coordinate > box.maximum[axis]:
            squared += (coordinate - box.maximum[axis]) ** 2
    return math.sqrt(squared)


@dataclass(frozen=True, slots=True)
class NativeBox:
    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]
    source_prim: str
    source_kind: str

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any], label: str) -> NativeBox:
        minimum = _vec3(payload.get("min", payload.get("minimum")), f"{label}.min")
        maximum = _vec3(payload.get("max", payload.get("maximum")), f"{label}.max")
        if any(minimum[axis] >= maximum[axis] for axis in range(3)):
            raise NativeEvidenceError(f"{label} must have positive volume")
        source_prim = payload.get("path", payload.get("source_prim"))
        source_kind = payload.get("source_kind", payload.get("category"))
        if not isinstance(source_prim, str) or not source_prim.startswith("/"):
            raise NativeEvidenceError(f"{label}.source_prim must be an absolute prim path")
        if not isinstance(source_kind, str) or not source_kind.strip():
            raise NativeEvidenceError(f"{label}.source_kind must be non-empty")
        return cls(minimum, maximum, source_prim, source_kind)

    def expanded(self, margin_m: float) -> NativeBox:
        margin = _finite(margin_m, "margin_m")
        if margin < 0.0:
            raise NativeEvidenceError("margin_m must be non-negative")
        return NativeBox(
            tuple(value - margin for value in self.minimum),
            tuple(value + margin for value in self.maximum),
            self.source_prim,
            self.source_kind,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "min": list(self.minimum),
            "max": list(self.maximum),
            "path": self.source_prim,
            "source_kind": self.source_kind,
        }


@dataclass(frozen=True, slots=True)
class NativeSupportDomain:
    domain_id: str
    structure_type: str
    geometry: NativeBox
    occupancy_fraction: float
    voxel_resolution_m: float
    mesh_sha256: str

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any], index: int) -> NativeSupportDomain:
        label = f"domains[{index}]"
        domain_id = payload.get("domain_id")
        structure_type = payload.get("structure_type")
        if not isinstance(domain_id, str) or not domain_id.strip():
            raise NativeEvidenceError(f"{label}.domain_id must be non-empty")
        if not isinstance(structure_type, str) or not structure_type.strip():
            raise NativeEvidenceError(f"{label}.structure_type must be non-empty")
        occupancy = _finite(payload.get("occupancy_fraction"), f"{label}.occupancy_fraction")
        if not 0.0 < occupancy <= 1.0:
            raise NativeEvidenceError(f"{label}.occupancy_fraction must be in (0, 1]")
        voxel = _finite(payload.get("voxel_resolution_m"), f"{label}.voxel_resolution_m")
        if voxel <= 0.0:
            raise NativeEvidenceError(f"{label}.voxel_resolution_m must be positive")
        return cls(
            domain_id,
            structure_type,
            NativeBox.from_payload(payload.get("aabb", {}), f"{label}.aabb"),
            occupancy,
            voxel,
            _sha256(payload.get("mesh_sha256"), f"{label}.mesh_sha256"),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "domain_id": self.domain_id,
            "structure_type": self.structure_type,
            "aabb": self.geometry.as_dict(),
            "occupancy_fraction": self.occupancy_fraction,
            "voxel_resolution_m": self.voxel_resolution_m,
            "mesh_sha256": self.mesh_sha256,
        }


@dataclass(frozen=True, slots=True)
class NativeGeometryScan:
    scene_id: str
    scene_content_sha256: str
    generator_version: str
    bounds: NativeBox
    protected_boxes: tuple[NativeBox, ...]
    domains: tuple[NativeSupportDomain, ...]
    scan_sha256: str

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> NativeGeometryScan:
        if payload.get("schema") != NATIVE_SCAN_SCHEMA:
            raise NativeEvidenceError("native geometry scan schema mismatch")
        if payload.get("geometry_evidence_kind") != NATIVE_GEOMETRY_KIND:
            raise NativeEvidenceError(
                "native scan must carry native mesh/voxel occupancy evidence"
            )
        dependencies = payload.get("conditioning_dependencies", [])
        if not isinstance(dependencies, list) or any(
            not isinstance(item, str) or item in _FORBIDDEN_DEPENDENCIES
            for item in dependencies
        ):
            raise NativeEvidenceError(
                "native scan is conditioned on a forbidden method/route artifact"
            )
        scene_id = payload.get("scene_id")
        version = payload.get("generator_version")
        if not isinstance(scene_id, str) or not scene_id.strip():
            raise NativeEvidenceError("scene_id must be non-empty")
        if not isinstance(version, str) or not version.strip():
            raise NativeEvidenceError("generator_version must be non-empty")
        raw_domains = payload.get("domains")
        if not isinstance(raw_domains, list) or not raw_domains:
            raise NativeEvidenceError("native scan requires at least one support domain")
        domains = tuple(
            NativeSupportDomain.from_payload(item, index)
            for index, item in enumerate(raw_domains)
        )
        if len({domain.domain_id for domain in domains}) != len(domains):
            raise NativeEvidenceError("support domain IDs must be unique")
        raw_protected = payload.get("protected_boxes")
        if not isinstance(raw_protected, list) or not raw_protected:
            raise NativeEvidenceError("native scan requires protected geometry")
        protected = tuple(
            NativeBox.from_payload(item, f"protected_boxes[{index}]")
            for index, item in enumerate(raw_protected)
        )
        canonical = dict(payload)
        supplied_hash = _sha256(canonical.pop("scan_sha256", None), "scan_sha256")
        expected_hash = hashlib.sha256(
            (json.dumps(canonical, sort_keys=True, separators=(",", ":")) + "\n").encode()
        ).hexdigest()
        if supplied_hash != expected_hash:
            raise NativeEvidenceError("native scan content hash is inconsistent")
        return cls(
            scene_id,
            _sha256(payload.get("scene_content_sha256"), "scene_content_sha256"),
            version,
            NativeBox.from_payload(payload.get("bounds", {}), "bounds"),
            protected,
            domains,
            supplied_hash,
        )


@dataclass(frozen=True, slots=True)
class NativeTarget:
    target_id: str
    position: tuple[float, float, float]
    domain_id: str
    structure_type: str
    altitude_band: int
    obstacle_clearance_m: float
    local_occupancy: float
    provenance: str

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any], index: int) -> NativeTarget:
        label = f"targets[{index}]"
        target_id = payload.get("target_id")
        domain_id = payload.get("support_domain_id")
        structure_type = payload.get("structure_type")
        provenance = payload.get("provenance")
        if not isinstance(target_id, str) or not target_id.strip():
            raise NativeEvidenceError(f"{label}.target_id must be non-empty")
        if not isinstance(domain_id, str) or not domain_id.strip():
            raise NativeEvidenceError(f"{label}.support_domain_id must be non-empty")
        if not isinstance(structure_type, str) or not structure_type.strip():
            raise NativeEvidenceError(f"{label}.structure_type must be non-empty")
        if not isinstance(provenance, str) or not provenance.strip():
            raise NativeEvidenceError(f"{label}.provenance must be non-empty")
        altitude_band = payload.get("altitude_band")
        if isinstance(altitude_band, bool) or not isinstance(altitude_band, int):
            raise NativeEvidenceError(f"{label}.altitude_band must be an integer")
        if altitude_band not in range(4):
            raise NativeEvidenceError(f"{label}.altitude_band must be in [0, 3]")
        clearance = _finite(payload.get("obstacle_clearance_m"), f"{label}.obstacle_clearance_m")
        occupancy = _finite(payload.get("local_occupancy"), f"{label}.local_occupancy")
        if clearance <= 0.0 or not 0.0 < occupancy <= 1.0:
            raise NativeEvidenceError(f"{label} geometry metrics are invalid")
        return cls(
            target_id,
            _vec3(payload.get("position_w_m"), f"{label}.position_w_m"),
            domain_id,
            structure_type,
            altitude_band,
            clearance,
            occupancy,
            provenance,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "position_w_m": list(self.position),
            "support_domain_id": self.domain_id,
            "structure_type": self.structure_type,
            "altitude_band": self.altitude_band,
            "obstacle_clearance_m": self.obstacle_clearance_m,
            "local_occupancy": self.local_occupancy,
            "provenance": self.provenance,
        }


def _band(point_z: float, bounds: NativeBox) -> int:
    span = bounds.maximum[2] - bounds.minimum[2]
    normalized = (point_z - bounds.minimum[2]) / span
    return max(0, min(3, int(normalized * 4.0)))


def _surface_candidate(
    domain: NativeSupportDomain,
    rng: random.Random,
    clearance_m: float,
    bounds: NativeBox,
    face: int,
) -> tuple[float, float, float]:
    low, high = domain.geometry.minimum, domain.geometry.maximum
    margin = min(0.10, max(0.01, min(high[axis] - low[axis] for axis in range(3)) * 0.1))
    coords = [rng.uniform(low[axis] + margin, high[axis] - margin) for axis in range(3)]
    axis = face // 2
    side = -1.0 if face % 2 == 0 else 1.0
    coords[axis] = (low[axis] if side < 0 else high[axis]) + side * clearance_m
    coords[2] = min(max(coords[2], bounds.minimum[2] + 0.05), bounds.maximum[2] - 0.05)
    return tuple(coords)  # type: ignore[return-value]


def _legal_candidate(
    point: tuple[float, float, float],
    scan: NativeGeometryScan,
    protected_margin_m: float,
) -> bool:
    if any(
        point[axis] < scan.bounds.minimum[axis] or point[axis] > scan.bounds.maximum[axis]
        for axis in range(3)
    ):
        return False
    return all(
        _box_distance(point, box) >= protected_margin_m for box in scan.protected_boxes
    )


def generate_native_targets(
    scan: NativeGeometryScan,
    *,
    scenario_hash: str,
    target_count: int,
    seed: int,
    min_target_separation_m: float = 1.75,
    obstacle_clearance_m: float = 1.0,
    minimum_occupancy_fraction: float = 0.08,
) -> tuple[NativeTarget, ...]:
    """Generate method-independent private N0 targets from native domains.

    This deliberately uses only frozen scan geometry and a seed.  It does not
    accept route, policy, fleet, sensor, evaluator, or discovery inputs.
    """

    _sha256(scenario_hash, "scenario_hash")
    if not isinstance(target_count, int) or isinstance(target_count, bool) or target_count <= 0:
        raise NativeEvidenceError("target_count must be a positive integer")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise NativeEvidenceError("seed must be a non-negative integer")
    separation = _finite(min_target_separation_m, "min_target_separation_m")
    clearance = _finite(obstacle_clearance_m, "obstacle_clearance_m")
    occupancy_floor = _finite(minimum_occupancy_fraction, "minimum_occupancy_fraction")
    if separation <= 0.0 or clearance <= 0.0 or not 0.0 < occupancy_floor <= 1.0:
        raise NativeEvidenceError("native target geometry thresholds are invalid")
    domains = tuple(
        domain for domain in scan.domains if domain.occupancy_fraction >= occupancy_floor
    )
    if not domains:
        raise NativeEvidenceError("native scan has no occupied support domain above the floor")
    rng = random.Random(seed)
    candidates: list[tuple[NativeSupportDomain, tuple[float, float, float], int]] = []
    for domain in domains:
        for _ in range(max(64, target_count * 16)):
            point = _surface_candidate(
                domain, rng, clearance, scan.bounds, rng.randrange(6)
            )
            if _legal_candidate(point, scan, clearance):
                candidates.append((domain, point, _band(point[2], scan.bounds)))
    if len(candidates) < target_count * 4:
        raise NativeEvidenceError(
            "native support domains cannot provide enough legal 3-D candidates"
        )
    rng.shuffle(candidates)
    selected: list[tuple[NativeSupportDomain, tuple[float, float, float], int]] = []
    while len(selected) < target_count:
        viable = [
            candidate
            for candidate in candidates
            if all(math.dist(candidate[1], prior[1]) >= separation for prior in selected)
        ]
        if not viable:
            raise NativeEvidenceError("native domains cannot satisfy target separation")
        if len({item[2] for item in selected}) < 3:
            missing = [item for item in viable if item[2] not in {chosen[2] for chosen in selected}]
            if missing:
                viable = missing
        chosen = max(
            viable,
            key=lambda item: (
                min((math.dist(item[1], prior[1]) for prior in selected), default=1.0e9),
                item[0].occupancy_fraction,
            ),
        )
        selected.append(chosen)
        candidates.remove(chosen)
    if len({item[2] for item in selected}) < 3:
        raise NativeEvidenceError("native target set collapsed to fewer than three height bands")
    target_namespace = hashlib.sha256(f"{scenario_hash}:{seed}".encode()).hexdigest()[:10]
    return tuple(
        NativeTarget(
            target_id=f"{target_namespace}-nt{index:03d}",
            position=item[1],
            domain_id=item[0].domain_id,
            structure_type=item[0].structure_type,
            altitude_band=item[2],
            obstacle_clearance_m=clearance,
            local_occupancy=item[0].occupancy_fraction,
            provenance=f"{NATIVE_GEOMETRY_KIND}:{item[0].geometry.source_prim}",
        )
        for index, item in enumerate(selected)
    )


def _witness_ids(value: Any, label: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise NativeEvidenceError(f"{label} must be a list of non-empty witness IDs")
    if len(set(value)) != len(value):
        raise NativeEvidenceError(f"{label} must not contain duplicate witness IDs")
    return list(value)


def normalize_n1_diagnostic_sweep(
    targets: Sequence[NativeTarget],
    observations: Mapping[str, Any],
    *,
    expected_scan_sha256: str | None = None,
) -> dict[str, Any]:
    """Normalize a v2/v3 native diagnostic without pretending raycasts are N1.

    The native sweep deliberately uses a collider raycast only as a cheap
    candidate filter.  A candidate rejected by depth/semantic rendering is a
    raycast false positive, not an inconsistency to erase.  This adapter keeps
    those two evidence layers separate and checks their complete partition.
    """

    source_schema = observations.get("schema") if isinstance(observations, Mapping) else None
    if (
        not isinstance(observations, Mapping)
        or source_schema not in (NATIVE_N1_DIAGNOSTIC_SCHEMA, NATIVE_N1_DIAGNOSTIC_SCHEMA_V3)
        or observations.get("geometry_evidence_kind") != NATIVE_RAYCAST_GEOMETRY_KIND
    ):
        raise NativeEvidenceError(
            "N1 diagnostic must carry supported native raycast/render evidence"
        )
    if observations.get("formal") is not False:
        raise NativeEvidenceError("native N1 diagnostic must explicitly declare formal=false")
    source_scan_sha256 = _sha256(observations.get("scan_sha256"), "scan_sha256")
    scenario_hash = _sha256(observations.get("scenario_hash"), "scenario_hash")
    seed = observations.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise NativeEvidenceError("N1 diagnostic seed must be an integer")
    if expected_scan_sha256 is not None:
        if source_scan_sha256 != _sha256(expected_scan_sha256, "scan_sha256"):
            raise NativeEvidenceError("N1 diagnostic scan_sha256 does not match the frozen scan")
    if not targets or len({target.target_id for target in targets}) != len(targets):
        raise NativeEvidenceError("N1 target input must contain unique targets")
    target_ids = {target.target_id for target in targets}
    if observations.get("target_count") != len(target_ids):
        raise NativeEvidenceError("N1 diagnostic target_count does not match the frozen manifest")
    rows = observations.get("resolutions")
    if not isinstance(rows, list):
        raise NativeEvidenceError("N1 diagnostic resolutions must be a list")

    if source_schema == NATIVE_N1_DIAGNOSTIC_SCHEMA_V3:
        source_revision = observations.get("source_revision")
        if (
            not isinstance(source_revision, str)
            or len(source_revision) not in (40, 64)
            or any(char not in _HEX for char in source_revision)
        ):
            raise NativeEvidenceError("N1 v3 diagnostic lacks a Git source revision")
        if observations.get("source_tree_clean") is not True:
            raise NativeEvidenceError("N1 v3 diagnostic was not captured from a clean source tree")
        _sha256(observations.get("tool_sha256"), "tool_sha256")
        sampling = observations.get("sampling")
        if not isinstance(sampling, Mapping) or sampling.get("kind") != (
            "native-flight-volume-lattice-v2"
        ):
            raise NativeEvidenceError("N1 v3 diagnostic lacks the corrected 3-D lattice contract")
        if sampling.get("bounds_endpoint_inclusive") is not True:
            raise NativeEvidenceError("N1 v3 lattice must include both flight-volume endpoints")
        if sampling.get("pitch_mode") != "fixed-episode-camera-mount":
            raise NativeEvidenceError("N1 v3 diagnostic has an unsupported pitch contract")
        steps = sampling.get("resolution_spacing_m")
        required_resolutions = ("coarse", "medium", "fine")
        if not isinstance(steps, Mapping) or set(steps) != set(required_resolutions):
            raise NativeEvidenceError("N1 v3 diagnostic has invalid position resolution steps")
        resolved_steps = tuple(
            _finite(steps[key], f"sampling.{key}") for key in required_resolutions
        )
        if not resolved_steps[0] > resolved_steps[1] > resolved_steps[2] > 0.0:
            raise NativeEvidenceError("N1 v3 position steps must be positive and strictly decrease")
        yaw_values = sampling.get("yaw_values_deg")
        if not isinstance(yaw_values, list) or not yaw_values:
            raise NativeEvidenceError("N1 v3 diagnostic must enumerate public yaw values")
        resolved_yaws = tuple(_finite(value, "sampling.yaw_values_deg") for value in yaw_values)
        if len(set(resolved_yaws)) != len(resolved_yaws):
            raise NativeEvidenceError("N1 v3 yaw values must be unique")
        positions = sampling.get("resolution_position_counts")
        viewposes = sampling.get("resolution_viewpose_counts")
        digests = sampling.get("resolution_viewpose_sha256")
        if any(
            not isinstance(value, Mapping) or set(value) != set(required_resolutions)
            for value in (positions, viewposes, digests)
        ):
            raise NativeEvidenceError("N1 v3 diagnostic lacks complete ViewPose universe metadata")
        for resolution_id in required_resolutions:
            position_count = positions[resolution_id]
            viewpose_count = viewposes[resolution_id]
            if (
                isinstance(position_count, bool)
                or not isinstance(position_count, int)
                or position_count < 1
                or isinstance(viewpose_count, bool)
                or not isinstance(viewpose_count, int)
                or viewpose_count != position_count * len(resolved_yaws)
            ):
                raise NativeEvidenceError("N1 v3 ViewPose counts are inconsistent")
            _sha256(digests[resolution_id], f"sampling.{resolution_id}.viewpose_sha256")

    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise NativeEvidenceError(f"resolutions[{index}] must be an object")
        resolution_id = row.get("resolution_id")
        target_id = row.get("target_id")
        if not isinstance(resolution_id, str) or not resolution_id:
            raise NativeEvidenceError(f"resolutions[{index}].resolution_id must be non-empty")
        if target_id not in target_ids:
            raise NativeEvidenceError("N1 diagnostic references an unknown target")
        target_id = str(target_id)
        by_target = grouped.setdefault(resolution_id, {})
        if target_id in by_target:
            raise NativeEvidenceError("N1 diagnostic has duplicate target rows at one resolution")

        raycast_ids = _witness_ids(row.get("raycast_witness_ids"), "raycast_witness_ids")
        rendered_ids = _witness_ids(
            row.get("rendered_depth_witness_ids"), "rendered_depth_witness_ids"
        )
        checked_ids = _witness_ids(
            [
                witness.get("witness_id")
                for witness in row.get("witnesses", [])
                if isinstance(witness, Mapping)
            ],
            "witnesses[*].witness_id",
        )
        if not isinstance(row.get("witnesses"), list) or len(checked_ids) != len(row["witnesses"]):
            raise NativeEvidenceError("N1 diagnostic witnesses must be objects with witness IDs")
        unchecked_ids = _witness_ids(
            row.get("render_unchecked_witness_ids"), "render_unchecked_witness_ids"
        )
        rejected_ids = _witness_ids(
            row.get("render_rejected_witness_ids"), "render_rejected_witness_ids"
        )
        if source_schema == NATIVE_N1_DIAGNOSTIC_SCHEMA_V3 and any(
            not (match := _V3_WITNESS_ID.fullmatch(witness_id))
            or match.group(1) != resolution_id
            for witness_id in raycast_ids
        ):
            raise NativeEvidenceError(
                "N1 v3 witness IDs must be target-independent public ViewPose IDs"
            )
        if row.get("raycast_candidate_count") != len(raycast_ids):
            raise NativeEvidenceError("raycast_candidate_count does not match candidate IDs")
        if row.get("render_checked_count") != len(checked_ids):
            raise NativeEvidenceError("render_checked_count does not match witness records")
        if not set(checked_ids).issubset(raycast_ids) or not set(rendered_ids).issubset(
            checked_ids
        ):
            raise NativeEvidenceError("rendered witnesses must be checked raycast candidates")
        if set(unchecked_ids) != set(raycast_ids) - set(checked_ids):
            raise NativeEvidenceError(
                "unchecked witnesses must be exactly the unrendered candidates"
            )
        if set(rejected_ids) != set(checked_ids) - set(rendered_ids):
            raise NativeEvidenceError("rejected witnesses must be exactly checked non-observations")
        if row.get("render_complete") is not (not unchecked_ids):
            raise NativeEvidenceError("render_complete is inconsistent with unchecked witnesses")

        witness_by_id = {
            str(witness["witness_id"]): witness for witness in row["witnesses"]
        }
        for witness_id in rendered_ids:
            rendered = witness_by_id[witness_id].get("rendered_depth")
            if not isinstance(rendered, Mapping) or rendered.get("visible") is not True:
                raise NativeEvidenceError(
                    "rendered-depth witness lacks a positive rendered observation"
                )
        by_target[target_id] = {
            "target_id": target_id,
            "raycast_witness_ids": sorted(raycast_ids),
            "rendered_depth_witness_ids": sorted(rendered_ids),
            "render_unchecked_witness_ids": sorted(unchecked_ids),
            "render_rejected_witness_ids": sorted(rejected_ids),
            "render_complete": row["render_complete"],
        }

    required_resolutions = {"coarse", "medium", "fine"}
    if not required_resolutions.issubset(grouped):
        raise NativeEvidenceError("N1 diagnostic requires coarse, medium, and fine resolutions")
    normalized_resolutions: list[dict[str, Any]] = []
    for resolution_id in sorted(grouped):
        by_target = grouped[resolution_id]
        if set(by_target) != target_ids:
            raise NativeEvidenceError(f"N1 diagnostic is missing target rows at {resolution_id}")
        normalized_resolutions.append(
            {
                "resolution_id": resolution_id,
                "targets": [by_target[target_id] for target_id in sorted(target_ids)],
            }
        )
    return {
        "schema": NATIVE_N1_NORMALIZED_SCHEMA,
        "source_schema": source_schema,
        "formal": False,
        "source_scan_sha256": source_scan_sha256,
        "source_scenario_hash": scenario_hash,
        "source_seed": seed,
        "source_revision": observations.get("source_revision"),
        "source_tool_sha256": observations.get("tool_sha256"),
        "target_ids": sorted(target_ids),
        "sampling": observations.get("sampling"),
        "camera": observations.get("camera"),
        "claim_boundary": observations.get("claim_boundary"),
        "resolutions": normalized_resolutions,
    }


def evaluate_n1_diagnostic_sweep(
    targets: Sequence[NativeTarget],
    observations: Mapping[str, Any],
    *,
    convergence_tolerance: float = 0.02,
    expected_scan_sha256: str | None = None,
) -> dict[str, Any]:
    """Produce a diagnostic-only N1 convergence report from a v2/v3 sweep.

    This function deliberately returns a non-admitted report even when target
    membership happens to stabilize.  The v2 sweep samples one yaw spacing and
    one pitch, and does not measure the rendered surface/occlusion statistics
    required by Gate E.
    """

    tolerance = _finite(convergence_tolerance, "convergence_tolerance")
    if not 0.0 <= tolerance <= 1.0:
        raise NativeEvidenceError("convergence_tolerance must be in [0, 1]")
    normalized = normalize_n1_diagnostic_sweep(
        targets, observations, expected_scan_sha256=expected_scan_sha256
    )
    target_ids = set(normalized["target_ids"])
    by_resolution = {
        entry["resolution_id"]: entry["targets"] for entry in normalized["resolutions"]
    }
    per_resolution: dict[str, dict[str, Any]] = {}
    for resolution_id, rows in by_resolution.items():
        raycast_targets = {
            row["target_id"] for row in rows if row["raycast_witness_ids"]
        }
        rendered_targets = {
            row["target_id"] for row in rows if row["rendered_depth_witness_ids"]
        }
        raycast_witness_count = sum(len(row["raycast_witness_ids"]) for row in rows)
        rendered_witness_count = sum(len(row["rendered_depth_witness_ids"]) for row in rows)
        rejected_witness_count = sum(len(row["render_rejected_witness_ids"]) for row in rows)
        unchecked_witness_count = sum(len(row["render_unchecked_witness_ids"]) for row in rows)
        per_resolution[resolution_id] = {
            "raycast_target_ids": sorted(raycast_targets),
            "rendered_target_ids": sorted(rendered_targets),
            "raycast_only_target_ids": sorted(raycast_targets - rendered_targets),
            "raycast_witness_count": raycast_witness_count,
            "rendered_depth_witness_count": rendered_witness_count,
            "render_rejected_witness_count": rejected_witness_count,
            "render_unchecked_witness_count": unchecked_witness_count,
            "render_complete": unchecked_witness_count == 0,
        }
    medium = set(per_resolution["medium"]["rendered_target_ids"])
    fine = set(per_resolution["fine"]["rendered_target_ids"])
    membership_delta = medium ^ fine
    membership_delta_fraction = len(membership_delta) / len(target_ids)
    boundary = normalized.get("claim_boundary")
    full_universe = (
        isinstance(boundary, Mapping)
        and boundary.get("full_public_viewpose_universe") is True
    )
    blockers: list[str] = []
    if not all(report["render_complete"] for report in per_resolution.values()):
        blockers.append("one or more resolution rows have unrendered raycast candidates")
    if membership_delta_fraction > tolerance:
        blockers.append("rendered target membership has not converged from medium to fine")
    if not full_universe:
        blockers.append("the artifact does not establish a full public ViewPose universe")
    blockers.extend(
        [
            "yaw resolution has not been swept",
            "fixed camera-pitch configurations have not each been validated",
            "rendered target surface-area and occlusion statistics are absent",
        ]
    )
    return {
        "schema": "md-qd-swarm.native-n1-diagnostic-report.v1",
        "formal": False,
        "benchmark_admission": "not-admitted",
        "source_scan_sha256": normalized["source_scan_sha256"],
        "source_scenario_hash": normalized["source_scenario_hash"],
        "source_seed": normalized["source_seed"],
        "n0_ids": sorted(target_ids),
        "per_resolution": per_resolution,
        "rendered_n1_ids_at_fine": sorted(fine),
        "rendered_n1_ratio_at_fine": len(fine) / len(target_ids),
        "loss_sets": {"N0->rendered_N1_at_fine": sorted(target_ids - fine)},
        "position_membership_convergence": {
            "comparison": "medium_to_fine",
            "symmetric_difference_ids": sorted(membership_delta),
            "symmetric_difference_fraction_of_n0": membership_delta_fraction,
            "tolerance": tolerance,
            "converged": membership_delta_fraction <= tolerance,
        },
        "raycast_render_relation": (
            "rendered-depth-semantic witnesses are a checked subset of raycast candidates"
        ),
        "formal_blockers": blockers,
        "normalized_artifact": normalized,
    }


def validate_n1_observations(
    targets: Sequence[NativeTarget],
    observations: Mapping[str, Any],
    *,
    convergence_tolerance: float = 0.02,
    expected_scan_sha256: str | None = None,
) -> dict[str, Any]:
    """Reject a diagnostic artifact when it is offered as a formal N1 receipt."""

    report = evaluate_n1_diagnostic_sweep(
        targets,
        observations,
        convergence_tolerance=convergence_tolerance,
        expected_scan_sha256=expected_scan_sha256,
    )
    if report["formal_blockers"]:
        raise NativeEvidenceError(
            "N1 diagnostic cannot mint a formal N1 receipt: "
            + "; ".join(report["formal_blockers"])
        )
    fine_ids = report["rendered_n1_ids_at_fine"]
    n0_ids = report["n0_ids"]
    return {
        "n0_ids": n0_ids,
        "n1_ids": fine_ids,
        "loss_sets": {"N0->N1": report["loss_sets"]["N0->rendered_N1_at_fine"]},
        "n1_ratio": report["rendered_n1_ratio_at_fine"],
        "convergence": report["position_membership_convergence"],
        "raycast_render_relation": report["raycast_render_relation"],
        "formal": True,
    }


def native_receipt(
    scan: NativeGeometryScan,
    targets: Sequence[NativeTarget],
    n1: Mapping[str, Any],
) -> dict[str, Any]:
    """Build an auditable, explicitly non-admitted N0/N1 receipt."""

    ids = [target.target_id for target in targets]
    if ids != sorted(ids) or len(set(ids)) != len(ids):
        raise NativeEvidenceError("native target IDs must be unique and canonical")
    if not isinstance(n1, Mapping) or n1.get("n0_ids") != ids:
        raise NativeEvidenceError("N1 report is not bound to the native N0 target IDs")
    n1_ids = n1.get("n1_ids")
    if not isinstance(n1_ids, list) or any(target_id not in ids for target_id in n1_ids):
        raise NativeEvidenceError("N1 report contains an unknown target ID")
    return {
        "schema": NATIVE_RECEIPT_SCHEMA,
        "status": "passed",
        "benchmark_admission": "not-admitted",
        "formal_episode": False,
        "scene_id": scan.scene_id,
        "scene_content_sha256": scan.scene_content_sha256,
        "scan_sha256": scan.scan_sha256,
        "geometry_evidence_kind": NATIVE_RAYCAST_GEOMETRY_KIND,
        "n0_count": len(targets),
        "n0_ids": ids,
        "n1": dict(n1),
        "target_manifest_hash": hashlib.sha256(
            (
                json.dumps(
                    [target.as_dict() for target in targets], sort_keys=True, separators=(",", ":")
                )
                + "\n"
            ).encode()
        ).hexdigest(),
        "claim_boundary": {
            "native_targets_generated": True,
            "native_n1_sweep": True,
            "n2_oracle": False,
            "n3_n4_n5": False,
            "method_training": False,
        },
    }


def native_manifest(
    scan: NativeGeometryScan,
    targets: Sequence[NativeTarget],
    *,
    scenario_hash: str,
    seed: int,
    min_target_separation_m: float,
    obstacle_clearance_m: float,
    minimum_occupancy_fraction: float,
) -> dict[str, Any]:
    """Create a private manifest whose coordinates can be regenerated exactly."""

    _sha256(scenario_hash, "scenario_hash")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise NativeEvidenceError("seed must be a non-negative integer")
    rows = [target.as_dict() for target in targets]
    return {
        "schema": NATIVE_MANIFEST_SCHEMA,
        "private": True,
        "formal": False,
        "scene_id": scan.scene_id,
        "scene_content_sha256": scan.scene_content_sha256,
        "scan_sha256": scan.scan_sha256,
        "scenario_hash": scenario_hash,
        "seed": seed,
        "target_count": len(rows),
        "min_target_separation_m": _finite(min_target_separation_m, "min_target_separation_m"),
        "obstacle_clearance_m": _finite(obstacle_clearance_m, "obstacle_clearance_m"),
        "minimum_occupancy_fraction": _finite(
            minimum_occupancy_fraction, "minimum_occupancy_fraction"
        ),
        "targets": rows,
        "target_manifest_hash": hashlib.sha256(
            (json.dumps(rows, sort_keys=True, separators=(",", ":")) + "\n").encode()
        ).hexdigest(),
    }


def parse_native_manifest(
    scan: NativeGeometryScan, payload: Mapping[str, Any]
) -> tuple[NativeTarget, ...]:
    """Re-generate and compare a private manifest before using it for N1."""

    if payload.get("schema") != NATIVE_MANIFEST_SCHEMA:
        raise NativeEvidenceError("native target manifest schema mismatch")
    if payload.get("private") is not True or payload.get("formal") is not False:
        raise NativeEvidenceError("native target manifest must be private and non-formal")
    if payload.get("scene_id") != scan.scene_id:
        raise NativeEvidenceError("native target manifest scene mismatch")
    if payload.get("scene_content_sha256") != scan.scene_content_sha256:
        raise NativeEvidenceError("native target manifest scene hash mismatch")
    if payload.get("scan_sha256") != scan.scan_sha256:
        raise NativeEvidenceError("native target manifest scan hash mismatch")
    scenario_hash = _sha256(payload.get("scenario_hash"), "scenario_hash")
    seed = payload.get("seed")
    target_count = payload.get("target_count")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise NativeEvidenceError("native target manifest seed is invalid")
    if isinstance(target_count, bool) or not isinstance(target_count, int) or target_count <= 0:
        raise NativeEvidenceError("native target manifest target_count is invalid")
    separation = _finite(payload.get("min_target_separation_m"), "min_target_separation_m")
    clearance = _finite(payload.get("obstacle_clearance_m"), "obstacle_clearance_m")
    occupancy_floor = _finite(
        payload.get("minimum_occupancy_fraction"), "minimum_occupancy_fraction"
    )
    expected = generate_native_targets(
        scan,
        scenario_hash=scenario_hash,
        target_count=target_count,
        seed=seed,
        min_target_separation_m=separation,
        obstacle_clearance_m=clearance,
        minimum_occupancy_fraction=occupancy_floor,
    )
    rows = payload.get("targets")
    if not isinstance(rows, list) or len(rows) != target_count:
        raise NativeEvidenceError("native target manifest rows do not match target_count")
    supplied = tuple(NativeTarget.from_payload(row, index) for index, row in enumerate(rows))
    if [target.as_dict() for target in supplied] != [target.as_dict() for target in expected]:
        raise NativeEvidenceError("native target manifest is not reproducible from its seed")
    expected_hash = hashlib.sha256(
        (
            json.dumps(
                [target.as_dict() for target in supplied],
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode()
    ).hexdigest()
    if payload.get("target_manifest_hash") != expected_hash:
        raise NativeEvidenceError("native target manifest hash is inconsistent")
    return supplied


def load_json(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise NativeEvidenceError("JSON root must be an object")
    return payload
