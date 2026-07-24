"""Fail-closed adapters for native City-Lite N0/N1 evidence.

The CPU ``SceneCatalogue`` is deliberately not used here.  A native scan is
an external artifact produced by Isaac and must bind scene content, mesh/voxel
occupancy, and protected geometry before it can mint private targets.  This
module only performs deterministic projection and validation; it does not
claim that a scan is a formal benchmark episode.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

NATIVE_SCAN_SCHEMA = "md-qd-swarm.native-geometry-scan.v1"
NATIVE_MANIFEST_SCHEMA = "md-qd-swarm.native-private-target-manifest.v1"
NATIVE_RECEIPT_SCHEMA = "md-qd-swarm.native-n0-n1-receipt.v1"
# A geometry scan only proves native USD mesh/voxel extraction.  Raycast and
# rendered-depth evidence is a separate N1 artifact and must not be implied by
# the scan's kind string.
NATIVE_GEOMETRY_KIND = "native-mesh-voxel-v1"
NATIVE_RAYCAST_GEOMETRY_KIND = "native-mesh-voxel-raycast-v1"
_HEX = frozenset("0123456789abcdef")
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
        if payload.get("geometry_evidence_kind") not in {
            NATIVE_GEOMETRY_KIND,
            NATIVE_RAYCAST_GEOMETRY_KIND,
        }:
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


def validate_n1_observations(
    targets: Sequence[NativeTarget],
    observations: Mapping[str, Any],
    *,
    convergence_tolerance: float = 0.02,
) -> dict[str, Any]:
    """Validate an Isaac ViewPose resolution sweep without silently merging evidence."""

    if (
        not isinstance(observations, Mapping)
        or observations.get("schema") != "md-qd-swarm.native-viewpose-sweep.v1"
        or observations.get("geometry_evidence_kind") != NATIVE_RAYCAST_GEOMETRY_KIND
    ):
        raise NativeEvidenceError("N1 observations must carry native raycast/depth evidence")
    resolutions = observations.get("resolutions")
    if not isinstance(resolutions, list) or len(resolutions) < 3:
        raise NativeEvidenceError("N1 requires at least coarse, medium, and fine resolutions")
    tolerance = _finite(convergence_tolerance, "convergence_tolerance")
    if tolerance < 0.0 or tolerance > 1.0:
        raise NativeEvidenceError("convergence_tolerance must be in [0, 1]")
    if not targets or len({target.target_id for target in targets}) != len(targets):
        raise NativeEvidenceError("N1 target input must contain unique targets")
    target_ids = {target.target_id for target in targets}
    required_resolutions = {"coarse", "medium", "fine"}
    seen_resolutions: set[str] = set()
    per_target: dict[str, dict[str, Mapping[str, Any]]] = {
        target_id: {} for target_id in target_ids
    }
    for index, resolution in enumerate(resolutions):
        if not isinstance(resolution, Mapping):
            raise NativeEvidenceError(f"resolutions[{index}] must be an object")
        resolution_id = resolution.get("resolution_id")
        if not isinstance(resolution_id, str) or not resolution_id.strip():
            raise NativeEvidenceError(f"resolutions[{index}].resolution_id must be non-empty")
        if resolution_id in seen_resolutions:
            raise NativeEvidenceError("N1 resolution IDs must be unique")
        seen_resolutions.add(resolution_id)
        rows = resolution.get("targets")
        if not isinstance(rows, list) or len(rows) != len(target_ids):
            raise NativeEvidenceError(f"resolutions[{index}].targets must be a list")
        for row in rows:
            if not isinstance(row, Mapping) or row.get("target_id") not in target_ids:
                raise NativeEvidenceError("N1 observation references an unknown target")
            target_id = str(row["target_id"])
            if resolution_id in per_target[target_id]:
                raise NativeEvidenceError("N1 has duplicate target rows at one resolution")
            raycast = row.get("raycast_witness_ids")
            depth = row.get("rendered_depth_witness_ids")
            if not isinstance(raycast, list) or not isinstance(depth, list):
                raise NativeEvidenceError(
                    "N1 rows require raycast and rendered-depth witness IDs"
                )
            if any(not isinstance(witness, str) or not witness for witness in raycast + depth):
                raise NativeEvidenceError("N1 witness IDs must be non-empty strings")
            if len(set(raycast)) != len(raycast) or len(set(depth)) != len(depth):
                raise NativeEvidenceError("N1 witness IDs must be unique within each backend")
            if set(raycast) != set(depth):
                raise NativeEvidenceError(
                    "raycast/rendered-depth witness mismatch; N1 fails closed"
                )
            visible_fraction = _finite(
                row.get("visible_area_fraction"), "visible_area_fraction"
            )
            occlusion = _finite(row.get("occlusion_ratio"), "occlusion_ratio")
            if not 0.0 <= visible_fraction <= 1.0 or not 0.0 <= occlusion <= 1.0:
                raise NativeEvidenceError("N1 visibility metrics must be in [0, 1]")
            per_target[target_id][resolution_id] = row
    if not required_resolutions.issubset(seen_resolutions):
        raise NativeEvidenceError("N1 requires coarse, medium, and fine resolutions")
    retained: set[str] = set()
    convergence: dict[str, Any] = {}
    for target_id, rows in per_target.items():
        if set(rows) != seen_resolutions:
            raise NativeEvidenceError(f"N1 is missing resolution rows for target {target_id}")
        final = rows["fine"]
        witnesses = set(final["raycast_witness_ids"])
        if witnesses:
            retained.add(target_id)
        previous = rows["medium"]
        delta = abs(
            float(final["visible_area_fraction"]) - float(previous["visible_area_fraction"])
        )
        convergence[target_id] = {
            "witness_count": len(witnesses),
            "visible_area_fraction": float(final["visible_area_fraction"]),
            "occlusion_ratio": float(final["occlusion_ratio"]),
            "fine_medium_delta": delta,
            "converged": delta <= tolerance,
        }
        if delta > tolerance:
            raise NativeEvidenceError(f"N1 target {target_id} has not converged")
    n0 = set(target_ids)
    return {
        "n0_ids": sorted(n0),
        "n1_ids": sorted(retained),
        "loss_sets": {"N0->N1": sorted(n0 - retained)},
        "n1_ratio": len(retained) / len(n0) if n0 else 0.0,
        "convergence": convergence,
        "raycast_depth_agreement": True,
        "formal": False,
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
