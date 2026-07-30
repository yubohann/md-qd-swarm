"""Fail-closed C2-compatible scene-family and training-readiness contract.

The three upstream C2 maps are useful integration and external-check scenes,
but they are not a sufficiently broad training distribution for deep RL.  This
module keeps that distinction machine-checkable: a future C2-compatible map
family must be registered, licensed, hashed and split before long training can
be called ready.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aerocity_method.adapters.c2 import C2Protocol
from aerocity_method.contracts.io import read_json_object, require_identifier, require_sha256

C2_TRAINING_SUITE_SCHEMA_VERSION = "c2-training-suite-v1"
C2_COMPATIBLE_SCENE_MANIFEST_SCHEMA_VERSION = "c2-compatible-scene-manifest-v1"
TRAINING_SPLIT_NAMES = frozenset({"development", "frozen_holdout"})
COMPATIBLE_MANIFEST_STATUSES = frozenset({"PLANNED", "REGISTERED"})
EXPECTED_OFFICIAL_TRAINING_ROLES = {
    "development": frozenset({"cubicle_office", "open_plan_office"}),
    "frozen_holdout": frozenset({"octa_maze"}),
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _positive_int(value: Any, name: str) -> int:
    resolved = _non_negative_int(value, name)
    if resolved == 0:
        raise ValueError(f"{name} must be positive")
    return resolved


@dataclass(frozen=True, slots=True)
class C2CompatibleScene:
    """One independently versioned C2-compatible map, never an official C2 map."""

    scene_id: str
    split_role: str
    pcd_path: str
    pcd_sha256: str
    source_license: str
    source_reference: str
    layout_family: str
    structural_axes: tuple[str, ...]

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> C2CompatibleScene:
        expected = {
            "scene_id",
            "split_role",
            "pcd_path",
            "pcd_sha256",
            "source_license",
            "source_reference",
            "layout_family",
            "structural_axes",
        }
        if set(payload) != expected:
            raise ValueError("C2-compatible scene fields mismatch")
        axes = payload["structural_axes"]
        if not isinstance(axes, list):
            raise ValueError("C2-compatible scene structural_axes must be a list")
        scene = cls(
            scene_id=str(payload["scene_id"]),
            split_role=str(payload["split_role"]),
            pcd_path=str(payload["pcd_path"]),
            pcd_sha256=str(payload["pcd_sha256"]),
            source_license=str(payload["source_license"]),
            source_reference=str(payload["source_reference"]),
            layout_family=str(payload["layout_family"]),
            structural_axes=tuple(str(axis) for axis in axes),
        )
        scene.validate()
        return scene

    def validate(self) -> None:
        require_identifier(self.scene_id, "C2-compatible scene_id")
        if self.split_role not in TRAINING_SPLIT_NAMES:
            raise ValueError("C2-compatible scene split_role is invalid")
        path = Path(self.pcd_path)
        if path.is_absolute() or not self.pcd_path or ".." in path.parts:
            raise ValueError("C2-compatible pcd_path must be a safe relative path")
        require_sha256(self.pcd_sha256, "C2-compatible pcd_sha256")
        require_identifier(self.source_license, "C2-compatible source_license")
        if self.source_license.casefold() in {"unknown", "unresolved", "none"}:
            raise ValueError("C2-compatible source_license must be resolved")
        require_identifier(self.source_reference, "C2-compatible source_reference")
        require_identifier(self.layout_family, "C2-compatible layout_family")
        if len(self.structural_axes) < 2 or len(self.structural_axes) != len(
            set(self.structural_axes)
        ):
            raise ValueError("C2-compatible scene requires two unique structural axes")
        for axis in self.structural_axes:
            require_identifier(axis, "C2-compatible structural axis")


@dataclass(frozen=True, slots=True)
class C2CompatibleSceneManifest:
    family_id: str
    status: str
    maps: tuple[C2CompatibleScene, ...]
    schema_version: str = C2_COMPATIBLE_SCENE_MANIFEST_SCHEMA_VERSION

    @classmethod
    def load(cls, path: Path) -> C2CompatibleSceneManifest:
        payload = read_json_object(path)
        expected = {
            "schema_version",
            "family_id",
            "status",
            "generation_contract",
            "maps",
            "claim_limit",
        }
        if set(payload) != expected:
            raise ValueError("C2-compatible manifest fields mismatch")
        if payload["schema_version"] != C2_COMPATIBLE_SCENE_MANIFEST_SCHEMA_VERSION:
            raise ValueError("C2-compatible manifest schema version mismatch")
        if not isinstance(payload["maps"], list):
            raise ValueError("C2-compatible manifest maps must be a list")
        if not isinstance(payload["generation_contract"], dict):
            raise ValueError("C2-compatible generation_contract must be an object")
        manifest = cls(
            family_id=str(payload["family_id"]),
            status=str(payload["status"]),
            maps=tuple(C2CompatibleScene.from_dict(row) for row in payload["maps"]),
        )
        manifest.validate()
        return manifest

    def validate(self) -> None:
        require_identifier(self.family_id, "C2-compatible family_id")
        if self.status not in COMPATIBLE_MANIFEST_STATUSES:
            raise ValueError("C2-compatible manifest status is invalid")
        identifiers = [scene.scene_id for scene in self.maps]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("C2-compatible scene identifiers must be unique")
        if self.status == "PLANNED" and self.maps:
            raise ValueError("a planned C2-compatible family must not list invented maps")
        if self.status == "REGISTERED" and not self.maps:
            raise ValueError("a registered C2-compatible family requires maps")


@dataclass(frozen=True, slots=True)
class C2TrainingSuite:
    qualification_protocol_path: str
    m0_v_gate_path: str
    official_training_roles: tuple[tuple[str, tuple[str, ...]], ...]
    compatible_manifest_path: str
    minimum_compatible_maps: tuple[tuple[str, int], ...]
    minimum_distinct_layout_families: tuple[tuple[str, int], ...]
    required_structural_axes: tuple[str, ...]
    schema_version: str = C2_TRAINING_SUITE_SCHEMA_VERSION

    @classmethod
    def load(cls, path: Path) -> C2TrainingSuite:
        payload = read_json_object(path)
        expected = {
            "schema_version",
            "benchmark_id",
            "qualification_protocol_path",
            "m0_v_gate_path",
            "official_training_roles",
            "compatible_manifest_path",
            "minimum_compatible_maps",
            "minimum_distinct_layout_families",
            "required_structural_axes",
            "claim_limit",
        }
        if set(payload) != expected:
            raise ValueError("C2 training-suite fields mismatch")
        if payload["schema_version"] != C2_TRAINING_SUITE_SCHEMA_VERSION:
            raise ValueError("C2 training-suite schema version mismatch")
        if payload["benchmark_id"] != "C2-Explorer-MARSIM":
            raise ValueError("C2 training-suite benchmark_id mismatch")
        for name in (
            "official_training_roles",
            "minimum_compatible_maps",
            "minimum_distinct_layout_families",
        ):
            if not isinstance(payload[name], dict) or set(payload[name]) != TRAINING_SPLIT_NAMES:
                raise ValueError(f"C2 training-suite {name} split names mismatch")
        axes = payload["required_structural_axes"]
        if not isinstance(axes, list):
            raise ValueError("C2 training-suite required_structural_axes must be a list")
        suite = cls(
            qualification_protocol_path=str(payload["qualification_protocol_path"]),
            m0_v_gate_path=str(payload["m0_v_gate_path"]),
            official_training_roles=tuple(
                sorted(
                    (str(role), tuple(str(scene) for scene in scenes))
                    for role, scenes in payload["official_training_roles"].items()
                )
            ),
            compatible_manifest_path=str(payload["compatible_manifest_path"]),
            minimum_compatible_maps=tuple(
                sorted(
                    (str(role), _positive_int(count, f"minimum_compatible_maps.{role}"))
                    for role, count in payload["minimum_compatible_maps"].items()
                )
            ),
            minimum_distinct_layout_families=tuple(
                sorted(
                    (
                        str(role),
                        _positive_int(count, f"minimum_distinct_layout_families.{role}"),
                    )
                    for role, count in payload["minimum_distinct_layout_families"].items()
                )
            ),
            required_structural_axes=tuple(str(axis) for axis in axes),
        )
        suite.validate()
        return suite

    def validate(self) -> None:
        for name in (
            "qualification_protocol_path",
            "m0_v_gate_path",
            "compatible_manifest_path",
        ):
            candidate = Path(getattr(self, name))
            if candidate.is_absolute() or not str(candidate) or ".." in candidate.parts:
                raise ValueError(f"C2 training-suite {name} must be a safe relative path")
        seen_scenes: set[str] = set()
        for _role, scenes in self.official_training_roles:
            if not scenes:
                raise ValueError("C2 training-suite official role must contain scenes")
            for scene in scenes:
                require_identifier(scene, "C2 official training scene")
                if scene in seen_scenes:
                    raise ValueError("official C2 scenes cannot cross training splits")
                seen_scenes.add(scene)
        if {role: frozenset(scenes) for role, scenes in self.official_training_roles} != (
            EXPECTED_OFFICIAL_TRAINING_ROLES
        ):
            raise ValueError("C2 official training roles differ from the frozen v1 split")
        if len(self.required_structural_axes) < 3 or len(self.required_structural_axes) != len(
            set(self.required_structural_axes)
        ):
            raise ValueError("C2 training-suite needs at least three unique structural axes")
        for axis in self.required_structural_axes:
            require_identifier(axis, "C2 training-suite structural axis")


def _safe_relative_path(value: str, name: str) -> Path:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{name} must be a safe relative path")
    return path


def audit_c2_training_suite(root: Path, config_path: Path) -> dict[str, Any]:
    """Report training readiness without starting a C2 or RL process."""

    root = root.resolve()
    suite = C2TrainingSuite.load(config_path)
    protocol = C2Protocol.load(root / _safe_relative_path(
        suite.qualification_protocol_path, "qualification_protocol_path"
    ))
    manifest = C2CompatibleSceneManifest.load(root / _safe_relative_path(
        suite.compatible_manifest_path, "compatible_manifest_path"
    ))

    blockers: list[str] = []
    official_roles = dict(suite.official_training_roles)
    official_scenes = {
        scene for _, scenes in protocol.scene_splits for scene in scenes
    }
    assigned_scenes = {scene for scenes in official_roles.values() for scene in scenes}
    if assigned_scenes != official_scenes:
        blockers.append("OFFICIAL_C2_TRAINING_SPLIT_INCOMPLETE")

    gate_path = root / _safe_relative_path(suite.m0_v_gate_path, "m0_v_gate_path")
    if not gate_path.is_file():
        blockers.append("C2_M0_V_GATE_MISSING")
        gate: dict[str, Any] = {}
    else:
        gate = read_json_object(gate_path)
        if gate.get("status") != "PASS":
            blockers.append("C2_M0_V_NOT_READY")
        open_ids = {
            str(row.get("blocker_id"))
            for row in gate.get("open_blockers", ())
            if isinstance(row, dict)
        }
        if open_ids & {
            "RUNTIME_TARGET_OPPORTUNITY_CLOSURE_MISSING",
            "MULTI_SCENE_TARGET_VALIDITY_MISSING",
            "OVERLAY_RUNTIME_ADMISSION_MISSING",
            "RUNTIME_CANDIDATE_DIVERSITY_MISSING",
        }:
            blockers.append("C2B_RUNTIME_CLOSURE_NOT_READY")
        if open_ids & {
            "BASELINE_BRACKET_MISSING",
            "FORMAL_FAILURE_DENOMINATOR_MISSING",
        }:
            blockers.append("C2C_COMMON_BUDGET_NOT_READY")

    map_counts = {role: 0 for role in TRAINING_SPLIT_NAMES}
    family_counts = {role: set() for role in TRAINING_SPLIT_NAMES}
    axes_by_role = {role: set() for role in TRAINING_SPLIT_NAMES}
    if manifest.status == "PLANNED":
        blockers.append("C2_COMPATIBLE_SCENE_FAMILY_NOT_REGISTERED")
    else:
        for scene in manifest.maps:
            if scene.scene_id in official_scenes:
                blockers.append("C2_COMPATIBLE_SCENE_REUSES_OFFICIAL_ID")
            pcd_path = root / _safe_relative_path(scene.pcd_path, "C2-compatible pcd_path")
            if not pcd_path.is_file():
                blockers.append(f"C2_COMPATIBLE_PCD_MISSING:{scene.scene_id}")
                continue
            if _sha256_file(pcd_path) != scene.pcd_sha256:
                blockers.append(f"C2_COMPATIBLE_PCD_HASH_MISMATCH:{scene.scene_id}")
                continue
            map_counts[scene.split_role] += 1
            family_counts[scene.split_role].add(scene.layout_family)
            axes_by_role[scene.split_role].update(scene.structural_axes)

    minimum_maps = dict(suite.minimum_compatible_maps)
    minimum_families = dict(suite.minimum_distinct_layout_families)
    required_axes = set(suite.required_structural_axes)
    for role in sorted(TRAINING_SPLIT_NAMES):
        if map_counts[role] < minimum_maps[role]:
            blockers.append(f"C2_COMPATIBLE_{role.upper()}_MAPS_INSUFFICIENT")
        if len(family_counts[role]) < minimum_families[role]:
            blockers.append(f"C2_COMPATIBLE_{role.upper()}_FAMILIES_INSUFFICIENT")
        if not required_axes.issubset(axes_by_role[role]):
            blockers.append(f"C2_COMPATIBLE_{role.upper()}_STRUCTURAL_COVERAGE_INSUFFICIENT")

    return {
        "schema_version": C2_TRAINING_SUITE_SCHEMA_VERSION,
        "benchmark_id": "C2-Explorer-MARSIM",
        "status": "TRAINING_READY" if not blockers else "TRAINING_NOT_READY",
        "official_training_roles": {
            role: list(scenes) for role, scenes in official_roles.items()
        },
        "compatible_family": {
            "family_id": manifest.family_id,
            "status": manifest.status,
            "map_counts": map_counts,
            "layout_family_counts": {
                role: len(families) for role, families in family_counts.items()
            },
            "structural_axes": {
                role: sorted(axes) for role, axes in axes_by_role.items()
            },
        },
        "m0_v_status": gate.get("status", "MISSING"),
        "open_blockers": sorted(set(blockers)),
        "claim_limit": (
            "This audit only controls whether long QD/RL training may begin. It does not "
            "admit a method, create C2-compatible scenes, expose private targets, or "
            "establish any performance result."
        ),
    }
