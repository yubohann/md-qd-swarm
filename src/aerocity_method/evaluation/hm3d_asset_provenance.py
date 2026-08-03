"""Bind a HM3D execution record to its immutable asset split and geometry.

QD calibration is train-only.  A command-line label such as ``--selection-
partition train`` is not sufficient evidence: the collision USD, ESDF audit,
and source GLB must all resolve to an official HM3D ``train`` asset.  This
module is deliberately independent of Isaac so the same check runs before
physics and again when P08 consumes a historical receipt.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from aerocity_method.contracts.io import canonical_sha256, require_identifier, require_sha256

HM3D_ASSET_PROVENANCE_SCHEMA_VERSION = "hm3d-asset-provenance-v1"
HM3D_COLLISION_CONVERSION_SCHEMA_VERSION = "hm3d-isaac-collision-usd-conversion-v1"
HM3D_COLLISION_DERIVATIVE_SCHEMA_VERSION = "hm3d-two-sided-collision-derivative-v1"
HM3D_FLIGHT_SPACE_AUDIT_SCHEMA_VERSION = "hm3d-collision-flight-space-audit-v1"
HM3D_EXPERIMENT_SPLITS = frozenset({"train", "validation"})


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_object(path: Path, label: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return payload


def _sha(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a SHA-256 digest")
    require_sha256(value, label)
    return value


def _same_path(path: Path, recorded: object, label: str) -> None:
    if not isinstance(recorded, str) or Path(recorded).expanduser().resolve() != path:
        raise ValueError(f"{label} does not match the supplied file")


def build_hm3d_asset_provenance(
    *,
    scene_id: str,
    collision_usd: Path,
    collision_conversion_manifest: Path,
    flight_space_audit: Path,
    collision_derivative_manifest: Path | None = None,
) -> dict[str, object]:
    """Verify an executable HM3D derivative and emit its compact provenance.

    The collision conversion manifest names the licensed GLB and its official
    split.  Passing a two-sided collision derivative is allowed only when its
    own manifest is cryptographically bound to that conversion.  The ESDF
    audit must in turn bind to the exact collision USD used by PhysX.
    """

    scene = require_identifier(scene_id, "HM3D scene_id")
    collision_path = collision_usd.expanduser().resolve()
    conversion_path = collision_conversion_manifest.expanduser().resolve()
    flight_path = flight_space_audit.expanduser().resolve()
    derivative_path = (
        collision_derivative_manifest.expanduser().resolve()
        if collision_derivative_manifest is not None
        else None
    )
    for path, label in (
        (collision_path, "collision USD"),
        (conversion_path, "collision conversion manifest"),
        (flight_path, "flight-space audit"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} is missing: {path}")
    if derivative_path is not None and not derivative_path.is_file():
        raise FileNotFoundError(f"collision derivative manifest is missing: {derivative_path}")

    conversion = _read_object(conversion_path, "collision conversion manifest")
    if conversion.get("schema_version") != HM3D_COLLISION_CONVERSION_SCHEMA_VERSION:
        raise ValueError("unsupported HM3D collision conversion manifest schema")
    if conversion.get("scene_id") != scene:
        raise ValueError("collision conversion manifest scene does not match command")
    split = conversion.get("split")
    if split not in HM3D_EXPERIMENT_SPLITS:
        raise ValueError("collision conversion manifest must declare official train or validation split")
    source_glb_sha = _sha(conversion.get("source_glb_sha256"), "conversion source GLB hash")
    conversion_output_sha = _sha(conversion.get("output_usd_sha256"), "conversion output USD hash")
    conversion_sha = _sha256_file(conversion_path)
    collision_sha = _sha256_file(collision_path)

    derivative_sha: str | None = None
    collision_kind = "converted_collision_usd"
    if collision_sha == conversion_output_sha:
        if derivative_path is not None:
            raise ValueError("derivative manifest supplied for the unmodified collision USD")
    else:
        if derivative_path is None:
            raise ValueError(
                "collision USD differs from its conversion manifest; a bound derivative manifest is required"
            )
        derivative = _read_object(derivative_path, "collision derivative manifest")
        if derivative.get("schema_version") != HM3D_COLLISION_DERIVATIVE_SCHEMA_VERSION:
            raise ValueError("unsupported HM3D collision derivative manifest schema")
        if derivative.get("scene_id") != scene:
            raise ValueError("collision derivative manifest scene does not match command")
        if _sha(derivative.get("output_usd_sha256"), "derivative output USD hash") != collision_sha:
            raise ValueError("collision derivative manifest does not bind the supplied collision USD")
        if _sha(
            derivative.get("source_collision_manifest_sha256"),
            "derivative source conversion manifest hash",
        ) != conversion_sha:
            raise ValueError("collision derivative is not bound to this conversion manifest")
        if _sha(
            derivative.get("source_collision_usd_sha256"),
            "derivative source collision USD hash",
        ) != conversion_output_sha:
            raise ValueError("collision derivative is not bound to the converted collision USD")
        if _sha(derivative.get("source_glb_sha256"), "derivative source GLB hash") != source_glb_sha:
            raise ValueError("collision derivative source GLB does not match conversion")
        derivative_details = derivative.get("derivative")
        if not isinstance(derivative_details, Mapping):
            raise ValueError("collision derivative manifest lacks derivative details")
        if derivative_details.get("changes_vertex_positions") is not False or derivative_details.get(
            "changes_world_transform"
        ) is not False:
            raise ValueError("collision derivative changed geometry coordinates or world transform")
        derivative_sha = _sha256_file(derivative_path)
        collision_kind = "bound_collision_derivative"

    flight = _read_object(flight_path, "flight-space audit")
    if flight.get("schema_version") != HM3D_FLIGHT_SPACE_AUDIT_SCHEMA_VERSION:
        raise ValueError("unsupported HM3D flight-space audit schema")
    if flight.get("scene_id") != scene:
        raise ValueError("flight-space audit scene does not match command")
    if _sha(flight.get("source_glb_sha256"), "flight-space source GLB hash") != source_glb_sha:
        raise ValueError("flight-space audit source GLB does not match conversion")
    if _sha(
        flight.get("collision_manifest_sha256"), "flight-space conversion manifest hash"
    ) != conversion_sha:
        raise ValueError("flight-space audit is not bound to this conversion manifest")
    if _sha(flight.get("collision_usd_sha256"), "flight-space collision USD hash") != collision_sha:
        raise ValueError("flight-space audit is not bound to the supplied collision USD")
    if derivative_sha is not None:
        derivative_provenance = flight.get("collision_derivative_provenance")
        if not isinstance(derivative_provenance, Mapping) or _sha(
            derivative_provenance.get("manifest_sha256"), "flight-space derivative manifest hash"
        ) != derivative_sha:
            raise ValueError("flight-space audit is not bound to the collision derivative")
    flight_space = flight.get("flight_space")
    if not isinstance(flight_space, Mapping) or float(flight_space.get("free_flight_volume_m3", 0.0)) <= 0.0:
        raise ValueError("flight-space audit has no positive free-flight-volume denominator")

    payload: dict[str, object] = {
        "schema_version": HM3D_ASSET_PROVENANCE_SCHEMA_VERSION,
        "scene_id": scene,
        "asset_split": split,
        "source_glb_sha256": source_glb_sha,
        "collision_conversion_manifest_sha256": conversion_sha,
        "collision_usd_sha256": collision_sha,
        "collision_representation": collision_kind,
        "collision_derivative_manifest_sha256": derivative_sha,
        "flight_space_audit_sha256": _sha256_file(flight_path),
    }
    return {**payload, "asset_provenance_sha256": canonical_sha256(payload)}


def verify_hm3d_asset_provenance(
    payload: Mapping[str, object],
    *,
    scene_id: str,
    expected_split: str | None = None,
) -> dict[str, object]:
    """Validate a compact provenance record embedded in an immutable P07 row."""

    if expected_split is not None and expected_split not in HM3D_EXPERIMENT_SPLITS:
        raise ValueError("expected HM3D provenance split is invalid")
    if not isinstance(payload, Mapping):
        raise ValueError("P07 record lacks HM3D asset provenance")
    provenance = dict(payload)
    if provenance.get("schema_version") != HM3D_ASSET_PROVENANCE_SCHEMA_VERSION:
        raise ValueError("P07 record uses an unsupported HM3D asset provenance schema")
    scene = require_identifier(provenance.get("scene_id"), "P07 provenance scene_id")
    if scene != scene_id:
        raise ValueError("P07 provenance scene does not match the execution scene")
    split = provenance.get("asset_split")
    if split not in HM3D_EXPERIMENT_SPLITS:
        raise ValueError("P07 provenance does not declare an official train or validation split")
    if expected_split is not None and split != expected_split:
        raise ValueError(
            f"P07 provenance split {split!r} does not match required {expected_split!r} split"
        )
    for name in (
        "source_glb_sha256",
        "collision_conversion_manifest_sha256",
        "collision_usd_sha256",
        "flight_space_audit_sha256",
    ):
        _sha(provenance.get(name), f"P07 provenance {name}")
    derivative_sha = provenance.get("collision_derivative_manifest_sha256")
    if derivative_sha is not None:
        _sha(derivative_sha, "P07 provenance derivative manifest hash")
    if provenance.get("collision_representation") not in {
        "converted_collision_usd",
        "bound_collision_derivative",
    }:
        raise ValueError("P07 provenance collision representation is invalid")
    unsigned = dict(provenance)
    recorded = _sha(unsigned.pop("asset_provenance_sha256", None), "P07 provenance hash")
    if canonical_sha256(unsigned) != recorded:
        raise ValueError("P07 provenance hash does not match its content")
    return provenance


__all__ = [
    "HM3D_ASSET_PROVENANCE_SCHEMA_VERSION",
    "HM3D_EXPERIMENT_SPLITS",
    "build_hm3d_asset_provenance",
    "verify_hm3d_asset_provenance",
]
