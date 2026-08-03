from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from aerocity_method.contracts.io import canonical_sha256
from aerocity_method.evaluation.hm3d_asset_provenance import (
    HM3D_ASSET_PROVENANCE_SCHEMA_VERSION,
    build_hm3d_asset_provenance,
    verify_hm3d_asset_provenance,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def _asset_files(tmp_path: Path, *, split: str = "train") -> tuple[Path, Path, Path]:
    collision = tmp_path / "scene.usd"
    collision.write_bytes(b"immutable collision derivative")
    conversion = tmp_path / "conversion.json"
    _write(
        conversion,
        {
            "schema_version": "hm3d-isaac-collision-usd-conversion-v1",
            "scene_id": "scene-train-001",
            "split": split,
            "source_glb_sha256": "1" * 64,
            "output_usd_sha256": _sha(collision),
        },
    )
    flight = tmp_path / "flight.json"
    _write(
        flight,
        {
            "schema_version": "hm3d-collision-flight-space-audit-v1",
            "scene_id": "scene-train-001",
            "source_glb_sha256": "1" * 64,
            "collision_manifest_sha256": _sha(conversion),
            "collision_usd_sha256": _sha(collision),
            "flight_space": {"free_flight_volume_m3": 10.0},
        },
    )
    return collision, conversion, flight


def test_asset_provenance_binds_scene_split_collision_and_flight_audit(tmp_path: Path) -> None:
    collision, conversion, flight = _asset_files(tmp_path)

    provenance = build_hm3d_asset_provenance(
        scene_id="scene-train-001",
        collision_usd=collision,
        collision_conversion_manifest=conversion,
        flight_space_audit=flight,
    )

    assert provenance["asset_split"] == "train"
    assert provenance["collision_representation"] == "converted_collision_usd"
    assert verify_hm3d_asset_provenance(
        provenance, scene_id="scene-train-001", expected_split="train"
    ) == provenance
    with pytest.raises(ValueError, match="does not match required 'validation' split"):
        verify_hm3d_asset_provenance(
            provenance, scene_id="scene-train-001", expected_split="validation"
        )


def test_asset_provenance_rejects_an_unbound_collision_usd(tmp_path: Path) -> None:
    collision, conversion, flight = _asset_files(tmp_path)
    collision.write_bytes(b"mutated collision without derivative manifest")

    with pytest.raises(ValueError, match="bound derivative manifest is required"):
        build_hm3d_asset_provenance(
            scene_id="scene-train-001",
            collision_usd=collision,
            collision_conversion_manifest=conversion,
            flight_space_audit=flight,
        )


def test_asset_provenance_hash_is_tamper_evident(tmp_path: Path) -> None:
    collision, conversion, flight = _asset_files(tmp_path)
    provenance = build_hm3d_asset_provenance(
        scene_id="scene-train-001",
        collision_usd=collision,
        collision_conversion_manifest=conversion,
        flight_space_audit=flight,
    )
    tampered = dict(provenance)
    tampered["asset_split"] = "validation"
    with pytest.raises(ValueError, match="hash does not match"):
        verify_hm3d_asset_provenance(tampered, scene_id="scene-train-001")

    tampered["asset_provenance_sha256"] = canonical_sha256(
        {key: value for key, value in tampered.items() if key != "asset_provenance_sha256"}
    )
    assert tampered["schema_version"] == HM3D_ASSET_PROVENANCE_SCHEMA_VERSION
    assert verify_hm3d_asset_provenance(
        tampered, scene_id="scene-train-001", expected_split="validation"
    )["asset_split"] == "validation"
