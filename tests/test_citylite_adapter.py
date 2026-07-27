from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from md_qd_swarm.citylite_adapter import (
    ADAPTER_SCHEMA,
    ProjectCityLiteError,
    _collision_enabled,
    _missing_material_target_category,
    _static_collision_override_paths,
    _supported_structural_geometry,
    _under_static_roots,
    resolve_artifact_path,
    resolve_project_citylite_authority,
    target_semantic_mapping_evidence,
    validate_project_native_scan_binding,
)


class _GeometryTypes:
    class Mesh:
        pass

    class Cube:
        pass

    class RectLight:
        pass


class _TypedPrim:
    def __init__(self, schema: type[object]) -> None:
        self.schema = schema

    def IsA(self, schema: type[object]) -> bool:
        return self.schema is schema


class _Attribute:
    def __init__(self, value: bool | None) -> None:
        self.value = value

    def HasAuthoredValueOpinion(self) -> bool:
        return self.value is not None

    def Get(self) -> bool:
        assert self.value is not None
        return self.value


class _CollisionPrim:
    def __init__(self, *, schema: bool, enabled: bool | None) -> None:
        self.schema = schema
        self.enabled = enabled

    def GetAppliedSchemas(self) -> list[str]:
        return ["PhysicsCollisionAPI"] if self.schema else []

    def GetAttribute(self, name: str) -> _Attribute:
        assert name == "physics:collisionEnabled"
        return _Attribute(self.enabled)


class _CameraData:
    def __init__(self, info: object) -> None:
        self.info = info


class _Camera:
    def __init__(self, info: object) -> None:
        self.data = _CameraData(info)


def test_target_semantic_mapping_requires_exact_disjoint_instance_labels() -> None:
    camera = _Camera(
        {
            "semantic_segmentation": {
                "idToLabels": {
                    "0": "BACKGROUND",
                    "7": {"class": "search_target", "target_id": "target-a"},
                    "9": '{"class":"search_target","target_id":"target-b"}',
                }
            }
        }
    )

    evidence = target_semantic_mapping_evidence(camera, ["target-a", "target-b"])

    assert evidence["search_target_semantic_ids"] == [7, 9]
    assert evidence["target_semantic_ids"] == {"target-a": [7], "target-b": [9]}
    assert evidence["missing_target_ids"] == []
    assert evidence["overlapping_semantic_ids"] == {}
    assert evidence["frame_instance_mapping_verified"] is True
    assert evidence["complete_manifest_mapping_verified"] is True
    assert evidence["exact_instance_mapping_verified"] is True

    frame_local = _Camera(
        {
            "semantic_segmentation": {
                "idToLabels": {
                    "0": "BACKGROUND",
                    "7": {"class": "search_target", "target_id": "target-a"},
                }
            }
        }
    )
    frame_evidence = target_semantic_mapping_evidence(
        frame_local, ["target-a", "target-b"]
    )
    assert frame_evidence["mapped_target_ids"] == ["target-a"]
    assert frame_evidence["not_present_in_frame_target_ids"] == ["target-b"]
    assert frame_evidence["frame_instance_mapping_verified"] is True
    assert frame_evidence["complete_manifest_mapping_verified"] is False
    assert frame_evidence["exact_instance_mapping_verified"] is False


def test_target_semantic_mapping_rejects_class_only_and_shared_ids() -> None:
    class_only = _Camera(
        {"semantic_segmentation": {"idToLabels": {"5": {"class": "search_target"}}}}
    )
    evidence = target_semantic_mapping_evidence(class_only, ["target-a", "target-b"])
    assert evidence["missing_target_ids"] == ["target-a", "target-b"]
    assert evidence["unmapped_search_target_semantic_ids"] == [5]
    assert evidence["frame_instance_mapping_verified"] is False
    assert evidence["exact_instance_mapping_verified"] is False

    shared = _Camera(
        {
            "semantic_segmentation": {
                "idToLabels": {
                    "5": {
                        "class": "search_target",
                        "aliases": ["target-a", "target-b"],
                    }
                }
            }
        }
    )
    evidence = target_semantic_mapping_evidence(shared, ["target-a", "target-b"])
    assert evidence["overlapping_semantic_ids"] == {
        "5": ["target-a", "target-b"]
    }
    assert evidence["frame_instance_mapping_verified"] is False
    assert evidence["exact_instance_mapping_verified"] is False


def _contract(tmp_path: Path) -> Path:
    asset_root = tmp_path / "assets"
    asset_root.mkdir()
    files = {
        "base_scene": asset_root / "base.usda",
        "structural_props": asset_root / "props.usda",
        "final_scene": asset_root / "final.usda",
    }
    for name, path in files.items():
        path.write_text(f"#usda 1.0\n# {name}\n", encoding="utf-8")
    payload = {
        "schema": ADAPTER_SCHEMA,
        "scene_id": "fixture-citylite",
        "adapter_version": "fixture-v1",
        "formal_admission": False,
        "asset_root_relative": "assets",
        "assets": {
            name: {
                "path": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "size_bytes": path.stat().st_size,
            }
            for name, path in files.items()
        },
        "selective_references": [
            {
                "source_prim": "/World/City/Rivermark",
                "destination_prim": "/World/StaticScene/City/Rivermark",
            }
        ],
        "flight_bounds_w_m": {"min": [-10, -10, 1], "max": [10, 10, 12]},
        "support_roots": ["/World/StaticScene/City/Rivermark"],
        "neutral_material_roots": ["/World/StaticScene/City/Rivermark/TaskObstacles"],
        "sar_overlay": {"version": "fixture-overlay-v1", "method_conditioning": False},
    }
    contract = tmp_path / "adapter.json"
    contract.write_text(json.dumps(payload), encoding="utf-8")
    return contract


def test_project_citylite_authority_binds_only_local_assets(tmp_path: Path) -> None:
    contract = _contract(tmp_path)
    first = resolve_project_citylite_authority(contract, workspace_root=tmp_path)
    second = resolve_project_citylite_authority(contract, workspace_root=tmp_path)

    assert first.scene_id == "fixture-citylite"
    assert first.scene_content_sha256 == second.scene_content_sha256
    assert first.final_scene_path == (tmp_path / "assets" / "final.usda").resolve()
    assert first.flight_minimum == (-10.0, -10.0, 1.0)


def test_structural_domains_match_scanner_geometry_types() -> None:
    assert _supported_structural_geometry(_TypedPrim(_GeometryTypes.Mesh), _GeometryTypes)
    assert _supported_structural_geometry(_TypedPrim(_GeometryTypes.Cube), _GeometryTypes)
    assert not _supported_structural_geometry(
        _TypedPrim(_GeometryTypes.RectLight), _GeometryTypes
    )


def test_explicitly_disabled_collision_api_is_not_counted_as_physical_coverage() -> None:
    assert _collision_enabled(_CollisionPrim(schema=True, enabled=True))
    assert _collision_enabled(_CollisionPrim(schema=True, enabled=None))
    assert not _collision_enabled(_CollisionPrim(schema=True, enabled=False))
    assert not _collision_enabled(_CollisionPrim(schema=False, enabled=None))


def test_static_root_check_cannot_match_a_shared_prefix() -> None:
    roots = ("/World/StaticScene/City", "/World/StaticScene/CityTaskObstacles")

    assert _under_static_roots("/World/StaticScene/City/Rivermark", roots)
    assert _under_static_roots("/World/StaticScene/CityTaskObstacles/collapse", roots)
    assert not _under_static_roots("/World/StaticScene/CityTaskObstaclesOld", roots)


def test_missing_material_targets_are_classified_fail_closed() -> None:
    roots = ("/World/StaticScene/City", "/World/StaticScene/CityTaskObstacles")

    assert (
        _missing_material_target_category("/World/Materials/Legacy", roots)
        == "excluded_world_material"
    )
    assert (
        _missing_material_target_category("/World/StaticScene/City/Building/Looks/Wood", roots)
        == "approved_static_local_look"
    )
    assert _missing_material_target_category("/World/Mission/Route/Looks/Orange", roots) == (
        "unexpected"
    )


def test_project_citylite_authority_rejects_asset_drift(tmp_path: Path) -> None:
    contract = _contract(tmp_path)
    (tmp_path / "assets" / "final.usda").write_text("changed", encoding="utf-8")

    with pytest.raises(ProjectCityLiteError, match="asset size drift|asset hash drift"):
        resolve_project_citylite_authority(contract, workspace_root=tmp_path)


def test_project_citylite_authority_rejects_workspace_escape(tmp_path: Path) -> None:
    contract = _contract(tmp_path)
    payload = json.loads(contract.read_text(encoding="utf-8"))
    payload["asset_root_relative"] = "../external-assets"
    contract.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ProjectCityLiteError, match="stay within"):
        resolve_project_citylite_authority(contract, workspace_root=tmp_path)


def test_project_citylite_authority_rejects_neutral_material_root_escape(
    tmp_path: Path,
) -> None:
    contract = _contract(tmp_path)
    payload = json.loads(contract.read_text(encoding="utf-8"))
    payload["neutral_material_roots"] = ["/World/Mission"]
    contract.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ProjectCityLiteError, match="neutral_material_roots"):
        resolve_project_citylite_authority(contract, workspace_root=tmp_path)


def test_static_collision_overrides_stay_unique_inside_support_roots() -> None:
    roots = ("/World/StaticScene/City/Rivermark",)
    path = "/World/StaticScene/City/Rivermark/Building/Facade"

    assert _static_collision_override_paths(
        {"static_geometry_collision_paths": [path]}, roots
    ) == (path,)
    with pytest.raises(ProjectCityLiteError, match="static support paths"):
        _static_collision_override_paths(
            {"static_geometry_collision_paths": ["/World/Mission/Facade"]}, roots
        )
    with pytest.raises(ProjectCityLiteError, match="must be unique"):
        _static_collision_override_paths(
            {"static_geometry_collision_paths": [path, path]}, roots
        )


def test_native_artifact_path_is_project_local() -> None:
    assert resolve_artifact_path("debug/native_runs/probe.json").parts[-3:] == (
        "debug",
        "native_runs",
        "probe.json",
    )
    with pytest.raises(ProjectCityLiteError, match="native artifacts must stay"):
        resolve_artifact_path("results/not-native-evidence.json")


def test_project_scan_binding_rejects_external_or_uncommitted_artifacts(tmp_path: Path) -> None:
    authority = resolve_project_citylite_authority(
        _contract(tmp_path), workspace_root=tmp_path
    )
    payload = {
        "scene_id": authority.scene_id,
        "scene_content_sha256": authority.scene_content_sha256,
        "source_tree_clean": True,
        "source_revision": "a" * 40,
        "tool_path": "tools/native_geometry_scan.py",
        "tool_sha256": "b" * 64,
        "stage_evidence": {
            "adapter_contract_sha256": authority.contract_sha256,
            "approved_static_local_look_target_count": 1,
            "composition_diagnostic_count": 0,
            "excluded_world_material_target_count": 0,
            "formal_admission": False,
            "neutral_material_policy_gprim_count": 8,
            "static_gprim_missing_material_binding_count": 1,
            "static_gprim_rebound_to_project_material_count": 1,
            "static_gprim_unresolved_material_binding_count": 0,
            "unexpected_missing_material_target_count": 0,
        },
    }
    validate_project_native_scan_binding(payload, authority)

    payload.pop("source_revision")
    with pytest.raises(ProjectCityLiteError, match="source_revision"):
        validate_project_native_scan_binding(payload, authority)


def test_project_scan_binding_rejects_material_closure_gaps(tmp_path: Path) -> None:
    authority = resolve_project_citylite_authority(
        _contract(tmp_path), workspace_root=tmp_path
    )
    payload = {
        "scene_id": authority.scene_id,
        "scene_content_sha256": authority.scene_content_sha256,
        "source_tree_clean": True,
        "source_revision": "a" * 40,
        "tool_path": "tools/native_geometry_scan.py",
        "tool_sha256": "b" * 64,
        "stage_evidence": {
            "adapter_contract_sha256": authority.contract_sha256,
            "approved_static_local_look_target_count": 1,
            "composition_diagnostic_count": 0,
            "excluded_world_material_target_count": 0,
            "formal_admission": False,
            "neutral_material_policy_gprim_count": 8,
            "static_gprim_missing_material_binding_count": 1,
            "static_gprim_rebound_to_project_material_count": 1,
            "static_gprim_unresolved_material_binding_count": 1,
            "unexpected_missing_material_target_count": 0,
        },
    }

    with pytest.raises(ProjectCityLiteError, match="unresolved material bindings"):
        validate_project_native_scan_binding(payload, authority)
