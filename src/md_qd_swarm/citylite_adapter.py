"""Project-owned adapter for the local Rivermark City-Lite SAR scene.

The adapter deliberately has no Isaac imports at module import time.  A normal
Python process can therefore validate the project-local asset contract before
Kit starts.  External datasets and the separate ``rivermark-benchmark``
package are not part of this authority or runtime dependency graph.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ADAPTER_SCHEMA = "md-qd-swarm.project-citylite-adapter.v1"
ARTIFACT_ROOT_RELATIVE = Path("debug") / "native_runs"
_HEX = frozenset("0123456789abcdef")
_NEUTRAL_STATIC_MATERIAL_PATH = "/World/MDQDStaticMaterials/NeutralStructural"


class ProjectCityLiteError(ValueError):
    """Raised when the project-owned City-Lite authority fails closed."""


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(char not in _HEX for char in value):
        raise ProjectCityLiteError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _vec3(value: Any, label: str) -> tuple[float, float, float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        raise ProjectCityLiteError(f"{label} must contain three finite coordinates")
    result = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in result):
        raise ProjectCityLiteError(f"{label} must contain three finite coordinates")
    return result  # type: ignore[return-value]


def _relative_path(value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ProjectCityLiteError(f"{label} must be a non-empty relative path")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ProjectCityLiteError(f"{label} must stay within the md_qd_swarm workspace")
    return path


def _static_collision_override_paths(
    overlay: Mapping[str, Any],
    support_roots: Sequence[str],
) -> tuple[str, ...]:
    raw_paths = overlay.get("static_geometry_collision_paths", [])
    if not isinstance(raw_paths, list) or any(
        not isinstance(path, str)
        or not path.startswith("/World/StaticScene/")
        or not _under_static_roots(path, support_roots)
        for path in raw_paths
    ):
        raise ProjectCityLiteError(
            "sar_overlay.static_geometry_collision_paths must contain static support paths"
        )
    if len(set(raw_paths)) != len(raw_paths):
        raise ProjectCityLiteError(
            "sar_overlay.static_geometry_collision_paths must be unique"
        )
    return tuple(raw_paths)


def _inside(path: Path, root: Path, label: str) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ProjectCityLiteError(f"{label} escapes the md_qd_swarm workspace") from exc
    return resolved


@dataclass(frozen=True, slots=True)
class ProjectAsset:
    name: str
    path: Path
    sha256: str
    size_bytes: int


@dataclass(frozen=True, slots=True)
class ProjectCityLiteAuthority:
    scene_id: str
    adapter_version: str
    contract_path: Path
    contract_sha256: str
    scene_content_sha256: str
    assets: Mapping[str, ProjectAsset]
    selective_references: tuple[tuple[str, str], ...]
    flight_minimum: tuple[float, float, float]
    flight_maximum: tuple[float, float, float]
    support_roots: tuple[str, ...]
    neutral_material_roots: tuple[str, ...]
    sar_overlay: Mapping[str, Any]

    @property
    def final_scene_path(self) -> Path:
        return self.assets["final_scene"].path


@dataclass(frozen=True, slots=True)
class StructuralAabb:
    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]
    source_prim: str
    category: str


def resolve_project_citylite_authority(
    contract_path: str | Path,
    *,
    workspace_root: str | Path | None = None,
) -> ProjectCityLiteAuthority:
    """Validate the small project-local scene contract and all direct assets."""

    root = project_root() if workspace_root is None else Path(workspace_root).resolve()
    supplied = Path(contract_path)
    if not supplied.is_absolute():
        supplied = root / supplied
    contract = _inside(supplied, root, "scene contract")
    try:
        payload = json.loads(contract.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProjectCityLiteError(f"cannot read project City-Lite contract: {contract}") from exc
    if not isinstance(payload, Mapping) or payload.get("schema") != ADAPTER_SCHEMA:
        raise ProjectCityLiteError("project City-Lite adapter schema mismatch")
    if payload.get("formal_admission") is not False:
        raise ProjectCityLiteError(
            "local adapter contract must remain non-formal until the complete "
            "layer closure is frozen"
        )
    scene_id = payload.get("scene_id")
    version = payload.get("adapter_version")
    if not isinstance(scene_id, str) or not scene_id.strip():
        raise ProjectCityLiteError("scene_id must be non-empty")
    if not isinstance(version, str) or not version.strip():
        raise ProjectCityLiteError("adapter_version must be non-empty")

    asset_root = _inside(
        root / _relative_path(payload.get("asset_root_relative"), "asset_root_relative"),
        root,
        "asset root",
    )
    raw_assets = payload.get("assets")
    required_assets = {"base_scene", "structural_props", "final_scene"}
    if not isinstance(raw_assets, Mapping) or set(raw_assets) != required_assets:
        raise ProjectCityLiteError(
            "assets must contain exactly base_scene, structural_props, and final_scene"
        )
    assets: dict[str, ProjectAsset] = {}
    for name in sorted(required_assets):
        item = raw_assets[name]
        if not isinstance(item, Mapping):
            raise ProjectCityLiteError(f"assets.{name} must be an object")
        relative = _relative_path(item.get("path"), f"assets.{name}.path")
        path = _inside(asset_root / relative, asset_root, f"assets.{name}.path")
        if not path.is_file():
            raise ProjectCityLiteError(f"project City-Lite asset is missing: {path}")
        expected_hash = _sha256(item.get("sha256"), f"assets.{name}.sha256")
        size = item.get("size_bytes")
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ProjectCityLiteError(f"assets.{name}.size_bytes must be positive")
        if path.stat().st_size != size:
            raise ProjectCityLiteError(f"project City-Lite asset size drift: {name}")
        if _sha256_file(path) != expected_hash:
            raise ProjectCityLiteError(f"project City-Lite asset hash drift: {name}")
        assets[name] = ProjectAsset(name, path, expected_hash, size)

    raw_references = payload.get("selective_references")
    if not isinstance(raw_references, list) or not raw_references:
        raise ProjectCityLiteError("selective_references must be a non-empty list")
    references: list[tuple[str, str]] = []
    for index, item in enumerate(raw_references):
        if not isinstance(item, Mapping):
            raise ProjectCityLiteError(f"selective_references[{index}] must be an object")
        source, destination = item.get("source_prim"), item.get("destination_prim")
        if not isinstance(source, str) or not source.startswith("/World/"):
            raise ProjectCityLiteError(f"selective_references[{index}].source_prim is invalid")
        if not isinstance(destination, str) or not destination.startswith("/World/StaticScene/"):
            raise ProjectCityLiteError(
                f"selective_references[{index}].destination_prim is invalid"
            )
        references.append((source, destination))
    if len(set(references)) != len(references):
        raise ProjectCityLiteError("selective_references must be unique")

    flight = payload.get("flight_bounds_w_m")
    if not isinstance(flight, Mapping):
        raise ProjectCityLiteError("flight_bounds_w_m must be an object")
    minimum = _vec3(flight.get("min"), "flight_bounds_w_m.min")
    maximum = _vec3(flight.get("max"), "flight_bounds_w_m.max")
    if any(minimum[axis] >= maximum[axis] for axis in range(3)):
        raise ProjectCityLiteError("flight_bounds_w_m must have positive volume")
    raw_roots = payload.get("support_roots")
    if not isinstance(raw_roots, list) or not raw_roots or any(
        not isinstance(item, str) or not item.startswith("/World/StaticScene/")
        for item in raw_roots
    ):
        raise ProjectCityLiteError("support_roots must contain project static-scene prims")
    neutral_roots = payload.get("neutral_material_roots")
    if not isinstance(neutral_roots, list) or not neutral_roots or any(
        not isinstance(item, str) or not _under_static_roots(item, raw_roots)
        for item in neutral_roots
    ):
        raise ProjectCityLiteError(
            "neutral_material_roots must stay within project support_roots"
        )
    if len(set(neutral_roots)) != len(neutral_roots):
        raise ProjectCityLiteError("neutral_material_roots must be unique")
    overlay = payload.get("sar_overlay")
    if not isinstance(overlay, Mapping) or not isinstance(overlay.get("version"), str):
        raise ProjectCityLiteError("sar_overlay must carry a version")
    _static_collision_override_paths(overlay, raw_roots)

    content_payload = {
        "scene_id": scene_id,
        "adapter_version": version,
        "assets": {
            name: {"sha256": asset.sha256, "size_bytes": asset.size_bytes}
            for name, asset in sorted(assets.items())
        },
        "selective_references": references,
        "flight_bounds_w_m": {"min": minimum, "max": maximum},
        "support_roots": list(raw_roots),
        "neutral_material_roots": neutral_roots,
        "sar_overlay": overlay,
    }
    content_hash = hashlib.sha256(
        (json.dumps(content_payload, sort_keys=True, separators=(",", ":")) + "\n").encode()
    ).hexdigest()
    return ProjectCityLiteAuthority(
        scene_id=scene_id,
        adapter_version=version,
        contract_path=contract,
        contract_sha256=_sha256_file(contract),
        scene_content_sha256=content_hash,
        assets=assets,
        selective_references=tuple(references),
        flight_minimum=minimum,
        flight_maximum=maximum,
        support_roots=tuple(raw_roots),
        neutral_material_roots=tuple(neutral_roots),
        sar_overlay=dict(overlay),
    )


def resolve_artifact_path(path: str | Path) -> Path:
    """Keep native evidence in this project's ignored diagnostic tree."""

    root = project_root()
    supplied = Path(path)
    resolved = supplied.resolve() if supplied.is_absolute() else (root / supplied).resolve()
    artifact_root = (root / ARTIFACT_ROOT_RELATIVE).resolve()
    try:
        resolved.relative_to(artifact_root)
    except ValueError as exc:
        raise ProjectCityLiteError(
            f"native artifacts must stay under {ARTIFACT_ROOT_RELATIVE.as_posix()}"
        ) from exc
    return resolved


def committed_source_state(tool_path: str | Path) -> dict[str, Any]:
    """Bind a native artifact to a committed clean tree and exact tool bytes."""

    root = project_root()
    tool = _inside(Path(tool_path), root, "native tool")
    if not tool.is_file():
        raise ProjectCityLiteError("native tool path must identify a file")

    def git(*args: str) -> str:
        completed = subprocess.run(
            ["git", "-C", str(root), *args],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if completed.returncode != 0:
            raise RuntimeError(f"git source preflight failed: {completed.stderr.strip()}")
        return completed.stdout.strip()

    revision = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "--untracked-files=normal")
    if dirty:
        raise RuntimeError("native capture requires a clean committed source tree")
    return {
        "source_revision": revision,
        "source_tree_clean": True,
        "tool_path": tool.relative_to(root).as_posix(),
        "tool_sha256": _sha256_file(tool),
    }


def validate_project_native_scan_binding(
    payload: Mapping[str, Any], authority: ProjectCityLiteAuthority
) -> None:
    """Reject scans not produced by this project's committed adapter chain."""

    if payload.get("scene_id") != authority.scene_id:
        raise ProjectCityLiteError(
            "native geometry scan scene_id does not match the project adapter"
        )
    if payload.get("scene_content_sha256") != authority.scene_content_sha256:
        raise ProjectCityLiteError(
            "native geometry scan content hash does not match the project adapter"
        )
    if payload.get("source_tree_clean") is not True:
        raise ProjectCityLiteError("native geometry scan is not bound to a clean source tree")
    revision = payload.get("source_revision")
    if not isinstance(revision, str) or len(revision) != 40 or any(
        character not in _HEX for character in revision
    ):
        raise ProjectCityLiteError("native geometry scan source_revision is invalid")
    _sha256(payload.get("tool_sha256"), "native geometry scan tool_sha256")
    if payload.get("tool_path") != "tools/native_geometry_scan.py":
        raise ProjectCityLiteError("native geometry scan tool_path is invalid")
    stage_evidence = payload.get("stage_evidence")
    if not isinstance(stage_evidence, Mapping):
        raise ProjectCityLiteError("native geometry scan stage_evidence is missing")
    if stage_evidence.get("adapter_contract_sha256") != authority.contract_sha256:
        raise ProjectCityLiteError("native geometry scan adapter contract hash mismatch")
    if stage_evidence.get("formal_admission") is not False:
        raise ProjectCityLiteError("native geometry scan must remain non-formal")
    count_fields = (
        "composition_diagnostic_count",
        "neutral_material_policy_gprim_count",
        "static_gprim_missing_material_binding_count",
        "excluded_world_material_target_count",
        "approved_static_local_look_target_count",
        "unexpected_missing_material_target_count",
        "static_gprim_rebound_to_project_material_count",
        "static_gprim_unresolved_material_binding_count",
    )
    counts: dict[str, int] = {}
    for field in count_fields:
        value = stage_evidence.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ProjectCityLiteError(
                f"native geometry scan stage_evidence.{field} must be a non-negative integer"
            )
        counts[field] = value
    if counts["neutral_material_policy_gprim_count"] <= 0:
        raise ProjectCityLiteError("native geometry scan did not apply neutral material policy")
    if counts["static_gprim_missing_material_binding_count"] != counts[
        "static_gprim_rebound_to_project_material_count"
    ]:
        raise ProjectCityLiteError("native geometry scan did not repair every missing binding")
    if counts["unexpected_missing_material_target_count"]:
        raise ProjectCityLiteError("native geometry scan contains unexpected material targets")
    if counts["static_gprim_unresolved_material_binding_count"]:
        raise ProjectCityLiteError("native geometry scan contains unresolved material bindings")


def activate_local_isaaclab_source(source_root: str | Path | None = None) -> Path:
    """Activate the IsaacLab source belonging to this workspace installation."""

    candidates: list[Path] = []
    configured = os.environ.get("MD_QD_SWARM_ISAACLAB_SOURCE")
    if source_root is not None:
        candidates.append(Path(source_root))
    elif configured:
        candidates.append(Path(configured))
    else:
        for ancestor in (project_root(), *project_root().parents):
            candidates.append(ancestor / "source" / "isaaclab")
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        package_root = resolved / "isaaclab"
        if not (package_root / "__init__.py").is_file():
            continue
        loaded = sys.modules.get("isaaclab")
        if loaded is not None:
            loaded_file = getattr(loaded, "__file__", None)
            try:
                Path(loaded_file).resolve().relative_to(package_root)
            except (TypeError, OSError, ValueError) as exc:
                raise RuntimeError(
                    "isaaclab is already imported from a different source tree"
                ) from exc
        source = str(resolved)
        if source not in sys.path:
            sys.path.insert(0, source)
        return resolved
    raise RuntimeError(
        "the local IsaacLab source could not be activated; set "
        "MD_QD_SWARM_ISAACLAB_SOURCE to its source/isaaclab directory"
    )


def _collision_enabled(prim: Any) -> bool:
    attribute = prim.GetAttribute("physics:collisionEnabled")
    if attribute and attribute.HasAuthoredValueOpinion():
        try:
            return bool(attribute.Get())
        except Exception:
            return False
    try:
        if "PhysicsCollisionAPI" in {str(schema) for schema in prim.GetAppliedSchemas()}:
            return True
    except Exception:
        pass
    return False


def _ground_or_helper(path: str) -> bool:
    lowered = path.lower()
    return any(
        token in lowered
        for token in (
            "ground",
            "terrain",
            "road",
            "street",
            "asphalt",
            "sidewalk",
            "crosswalk",
            "lane",
            "curb",
            "foundation",
            "landscape",
            "grass",
            "/materials",
            "/render",
            "/lights",
            "lamppost",
            "telephone_wire",
        )
    )


def _structural_category(path: str) -> str | None:
    lowered = path.lower()
    if "/citytaskobstacles/" in lowered or any(
        token in lowered for token in ("rubble", "debris", "collapse")
    ):
        return "rubble_edge"
    if "roof" in lowered:
        return "roof"
    if any(token in lowered for token in ("entrance", "door")):
        return "entrance"
    if any(token in lowered for token in ("alley", "corridor")):
        return "alley"
    if any(
        token in lowered
        for token in ("building", "facade", "wall", "tower", "structure", "garage", "shed")
    ):
        return "facade"
    return None


def _supported_structural_geometry(prim: Any, usd_geom: Any) -> bool:
    """Match support domains to the geometry types consumed by the scanner."""

    return bool(prim.IsA(usd_geom.Mesh) or prim.IsA(usd_geom.Cube))


def _under_static_roots(path: str, roots: Sequence[str]) -> bool:
    return any(path == root or path.startswith(root + "/") for root in roots)


def _missing_material_target_category(
    target: str,
    roots: Sequence[str],
) -> str:
    if target.startswith("/World/Materials/"):
        return "excluded_world_material"
    if _under_static_roots(target, roots):
        return "approved_static_local_look"
    return "unexpected"


def _replace_missing_static_material_bindings(
    stage: Any,
    authority: ProjectCityLiteAuthority,
) -> dict[str, int]:
    """Replace only broken imported material targets with a project-owned material.

    Selective references can drop two known classes of binding target: absolute
    paths below the excluded source ``/World/Materials`` hierarchy, and local
    ``Looks`` prims below an otherwise approved static reference. Importing the
    source hierarchy would also import old task-labelled material content. This
    function instead authors one neutral local material over precisely those two
    classes. Valid source materials are left unchanged and any other missing
    target fails closed.
    """

    from pxr import Sdf, UsdGeom, UsdShade

    material = UsdShade.Material.Define(stage, _NEUTRAL_STATIC_MATERIAL_PATH)
    shader = UsdShade.Shader.Define(stage, f"{_NEUTRAL_STATIC_MATERIAL_PATH}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((0.34, 0.31, 0.28))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.82)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

    missing_bindings: list[tuple[Any, Any, list[Any]]] = []
    policy_neutralized = 0
    category_counts = {
        "excluded_world_material": 0,
        "approved_static_local_look": 0,
        "unexpected": 0,
    }
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not _under_static_roots(path, authority.support_roots) or not prim.IsA(
            UsdGeom.Gprim
        ):
            continue
        if _under_static_roots(path, authority.neutral_material_roots):
            UsdShade.MaterialBindingAPI(prim).Bind(material)
            policy_neutralized += 1
            continue
        binding = UsdShade.MaterialBindingAPI(prim)
        targets = binding.GetDirectBindingRel().GetTargets()
        missing = [target for target in targets if not stage.GetPrimAtPath(target).IsValid()]
        if not missing:
            continue
        missing_bindings.append((prim, binding, missing))
        for target in missing:
            category = _missing_material_target_category(
                str(target), authority.support_roots
            )
            category_counts[category] += 1

    if category_counts["unexpected"]:
        first = next(
            (prim, target)
            for prim, _binding, targets in missing_bindings
            for target in targets
            if _missing_material_target_category(str(target), authority.support_roots)
            == "unexpected"
        )
        raise RuntimeError(
            "project City-Lite static geometry has unexpected unresolved material "
            f"bindings count={category_counts['unexpected']} first={first[0].GetPath()}:"
            f"{first[1]}"
        )

    rebound = 0
    for _prim, binding, _targets in missing_bindings:
        binding.Bind(material)
        rebound += 1

    unresolved = 0
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not _under_static_roots(path, authority.support_roots) or not prim.IsA(
            UsdGeom.Gprim
        ):
            continue
        for target in UsdShade.MaterialBindingAPI(prim).GetDirectBindingRel().GetTargets():
            if not stage.GetPrimAtPath(target).IsValid():
                unresolved += 1
    if unresolved:
        raise RuntimeError(
            "project City-Lite material normalization left unresolved static bindings: "
            f"{unresolved}"
        )
    return {
        "neutral_material_policy_gprim_count": policy_neutralized,
        "static_gprim_missing_material_binding_count": len(missing_bindings),
        "excluded_world_material_target_count": category_counts[
            "excluded_world_material"
        ],
        "approved_static_local_look_target_count": category_counts[
            "approved_static_local_look"
        ],
        "unexpected_missing_material_target_count": category_counts["unexpected"],
        "static_gprim_rebound_to_project_material_count": rebound,
        "static_gprim_unresolved_material_binding_count": unresolved,
    }


def compose_project_citylite_stage(
    authority: ProjectCityLiteAuthority,
) -> tuple[Any, dict[str, Any]]:
    """Compose only project-approved static prims into a fresh Isaac stage."""

    import omni.usd
    from pxr import Tf, UsdGeom, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("Isaac did not provide a writable USD stage")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetTimeCodesPerSecond(60.0)
    stage.SetFramesPerSecond(60.0)
    UsdGeom.Xform.Define(stage, "/World/StaticScene")
    mark = Tf.Error.Mark()
    mark.SetMark()
    for source_prim, destination_prim in authority.selective_references:
        destination = UsdGeom.Xform.Define(stage, destination_prim).GetPrim()
        if not destination.GetReferences().AddReference(
            str(authority.final_scene_path), source_prim
        ):
            raise RuntimeError(f"could not reference project City-Lite prim {source_prim}")
    material_evidence = _replace_missing_static_material_bindings(stage, authority)
    stage.Load()
    collision_override_paths = _static_collision_override_paths(
        authority.sar_overlay,
        authority.support_roots,
    )
    triangle_mesh_override_count = 0
    for path in collision_override_paths:
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid() or not prim.IsActive() or not _supported_structural_geometry(
            prim, UsdGeom
        ):
            raise RuntimeError(f"SAR collision override is not active Mesh/Cube geometry: {path}")
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True).Set(True)
        if prim.IsA(UsdGeom.Mesh):
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr().Set("none")
            triangle_mesh_override_count += 1
    diagnostics = [str(error) for error in mark.GetErrors()]
    unresolved = [
        message
        for message in diagnostics
        if any(
            token in message.lower()
            for token in ("unresolved", "could not open", "failed to open")
        )
    ]
    if unresolved:
        raise RuntimeError(
            "project City-Lite composition has unresolved USD layers: "
            + " | ".join(unresolved[:4])
        )
    static_paths = [
        str(prim.GetPath())
        for prim in stage.Traverse()
        if prim.IsActive() and str(prim.GetPath()).startswith("/World/StaticScene/")
    ]
    forbidden_tokens = ("/Mission", "/Drones", "/SearchTargets", "/Swarm")
    forbidden = [path for path in static_paths if any(token in path for token in forbidden_tokens)]
    if forbidden:
        raise RuntimeError(
            "project City-Lite selective composition imported task/runtime prims: "
            + ", ".join(forbidden[:8])
        )
    collision_paths = [
        path
        for path in static_paths
        if _collision_enabled(stage.GetPrimAtPath(path))
    ]
    return stage, {
        "adapter_schema": ADAPTER_SCHEMA,
        "adapter_version": authority.adapter_version,
        "adapter_contract_sha256": authority.contract_sha256,
        "scene_content_sha256": authority.scene_content_sha256,
        "active_static_prim_count": len(static_paths),
        "native_collision_count": len(collision_paths),
        "sar_collision_override_count": len(collision_override_paths),
        "sar_triangle_mesh_collision_override_count": triangle_mesh_override_count,
        "composition_diagnostic_count": len(diagnostics),
        **material_evidence,
        "formal_admission": False,
    }


def extract_project_structural_aabbs(
    stage: Any,
    authority: ProjectCityLiteAuthority,
) -> tuple[StructuralAabb, ...]:
    """Extract conservative SAR support domains from the selected static scene."""

    from pxr import Sdf, Usd, UsdGeom

    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
        useExtentsHint=True,
    )
    prims = [prim for prim in stage.Traverse() if prim.IsActive()]
    collision_paths = {str(prim.GetPath()) for prim in prims if _collision_enabled(prim)}
    collision_ancestors: set[str] = set()
    for path in collision_paths:
        parent = Sdf.Path(path).GetParentPath()
        while parent and parent != Sdf.Path.absoluteRootPath:
            text = str(parent)
            if text in collision_paths:
                collision_ancestors.add(text)
            parent = parent.GetParentPath()
    selected: dict[
        tuple[tuple[float, float, float], tuple[float, float, float]], StructuralAabb
    ] = {}
    for prim in prims:
        path = str(prim.GetPath())
        if not any(path == root or path.startswith(root + "/") for root in authority.support_roots):
            continue
        category = _structural_category(path)
        if (
            category is None
            or _ground_or_helper(path)
            or not _supported_structural_geometry(prim, UsdGeom)
        ):
            continue
        collision_leaf = path in collision_paths and path not in collision_ancestors
        if not collision_leaf and category == "rubble_edge" and "/CityTaskObstacles/" not in path:
            continue
        aligned = cache.ComputeWorldBound(prim).ComputeAlignedBox()
        if aligned.IsEmpty():
            continue
        lower, upper = aligned.GetMin(), aligned.GetMax()
        minimum = tuple(float(lower[axis]) for axis in range(3))
        maximum = tuple(float(upper[axis]) for axis in range(3))
        if any(not math.isfinite(value) for value in (*minimum, *maximum)):
            raise RuntimeError(f"non-finite structural bounds for {path}")
        if any(minimum[axis] >= maximum[axis] for axis in range(3)):
            continue
        if (
            maximum[0] < authority.flight_minimum[0]
            or minimum[0] > authority.flight_maximum[0]
            or maximum[1] < authority.flight_minimum[1]
            or minimum[1] > authority.flight_maximum[1]
            or maximum[2] < authority.flight_minimum[2] - 2.0
            or minimum[2] > authority.flight_maximum[2] + 2.0
        ):
            continue
        box = StructuralAabb(minimum, maximum, path, category)
        key = (minimum, maximum)
        previous = selected.get(key)
        if previous is None or (box.category, box.source_prim) < (
            previous.category,
            previous.source_prim,
        ):
            selected[key] = box
    boxes = tuple(sorted(selected.values(), key=lambda item: (item.category, item.source_prim)))
    if not boxes:
        raise RuntimeError("project City-Lite scene has no SAR structural support domains")
    return boxes


def spawn_collision_proxies(stage: Any, boxes: Sequence[StructuralAabb]) -> list[str]:
    """Create invisible conservative colliders for diagnostic PhysX raycasts."""

    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    root = "/World/MDQDDiagnosticCollisionProxies"
    UsdGeom.Xform.Define(stage, root)
    paths: list[str] = []
    for index, box in enumerate(boxes):
        path = f"{root}/StructuralAabb_{index:04d}"
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        center = tuple((box.minimum[axis] + box.maximum[axis]) * 0.5 for axis in range(3))
        size = tuple(box.maximum[axis] - box.minimum[axis] for axis in range(3))
        xform = UsdGeom.Xformable(cube.GetPrim())
        xform.AddTranslateOp().Set(Gf.Vec3d(*center))
        xform.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
        cube.GetPrim().CreateAttribute("mdqd:sourcePrim", Sdf.ValueTypeNames.String).Set(
            box.source_prim
        )
        UsdGeom.Imageable(cube.GetPrim()).MakeInvisible()
        paths.append(path)
    return paths


def spawn_search_targets(sim_utils: Any, targets: Sequence[Mapping[str, Any]]) -> list[str]:
    """Spawn evaluator-private targets without importing any route or method state."""

    import isaacsim.core.utils.prims as prim_utils

    prim_utils.create_prim("/World/SearchTargets", "Xform")
    paths: list[str] = []
    seen_ids: set[str] = set()
    for index, target in enumerate(targets):
        target_id = target.get("target_id")
        if not isinstance(target_id, str) or not target_id or target_id in seen_ids:
            raise RuntimeError("native target manifest requires unique non-empty target IDs")
        seen_ids.add(target_id)
        position = _vec3(target.get("position_w_m"), f"targets[{index}].position_w_m")
        radius = float(target.get("radius_m"))
        if not math.isfinite(radius) or radius <= 0.0:
            raise RuntimeError("native target radius must be finite and positive")
        path = f"/World/SearchTargets/Target_{index:03d}"
        cfg = sim_utils.SphereCfg(
            radius=radius,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.95, 0.05, 0.75),
                emissive_color=(0.25, 0.01, 0.15),
                metallic=0.0,
                roughness=0.25,
            ),
            semantic_tags=[("class", "search_target"), ("target_id", target_id)],
        )
        cfg.func(path, cfg, translation=position)
        paths.append(path)
    light = sim_utils.DomeLightCfg(intensity=3500.0, color=(0.78, 0.84, 0.95))
    light.func("/World/MDQDDiagnosticLight", light)
    return paths


def _json_compatible(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    if hasattr(value, "tolist"):
        return _json_compatible(value.tolist())
    return str(value)


def camera_semantic_metadata(camera: Any) -> dict[str, Any]:
    """Return renderer metadata without synthesizing target identities."""

    info = getattr(getattr(camera, "data", None), "info", None)
    if isinstance(info, Mapping):
        metadata = _json_compatible(info.get("semantic_segmentation", {}))
        return dict(metadata) if isinstance(metadata, Mapping) and metadata else {}
    if isinstance(info, (list, tuple)):
        per_camera: list[dict[str, Any]] = []
        for entry in info:
            metadata = _json_compatible(
                entry.get("semantic_segmentation", {}) if isinstance(entry, Mapping) else {}
            )
            per_camera.append(dict(metadata) if isinstance(metadata, Mapping) else {})
        return {"per_camera": per_camera} if any(per_camera) else {}
    return {}


def _semantic_label_tokens(value: Any) -> set[str]:
    tokens: set[str] = set()
    if isinstance(value, str):
        tokens.add(value)
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return tokens
        if decoded != value:
            tokens.update(_semantic_label_tokens(decoded))
        return tokens
    if isinstance(value, Mapping):
        for key, item in value.items():
            tokens.add(str(key))
            tokens.update(_semantic_label_tokens(item))
        return tokens
    if isinstance(value, (list, tuple)):
        for item in value:
            tokens.update(_semantic_label_tokens(item))
    elif value is not None:
        tokens.add(str(value))
    return tokens


def target_semantic_mapping_evidence(
    camera: Any,
    target_ids: Sequence[str],
) -> dict[str, Any]:
    """Audit exact renderer instance labels without inventing missing identities."""

    ordered_targets = tuple(str(target_id) for target_id in target_ids)
    if (
        not ordered_targets
        or len(set(ordered_targets)) != len(ordered_targets)
        or any(not target_id for target_id in ordered_targets)
    ):
        raise ValueError("semantic mapping audit requires unique non-empty target IDs")
    metadata = camera_semantic_metadata(camera)
    target_set = set(ordered_targets)
    ids_by_target: dict[str, set[int]] = {target_id: set() for target_id in ordered_targets}
    search_target_ids: set[int] = set()
    unmapped_search_target_ids: set[int] = set()

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                try:
                    semantic_id = int(key)
                except (TypeError, ValueError):
                    visit(item)
                    continue
                tokens = _semantic_label_tokens(item)
                matched_targets = target_set.intersection(tokens)
                for target_id in matched_targets:
                    ids_by_target[target_id].add(semantic_id)
                if "search_target" in tokens:
                    search_target_ids.add(semantic_id)
                    if len(matched_targets) != 1:
                        unmapped_search_target_ids.add(semantic_id)
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    visit(metadata)
    reverse: dict[int, list[str]] = {}
    for target_id, semantic_ids in ids_by_target.items():
        for semantic_id in semantic_ids:
            reverse.setdefault(semantic_id, []).append(target_id)
    overlapping = {
        str(semantic_id): sorted(targets)
        for semantic_id, targets in reverse.items()
        if len(targets) > 1
    }
    missing = sorted(
        target_id for target_id, semantic_ids in ids_by_target.items() if not semantic_ids
    )
    exact_ids = set(reverse)
    frame_mapping_verified = bool(
        metadata
        and not overlapping
        and not unmapped_search_target_ids
        and exact_ids == search_target_ids
    )
    payload = json.dumps(
        metadata,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return {
        "metadata_sha256": hashlib.sha256(payload).hexdigest(),
        "metadata_present": bool(metadata),
        "metadata_top_level_keys": sorted(metadata),
        "search_target_semantic_ids": sorted(search_target_ids),
        "unmapped_search_target_semantic_ids": sorted(unmapped_search_target_ids),
        "target_semantic_ids": {
            target_id: sorted(ids_by_target[target_id]) for target_id in ordered_targets
        },
        "mapped_target_ids": sorted(
            target_id for target_id, semantic_ids in ids_by_target.items() if semantic_ids
        ),
        "not_present_in_frame_target_ids": missing,
        "missing_target_ids": missing,
        "overlapping_semantic_ids": overlapping,
        "frame_instance_mapping_verified": frame_mapping_verified,
        "complete_manifest_mapping_verified": bool(frame_mapping_verified and not missing),
        # Retained for the existing evidence schema: this means complete manifest
        # coverage, not the validity of the frame-local renderer mapping.
        "exact_instance_mapping_verified": bool(frame_mapping_verified and not missing),
    }


def _normalize_vec3(
    vector: Sequence[float], fallback: tuple[float, float, float]
) -> tuple[float, float, float]:
    norm = math.sqrt(sum(float(component) ** 2 for component in vector))
    if not math.isfinite(norm) or norm < 1.0e-9:
        return fallback
    return tuple(float(component) / norm for component in vector)  # type: ignore[return-value]


def _cross_vec3(left: Sequence[float], right: Sequence[float]) -> tuple[float, float, float]:
    return (
        float(left[1]) * float(right[2]) - float(left[2]) * float(right[1]),
        float(left[2]) * float(right[0]) - float(left[0]) * float(right[2]),
        float(left[0]) * float(right[1]) - float(left[1]) * float(right[0]),
    )


def _matrix_to_quat_wxyz(
    matrix: Sequence[Sequence[float]],
) -> tuple[float, float, float, float]:
    m = [[float(value) for value in row] for row in matrix]
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        values = (
            0.25 * scale,
            (m[2][1] - m[1][2]) / scale,
            (m[0][2] - m[2][0]) / scale,
            (m[1][0] - m[0][1]) / scale,
        )
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        scale = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0
        values = (
            (m[2][1] - m[1][2]) / scale,
            0.25 * scale,
            (m[0][1] + m[1][0]) / scale,
            (m[0][2] + m[2][0]) / scale,
        )
    elif m[1][1] > m[2][2]:
        scale = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0
        values = (
            (m[0][2] - m[2][0]) / scale,
            (m[0][1] + m[1][0]) / scale,
            0.25 * scale,
            (m[1][2] + m[2][1]) / scale,
        )
    else:
        scale = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0
        values = (
            (m[1][0] - m[0][1]) / scale,
            (m[0][2] + m[2][0]) / scale,
            (m[1][2] + m[2][1]) / scale,
            0.25 * scale,
        )
    norm = math.sqrt(sum(value * value for value in values))
    if not math.isfinite(norm) or norm < 1.0e-9:
        raise RuntimeError("camera look-at rotation cannot be normalized")
    return tuple(value / norm for value in values)  # type: ignore[return-value]


def _look_at_quat_wxyz(
    eye: Sequence[float], target: Sequence[float]
) -> tuple[float, float, float, float]:
    forward = _normalize_vec3(
        tuple(float(target[axis]) - float(eye[axis]) for axis in range(3)),
        (0.0, 0.0, -1.0),
    )
    up_reference = (0.0, 0.0, 1.0)
    right = _cross_vec3(forward, up_reference)
    if math.sqrt(sum(component * component for component in right)) < 1.0e-7:
        up_reference = (0.0, 1.0, 0.0)
        right = _cross_vec3(forward, up_reference)
    right = _normalize_vec3(right, (1.0, 0.0, 0.0))
    up = _normalize_vec3(_cross_vec3(right, forward), (0.0, 0.0, 1.0))
    backward = tuple(-component for component in forward)
    return _matrix_to_quat_wxyz(
        (
            (right[0], up[0], backward[0]),
            (right[1], up[1], backward[1]),
            (right[2], up[2], backward[2]),
        )
    )


def author_camera_usd_look_at(
    stage: Any,
    prim_path: str,
    *,
    eye: Sequence[float],
    target: Sequence[float],
) -> None:
    """Author one render-facing USD camera from public look-at points."""

    from pxr import Gf, Sdf, UsdGeom

    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid() or not prim.IsA(UsdGeom.Camera):
        raise RuntimeError(f"camera prim is not a USD Camera: {prim_path}")
    xform = UsdGeom.Xformable(prim)
    ops = xform.GetOrderedXformOps()
    translate = next((op for op in ops if op.GetOpType() == UsdGeom.XformOp.TypeTranslate), None)
    orient = next((op for op in ops if op.GetOpType() == UsdGeom.XformOp.TypeOrient), None)
    if translate is None:
        translate = xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    if orient is None:
        orient = xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    eye_values = _vec3(eye, "camera eye")
    target_values = _vec3(target, "camera target")
    if math.dist(eye_values, target_values) <= 1.0e-9:
        raise RuntimeError("camera look-at points must be distinct")
    if translate.GetAttr().GetTypeName() == Sdf.ValueTypeNames.Float3:
        translate.Set(Gf.Vec3f(*eye_values))
    else:
        translate.Set(Gf.Vec3d(*eye_values))
    w, x, y, z = _look_at_quat_wxyz(eye_values, target_values)
    if orient.GetAttr().GetTypeName() == Sdf.ValueTypeNames.Quatf:
        orient.Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
    else:
        orient.Set(Gf.Quatd(w, Gf.Vec3d(x, y, z)))


def camera_usd_pose_closure_for_view(
    stage: Any,
    prim_path: str,
    *,
    expected_eye: Sequence[float],
    expected_target: Sequence[float],
) -> dict[str, Any]:
    """Close a render-facing USD camera against an explicit public view."""

    from pxr import Gf, Usd, UsdGeom

    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid() or not prim.IsA(UsdGeom.Camera):
        raise RuntimeError(f"camera prim is not a USD Camera: {prim_path}")
    matrix = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim)
    translation = matrix.ExtractTranslation()
    observed_position = tuple(float(translation[axis]) for axis in range(3))
    observed_raw = matrix.TransformDir(Gf.Vec3d(0.0, 0.0, -1.0))
    observed_forward = _normalize_vec3(observed_raw, (0.0, 0.0, 0.0))
    if observed_forward == (0.0, 0.0, 0.0):
        raise RuntimeError("camera USD transform has no finite optical direction")
    eye = _vec3(expected_eye, "expected camera eye")
    target = _vec3(expected_target, "expected camera target")
    direction = tuple(target[axis] - eye[axis] for axis in range(3))
    expected_forward = _normalize_vec3(direction, (0.0, 0.0, 0.0))
    if expected_forward == (0.0, 0.0, 0.0):
        raise RuntimeError("camera closure look-at points must be distinct")
    return {
        "expected_pos_w_m": list(eye),
        "expected_target_w_m": list(target),
        "observed_pos_w_m": list(observed_position),
        "position_error_m": math.dist(eye, observed_position),
        "forward_alignment_cosine": sum(
            expected_forward[axis] * observed_forward[axis] for axis in range(3)
        ),
    }
