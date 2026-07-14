"""Build high-fidelity IsaacLab search-rescue validation scenes.

The scenes are deliberately task-shaped rather than decorative: each exported
USD includes a search region, drone starts, occluders, task obstacles, and a
small JSON manifest that downstream evaluators can reuse.  Formal city exports
hide target/route helper markers by default so sensor policies cannot see the
answer unless an explicit debug flag is used for human inspection.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _bootstrap_paths() -> tuple[Path, Path, Path]:
    script_path = Path(__file__).resolve()
    project_root = script_path.parents[3]
    isaaclab_root = project_root.parent
    source_root = isaaclab_root / "source"
    candidates = [project_root]
    if source_root.is_dir():
        candidates.extend(path for path in source_root.iterdir() if path.is_dir())
    for path in candidates:
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)
    return project_root, isaaclab_root, script_path.parents[1]


PROJECT_ROOT, ISAACLAB_ROOT, EXPERIMENT_ROOT = _bootstrap_paths()


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene",
        choices=[
            "all",
            "urban",
            "warehouse",
            "hospital",
            "building",
            "city",
            "downtown",
            "citytower",
            "brownstone",
            "restaurant",
            "forest",
            "layout",
        ],
        default="all",
    )
    parser.add_argument(
        "--layout-id",
        choices=[f"L{index}" for index in range(10)],
        default="L0",
        help="Deterministic Rivermark layout-family member when --scene layout is selected.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(EXPERIMENT_ROOT / "isaaclab_high_fidelity_scenes"),
        help="Directory for exported USD files, screenshots, and metadata.",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--warmup-frames", type=int, default=45)
    parser.add_argument(
        "--skip-screenshots",
        action="store_true",
        default=True,
        help="Skip IsaacSim RGB capture. This is the safe default because headless capture is driver/runtime-sensitive.",
    )
    parser.add_argument(
        "--capture-screenshots",
        action="store_false",
        dest="skip_screenshots",
        help="Experimental: capture RGB overview images through the built-in perspective camera.",
    )
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--no-headless", action="store_false", dest="headless")
    parser.add_argument("--enable_cameras", action="store_true", default=True)
    parser.add_argument(
        "--show-formal-debug-markers",
        action="store_true",
        default=False,
        help=(
            "Show mission target/route helper markers in exported USD. Off by default so "
            "formal sensor policies cannot visually read evaluator-only targets or routes."
        ),
    )
    parser.add_argument(
        "--render-external-tree-usd",
        action="store_true",
        default=False,
        help="Render referenced MT_PM tree USD assets in the forest scene. Off by default because some plant MaterialX graphs crash IsaacSim RTX capture on this workstation.",
    )
    return parser


args_cli = build_argparser().parse_args()

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": bool(args_cli.headless)})


import numpy as np
import omni.replicator.core as rep
import omni.usd
from PIL import Image, ImageStat
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade


def _first_existing_path(*candidates: Path) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


ASSET_ROOT = _first_existing_path(
    ISAACLAB_ROOT / "official_isaacsim_assets_5_1" / "extracted" / "Assets" / "Isaac" / "5.1" / "Isaac",
    Path("E:/md_qd_swarm_assets/official_isaacsim_assets_5_1/extracted/Assets/Isaac/5.1/Isaac"),
)
ENV_ROOT = ASSET_ROOT / "Environments"
PROP_ROOT = ASSET_ROOT / "Props"
OFFICE_PROP_ROOT = ENV_ROOT / "Office" / "Props"
RIVERMARK_ROOT = ENV_ROOT / "Outdoor" / "Rivermark"
PROJECT_ASSET_ROOT = PROJECT_ROOT / "assets"
CF2X_USD = PROJECT_ASSET_ROOT / "new" / "cf2x.usd"
AECO_ROOT = ISAACLAB_ROOT / "official_omniverse_aeco_assets" / "extracted"
AECO_CITYTOWER_WORLD = (
    AECO_ROOT
    / "AECO_CityTowerDemoPack_NVD_10011"
    / "Demos"
    / "AEC"
    / "TowerDemo"
    / "CityTowerDemopack"
    / "World_CityTowerDemopack.usd"
)
AECO_BROWNSTONE_WORLD = (
    AECO_ROOT
    / "AECDemo_NVD_10012_ArchitecturalBrownstone"
    / "Demos"
    / "AEC"
    / "BrownstoneDemo"
    / "World_BrownstoneDemopack_Lite(11Gb).usd"
)
AECO_RESTAURANT_WORLD = (
    AECO_ROOT
    / "AECO_RestaurantDemoPack_NVD_10012"
    / "Demos"
    / "AEC"
    / "TowerDemo"
    / "RestaurantDemopack"
    / "World_RestaurantDemopack.usd"
)

TREE_ORIENTATION_WXYZ = (0.7071, 0.7071, 0.0, 0.0)
TREE_ASSETS = [
    (PROJECT_ASSET_ROOT / "MT_PM_Pinus_thunbergii_01_02_" / "MT_PM_Pinus_thunbergii_01_02_.usd", (0.18, 0.18, 0.18)),
    (PROJECT_ASSET_ROOT / "MT_PM_Pinus_thunbergii_01_07_" / "MT_PM_Pinus_thunbergii_01_07_.usd", (0.16, 0.16, 0.16)),
    (PROJECT_ASSET_ROOT / "MT_PM_Quercus_suber_01_06_" / "MT_PM_Quercus_suber_01_06_.usd", (0.045, 0.045, 0.045)),
    (PROJECT_ASSET_ROOT / "MT_PM_V31_Cerasus_01_03_" / "MT_PM_V31_Cerasus_01_03_.usd", (0.105, 0.105, 0.105)),
    (PROJECT_ASSET_ROOT / "MT_PM_V31_Yulania_denudata_01_01_" / "MT_PM_V31_Yulania_denudata_01_01_.usd", (0.13, 0.13, 0.13)),
    (PROJECT_ASSET_ROOT / "MT_PM_V40_Cotinus_coggygria_01_04_" / "MT_PM_V40_Cotinus_coggygria_01_04_.usd", (0.21, 0.21, 0.21)),
]


@dataclass(frozen=True)
class CameraSpec:
    eye: tuple[float, float, float]
    target: tuple[float, float, float]
    focal_length: float = 12.0


@dataclass(frozen=True)
class SceneSpec:
    key: str
    title: str
    description: str
    camera: CameraSpec


SCENES: dict[str, SceneSpec] = {
    "urban": SceneSpec(
        key="urban",
        title="hi_fi_search_rescue_urban_collapse",
        description="Outdoor collapsed urban-block search with buildings, trees, concrete occluders, victims, and multi-UAV routes.",
        camera=CameraSpec(eye=(62.0, -74.0, 52.0), target=(0.0, 0.0, 2.0), focal_length=10.0),
    ),
    "warehouse": SceneSpec(
        key="warehouse",
        title="hi_fi_search_rescue_warehouse_occlusion",
        description="Warehouse aisle search with shelves, pallets, crates, forklift obstacles, victims, and constrained UAV starts.",
        camera=CameraSpec(eye=(28.0, -34.0, 22.0), target=(0.0, 0.5, 2.8), focal_length=10.0),
    ),
    "hospital": SceneSpec(
        key="hospital",
        title="hi_fi_search_rescue_hospital_triage",
        description="Hospital/triage interior search with beds, gurneys, wheelchair, medical bags, victims, and close-quarters waypoints.",
        camera=CameraSpec(eye=(28.0, -34.0, 24.0), target=(0.0, 0.0, 1.6), focal_length=9.0),
    ),
    "building": SceneSpec(
        key="building",
        title="hi_fi_search_rescue_large_office_building",
        description="Large enterable office-building search scene using NVIDIA Isaac Sim office.usd, with indoor UAV starts, corridor waypoints, victims, and entry/exit beacons.",
        camera=CameraSpec(eye=(16.0, -21.0, 7.5), target=(0.0, 0.0, 1.8), focal_length=12.0),
    ),
    "city": SceneSpec(
        key="city",
        title="hi_fi_search_rescue_rivermark_city",
        description="Large outdoor city-block search scene using NVIDIA Isaac Sim Rivermark city USD, with UAV street canyons, hidden multi-height targets, and formal-hidden debug route markers.",
        camera=CameraSpec(eye=(60.0, -78.0, 42.0), target=(0.0, -1.0, 7.0), focal_length=12.0),
    ),
    "layout": SceneSpec(
        key="layout",
        title="hi_fi_search_rescue_rivermark_layout",
        description="Deterministic Rivermark layout-family member composed from the same official building assets and collision proxies.",
        camera=CameraSpec(eye=(68.0, -82.0, 58.0), target=(0.0, 0.0, 8.0), focal_length=13.0),
    ),
    "downtown": SceneSpec(
        key="downtown",
        title="hi_fi_search_rescue_downtown_highrise",
        description="Composed downtown high-rise SAR scene using NVIDIA Isaac Sim office and Rivermark assets, with roads, vehicles, tall towers, and a multi-floor enterable building search task.",
        camera=CameraSpec(eye=(74.0, -94.0, 48.0), target=(1.0, -3.0, 8.0), focal_length=11.0),
    ),
    "citytower": SceneSpec(
        key="citytower",
        title="hi_fi_search_rescue_official_citytower",
        description="NVIDIA Omniverse AECO City Tower official USD scene with a low-altitude street-canyon to tower-entry search-rescue task.",
        camera=CameraSpec(eye=(142.0, -166.0, 104.0), target=(18.0, 118.0, 14.0), focal_length=18.0),
    ),
    "brownstone": SceneSpec(
        key="brownstone",
        title="hi_fi_search_rescue_official_brownstone",
        description="NVIDIA Omniverse Architectural Brownstone official USD scene with an indoor multi-floor building search-rescue task.",
        camera=CameraSpec(eye=(-72.0, -30.0, 18.5), target=(-52.5, -10.0, 4.2), focal_length=18.0),
    ),
    "restaurant": SceneSpec(
        key="restaurant",
        title="hi_fi_search_rescue_official_restaurant",
        description="NVIDIA Omniverse Restaurant official USD scene with a close-quarters interior search-rescue task.",
        camera=CameraSpec(eye=(42.0, -18.0, 18.0), target=(14.0, 8.0, 2.4), focal_length=20.0),
    ),
    "forest": SceneSpec(
        key="forest",
        title="hi_fi_search_rescue_mountain_forest",
        description="Large mountain-forest search scene using NVIDIA Isaac Sim rough terrain plus local tree USD assets, with canopy occlusion, ridge search corridors, targets, and low-altitude UAV routes.",
        camera=CameraSpec(eye=(86.0, -94.0, 52.0), target=(1.5, -1.0, 8.0), focal_length=13.0),
    ),
}


def _assert_asset(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing asset: {path}")
    return path


def _debug(output_dir: Path, message: str, **payload: Any) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "_scene_builder_debug.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"message": message, **payload}, ensure_ascii=False) + "\n")


def _new_stage() -> Any:
    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage, "/World")
    return stage


def _safe_material_name(path: str, color: tuple[float, float, float], opacity: float) -> str:
    stem = path.strip("/").replace("/", "_").replace(".", "_").replace("-", "_")
    rgb = "_".join(str(int(max(0.0, min(1.0, float(c))) * 255.0)) for c in color)
    alpha = int(max(0.0, min(1.0, float(opacity))) * 255.0)
    return f"{stem}_{rgb}_{alpha}"[:220]


def _set_transform(
    prim: Any,
    *,
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    orientation: tuple[float, float, float, float] | None = None,
    scale: tuple[float, float, float] | None = None,
) -> None:
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    translation_values = tuple(float(v) for v in translation)
    if any(abs(v) > 1.0e-9 for v in translation_values):
        xform.AddTranslateOp().Set(Gf.Vec3d(*translation_values))
    if orientation is not None:
        w, x, y, z = [float(v) for v in orientation]
        xform.AddOrientOp().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
    if scale is not None:
        scale_values = tuple(float(v) for v in scale)
        if any(abs(v - 1.0) > 1.0e-9 for v in scale_values):
            xform.AddScaleOp().Set(Gf.Vec3f(*scale_values))


def _spawn_usd(
    prim_path: str,
    usd_path: Path,
    *,
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    orientation: tuple[float, float, float, float] | None = None,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> str:
    stage = omni.usd.get_context().get_stage()
    prim = UsdGeom.Xform.Define(stage, prim_path).GetPrim()
    prim.GetReferences().AddReference(_assert_asset(usd_path).resolve().as_posix())
    has_translation = any(abs(float(v)) > 1.0e-9 for v in translation)
    has_scale = scale is not None and any(abs(float(v) - 1.0) > 1.0e-9 for v in scale)
    if has_translation or orientation is not None or has_scale:
        _set_transform(prim, translation=translation, orientation=orientation, scale=scale)
    return prim_path


def _yaw_quat_wxyz(degrees: float) -> tuple[float, float, float, float]:
    radians = math.radians(float(degrees)) * 0.5
    return (math.cos(radians), 0.0, 0.0, math.sin(radians))


def _spawn_sphere(
    path: str,
    xyz: tuple[float, float, float],
    radius: float,
    color: tuple[float, float, float],
    *,
    opacity: float = 1.0,
    collision: bool = False,
) -> None:
    stage = omni.usd.get_context().get_stage()
    sphere = UsdGeom.Sphere.Define(stage, path)
    sphere.CreateRadiusAttr(float(radius))
    sphere.CreateDisplayColorAttr([Gf.Vec3f(*[float(c) for c in color])])
    _set_transform(sphere.GetPrim(), translation=xyz)
    mat = _make_material(stage, _safe_material_name(path, color, opacity), color, opacity)
    UsdShade.MaterialBindingAPI(sphere.GetPrim()).Bind(mat)
    if collision:
        UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())


def _spawn_cylinder(
    path: str,
    xyz: tuple[float, float, float],
    *,
    radius: float,
    height: float,
    color: tuple[float, float, float],
    opacity: float = 1.0,
    orientation: tuple[float, float, float, float] | None = None,
    collision: bool = False,
) -> None:
    stage = omni.usd.get_context().get_stage()
    cyl = UsdGeom.Cylinder.Define(stage, path)
    cyl.CreateRadiusAttr(float(radius))
    cyl.CreateHeightAttr(float(height))
    cyl.CreateDisplayColorAttr([Gf.Vec3f(*[float(c) for c in color])])
    _set_transform(cyl.GetPrim(), translation=xyz, orientation=orientation)
    mat = _make_material(stage, _safe_material_name(path, color, opacity), color, opacity)
    UsdShade.MaterialBindingAPI(cyl.GetPrim()).Bind(mat)
    if collision:
        UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())


def _spawn_cuboid(
    path: str,
    xyz: tuple[float, float, float],
    size: tuple[float, float, float],
    color: tuple[float, float, float],
    opacity: float = 1.0,
    collision: bool = True,
) -> None:
    stage = omni.usd.get_context().get_stage()
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.CreateDisplayColorAttr([Gf.Vec3f(*[float(c) for c in color])])
    _set_transform(
        cube.GetPrim(),
        translation=xyz,
        scale=(float(size[0]) * 0.5, float(size[1]) * 0.5, float(size[2]) * 0.5),
    )
    mat = _make_material(stage, _safe_material_name(path, color, opacity), color, opacity)
    UsdShade.MaterialBindingAPI(cube.GetPrim()).Bind(mat)
    if collision:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def _set_display_color_recursive(prim_path: str, color: tuple[float, float, float]) -> None:
    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath(prim_path)
    if not root or not root.IsValid():
        return
    for prim in Usd.PrimRange(root):
        if prim.IsA(UsdGeom.Gprim):
            geom = UsdGeom.Gprim(prim)
            if not geom.GetDisplayColorAttr():
                geom.CreateDisplayColorAttr()
            geom.GetDisplayColorAttr().Set([Gf.Vec3f(*[float(c) for c in color])])


def _set_drone_color(prim_path: str, color: tuple[float, float, float]) -> None:
    _set_display_color_recursive(prim_path, color)


def _set_visibility(prim_path: str, *, visible: bool) -> bool:
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        return False
    imageable = UsdGeom.Imageable(prim)
    imageable.CreateVisibilityAttr().Set(UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible)
    return True


def _hide_formal_debug_prims(prim_paths: list[str]) -> list[str]:
    """Hide human/evaluator helper markers from formal policy sensors by default."""

    if args_cli.show_formal_debug_markers:
        return []
    hidden: list[str] = []
    for path in dict.fromkeys(prim_paths):
        if _set_visibility(path, visible=False):
            hidden.append(path)
    return hidden


def _make_material(stage: Any, name: str, color: tuple[float, float, float], opacity: float = 1.0) -> UsdShade.Material:
    mat_path = f"/World/Materials/{name}"
    mat_prim = stage.DefinePrim(mat_path, "Material")
    mat = UsdShade.Material(mat_prim)
    shader_prim = stage.DefinePrim(f"{mat_path}/Shader", "Shader")
    shader = UsdShade.Shader(shader_prim)
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(c) for c in color]))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.82)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def _bind_material_recursive(prim_path: str, material: UsdShade.Material) -> None:
    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath(prim_path)
    if not root or not root.IsValid():
        return
    for prim in Usd.PrimRange(root):
        if prim.IsA(UsdGeom.Gprim):
            UsdShade.MaterialBindingAPI(prim).Bind(material)


def _add_ground(stage: Any, center: tuple[float, float], size: tuple[float, float], color=(0.50, 0.54, 0.50)) -> None:
    _spawn_cuboid("/World/Ground", (center[0], center[1], -0.035), (size[0], size[1], 0.07), color)


def _add_grounded_city_foundation(stage: Any, *, center: tuple[float, float] = (0.0, 0.0)) -> dict[str, Any]:
    """Add a visually and physically grounded city base under the composed scene."""

    cx, cy = center
    surrounding_size = (520.0, 440.0)
    top_size = (360.0, 300.0)
    core_size = (252.0, 212.0)
    physical_ground_prims = [
        "/World/Terrain/DowntownSurroundingTerrain",
        "/World/Terrain/DowntownBasementSlab",
        "/World/Terrain/DowntownEarthTop",
        "/World/Terrain/DowntownUsableCore",
        "/World/Terrain/DowntownOuterApron",
    ]
    _spawn_cuboid(
        "/World/Terrain/DowntownSurroundingTerrain",
        (cx, cy, -0.085),
        (surrounding_size[0], surrounding_size[1], 0.06),
        (0.115, 0.130, 0.118),
        opacity=1.0,
    )
    _spawn_cuboid("/World/Terrain/DowntownBasementSlab", (cx, cy, -0.32), (top_size[0], top_size[1], 0.58), (0.10, 0.12, 0.11), opacity=1.0)
    _spawn_cuboid("/World/Terrain/DowntownEarthTop", (cx, cy, -0.01), (top_size[0], top_size[1], 0.10), (0.17, 0.19, 0.17), opacity=1.0)
    _spawn_cuboid("/World/Terrain/DowntownOuterApron", (cx, cy, 0.018), (top_size[0] - 12.0, top_size[1] - 12.0, 0.055), (0.20, 0.22, 0.20), opacity=1.0)
    _spawn_cuboid("/World/Terrain/DowntownUsableCore", (cx, cy, 0.035), (core_size[0], core_size[1], 0.08), (0.23, 0.26, 0.24), opacity=1.0)

    # The skirt gives the overview render a visible terrain edge instead of an
    # infinite simulator-gray background that makes buildings appear detached.
    half_x, half_y = top_size[0] * 0.5, top_size[1] * 0.5
    _spawn_cuboid("/World/Terrain/DowntownEdgeSkirtNorth", (cx, cy + half_y, -0.54), (top_size[0], 0.72, 1.10), (0.055, 0.065, 0.060), opacity=1.0)
    _spawn_cuboid("/World/Terrain/DowntownEdgeSkirtSouth", (cx, cy - half_y, -0.54), (top_size[0], 0.72, 1.10), (0.055, 0.065, 0.060), opacity=1.0)
    _spawn_cuboid("/World/Terrain/DowntownEdgeSkirtEast", (cx + half_x, cy, -0.54), (0.72, top_size[1], 1.10), (0.055, 0.065, 0.060), opacity=1.0)
    _spawn_cuboid("/World/Terrain/DowntownEdgeSkirtWest", (cx - half_x, cy, -0.54), (0.72, top_size[1], 1.10), (0.055, 0.065, 0.060), opacity=1.0)

    for i, x in enumerate(np.linspace(cx - 120.0, cx + 120.0, 13)):
        _spawn_cuboid(f"/World/Terrain/DowntownGroundGrid/x_{i:02d}", (float(x), cy, 0.095), (0.10, 210.0, 0.025), (0.38, 0.42, 0.38), opacity=0.24)
    for i, y in enumerate(np.linspace(cy - 100.0, cy + 100.0, 11)):
        _spawn_cuboid(f"/World/Terrain/DowntownGroundGrid/y_{i:02d}", (cx, float(y), 0.10), (250.0, 0.10, 0.025), (0.38, 0.42, 0.38), opacity=0.24)
    return {
        "terrain_surface_z_m": 0.08,
        "street_surface_z_m": 0.12,
        "foundation_half_extent_x_m": half_x,
        "foundation_half_extent_y_m": half_y,
        "surrounding_terrain_half_extent_x_m": surrounding_size[0] * 0.5,
        "surrounding_terrain_half_extent_y_m": surrounding_size[1] * 0.5,
        "physical_ground_prims": physical_ground_prims,
        "collision_prim_estimate": 5 + 4 + 24,
        "grounding_version": "continuous_city_base_v3",
    }


def _add_lights(stage: Any) -> None:
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
    dome.CreateIntensityAttr(500.0)
    key = UsdLux.SphereLight.Define(stage, "/World/Lights/Key")
    key.CreateRadiusAttr(4.0)
    key.CreateIntensityAttr(16000.0)
    xform = UsdGeom.Xformable(key.GetPrim())
    xform.AddTranslateOp().Set(Gf.Vec3d(0.0, -15.0, 18.0))
    fill = UsdLux.SphereLight.Define(stage, "/World/Lights/Fill")
    fill.CreateRadiusAttr(5.0)
    fill.CreateIntensityAttr(5500.0)
    UsdGeom.Xformable(fill.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(-18.0, 18.0, 14.0))


def _add_official_scene_rescue_lights(stage: Any, *, center: tuple[float, float, float] = (0.0, -8.0, 6.0)) -> None:
    """Brighter inspection lighting for downloaded AECO scenes that ship dark."""

    cx, cy, cz = center
    distant = UsdLux.DistantLight.Define(stage, "/World/Lights/RescueSun")
    distant.CreateIntensityAttr(2800.0)
    distant.CreateAngleAttr(0.45)
    xform = UsdGeom.Xformable(distant.GetPrim())
    xform.AddRotateXYZOp().Set(Gf.Vec3f(-46.0, 0.0, -35.0))

    overhead = UsdLux.SphereLight.Define(stage, "/World/Lights/RescueOverhead")
    overhead.CreateRadiusAttr(7.0)
    overhead.CreateIntensityAttr(36000.0)
    UsdGeom.Xformable(overhead.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(float(cx), float(cy), float(cz + 18.0)))

    entry = UsdLux.SphereLight.Define(stage, "/World/Lights/RescueEntryLamp")
    entry.CreateRadiusAttr(3.0)
    entry.CreateIntensityAttr(18000.0)
    UsdGeom.Xformable(entry.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(float(cx - 8.0), float(cy - 9.0), float(cz + 4.0)))


def _spawn_waypoints(points: list[tuple[float, float, float]], *, prefix: str = "/World/Mission/Waypoints") -> list[str]:
    prim_paths: list[str] = []
    for i, point in enumerate(points):
        wp_path = f"{prefix}/wp_{i:02d}"
        beacon_path = f"{prefix}/wp_beacon_{i:02d}"
        _spawn_sphere(wp_path, point, 0.18, (1.0, 0.58, 0.05))
        _spawn_sphere(beacon_path, (point[0], point[1], max(point[2], 7.0)), 0.22, (1.0, 0.58, 0.05))
        prim_paths.extend([wp_path, beacon_path])
    return prim_paths


def _quat_from_z_to_vector(vector: np.ndarray) -> tuple[float, float, float, float]:
    direction = _normalize(vector.astype(float), (0.0, 0.0, 1.0))
    z_axis = np.asarray((0.0, 0.0, 1.0), dtype=float)
    dot = float(np.clip(np.dot(z_axis, direction), -1.0, 1.0))
    if dot > 0.999999:
        return (1.0, 0.0, 0.0, 0.0)
    if dot < -0.999999:
        return (0.0, 1.0, 0.0, 0.0)
    axis = _normalize(np.cross(z_axis, direction), (1.0, 0.0, 0.0))
    angle = math.acos(dot)
    half = angle * 0.5
    sin_half = math.sin(half)
    return (math.cos(half), float(axis[0] * sin_half), float(axis[1] * sin_half), float(axis[2] * sin_half))


def _spawn_route_tubes(points: list[tuple[float, float, float]], *, prefix: str = "/World/Mission/RouteTubes") -> list[str]:
    prim_paths: list[str] = []
    if len(points) < 2:
        return prim_paths
    lifted = [np.asarray((float(x), float(y), max(float(z), 7.0)), dtype=float) for x, y, z in points]
    for i, (start, end) in enumerate(zip(lifted[:-1], lifted[1:])):
        delta = end - start
        length = float(np.linalg.norm(delta))
        if length < 1.0e-6:
            continue
        center = (start + end) * 0.5
        segment_path = f"{prefix}/segment_{i:02d}"
        _spawn_cylinder(
            segment_path,
            (float(center[0]), float(center[1]), float(center[2])),
            radius=0.055,
            height=length,
            color=(1.0, 0.52, 0.0),
            opacity=0.52,
            orientation=_quat_from_z_to_vector(delta),
        )
        prim_paths.append(segment_path)
    return prim_paths


def _spawn_route_curve(points: list[tuple[float, float, float]], *, path: str = "/World/Mission/RouteCurve") -> list[str]:
    if len(points) < 2:
        return []
    stage = omni.usd.get_context().get_stage()
    curve = UsdGeom.BasisCurves.Define(stage, path)
    curve.CreateTypeAttr("linear")
    curve.CreateCurveVertexCountsAttr([len(points)])
    lifted = [(float(x), float(y), max(float(z), 7.0)) for x, y, z in points]
    curve.CreatePointsAttr([Gf.Vec3f(x, y, z) for x, y, z in lifted])
    curve.CreateWidthsAttr([0.10])
    curve.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.55, 0.02)])
    mat = _make_material(stage, _safe_material_name(path, (1.0, 0.55, 0.02), 1.0), (1.0, 0.55, 0.02), 1.0)
    UsdShade.MaterialBindingAPI(curve.GetPrim()).Bind(mat)
    return [path]


def _spawn_targets(
    points: list[tuple[float, float, float]],
    *,
    prefix: str = "/World/Mission/Targets",
    ground_zs: list[float] | None = None,
) -> list[str]:
    prim_paths: list[str] = []
    for i, point in enumerate(points):
        if ground_zs is None:
            zone_path = f"{prefix}/victim_zone_{i:02d}"
            pole_path = f"{prefix}/victim_pole_{i:02d}"
            beacon_path = f"{prefix}/victim_beacon_{i:02d}"
            _spawn_cylinder(zone_path, (point[0], point[1], 0.05), radius=0.45, height=0.08, color=(0.95, 0.12, 0.08), opacity=0.50)
            _spawn_cylinder(pole_path, (point[0], point[1], 2.1), radius=0.045, height=4.0, color=(0.95, 0.05, 0.03), opacity=0.55)
            _spawn_sphere(beacon_path, (point[0], point[1], max(point[2], 4.3)), 0.28, (1.0, 0.05, 0.02))
            prim_paths.extend([zone_path, pole_path, beacon_path])
            continue
        ground_z = float(ground_zs[i])
        target_z = float(point[2])
        pole_height = max(0.25, target_z - ground_z)
        zone_path = f"{prefix}/victim_zone_{i:02d}"
        pole_path = f"{prefix}/victim_pole_{i:02d}"
        beacon_path = f"{prefix}/victim_beacon_{i:02d}"
        _spawn_cylinder(zone_path, (point[0], point[1], ground_z + 0.05), radius=0.45, height=0.08, color=(0.95, 0.12, 0.08), opacity=0.50)
        _spawn_cylinder(pole_path, (point[0], point[1], ground_z + pole_height * 0.5), radius=0.045, height=pole_height, color=(0.95, 0.05, 0.03), opacity=0.55)
        _spawn_sphere(beacon_path, (point[0], point[1], target_z), 0.28, (1.0, 0.05, 0.02))
        prim_paths.extend([zone_path, pole_path, beacon_path])
    return prim_paths


def _spawn_search_region(path: str, center: tuple[float, float, float], size: tuple[float, float, float]) -> None:
    _spawn_cuboid(path, center, size, (0.08, 0.52, 0.95), opacity=0.17)
    cx, cy, _cz = center
    sx, sy, _sz = size
    z = 0.11
    thickness = 0.08
    _spawn_cuboid(f"{path}_edge_north", (cx, cy + sy * 0.5, z), (sx, thickness, 0.10), (0.04, 0.42, 0.98), opacity=0.82)
    _spawn_cuboid(f"{path}_edge_south", (cx, cy - sy * 0.5, z), (sx, thickness, 0.10), (0.04, 0.42, 0.98), opacity=0.82)
    _spawn_cuboid(f"{path}_edge_east", (cx + sx * 0.5, cy, z), (thickness, sy, 0.10), (0.04, 0.42, 0.98), opacity=0.82)
    _spawn_cuboid(f"{path}_edge_west", (cx - sx * 0.5, cy, z), (thickness, sy, 0.10), (0.04, 0.42, 0.98), opacity=0.82)


def _spawn_search_region_outline(path: str, center: tuple[float, float, float], size: tuple[float, float, float]) -> None:
    cx, cy, cz = center
    sx, sy, sz = size
    thickness = 0.18
    color = (0.04, 0.42, 0.98)
    _spawn_cuboid(f"{path}_edge_north", (cx, cy + sy * 0.5, cz), (sx, thickness, sz), color, opacity=0.90)
    _spawn_cuboid(f"{path}_edge_south", (cx, cy - sy * 0.5, cz), (sx, thickness, sz), color, opacity=0.90)
    _spawn_cuboid(f"{path}_edge_east", (cx + sx * 0.5, cy, cz), (thickness, sy, sz), color, opacity=0.90)
    _spawn_cuboid(f"{path}_edge_west", (cx - sx * 0.5, cy, cz), (thickness, sy, sz), color, opacity=0.90)
    for i, (x, y) in enumerate([(cx - sx * 0.5, cy - sy * 0.5), (cx + sx * 0.5, cy - sy * 0.5), (cx - sx * 0.5, cy + sy * 0.5), (cx + sx * 0.5, cy + sy * 0.5)]):
        _spawn_cylinder(f"{path}_corner_{i:02d}", (x, y, cz + 2.5), radius=0.18, height=5.0, color=color, opacity=0.86)
        _spawn_sphere(f"{path}_corner_top_{i:02d}", (x, y, cz + 5.15), 0.55, color)


def _spawn_drones(points: list[tuple[float, float, float]], *, scale=(4.0, 4.0, 4.0)) -> list[str]:
    drone_paths = []
    colors = [(0.05, 0.35, 1.0), (0.0, 0.72, 0.35), (1.0, 0.64, 0.0), (0.80, 0.26, 1.0)]
    for i, point in enumerate(points):
        prim_path = f"/World/Drones/cf2x_{i:02d}"
        _spawn_usd(prim_path, CF2X_USD, translation=point, scale=scale)
        _set_drone_color(prim_path, colors[i % len(colors)])
        _spawn_cylinder(f"/World/Mission/StartPads/pad_{i:02d}", (point[0], point[1], 0.03), radius=0.62, height=0.06, color=colors[i % len(colors)], opacity=0.55)
        drone_paths.append(prim_path)
    return drone_paths


def _spawn_tree_line(points: list[tuple[float, float, float]]) -> list[str]:
    paths = []
    for i, point in enumerate(points):
        trunk_path = f"/World/Vegetation/tree_{i:02d}_trunk"
        canopy_path = f"/World/Vegetation/tree_{i:02d}_canopy"
        height = 2.4 + 0.35 * (i % 3)
        _spawn_cylinder(
            trunk_path,
            (point[0], point[1], height * 0.45),
            radius=0.16,
            height=height,
            color=(0.35, 0.20, 0.10),
        )
        _spawn_sphere(
            canopy_path,
            (point[0], point[1], height + 0.45),
            0.95 + 0.10 * (i % 2),
            (0.12, 0.38, 0.16),
        )
        paths.append(f"/World/Vegetation/tree_{i:02d}")
    return paths


def _office_prop(name: str) -> Path:
    return OFFICE_PROP_ROOT / name


def _rivermark_asset(*parts: str) -> Path:
    return RIVERMARK_ROOT / "dsready_content" / Path(*parts)


def _spawn_usd_optional(
    prim_path: str,
    usd_path: Path,
    *,
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    orientation: tuple[float, float, float, float] | None = None,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> str | None:
    if not usd_path.exists():
        return None
    return _spawn_usd(prim_path, usd_path, translation=translation, orientation=orientation, scale=scale)


def _add_usd_sublayer(usd_path: Path) -> None:
    stage = omni.usd.get_context().get_stage()
    layer_path = _assert_asset(usd_path).resolve().as_posix()
    root_layer = stage.GetRootLayer()
    if layer_path not in root_layer.subLayerPaths:
        root_layer.subLayerPaths.append(layer_path)


def _spawn_official_downloaded_scene(
    prim_path: str,
    usd_path: Path,
    *,
    scale_to_meters: float = 0.01,
) -> str:
    """Reference centimeter-authored AECO demo scenes into a meter-authored stage."""
    _assert_asset(usd_path)
    stage = omni.usd.get_context().get_stage()
    parent = UsdGeom.Xform.Define(stage, prim_path)
    _set_transform(
        parent.GetPrim(),
        translation=(0.0, 0.0, 0.0),
        scale=(float(scale_to_meters), float(scale_to_meters), float(scale_to_meters)),
    )
    referenced_path = f"{prim_path}/ReferencedWorld"
    referenced = stage.DefinePrim(referenced_path, "Xform")
    referenced.GetReferences().AddReference(str(usd_path))
    return referenced_path


def _spawn_vehicle_proxy(
    path: str,
    x: float,
    y: float,
    yaw: float,
    *,
    color: tuple[float, float, float],
    scale: float = 1.0,
) -> None:
    body = UsdGeom.Xform.Define(omni.usd.get_context().get_stage(), path).GetPrim()
    _set_transform(body, translation=(float(x), float(y), 0.0), orientation=_yaw_quat_wxyz(yaw), scale=(1.0, 1.0, 1.0))
    _spawn_cuboid(f"{path}/body", (0.0, 0.0, 0.62 * scale), (4.8 * scale, 2.05 * scale, 0.92 * scale), color, opacity=0.96)
    _spawn_cuboid(f"{path}/cabin", (-0.35 * scale, 0.0, 1.22 * scale), (2.15 * scale, 1.78 * scale, 0.75 * scale), (0.08, 0.11, 0.14), opacity=0.86)
    _spawn_cuboid(f"{path}/windshield", (-1.45 * scale, 0.0, 1.43 * scale), (0.08 * scale, 1.60 * scale, 0.45 * scale), (0.45, 0.68, 0.78), opacity=0.54)
    for i, (wx, wy) in enumerate([(-1.65, -1.10), (1.65, -1.10), (-1.65, 1.10), (1.65, 1.10)]):
        _spawn_cylinder(
            f"{path}/wheel_{i:02d}",
            (wx * scale, wy * scale, 0.38 * scale),
            radius=0.28 * scale,
            height=0.20 * scale,
            color=(0.015, 0.015, 0.018),
            opacity=1.0,
            orientation=_quat_from_z_to_vector(np.asarray((0.0, 1.0, 0.0), dtype=float)),
        )


def _spawn_urban_scene(stage: Any) -> dict[str, Any]:
    _add_ground(stage, center=(0.0, 0.0), size=(74.0, 58.0), color=(0.46, 0.48, 0.45))
    concrete_1 = ENV_ROOT / "Outdoor" / "Rivermark" / "dsready_content" / "nv_content" / "common_assets" / "props_general" / "concrete_block_01" / "concrete_block_01.usd"
    concrete_2 = ENV_ROOT / "Outdoor" / "Rivermark" / "dsready_content" / "nv_content" / "common_assets" / "props_general" / "concrete_block_02" / "concrete_block_02.usd"
    bldg_root = ENV_ROOT / "Outdoor" / "Rivermark" / "dsready_content" / "nv_content"
    buildings = [
        (bldg_root / "common_assets" / "props_structures" / "rivermark_plaza_bldg_01" / "rivermark_plaza_bldg_01.usd", (-20.0, 8.0, 0.0), (0.34, 0.34, 0.34)),
        (bldg_root / "common_assets" / "props_structures" / "rivermark_plaza_bldg_02" / "rivermark_plaza_bldg_02.usd", (16.0, 7.0, 0.0), (0.34, 0.34, 0.34)),
        (bldg_root / "usa" / "country_assets" / "props_structures" / "kasa_house_01" / "kasa_house_01.usd", (-17.0, -15.5, 0.0), (0.44, 0.44, 0.44)),
        (bldg_root / "usa" / "country_assets" / "props_structures" / "wyatt_house" / "wyatt_house.usd", (18.5, -14.5, 0.0), (0.42, 0.42, 0.42)),
    ]
    for i, (usd_path, pos, scale) in enumerate(buildings):
        if usd_path.exists():
            _spawn_usd(f"/World/Buildings/building_{i:02d}", usd_path, translation=pos, scale=scale)
    for i, pos in enumerate([(-6.0, -3.0, 0.0), (-1.5, -1.2, 0.0), (3.8, -2.6, 0.0), (7.2, 1.6, 0.0), (-9.0, 2.2, 0.0)]):
        usd_path = concrete_1 if i % 2 == 0 else concrete_2
        if usd_path.exists():
            _spawn_usd(f"/World/Rubble/concrete_{i:02d}", usd_path, translation=pos, scale=(1.1, 1.1, 1.1))
    _spawn_tree_line([
        (-28.0, -22.0, 0.0), (-22.0, -25.0, 0.0), (-12.0, -25.5, 0.0), (0.0, -26.0, 0.0),
        (13.0, -25.0, 0.0), (27.0, -21.5, 0.0), (-30.0, 20.0, 0.0), (29.0, 19.0, 0.0),
    ])
    drone_starts = [(-27.0, -20.0, 3.2), (-25.0, -16.5, 3.5), (-22.0, -21.5, 3.0), (-20.0, -17.5, 3.4)]
    targets = [(-3.6, -5.4, 0.55), (9.0, 5.7, 0.55), (-14.5, 6.4, 0.55)]
    waypoints = [(-22.0, -16.0, 3.5), (-15.5, -10.0, 4.2), (-8.0, -4.5, 4.0), (-1.0, 0.8, 3.4), (6.5, 4.2, 3.2), (14.0, 2.5, 3.6)]
    _spawn_search_region("/World/Mission/SearchRegion", (-1.0, -0.8, 1.3), (38.0, 24.0, 2.6))
    _spawn_drones(drone_starts, scale=(5.0, 5.0, 5.0))
    _spawn_waypoints(waypoints)
    reference_route = [drone_starts[0], *waypoints, targets[1]]
    _spawn_route_curve(reference_route, path="/World/Mission/ReferenceRoute")
    _spawn_route_tubes(reference_route)
    _spawn_targets(targets)
    return {"drone_starts": drone_starts, "targets": targets, "waypoints": waypoints, "region": [-1.0, -0.8, 38.0, 24.0]}


def _spawn_warehouse_scene(stage: Any) -> dict[str, Any]:
    warehouse_props = ENV_ROOT / "Simple_Warehouse" / "Props"
    _add_ground(stage, center=(0.0, 0.0), size=(34.0, 24.0), color=(0.43, 0.45, 0.43))

    wall_assets = {
        "wall6": warehouse_props / "SM_WallA_6M.usd",
        "pillar": warehouse_props / "SM_PillarA_9M.usd",
        "beam": warehouse_props / "SM_BeamA_9M.usd",
        "floor_stripe": warehouse_props / "SM_FloorDecal_StripeFull_4m.usd",
    }
    for i, (x, y, yaw) in enumerate([(-15.8, -7.8, 90.0), (-15.8, 0.0, 90.0), (-15.8, 7.8, 90.0), (15.8, -7.8, 90.0), (15.8, 0.0, 90.0), (15.8, 7.8, 90.0)]):
        if wall_assets["wall6"].exists():
            _spawn_usd(f"/World/WarehouseShell/side_wall_{i:02d}", wall_assets["wall6"], translation=(x, y, 0.0), orientation=_yaw_quat_wxyz(yaw), scale=(1.0, 1.0, 1.0))
    for i, (x, y) in enumerate([(-12.0, -9.0), (-4.0, -9.0), (4.0, -9.0), (12.0, -9.0), (-12.0, 9.0), (-4.0, 9.0), (4.0, 9.0), (12.0, 9.0)]):
        if wall_assets["pillar"].exists():
            _spawn_usd(f"/World/WarehouseShell/pillar_{i:02d}", wall_assets["pillar"], translation=(x, y, 0.0), scale=(0.9, 0.9, 0.9))
    for i, x in enumerate([-10.0, 0.0, 10.0]):
        if wall_assets["beam"].exists():
            _spawn_usd(f"/World/WarehouseShell/overhead_beam_{i:02d}", wall_assets["beam"], translation=(x, 0.0, 6.0), orientation=_yaw_quat_wxyz(90.0), scale=(0.85, 0.85, 0.85))
    for i, x in enumerate([-8.0, 0.0, 8.0]):
        if wall_assets["floor_stripe"].exists():
            _spawn_usd(f"/World/WarehouseFloor/aisle_stripe_{i:02d}", wall_assets["floor_stripe"], translation=(x, -3.8, 0.02), orientation=_yaw_quat_wxyz(90.0), scale=(1.0, 1.0, 1.0))

    rack_assets = {
        "shelf": warehouse_props / "SM_RackShelf_01.usd",
        "frame": warehouse_props / "SM_RackFrame_03.usd",
        "pile": warehouse_props / "SM_RackPile_03.usd",
    }
    rack_centers = [
        (-9.8, -1.8), (-4.8, -1.8), (0.2, -1.8), (5.2, -1.8), (10.2, -1.8),
        (-9.8, 4.6), (-4.8, 4.6), (0.2, 4.6), (5.2, 4.6), (10.2, 4.6),
    ]
    for i, (x, y) in enumerate(rack_centers):
        if i in {0, 4, 5, 9} and rack_assets["shelf"].exists():
            _spawn_usd(f"/World/BaseWarehouse/rack_shelf_{i:02d}", rack_assets["shelf"], translation=(x, y, 0.0), orientation=_yaw_quat_wxyz(0.0), scale=(0.18, 0.18, 0.18))
        if i in {2, 7} and rack_assets["frame"].exists():
            _spawn_usd(f"/World/BaseWarehouse/rack_frame_{i:02d}", rack_assets["frame"], translation=(x + 1.85, y, 0.0), orientation=_yaw_quat_wxyz(0.0), scale=(0.22, 0.22, 0.22))
        if i in {1, 8} and rack_assets["pile"].exists():
            _spawn_usd(f"/World/BaseWarehouse/rack_pile_{i:02d}", rack_assets["pile"], translation=(x - 1.2, y + 0.2, 0.0), orientation=_yaw_quat_wxyz(0.0), scale=(0.25, 0.25, 0.25))

        # Bright rack rails make the navigable aisles legible in the overview render.
        _spawn_cuboid(f"/World/BaseWarehouse/rack_proxy_{i:02d}_top", (x, y, 3.1), (3.9, 0.18, 0.18), (0.96, 0.73, 0.06), opacity=0.92)
        _spawn_cuboid(f"/World/BaseWarehouse/rack_proxy_{i:02d}_bottom", (x, y, 0.75), (3.9, 0.14, 0.14), (0.96, 0.73, 0.06), opacity=0.92)
        _spawn_cuboid(f"/World/BaseWarehouse/rack_proxy_{i:02d}_mid", (x, y, 1.85), (3.9, 0.12, 0.12), (0.96, 0.73, 0.06), opacity=0.86)
        for j, dx in enumerate([-1.9, 1.9]):
            _spawn_cuboid(f"/World/BaseWarehouse/rack_proxy_{i:02d}_post_{j:02d}", (x + dx, y, 1.85), (0.12, 0.18, 3.3), (0.15, 0.24, 0.33), opacity=0.94)
        for j, dx in enumerate([-1.15, 0.0, 1.15]):
            _spawn_cuboid(f"/World/BaseWarehouse/rack_proxy_{i:02d}_cargo_{j:02d}", (x + dx, y, 1.22), (0.75, 0.42, 0.55), (0.56, 0.38, 0.18), opacity=0.88)

    props = {
        "forklift": PROP_ROOT / "Forklift" / "forklift.usd",
        "pallet": PROP_ROOT / "Pallet" / "pallet.usd",
        "dolly": PROP_ROOT / "Dolly" / "dolly.usd",
        "klt": PROP_ROOT / "KLT_Bin" / "small_KLT_visual_collision.usd",
        "crate_yellow": PROP_ROOT / "PackingTable" / "props" / "SM_Crate_A07_Yellow_01" / "SM_Crate_A07_Yellow_01_physics.usd",
        "crate_blue": PROP_ROOT / "PackingTable" / "props" / "SM_Crate_A08_Blue_01" / "SM_Crate_A08_Blue_01_physics.usd",
        "crate_green": warehouse_props / "SM_CratePlastic_B_01.usd",
        "traffic_cone": warehouse_props / "S_TrafficCone.usd",
        "emergency_board": warehouse_props / "SM_EmergencyBoardFull_01.usd",
    }
    placements = [
        ("forklift", (-12.2, -6.8, 0.0), (0.95, 0.95, 0.95), 20.0),
        ("dolly", (11.5, -6.4, 0.0), (1.15, 1.15, 1.15), -18.0),
        ("pallet", (-6.8, 8.2, 0.0), (1.1, 1.1, 1.1), 0.0),
        ("pallet", (4.7, 8.0, 0.0), (1.1, 1.1, 1.1), 8.0),
        ("crate_yellow", (-6.4, 8.25, 0.45), (1.0, 1.0, 1.0), 0.0),
        ("crate_blue", (4.7, 8.25, 0.45), (1.0, 1.0, 1.0), 0.0),
        ("crate_green", (8.7, 7.4, 0.2), (1.0, 1.0, 1.0), 0.0),
        ("klt", (-12.1, 3.8, 0.0), (1.0, 1.0, 1.0), 0.0),
        ("klt", (12.0, 2.7, 0.0), (1.0, 1.0, 1.0), 0.0),
        ("traffic_cone", (-2.0, -6.1, 0.0), (1.0, 1.0, 1.0), 0.0),
        ("traffic_cone", (2.0, -6.1, 0.0), (1.0, 1.0, 1.0), 0.0),
        ("emergency_board", (-14.0, -2.2, 0.0), (1.2, 1.2, 1.2), 90.0),
    ]
    for i, (name, pos, scale, yaw) in enumerate(placements):
        path = props[name]
        if path.exists():
            _spawn_usd(f"/World/SearchProps/{name}_{i:02d}", path, translation=pos, orientation=_yaw_quat_wxyz(yaw), scale=scale)
    for i, (x, y, z) in enumerate([(-13.2, 6.7, 0.75), (-10.5, 7.9, 0.75), (-1.8, 8.3, 0.75), (8.2, 7.2, 0.75), (12.4, 4.8, 0.75), (0.5, -5.4, 0.55)]):
        _spawn_cuboid(f"/World/Rubble/box_stack_{i:02d}", (x, y, z), (1.3, 1.0, 1.4), (0.58, 0.36, 0.17), opacity=0.92)
    for i, (x, y, z) in enumerate([(-7.5, 1.5, 1.0), (3.4, 1.8, 1.0), (10.8, 0.4, 1.0)]):
        _spawn_cuboid(f"/World/Occluders/fallen_partition_{i:02d}", (x, y, z), (2.7, 0.16, 2.0), (0.33, 0.37, 0.39), opacity=0.88)
    drone_starts = [(-13.6, -8.6, 2.1), (-11.8, -8.8, 2.3), (-13.0, -6.8, 2.0)]
    targets = [(-2.0, 8.0, 0.48), (10.8, 4.7, 0.48), (-10.4, 5.8, 0.48)]
    waypoints = [(-11.0, -5.6, 2.5), (-7.6, -2.5, 2.8), (-3.2, 1.3, 2.7), (2.4, 4.4, 2.5), (8.7, 4.4, 2.2)]
    _spawn_search_region("/World/Mission/SearchRegion", (0.0, 0.0, 1.2), (29.0, 19.0, 2.4))
    _spawn_drones(drone_starts, scale=(4.0, 4.0, 4.0))
    _spawn_waypoints(waypoints)
    reference_route = [drone_starts[0], *waypoints, targets[1]]
    _spawn_route_curve(reference_route, path="/World/Mission/ReferenceRoute")
    _spawn_route_tubes(reference_route)
    _spawn_targets(targets)
    return {"drone_starts": drone_starts, "targets": targets, "waypoints": waypoints, "region": [0.0, 0.0, 29.0, 19.0]}


def _spawn_hospital_scene(stage: Any) -> dict[str, Any]:
    _add_ground(stage, center=(0.0, 0.0), size=(24.0, 18.0), color=(0.62, 0.66, 0.66))
    wall_mat = _make_material(stage, "TriageWallWhite", (0.82, 0.86, 0.86), 1.0)
    floor_mat = _make_material(stage, "TriageFloorMuted", (0.40, 0.47, 0.48), 1.0)
    _bind_material_recursive("/World/Ground", floor_mat)
    for i, (path, xyz, size) in enumerate([
        ("/World/TriageWalls/back", (0.0, 7.8, 1.4), (23.0, 0.22, 2.8)),
        ("/World/TriageWalls/left", (-11.4, 0.0, 1.4), (0.22, 15.6, 2.8)),
        ("/World/TriageWalls/right", (11.4, 0.0, 1.4), (0.22, 15.6, 2.8)),
        ("/World/TriageWalls/partial_0", (-3.0, 1.0, 1.1), (0.18, 6.5, 2.2)),
        ("/World/TriageWalls/partial_1", (4.1, -2.0, 1.1), (0.18, 5.0, 2.2)),
    ]):
        _spawn_cuboid(path, xyz, size, (0.82, 0.86, 0.86))
        _bind_material_recursive(path, wall_mat)
    hospital_props = ENV_ROOT / "Hospital" / "Props"
    props = {
        "bed_a": hospital_props / "SM_HospitalBed_01b.usd",
        "bed_b": hospital_props / "SM_HospitalBed_02d.usd",
        "gurney": hospital_props / "SM_Gurney_01a.usd",
        "wheelchair": hospital_props / "SM_WheelChair_01a.usd",
        "firstaid": hospital_props / "SM_FirstAidKit_01a.usd",
        "bag": hospital_props / "SM_MedicalBag_01a.usd",
    }
    placements = [
        ("bed_a", (-7.2, 4.4, 0.0), (1.0, 1.0, 1.0)),
        ("bed_b", (7.0, 4.3, 0.0), (1.0, 1.0, 1.0)),
        ("gurney", (-7.2, -1.4, 0.0), (1.0, 1.0, 1.0)),
        ("wheelchair", (6.5, -4.6, 0.0), (1.0, 1.0, 1.0)),
        ("firstaid", (-0.8, 5.0, 0.0), (1.0, 1.0, 1.0)),
        ("bag", (2.7, -4.8, 0.0), (1.0, 1.0, 1.0)),
    ]
    for i, (name, pos, scale) in enumerate(placements):
        path = props[name]
        if path.exists():
            _spawn_usd(f"/World/MedicalProps/{name}_{i:02d}", path, translation=pos, scale=scale)
    drone_starts = [(-8.8, -6.8, 1.8), (-6.8, -6.8, 1.8), (-4.8, -6.8, 1.8)]
    targets = [(-7.0, 2.2, 0.45), (6.3, 3.0, 0.45), (1.3, -4.4, 0.45)]
    waypoints = [(-7.4, -4.2, 2.0), (-6.4, -1.5, 2.0), (-1.5, 0.2, 2.1), (2.5, -2.0, 1.9), (6.3, 1.5, 1.8)]
    _spawn_search_region("/World/Mission/SearchRegion", (0.0, 0.0, 1.0), (20.5, 13.5, 2.0))
    _spawn_drones(drone_starts, scale=(3.6, 3.6, 3.6))
    _spawn_waypoints(waypoints)
    reference_route = [drone_starts[0], *waypoints, targets[2]]
    _spawn_route_curve(reference_route, path="/World/Mission/ReferenceRoute")
    _spawn_route_tubes(reference_route)
    _spawn_targets(targets)
    return {"drone_starts": drone_starts, "targets": targets, "waypoints": waypoints, "region": [0.0, 0.0, 20.5, 13.5]}

def _spawn_large_office_building_scene(stage: Any) -> dict[str, Any]:
    office_usd = ENV_ROOT / "Office" / "office.usd"
    _spawn_usd(
        "/World/LargeOfficeBuilding/office_usd",
        office_usd,
        translation=(0.0, 0.0, 0.0),
        orientation=_yaw_quat_wxyz(0.0),
        scale=(1.0, 1.0, 1.0),
    )

    # Mission overlay: these markers stay simple and bright so the evaluator and
    # paper figures clearly show entry, indoor search, and victim locations.
    drone_starts = [(-4.8, -9.4, 1.45), (-3.1, -9.7, 1.55), (-1.4, -9.4, 1.45), (0.3, -9.6, 1.55)]
    waypoints = [(-3.8, -7.2, 1.8), (-2.0, -4.8, 1.8), (0.0, -2.2, 1.8), (2.4, 0.4, 1.8), (4.2, 3.4, 1.8), (1.0, 5.8, 1.8), (-3.2, 4.6, 1.8)]
    targets = [(-5.2, 1.4, 0.48), (4.8, 4.0, 0.48), (-1.2, 6.7, 0.48)]

    _spawn_search_region("/World/Mission/SearchRegion", (-0.7, -0.5, 1.15), (14.0, 18.5, 2.3))
    _spawn_drones(drone_starts, scale=(3.0, 3.0, 3.0))
    _spawn_waypoints(waypoints)
    reference_route = [drone_starts[0], *waypoints, targets[1]]
    _spawn_route_curve(reference_route, path="/World/Mission/ReferenceRoute")
    _spawn_route_tubes(reference_route)
    _spawn_targets(targets)

    # Entry and triage cues make it obvious that this is a building-entry SAR task.
    _spawn_cuboid("/World/Mission/EntryLane", (-2.4, -8.4, 0.08), (6.2, 1.15, 0.10), (0.02, 0.48, 1.0), opacity=0.40)
    _spawn_cylinder("/World/Mission/EntryBeaconLeft", (-5.6, -8.4, 2.5), radius=0.12, height=5.0, color=(0.0, 0.42, 1.0), opacity=0.88)
    _spawn_cylinder("/World/Mission/EntryBeaconRight", (0.8, -8.4, 2.5), radius=0.12, height=5.0, color=(0.0, 0.42, 1.0), opacity=0.88)
    _spawn_sphere("/World/Mission/EntryBeaconTop", (-2.4, -8.4, 5.2), 0.58, (0.0, 0.42, 1.0))

    for i, (x, y, z) in enumerate([(-4.6, -2.2, 0.75), (3.1, 1.7, 0.75), (0.6, 4.9, 0.75)]):
        _spawn_cuboid(f"/World/Mission/IndoorOccluders/fallen_debris_{i:02d}", (x, y, z), (1.7, 0.55, 1.5), (0.42, 0.35, 0.30), opacity=0.82)
        _spawn_cuboid(f"/World/Mission/IndoorOccluders/search_gap_{i:02d}", (x + 0.9, y + 0.45, 0.06), (1.1, 0.75, 0.08), (0.95, 0.55, 0.05), opacity=0.65)

    return {
        "drone_starts": drone_starts,
        "targets": targets,
        "waypoints": waypoints,
        "region": [-0.7, -0.5, 14.0, 18.5],
        "building_usd": str(office_usd),
        "task_type": "large_enterable_building_search_rescue",
    }


def _estimate_rivermark_ground_top_z(stage: Any, x: float, y: float) -> float:
    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
        useExtentsHint=True,
    )
    all_candidates: list[tuple[float, str]] = []
    top_surface_candidates: list[tuple[float, str]] = []
    for prim in stage.Traverse():
        if not prim.IsActive() or not prim.IsA(UsdGeom.Boundable):
            continue
        path = str(prim.GetPath())
        lowered = path.lower()
        if "/world/city/rivermark/" not in lowered or "/drivable_surfaces/" not in lowered:
            continue
        try:
            aligned = bbox_cache.ComputeWorldBound(prim).ComputeAlignedBox()
            if aligned.IsEmpty():
                continue
            mn = aligned.GetMin()
            mx = aligned.GetMax()
        except Exception:
            continue
        if float(mn[0]) <= float(x) <= float(mx[0]) and float(mn[1]) <= float(y) <= float(mx[1]):
            item = (float(mx[2]), path)
            all_candidates.append(item)
            if "/top_surfaces/" in lowered:
                top_surface_candidates.append(item)
    candidates = top_surface_candidates or all_candidates
    if not candidates:
        raise RuntimeError(f"Could not estimate Rivermark ground height at xy=({x:.3f}, {y:.3f})")
    return max(value for value, _path in candidates)


def _ground_align_rivermark_points(
    stage: Any,
    xy_points: list[tuple[float, float]],
    *,
    center_above_ground_m: float,
) -> list[tuple[float, float, float]]:
    points: list[tuple[float, float, float]] = []
    for x, y in xy_points:
        ground_z = _estimate_rivermark_ground_top_z(stage, float(x), float(y))
        points.append((float(x), float(y), float(ground_z + center_above_ground_m)))
    return points


def _ground_align_rivermark_targets(
    stage: Any,
    xy_points: list[tuple[float, float]],
    *,
    target_center_above_ground_m: float = 0.8,
) -> list[tuple[float, float, float]]:
    return _ground_align_rivermark_points(
        stage,
        xy_points,
        center_above_ground_m=target_center_above_ground_m,
    )


def _ground_align_rivermark_targets_with_offsets(
    stage: Any,
    xy_points: list[tuple[float, float]],
    offsets_above_ground_m: list[float],
) -> tuple[list[tuple[float, float, float]], list[float], list[float]]:
    if len(xy_points) != len(offsets_above_ground_m):
        raise ValueError("xy_points and offsets_above_ground_m must have the same length")
    targets: list[tuple[float, float, float]] = []
    ground_zs: list[float] = []
    offsets: list[float] = []
    for (x, y), offset in zip(xy_points, offsets_above_ground_m):
        ground_z = _estimate_rivermark_ground_top_z(stage, float(x), float(y))
        ground_zs.append(float(ground_z))
        offsets.append(float(offset))
        targets.append((float(x), float(y), float(ground_z + float(offset))))
    return targets, ground_zs, offsets


def _spawn_rivermark_city_scene(stage: Any) -> dict[str, Any]:
    city_usd = ENV_ROOT / "Outdoor" / "Rivermark" / "rivermark.usd"
    _spawn_usd(
        "/World/City/Rivermark",
        city_usd,
        translation=(0.0, 0.0, 0.0),
        orientation=_yaw_quat_wxyz(0.0),
        scale=(1.0, 1.0, 1.0),
    )

    start_xy = [
        (-42.0, -46.0),
        (-38.0, -46.0),
        (-34.0, -46.0),
        (-30.0, -46.0),
        (-42.0, -42.0),
        (-38.0, -42.0),
        (-34.0, -42.0),
        (-30.0, -42.0),
    ]
    drone_starts = _ground_align_rivermark_points(stage, start_xy, center_above_ground_m=2.2)
    waypoints = [(-30.0, -35.0, 12.0), (-18.0, -22.0, 13.0), (-4.0, -8.0, 14.0), (11.0, 6.0, 13.0), (25.0, 18.0, 12.0), (38.0, 30.0, 11.5), (17.0, 38.0, 12.5), (-8.0, 27.0, 13.5), (-25.0, 12.0, 12.0)]
    target_xy = [(-16.0, 4.0), (-6.0, -20.0), (-30.0, 31.0), (-44.0, 6.0)]
    target_offsets_above_ground_m = [0.8, 3.2, 6.0, 9.0]
    targets, target_ground_zs, target_offsets_above_ground_m = _ground_align_rivermark_targets_with_offsets(
        stage,
        target_xy,
        target_offsets_above_ground_m,
    )
    formal_debug_marker_prims: list[str] = []

    _spawn_search_region_outline("/World/Mission/SearchRegion", (0.0, -2.0, 0.18), (92.0, 92.0, 0.14))
    _spawn_drones(drone_starts, scale=(6.0, 6.0, 6.0))
    formal_debug_marker_prims.extend(_spawn_waypoints(waypoints))
    reference_route = [drone_starts[0], *waypoints, targets[1]]
    formal_debug_marker_prims.extend(_spawn_route_curve(reference_route, path="/World/Mission/ReferenceRoute"))
    formal_debug_marker_prims.extend(_spawn_route_tubes(reference_route))
    formal_debug_marker_prims.extend(_spawn_targets(targets, ground_zs=target_ground_zs))
    for i, point in enumerate(targets):
        ground_z = float(target_ground_zs[i])
        target_z = float(point[2])
        column_height = max(1.0, target_z - ground_z)
        column_path = f"/World/Mission/CityScaleTargets/tall_red_column_{i:02d}"
        top_path = f"/World/Mission/CityScaleTargets/large_red_top_{i:02d}"
        _spawn_cylinder(column_path, (point[0], point[1], ground_z + column_height * 0.5), radius=0.16, height=column_height, color=(1.0, 0.02, 0.02), opacity=0.42)
        _spawn_sphere(top_path, (point[0], point[1], target_z), 0.55, (1.0, 0.02, 0.02))
        formal_debug_marker_prims.extend([column_path, top_path])
    for i, point in enumerate(drone_starts):
        ground_z = float(point[2]) - 2.2
        _spawn_cylinder(f"/World/Mission/CityLaunchBeacons/start_column_{i:02d}", (point[0], point[1], ground_z + 3.5), radius=0.12, height=7.0, color=(0.00, 0.90, 0.28), opacity=0.44)
        _spawn_sphere(f"/World/Mission/CityLaunchBeacons/start_top_{i:02d}", (point[0], point[1], ground_z + 7.3), 0.38, (0.00, 0.90, 0.28))
    task_obstacle_prims: list[str] = []
    for name, center, size, color in [
        (
            "south_collapsed_facade",
            (-24.0, -33.0, 9.5),
            (22.0, 7.0, 19.0),
            (0.42, 0.34, 0.30),
        ),
        (
            "midblock_service_wall",
            (-31.0, -8.0, 9.5),
            (4.0, 28.0, 19.0),
            (0.35, 0.38, 0.40),
        ),
        (
            "west_tower_rubble_screen",
            (-43.0, -15.0, 9.5),
            (4.0, 24.0, 19.0),
            (0.38, 0.34, 0.30),
        ),
        (
            "north_skybridge_debris",
            (-22.0, -3.0, 9.5),
            (28.0, 4.0, 19.0),
            (0.32, 0.37, 0.40),
        ),
    ]:
        prim_path = f"/World/CityTaskObstacles/{name}"
        _spawn_cuboid(prim_path, center, size, color, opacity=0.74)
        task_obstacle_prims.append(prim_path)
    for i, (x, y, z) in enumerate([(-17.0, -28.0, 18.8), (-31.0, 7.0, 18.8), (-43.0, -1.0, 18.8), (-9.0, -3.0, 18.8)]):
        prim_path = f"/World/CityTaskObstacles/warning_light_{i:02d}"
        _spawn_sphere(prim_path, (x, y, z), 0.32, (1.0, 0.45, 0.02), opacity=0.74)
        task_obstacle_prims.append(prim_path)
    lifted_route = [(float(x), float(y), max(float(z), 16.0)) for x, y, z in reference_route]
    for i, (x, y, z) in enumerate(lifted_route):
        wp_path = f"/World/Mission/CityScaleRoute/large_wp_{i:02d}"
        _spawn_sphere(wp_path, (x, y, z), 0.48, (1.0, 0.50, 0.0))
        formal_debug_marker_prims.append(wp_path)
    for i, (start, end) in enumerate(zip(lifted_route[:-1], lifted_route[1:])):
        delta = np.asarray(end, dtype=float) - np.asarray(start, dtype=float)
        length = float(np.linalg.norm(delta))
        if length > 1.0e-6:
            center = (np.asarray(start, dtype=float) + np.asarray(end, dtype=float)) * 0.5
            segment_path = f"/World/Mission/CityScaleRoute/thick_segment_{i:02d}"
            _spawn_cylinder(
                segment_path,
                (float(center[0]), float(center[1]), float(center[2])),
                radius=0.12,
                height=length,
                color=(1.0, 0.50, 0.0),
                opacity=0.46,
                orientation=_quat_from_z_to_vector(delta),
            )
            formal_debug_marker_prims.append(segment_path)

    # City SAR cues: blue entry columns indicate buildings/alleys to search;
    # amber bands show street-canyon flight corridors for the drone swarm.
    for i, point in enumerate(targets):
        ground_z = float(target_ground_zs[i])
        target_z = float(point[2])
        column_height = max(1.0, target_z - ground_z)
        entry_path = f"/World/Mission/BuildingEntryBeacons/entry_{i:02d}"
        top_path = f"/World/Mission/BuildingEntryBeacons/top_{i:02d}"
        _spawn_cylinder(entry_path, (point[0], point[1], ground_z + column_height * 0.5), radius=0.16, height=column_height, color=(0.0, 0.42, 1.0), opacity=0.86)
        _spawn_sphere(top_path, (point[0], point[1], target_z), 0.70, (0.0, 0.42, 1.0))
        formal_debug_marker_prims.extend([entry_path, top_path])
    for i, (x, y, yaw) in enumerate([(-24.0, -28.0, 40.0), (-3.0, -7.0, 42.0), (18.0, 14.0, 42.0), (2.0, 32.0, -68.0)]):
        _spawn_cuboid(f"/World/Mission/StreetCorridors/corridor_{i:02d}", (x, y, 0.12), (18.0, 2.2, 0.12), (1.0, 0.58, 0.04), opacity=0.36)
    hidden_debug_prims = _hide_formal_debug_prims(formal_debug_marker_prims)
    return {
        "drone_starts": drone_starts,
        "targets": targets,
        "target_ground_zs": target_ground_zs,
        "target_offsets_above_ground_m": target_offsets_above_ground_m,
        "waypoints": waypoints,
        "task_obstacle_prims": task_obstacle_prims,
        "task_obstacle_role": "static_city_proxy_obstacles_force_nontrivial_3d_routing",
        "target_markers_debug_only": True,
        "route_markers_debug_only": True,
        "formal_training_should_hide_debug_markers": True,
        "debug_markers_visible_to_policy_sensors": bool(args_cli.show_formal_debug_markers),
        "debug_marker_prims": formal_debug_marker_prims,
        "formal_training_hidden_debug_prims": hidden_debug_prims,
        "region": [0.0, -2.0, 92.0, 92.0],
        "formal_scoring_volume_m": [-46.0, 46.0, -48.0, 44.0, 0.0, 19.0],
        "city_usd": str(city_usd),
        "task_type": "large_city_block_search_rescue",
    }


def _spawn_downtown_roads_and_assets(stage: Any) -> dict[str, Any]:
    foundation_report = _add_grounded_city_foundation(stage)
    _add_ground(stage, center=(0.0, 0.0), size=(318.0, 258.0), color=(0.24, 0.27, 0.25))
    asphalt = (0.055, 0.060, 0.065)
    sidewalk = (0.33, 0.35, 0.34)
    lane_white = (0.88, 0.88, 0.78)
    lane_yellow = (0.95, 0.68, 0.05)

    # Build visible city parcels first; roads and sidewalks sit slightly above
    # them so the exported screenshot reads as a grounded downtown, not assets
    # floating over the viewport background.
    block_specs = [
        (-78.5, -64.0, 24.0, 18.0, (0.28, 0.31, 0.29)),
        (-31.5, -64.0, 43.0, 18.0, (0.30, 0.32, 0.30)),
        (29.0, -64.0, 42.0, 18.0, (0.27, 0.30, 0.31)),
        (77.0, -64.0, 24.0, 18.0, (0.29, 0.31, 0.30)),
        (-78.5, -23.0, 24.0, 29.0, (0.30, 0.32, 0.31)),
        (-31.5, -23.0, 43.0, 29.0, (0.25, 0.30, 0.28)),
        (29.0, -23.0, 42.0, 29.0, (0.27, 0.30, 0.30)),
        (77.0, -23.0, 24.0, 29.0, (0.30, 0.32, 0.31)),
        (-78.5, 23.0, 24.0, 29.0, (0.28, 0.32, 0.30)),
        (-31.5, 23.0, 43.0, 29.0, (0.27, 0.30, 0.29)),
        (29.0, 23.0, 42.0, 29.0, (0.26, 0.30, 0.31)),
        (77.0, 23.0, 24.0, 29.0, (0.29, 0.31, 0.29)),
        (-78.5, 64.0, 24.0, 18.0, (0.29, 0.32, 0.30)),
        (-31.5, 64.0, 43.0, 18.0, (0.28, 0.31, 0.31)),
        (29.0, 64.0, 42.0, 18.0, (0.27, 0.31, 0.29)),
        (77.0, 64.0, 24.0, 18.0, (0.28, 0.30, 0.31)),
    ]
    for i, (x, y, sx, sy, color) in enumerate(block_specs):
        _spawn_cuboid(f"/World/Downtown/GroundedCityBlocks/block_{i:02d}", (x, y, 0.015), (sx, sy, 0.10), color, opacity=1.0)
        _spawn_cuboid(f"/World/Downtown/GroundedCityBlocks/block_{i:02d}_curb_n", (x, y + sy * 0.5, 0.135), (sx, 0.22, 0.18), (0.56, 0.57, 0.54), opacity=0.98)
        _spawn_cuboid(f"/World/Downtown/GroundedCityBlocks/block_{i:02d}_curb_s", (x, y - sy * 0.5, 0.135), (sx, 0.22, 0.18), (0.56, 0.57, 0.54), opacity=0.98)
        _spawn_cuboid(f"/World/Downtown/GroundedCityBlocks/block_{i:02d}_curb_e", (x + sx * 0.5, y, 0.135), (0.22, sy, 0.18), (0.56, 0.57, 0.54), opacity=0.98)
        _spawn_cuboid(f"/World/Downtown/GroundedCityBlocks/block_{i:02d}_curb_w", (x - sx * 0.5, y, 0.135), (0.22, sy, 0.18), (0.56, 0.57, 0.54), opacity=0.98)
        for j, gx in enumerate(np.linspace(x - sx * 0.36, x + sx * 0.36, 3)):
            _spawn_cuboid(f"/World/Downtown/GroundedCityBlocks/block_{i:02d}_tile_x_{j:02d}", (float(gx), y, 0.085), (0.055, sy * 0.86, 0.025), (0.42, 0.44, 0.42), opacity=0.42)
        for j, gy in enumerate(np.linspace(y - sy * 0.30, y + sy * 0.30, 2)):
            _spawn_cuboid(f"/World/Downtown/GroundedCityBlocks/block_{i:02d}_tile_y_{j:02d}", (x, float(gy), 0.09), (sx * 0.86, 0.055, 0.025), (0.42, 0.44, 0.42), opacity=0.42)

    horizontal_roads = [-46.0, 0.0, 46.0]
    vertical_roads = [-58.0, 0.0, 58.0]
    for i, y in enumerate(horizontal_roads):
        _spawn_cuboid(f"/World/Downtown/Roads/horizontal_{i:02d}", (0.0, y, 0.02), (174.0, 13.0, 0.08), asphalt, opacity=1.0)
        _spawn_cuboid(f"/World/Downtown/Sidewalks/h_north_{i:02d}", (0.0, y + 8.3, 0.055), (174.0, 3.2, 0.08), sidewalk, opacity=0.96)
        _spawn_cuboid(f"/World/Downtown/Sidewalks/h_south_{i:02d}", (0.0, y - 8.3, 0.055), (174.0, 3.2, 0.08), sidewalk, opacity=0.96)
        _spawn_cuboid(f"/World/Downtown/RoadMarks/h_median_{i:02d}", (0.0, y, 0.105), (168.0, 0.24, 0.035), lane_yellow, opacity=0.92)
        for j, x in enumerate(np.linspace(-78.0, 78.0, 18)):
            _spawn_cuboid(f"/World/Downtown/RoadMarks/h_dash_{i:02d}_{j:02d}", (float(x), y + 3.05, 0.115), (4.2, 0.16, 0.035), lane_white, opacity=0.88)
            _spawn_cuboid(f"/World/Downtown/RoadMarks/h_dash_b_{i:02d}_{j:02d}", (float(x), y - 3.05, 0.115), (4.2, 0.16, 0.035), lane_white, opacity=0.88)
    for i, x in enumerate(vertical_roads):
        _spawn_cuboid(f"/World/Downtown/Roads/vertical_{i:02d}", (x, 0.0, 0.025), (13.0, 142.0, 0.08), asphalt, opacity=1.0)
        _spawn_cuboid(f"/World/Downtown/Sidewalks/v_east_{i:02d}", (x + 8.3, 0.0, 0.06), (3.2, 142.0, 0.08), sidewalk, opacity=0.96)
        _spawn_cuboid(f"/World/Downtown/Sidewalks/v_west_{i:02d}", (x - 8.3, 0.0, 0.06), (3.2, 142.0, 0.08), sidewalk, opacity=0.96)
        _spawn_cuboid(f"/World/Downtown/RoadMarks/v_median_{i:02d}", (x, 0.0, 0.115), (0.24, 136.0, 0.035), lane_yellow, opacity=0.92)
        for j, y in enumerate(np.linspace(-62.0, 62.0, 14)):
            _spawn_cuboid(f"/World/Downtown/RoadMarks/v_dash_{i:02d}_{j:02d}", (x + 3.05, float(y), 0.12), (0.16, 4.2, 0.035), lane_white, opacity=0.88)
            _spawn_cuboid(f"/World/Downtown/RoadMarks/v_dash_b_{i:02d}_{j:02d}", (x - 3.05, float(y), 0.12), (0.16, 4.2, 0.035), lane_white, opacity=0.88)
    for i, (x, y) in enumerate([(a, b) for a in vertical_roads for b in horizontal_roads]):
        for k, offset in enumerate([-4.8, -2.4, 0.0, 2.4, 4.8]):
            _spawn_cuboid(f"/World/Downtown/Crosswalks/cross_x_{i:02d}_{k:02d}", (x + offset, y + 7.0, 0.13), (0.9, 3.0, 0.035), lane_white, opacity=0.86)
            _spawn_cuboid(f"/World/Downtown/Crosswalks/cross_y_{i:02d}_{k:02d}", (x + 7.0, y + offset, 0.13), (3.0, 0.9, 0.035), lane_white, opacity=0.86)

    for i, (x, y, sx, sy) in enumerate([
        (0.0, -86.0, 186.0, 2.4),
        (0.0, 86.0, 186.0, 2.4),
        (-102.0, 0.0, 2.4, 160.0),
        (102.0, 0.0, 2.4, 160.0),
    ]):
        _spawn_cuboid(f"/World/Downtown/Boundary/raised_city_edge_{i:02d}", (x, y, 0.22), (sx, sy, 0.34), (0.48, 0.50, 0.46), opacity=0.92)
    for i, (x, y, sx, sy) in enumerate([
        (0.0, -72.0, 170.0, 0.28),
        (0.0, 66.0, 170.0, 0.28),
        (-84.0, -3.0, 0.28, 138.0),
        (84.0, -3.0, 0.28, 138.0),
    ]):
        _spawn_cuboid(
            f"/World/Downtown/Boundary/formal_search_volume_wall_{i:02d}",
            (x, y, 2.45),
            (sx, sy, 4.8),
            (0.08, 0.42, 0.95),
            opacity=0.18,
        )
    for i, (x, y, sx, sy) in enumerate([
        (-105.0, -82.0, 36.0, 28.0),
        (105.0, -82.0, 36.0, 28.0),
        (-105.0, 82.0, 36.0, 28.0),
        (105.0, 82.0, 36.0, 28.0),
    ]):
        _spawn_cuboid(f"/World/Downtown/ServiceLots/lot_{i:02d}", (x, y, 0.12), (sx, sy, 0.10), (0.20, 0.23, 0.21), opacity=0.98)
        for k, line_x in enumerate(np.linspace(x - sx * 0.35, x + sx * 0.35, 4)):
            _spawn_cuboid(f"/World/Downtown/ServiceLots/lot_{i:02d}_stripe_{k:02d}", (float(line_x), y, 0.19), (0.08, sy * 0.72, 0.025), (0.74, 0.74, 0.66), opacity=0.52)

    lamp_usd = _rivermark_asset("nv_content", "common_assets", "props_general", "lamppost_single_01", "lamppost_single_01.usd")
    signal_usd = _rivermark_asset("nv_content", "common_assets", "props_poles", "pole_3signal_single01", "pole_3signal_single01.usd")
    street_props: list[str] = []
    for i, (x, y) in enumerate([(-72.0, -53.0), (-38.0, -53.0), (34.0, -53.0), (72.0, -53.0), (-72.0, 53.0), (-38.0, 53.0), (34.0, 53.0), (72.0, 53.0), (-65.0, 8.0), (65.0, -8.0)]):
        path = _spawn_usd_optional(f"/World/Downtown/StreetFurniture/lamp_{i:02d}", lamp_usd, translation=(x, y, 0.0), scale=(0.85, 0.85, 0.85))
        if path:
            street_props.append(path)
    for i, (x, y, yaw) in enumerate([(-51.0, -39.0, 0.0), (51.0, 39.0, 180.0), (-51.0, 39.0, 90.0), (51.0, -39.0, -90.0)]):
        path = _spawn_usd_optional(f"/World/Downtown/StreetFurniture/signal_{i:02d}", signal_usd, translation=(x, y, 0.0), orientation=_yaw_quat_wxyz(yaw), scale=(0.70, 0.70, 0.70))
        if path:
            street_props.append(path)

    vehicle_assets = [
        _rivermark_asset("nv_core", "common_tools", "vehicle_ingest", "vehicle_4w_v007.usd"),
        _rivermark_asset("nv_core", "common_assets", "test_scenarios", "test_drive_single_car.usd"),
    ]
    car_specs = [
        (-73.0, -49.4, 0.0), (-43.0, -42.5, 180.0), (-15.0, -49.2, 0.0), (32.0, -42.4, 180.0),
        (76.0, -3.2, 90.0), (54.2, 31.0, -90.0), (-61.8, 24.0, 90.0), (-54.2, -22.0, -90.0),
        (-30.0, 2.9, 0.0), (28.0, -3.0, 180.0), (65.0, 48.8, 0.0), (-72.0, 42.2, 180.0),
        (-5.0, 48.8, 0.0), (5.5, 42.2, 180.0), (59.5, -46.0, 0.0), (-79.0, -2.8, 90.0),
        (43.0, 2.8, 180.0), (-42.0, -2.8, 0.0), (12.0, -49.4, 0.0), (-12.0, -42.5, 180.0),
    ]
    vehicle_paths: list[str] = []
    vehicle_proxy_count = 0
    proxy_colors = [
        (0.84, 0.10, 0.08),
        (0.94, 0.76, 0.10),
        (0.12, 0.18, 0.26),
        (0.12, 0.36, 0.78),
        (0.82, 0.84, 0.82),
    ]
    for i, (x, y, yaw) in enumerate(car_specs):
        if i % 4 == 0:
            usd_path = vehicle_assets[0]
            prim_path = _spawn_usd_optional(
                f"/World/Downtown/Vehicles/official_vehicle_{i:02d}",
                usd_path,
                translation=(x, y, 0.18),
                orientation=_yaw_quat_wxyz(yaw),
                scale=(1.0, 1.0, 1.0),
            )
            if prim_path:
                vehicle_paths.append(prim_path)
        _spawn_vehicle_proxy(
            f"/World/Downtown/Vehicles/visible_vehicle_{i:02d}",
            x,
            y,
            yaw,
            color=proxy_colors[i % len(proxy_colors)],
            scale=0.85 + 0.05 * (i % 3),
        )
        vehicle_proxy_count += 1
    return {
        **foundation_report,
        "street_props": street_props,
        "vehicle_assets": [str(path) for path in vehicle_assets if path.exists()],
        "vehicle_count": len(car_specs),
        "vehicle_proxy_count": vehicle_proxy_count,
        "official_vehicle_refs": vehicle_paths,
    }


def _spawn_downtown_skyline(stage: Any) -> dict[str, Any]:
    building_assets = [_office_prop("SM_Building_01.usd"), _office_prop("SM_Building_02.usd"), _office_prop("SM_Building_03.usd")]
    plate_assets = [
        _office_prop("SM_PlateCity01.usd"),
        _office_prop("SM_PlateCity07.usd"),
        _office_prop("SM_PlateCity09.usd"),
        _office_prop("SM_PlateCity10.usd"),
        _office_prop("SM_PlateCity12.usd"),
        _office_prop("SM_PlateCity13.usd"),
        _office_prop("SM_PlateCity14.usd"),
        _office_prop("SM_PlateCity17.usd"),
    ]
    skyline_specs = [
        (-78.0, 54.0, 0.0, 2.2), (-48.0, 26.0, 90.0, 1.8), (-23.0, 56.0, 0.0, 2.0),
        (28.0, 55.0, 180.0, 2.3), (72.0, 31.0, -90.0, 1.9), (-76.0, -23.0, 0.0, 1.7),
        (-38.0, -20.0, 180.0, 1.65), (42.0, -26.0, 90.0, 2.05), (79.0, -54.0, 180.0, 2.25),
        (-82.0, -58.0, -90.0, 2.0), (18.0, 28.0, 0.0, 1.5),
        (-37.0, 65.0, 12.0, 1.9), (2.0, 65.0, -18.0, 2.1), (50.0, 64.0, 8.0, 1.85),
        (-83.0, 28.0, 90.0, 1.65), (84.0, 54.0, -90.0, 1.85), (-84.0, -39.0, 90.0, 1.8),
        (38.0, -67.0, 0.0, 1.9), (67.0, -67.0, 0.0, 2.15), (-6.0, 27.0, 0.0, 1.45),
    ]
    spawned: list[str] = []
    for i, (x, y, yaw, scale_mul) in enumerate(skyline_specs):
        usd_path = building_assets[i % len(building_assets)]
        _spawn_cuboid(
            f"/World/Downtown/Skyline/TowerBases/official_tower_base_{i:02d}",
            (x, y, 0.24),
            (9.5 * scale_mul, 8.0 * scale_mul, 0.48),
            (0.22, 0.24, 0.23),
            opacity=0.98,
        )
        path = _spawn_usd_optional(
            f"/World/Downtown/Skyline/official_tower_{i:02d}",
            usd_path,
            translation=(x, y, 0.0),
            orientation=_yaw_quat_wxyz(yaw),
            scale=(scale_mul, scale_mul, scale_mul),
        )
        if path:
            spawned.append(path)
    disabled_plate_assets: list[str] = []
    for i, (x, y, yaw, scale_mul) in enumerate([(-82.0, 8.0, 0.0, 2.4), (-18.0, -62.0, 90.0, 2.0), (24.0, -64.0, 0.0, 2.1), (82.0, 7.0, -90.0, 2.5), (-20.0, 24.0, 180.0, 1.7)]):
        usd_path = plate_assets[i % len(plate_assets)]
        if usd_path.exists():
            disabled_plate_assets.append(str(usd_path))
        _spawn_cuboid(
            f"/World/Downtown/Skyline/TowerBases/city_plate_base_{i:02d}",
            (x, y, 0.18),
            (12.0 * scale_mul, 10.0 * scale_mul, 0.36),
            (0.24, 0.27, 0.25),
            opacity=0.96,
        )
        proxy_height = 13.0 + 2.0 * i
        _spawn_cuboid(
            f"/World/Downtown/Skyline/GroundedPlateReplacements/midrise_mass_{i:02d}",
            (x, y, proxy_height * 0.5),
            (9.5 * scale_mul, 7.4 * scale_mul, proxy_height),
            (0.20, 0.25, 0.28),
            opacity=0.72,
        )
        for z in np.arange(3.0, proxy_height, 3.0):
            _spawn_cuboid(
                f"/World/Downtown/Skyline/GroundedPlateReplacements/midrise_{i:02d}_floorline_{int(z * 10):03d}",
                (x, y - 3.8 * scale_mul, float(z)),
                (8.0 * scale_mul, 0.05, 0.05),
                (0.80, 0.86, 0.88),
                opacity=0.48,
            )

    # Tall glass proxies fill skyline gaps while official assets carry the look.
    for i, (x, y, sx, sy, height, color) in enumerate([
        (-70.0, 18.0, 12.0, 9.0, 42.0, (0.18, 0.24, 0.30)),
        (-30.0, 38.0, 10.0, 8.0, 52.0, (0.15, 0.24, 0.34)),
        (52.0, 18.0, 13.0, 10.0, 48.0, (0.20, 0.25, 0.29)),
        (74.0, -28.0, 11.0, 9.0, 45.0, (0.17, 0.23, 0.28)),
        (-50.0, -63.0, 14.0, 8.0, 39.0, (0.16, 0.23, 0.31)),
        (-14.0, 67.0, 9.0, 7.0, 46.0, (0.14, 0.22, 0.32)),
        (14.0, 67.0, 9.0, 7.0, 57.0, (0.13, 0.24, 0.35)),
        (47.0, 67.0, 11.0, 7.0, 43.0, (0.18, 0.25, 0.31)),
        (-86.0, 7.0, 10.0, 8.0, 36.0, (0.18, 0.23, 0.29)),
        (86.0, 54.0, 10.0, 8.0, 50.0, (0.15, 0.25, 0.33)),
        (6.0, 30.0, 9.0, 8.0, 35.0, (0.16, 0.24, 0.30)),
    ]):
        _spawn_cuboid(f"/World/Downtown/Skyline/glass_mass_{i:02d}", (x, y, height * 0.5), (sx, sy, height), color, opacity=0.64)
        for z in np.arange(4.5, height, 4.5):
            _spawn_cuboid(f"/World/Downtown/Skyline/glass_mass_{i:02d}_floorline_{int(z * 10):03d}", (x, y - sy * 0.505, float(z)), (sx, 0.05, 0.06), (0.88, 0.92, 0.96), opacity=0.48)
        for k, strip_x in enumerate([-0.28, 0.28]):
            _spawn_cuboid(
                f"/World/Downtown/Skyline/glass_mass_{i:02d}_vertical_light_{k:02d}",
                (x + sx * strip_x, y - sy * 0.512, height * 0.50),
                (0.08, 0.06, height * 0.86),
                (0.25, 0.75, 0.96),
                opacity=0.42,
            )
    for i, (x, y, yaw, length) in enumerate([(-43.0, 48.0, 0.0, 24.0), (54.0, 50.0, 90.0, 19.0), (61.0, -46.0, 0.0, 22.0)]):
        _spawn_cuboid(f"/World/Downtown/Skyline/elevated_walkway_{i:02d}", (x, y, 13.8), (length, 1.6, 1.1), (0.42, 0.55, 0.62), opacity=0.45)
        for j, offset in enumerate([-0.38, 0.0, 0.38]):
            if abs(offset) < 1e-6 and length < 20.0:
                continue
            support_x = x + (offset * length if abs(yaw) < 45.0 or abs(abs(yaw) - 180.0) < 45.0 else 0.0)
            support_y = y + (offset * length if abs(abs(yaw) - 90.0) < 45.0 else 0.0)
            _spawn_cuboid(
                f"/World/Downtown/Skyline/elevated_walkway_{i:02d}_support_{j:02d}",
                (float(support_x), float(support_y), 6.9),
                (0.42, 0.42, 13.8),
                (0.29, 0.34, 0.36),
                opacity=0.76,
            )
    return {
        "official_skyline_assets": spawned,
        "disabled_plate_assets_due_to_grounding": disabled_plate_assets,
    }


def _spawn_enterable_highrise(stage: Any) -> dict[str, Any]:
    cx, cy = (9.5, -13.0)
    footprint = (31.0, 24.0)
    floor_levels = [0.0, 4.2, 8.4]
    ceiling_height = 3.25
    shell_height = 24.0

    glass = (0.18, 0.34, 0.42)
    slab = (0.42, 0.44, 0.42)
    wall = (0.70, 0.72, 0.68)
    _spawn_cuboid("/World/Downtown/EnterableHighrise/Grounding/foundation_podium", (cx, cy, 0.20), (footprint[0] + 8.0, footprint[1] + 9.0, 0.40), (0.25, 0.27, 0.26), opacity=1.0)
    _spawn_cuboid("/World/Downtown/EnterableHighrise/Grounding/lobby_plaza", (cx - 3.0, cy - footprint[1] * 0.5 - 4.5, 0.18), (22.0, 8.5, 0.16), (0.38, 0.40, 0.38), opacity=0.98)
    _spawn_cuboid("/World/Downtown/EnterableHighrise/Grounding/entry_ramp", (cx - 3.0, cy - footprint[1] * 0.5 - 1.0, 0.30), (13.0, 2.2, 0.20), (0.50, 0.52, 0.48), opacity=0.96)
    _spawn_cuboid("/World/Downtown/EnterableHighrise/Core/rear_glass_wall", (cx, cy + footprint[1] * 0.5, shell_height * 0.5), (footprint[0], 0.30, shell_height), glass, opacity=0.20)
    _spawn_cuboid("/World/Downtown/EnterableHighrise/Core/east_glass_wall", (cx + footprint[0] * 0.5, cy, shell_height * 0.5), (0.30, footprint[1], shell_height), glass, opacity=0.20)
    _spawn_cuboid("/World/Downtown/EnterableHighrise/Core/west_cutaway_column", (cx - footprint[0] * 0.5, cy + 7.5, shell_height * 0.5), (0.34, 9.0, shell_height), glass, opacity=0.16)
    _spawn_cuboid("/World/Downtown/EnterableHighrise/Core/roof_slab", (cx, cy, shell_height + 0.08), (footprint[0], footprint[1], 0.16), slab, opacity=0.42)
    formal_front_wall_prims: list[str] = []
    front_y = cy - footprint[1] * 0.5
    for name, x, sx in [
        ("west_panel", cx - 13.4, 4.2),
        ("left_separator", cx - 5.2, 1.0),
        ("right_separator", cx + 2.8, 1.0),
        ("east_panel", cx + 12.4, 5.2),
    ]:
        prim_path = f"/World/Downtown/EnterableHighrise/Core/formal_front_wall_{name}"
        _spawn_cuboid(
            prim_path,
            (x, front_y, shell_height * 0.5),
            (sx, 0.42, shell_height),
            wall,
            opacity=0.64,
        )
        formal_front_wall_prims.append(prim_path)
    lintel_path = "/World/Downtown/EnterableHighrise/Core/formal_front_upper_lintel"
    _spawn_cuboid(
        lintel_path,
        (cx, front_y, 14.2),
        (footprint[0], 0.40, 19.4),
        wall,
        opacity=0.48,
    )
    formal_front_wall_prims.append(lintel_path)
    _spawn_cuboid(
        "/World/Downtown/EnterableHighrise/Core/debug_cutaway_no_score_plane",
        (cx, cy - footprint[1] * 0.5 - 0.18, shell_height * 0.5),
        (footprint[0], 0.10, shell_height),
        (0.92, 0.18, 0.08),
        opacity=0.10,
        collision=False,
    )
    for i, x in enumerate([cx - 14.2, cx - 10.6, cx + 11.2, cx + 14.4]):
        _spawn_cuboid(
            f"/World/Downtown/EnterableHighrise/Core/front_cutaway_structural_post_{i:02d}",
            (x, cy - footprint[1] * 0.5, shell_height * 0.5),
            (0.42, 0.48, shell_height),
            (0.30, 0.32, 0.31),
            opacity=0.84,
        )
    for i, (x, y) in enumerate([
        (cx - footprint[0] * 0.5, cy - footprint[1] * 0.5),
        (cx + footprint[0] * 0.5, cy - footprint[1] * 0.5),
        (cx - footprint[0] * 0.5, cy + footprint[1] * 0.5),
        (cx + footprint[0] * 0.5, cy + footprint[1] * 0.5),
    ]):
        _spawn_cuboid(f"/World/Downtown/EnterableHighrise/Core/corner_column_{i:02d}", (x, y, shell_height * 0.5), (0.65, 0.65, shell_height), (0.25, 0.28, 0.30), opacity=0.78)

    official_interior: list[str] = []
    for floor_index, z0 in enumerate(floor_levels):
        floor_z = z0 + 0.05
        mid_z = z0 + 1.62
        ceiling_z = z0 + ceiling_height
        _spawn_cuboid(f"/World/Downtown/EnterableHighrise/Floors/slab_{floor_index:02d}", (cx, cy, floor_z), (footprint[0], footprint[1], 0.34), slab, opacity=1.0)
        _spawn_cuboid(f"/World/Downtown/EnterableHighrise/Floors/f{floor_index:02d}_floor_finish", (cx, cy, z0 + 0.28), (footprint[0] - 1.0, footprint[1] - 1.0, 0.05), (0.54, 0.56, 0.52), opacity=0.96)
        _spawn_cuboid(f"/World/Downtown/EnterableHighrise/Floors/ceiling_{floor_index:02d}", (cx, cy, ceiling_z), (footprint[0], footprint[1], 0.16), (0.58, 0.60, 0.58), opacity=0.42)
        for light_index, (lx, ly) in enumerate([(cx - 8.0, cy - 2.0), (cx - 1.0, cy + 1.2), (cx + 6.8, cy - 2.4)]):
            _spawn_cuboid(
                f"/World/Downtown/EnterableHighrise/Lights/f{floor_index:02d}_strip_{light_index:02d}",
                (lx, ly, z0 + ceiling_height - 0.08),
                (3.2, 0.18, 0.05),
                (1.0, 0.95, 0.72),
                opacity=0.82,
                collision=False,
            )
        _spawn_cuboid(f"/World/Downtown/EnterableHighrise/Walls/f{floor_index:02d}_corridor_back", (cx - 2.5, cy + 3.8, mid_z), (21.0, 0.36, 2.9), wall, opacity=0.88)
        _spawn_cuboid(f"/World/Downtown/EnterableHighrise/Walls/f{floor_index:02d}_corridor_front", (cx - 2.5, cy - 5.2, mid_z), (18.0, 0.36, 2.9), wall, opacity=0.86)
        _spawn_cuboid(f"/World/Downtown/EnterableHighrise/Walls/f{floor_index:02d}_room_divider_w", (cx - 8.6, cy - 0.8, mid_z), (0.36, 11.0, 2.9), wall, opacity=0.86)
        _spawn_cuboid(f"/World/Downtown/EnterableHighrise/Walls/f{floor_index:02d}_room_divider_e", (cx + 4.8, cy - 0.5, mid_z), (0.36, 10.4, 2.9), wall, opacity=0.86)
        _spawn_cuboid(f"/World/Downtown/EnterableHighrise/Walls/f{floor_index:02d}_north_room_divider", (cx + 1.8, cy + 8.2, mid_z), (0.36, 6.5, 2.9), wall, opacity=0.84)
        for col_index, (px, py) in enumerate([(cx - 13.0, cy - 9.5), (cx - 13.0, cy + 9.5), (cx + 13.0, cy - 9.5), (cx + 13.0, cy + 9.5), (cx + 0.5, cy + 8.4)]):
            _spawn_cuboid(f"/World/Downtown/EnterableHighrise/Columns/f{floor_index:02d}_column_{col_index:02d}", (px, py, mid_z), (0.45, 0.45, 3.0), (0.30, 0.32, 0.31), opacity=0.98)
        for j, gy in enumerate(np.linspace(cy - 8.5, cy + 8.5, 5)):
            _spawn_cuboid(f"/World/Downtown/EnterableHighrise/Floors/f{floor_index:02d}_floor_tile_y_{j:02d}", (cx, float(gy), z0 + 0.315), (footprint[0] - 2.0, 0.04, 0.02), (0.38, 0.40, 0.38), opacity=0.56)
        for j, gx in enumerate(np.linspace(cx - 12.0, cx + 12.0, 5)):
            _spawn_cuboid(f"/World/Downtown/EnterableHighrise/Floors/f{floor_index:02d}_floor_tile_x_{j:02d}", (float(gx), cy, z0 + 0.32), (0.04, footprint[1] - 2.0, 0.02), (0.38, 0.40, 0.38), opacity=0.56)
        for j, x in enumerate([cx - 5.8, cx + 1.4, cx + 8.2]):
            _spawn_cuboid(f"/World/Downtown/EnterableHighrise/DoorGaps/f{floor_index:02d}_gap_{j:02d}", (x, cy - 5.2, z0 + 1.05), (1.45, 0.40, 2.15), (0.20, 0.30, 0.36), opacity=0.36)

        for j, (asset_name, x, y, yaw, scale) in enumerate([
            ("SM_Floor_6m.usd", cx - 7.0, cy - 6.5, 0.0, 1.25),
            ("SM_Floor_6m.usd", cx + 5.2, cy + 5.5, 90.0, 1.25),
            ("SM_Wall_6m.usd", cx - 3.0, cy + 3.85, 0.0, 1.0),
            ("SM_Wall_3m_door.usd", cx - 5.8, cy - 5.25, 0.0, 1.0),
            ("SM_DoorGlass.usd", cx - 0.8, cy - 11.7, 0.0, 1.2),
            ("SM_TableWorkingDouble.usd", cx - 10.4, cy + 5.8, 25.0, 1.0),
            ("SM_ChairOffice.usd", cx - 8.7, cy + 5.4, 25.0, 1.0),
            ("SM_BookcaseA.usd", cx + 8.5, cy + 7.2, -90.0, 1.0),
            ("SM_Sofa.usd", cx + 8.5, cy - 3.1, 90.0, 1.0),
        ]):
            path = _spawn_usd_optional(
                f"/World/Downtown/EnterableHighrise/OfficialInterior/f{floor_index:02d}_{asset_name.replace('.', '_')}_{j:02d}",
                _office_prop(asset_name),
                translation=(x, y, z0 + 0.12),
                orientation=_yaw_quat_wxyz(yaw),
                scale=(scale, scale, scale),
            )
            if path:
                official_interior.append(path)

    for i, (asset_name, x, y, yaw, z0, scale) in enumerate([
        ("SM_Elevator.usd", cx + 10.4, cy + 5.4, 0.0, 0.0, 1.2),
        ("SM_WallsElevator.usd", cx + 10.4, cy + 5.4, 0.0, 0.0, 1.2),
        ("SM_StairsMain.usd", cx + 10.1, cy - 4.6, 90.0, 0.0, 1.0),
        ("SM_StairsSmall_walls.usd", cx + 10.1, cy - 4.6, 90.0, 4.2, 1.0),
        ("SM_StairsSmall.usd", cx + 10.1, cy - 4.6, 90.0, 8.4, 1.0),
        ("SM_DoorEntrance.usd", cx - 2.0, cy - 12.15, 0.0, 0.0, 1.2),
    ]):
        path = _spawn_usd_optional(
            f"/World/Downtown/EnterableHighrise/VerticalCore/{asset_name.replace('.', '_')}_{i:02d}",
            _office_prop(asset_name),
            translation=(x, y, z0 + 0.12),
            orientation=_yaw_quat_wxyz(yaw),
            scale=(scale, scale, scale),
        )
        if path:
            official_interior.append(path)

    entry_points = [(cx - 8.5, cy - 12.6, 2.0), (cx - 1.8, cy - 12.6, 2.0), (cx + 7.5, cy - 12.0, 2.1)]
    indoor_waypoints = [
        (cx - 8.5, cy - 9.2, 2.0), (cx - 3.4, cy - 6.2, 2.1), (cx + 6.6, cy - 5.4, 2.1),
        (cx + 9.6, cy + 3.6, 2.2), (cx + 9.5, cy + 5.0, 5.8), (cx + 2.0, cy + 5.8, 5.8),
        (cx - 7.8, cy + 2.6, 5.8), (cx - 7.7, cy + 2.7, 10.0), (cx - 1.2, cy - 2.5, 10.0),
        (cx + 6.8, cy - 3.9, 10.0), (cx + 8.6, cy + 6.6, 10.0),
    ]
    targets = [(cx - 10.8, cy + 5.8, 1.15), (cx + 7.3, cy + 7.1, 5.35), (cx - 6.2, cy - 2.2, 9.55), (cx + 8.4, cy - 3.5, 9.55)]
    debug_marker_prims: list[str] = []
    for i, point in enumerate(targets):
        ring_path = f"/World/Downtown/EnterableHighrise/DebugOnlyIndoorTargets/victim_ring_{i:02d}"
        marker_path = f"/World/Downtown/EnterableHighrise/DebugOnlyIndoorTargets/victim_marker_{i:02d}"
        beacon_path = f"/World/Downtown/EnterableHighrise/DebugOnlyIndoorTargets/victim_beacon_{i:02d}"
        _spawn_cylinder(ring_path, (point[0], point[1], point[2] - 0.46), radius=0.42, height=0.08, color=(0.95, 0.10, 0.06), opacity=0.32, collision=False)
        _spawn_cylinder(marker_path, (point[0], point[1], point[2] + 0.55), radius=0.035, height=1.1, color=(0.95, 0.05, 0.02), opacity=0.18, collision=False)
        _spawn_sphere(beacon_path, (point[0], point[1], point[2] + 1.15), 0.18, (1.0, 0.05, 0.02), opacity=0.16, collision=False)
        debug_marker_prims.extend([ring_path, marker_path, beacon_path])

    for i, point in enumerate(entry_points):
        _spawn_cylinder(f"/World/Downtown/EnterableHighrise/EntryBeacons/entry_{i:02d}", (point[0], point[1], 2.5), radius=0.10, height=4.7, color=(0.00, 0.42, 1.0), opacity=0.70)
    _spawn_cuboid("/World/Downtown/EnterableHighrise/AntiOverflightCeilingHint", (cx, cy, 13.8), (footprint[0] + 7.0, footprint[1] + 7.0, 0.08), (0.90, 0.14, 0.10), opacity=0.12)
    return {
        "building_center": [cx, cy, 0.0],
        "building_footprint": [cx, cy, footprint[0], footprint[1]],
        "building_height_m": shell_height,
        "visual_cutaway_for_debug_only": True,
        "closed_indoor_volume_proxy_prims": [
            "/World/Downtown/EnterableHighrise/Core/rear_glass_wall",
            "/World/Downtown/EnterableHighrise/Core/east_glass_wall",
            "/World/Downtown/EnterableHighrise/Core/west_cutaway_column",
            *formal_front_wall_prims,
            "/World/Downtown/EnterableHighrise/Core/debug_cutaway_no_score_plane",
            "/World/Downtown/EnterableHighrise/Core/roof_slab",
        ],
        "formal_front_wall_prims": formal_front_wall_prims,
        "entry_gate_sequence_required": True,
        "target_markers_debug_only": True,
        "formal_sensor_ignores_debug_markers": True,
        "formal_training_should_hide_debug_markers": True,
        "debug_marker_prims": debug_marker_prims,
        "floor_levels_m": floor_levels,
        "floor_slab_thickness_m": 0.34,
        "floor_search_bands_m": [[z0 + 0.55, z0 + ceiling_height - 0.25] for z0 in floor_levels],
        "floor_band_tolerance_m": 0.45,
        "entry_points": entry_points,
        "indoor_waypoints": indoor_waypoints,
        "targets": targets,
        "official_interior_assets": official_interior,
    }


def _spawn_rivermark_layout_family_scene(stage: Any, layout_id: str) -> dict[str, Any]:
    layout_path = (
        EXPERIMENT_ROOT
        / "paper_notes"
        / "t32_rivermark_layout_family_20260712"
        / "layouts"
        / f"{layout_id}.json"
    )
    if not layout_path.is_file():
        raise FileNotFoundError(
            "Build the layout family before Isaac composition: "
            "python scripts/build_t32_rivermark_layout_family.py all"
        )
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    if str(layout.get("layout_id")) != layout_id:
        raise ValueError(f"Layout identity mismatch in {layout_path}")
    if bool(dict(layout.get("stage_contract") or {}).get("live_ready")):
        raise ValueError("Layout MapSpec must not self-declare live readiness")

    _spawn_cuboid(
        "/World/RivermarkLayout/Ground",
        (0.0, 0.0, -0.25),
        (224.0, 224.0, 1.00),
        (0.17, 0.19, 0.19),
        opacity=1.0,
        collision=True,
    )

    def _visual_slab(
        prim_path: str,
        center: tuple[float, float, float],
        desired_size: tuple[float, float, float],
        color: tuple[float, float, float],
    ) -> None:
        _spawn_cuboid(
            prim_path,
            center,
            tuple(2.0 * float(value) for value in desired_size),
            color,
            opacity=1.0,
            collision=False,
        )

    for index, (xmin, xmax, ymin, ymax) in enumerate(layout["corridors_xyxy_m"]):
        _spawn_cuboid(
            f"/World/RivermarkLayout/Roads/corridor_{index:02d}",
            ((float(xmin) + float(xmax)) * 0.5, (float(ymin) + float(ymax)) * 0.5, 0.02),
            (2.0 * (float(xmax) - float(xmin)), 2.0 * (float(ymax) - float(ymin)), 0.08),
            (0.24, 0.25, 0.26),
            opacity=1.0,
            collision=True,
        )
        width_m = float(xmax) - float(xmin)
        height_m = float(ymax) - float(ymin)
        horizontal = width_m >= height_m
        if horizontal:
            center_y = 0.5 * (float(ymin) + float(ymax))
            _visual_slab(
                f"/World/RivermarkLayout/Sidewalks/h_{index:02d}_north",
                (0.0, float(ymax) + 0.85, 0.055),
                (108.0, 1.7, 0.11),
                (0.42, 0.44, 0.43),
            )
            _visual_slab(
                f"/World/RivermarkLayout/Sidewalks/h_{index:02d}_south",
                (0.0, float(ymin) - 0.85, 0.055),
                (108.0, 1.7, 0.11),
                (0.42, 0.44, 0.43),
            )
            _visual_slab(
                f"/World/RivermarkLayout/RoadMarks/h_{index:02d}_median",
                (0.0, center_y, 0.072),
                (104.0, 0.18, 0.025),
                (0.95, 0.68, 0.06),
            )
            for dash_index, x in enumerate(range(-48, 49, 12)):
                for lane_index, y_offset in enumerate((-2.25, 2.25)):
                    _visual_slab(
                        f"/World/RivermarkLayout/RoadMarks/h_{index:02d}_{dash_index:02d}_{lane_index:02d}",
                        (float(x), center_y + y_offset, 0.074),
                        (5.5, 0.13, 0.025),
                        (0.88, 0.88, 0.82),
                    )
        else:
            center_x = 0.5 * (float(xmin) + float(xmax))
            _visual_slab(
                f"/World/RivermarkLayout/Sidewalks/v_{index:02d}_east",
                (float(xmax) + 0.85, 0.0, 0.056),
                (1.7, 108.0, 0.11),
                (0.42, 0.44, 0.43),
            )
            _visual_slab(
                f"/World/RivermarkLayout/Sidewalks/v_{index:02d}_west",
                (float(xmin) - 0.85, 0.0, 0.056),
                (1.7, 108.0, 0.11),
                (0.42, 0.44, 0.43),
            )
            _visual_slab(
                f"/World/RivermarkLayout/RoadMarks/v_{index:02d}_median",
                (center_x, 0.0, 0.073),
                (0.18, 104.0, 0.025),
                (0.95, 0.68, 0.06),
            )
            for dash_index, y in enumerate(range(-48, 49, 12)):
                for lane_index, x_offset in enumerate((-2.25, 2.25)):
                    _visual_slab(
                        f"/World/RivermarkLayout/RoadMarks/v_{index:02d}_{dash_index:02d}_{lane_index:02d}",
                        (center_x + x_offset, float(y), 0.075),
                        (0.13, 5.5, 0.025),
                        (0.88, 0.88, 0.82),
                    )
    for index, (xmin, xmax, ymin, ymax) in enumerate(layout["open_areas_xyxy_m"]):
        _visual_slab(
            f"/World/RivermarkLayout/OpenAreas/plaza_{index:02d}",
            (
                0.5 * (float(xmin) + float(xmax)),
                0.5 * (float(ymin) + float(ymax)),
                0.045,
            ),
            (float(xmax) - float(xmin), float(ymax) - float(ymin), 0.09),
            (0.34, 0.37, 0.36),
        )
    visual_refs: list[str] = []
    collision_proxies: list[str] = []
    for row in layout["buildings"]:
        building_id = str(row["building_id"])
        asset_path = _assert_asset(Path(str(row["asset_path"])))
        visual_refs.append(
            _spawn_usd(
                f"/World/RivermarkLayout/VisualBuildings/{building_id}",
                asset_path,
                translation=(float(row["x"]), float(row["y"]), 0.0),
                orientation=_yaw_quat_wxyz(float(row["yaw_deg"])),
                scale=tuple(float(value) for value in row["visual_scale_xyz"]),
            )
        )
        proxy_path = f"/World/RivermarkLayout/CollisionProxies/{building_id}_aabb"
        aabb = [float(value) for value in row["aabb_xyxy_m"]]
        proxy_width_m = float(aabb[1] - aabb[0])
        proxy_depth_m = float(aabb[3] - aabb[2])
        # _spawn_cuboid's historical convention halves the supplied extent.
        # Compensate locally so MapSpec collision bounds and final USD agree.
        _spawn_cuboid(
            proxy_path,
            (float(row["x"]), float(row["y"]), float(row["height_m"]) * 0.5),
            (2.0 * proxy_width_m, 2.0 * proxy_depth_m, 2.0 * float(row["height_m"])),
            (0.34, 0.37, 0.40),
            opacity=0.14,
            collision=True,
        )
        UsdGeom.Imageable(stage.GetPrimAtPath(proxy_path)).MakeInvisible()
        collision_proxies.append(proxy_path)
    drone_starts = [tuple(float(value) for value in row) for row in layout["drone_starts_xyz_m"]]
    _spawn_drones(drone_starts, scale=(6.0, 6.0, 6.0))
    _spawn_search_region_outline("/World/Mission/SearchRegion", (0.0, 0.0, 0.18), (108.0, 108.0, 0.14))
    return {
        "layout_id": layout_id,
        "layout_hash": str(layout["layout_hash"]),
        "layout_json": str(layout_path),
        "layout_split_role": str(layout["split_role"]),
        "drone_starts": drone_starts,
        "region": [-54.0, 54.0, -54.0, 54.0],
        "search_volume_bounds_m": [-54.0, 54.0, -54.0, 54.0, 0.0, 30.0],
        "formal_scoring_volume_m": [-54.0, 54.0, -54.0, 54.0, 0.0, 30.0],
        "map_extent_contract": {
            "layout_extent_m": [108.0, 108.0],
            "rivermark_reference_scoring_extent_m": [92.0, 92.0],
            "layout_not_smaller_than_reference": True,
        },
        "visual_building_references": visual_refs,
        "collision_proxy_prims": collision_proxies,
        "target_pool_size": len(layout["public_candidate_pool_xyz_m"]),
        "target_manifest_rule": layout["target_manifest_rule"],
        "live_validation": {
            "final_stage_bounds_extracted": False,
            "target_reachability_visibility_audited": False,
            "contact_trajectory_visual_guard_passed": False,
            "human_video_no_interpenetration_verified": False,
            "live_ready": False,
        },
        "intended_use": "layout_composition_and_live_validation_only_not_formal_training",
    }


def _spawn_downtown_highrise_scene(stage: Any) -> dict[str, Any]:
    road_report = _spawn_downtown_roads_and_assets(stage)
    skyline_report = _spawn_downtown_skyline(stage)
    highrise_report = _spawn_enterable_highrise(stage)

    drone_starts = [(-66.0, -56.0, 2.4), (-60.5, -51.5, 2.4), (-55.0, -57.0, 2.5), (-49.5, -52.0, 2.5)]
    street_waypoints = [(-53.0, -46.0, 4.0), (-38.0, -40.5, 4.2), (-24.0, -33.0, 3.8), (-9.0, -28.0, 3.0), (0.5, -24.0, 2.6)]
    waypoints = [*street_waypoints, *highrise_report["entry_points"], *highrise_report["indoor_waypoints"]]

    _spawn_search_region_outline("/World/Mission/SearchRegion", (0.0, -3.0, 0.18), (165.0, 135.0, 0.14))
    _spawn_drones(drone_starts, scale=(5.0, 5.0, 5.0))
    _spawn_waypoints(waypoints)
    reference_route = [drone_starts[0], *waypoints, highrise_report["targets"][2]]
    _spawn_route_curve(reference_route, path="/World/Mission/ReferenceRoute")
    _spawn_route_tubes(reference_route)

    # Tight route cues at the building entrance keep the task visibly indoor.
    for i, point in enumerate(highrise_report["entry_points"]):
        _spawn_sphere(f"/World/Mission/IndoorEntryPoints/entry_sphere_{i:02d}", point, 0.30, (0.00, 0.45, 1.0))
    for i, point in enumerate(highrise_report["indoor_waypoints"]):
        _spawn_sphere(f"/World/Mission/IndoorRoute/small_wp_{i:02d}", point, 0.16, (1.0, 0.62, 0.04))

    return {
        "drone_starts": drone_starts,
        "targets": highrise_report["targets"],
        "waypoints": waypoints,
        "entry_points": highrise_report["entry_points"],
        "indoor_waypoints": highrise_report["indoor_waypoints"],
        "region": [0.0, -3.0, 165.0, 135.0],
        "task_type": "downtown_highrise_indoor_search_rescue",
        "scene_family": "urban_indoor_high_fidelity",
        "requires_building_entry": True,
        "overflight_forbidden": True,
        "targets_inside_building": True,
        "altitude_ceiling_m": 13.5,
        "street_canyon_altitude_ceiling_m": 7.0,
        "indoor_altitude_ceiling_m": 3.2,
        "terrain_surface_z_m": road_report["terrain_surface_z_m"],
        "street_surface_z_m": road_report["street_surface_z_m"],
        "foundation_half_extent_x_m": road_report["foundation_half_extent_x_m"],
        "foundation_half_extent_y_m": road_report["foundation_half_extent_y_m"],
        "physical_ground_prims": road_report["physical_ground_prims"],
        "collision_prim_estimate": int(road_report["collision_prim_estimate"]) + 260,
        "grounding_version": road_report["grounding_version"],
        "surrounding_terrain_half_extent_x_m": road_report["surrounding_terrain_half_extent_x_m"],
        "surrounding_terrain_half_extent_y_m": road_report["surrounding_terrain_half_extent_y_m"],
        "search_volume_bounds_m": [-84.0, 84.0, -72.0, 66.0, 0.12, 13.5],
        "formal_scoring_volume_m": [-84.0, 84.0, -72.0, 66.0, 0.12, 13.5],
        "building_height_m": highrise_report["building_height_m"],
        "building_footprint": highrise_report["building_footprint"],
        "visual_cutaway_for_debug_only": highrise_report["visual_cutaway_for_debug_only"],
        "closed_indoor_volume_proxy_prims": highrise_report["closed_indoor_volume_proxy_prims"],
        "formal_front_wall_prims": highrise_report["formal_front_wall_prims"],
        "entry_gate_sequence_required": highrise_report["entry_gate_sequence_required"],
        "target_markers_debug_only": highrise_report["target_markers_debug_only"],
        "formal_sensor_ignores_debug_markers": highrise_report["formal_sensor_ignores_debug_markers"],
        "formal_training_should_hide_debug_markers": highrise_report["formal_training_should_hide_debug_markers"],
        "debug_marker_prims": highrise_report["debug_marker_prims"],
        "target_credit_requires": [
            "inside_formal_scoring_volume",
            "entry_gate_sequence_before_indoor_target_credit",
            "minimum_indoor_waypoint_fraction",
            "floor_band_match_for_target_floor",
            "no_window_or_cutaway_line_of_sight_credit",
            "debug_target_markers_not_sensor_observations",
        ],
        "floor_levels_m": highrise_report["floor_levels_m"],
        "floor_search_bands_m": highrise_report["floor_search_bands_m"],
        "floor_band_tolerance_m": highrise_report["floor_band_tolerance_m"],
        "route_constraint": "street_canyon_to_multi_floor_indoor_search",
        "anti_shortcut": "Targets are inside the enterable tower; roof overflight is scored as a violation proxy.",
        "anti_exploit_rules": {
            "grounded_city_base_required": True,
            "trajectory_must_remain_inside_search_region": True,
            "must_reach_entry_before_scoring_indoor_targets": True,
            "target_credit_requires_indoor_waypoint_coverage": True,
            "roof_or_high_altitude_pass_does_not_score_targets": True,
            "window_hover_without_entry_is_violation": True,
            "cutaway_visibility_without_entry_is_violation": True,
            "outside_boundary_detour_is_violation": True,
            "formal_scoring_volume_enforced": True,
            "floor_band_deviation_is_violation": True,
            "line_of_sight_to_indoor_target_without_entry_does_not_score": True,
            "visual_cutaway_is_debug_only_not_a_valid_entry": True,
            "debug_mission_markers_do_not_score": True,
            "formal_sensor_must_ignore_debug_markers": True,
            "minimum_street_canyon_waypoint_fraction": 0.45,
            "minimum_indoor_waypoint_fraction_for_success": 0.62,
            "minimum_floor_transition_count": 2,
            "score_penalties": {
                "overflight_violation_proxy": 0.26,
                "missing_entry_compliance": 0.18,
                "missing_indoor_coverage": 0.20,
                "window_hover_exploit_proxy": 0.16,
                "boundary_bypass_risk": 0.12,
                "floor_band_violation_proxy": 0.10
            }
        },
        "vehicle_count": road_report["vehicle_count"],
        "vehicle_proxy_count": road_report["vehicle_proxy_count"],
        "vehicle_assets": road_report["vehicle_assets"],
        "official_vehicle_refs": road_report["official_vehicle_refs"],
        "official_skyline_assets": skyline_report["official_skyline_assets"],
        "disabled_plate_assets_due_to_grounding": skyline_report["disabled_plate_assets_due_to_grounding"],
        "official_interior_assets": highrise_report["official_interior_assets"],
    }


def _spawn_low_profile_route(points: list[tuple[float, float, float]], *, path: str, color: tuple[float, float, float], width: float = 0.055) -> None:
    if len(points) < 2:
        return
    stage = omni.usd.get_context().get_stage()
    curve = UsdGeom.BasisCurves.Define(stage, path)
    curve.CreateTypeAttr("linear")
    curve.CreateCurveVertexCountsAttr([len(points)])
    curve.CreatePointsAttr([Gf.Vec3f(float(x), float(y), float(z)) for x, y, z in points])
    curve.CreateWidthsAttr([float(width)])
    curve.CreateDisplayColorAttr([Gf.Vec3f(*[float(c) for c in color])])
    mat = _make_material(stage, _safe_material_name(path, color, 1.0), color, 1.0)
    UsdShade.MaterialBindingAPI(curve.GetPrim()).Bind(mat)


def _spawn_official_scene_mission_markers(
    *,
    starts: list[tuple[float, float, float]],
    waypoints: list[tuple[float, float, float]],
    entry_points: list[tuple[float, float, float]],
    targets: list[tuple[float, float, float]],
) -> None:
    _spawn_drones(starts, scale=(0.12, 0.12, 0.12))
    _spawn_low_profile_route([starts[0], *waypoints], path="/World/Mission/LowAltitudeReferenceRoute", color=(1.0, 0.52, 0.02), width=0.075)
    for i, point in enumerate(waypoints):
        _spawn_sphere(f"/World/Mission/OfficialRoute/wp_{i:02d}", point, 0.13, (1.0, 0.58, 0.04))
    for i, point in enumerate(entry_points):
        _spawn_cylinder(
            f"/World/Mission/OfficialEntry/entry_{i:02d}",
            (point[0], point[1], point[2] + 0.80),
            radius=0.055,
            height=1.6,
            color=(0.0, 0.42, 1.0),
            opacity=0.62,
        )
        _spawn_sphere(f"/World/Mission/OfficialEntry/entry_top_{i:02d}", (point[0], point[1], point[2] + 1.75), 0.20, (0.0, 0.42, 1.0))
    for i, point in enumerate(targets):
        _spawn_cylinder(
            f"/World/Mission/OfficialTargets/target_ring_{i:02d}",
            (point[0], point[1], point[2] - 0.18),
            radius=0.28,
            height=0.035,
            color=(0.95, 0.05, 0.02),
            opacity=0.58,
        )
        _spawn_cylinder(
            f"/World/Mission/OfficialTargets/target_pin_{i:02d}",
            (point[0], point[1], point[2] + 0.42),
            radius=0.025,
            height=1.1,
            color=(0.95, 0.05, 0.02),
            opacity=0.62,
        )
        _spawn_sphere(f"/World/Mission/OfficialTargets/target_beacon_{i:02d}", (point[0], point[1], point[2] + 1.12), 0.16, (1.0, 0.05, 0.02))


def _official_aeco_task_manifest(
    *,
    asset_name: str,
    asset_path: Path,
    official_reference_prim: str,
    starts: list[tuple[float, float, float]],
    waypoints: list[tuple[float, float, float]],
    entry_points: list[tuple[float, float, float]],
    indoor_waypoints: list[tuple[float, float, float]],
    targets: list[tuple[float, float, float]],
    region: list[float],
    task_type: str,
    altitude_ceiling_m: float,
    street_canyon_altitude_ceiling_m: float,
    indoor_altitude_ceiling_m: float,
    floor_levels_m: list[float],
    floor_search_bands_m: list[list[float]],
    min_indoor_fraction: float,
    min_floor_transitions: int,
) -> dict[str, Any]:
    return {
        "drone_starts": starts,
        "targets": targets,
        "waypoints": waypoints,
        "entry_points": entry_points,
        "indoor_waypoints": indoor_waypoints,
        "region": region,
        "task_type": task_type,
        "scene_family": "official_downloaded_aeco_indoor_high_fidelity",
        "official_downloaded_asset": True,
        "official_asset_name": asset_name,
        "official_asset_usd": str(asset_path),
        "official_reference_prim": official_reference_prim,
        "official_asset_scale_to_meters": 0.01,
        "requires_building_entry": True,
        "overflight_forbidden": True,
        "targets_inside_building": True,
        "altitude_ceiling_m": altitude_ceiling_m,
        "street_canyon_altitude_ceiling_m": street_canyon_altitude_ceiling_m,
        "indoor_altitude_ceiling_m": indoor_altitude_ceiling_m,
        "terrain_surface_z_m": 0.0,
        "street_surface_z_m": 0.0,
        "floor_levels_m": floor_levels_m,
        "floor_search_bands_m": floor_search_bands_m,
        "floor_band_tolerance_m": 0.42,
        "route_constraint": "low_altitude_entry_first_indoor_search",
        "anti_shortcut": "Targets are only credited after a building entry point and indoor waypoints are reached; over-roof or window-hover shortcuts are penalized.",
        "anti_exploit_rules": {
            "downloaded_official_scene_required": True,
            "trajectory_must_remain_inside_search_region": True,
            "must_reach_entry_before_scoring_indoor_targets": True,
            "target_credit_requires_indoor_waypoint_coverage": True,
            "roof_or_high_altitude_pass_does_not_score_targets": True,
            "window_hover_without_entry_is_violation": True,
            "floor_band_deviation_is_violation": True,
            "line_of_sight_to_indoor_target_without_entry_does_not_score": True,
            "minimum_street_canyon_waypoint_fraction": 0.50,
            "minimum_indoor_waypoint_fraction_for_success": float(min_indoor_fraction),
            "minimum_floor_transition_count": int(min_floor_transitions),
            "score_penalties": {
                "overflight_violation_proxy": 0.30,
                "missing_entry_compliance": 0.20,
                "missing_indoor_coverage": 0.22,
                "window_hover_exploit_proxy": 0.16,
                "floor_band_violation_proxy": 0.12,
            },
        },
    }


def _spawn_official_citytower_scene(stage: Any) -> dict[str, Any]:
    official_prim = _spawn_official_downloaded_scene("/World/OfficialDownloadedScene/CityTower", AECO_CITYTOWER_WORLD)
    _add_official_scene_rescue_lights(stage, center=(18.0, 119.0, 4.0))
    starts = [(4.0, 103.0, 2.3), (8.0, 100.5, 2.3), (12.0, 103.8, 2.4), (15.5, 101.2, 2.4)]
    street_waypoints = [(8.5, 108.5, 3.0), (12.5, 113.5, 3.0), (16.5, 118.0, 2.7)]
    entry_points = [(18.2, 122.0, 2.1), (22.0, 121.4, 2.1)]
    indoor_waypoints = [(20.5, 124.0, 2.2), (24.5, 126.6, 4.8), (25.5, 130.5, 7.5), (20.2, 132.6, 10.5), (15.8, 128.0, 12.2)]
    targets = [(24.0, 126.0, 2.2), (26.0, 130.2, 7.5), (16.8, 128.8, 12.2)]
    waypoints = [*street_waypoints, *entry_points, *indoor_waypoints]
    _spawn_search_region_outline("/World/Mission/SearchRegion", (17.0, 117.0, 0.16), (58.0, 66.0, 0.10))
    _spawn_official_scene_mission_markers(starts=starts, waypoints=waypoints, entry_points=entry_points, targets=targets)
    return _official_aeco_task_manifest(
        asset_name="NVIDIA AECO City Tower Demo Pack",
        asset_path=AECO_CITYTOWER_WORLD,
        official_reference_prim=official_prim,
        starts=starts,
        waypoints=waypoints,
        entry_points=entry_points,
        indoor_waypoints=indoor_waypoints,
        targets=targets,
        region=[17.0, 117.0, 58.0, 66.0],
        task_type="official_citytower_low_altitude_indoor_search_rescue",
        altitude_ceiling_m=15.0,
        street_canyon_altitude_ceiling_m=6.0,
        indoor_altitude_ceiling_m=3.2,
        floor_levels_m=[1.7, 4.6, 7.5, 10.5, 12.5],
        floor_search_bands_m=[[1.4, 3.2], [4.3, 6.0], [7.2, 9.0], [10.2, 11.8], [12.2, 14.0]],
        min_indoor_fraction=0.66,
        min_floor_transitions=2,
    )


def _spawn_official_brownstone_scene(stage: Any) -> dict[str, Any]:
    official_prim = _spawn_official_downloaded_scene("/World/OfficialDownloadedScene/Brownstone", AECO_BROWNSTONE_WORLD)
    _add_official_scene_rescue_lights(stage, center=(-53.0, -12.5, 3.0))
    starts = [(-67.0, -22.0, 1.7), (-63.5, -23.5, 1.7), (-60.0, -21.5, 1.7), (-56.5, -23.0, 1.7)]
    street_waypoints = [(-63.0, -19.5, 2.0), (-59.2, -17.0, 2.0), (-55.8, -15.3, 1.8)]
    entry_points = [(-53.0, -14.2, 1.55)]
    indoor_waypoints = [(-51.2, -12.0, 1.6), (-48.0, -8.6, 1.6), (-49.6, -7.8, 4.5), (-53.8, -8.6, 4.6), (-52.0, -11.0, 7.4), (-48.8, -10.2, 7.5)]
    targets = [(-47.8, -8.2, 1.6), (-54.0, -8.0, 4.6), (-49.2, -10.4, 7.5)]
    waypoints = [*street_waypoints, *entry_points, *indoor_waypoints]
    _spawn_search_region_outline("/World/Mission/SearchRegion", (-54.0, -12.0, 0.15), (34.0, 30.0, 0.10))
    _spawn_official_scene_mission_markers(starts=starts, waypoints=waypoints, entry_points=entry_points, targets=targets)
    return _official_aeco_task_manifest(
        asset_name="NVIDIA AECO Architectural Brownstone Demo Pack",
        asset_path=AECO_BROWNSTONE_WORLD,
        official_reference_prim=official_prim,
        starts=starts,
        waypoints=waypoints,
        entry_points=entry_points,
        indoor_waypoints=indoor_waypoints,
        targets=targets,
        region=[-54.0, -12.0, 34.0, 30.0],
        task_type="official_brownstone_multi_floor_indoor_search_rescue",
        altitude_ceiling_m=9.0,
        street_canyon_altitude_ceiling_m=4.2,
        indoor_altitude_ceiling_m=2.8,
        floor_levels_m=[1.3, 4.2, 7.1],
        floor_search_bands_m=[[1.0, 2.8], [3.9, 5.6], [6.8, 8.4]],
        min_indoor_fraction=0.70,
        min_floor_transitions=2,
    )


def _spawn_official_restaurant_scene(stage: Any) -> dict[str, Any]:
    official_prim = _spawn_official_downloaded_scene("/World/OfficialDownloadedScene/Restaurant", AECO_RESTAURANT_WORLD)
    _add_official_scene_rescue_lights(stage, center=(15.0, 8.0, 2.0))
    starts = [(24.0, 23.0, 1.55), (21.0, 24.5, 1.55), (18.0, 22.5, 1.55), (15.0, 24.0, 1.55)]
    street_waypoints = [(22.0, 19.0, 1.8), (18.0, 15.2, 1.8), (13.0, 10.5, 1.65)]
    entry_points = [(8.2, 5.8, 1.45)]
    indoor_waypoints = [(4.0, 3.0, 1.45), (0.7, 2.4, 1.45), (6.5, 1.0, 1.45), (18.0, -0.8, 1.45), (28.0, 14.0, 1.45)]
    targets = [(0.8, 2.3, 1.45), (18.0, -0.9, 1.45), (29.5, 14.5, 1.45)]
    waypoints = [*street_waypoints, *entry_points, *indoor_waypoints]
    _spawn_search_region_outline("/World/Mission/SearchRegion", (14.0, 8.0, 0.13), (48.0, 36.0, 0.10))
    _spawn_official_scene_mission_markers(starts=starts, waypoints=waypoints, entry_points=entry_points, targets=targets)
    return _official_aeco_task_manifest(
        asset_name="NVIDIA AECO Restaurant Demo Pack",
        asset_path=AECO_RESTAURANT_WORLD,
        official_reference_prim=official_prim,
        starts=starts,
        waypoints=waypoints,
        entry_points=entry_points,
        indoor_waypoints=indoor_waypoints,
        targets=targets,
        region=[14.0, 8.0, 48.0, 36.0],
        task_type="official_restaurant_close_quarters_indoor_search_rescue",
        altitude_ceiling_m=4.6,
        street_canyon_altitude_ceiling_m=3.2,
        indoor_altitude_ceiling_m=2.3,
        floor_levels_m=[1.2],
        floor_search_bands_m=[[0.9, 2.6]],
        min_indoor_fraction=0.78,
        min_floor_transitions=0,
    )


def _forest_ground_height(x: float, y: float) -> float:
    return 0.45 * math.sin(float(x) * 0.075) + 0.34 * math.cos(float(y) * 0.055) + 0.22 * math.sin((float(x) + float(y)) * 0.045)


def _spawn_asset_tree_cluster(points: list[tuple[float, float, float]], *, render_external_usd: bool = False) -> list[str]:
    paths = []
    for i, (x, y, scale_mul) in enumerate(points):
        asset_path, asset_scale = TREE_ASSETS[i % len(TREE_ASSETS)]
        base_z = _forest_ground_height(x, y)
        prim_path = f"/World/ForestAssetTrees/tree_usd_{i:03d}"
        if render_external_usd and asset_path.exists():
            scale = tuple(float(v) * float(scale_mul) for v in asset_scale)
            _spawn_usd(
                prim_path,
                asset_path,
                translation=(float(x), float(y), float(base_z)),
                orientation=TREE_ORIENTATION_WXYZ,
                scale=scale,
            )
            paths.append(prim_path)

        # A lightweight proxy canopy keeps dense vegetation legible in overview
        # renders even when USD plant materials are slow to resolve.
        height = 4.0 + 0.8 * (i % 4) + 0.35 * scale_mul
        _spawn_cylinder(
            f"/World/ForestProxyTrees/tree_{i:03d}_trunk",
            (float(x), float(y), float(base_z + height * 0.42)),
            radius=0.20 + 0.03 * (i % 3),
            height=height,
            color=(0.31, 0.19, 0.10),
            opacity=0.80,
        )
        _spawn_sphere(
            f"/World/ForestProxyTrees/tree_{i:03d}_canopy",
            (float(x), float(y), float(base_z + height + 0.90)),
            1.55 + 0.26 * (i % 4) + 0.20 * scale_mul,
            (0.06, 0.30 + 0.03 * (i % 3), 0.12),
        )
    return paths


def _spawn_mountain_forest_scene(stage: Any) -> dict[str, Any]:
    rough_plane_usd = ENV_ROOT / "Terrains" / "rough_plane.usd"
    slope_usd = ENV_ROOT / "Terrains" / "slope.usd"

    forest_floor_mat = _make_material(stage, "ForestFloorMoss", (0.10, 0.22, 0.10), 1.0)
    slope_mat = _make_material(stage, "ForestSlopeSoil", (0.24, 0.21, 0.13), 1.0)
    _add_ground(stage, center=(0.0, 0.0), size=(128.0, 104.0), color=(0.13, 0.24, 0.12))
    if rough_plane_usd.exists():
        _spawn_usd(
            "/World/Terrain/RoughPlane",
            rough_plane_usd,
            translation=(0.0, 0.0, 0.02),
            orientation=_yaw_quat_wxyz(0.0),
            scale=(9.5, 9.5, 1.0),
        )
        _bind_material_recursive("/World/Terrain/RoughPlane", forest_floor_mat)
    if slope_usd.exists():
        slope_specs = [
            ("/World/Terrain/SlopeNorth", (-38.0, 34.0, 0.05), 26.0, (4.2, 2.3, 1.0)),
            ("/World/Terrain/SlopeEast", (43.0, 5.0, 0.05), -62.0, (3.8, 2.2, 1.0)),
            ("/World/Terrain/SlopeSouth", (8.0, -39.0, 0.05), 14.0, (4.0, 2.5, 1.0)),
        ]
        for prim_path, xyz, yaw, scale in slope_specs:
            _spawn_usd(prim_path, slope_usd, translation=xyz, orientation=_yaw_quat_wxyz(yaw), scale=scale)
            _bind_material_recursive(prim_path, slope_mat)

    # Ridge and ravine proxies create occlusion structure for UAV line-of-sight
    # search without relying on one opaque monolithic terrain mesh.
    ridge_specs = [
        ("/World/Terrain/Ridges/ridge_west", (-43.0, 4.0, 2.0), (8.0, 72.0, 4.0), (0.26, 0.31, 0.23)),
        ("/World/Terrain/Ridges/ridge_north", (-4.0, 36.0, 1.65), (74.0, 7.0, 3.3), (0.23, 0.29, 0.21)),
        ("/World/Terrain/Ridges/ridge_south", (28.0, -34.0, 1.55), (62.0, 7.0, 3.1), (0.25, 0.28, 0.20)),
        ("/World/Terrain/Ridges/ridge_east", (49.0, -6.0, 1.9), (7.0, 64.0, 3.8), (0.24, 0.30, 0.22)),
    ]
    for path, xyz, size, color in ridge_specs:
        _spawn_cuboid(path, xyz, size, color, opacity=0.92)
    for i, (x, y, sx, sy, color) in enumerate([
        (-32.0, -27.0, 29.0, 17.0, (0.17, 0.29, 0.12)),
        (18.0, -22.0, 34.0, 15.0, (0.20, 0.25, 0.12)),
        (-18.0, 18.0, 31.0, 18.0, (0.12, 0.31, 0.14)),
        (34.0, 24.0, 28.0, 16.0, (0.16, 0.28, 0.13)),
        (5.0, 4.0, 28.0, 12.0, (0.25, 0.18, 0.10)),
    ]):
        _spawn_cuboid(f"/World/Terrain/ForestFloorPatches/patch_{i:02d}", (x, y, 0.06), (sx, sy, 0.04), color, opacity=0.96)

    # Keep a visible valley/corridor open while placing dense vegetation on both
    # sides, so the screenshot reads as a navigable search problem.
    tree_points: list[tuple[float, float, float]] = []
    for row in range(8):
        for col in range(14):
            x = -58.0 + col * 8.9 + ((row * 17 + col * 7) % 5 - 2) * 0.75
            y = -44.0 + row * 12.8 + ((row * 11 + col * 5) % 7 - 3) * 0.55
            corridor_center = 0.42 * x - 5.0
            if abs(y - corridor_center) < 6.6 and -44.0 < x < 48.0:
                continue
            scale_mul = 0.75 + 0.08 * ((row + col) % 5)
            tree_points.append((x, y, scale_mul))
    tree_refs = _spawn_asset_tree_cluster(tree_points, render_external_usd=bool(args_cli.render_external_tree_usd))

    drone_starts = [(-52.0, -43.0, 8.5), (-48.0, -47.0, 9.2), (-44.0, -43.0, 8.8), (-40.0, -47.0, 9.4)]
    waypoints = [
        (-43.0, -35.0, 9.5),
        (-34.0, -25.0, 10.2),
        (-24.0, -15.0, 11.0),
        (-12.0, -8.0, 11.5),
        (0.0, -2.0, 12.0),
        (13.0, 4.0, 11.7),
        (27.0, 12.0, 11.2),
        (39.0, 23.0, 10.5),
        (29.0, 34.0, 10.7),
        (6.0, 26.0, 12.0),
        (-18.0, 18.0, 11.3),
    ]
    targets = [(-27.0, 12.0, 0.75), (37.0, 24.0, 0.75), (22.0, -25.0, 0.75), (-5.0, 32.0, 0.75)]

    _spawn_search_region_outline("/World/Mission/SearchRegion", (0.0, -1.5, 0.18), (112.0, 90.0, 0.14))
    _spawn_drones(drone_starts, scale=(6.0, 6.0, 6.0))
    _spawn_waypoints(waypoints)
    reference_route = [drone_starts[0], *waypoints, targets[1]]
    _spawn_route_curve(reference_route, path="/World/Mission/ReferenceRoute")
    _spawn_route_tubes(reference_route)
    _spawn_targets(targets)

    # Large-scale SAR markers survive wide-angle overview renders.
    for i, point in enumerate(targets):
        x, y, _z = point
        ground_z = _forest_ground_height(x, y)
        _spawn_cylinder(f"/World/Mission/ForestScaleTargets/tall_red_column_{i:02d}", (x, y, ground_z + 4.6), radius=0.13, height=7.0, color=(1.0, 0.03, 0.02), opacity=0.42)
        _spawn_sphere(f"/World/Mission/ForestScaleTargets/large_red_top_{i:02d}", (x, y, ground_z + 8.35), 0.48, (1.0, 0.03, 0.02))
    lifted_route = [(float(x), float(y), max(float(z), 13.0)) for x, y, z in reference_route]
    for i, (x, y, z) in enumerate(lifted_route):
        _spawn_sphere(f"/World/Mission/ForestScaleRoute/large_wp_{i:02d}", (x, y, z), 0.42, (1.0, 0.55, 0.0))
    for i, (start, end) in enumerate(zip(lifted_route[:-1], lifted_route[1:])):
        delta = np.asarray(end, dtype=float) - np.asarray(start, dtype=float)
        length = float(np.linalg.norm(delta))
        if length > 1.0e-6:
            center = (np.asarray(start, dtype=float) + np.asarray(end, dtype=float)) * 0.5
            _spawn_cylinder(
                f"/World/Mission/ForestScaleRoute/thick_segment_{i:02d}",
                (float(center[0]), float(center[1]), float(center[2])),
                radius=0.10,
                height=length,
                color=(1.0, 0.55, 0.0),
                opacity=0.44,
                orientation=_quat_from_z_to_vector(delta),
            )

    for i, point in enumerate(drone_starts):
        _spawn_cylinder(f"/World/Mission/LaunchBeacons/start_column_{i:02d}", (point[0], point[1], 4.5), radius=0.11, height=6.0, color=(0.00, 0.90, 0.28), opacity=0.44)
        _spawn_sphere(f"/World/Mission/LaunchBeacons/start_top_{i:02d}", (point[0], point[1], 7.7), 0.34, (0.00, 0.90, 0.28))
    for i, (x, y, size) in enumerate([(-18.0, -25.0, 8.0), (11.0, -11.0, 9.0), (30.0, 6.0, 8.5), (-33.0, 25.0, 7.0)]):
        _spawn_cuboid(f"/World/Mission/CanopyOcclusionZones/canopy_zone_{i:02d}", (x, y, 7.4), (size, size * 0.72, 0.22), (0.03, 0.20, 0.08), opacity=0.55)

    return {
        "drone_starts": drone_starts,
        "targets": targets,
        "waypoints": waypoints,
        "region": [0.0, -1.5, 112.0, 90.0],
        "terrain_usd": str(rough_plane_usd),
        "slope_usd": str(slope_usd),
        "tree_assets_used": [str(path) for path, _scale in TREE_ASSETS if path.exists()],
        "tree_proxy_count": len(tree_points),
        "external_tree_usd_rendered": bool(args_cli.render_external_tree_usd),
        "tree_reference_count": len(tree_refs),
        "task_type": "large_mountain_forest_search_rescue",
    }


def _normalize(vec: np.ndarray, fallback: tuple[float, float, float]) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1.0e-9:
        return np.asarray(fallback, dtype=float)
    return vec / norm


def _matrix_to_quat_wxyz(matrix: np.ndarray) -> tuple[float, float, float, float]:
    m = np.asarray(matrix, dtype=float)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    quat = np.asarray([w, x, y, z], dtype=float)
    quat /= max(float(np.linalg.norm(quat)), 1.0e-9)
    return tuple(float(v) for v in quat)


def _look_at_quat_wxyz(eye: tuple[float, float, float], target: tuple[float, float, float]) -> tuple[float, float, float, float]:
    eye_np = np.asarray(eye, dtype=float)
    target_np = np.asarray(target, dtype=float)
    forward = _normalize(target_np - eye_np, (0.0, 0.0, -1.0))
    up_ref = np.asarray((0.0, 0.0, 1.0), dtype=float)
    right = np.cross(forward, up_ref)
    if float(np.linalg.norm(right)) < 1.0e-7:
        up_ref = np.asarray((0.0, 1.0, 0.0), dtype=float)
        right = np.cross(forward, up_ref)
    right = _normalize(right, (1.0, 0.0, 0.0))
    up = _normalize(np.cross(right, forward), (0.0, 0.0, 1.0))
    backward = -forward
    matrix = np.array(
        [
            [right[0], up[0], backward[0]],
            [right[1], up[1], backward[1]],
            [right[2], up[2], backward[2]],
        ],
        dtype=float,
    )
    return _matrix_to_quat_wxyz(matrix)


def _configure_camera(stage: Any, camera: CameraSpec, camera_path: str = "/World/InspectionCamera") -> None:
    cam = UsdGeom.Camera.Define(stage, camera_path)
    cam.CreateFocalLengthAttr(float(camera.focal_length))
    cam.CreateHorizontalApertureAttr(28.0)
    cam.CreateVerticalApertureAttr(18.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 10000.0))
    try:
        from isaacsim.core.utils.viewports import set_camera_view

        set_camera_view(
            eye=np.asarray(camera.eye, dtype=float),
            target=np.asarray(camera.target, dtype=float),
            camera_prim_path=camera_path,
        )
    except Exception:
        _set_transform(cam.GetPrim(), translation=camera.eye, orientation=_look_at_quat_wxyz(camera.eye, camera.target))


def _set_builtin_perspective_camera(camera: CameraSpec, camera_path: str = "/OmniverseKit_Persp") -> str:
    from isaacsim.core.utils.viewports import set_camera_view

    set_camera_view(eye=np.asarray(camera.eye, dtype=float), target=np.asarray(camera.target, dtype=float), camera_prim_path=camera_path)
    return camera_path


def _capture_viewport_png(png_path: Path, resolution: tuple[int, int], warmup_frames: int) -> dict[str, Any]:
    import carb
    import omni.renderer_capture

    settings = carb.settings.get_settings()
    settings.set("/app/renderer/resolution/width", int(resolution[0]))
    settings.set("/app/renderer/resolution/height", int(resolution[1]))
    try:
        from omni.kit.viewport.utility import get_active_viewport

        viewport = get_active_viewport()
        if viewport is not None:
            viewport.set_texture_resolution((int(resolution[0]), int(resolution[1])))
    except Exception as exc:
        print(f"warning: failed to set active viewport resolution: {exc}", file=sys.stderr)

    for _ in range(max(1, int(warmup_frames))):
        simulation_app.update()

    png_path.parent.mkdir(parents=True, exist_ok=True)
    if png_path.exists():
        png_path.unlink()
    renderer = omni.renderer_capture.acquire_renderer_capture_interface()
    renderer.capture_next_frame_swapchain(str(png_path))
    deadline = time.monotonic() + 12.0
    while time.monotonic() < deadline:
        simulation_app.update()
        if png_path.is_file() and png_path.stat().st_size > 10_000:
            break

    if not (png_path.is_file() and png_path.stat().st_size > 10_000):
        try:
            import omni.kit.viewport_legacy

            viewport_interface = omni.kit.viewport_legacy.acquire_viewport_interface()
            viewport_window = viewport_interface.get_viewport_window(None)
            drawable = None
            deadline = time.monotonic() + 6.0
            while time.monotonic() < deadline:
                simulation_app.update()
                drawable = viewport_window.get_drawable_ldr_resource()
                if drawable is not None:
                    break
            if drawable is not None:
                renderer.capture_next_frame_rp_resource(str(png_path), drawable)
                deadline = time.monotonic() + 12.0
                while time.monotonic() < deadline:
                    simulation_app.update()
                    if png_path.is_file() and png_path.stat().st_size > 10_000:
                        break
        except Exception as exc:
            print(f"warning: legacy viewport capture fallback failed: {exc}", file=sys.stderr)

    if not png_path.is_file():
        raise RuntimeError(f"Renderer capture did not create {png_path}")
    image = Image.open(png_path).convert("RGB")
    stat = ImageStat.Stat(image.convert("L"))
    return {
        "path": str(png_path),
        "width": int(image.width),
        "height": int(image.height),
        "mean_luma": float(stat.mean[0]),
        "std_luma": float(stat.stddev[0]),
        "size_bytes": int(png_path.stat().st_size),
        "nonblank": bool(stat.stddev[0] > 2.0 and png_path.stat().st_size > 10_000),
    }


def _crop_kit_viewport(raw_png_path: Path, clean_png_path: Path, resolution: tuple[int, int]) -> Path:
    """Best-effort fallback crop when swapchain capture includes the Kit UI."""
    image = Image.open(raw_png_path).convert("RGB")
    requested_w, requested_h = int(resolution[0]), int(resolution[1])
    if image.width <= requested_w + 40 and image.height <= requested_h + 40:
        image.save(clean_png_path)
        return clean_png_path

    # Default IsaacSim layout on this workstation: toolbar at left/top, stage
    # tree at right, content browser at bottom. Keep the active 3D viewport.
    left = min(52, max(0, image.width - 1))
    top = min(52, max(0, image.height - 1))
    right = min(image.width, left + requested_w)
    bottom = min(image.height, top + requested_h)
    if right - left < requested_w * 0.6 or bottom - top < requested_h * 0.6:
        right = min(image.width, int(image.width * 0.70))
        bottom = min(image.height, int(image.height * 0.68))
    image.crop((left, top, right, bottom)).save(clean_png_path)
    return clean_png_path


def _capture_camera_png(camera_path: str, png_path: Path, resolution: tuple[int, int], warmup_frames: int) -> dict[str, Any]:
    import carb

    settings = carb.settings.get_settings()
    settings.set("/omni/replicator/captureOnPlay", False)
    settings.set("rtx/post/dlss/execMode", 2)
    rep.orchestrator.set_capture_on_play(False)

    render_product = rep.create.render_product(camera_path, resolution=resolution)
    annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
    annotator.attach(render_product)
    try:
        rep.orchestrator.preview()
        for _ in range(max(2, int(warmup_frames))):
            rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=False)
            simulation_app.update()
        frame = None
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=False)
            simulation_app.update()
            data = annotator.get_data()
            if data is None or not hasattr(data, "shape") or data.size == 0:
                continue
            frame = np.asarray(data)
            break
        if frame is None:
            raise RuntimeError("Replicator returned no RGB frame.")
        if frame.ndim == 3 and frame.shape[-1] == 4:
            frame = frame[..., :3]
        if frame.dtype != np.uint8:
            if float(np.nanmax(frame)) <= 1.5:
                frame = np.clip(frame * 255.0, 0, 255).astype(np.uint8)
            else:
                frame = np.clip(frame, 0, 255).astype(np.uint8)
        image = Image.fromarray(frame[:, :, :3]).convert("RGB")
        png_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(png_path)
        stat = ImageStat.Stat(image.convert("L"))
        return {
            "path": str(png_path),
            "width": int(image.width),
            "height": int(image.height),
            "mean_luma": float(stat.mean[0]),
            "std_luma": float(stat.stddev[0]),
            "size_bytes": int(png_path.stat().st_size),
            "nonblank": bool(stat.stddev[0] > 2.0 and png_path.stat().st_size > 10_000),
            "capture_method": "replicator_rgb",
        }
    finally:
        try:
            annotator.detach(render_product)
        except Exception as exc:
            print(f"warning: failed to detach RGB annotator: {exc}", file=sys.stderr)


def _build_scene(scene: SceneSpec, output_dir: Path) -> dict[str, Any]:
    scene_title = (
        f"{scene.title}_{args_cli.layout_id.lower()}" if scene.key == "layout" else scene.title
    )
    print(f"[build] {scene_title}", flush=True)
    _debug(output_dir, "build_start", scene=scene_title)
    stage = _new_stage()
    _debug(output_dir, "new_stage_done", scene=scene_title)
    _add_lights(stage)
    _debug(output_dir, "lights_done", scene=scene_title)
    if scene.key == "urban":
        mission = _spawn_urban_scene(stage)
    elif scene.key == "warehouse":
        mission = _spawn_warehouse_scene(stage)
    elif scene.key == "hospital":
        mission = _spawn_hospital_scene(stage)
    elif scene.key == "building":
        mission = _spawn_large_office_building_scene(stage)
    elif scene.key == "city":
        mission = _spawn_rivermark_city_scene(stage)
    elif scene.key == "layout":
        mission = _spawn_rivermark_layout_family_scene(stage, args_cli.layout_id)
    elif scene.key == "downtown":
        mission = _spawn_downtown_highrise_scene(stage)
    elif scene.key == "citytower":
        mission = _spawn_official_citytower_scene(stage)
    elif scene.key == "brownstone":
        mission = _spawn_official_brownstone_scene(stage)
    elif scene.key == "restaurant":
        mission = _spawn_official_restaurant_scene(stage)
    elif scene.key == "forest":
        mission = _spawn_mountain_forest_scene(stage)
    else:
        raise ValueError(scene.key)
    print(f"[spawned] {scene_title}", flush=True)
    _debug(output_dir, "spawned_done", scene=scene_title)
    _debug(output_dir, "camera_export_skipped", scene=scene_title, reason="camera_is_transient_for_capture_only")
    scene_dir = output_dir / scene_title
    scene_dir.mkdir(parents=True, exist_ok=True)
    usd_path = scene_dir / f"{scene_title}.usda"
    _debug(output_dir, "export_start", scene=scene_title, usd_path=str(usd_path))
    export_ok = bool(stage.GetRootLayer().Export(str(usd_path)))
    _debug(output_dir, "export_done", scene=scene_title, export_ok=export_ok)
    print(f"[exported] {usd_path} ok={export_ok}", flush=True)
    screenshot_report = None
    extra_screenshot_reports: list[dict[str, Any]] = []
    if not args_cli.skip_screenshots:
        camera_path = "/World/InspectionCamera"
        _debug(output_dir, "inspection_camera_start", scene=scene_title, camera_path=camera_path)
        _configure_camera(stage, scene.camera, camera_path=camera_path)
        _debug(output_dir, "inspection_camera_done", scene=scene_title, camera_path=camera_path)
        overview_path = scene_dir / f"{scene_title}_overview.png"
        try:
            _debug(output_dir, "replicator_capture_start", scene=scene_title)
            screenshot_report = _capture_camera_png(
                camera_path,
                overview_path,
                (int(args_cli.width), int(args_cli.height)),
                int(args_cli.warmup_frames),
            )
            _debug(output_dir, "replicator_capture_done", scene=scene_title, screenshot=screenshot_report)
        except Exception as exc:
            _debug(output_dir, "replicator_capture_failed", scene=scene_title, error=str(exc))
            _debug(output_dir, "builtin_perspective_camera_start", scene=scene_title)
            perspective_path = _set_builtin_perspective_camera(scene.camera)
            _debug(output_dir, "builtin_perspective_camera_done", scene=scene_title, camera_path=perspective_path)
            raw_path = scene_dir / f"{scene_title}_overview_raw_swapchain.png"
            _debug(output_dir, "viewport_capture_start", scene=scene_title)
            raw_report = _capture_viewport_png(
                raw_path,
                (int(args_cli.width), int(args_cli.height)),
                int(args_cli.warmup_frames),
            )
            _crop_kit_viewport(raw_path, overview_path, (int(args_cli.width), int(args_cli.height)))
            image = Image.open(overview_path).convert("RGB")
            stat = ImageStat.Stat(image.convert("L"))
            screenshot_report = {
                "path": str(overview_path),
                "width": int(image.width),
                "height": int(image.height),
                "mean_luma": float(stat.mean[0]),
                "std_luma": float(stat.stddev[0]),
                "size_bytes": int(overview_path.stat().st_size),
                "nonblank": bool(stat.stddev[0] > 2.0 and overview_path.stat().st_size > 10_000),
                "capture_method": "swapchain_cropped_fallback",
                "raw_swapchain": raw_report,
            }
        _debug(output_dir, "viewport_capture_done", scene=scene_title, screenshot=screenshot_report)
        if scene.key == "downtown":
            extra_specs = [
                ("street_entry_low", CameraSpec(eye=(-18.0, -49.0, 9.0), target=(8.0, -23.5, 2.6), focal_length=18.0)),
                ("tower_cutaway_indoor", CameraSpec(eye=(30.0, -42.0, 16.0), target=(9.5, -13.0, 5.8), focal_length=20.0)),
            ]
        elif scene.key == "citytower":
            extra_specs = [
                ("street_entry_low", CameraSpec(eye=(0.0, 96.0, 8.0), target=(18.0, 122.0, 2.5), focal_length=22.0)),
                ("tower_entry_task", CameraSpec(eye=(36.0, 102.0, 16.0), target=(21.0, 126.5, 5.8), focal_length=24.0)),
            ]
        elif scene.key == "brownstone":
            extra_specs = [
                ("front_entry", CameraSpec(eye=(-76.0, -7.5, 7.5), target=(-53.0, -14.2, 2.0), focal_length=24.0)),
                ("upper_floor_search", CameraSpec(eye=(-69.0, 5.5, 12.5), target=(-51.0, -8.8, 5.8), focal_length=26.0)),
            ]
        elif scene.key == "restaurant":
            extra_specs = [
                ("entry_close", CameraSpec(eye=(36.0, 2.0, 3.5), target=(8.2, 5.8, 1.55), focal_length=22.0)),
                ("interior_search", CameraSpec(eye=(42.0, -10.0, 7.0), target=(13.0, 6.0, 1.8), focal_length=24.0)),
            ]
        else:
            extra_specs = []
        if extra_specs:
            for suffix, extra_camera in extra_specs:
                extra_camera_path = f"/World/InspectionCamera_{suffix}"
                extra_path = scene_dir / f"{scene_title}_{suffix}.png"
                try:
                    _configure_camera(stage, extra_camera, camera_path=extra_camera_path)
                    extra_report = _capture_camera_png(
                        extra_camera_path,
                        extra_path,
                        (int(args_cli.width), int(args_cli.height)),
                        max(20, int(args_cli.warmup_frames) // 2),
                    )
                    extra_report["view"] = suffix
                    extra_screenshot_reports.append(extra_report)
                except Exception as exc:
                    _debug(output_dir, "extra_camera_capture_failed", scene=scene_title, view=suffix, error=str(exc))
    report = {
        "schema": "md_qd_swarm_high_fidelity_search_rescue_scene_v1",
        "scene_key": scene.key,
        "title": scene_title,
        "description": scene.description,
        "usd_path": str(usd_path),
        "export_ok": export_ok,
        "asset_root": str(ASSET_ROOT),
        "aeco_asset_root": str(AECO_ROOT),
        "cf2x_usd": str(CF2X_USD),
        "camera": {"eye": scene.camera.eye, "target": scene.camera.target, "focal_length": scene.camera.focal_length},
        "mission_semantics": mission,
        "screenshot": screenshot_report,
        "extra_screenshots": extra_screenshot_reports,
        "intended_use": "high_fidelity_isaaclab_validation_layer_not_sarenv",
    }
    (scene_dir / f"{scene_title}_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[done] {scene_title} export_ok={export_ok} screenshot={screenshot_report}", flush=True)
    return report


def _make_contact_sheet(reports: list[dict[str, Any]], output_dir: Path) -> Path | None:
    image_paths = [Path(rep["screenshot"]["path"]) for rep in reports if rep.get("screenshot") and Path(rep["screenshot"]["path"]).is_file()]
    if not image_paths:
        return None
    thumbs = []
    for path in image_paths:
        image = Image.open(path).convert("RGB")
        image.thumbnail((520, 292))
        canvas = Image.new("RGB", (520, 292), (18, 18, 18))
        canvas.paste(image, ((520 - image.width) // 2, (292 - image.height) // 2))
        thumbs.append(canvas)
    sheet = Image.new("RGB", (520, 292 * len(thumbs)), (18, 18, 18))
    for i, thumb in enumerate(thumbs):
        sheet.paste(thumb, (0, i * 292))
    path = output_dir / "high_fidelity_search_rescue_contact_sheet.png"
    sheet.save(path)
    return path


def main() -> int:
    output_dir = Path(args_cli.output_dir)
    if not output_dir.is_absolute():
        output_dir = EXPERIMENT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = [key for key in SCENES if key != "layout"] if args_cli.scene == "all" else [args_cli.scene]
    missing = [str(path) for path in [ASSET_ROOT, CF2X_USD] if not path.exists()]
    if missing:
        raise FileNotFoundError("Required high-fidelity assets are missing: " + "; ".join(missing))
    reports = [_build_scene(SCENES[key], output_dir) for key in selected]
    contact_sheet = _make_contact_sheet(reports, output_dir)
    summary = {
        "schema": "md_qd_swarm_high_fidelity_search_rescue_scene_batch_v1",
        "output_dir": str(output_dir),
        "scene_count": len(reports),
        "scenes": reports,
        "contact_sheet": str(contact_sheet) if contact_sheet else None,
        "all_export_ok": all(bool(rep.get("export_ok")) for rep in reports),
        "all_screenshots_nonblank": all(bool(rep.get("screenshot", {}).get("nonblank")) for rep in reports if rep.get("screenshot")),
    }
    summary_path = output_dir / "high_fidelity_search_rescue_scene_batch_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    exit_code = 1
    try:
        exit_code = int(main())
    except Exception:
        import traceback

        traceback.print_exc()
        exit_code = 1
    if os.environ.get("MD_QD_FORCE_ISAACSIM_CLOSE", "0") == "1":
        simulation_app.close(wait_for_replicator=False, skip_cleanup=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)
