"""Inspect USD camera prims and rough authored transforms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

from pxr import Gf, Usd, UsdGeom


ISAACLAB_ROOT = Path(__file__).resolve().parents[4]
AECO_ROOT = ISAACLAB_ROOT / "official_omniverse_aeco_assets" / "extracted"
PRESETS = {
    "citytower": AECO_ROOT
    / "AECO_CityTowerDemoPack_NVD_10011"
    / "Demos"
    / "AEC"
    / "TowerDemo"
    / "CityTowerDemopack"
    / "World_CityTowerDemopack.usd",
    "brownstone": AECO_ROOT
    / "AECDemo_NVD_10012_ArchitecturalBrownstone"
    / "Demos"
    / "AEC"
    / "BrownstoneDemo"
    / "World_BrownstoneDemopack_Lite(11Gb).usd",
    "restaurant": AECO_ROOT
    / "AECO_RestaurantDemoPack_NVD_10012"
    / "Demos"
    / "AEC"
    / "TowerDemo"
    / "RestaurantDemopack"
    / "World_RestaurantDemopack.usd",
}


def _matrix_translation(matrix: Gf.Matrix4d) -> tuple[float, float, float]:
    t = matrix.ExtractTranslation()
    return (float(t[0]), float(t[1]), float(t[2]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("usd", type=Path, nargs="?")
    parser.add_argument("--preset", choices=sorted(PRESETS), default=None)
    parser.add_argument("--limit", type=int, default=80)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    usd_path = PRESETS[args.preset] if args.preset else args.usd
    if usd_path is None:
        raise ValueError("Provide a USD path or --preset.")
    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"Failed to open {usd_path}")
    default_prim = stage.GetDefaultPrim()
    report = {
        "usd_path": str(usd_path),
        "default_prim": str(default_prim.GetPath()) if default_prim else None,
        "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
        "meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(stage)),
        "bbox": None,
        "bbox_error": None,
        "cameras": [],
    }
    print(f"default_prim={report['default_prim']}")
    print(f"up_axis={report['up_axis']} meters_per_unit={report['meters_per_unit']}")

    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render], useExtentsHint=True)
    try:
        world_bound = bbox_cache.ComputeWorldBound(default_prim if default_prim else stage.GetPseudoRoot())
        box = world_bound.ComputeAlignedBox()
        bbox_min = tuple(float(v) for v in box.GetMin())
        bbox_max = tuple(float(v) for v in box.GetMax())
        report["bbox"] = {"min": bbox_min, "max": bbox_max}
        print(f"bbox_min={bbox_min}")
        print(f"bbox_max={bbox_max}")
    except Exception as exc:
        report["bbox_error"] = str(exc)
        print(f"bbox_error={exc}")

    cameras = []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Camera):
            matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            cameras.append((str(prim.GetPath()), _matrix_translation(matrix)))
    report["cameras"] = [{"path": path, "xyz": xyz} for path, xyz in cameras]
    print(f"camera_count={len(cameras)}")
    for path, xyz in cameras[: max(0, int(args.limit))]:
        print(f"camera path={path} xyz={xyz}")
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote_json={args.output_json}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        simulation_app.close()
