"""Verify that the local Crazyflie cf2x USD asset can be referenced in IsaacSim."""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

from mdqd.io import write_json


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_argparser() -> argparse.ArgumentParser:
    root = project_root()
    default_drone_usd = root.parents[1] / "assets" / "new" / "cf2x.usd"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drone-usd", default=str(default_drone_usd))
    parser.add_argument("--output-dir", default="results/isaacsim_cf2x_asset_smoke")
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--scale", type=float, default=5.0)
    return parser


def _debug(path: Path, message: str, **payload) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"message": message, **payload}, ensure_ascii=False) + "\n")


def _asset_reference_path(path: str) -> str:
    if "://" in path:
        return path
    local = Path(path)
    if not local.exists():
        raise FileNotFoundError(f"Drone USD asset is missing: {path}")
    return local.resolve().as_posix()


def _set_translate(prim, xyz):
    from pxr import Gf, UsdGeom

    xform = UsdGeom.Xformable(prim)
    for existing in xform.GetOrderedXformOps():
        if existing.GetOpName() == "xformOp:translate":
            existing.Set(Gf.Vec3d(float(xyz[0]), float(xyz[1]), float(xyz[2])))
            return existing
    op = xform.AddTranslateOp()
    op.Set(Gf.Vec3d(float(xyz[0]), float(xyz[1]), float(xyz[2])))
    return op


def _set_scale(prim, scale):
    from pxr import Gf, UsdGeom

    xform = UsdGeom.Xformable(prim)
    for existing in xform.GetOrderedXformOps():
        if existing.GetOpName() == "xformOp:scale":
            existing.Set(Gf.Vec3f(float(scale[0]), float(scale[1]), float(scale[2])))
            return existing
    op = xform.AddScaleOp()
    op.Set(Gf.Vec3f(float(scale[0]), float(scale[1]), float(scale[2])))
    return op


def _make_cube(stage, path: str, xyz, scale, color) -> None:
    from pxr import Gf, UsdGeom

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.CreateDisplayColorAttr([Gf.Vec3f(*[float(c) for c in color])])
    prim = cube.GetPrim()
    _set_translate(prim, xyz)
    _set_scale(prim, scale)


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    debug_path = output_dir / "cf2x_asset_smoke_debug.jsonl"
    if debug_path.exists():
        debug_path.unlink()

    report_path = output_dir / "cf2x_asset_smoke_report.json"
    usd_path = output_dir / "cf2x_asset_smoke_scene.usda"
    reference_path = _asset_reference_path(str(args.drone_usd))
    report = {
        "schema": "md_qd_swarm_cf2x_asset_smoke_v1",
        "ok": False,
        "drone_usd": str(args.drone_usd),
        "reference_path": reference_path,
        "usd_path": str(usd_path),
        "scale": float(args.scale),
    }

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": bool(args.headless)})
    try:
        import omni.usd
        from pxr import UsdGeom

        _debug(debug_path, "simulation_app_started")
        context = omni.usd.get_context()
        context.new_stage()
        stage = context.get_stage()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.Xform.Define(stage, "/World")
        _make_cube(stage, "/World/Ground", [0.0, 0.0, -0.05], [4.0, 4.0, 0.05], (0.35, 0.40, 0.42))

        _debug(debug_path, "define_drone_xform_start", reference_path=reference_path)
        xform = UsdGeom.Xform.Define(stage, "/World/UAVs/cf2x_00")
        prim = xform.GetPrim()
        _debug(debug_path, "add_reference_start")
        prim.GetReferences().AddReference(reference_path)
        _debug(debug_path, "add_reference_done")
        _set_translate(prim, [0.0, 0.0, 1.2])
        _set_scale(prim, [float(args.scale), float(args.scale), float(args.scale)])
        _debug(debug_path, "transform_done")

        for _ in range(3):
            app.update()
        report["export_ok"] = bool(stage.GetRootLayer().Export(str(usd_path)))
        report["ok"] = bool(report["export_ok"])
        report["status"] = "local_cf2x_asset_referenced_in_isaacsim_stage"
        write_json(report_path, report)
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 2
    except Exception:
        report["error"] = traceback.format_exc()
        write_json(report_path, report)
        _debug(debug_path, "error", traceback=report["error"])
        print(report["error"])
        return 1
    finally:
        _debug(debug_path, "closing_app")
        app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    raise SystemExit(main())
