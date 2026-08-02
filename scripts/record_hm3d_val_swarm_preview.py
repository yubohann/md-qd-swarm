"""Record a clearly labelled HM3D-scene swarm engineering preview.

The preview is deliberately not a training rollout or a benchmark score.  It
uses a real, locally licensed HM3D v0.2 validation mesh, visual CF2X assets,
and a deterministic public route sheet so the user can inspect the intended
multi-UAV search presentation before the runtime flight-space admission is
complete.  Vehicle transforms are kinematic for this preview; neither the
route nor the video may be used as evidence of physical-controller quality.

Run with the configured Isaac Lab Python interpreter, for example::

    python scripts/record_hm3d_val_swarm_preview.py \
      --scene-usd E:/asset/hm3d_video_00803/hm3d_00803.usd \
      --output E:/asset/hm3d_video_00803/hm3d_val_00803_swarm_preview.mp4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import traceback
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
DRONE_ROOT = ROOT.parents[1]
DRONE_ASSET = DRONE_ROOT / "assets" / "new" / "cf2x.usd"
LOCATOR_COLORS = (
    (0.27, 0.69, 1.00),
    (0.27, 0.91, 0.53),
    (1.00, 0.36, 0.36),
    (0.91, 0.65, 0.23),
    (0.93, 0.33, 0.83),
    (0.29, 0.85, 0.91),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-id", default="00803-k1cupFYWXJ6")
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--scene-usd", type=Path, required=True)
    parser.add_argument("--source-glb", type=Path)
    parser.add_argument(
        "--route-sheet",
        type=Path,
        help="target-free, ESDF-derived engineering-preview route sheet",
    )
    parser.add_argument("--cf2x-usd", type=Path, default=DRONE_ASSET)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration-s", type=float, default=75.0)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument(
        "--global-focal-length-mm",
        type=float,
        default=36.0,
        help=(
            "focal length used only by the global review camera; a tighter default "
            "keeps the complete scene readable while making the six visual UAVs visible"
        ),
    )
    parser.add_argument("--agent-count", type=int, default=6, choices=(2, 4, 6))
    parser.add_argument(
        "--visual-locator-radius-m",
        type=float,
        default=0.035,
        help=(
            "radius of the coloured visual-only beacon placed above each true-scale CF2X; "
            "it has no physics or collision role"
        ),
    )
    parser.add_argument(
        "--visual-locator-height-m",
        type=float,
        default=0.10,
        help="height of each visual-only UAV beacon in metres",
    )
    parser.add_argument(
        "--show-vehicles-in-fpv",
        action="store_true",
        help=(
            "show visual UAV bodies and locators in FPV captures. The default hides them "
            "so FPV represents the onboard camera's environment view."
        ),
    )
    parser.add_argument(
        "--view-mode",
        choices=("global", "fpv", "follow"),
        default="global",
        help=(
            "global is a bounds-derived review orbit; fpv is the vehicle camera; "
            "follow is a fixed-offset third-person camera."
        ),
    )
    parser.add_argument(
        "--fpv-agent",
        type=int,
        help="zero-based agent ID for --view-mode fpv",
    )
    parser.add_argument(
        "--follow-agent",
        type=int,
        help="zero-based agent ID for --view-mode follow",
    )
    parser.add_argument(
        "--progress",
        type=Path,
        help="optional JSON file updated after every recording initialisation step",
    )
    parser.add_argument("--overwrite", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


print("[HM3D preview] parsed command line", flush=True)
ARGS = parse_args()
APP = AppLauncher(ARGS)
print("[HM3D preview] Isaac application started", flush=True)
SIMULATION_APP = APP.app


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _assert_input(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} is missing: {resolved}")
    return resolved


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, path)


def _progress(status: str, **details: Any) -> None:
    """Persist progress before an Isaac/RTX operation that may terminate Kit."""

    if ARGS.progress is None:
        return
    path = ARGS.progress.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, {"status": status, **details})
    print(f"[HM3D preview] progress={status}", flush=True)


def _route_sheet(agent_count: int) -> list[list[tuple[float, float, float]]]:
    """Return public, target-free indoor-tour routes in source-mesh coordinates.

    The 00803 scene is selected for a visual review of a complex multi-floor
    building.  The conservative flight-space/PhysX route admission remains a
    separate required stage; this sheet intentionally carries no target IDs,
    labels or evaluator information.
    """

    routes = [
        [(-4.4, -2.9, 1.8), (-2.8, -1.5, 2.0), (-1.1, -0.4, 2.2), (0.8, 0.6, 2.4), (2.6, 1.3, 2.6)],
        [(-4.1, 2.8, 1.9), (-2.3, 1.6, 2.1), (-0.5, 1.0, 2.3), (1.3, 1.8, 2.5), (3.1, 2.6, 2.7)],
        [(-3.7, -0.3, 2.8), (-2.0, 0.3, 3.2), (-0.2, 0.9, 3.6), (1.6, 1.2, 4.0), (3.3, 0.7, 4.3)],
        [(-2.8, -3.1, 3.4), (-1.5, -1.9, 3.8), (0.0, -0.8, 4.2), (1.5, -0.2, 4.6), (2.9, 0.5, 5.0)],
        [(-3.2, 3.3, 4.0), (-1.6, 2.3, 4.5), (0.0, 1.7, 5.0), (1.8, 1.4, 5.5), (3.5, 1.9, 5.9)],
        [(-1.9, -2.6, 5.1), (-0.8, -1.4, 5.8), (0.3, -0.1, 6.5), (1.4, 0.8, 7.1), (2.2, 1.7, 7.7)],
    ]
    return routes[:agent_count]


def _load_routes(
    route_sheet: Path | None, agent_count: int
) -> tuple[list[list[tuple[float, float, float]]], str]:
    """Load a geometry-derived preview route sheet, rejecting malformed coordinates."""

    if route_sheet is None:
        return _route_sheet(agent_count), "legacy_unadmitted_visual_placeholder"
    payload = json.loads(route_sheet.expanduser().resolve().read_text(encoding="utf-8"))
    raw_routes = payload.get("routes_w_m")
    if not isinstance(raw_routes, list) or len(raw_routes) != agent_count:
        raise ValueError("route sheet must contain exactly one route per configured agent")
    routes: list[list[tuple[float, float, float]]] = []
    for route in raw_routes:
        if not isinstance(route, list) or len(route) < 2:
            raise ValueError("every route-sheet route needs at least two waypoints")
        converted: list[tuple[float, float, float]] = []
        for point in route:
            if not isinstance(point, list | tuple) or len(point) != 3:
                raise ValueError("route-sheet points must be 3D coordinate triples")
            coordinate = tuple(float(value) for value in point)
            if not all(math.isfinite(value) for value in coordinate):
                raise ValueError("route-sheet points must be finite")
            converted.append(coordinate)
        routes.append(converted)
    if payload.get("private_target_information_used") is not False:
        raise ValueError("preview route sheet must explicitly deny private target information")
    return routes, str(route_sheet.expanduser().resolve())


def _smooth_route(
    route: list[tuple[float, float, float]], progress: float
) -> tuple[float, float, float]:
    scaled = max(0.0, min(0.999999, progress)) * (len(route) - 1)
    index = int(scaled)
    alpha = scaled - index
    first = route[index]
    second = route[min(index + 1, len(route) - 1)]
    eased = alpha * alpha * (3.0 - 2.0 * alpha)
    return tuple(first[axis] * (1.0 - eased) + second[axis] * eased for axis in range(3))


def _heading(route: list[tuple[float, float, float]], progress: float) -> float:
    before = _smooth_route(route, max(0.0, progress - 0.005))
    after = _smooth_route(route, min(0.999999, progress + 0.005))
    return math.degrees(math.atan2(after[1] - before[1], after[0] - before[0]))


def _define_xform(
    stage: Any,
    path: str,
    translation: tuple[float, float, float],
    yaw_deg: float = 0.0,
) -> Any:
    from pxr import Gf, UsdGeom

    prim = UsdGeom.Xform.Define(stage, path)
    xformable = UsdGeom.Xformable(prim)
    xformable.ClearXformOpOrder()
    xformable.AddTranslateOp().Set(Gf.Vec3d(*translation))
    xformable.AddRotateZOp().Set(float(yaw_deg))
    return prim


def _set_pose(prim: Any, position: tuple[float, float, float], yaw_deg: float) -> None:
    from pxr import Gf, UsdGeom

    xformable = UsdGeom.Xformable(prim)
    ops = xformable.GetOrderedXformOps()
    if len(ops) != 2:
        raise RuntimeError(f"unexpected transform schema at {prim.GetPath()}")
    ops[0].Set(Gf.Vec3d(*position))
    ops[1].Set(float(yaw_deg))


def _set_visible(prim: Any, visible: bool) -> None:
    from pxr import UsdGeom

    imageable = UsdGeom.Imageable(prim)
    if visible:
        imageable.MakeVisible()
    else:
        imageable.MakeInvisible()


def _define_visual_locator(
    *,
    stage: Any,
    agent_id: int,
    position: tuple[float, float, float],
    radius_m: float,
    height_m: float,
) -> Any:
    """Create a non-physical beacon so a true-scale CF2X stays visible in a large mesh."""

    from pxr import Gf, UsdGeom

    root = _define_xform(stage, f"/World/VisualLocator_{agent_id}", position)
    cylinder = UsdGeom.Cylinder.Define(stage, f"/World/VisualLocator_{agent_id}/Beacon")
    cylinder.CreateRadiusAttr(radius_m * 0.32)
    cylinder.CreateHeightAttr(height_m)
    cylinder.CreateAxisAttr(UsdGeom.Tokens.z)
    colour = Gf.Vec3f(*LOCATOR_COLORS[agent_id % len(LOCATOR_COLORS)])
    cylinder.CreateDisplayColorAttr().Set([colour])
    cylinder_xform = UsdGeom.Xformable(cylinder)
    cylinder_xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, height_m * 0.5 + 0.08))
    cap = UsdGeom.Sphere.Define(stage, f"/World/VisualLocator_{agent_id}/Cap")
    cap.CreateRadiusAttr(radius_m)
    cap.CreateDisplayColorAttr().Set([colour])
    cap_xform = UsdGeom.Xformable(cap)
    cap_xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, height_m + 0.08))
    return root.GetPrim()


def _set_camera(
    camera: Any,
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
) -> None:
    from pxr import Gf, UsdGeom

    eye_v = Gf.Vec3d(*eye)
    target_v = Gf.Vec3d(*target)
    if (target_v - eye_v).GetLength() < 1.0e-9:
        return
    # A USD camera looks along local -Z.  ``SetLookAt`` returns a view matrix,
    # so its inverse is the camera's world transform.  This avoids the former
    # hand-built quaternion path, whose roll correction could point a valid
    # camera away from its target in Isaac Sim 5.1.
    view_matrix = Gf.Matrix4d().SetLookAt(eye_v, target_v, Gf.Vec3d(0.0, 0.0, 1.0))
    xformable = UsdGeom.Xformable(camera)
    xformable.ClearXformOpOrder()
    xformable.AddTransformOp().Set(view_matrix.GetInverse())


def _global_camera_pose(
    frame_fraction: float,
    bounds_min: tuple[float, float, float],
    bounds_max: tuple[float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Orbit an exact composed USD extent, never a guessed fixed scene centre."""

    centre = tuple(
        (lower + upper) * 0.5 for lower, upper in zip(bounds_min, bounds_max, strict=True)
    )
    extent = tuple(upper - lower for lower, upper in zip(bounds_min, bounds_max, strict=True))
    horizontal_radius = max(extent[0], extent[1], 1.0) * 1.10
    angle = math.tau * (0.08 + frame_fraction * 0.28)
    eye = (
        centre[0] + horizontal_radius * math.cos(angle),
        centre[1] + horizontal_radius * math.sin(angle),
        centre[2] + max(extent[2] * 0.42, horizontal_radius * 0.28, 2.0),
    )
    return eye, centre


def _fpv_camera_pose(
    position: tuple[float, float, float], yaw_deg: float
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return a short-forward FPV camera, offset from the visual CF2X body."""

    yaw_rad = math.radians(yaw_deg)
    forward = (math.cos(yaw_rad), math.sin(yaw_rad), 0.0)
    eye = (
        position[0] + forward[0] * 0.09,
        position[1] + forward[1] * 0.09,
        position[2] + 0.035,
    )
    target = (
        eye[0] + forward[0] * 3.0,
        eye[1] + forward[1] * 3.0,
        eye[2] - 0.08,
    )
    return eye, target


def _follow_camera_pose(
    position: tuple[float, float, float], yaw_deg: float
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return a fixed-offset third-person camera that keeps UAV and room in view."""

    yaw_rad = math.radians(yaw_deg)
    forward = (math.cos(yaw_rad), math.sin(yaw_rad), 0.0)
    lateral = (-forward[1], forward[0], 0.0)
    # Keep the review camera in the same local free-space neighbourhood as
    # the preview UAV.  A distant chase camera often crosses a Matterport
    # ceiling or an unscanned outer shell and then sees only a roof surface.
    eye = (
        position[0] - forward[0] * 0.52 + lateral[0] * 0.22,
        position[1] - forward[1] * 0.52 + lateral[1] * 0.22,
        position[2] + 0.18,
    )
    target = (
        position[0] + forward[0] * 0.28,
        position[1] + forward[1] * 0.28,
        position[2] + 0.16,
    )
    return eye, target


def _scene_bounds(scene_prim: Any) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute source-scene bounds after USD reference composition."""

    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        (UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy),
        useExtentsHint=True,
    )
    world_box = cache.ComputeWorldBound(scene_prim)
    aligned = world_box.ComputeAlignedRange()
    lower = aligned.GetMin()
    upper = aligned.GetMax()
    bounds_min = (float(lower[0]), float(lower[1]), float(lower[2]))
    bounds_max = (float(upper[0]), float(upper[1]), float(upper[2]))
    if any(not math.isfinite(value) for value in (*bounds_min, *bounds_max)) or any(
        upper_value <= lower_value
        for lower_value, upper_value in zip(bounds_min, bounds_max, strict=True)
    ):
        raise RuntimeError(f"invalid composed HM3D bounds: {bounds_min} to {bounds_max}")
    return bounds_min, bounds_max


def _reencode_capture_frames(
    *, output: Path, expected_frames: int, fps: int, width: int, height: int, view_label: str
) -> dict[str, Any]:
    """Replace Isaac 5.1's sometimes unreadable MP4 with an OpenCV-decoded MP4.

    CaptureExtension is retained for renderer access, but its bundled H.264
    encoder can produce a file that Windows/OpenCV cannot decode.  The PNG
    sequence is the authoritative rendered output; this function only packs
    it into a portable MP4 container and checks that result immediately.
    """

    import cv2

    frames_dir = output.parent / f"{output.stem}_frames"
    frame_paths = sorted(frames_dir.glob("*.png"))
    if len(frame_paths) != expected_frames:
        raise RuntimeError(
            "capture produced "
            f"{len(frame_paths)} PNG frames; expected {expected_frames}: {frames_dir}"
        )
    first = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
    if first is None or first.shape[:2] != (height, width):
        raise RuntimeError("capture's first PNG is unreadable or has the wrong dimensions")
    temporary = output.with_name(f".{output.stem}.{os.getpid()}.reencode.mp4")
    writer = cv2.VideoWriter(
        str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not initialise the portable MP4 encoder")
    try:
        for frame_path in frame_paths:
            frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if frame is None or frame.shape[:2] != (height, width):
                raise RuntimeError(f"capture frame is unreadable or malformed: {frame_path}")
            cv2.rectangle(frame, (12, 12), (min(width - 12, 520), 50), (20, 20, 20), -1)
            cv2.putText(
                frame,
                f"ENGINEERING PREVIEW ONLY | {view_label}",
                (22, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (238, 238, 238),
                1,
                cv2.LINE_AA,
            )
            writer.write(frame)
    finally:
        writer.release()
    decoder = cv2.VideoCapture(str(temporary))
    decoded = 0
    means: list[float] = []
    while True:
        ok, frame = decoder.read()
        if not ok:
            break
        decoded += 1
        means.append(float(frame.mean()))
    decoder.release()
    if decoded != expected_frames or not means or min(means) <= 1.0:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            "re-encoded MP4 failed read-back: "
            f"decoded={decoded}, expected={expected_frames}, means={means[:3]}"
        )
    os.replace(temporary, output)
    return {
        "frames_dir": str(frames_dir),
        "captured_png_frames": len(frame_paths),
        "decoded_mp4_frames": decoded,
        "decoded_mean_min": min(means),
        "decoded_mean_max": max(means),
        "encoder": "opencv-mp4v-readback-verified",
    }


def main() -> int:
    print("[HM3D preview] entering recorder", flush=True)
    _progress("entered_main")
    import omni.usd
    from pxr import Gf, UsdGeom, UsdLux

    scene_usd = _assert_input(ARGS.scene_usd, "scene USD")
    cf2x_usd = _assert_input(ARGS.cf2x_usd, "CF2X USD")
    source_glb = ARGS.source_glb.expanduser().resolve() if ARGS.source_glb else None
    if source_glb is not None:
        _assert_input(source_glb, "source HM3D GLB")
    if ARGS.duration_s <= 0.0 or ARGS.fps <= 0 or ARGS.width <= 0 or ARGS.height <= 0:
        raise ValueError("duration, fps and frame dimensions must be positive")
    if ARGS.visual_locator_radius_m <= 0.0 or ARGS.visual_locator_height_m <= 0.0:
        raise ValueError("visual locator dimensions must be positive")
    if ARGS.view_mode == "fpv" and (
        ARGS.fpv_agent is None or not 0 <= ARGS.fpv_agent < ARGS.agent_count
    ):
        raise ValueError("--view-mode fpv requires --fpv-agent within the configured agent range")
    if ARGS.view_mode == "follow" and (
        ARGS.follow_agent is None or not 0 <= ARGS.follow_agent < ARGS.agent_count
    ):
        raise ValueError(
            "--view-mode follow requires --follow-agent within the configured agent range"
        )
    if ARGS.view_mode != "fpv" and ARGS.fpv_agent is not None:
        raise ValueError("--fpv-agent is only valid with --view-mode fpv")
    if ARGS.view_mode != "follow" and ARGS.follow_agent is not None:
        raise ValueError("--follow-agent is only valid with --view-mode follow")
    output = ARGS.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not ARGS.overwrite:
        raise FileExistsError(f"output already exists; add --overwrite: {output}")
    if output.suffix.lower() != ".mp4":
        raise ValueError("output must have an .mp4 suffix")

    _progress("inputs_validated", scene_usd=str(scene_usd), cf2x_usd=str(cf2x_usd))
    context = omni.usd.get_context()
    _progress("usd_context_acquired")
    context.new_stage()
    _progress("new_stage_created")
    stage = context.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    _progress("world_created")

    scene_prim = _define_xform(stage, "/World/HM3D", (0.0, 0.0, 0.0))
    scene_prim.GetPrim().GetReferences().AddReference(str(scene_usd))
    _progress("scene_reference_added")
    # The imported official mesh contains materials and therefore needs a
    # moderate dome light instead of unbounded exposure.
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    # Keep the scan readable without washing out its light materials.  The
    # previous 1200/1800 pair made the review orbit nearly white on RTX 4090.
    dome.CreateIntensityAttr(450.0)
    dome.CreateColorAttr((1.0, 1.0, 1.0))
    key = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
    key.CreateIntensityAttr(650.0)
    key.CreateAngleAttr(0.5)
    key.AddRotateXYZOp().Set((35.0, -20.0, 20.0))
    _progress("lights_created")

    # Let USD finish composing before reading the real scene bounds.  This is
    # intentionally performed before drone prims are added, so the visual CF2X
    # models cannot enlarge or otherwise corrupt the scene extent.
    for _ in range(12):
        SIMULATION_APP.update()
    bounds_min, bounds_max = _scene_bounds(scene_prim.GetPrim())
    _progress("scene_bounds_measured", bounds_min_m=bounds_min, bounds_max_m=bounds_max)

    routes, route_source = _load_routes(ARGS.route_sheet, ARGS.agent_count)
    drones: list[Any] = []
    locators: list[Any] = []
    for agent_id, route in enumerate(routes):
        prim = _define_xform(stage, f"/World/UAV_{agent_id}", route[0])
        prim.GetPrim().GetReferences().AddReference(str(cf2x_usd))
        drones.append(prim.GetPrim())
        locators.append(
            _define_visual_locator(
                stage=stage,
                agent_id=agent_id,
                position=route[0],
                radius_m=ARGS.visual_locator_radius_m,
                height_m=ARGS.visual_locator_height_m,
            )
        )
    if ARGS.view_mode == "fpv" and not ARGS.show_vehicles_in_fpv:
        for prim in [*drones, *locators]:
            _set_visible(prim, False)
    elif ARGS.view_mode == "follow":
        # A follow camera is an inspection view of one vehicle.  Keeping the
        # other five beacons in the scene makes the camera look as if it is
        # following several vehicles at once and can obscure the mesh.
        assert ARGS.follow_agent is not None
        for agent_id, prim in enumerate([*drones, *locators]):
            _set_visible(prim, agent_id in (ARGS.follow_agent, ARGS.follow_agent + len(drones)))
    _progress("drone_references_added", agent_count=len(drones), visual_locators=True)

    camera = UsdGeom.Camera.Define(stage, "/World/ReviewCamera")
    # FPV keeps a broad 18 mm view.  The full-scene view needs a longer focal
    # length, otherwise a building-sized HM3D mesh and its six UAVs occupy too
    # little of a 16:9 review frame.
    focal_length = ARGS.global_focal_length_mm if ARGS.view_mode == "global" else 18.0
    if focal_length <= 0.0:
        raise ValueError("--global-focal-length-mm must be positive")
    camera.CreateFocalLengthAttr(focal_length)
    camera.CreateHorizontalApertureAttr(36.0)
    # Third-person review places the camera within a metre of a true-scale
    # 11 cm CF2X.  The USD default near plane clips the vehicle and beacon;
    # this changes rendering only, never the flight-space or physics contract.
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10_000.0))
    active_agent = ARGS.fpv_agent if ARGS.view_mode == "fpv" else ARGS.follow_agent
    initial_position = _smooth_route(routes[active_agent or 0], 0.0)
    initial_yaw = _heading(routes[active_agent or 0], 0.0)
    if ARGS.view_mode == "fpv":
        eye, target = _fpv_camera_pose(initial_position, initial_yaw)
    elif ARGS.view_mode == "follow":
        eye, target = _follow_camera_pose(initial_position, initial_yaw)
    else:
        eye, target = _global_camera_pose(0.0, bounds_min, bounds_max)
    _set_camera(camera.GetPrim(), eye, target)
    _progress("review_camera_created")

    # The viewport capture API is deliberately used here instead of Replicator.
    # It is the path already used by the historical IsaacLab video scripts and
    # avoids a second RTX pipeline initialisation on this Windows installation.
    from isaacsim.core.utils.extensions import enable_extension

    enable_extension("omni.kit.capture.viewport")
    _progress("capture_extension_enabled")
    for _ in range(8):
        SIMULATION_APP.update()
    # Isaac Sim 5.1 exposes movie capture through the extension singleton.
    # The former get_active_viewport_capture() helper used by old recordings
    # was removed, so using it silently deferred failure until the HM3D mesh
    # had already been fully loaded and materialized.
    from omni.kit.capture.viewport import (
        CaptureExtension,
        CaptureOptions,
        CaptureRangeType,
        CaptureRenderPreset,
    )

    capture = CaptureExtension.get_instance()
    if capture is None:
        raise RuntimeError("omni.kit.capture.viewport did not create a capture instance")
    frame_count = int(round(ARGS.duration_s * ARGS.fps))
    capture.options = CaptureOptions(
        camera=str(camera.GetPath()),
        range_type=CaptureRangeType.FRAMES,
        fps=ARGS.fps,
        start_frame=0,
        end_frame=frame_count - 1,
        res_width=ARGS.width,
        res_height=ARGS.height,
        render_preset=CaptureRenderPreset.RAY_TRACE,
        spp_per_iteration=1,
        output_folder=str(output.parent),
        file_name=output.stem,
        file_type=".mp4",
        overwrite_existing_frames=True,
        real_time_settle_latency_frames=1,
        animation_fps=ARGS.fps,
    )

    def set_visual_state(frame: int) -> None:
        fraction = frame / max(frame_count - 1, 1)
        for agent_id, (prim, locator, route) in enumerate(
            zip(drones, locators, routes, strict=True)
        ):
            # Small per-agent phase offsets make the allocation legible.
            progress = (fraction + agent_id / len(routes)) % 1.0
            position = _smooth_route(route, progress)
            yaw = _heading(route, progress)
            _set_pose(prim, position, yaw)
            _set_pose(locator, position, yaw)
        if ARGS.view_mode == "fpv":
            assert ARGS.fpv_agent is not None
            progress = (fraction + ARGS.fpv_agent / len(routes)) % 1.0
            position = _smooth_route(routes[ARGS.fpv_agent], progress)
            eye, target = _fpv_camera_pose(
                position,
                _heading(routes[ARGS.fpv_agent], progress),
            )
        elif ARGS.view_mode == "follow":
            assert ARGS.follow_agent is not None
            progress = (fraction + ARGS.follow_agent / len(routes)) % 1.0
            position = _smooth_route(routes[ARGS.follow_agent], progress)
            eye, target = _follow_camera_pose(
                position,
                _heading(routes[ARGS.follow_agent], progress),
            )
        else:
            eye, target = _global_camera_pose(fraction, bounds_min, bounds_max)
        _set_camera(camera.GetPrim(), eye, target)

    captured_frame = 0
    set_visual_state(captured_frame)

    def forward_one_frame(_: float) -> bool:
        nonlocal captured_frame
        captured_frame += 1
        if captured_frame >= frame_count:
            return False
        set_visual_state(captured_frame)
        if captured_frame % max(1, ARGS.fps * 5) == 0:
            print(f"recorded {captured_frame}/{frame_count} frames", flush=True)
            _progress("capturing", frame=captured_frame, total_frames=frame_count)
        return True

    capture.forward_one_frame_fn = forward_one_frame
    if not capture.start():
        raise RuntimeError("Isaac Sim viewport capture refused the configured movie")
    _progress("capture_started", output=str(output), total_frames=frame_count)

    # CaptureExtension runs on Kit's update event.  It owns image sequencing
    # and MP4 encoding; the loop only advances Kit until that work is complete.
    update_count = 0
    max_updates = max(1000, frame_count * 16)
    while SIMULATION_APP.is_running() and not capture.done:
        SIMULATION_APP.update()
        update_count += 1
        if update_count > max_updates:
            capture.cancel()
            raise RuntimeError(f"capture exceeded {max_updates} Kit updates without completion")
    if not capture.done:
        raise RuntimeError("Isaac Sim application exited before movie capture completed")
    _progress("capture_stopped")

    if ARGS.view_mode == "fpv":
        view_label = f"UAV {ARGS.fpv_agent} FIRST-PERSON VIEW"
    elif ARGS.view_mode == "follow":
        view_label = f"UAV {ARGS.follow_agent} FOLLOW VIEW"
    else:
        view_label = "GLOBAL REVIEW | COLOURED BEACONS ARE VISUAL-ONLY LOCATORS"
    encoding = _reencode_capture_frames(
        output=output,
        expected_frames=frame_count,
        fps=ARGS.fps,
        width=ARGS.width,
        height=ARGS.height,
        view_label=view_label,
    )
    route_output = output.with_suffix(".route_sheet.json")
    _write_json(
        route_output,
        {
            "schema_version": "hm3d-swarm-engineering-preview-v1",
            "status": "ENGINEERING_PREVIEW_ONLY",
            "formal_result": False,
            "trained_policy_rollout": False,
            "vehicle_motion": "kinematic_visualisation",
            "scene": {
                "scene_id": ARGS.scene_id,
                "split": ARGS.split,
                "scene_usd": str(scene_usd),
                "scene_usd_sha256": sha256(scene_usd),
                "source_glb": str(source_glb) if source_glb else None,
                "source_glb_sha256": sha256(source_glb) if source_glb else None,
            },
            "vehicle": {"asset": str(cf2x_usd), "sha256": sha256(cf2x_usd)},
            "visual_locator": {
                "enabled": True,
                "visible_in_fpv": bool(ARGS.view_mode != "fpv" or ARGS.show_vehicles_in_fpv),
                "role": "visual_only_nonphysical_uav_locator",
                "radius_m": ARGS.visual_locator_radius_m,
                "height_m": ARGS.visual_locator_height_m,
                "colours_rgb": LOCATOR_COLORS[: ARGS.agent_count],
            },
            "video": {
                "path": str(output),
                "sha256": sha256(output),
                "fps": ARGS.fps,
                "frames": frame_count,
                **encoding,
            },
            "agent_count": ARGS.agent_count,
            "route_source": route_source,
            "view": {
                "mode": ARGS.view_mode,
                "fpv_agent": ARGS.fpv_agent,
                "follow_agent": ARGS.follow_agent,
                "focal_length_mm": focal_length,
                "composed_scene_bounds_min_m": bounds_min,
                "composed_scene_bounds_max_m": bounds_max,
            },
            "routes_w_m": routes,
            "private_target_information_used": False,
            "caveat": (
                "Routes are visual-review placeholders pending 3D ESDF and PhysX route admission."
            ),
        },
    )
    _progress("completed", output=str(output), route_sheet=str(route_output))
    print(
        json.dumps({"video": str(output), "route_sheet": str(route_output), "frames": frame_count})
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        _progress(
            "failed",
            exception_type=type(error).__name__,
            exception=str(error),
            traceback=traceback.format_exc(),
        )
        raise
    finally:
        SIMULATION_APP.close()
