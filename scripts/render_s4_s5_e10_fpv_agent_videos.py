"""Render per-agent FPV videos from an accepted S4/S5 E10 live telemetry row."""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path
from typing import Any


def _bootstrap_paths() -> tuple[Path, Path]:
    script_path = Path(__file__).resolve()
    experiment_root = script_path.parents[1]
    project_root = script_path.parents[3]
    isaaclab_root = project_root.parent
    source_root = isaaclab_root / "source"
    for path in [experiment_root, project_root, *list(source_root.iterdir() if source_root.is_dir() else [])]:
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)
    return project_root, experiment_root


PROJECT_ROOT, EXPERIMENT_ROOT = _bootstrap_paths()
from audit_t32_visual_integrity import (  # noqa: E402
    DEFAULT_MIN_SEPARATION_M,
    evaluate_visual_integrity,
)
DEFAULT_ROW = (
    EXPERIMENT_ROOT
    / "paper_notes"
    / "s4_s5_e10_t16_heldout0108_semantic_east_high_floor_exception_once_20260703"
    / "row_000_proposed_descriptor_conditioned_qd_rl_seed_2026070108_repeat_0"
)
DEFAULT_OUTPUT_DIR = (
    EXPERIMENT_ROOT
    / "paper_notes"
    / "s4_s5_e10_t16_heldout0108_proposed_fpv_agent_videos_20260704_realtime30_stabilized_clean"
)


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row-dir", default=str(DEFAULT_ROW))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--frame-stride", type=int, default=1, help="Only used with --legacy-record-frames.")
    parser.add_argument("--warmup-frames", type=int, default=20)
    parser.add_argument("--rt-subframes", type=int, default=2)
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--agent", type=int, default=-1, help="-1 renders all agents, otherwise render one agent id.")
    parser.add_argument("--legacy-record-frames", action="store_true", help="Render one video frame per telemetry record.")
    parser.add_argument("--show-agent-markers", action="store_true", help="Show debug UAV spheres in the scene.")
    parser.add_argument("--show-target-markers", action="store_true", help="Show post-hoc discovered-target spheres in the scene.")
    parser.add_argument("--keep-decorative-openings", action="store_true", help="Keep door/window/glass/frosted/emissive visual panels visible.")
    parser.add_argument("--video-quality", type=int, default=9, help="imageio/libx264 quality, 1-10.")
    parser.add_argument("--max-render-frames", type=int, default=0, help="Debug only: stop after this many rendered frames per agent.")
    parser.add_argument("--camera-back-offset", type=float, default=0.0)
    parser.add_argument("--camera-forward-offset", type=float, default=0.0)
    parser.add_argument("--camera-up-offset", type=float, default=0.08)
    parser.add_argument("--camera-focal-length", type=float, default=22.0)
    parser.add_argument("--camera-horizontal-aperture", type=float, default=28.0)
    parser.add_argument("--camera-vertical-aperture", type=float, default=15.75)
    parser.add_argument("--camera-near-clip", type=float, default=0.08)
    parser.add_argument("--camera-mode", choices=["stable_velocity", "target"], default="stable_velocity")
    parser.add_argument("--camera-lookahead-seconds", type=float, default=1.10)
    parser.add_argument("--camera-long-lookahead-seconds", type=float, default=4.0)
    parser.add_argument("--camera-min-horizontal-motion", type=float, default=0.35)
    parser.add_argument("--camera-max-turn-deg-per-s", type=float, default=95.0)
    parser.add_argument("--camera-max-pitch-deg", type=float, default=16.0)
    parser.add_argument("--camera-vertical-direction-scale", type=float, default=0.12)
    parser.add_argument("--camera-z-smoothing", type=float, default=0.82)
    parser.add_argument("--camera-headlight-intensity", type=float, default=3500.0)
    parser.add_argument("--camera-headlight-radius", type=float, default=5.0)
    parser.add_argument("--enable-camera-occlusion-avoidance", action="store_true")
    parser.add_argument("--camera-occlusion-soft-badness-threshold", type=float, default=0.0)
    parser.add_argument("--camera-occlusion-yaw-deg-candidates", default="0,-35,35,-70,70,-110,110,-140,140,180")
    parser.add_argument("--camera-occlusion-pitch-deg-candidates", default="0,8,14,20,24,30,35,-6,-14,-20,-24,-30,-35")
    parser.add_argument("--camera-occlusion-accept-score", type=float, default=0.0)
    parser.add_argument("--camera-occlusion-reuse-last-candidate", action="store_true")
    parser.add_argument("--depth-max-distance-m", type=float, default=80.0)
    parser.add_argument("--hard-near-depth-m", type=float, default=0.30)
    parser.add_argument("--hard-near-pixel-fraction", type=float, default=0.12)
    parser.add_argument("--black-pixel-threshold", type=float, default=8.0)
    parser.add_argument("--black-frame-fraction", type=float, default=0.70)
    parser.add_argument(
        "--visual-integrity-min-separation-m",
        type=float,
        default=DEFAULT_MIN_SEPARATION_M,
        help="Fail closed before rendering unless the source row passes this visual-clearance gate.",
    )
    parser.add_argument("--dry-run-imports", action="store_true")
    return parser


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _infer_hidden_manifest(gate: dict[str, Any]) -> Path:
    explicit = str(gate.get("hidden_manifest") or "").strip()
    if explicit:
        return Path(explicit)
    public = Path(str(gate.get("public_manifest") or ""))
    if not public:
        raise ValueError("gate_decision.json does not contain public_manifest/hidden_manifest")
    name = public.name.replace("_public_manifest.json", "_hidden_manifest.json")
    return public.with_name(name)


def _load_replay(row_dir: Path) -> dict[str, Any]:
    telemetry = _read_json(row_dir / "live_cf2x_city_policy_telemetry.json")
    gate = _read_json(row_dir / "gate_decision.json")
    summary = _read_json(row_dir / "row_summary.json")
    hidden_manifest = _infer_hidden_manifest(gate)
    hidden = _read_json(hidden_manifest)
    records = sorted(telemetry.get("records") or [], key=lambda item: int(item.get("policy_update_index", 0)))
    if not records:
        raise ValueError(f"No telemetry records in {row_dir}")
    return {
        "telemetry": telemetry,
        "gate": gate,
        "summary": summary,
        "hidden": hidden,
        "hidden_manifest": hidden_manifest,
        "records": records,
    }


def _np_array(value: Any, *, dtype=float):
    import numpy as np

    return np.asarray(value, dtype=dtype)


def _normalize(vec, fallback):
    import numpy as np

    norm = float(np.linalg.norm(vec))
    if norm < 1.0e-8 or not math.isfinite(norm):
        return np.asarray(fallback, dtype=float)
    return vec / norm


def _matrix_to_quat_wxyz(matrix) -> tuple[float, float, float, float]:
    import numpy as np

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
    quat /= max(float(np.linalg.norm(quat)), 1.0e-8)
    return tuple(float(v) for v in quat)


def _look_at_quat_wxyz(eye, target) -> tuple[float, float, float, float]:
    import numpy as np

    eye_np = np.asarray(eye, dtype=float)
    target_np = np.asarray(target, dtype=float)
    forward = _normalize(target_np - eye_np, (1.0, 0.0, -0.04))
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


def _set_translate_op(stage, path: str, xyz):
    from pxr import Gf, UsdGeom

    xform = UsdGeom.Xformable(stage.GetPrimAtPath(path))
    for op in xform.GetOrderedXformOps():
        if op.GetOpName() == "xformOp:translate":
            op.Set(Gf.Vec3d(float(xyz[0]), float(xyz[1]), float(xyz[2])))
            return op
    op = xform.AddTranslateOp()
    op.Set(Gf.Vec3d(float(xyz[0]), float(xyz[1]), float(xyz[2])))
    return op


def _set_scale_op(stage, path: str, scale):
    from pxr import Gf, UsdGeom

    xform = UsdGeom.Xformable(stage.GetPrimAtPath(path))
    for op in xform.GetOrderedXformOps():
        if op.GetOpName() == "xformOp:scale":
            op.Set(Gf.Vec3f(float(scale[0]), float(scale[1]), float(scale[2])))
            return op
    op = xform.AddScaleOp()
    op.Set(Gf.Vec3f(float(scale[0]), float(scale[1]), float(scale[2])))
    return op


def _make_sphere(stage, path: str, xyz, radius: float, color):
    from pxr import Gf, UsdGeom

    sphere = UsdGeom.Sphere.Define(stage, path)
    sphere.CreateRadiusAttr(float(radius))
    sphere.CreateDisplayColorAttr([Gf.Vec3f(float(color[0]), float(color[1]), float(color[2]))])
    return _set_translate_op(stage, path, xyz)


def _make_camera(
    stage,
    path: str,
    *,
    focal_length: float = 18.0,
    horizontal_aperture: float = 28.0,
    vertical_aperture: float = 15.75,
    near_clip: float = 0.10,
):
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(float(focal_length))
    cam.CreateHorizontalApertureAttr(float(horizontal_aperture))
    cam.CreateVerticalApertureAttr(float(vertical_aperture))
    cam.CreateClippingRangeAttr(Gf.Vec2f(max(0.02, float(near_clip)), 100000.0))
    xform = UsdGeom.Xformable(cam.GetPrim())
    xform.ClearXformOpOrder()
    translate = xform.AddTranslateOp()
    orient = xform.AddOrientOp()
    translate.Set(Gf.Vec3d(0.0, 0.0, 2.0))
    orient.Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
    return translate, orient


def _set_camera_pose(translate_op, orient_op, eye, target) -> None:
    from pxr import Gf

    quat = _look_at_quat_wxyz(eye, target)
    translate_op.Set(Gf.Vec3d(float(eye[0]), float(eye[1]), float(eye[2])))
    orient_op.Set(Gf.Quatf(float(quat[0]), Gf.Vec3f(float(quat[1]), float(quat[2]), float(quat[3]))))


def _make_lights(stage) -> None:
    from pxr import UsdLux

    dome = UsdLux.DomeLight.Define(stage, "/World/FPVVideoDomeLight")
    dome.CreateIntensityAttr(450.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/FPVVideoSun")
    sun.CreateIntensityAttr(1700.0)
    sun.CreateAngleAttr(0.45)
    _set_translate_op(stage, "/World/FPVVideoSun", [25.0, -45.0, 70.0])


def _make_camera_headlight(stage, *, intensity: float, radius: float):
    from pxr import UsdLux

    if float(intensity) <= 0.0:
        return None
    light = UsdLux.SphereLight.Define(stage, "/World/FPVVideoCameraHeadlight")
    light.CreateIntensityAttr(float(intensity))
    light.CreateRadiusAttr(max(0.05, float(radius)))
    return _set_translate_op(stage, "/World/FPVVideoCameraHeadlight", [0.0, 0.0, 2.0])


def _make_matte_opening_material(stage):
    from pxr import Gf, Sdf, UsdShade

    material = UsdShade.Material.Define(stage, "/World/FPVVideoMatteOpeningMaterial")
    shader = UsdShade.Shader.Define(stage, "/World/FPVVideoMatteOpeningMaterial/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.025, 0.027, 0.030))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _hide_decorative_opening_prims(stage) -> dict[str, Any]:
    from pxr import Gf, UsdGeom, UsdShade

    opening_tokens = (
        "door",
        "window",
        "glass",
        "frosted",
        "storefront",
        "store_front",
        "shopfront",
        "shop_front",
        "mullion",
        "door_frame",
        "window_frame",
        "windows_frames",
        "mullion",
        "entrance",
        "showcase",
        "display",
        "curtain",
        "blind",
        "pane",
        "sash",
        "transparent",
        "translucent",
        "sign",
        "logo",
        "letter",
        "weefit",
        "awning",
        "canopy",
    )
    light_tokens = (
        "emissive",
        "warning_light",
        "lamppost",
        "lamp_post",
        "streetlight",
        "street_light",
        "wall_lights",
        "neon",
        "lamp",
    )
    matte = _make_matte_opening_material(stage)
    matte_paths: list[str] = []
    hidden_light_paths: list[str] = []
    skipped = 0
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        lowered = path.lower()
        if "/fpvvideo" in lowered:
            continue
        bound_material_path = ""
        try:
            bound_material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            if bound_material:
                bound_material_path = str(bound_material.GetPath()).lower()
        except Exception:
            bound_material_path = ""
        searchable = lowered + " " + bound_material_path
        if any(token in searchable for token in light_tokens):
            try:
                UsdGeom.Imageable(prim).MakeInvisible()
                hidden_light_paths.append(path)
            except Exception:
                skipped += 1
            continue
        if not any(token in searchable for token in opening_tokens):
            continue
        try:
            imageable = UsdGeom.Imageable(prim)
            imageable.MakeInvisible()
            matte_paths.append(path)
        except Exception:
            try:
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(matte)
                display_color = prim.GetAttribute("primvars:displayColor")
                if display_color:
                    display_color.Set([Gf.Vec3f(0.025, 0.027, 0.030)])
                matte_paths.append(path)
            except Exception:
                skipped += 1
    return {
        "decorative_opening_visibility": "hidden_nonstructural_openings",
        "matte_path_count": int(len(matte_paths)),
        "hidden_light_path_count": int(len(hidden_light_paths)),
        "skipped_count": int(skipped),
        "opening_tokens": list(opening_tokens),
        "light_tokens": list(light_tokens),
        "matte_paths_first": matte_paths[:80],
        "hidden_light_paths_first": hidden_light_paths[:80],
    }


def _hide_video_debug_prims(stage) -> dict[str, Any]:
    from pxr import UsdGeom

    roots = (
        "/World/FPVVideoAgents",
        "/World/FPVVideoTargets",
        "/World/Drones",
        "/World/Debug",
        "/World/Mission",
        "/World/Mission/Debug",
        "/World/Mission/RouteTubes",
        "/World/Mission/ReferenceRoute",
    )
    hidden: list[str] = []
    skipped = 0
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not any(path == root or path.startswith(root + "/") for root in roots):
            continue
        try:
            UsdGeom.Imageable(prim).MakeInvisible()
            hidden.append(path)
        except Exception:
            skipped += 1
    return {
        "video_debug_visibility": "hidden_subtrees",
        "hidden_roots": [root for root in roots if stage.GetPrimAtPath(root).IsValid()],
        "hidden_path_count": int(len(hidden)),
        "skipped_count": int(skipped),
        "hidden_paths_first": hidden[:120],
    }


def _camera_target_for_agent(
    records,
    positions,
    frame_idx: int,
    agent_id: int,
    *,
    sampled_pos=None,
    next_pos=None,
    camera_back_offset: float = 0.10,
    camera_forward_offset: float = 0.36,
    camera_up_offset: float = 0.18,
):
    import numpy as np

    pos = np.asarray(sampled_pos if sampled_pos is not None else positions[frame_idx, agent_id], dtype=float)
    target = None
    current = records[frame_idx].get("current_target_w")
    if isinstance(current, list) and len(current) > agent_id:
        target = np.asarray(current[agent_id], dtype=float)
    if target is None or float(np.linalg.norm(target - pos)) < 0.25:
        if next_pos is not None:
            target = np.asarray(next_pos, dtype=float)
        elif frame_idx + 1 < len(positions):
            target = positions[frame_idx + 1, agent_id]
        elif frame_idx > 0:
            target = pos + (positions[frame_idx, agent_id] - positions[frame_idx - 1, agent_id])
        else:
            target = pos + np.asarray([1.0, 0.0, -0.05], dtype=float)
    direction = _normalize(target - pos, (1.0, 0.0, -0.04))
    eye = (
        pos
        + (float(camera_forward_offset) - float(camera_back_offset)) * direction
        + np.asarray([0.0, 0.0, float(camera_up_offset)], dtype=float)
    )
    look = eye + 3.0 * direction
    if look[2] > eye[2] + 1.8:
        look[2] = eye[2] + 1.8
    return eye, look


def _target_found_sets(records: list[dict[str, Any]]) -> list[set[int]]:
    found_sets: list[set[int]] = []
    last: set[int] = set()
    for record in records:
        raw = record.get("discovered_target_indices_so_far")
        if isinstance(raw, list):
            last = {int(item) for item in raw}
        found_sets.append(set(last))
    return found_sets


def _build_render_samples(records: list[dict[str, Any]], positions, *, fps: int, legacy_record_frames: bool, frame_stride: int):
    import numpy as np

    times = np.asarray([float(record.get("time_s", idx)) for idx, record in enumerate(records)], dtype=float)
    if len(times) != len(records) or len(times) < 2:
        raise ValueError("Need at least two timestamped telemetry records for FPV rendering.")
    if legacy_record_frames:
        source_indices = list(range(0, len(records), max(1, int(frame_stride))))
        if source_indices[-1] != len(records) - 1:
            source_indices.append(len(records) - 1)
        sample_times = times[source_indices]
        left_indices = np.asarray(source_indices, dtype=int)
        right_indices = np.asarray(source_indices, dtype=int)
        alphas = np.zeros(len(source_indices), dtype=float)
    else:
        fps = max(1, int(fps))
        frame_dt = 1.0 / float(fps)
        sample_times = np.arange(float(times[0]), float(times[-1]) + 1.0e-9, frame_dt, dtype=float)
        if float(sample_times[-1]) < float(times[-1]) - 1.0e-6:
            sample_times = np.append(sample_times, float(times[-1]))
        elif abs(float(sample_times[-1]) - float(times[-1])) > 1.0e-6:
            sample_times[-1] = float(times[-1])
        left_indices = np.searchsorted(times, sample_times, side="right") - 1
        left_indices = np.clip(left_indices, 0, len(records) - 1).astype(int)
        right_indices = np.clip(left_indices + 1, 0, len(records) - 1).astype(int)
        denom = times[right_indices] - times[left_indices]
        alphas = np.divide(
            sample_times - times[left_indices],
            denom,
            out=np.zeros_like(sample_times, dtype=float),
            where=np.abs(denom) > 1.0e-9,
        )
        alphas = np.clip(alphas, 0.0, 1.0)
    sampled_positions = (
        positions[left_indices] * (1.0 - alphas)[:, None, None]
        + positions[right_indices] * alphas[:, None, None]
    )
    return {
        "times": times,
        "sample_times": sample_times,
        "left_indices": left_indices,
        "right_indices": right_indices,
        "alphas": alphas,
        "sampled_positions": sampled_positions,
        "mode": "legacy_record_frames" if legacy_record_frames else "realtime_interpolated",
    }


def _slerp_unit(a, b, fraction: float):
    import numpy as np

    a = _normalize(np.asarray(a, dtype=float), (1.0, 0.0, -0.02))
    b = _normalize(np.asarray(b, dtype=float), (1.0, 0.0, -0.02))
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.9995:
        return _normalize(a + float(fraction) * (b - a), a)
    theta = math.acos(dot)
    fraction = float(np.clip(fraction, 0.0, 1.0))
    sin_theta = math.sin(theta)
    if abs(sin_theta) < 1.0e-8:
        return b
    return (
        math.sin((1.0 - fraction) * theta) / sin_theta * a
        + math.sin(fraction * theta) / sin_theta * b
    )


def _clamp_direction_pitch(direction, *, max_pitch_deg: float):
    import numpy as np

    vec = _normalize(np.asarray(direction, dtype=float), (1.0, 0.0, -0.02))
    horiz = float(np.linalg.norm(vec[:2]))
    if horiz < 1.0e-6:
        return _normalize(vec, (1.0, 0.0, -0.02))
    yaw = vec[:2] / horiz
    pitch = math.atan2(float(vec[2]), horiz)
    limit = math.radians(max(0.0, float(max_pitch_deg)))
    pitch = float(np.clip(pitch, -limit, limit))
    return np.asarray([math.cos(pitch) * yaw[0], math.cos(pitch) * yaw[1], math.sin(pitch)], dtype=float)


def _build_stabilized_camera_path(sample_times, sampled_positions, *, agent_id: int, fps: int, args: argparse.Namespace):
    import numpy as np

    fps = max(1, int(fps))
    positions = np.asarray(sampled_positions[:, agent_id, :], dtype=float)
    frame_count = int(len(positions))
    if frame_count == 0:
        raise ValueError("No sampled positions for stabilized camera path.")

    lookahead_frames = max(1, int(round(max(0.0, float(args.camera_lookahead_seconds)) * fps)))
    long_lookahead_frames = max(lookahead_frames, int(round(max(0.0, float(args.camera_long_lookahead_seconds)) * fps)))
    min_horizontal_motion = max(0.0, float(args.camera_min_horizontal_motion))
    vertical_scale = max(0.0, float(args.camera_vertical_direction_scale))
    max_turn_rad = math.radians(max(1.0, float(args.camera_max_turn_deg_per_s))) / float(fps)

    raw_dirs = []
    fallback = np.asarray([1.0, 0.0, -0.02], dtype=float)
    for idx in range(frame_count):
        future_idx = min(frame_count - 1, idx + lookahead_frames)
        past_idx = max(0, idx - max(1, lookahead_frames // 4))
        vec = positions[future_idx] - positions[past_idx]
        if float(np.linalg.norm(vec[:2])) < min_horizontal_motion:
            long_idx = min(frame_count - 1, idx + long_lookahead_frames)
            long_vec = positions[long_idx] - positions[idx]
            long_vec[2] *= vertical_scale
            if float(np.linalg.norm(long_vec[:2])) >= min_horizontal_motion:
                vec = long_vec
            else:
                vec = fallback
        else:
            vec[2] *= vertical_scale
        if float(np.linalg.norm(vec)) < 1.0e-5:
            vec = fallback
        direction = _clamp_direction_pitch(vec, max_pitch_deg=float(args.camera_max_pitch_deg))
        raw_dirs.append(direction)
        fallback = direction
    raw_dirs = np.asarray(raw_dirs, dtype=float)

    stable_dirs = np.zeros_like(raw_dirs)
    stable_dirs[0] = raw_dirs[0]
    max_step_deg = 0.0
    for idx in range(1, frame_count):
        prev = stable_dirs[idx - 1]
        desired = raw_dirs[idx]
        angle = math.acos(float(np.clip(np.dot(prev, desired), -1.0, 1.0)))
        if angle > max_turn_rad:
            desired = _slerp_unit(prev, desired, max_turn_rad / max(angle, 1.0e-8))
            angle = max_turn_rad
        stable_dirs[idx] = _clamp_direction_pitch(desired, max_pitch_deg=float(args.camera_max_pitch_deg))
        max_step_deg = max(max_step_deg, math.degrees(angle))

    base_eyes = (
        positions
        + (float(args.camera_forward_offset) - float(args.camera_back_offset)) * stable_dirs
        + np.asarray([0.0, 0.0, float(args.camera_up_offset)], dtype=float)
    )
    eyes = base_eyes.copy()
    z_smoothing = float(np.clip(float(args.camera_z_smoothing), 0.0, 0.98))
    for idx in range(1, frame_count):
        eyes[idx, 2] = z_smoothing * eyes[idx - 1, 2] + (1.0 - z_smoothing) * base_eyes[idx, 2]
    looks = eyes + 3.0 * stable_dirs

    z_steps = np.abs(np.diff(eyes[:, 2])) if frame_count > 1 else np.asarray([0.0], dtype=float)
    center_offsets = np.linalg.norm(eyes - positions, axis=1)
    return {
        "eyes": eyes,
        "looks": looks,
        "metrics": {
            "lookahead_frames": int(lookahead_frames),
            "long_lookahead_frames": int(long_lookahead_frames),
            "min_horizontal_motion_m": float(min_horizontal_motion),
            "max_camera_turn_deg_per_frame": float(max_step_deg),
            "max_camera_turn_deg_per_s_observed": float(max_step_deg * fps),
            "max_camera_z_step_m": float(np.max(z_steps)) if len(z_steps) else 0.0,
            "p95_camera_z_step_m": float(np.percentile(z_steps, 95)) if len(z_steps) else 0.0,
            "max_camera_center_offset_m": float(np.max(center_offsets)) if len(center_offsets) else 0.0,
            "p95_camera_center_offset_m": float(np.percentile(center_offsets, 95)) if len(center_offsets) else 0.0,
            "camera_model": "nose_forward_stabilized_fpv",
        },
    }


def _overlay(frame, *, agent_id: int, frame_idx: int, total_frames: int, time_s: float, found: int, total_targets: int, seed: int):
    import numpy as np

    out = np.ascontiguousarray(frame[:, :, :3])
    try:
        import cv2

        cv2.rectangle(out, (14, 12), (440, 82), (11, 18, 26), -1)
        cv2.putText(
            out,
            f"Targets found: {found}/{total_targets}",
            (28, 41),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            (245, 252, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            f"seed {seed} | UAV {agent_id} FPV | t={time_s:05.1f}s | frame {frame_idx + 1}/{total_frames}",
            (28, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (203, 224, 242),
            1,
            cv2.LINE_AA,
        )
        return out
    except Exception:
        return out


def _image_to_uint8(data):
    import numpy as np

    frame = np.asarray(data)
    if frame.ndim == 3 and frame.shape[-1] == 4:
        frame = frame[:, :, :3]
    if frame.dtype == np.uint8:
        return frame
    if float(np.nanmax(frame)) <= 1.5:
        return np.clip(frame * 255.0, 0, 255).astype(np.uint8)
    return np.clip(frame, 0, 255).astype(np.uint8)


def _as_data_array(data: Any):
    import numpy as np

    if isinstance(data, dict) and "data" in data:
        data = data["data"]
    arr = np.asarray(data)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[:, :, 0]
    return arr


def _parse_float_list(text: str) -> list[float]:
    values: list[float] = []
    for item in str(text or "").split(","):
        item = item.strip()
        if item:
            values.append(float(item))
    return values


def _finite_depth(depth, *, max_distance_m: float):
    import numpy as np

    arr = np.asarray(depth, dtype=float)
    finite = arr[np.isfinite(arr)]
    finite = finite[(finite >= 0.0) & (finite <= float(max_distance_m))]
    return finite


def _rgb_luminance(rgb):
    import numpy as np

    frame = np.asarray(rgb)
    if frame.ndim == 3 and frame.shape[-1] == 4:
        frame = frame[:, :, :3]
    if frame.dtype != np.uint8:
        if float(np.nanmax(frame)) <= 1.5:
            frame = np.clip(frame * 255.0, 0, 255).astype(np.uint8)
        else:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
    return (
        0.2126 * frame[:, :, 0].astype(float)
        + 0.7152 * frame[:, :, 1].astype(float)
        + 0.0722 * frame[:, :, 2].astype(float)
    )


def _rgb_black_mask(rgb, *, threshold: float):
    return _rgb_luminance(rgb) <= float(threshold)


def _near_depth_mask(depth, *, threshold_m: float, max_distance_m: float):
    import numpy as np

    arr = np.asarray(depth, dtype=float)
    return np.isfinite(arr) & (arr >= 0.0) & (arr <= float(max_distance_m)) & (arr < float(threshold_m))


def _mask_region_stats(mask) -> dict[str, Any]:
    import numpy as np

    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 2:
        arr = np.squeeze(arr)
    if arr.ndim != 2:
        return {"pixel_count": 0, "fraction": 0.0}
    height, width = arr.shape
    total = max(1, int(height * width))
    count = int(np.count_nonzero(arr))
    stats: dict[str, Any] = {
        "pixel_count": count,
        "fraction": float(count / total),
        "height": int(height),
        "width": int(width),
    }
    if count <= 0:
        stats.update(
            {
                "center_rect_fraction": 0.0,
                "bbox_xyxy_norm": None,
            }
        )
        return stats
    ys, xs = np.nonzero(arr)
    center_y0 = height // 4
    center_y1 = (3 * height) // 4
    center_x0 = width // 4
    center_x1 = (3 * width) // 4
    stats.update(
        {
            "center_rect_fraction": float(np.count_nonzero(arr[center_y0:center_y1, center_x0:center_x1]) / count),
            "bbox_xyxy_norm": [
                float(np.min(xs) / max(1, width - 1)),
                float(np.min(ys) / max(1, height - 1)),
                float(np.max(xs) / max(1, width - 1)),
                float(np.max(ys) / max(1, height - 1)),
            ],
        }
    )
    return stats


def _depth_stats(depth, *, args: argparse.Namespace) -> dict[str, Any]:
    import numpy as np

    arr = np.asarray(depth, dtype=float)
    total = int(arr.size)
    finite = _finite_depth(arr, max_distance_m=float(args.depth_max_distance_m))
    thresholds = [0.10, 0.20, 0.30, 0.50, 0.80, 1.20]
    stats: dict[str, Any] = {
        "finite_count": int(finite.size),
        "total_count": int(total),
        "finite_fraction": float(finite.size / max(1, total)),
        "min_m": float(np.min(finite)) if finite.size else None,
        "p05_m": float(np.percentile(finite, 5)) if finite.size else None,
        "p50_m": float(np.percentile(finite, 50)) if finite.size else None,
        "near_fraction": {},
    }
    for threshold in thresholds:
        stats["near_fraction"][f"lt_{threshold:.2f}m"] = float(np.mean(finite < threshold)) if finite.size else 0.0
    return stats


def _frame_badness(report: dict[str, Any]) -> float:
    depth_stats = report.get("depth_stats") or {}
    near = depth_stats.get("near_fraction") or {}
    near_fraction = float(near.get("lt_0.30m", 0.0) or 0.0)
    comfort_near_050 = float(near.get("lt_0.50m", 0.0) or 0.0)
    comfort_near_080 = float(near.get("lt_0.80m", 0.0) or 0.0)
    comfort_near_120 = float(near.get("lt_1.20m", 0.0) or 0.0)
    p50_depth = depth_stats.get("p50_m")
    black_fraction = float(report.get("black_fraction", 0.0) or 0.0)
    near_region = report.get("near_depth_region") if isinstance(report.get("near_depth_region"), dict) else {}
    black_region = report.get("black_region") if isinstance(report.get("black_region"), dict) else {}
    center_near = float(near_region.get("center_rect_fraction", 0.0) or 0.0)
    center_black = float(black_region.get("center_rect_fraction", 0.0) or 0.0)
    full_near = 1.0 if near_fraction >= 0.50 and center_near >= 0.20 else 0.0
    comfort_penalty = 0.45 * comfort_near_050 + 0.20 * comfort_near_080 + 0.05 * comfort_near_120
    midrange_wall_penalty = 0.0
    if p50_depth is not None:
        try:
            p50 = float(p50_depth)
            if math.isfinite(p50) and p50 > 0.0:
                midrange_wall_penalty = 0.45 * max(0.0, (5.0 - p50) / 5.0)
        except (TypeError, ValueError):
            midrange_wall_penalty = 0.0
    return float(
        near_fraction
        + comfort_penalty
        + midrange_wall_penalty
        + black_fraction
        + 0.35 * center_near
        + 0.35 * center_black
        + 0.5 * full_near
    )


def _direction_with_yaw_pitch_delta(direction, *, yaw_delta_deg: float, pitch_delta_deg: float):
    import numpy as np

    vec = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(vec))
    if norm < 1.0e-8 or not math.isfinite(norm):
        vec = np.asarray([1.0, 0.0, -0.02], dtype=float)
    else:
        vec = vec / norm
    horiz = max(1.0e-8, float(np.linalg.norm(vec[:2])))
    yaw = math.atan2(float(vec[1]), float(vec[0])) + math.radians(float(yaw_delta_deg))
    pitch = math.atan2(float(vec[2]), horiz) + math.radians(float(pitch_delta_deg))
    pitch = float(np.clip(pitch, math.radians(-35.0), math.radians(35.0)))
    return np.asarray(
        [math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)],
        dtype=float,
    )


def _camera_candidate_label(yaw_delta_deg: float, pitch_delta_deg: float) -> str:
    return f"yaw{float(yaw_delta_deg):+.0f}_pitch{float(pitch_delta_deg):+.0f}"


def _camera_candidate_score(report: dict[str, Any], *, yaw_delta_deg: float, pitch_delta_deg: float) -> float:
    angular_penalty = 0.001 * (abs(float(yaw_delta_deg)) + abs(float(pitch_delta_deg)))
    return float(report["badness_score"]) + angular_penalty


def _render_depth_report(rgb, depth, *, args: argparse.Namespace, frame_idx: int, time_s: float, eye, look, label: str) -> dict[str, Any]:
    import numpy as np

    depth_stats = _depth_stats(depth, args=args)
    hard_near_key = f"lt_{float(args.hard_near_depth_m):.2f}m"
    near_fraction = float(depth_stats["near_fraction"].get(hard_near_key, 0.0))
    near_mask = _near_depth_mask(
        depth,
        threshold_m=float(args.hard_near_depth_m),
        max_distance_m=float(args.depth_max_distance_m),
    )
    black_mask = _rgb_black_mask(rgb, threshold=float(args.black_pixel_threshold))
    black_fraction = float(np.mean(black_mask))
    badness_score = _frame_badness(
        {
            "depth_stats": depth_stats,
            "near_depth_region": _mask_region_stats(near_mask),
            "black_fraction": float(black_fraction),
            "black_region": _mask_region_stats(black_mask),
        }
    )
    report = {
        "frame_idx": int(frame_idx),
        "time_s": float(time_s),
        "eye": [float(value) for value in eye],
        "look": [float(value) for value in look],
        "candidate_label": str(label),
        "depth_stats": depth_stats,
        "near_depth_region": _mask_region_stats(near_mask),
        "black_fraction": float(black_fraction),
        "black_region": _mask_region_stats(black_mask),
        "hard_fail": bool(
            near_fraction >= float(args.hard_near_pixel_fraction)
            or black_fraction >= float(args.black_frame_fraction)
        ),
    }
    report["badness_score"] = float(badness_score)
    return report


def render_videos(args: argparse.Namespace) -> dict[str, Any]:
    import numpy as np
    from isaacsim import SimulationApp

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    debug_path = output_dir / "fpv_render_debug.jsonl"
    if debug_path.exists():
        debug_path.unlink()

    def log(message: str, **payload: Any) -> None:
        with debug_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"message": message, **payload}, ensure_ascii=False) + "\n")

    row_dir = Path(args.row_dir)
    payload = _load_replay(row_dir)
    visual_integrity = evaluate_visual_integrity(
        row_dir,
        min_separation_m=float(args.visual_integrity_min_separation_m),
    )
    _write_json(row_dir / "visual_integrity_gate.json", visual_integrity)
    _write_json(output_dir / "source_visual_integrity_gate.json", visual_integrity)
    if not bool(visual_integrity.get("video_export_allowed")):
        raise RuntimeError(
            "Source row is not eligible for IsaacLab video export: "
            + json.dumps(visual_integrity, sort_keys=True)
        )
    records = payload["records"]
    gate = payload["gate"]
    summary = payload["summary"]
    hidden = payload["hidden"]
    city_usd = Path(str(gate.get("city_usd") or ""))
    if not city_usd.is_file():
        raise FileNotFoundError(f"Missing city USD: {city_usd}")

    positions = _np_array([record["root_pos_w"] for record in records], dtype=float)
    if positions.ndim != 3 or positions.shape[1] != 8 or positions.shape[2] != 3:
        raise ValueError(f"Expected positions shape [frames,8,3], got {positions.shape}")
    found_sets = _target_found_sets(records)
    samples = _build_render_samples(
        records,
        positions,
        fps=int(args.fps),
        legacy_record_frames=bool(args.legacy_record_frames),
        frame_stride=int(args.frame_stride),
    )
    sample_times = samples["sample_times"]
    left_indices = samples["left_indices"]
    sampled_positions = samples["sampled_positions"]
    targets = _np_array(hidden.get("targets") or [], dtype=float)
    seed = int(summary.get("seed", gate.get("seed", 2026070108)))
    if args.agent >= 0:
        agent_ids = [int(args.agent)]
    else:
        agent_ids = list(range(int(positions.shape[1])))

    app = SimulationApp({"headless": bool(args.headless), "width": int(args.width), "height": int(args.height)})
    try:
        import carb.settings
        import imageio.v2 as imageio
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf

        context = omni.usd.get_context()
        log("open_stage_start", city_usd=str(city_usd))
        if not context.open_stage(str(city_usd)):
            raise RuntimeError(f"Failed to open city USD: {city_usd}")
        for _ in range(max(1, int(args.warmup_frames))):
            app.update()
        stage = context.get_stage()
        if stage is None:
            raise RuntimeError("No active USD stage after opening city scene.")
        _make_lights(stage)
        headlight_op = _make_camera_headlight(
            stage,
            intensity=float(args.camera_headlight_intensity),
            radius=float(args.camera_headlight_radius),
        )
        visibility_reports = {
            "debug_prims": _hide_video_debug_prims(stage),
            "decorative_openings": (
                {"decorative_opening_visibility": "kept_visible"}
                if bool(args.keep_decorative_openings)
                else _hide_decorative_opening_prims(stage)
            ),
        }
        log("stage_ready", visibility_reports=visibility_reports)

        agent_ops = []
        palette = [
            (0.15, 0.42, 1.0),
            (1.0, 0.42, 0.10),
            (0.15, 0.78, 0.28),
            (0.95, 0.18, 0.20),
            (0.66, 0.34, 0.92),
            (0.55, 0.36, 0.20),
            (0.10, 0.78, 0.78),
            (0.92, 0.75, 0.20),
        ]
        if bool(args.show_agent_markers):
            for agent_id in range(positions.shape[1]):
                path = f"/World/FPVVideoAgents/uav_{agent_id:02d}"
                op = _make_sphere(stage, path, positions[0, agent_id], 0.16, palette[agent_id % len(palette)])
                agent_ops.append(op)

        target_ops = []
        if bool(args.show_target_markers):
            for target_id, target in enumerate(targets):
                path = f"/World/FPVVideoTargets/target_{target_id:02d}"
                op = _make_sphere(stage, path, [target[0], target[1], target[2] - 100.0], 0.34, (0.05, 1.0, 0.25))
                target_ops.append(op)

        camera_path = "/World/FPVVideoCamera"
        cam_translate, cam_orient = _make_camera(
            stage,
            camera_path,
            focal_length=float(args.camera_focal_length),
            horizontal_aperture=float(args.camera_horizontal_aperture),
            vertical_aperture=float(args.camera_vertical_aperture),
            near_clip=float(args.camera_near_clip),
        )

        carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)
        carb.settings.get_settings().set("rtx/post/dlss/execMode", 2)
        rep.orchestrator.set_capture_on_play(False)
        render_product = rep.create.render_product(camera_path, resolution=(int(args.width), int(args.height)))
        annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        annotator.attach(render_product)
        depth_annotator = None
        if bool(args.enable_camera_occlusion_avoidance):
            depth_annotator = rep.AnnotatorRegistry.get_annotator("distance_to_camera", device="cpu")
            depth_annotator.attach(render_product)
        rep.orchestrator.preview()
        for _ in range(4):
            rep.orchestrator.step(rt_subframes=max(1, int(args.rt_subframes)), delta_time=0.0, pause_timeline=False)

        videos = []
        render_frame_count = int(len(sample_times))
        if int(args.max_render_frames) > 0:
            render_frame_count = min(render_frame_count, int(args.max_render_frames))
        for agent_id in agent_ids:
            video_path = output_dir / f"seed{seed}_proposed_uav{agent_id:02d}_fpv.mp4"
            writer = imageio.get_writer(
                str(video_path),
                fps=max(1, int(args.fps)),
                codec="libx264",
                quality=max(1, min(10, int(args.video_quality))),
                macro_block_size=16,
                output_params=[
                    "-pix_fmt",
                    "yuv420p",
                    "-profile:v",
                    "high",
                    "-level",
                    "4.1",
                    "-movflags",
                    "+faststart",
                ],
            )
            frames_written = 0
            occlusion_events: list[dict[str, Any]] = []
            last_candidate_offset: tuple[float, float] | None = None
            stable_camera = None
            if str(args.camera_mode) == "stable_velocity":
                stable_camera = _build_stabilized_camera_path(
                    sample_times,
                    sampled_positions,
                    agent_id=int(agent_id),
                    fps=int(args.fps),
                    args=args,
                )
            camera_metrics = stable_camera["metrics"] if stable_camera else {}
            log("agent_render_start", agent_id=int(agent_id), output=str(video_path), camera_metrics=camera_metrics)
            try:
                for out_idx, sample_time in enumerate(sample_times[:render_frame_count]):
                    source_idx = int(left_indices[out_idx])
                    current_positions = sampled_positions[out_idx]
                    for marker_id, op in enumerate(agent_ops):
                        pos = current_positions[marker_id]
                        op.Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
                    found = found_sets[source_idx]
                    for target_id, op in enumerate(target_ops):
                        target = targets[target_id]
                        z = float(target[2]) if target_id in found else float(target[2] - 100.0)
                        op.Set(Gf.Vec3d(float(target[0]), float(target[1]), z))
                    if stable_camera is not None:
                        eye = stable_camera["eyes"][out_idx]
                        look = stable_camera["looks"][out_idx]
                    else:
                        next_pos = None
                        if out_idx + 1 < len(sample_times):
                            next_pos = sampled_positions[out_idx + 1, agent_id]
                        eye, look = _camera_target_for_agent(
                            records,
                            positions,
                            source_idx,
                            agent_id,
                            sampled_pos=current_positions[agent_id],
                            next_pos=next_pos,
                            camera_back_offset=float(args.camera_back_offset),
                            camera_forward_offset=float(args.camera_forward_offset),
                            camera_up_offset=float(args.camera_up_offset),
                        )
                    def capture_pose(c_eye, c_look, label: str, *, yaw_delta_deg: float = 0.0, pitch_delta_deg: float = 0.0):
                        _set_camera_pose(cam_translate, cam_orient, c_eye, c_look)
                        if headlight_op is not None:
                            headlight_op.Set(Gf.Vec3d(float(c_eye[0]), float(c_eye[1]), float(c_eye[2])))
                        rep.orchestrator.step(
                            rt_subframes=max(1, int(args.rt_subframes)),
                            delta_time=0.0,
                            pause_timeline=False,
                        )
                        rgb_data = annotator.get_data()
                        if rgb_data is None:
                            return None, None
                        rgb_frame = _image_to_uint8(rgb_data)
                        if depth_annotator is None:
                            return None, rgb_frame
                        depth = _as_data_array(depth_annotator.get_data())
                        report = _render_depth_report(
                            rgb_frame,
                            depth,
                            args=args,
                            frame_idx=int(out_idx),
                            time_s=float(sample_time),
                            eye=c_eye,
                            look=c_look,
                            label=label,
                        )
                        report["candidate_yaw_delta_deg"] = float(yaw_delta_deg)
                        report["candidate_pitch_delta_deg"] = float(pitch_delta_deg)
                        report["candidate_angular_penalty"] = float(
                            0.001 * (abs(float(yaw_delta_deg)) + abs(float(pitch_delta_deg)))
                        )
                        report["candidate_score_with_penalty"] = float(
                            report["badness_score"] + report["candidate_angular_penalty"]
                        )
                        return report, rgb_frame

                    report, rgb_frame = capture_pose(eye, look, "base")
                    if rgb_frame is None:
                        continue
                    if bool(args.enable_camera_occlusion_avoidance) and report is not None:
                        soft_threshold = float(args.camera_occlusion_soft_badness_threshold)
                        soft_trigger = bool(soft_threshold > 0.0 and float(report["badness_score"]) >= soft_threshold)
                        if bool(report["hard_fail"]) or soft_trigger:
                            base_report = dict(report)
                            best_report = report
                            best_rgb = rgb_frame
                            base_direction = np.asarray(look, dtype=float) - np.asarray(eye, dtype=float)
                            yaw_candidates = _parse_float_list(str(args.camera_occlusion_yaw_deg_candidates))
                            pitch_candidates = _parse_float_list(str(args.camera_occlusion_pitch_deg_candidates))
                            if not yaw_candidates:
                                yaw_candidates = [0.0]
                            if not pitch_candidates:
                                pitch_candidates = [0.0]
                            accept_score = float(args.camera_occlusion_accept_score)
                            candidate_eval_count = 0
                            search_reused_last = False
                            search_early_accept = False
                            candidate_offsets: list[tuple[float, float]] = []
                            if bool(args.camera_occlusion_reuse_last_candidate) and last_candidate_offset is not None:
                                candidate_offsets.append(last_candidate_offset)
                            candidate_offsets.extend(
                                (float(yaw_delta), float(pitch_delta))
                                for yaw_delta in yaw_candidates
                                for pitch_delta in pitch_candidates
                            )
                            seen_offsets: set[tuple[float, float]] = {(0.0, 0.0)}
                            last_key = (
                                (round(float(last_candidate_offset[0]), 6), round(float(last_candidate_offset[1]), 6))
                                if last_candidate_offset is not None
                                else None
                            )
                            for yaw_delta, pitch_delta in candidate_offsets:
                                key = (round(float(yaw_delta), 6), round(float(pitch_delta), 6))
                                if key in seen_offsets:
                                    continue
                                seen_offsets.add(key)
                                if last_key is not None and key == last_key:
                                    search_reused_last = True
                                direction = _direction_with_yaw_pitch_delta(
                                    base_direction,
                                    yaw_delta_deg=float(yaw_delta),
                                    pitch_delta_deg=float(pitch_delta),
                                )
                                candidate_look = np.asarray(eye, dtype=float) + 3.0 * direction
                                candidate_report, candidate_rgb = capture_pose(
                                    eye,
                                    candidate_look,
                                    _camera_candidate_label(float(yaw_delta), float(pitch_delta)),
                                    yaw_delta_deg=float(yaw_delta),
                                    pitch_delta_deg=float(pitch_delta),
                                )
                                if candidate_report is None or candidate_rgb is None:
                                    continue
                                candidate_eval_count += 1
                                candidate_score = float(
                                    candidate_report.get(
                                        "candidate_score_with_penalty",
                                        _camera_candidate_score(
                                            candidate_report,
                                            yaw_delta_deg=float(yaw_delta),
                                            pitch_delta_deg=float(pitch_delta),
                                        ),
                                    )
                                )
                                best_score = float(best_report.get("candidate_score_with_penalty", best_report["badness_score"]))
                                candidate_hard_fail = bool(candidate_report.get("hard_fail", False))
                                best_hard_fail = bool(best_report.get("hard_fail", False))
                                candidate_is_better = (
                                    (best_hard_fail and not candidate_hard_fail)
                                    or (candidate_hard_fail == best_hard_fail and candidate_score < best_score)
                                )
                                if candidate_is_better:
                                    best_report = candidate_report
                                    best_rgb = candidate_rgb
                                if accept_score > 0.0 and not candidate_hard_fail and candidate_score <= accept_score:
                                    search_early_accept = True
                                    break
                            report = best_report
                            rgb_frame = best_rgb
                            if str(report.get("candidate_label")) != "base" and not bool(report.get("hard_fail")):
                                last_candidate_offset = (
                                    float(report.get("candidate_yaw_delta_deg", 0.0) or 0.0),
                                    float(report.get("candidate_pitch_delta_deg", 0.0) or 0.0),
                                )
                            else:
                                last_candidate_offset = None
                            occlusion_events.append(
                                {
                                    "frame_idx": int(out_idx),
                                    "time_s": float(sample_time),
                                    "base_hard_fail": bool(base_report.get("hard_fail")),
                                    "base_badness_score": float(base_report.get("badness_score", 0.0) or 0.0),
                                    "base_soft_badness_trigger": bool(soft_trigger),
                                    "selected_label": str(report.get("candidate_label")),
                                    "selected_hard_fail": bool(report.get("hard_fail")),
                                    "selected_badness_score": float(report.get("badness_score", 0.0) or 0.0),
                                    "selected_yaw_delta_deg": float(report.get("candidate_yaw_delta_deg", 0.0) or 0.0),
                                    "selected_pitch_delta_deg": float(report.get("candidate_pitch_delta_deg", 0.0) or 0.0),
                                    "candidate_search_eval_count": int(candidate_eval_count),
                                    "candidate_search_reused_last": bool(search_reused_last),
                                    "candidate_search_early_accept": bool(search_early_accept),
                                    "candidate_search_accept_score": float(accept_score),
                                }
                            )
                        else:
                            last_candidate_offset = None
                    else:
                        report = None
                    frame = _overlay(
                        rgb_frame,
                        agent_id=agent_id,
                        frame_idx=out_idx,
                        total_frames=render_frame_count,
                        time_s=float(sample_time),
                        found=len(found),
                        total_targets=int(hidden.get("target_count", len(targets))),
                        seed=seed,
                    )
                    writer.append_data(frame[:, :, :3].copy())
                    frames_written += 1
            finally:
                writer.close()
            videos.append(
                {
                    "agent_id": int(agent_id),
                    "path": str(video_path),
                    "frames_written": int(frames_written),
                    "size_bytes": int(video_path.stat().st_size) if video_path.is_file() else 0,
                    "camera_metrics": camera_metrics,
                    "camera_occlusion_intervention_count": int(len(occlusion_events)),
                    "camera_occlusion_soft_trigger_count": int(
                        sum(1 for item in occlusion_events if bool(item.get("base_soft_badness_trigger")))
                    ),
                    "camera_occlusion_unresolved_hard_failure_count": int(
                        sum(1 for item in occlusion_events if bool(item.get("selected_hard_fail")))
                    ),
                    "camera_occlusion_events_first": occlusion_events[:80],
                }
            )
            log("agent_render_done", agent_id=int(agent_id), frames_written=int(frames_written))

        try:
            annotator.detach(render_product)
            if depth_annotator is not None:
                depth_annotator.detach(render_product)
        except Exception:
            pass

        final_found = len(found_sets[-1]) if found_sets else 0
        summary_payload = {
            "schema": "md_qd_swarm_s4_s5_e10_fpv_video_summary_v1",
            "row_dir": str(row_dir),
            "city_usd": str(city_usd),
            "hidden_manifest": str(payload["hidden_manifest"]),
            "seed": seed,
            "method": str(summary.get("method", "proposed_descriptor_conditioned_qd_rl")),
            "source_policy_updates": int(len(records)),
            "source_time_start_s": float(samples["times"][0]),
            "source_time_end_s": float(samples["times"][-1]),
            "source_duration_s": float(samples["times"][-1] - samples["times"][0]),
            "render_mode": str(samples["mode"]),
            "rendered_frame_count": int(render_frame_count),
            "rendered_video_duration_s": float(render_frame_count / max(1, int(args.fps))),
            "frame_stride": int(args.frame_stride),
            "max_render_frames": int(args.max_render_frames),
            "fps": int(args.fps),
            "resolution": [int(args.width), int(args.height)],
            "camera_mode": str(args.camera_mode),
            "camera_back_offset_m": float(args.camera_back_offset),
            "camera_forward_offset_m": float(args.camera_forward_offset),
            "camera_up_offset_m": float(args.camera_up_offset),
            "camera_focal_length": float(args.camera_focal_length),
            "camera_horizontal_aperture": float(args.camera_horizontal_aperture),
            "camera_vertical_aperture": float(args.camera_vertical_aperture),
            "camera_near_clip": float(args.camera_near_clip),
            "camera_lookahead_seconds": float(args.camera_lookahead_seconds),
            "camera_long_lookahead_seconds": float(args.camera_long_lookahead_seconds),
            "camera_min_horizontal_motion": float(args.camera_min_horizontal_motion),
            "camera_max_turn_deg_per_s": float(args.camera_max_turn_deg_per_s),
            "camera_max_pitch_deg": float(args.camera_max_pitch_deg),
            "camera_vertical_direction_scale": float(args.camera_vertical_direction_scale),
            "camera_z_smoothing": float(args.camera_z_smoothing),
            "camera_headlight_intensity": float(args.camera_headlight_intensity),
            "camera_headlight_radius": float(args.camera_headlight_radius),
            "enable_camera_occlusion_avoidance": bool(args.enable_camera_occlusion_avoidance),
            "camera_occlusion_soft_badness_threshold": float(args.camera_occlusion_soft_badness_threshold),
            "camera_occlusion_yaw_deg_candidates": str(args.camera_occlusion_yaw_deg_candidates),
            "camera_occlusion_pitch_deg_candidates": str(args.camera_occlusion_pitch_deg_candidates),
            "camera_occlusion_accept_score": float(args.camera_occlusion_accept_score),
            "camera_occlusion_reuse_last_candidate": bool(args.camera_occlusion_reuse_last_candidate),
            "hard_near_depth_m": float(args.hard_near_depth_m),
            "hard_near_pixel_fraction": float(args.hard_near_pixel_fraction),
            "black_pixel_threshold": float(args.black_pixel_threshold),
            "black_frame_fraction": float(args.black_frame_fraction),
            "show_agent_markers": bool(args.show_agent_markers),
            "show_target_markers": bool(args.show_target_markers),
            "keep_decorative_openings": bool(args.keep_decorative_openings),
            "video_quality": int(args.video_quality),
            "visibility_reports": visibility_reports,
            "final_found_count": int(final_found),
            "target_count": int(hidden.get("target_count", len(targets))),
            "videos": videos,
            "claim_boundary": [
                "Videos are post-hoc FPV renders from accepted live telemetry.",
                "Hidden target coordinates are used only for visualization markers and the after-the-fact counter, not by the planner.",
                "The left-top count uses discovered_target_indices_so_far from the accepted telemetry records.",
            ],
        }
        _write_json(output_dir / "fpv_video_summary.json", summary_payload)
        print(json.dumps(summary_payload, indent=2, ensure_ascii=False))
        return summary_payload
    except BaseException:
        error_text = traceback.format_exc()
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "fpv_render_error.txt").write_text(error_text, encoding="utf-8")
        raise
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=True)


def main() -> int:
    args = _build_argparser().parse_args()
    if args.dry_run_imports:
        from isaacsim import SimulationApp

        app = SimulationApp({"headless": True, "width": 320, "height": 240})
        try:
            import omni.replicator.core  # noqa: F401
        finally:
            app.close(wait_for_replicator=False, skip_cleanup=True)
        import imageio.v2  # noqa: F401

        print("FPV_RENDER_IMPORTS_OK")
        return 0
    try:
        render_videos(args)
        return 0
    except Exception:
        print(traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
