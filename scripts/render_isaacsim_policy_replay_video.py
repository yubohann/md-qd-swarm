"""Render a completed policy replay to MP4 with IsaacSim/Replicator."""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import numpy as np

from envs.mission_spec import MissionSpec
from envs.public_adapters.simple_swarm_env import SimpleSwarmEnv
from mdqd.io import load_structured_config, write_json


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_argparser() -> argparse.ArgumentParser:
    root = project_root()
    replay_dir = root / "results" / "isaacsim_policy_replay" / "final_gpu_long_patch12_20260619_rescue_s71_complete_seed543"
    default_drone_usd = root.parents[1] / "assets" / "new" / "cf2x.usd"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mission", default=str(root / "configs" / "missions" / "rescue_search_3d.yaml"))
    parser.add_argument("--replay-dir", default=str(replay_dir))
    parser.add_argument("--output", default=str(root / "results" / "videos" / "rescue_search_3d_lite_s71_seed543_complete_isaacsim.mp4"))
    parser.add_argument("--drone-usd", default=str(default_drone_usd))
    parser.add_argument("--drone-scale", type=float, default=5.0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--hold-final-frames", type=int, default=36)
    parser.add_argument("--trail", type=int, default=44)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--headless", action="store_true", default=True)
    return parser


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _debug_log(path: Path, message: str, **payload) -> None:
    record = {"message": message, **payload}
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def _first_match(directory: Path, suffix: str) -> Path:
    matches = sorted(directory.glob(f"*{suffix}"))
    if not matches:
        raise FileNotFoundError(f"No file matching *{suffix} under {directory}")
    return matches[0]


def _load_policy_replay(replay_dir: Path) -> tuple[dict, np.ndarray]:
    report = _read_json(_first_match(replay_dir, "_policy_replay_report.json"))
    payload = _read_json(_first_match(replay_dir, "_policy_replay_trajectory.json"))
    trajectory = np.asarray(payload["trajectory"], dtype=float)
    if trajectory.ndim != 3:
        raise ValueError(f"Expected trajectory shape [frames, agents, xy], got {trajectory.shape}")
    if trajectory.shape[2] == 2:
        altitude = np.full((*trajectory.shape[:2], 1), 2.0, dtype=float)
        trajectory = np.concatenate([trajectory, altitude], axis=2)
    return report, trajectory


def _recreate_env(mission_path: Path, report: dict) -> SimpleSwarmEnv:
    mission = MissionSpec.from_dict(load_structured_config(mission_path))
    env = SimpleSwarmEnv(mission, seed=int(report.get("seed", 543)), horizon=int(report.get("horizon", mission.time_limit)))
    env.reset()
    return env


def _target_found_history(env: SimpleSwarmEnv, trajectory: np.ndarray) -> np.ndarray:
    found = np.zeros(len(env.targets), dtype=bool)
    history = []
    for frame in trajectory[:, :, :2]:
        if len(env.targets):
            dists = np.linalg.norm(frame[:, None, :] - env.targets[None, :, :], axis=2)
            found = np.logical_or(found, np.any(dists <= env.sensor_range, axis=0))
        history.append(found.copy())
    return np.asarray(history, dtype=bool)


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


def _make_cube(stage, path: str, xyz, scale, color):
    from pxr import Gf, UsdGeom

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.CreateDisplayColorAttr([Gf.Vec3f(*[float(c) for c in color])])
    prim = cube.GetPrim()
    translate = _set_translate(prim, xyz)
    _set_scale(prim, scale)
    return cube, translate


def _make_sphere(stage, path: str, xyz, radius: float, color):
    from pxr import Gf, UsdGeom

    sphere = UsdGeom.Sphere.Define(stage, path)
    sphere.CreateRadiusAttr(float(radius))
    color_attr = sphere.CreateDisplayColorAttr([Gf.Vec3f(*[float(c) for c in color])])
    translate = _set_translate(sphere.GetPrim(), xyz)
    return sphere, translate, color_attr


def _make_cylinder(stage, path: str, xyz, radius: float, height: float, color):
    from pxr import Gf, UsdGeom

    cyl = UsdGeom.Cylinder.Define(stage, path)
    cyl.CreateRadiusAttr(float(radius))
    cyl.CreateHeightAttr(float(height))
    cyl.CreateDisplayColorAttr([Gf.Vec3f(*[float(c) for c in color])])
    translate = _set_translate(cyl.GetPrim(), xyz)
    return cyl, translate


def _make_curve(stage, path: str, color, width: float = 0.06):
    from pxr import Gf, UsdGeom

    curve = UsdGeom.BasisCurves.Define(stage, path)
    curve.CreateTypeAttr("linear")
    curve.CreateCurveVertexCountsAttr([1])
    curve.CreatePointsAttr([Gf.Vec3f(0.0, 0.0, -10.0)])
    curve.CreateWidthsAttr([float(width)])
    curve.CreateDisplayColorAttr([Gf.Vec3f(*[float(c) for c in color])])
    return curve


def _make_drone_model(stage, path: str, asset_path: str, xyz, scale: float, debug_path: Path | None = None):
    from pxr import UsdGeom

    if "://" in asset_path:
        reference_path = asset_path
    else:
        local_asset = Path(asset_path)
        if not local_asset.exists():
            raise FileNotFoundError(f"Drone USD asset is missing: {asset_path}")
        reference_path = local_asset.resolve().as_posix()
    if debug_path is not None:
        _debug_log(debug_path, "drone_define_xform_start", prim_path=path, reference_path=reference_path)
    xform = UsdGeom.Xform.Define(stage, path)
    prim = xform.GetPrim()
    if debug_path is not None:
        _debug_log(debug_path, "drone_add_reference_start", prim_path=path)
    prim.GetReferences().AddReference(reference_path)
    if debug_path is not None:
        _debug_log(debug_path, "drone_add_reference_done", prim_path=path)
    translate = _set_translate(prim, xyz)
    if debug_path is not None:
        _debug_log(debug_path, "drone_translate_op_done", prim_path=path)
    _set_scale(prim, [float(scale), float(scale), float(scale)])
    if debug_path is not None:
        _debug_log(debug_path, "drone_scale_op_done", prim_path=path)
    return xform, translate


def _update_curve(curve, points: np.ndarray) -> None:
    from pxr import Gf

    if len(points) < 2:
        points = np.repeat(points[:1], 2, axis=0) if len(points) else np.asarray([[0.0, 0.0, -10.0], [0.0, 0.0, -10.0]])
    curve.GetCurveVertexCountsAttr().Set([int(len(points))])
    curve.GetPointsAttr().Set([Gf.Vec3f(float(x), float(y), float(z)) for x, y, z in points])
    curve.GetWidthsAttr().Set([0.075 for _ in range(int(len(points)))])


def _make_lights(stage) -> None:
    from pxr import Gf, UsdLux

    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(450.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(1400.0)
    sun.CreateAngleAttr(0.35)
    _set_translate(sun.GetPrim(), [25.0, -45.0, 65.0])
    UsdLux.SphereLight.Define(stage, "/World/SoftFill").CreateIntensityAttr(5000.0)
    fill = stage.GetPrimAtPath("/World/SoftFill")
    _set_translate(fill, [25.0, 25.0, 28.0])


def _checkpoint_label(report: dict) -> str:
    checkpoint = str(report.get("checkpoint", ""))
    run_name = Path(checkpoint).parent.name if checkpoint else ""
    return run_name.split("_")[-1] if run_name else "unknown"


def _overlay(frame: np.ndarray, *, frame_idx: int, total_frames: int, found: int, target_count: int, report: dict) -> np.ndarray:
    try:
        import cv2

        out = np.ascontiguousarray(frame[:, :, :3])
        cv2.rectangle(out, (18, 16), (860, 74), (15, 22, 30), -1)
        text = (
            f"{report.get('mission_id', 'mission')} | checkpoint {_checkpoint_label(report)} | cf2x model | "
            f"frame {frame_idx:03d}/{total_frames - 1:03d} | "
            f"targets {found}/{target_count} | success {float(report.get('metrics', {}).get('success_rate', 0.0)):.1f}"
        )
        cv2.putText(out, text, (30, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 245, 255), 2, cv2.LINE_AA)
        return out
    except BaseException:
        return frame[:, :, :3]


def render_video(
    *,
    mission_path: Path,
    replay_dir: Path,
    output_path: Path,
    width: int,
    height: int,
    fps: int,
    hold_final_frames: int,
    trail: int,
    frame_stride: int,
    headless: bool,
    drone_usd: str,
    drone_scale: float,
) -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    debug_path = output_path.with_suffix(".render_debug.jsonl")
    if debug_path.exists():
        debug_path.unlink()
    _debug_log(debug_path, "start", drone_usd=drone_usd)
    report, trajectory = _load_policy_replay(replay_dir)
    _debug_log(debug_path, "loaded_replay", frames=int(len(trajectory)), agents=int(trajectory.shape[1]))
    env = _recreate_env(mission_path, report)
    _debug_log(debug_path, "recreated_env", targets=int(len(env.targets)), obstacles=int(len(env.obstacles)))
    found_history = _target_found_history(env, trajectory)
    _debug_log(debug_path, "computed_found_history")

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": bool(headless), "width": int(width), "height": int(height)})
    _debug_log(debug_path, "simulation_app_started")
    try:
        import carb.settings
        import imageio.v2 as imageio
        import omni.replicator.core as rep
        import omni.usd
        from isaacsim.core.utils.viewports import set_camera_view
        from pxr import Gf, UsdGeom

        context = omni.usd.get_context()
        context.new_stage()
        stage = context.get_stage()
        _debug_log(debug_path, "stage_created")
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        _debug_log(debug_path, "stage_units_set")
        UsdGeom.Xform.Define(stage, "/World")
        _debug_log(debug_path, "world_defined")
        _make_lights(stage)
        _debug_log(debug_path, "lights_created")

        _make_cube(
            stage,
            "/World/Ground",
            [env.map_x / 2.0, env.map_y / 2.0, -0.05],
            [env.map_x / 2.0, env.map_y / 2.0, 0.05],
            (0.34, 0.39, 0.40),
        )
        _debug_log(debug_path, "ground_created")
        _make_cube(
            stage,
            "/World/MapBorder",
            [env.map_x / 2.0, env.map_y / 2.0, 0.03],
            [env.map_x / 2.0 + 0.25, env.map_y / 2.0 + 0.25, 0.035],
            (0.18, 0.22, 0.24),
        )
        _debug_log(debug_path, "border_created")
        for i, obstacle in enumerate(env.obstacles):
            _make_cylinder(
                stage,
                f"/World/Obstacles/obs_{i:02d}",
                [float(obstacle[0]), float(obstacle[1]), 1.25],
                env.obstacle_radius,
                2.5,
                (0.72, 0.18, 0.15),
            )
        _debug_log(debug_path, "obstacles_created", count=int(len(env.obstacles)))

        target_colors = []
        for i, target in enumerate(env.targets):
            _sphere, _op, color_attr = _make_sphere(
                stage,
                f"/World/Targets/target_{i:02d}",
                [float(target[0]), float(target[1]), 0.42],
                0.46,
                (0.10, 0.70, 0.28),
            )
            target_colors.append(color_attr)
            _make_cylinder(
                stage,
                f"/World/Targets/target_{i:02d}_marker",
                [float(target[0]), float(target[1]), 0.08],
                0.65,
                0.06,
                (0.08, 0.35, 0.16),
            )
        _debug_log(debug_path, "targets_created", count=int(len(env.targets)))

        palette = [
            (0.10, 0.42, 0.95),
            (0.95, 0.36, 0.10),
            (0.12, 0.74, 0.28),
            (0.88, 0.18, 0.20),
            (0.58, 0.32, 0.78),
            (0.56, 0.32, 0.22),
        ]
        uav_ops: list[object] = []
        uav_label_ops: list[object] = []
        for agent_id in range(trajectory.shape[1]):
            color = palette[agent_id % len(palette)]
            p0 = trajectory[0, agent_id]
            _debug_log(debug_path, "drone_create_start", agent_id=int(agent_id))
            _drone, drone_op = _make_drone_model(
                stage,
                f"/World/UAVs/uav_{agent_id:02d}",
                drone_usd,
                p0,
                float(drone_scale),
                debug_path,
            )
            _debug_log(debug_path, "drone_model_created", agent_id=int(agent_id))
            uav_ops.append(drone_op)
            _label, label_op, _ = _make_sphere(
                stage,
                f"/World/UAVLabels/uav_{agent_id:02d}",
                p0 + np.asarray([0.0, 0.0, 0.75]),
                0.12,
                color,
            )
            uav_label_ops.append(label_op)
        _debug_log(debug_path, "drones_created", count=int(len(uav_ops)))

        curves = [
            _make_curve(stage, f"/World/Trails/uav_{agent_id:02d}", palette[agent_id % len(palette)], width=0.075)
            for agent_id in range(trajectory.shape[1])
        ]

        camera_path = "/World/ReplayCamera"
        UsdGeom.Camera.Define(stage, camera_path)
        set_camera_view(
            eye=[72.0, -54.0, 50.0],
            target=[25.0, 25.0, 2.0],
            camera_prim_path=camera_path,
        )
        stage.GetPrimAtPath(camera_path).GetAttribute("focalLength").Set(24.0)

        carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)
        carb.settings.get_settings().set("rtx/post/dlss/execMode", 2)
        rep.orchestrator.set_capture_on_play(False)

        render_product = rep.create.render_product(camera_path, resolution=(int(width), int(height)))
        annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        annotator.attach(render_product)
        rep.orchestrator.preview()
        _debug_log(debug_path, "replicator_ready")
        writer = imageio.get_writer(str(output_path), fps=max(1, int(fps)), codec="libx264", quality=8, macro_block_size=16)
        frames_written = 0
        try:
            for _ in range(4):
                rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=False)
            stride = max(1, int(frame_stride))
            frame_indices = list(range(0, len(trajectory), stride))
            if frame_indices[-1] != len(trajectory) - 1:
                frame_indices.append(len(trajectory) - 1)
            frame_indices = frame_indices + [len(trajectory) - 1] * max(0, int(hold_final_frames))
            _debug_log(debug_path, "frame_loop_start", output_frames=int(len(frame_indices)))
            for out_idx, source_idx in enumerate(frame_indices):
                frame = trajectory[source_idx]
                for agent_id, op in enumerate(uav_ops):
                    pos = frame[agent_id]
                    op.Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
                    uav_label_ops[agent_id].Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2] + 0.75)))
                    start = max(0, source_idx - int(trail))
                    _update_curve(curves[agent_id], trajectory[start : source_idx + 1, agent_id, :])

                for attr, is_found in zip(target_colors, found_history[source_idx]):
                    color = (0.05, 1.0, 0.32) if bool(is_found) else (0.10, 0.70, 0.28)
                    attr.Set([Gf.Vec3f(*color)])

                rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=False)
                data = annotator.get_data()
                if data is None or not hasattr(data, "shape") or data.size == 0:
                    continue
                found = int(found_history[source_idx].sum()) if len(found_history[source_idx]) else 0
                frame_rgb = _overlay(
                    np.asarray(data),
                    frame_idx=source_idx,
                    total_frames=len(trajectory),
                    found=found,
                    target_count=len(env.targets),
                    report=report,
                )
                writer.append_data(frame_rgb[:, :, :3].copy())
                frames_written += 1
                if frames_written in (1, len(frame_indices)):
                    _debug_log(debug_path, "frame_written", frames_written=int(frames_written), source_idx=int(source_idx))
        finally:
            writer.close()
            try:
                annotator.detach(render_product)
            except Exception:
                pass
        _debug_log(debug_path, "frame_loop_done", frames_written=int(frames_written))

        summary = {
            "schema": "md_qd_swarm_isaacsim_render_summary_v1",
            "video_path": str(output_path),
            "source_replay_dir": str(replay_dir),
            "checkpoint": report.get("checkpoint"),
            "seed": report.get("seed"),
            "source_steps": report.get("steps"),
            "source_success_rate": report.get("metrics", {}).get("success_rate"),
            "source_coverage_rate": report.get("metrics", {}).get("coverage_rate"),
            "drone_usd": drone_usd,
            "drone_scale": float(drone_scale),
            "frames_written": frames_written,
            "frame_stride": int(frame_stride),
            "fps": int(fps),
            "duration_sec": frames_written / max(1, int(fps)),
            "resolution": [int(width), int(height)],
        }
        write_json(output_path.with_suffix(".render_summary.json"), summary)
        _debug_log(debug_path, "summary_written")
        print(json.dumps(summary, indent=2))
        return summary
    except BaseException:
        error_text = traceback.format_exc()
        output_path.with_suffix(".render_error.txt").write_text(error_text, encoding="utf-8")
        _debug_log(debug_path, "render_exception", traceback=error_text)
        raise
    finally:
        _debug_log(debug_path, "closing_app")
        app.close(wait_for_replicator=False, skip_cleanup=True)


def main() -> int:
    args = build_argparser().parse_args()
    try:
        render_video(
            mission_path=Path(args.mission),
            replay_dir=Path(args.replay_dir),
            output_path=Path(args.output),
            width=int(args.width),
            height=int(args.height),
            fps=int(args.fps),
            hold_final_frames=int(args.hold_final_frames),
            trail=int(args.trail),
            frame_stride=int(args.frame_stride),
            headless=bool(args.headless),
            drone_usd=str(args.drone_usd),
            drone_scale=float(args.drone_scale),
        )
        return 0
    except Exception:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        error_text = traceback.format_exc()
        output_path.with_suffix(".render_error.txt").write_text(error_text, encoding="utf-8")
        print(error_text)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
