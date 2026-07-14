"""Execute one bounded physical Phase-1 route guard in a final Rivermark USD.

This is deliberately a scene-feasibility runner, not policy inference, an
actor-off row, an oracle, or QD/RL evidence.  It loads the final layout USD,
spawns one actuator-backed CF2X, flies one deterministic representative route
from the immutable hidden/audit target pair, and records every physics step.

The static companion runner proves all 32 canonical proxy routes.  This runner
adds the missing physical evidence for one deterministic representative route
per frozen Phase-1 target block.  The separate replay renderer consumes the
immutable measured trace in a fresh Isaac process; combining the two artifacts
is the only way to produce a final physical/video pass.  This runner never
edits the USD, target manifest, route, target membership, validation64, or
blind128.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
DEFAULT_OUTPUT_ROOT = ROOT / "paper_notes" / "t32_rivermark_layout_live_target_guard_phase1_20260712"
HARD_CONTACT_THRESHOLD_N = 0.20
AGENT_CLEARANCE_M = 0.75
RESULT_SCHEMA = "md_qd_swarm_t32_rivermark_layout_live_flight_guard_result_v1"
EXECUTION_RESULT_SCHEMA = "md_qd_swarm_t32_rivermark_layout_live_flight_execution_result_v1"
COMPLETION_CHECKPOINT_SCHEMA = "md_qd_swarm_t32_rivermark_physical_completion_checkpoint_v1"
TRACE_SCHEMA = "md_qd_swarm_t32_rivermark_layout_live_flight_trace_v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    temporary.replace(path)


def _write_immutable_json(path: Path, payload: dict[str, Any]) -> None:
    """Durably create a completion checkpoint once, without replacement."""

    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    descriptor = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _resolve(path: Path | str) -> Path:
    candidate = Path(path)
    return candidate.resolve() if candidate.is_absolute() else (ROOT / candidate).resolve()


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "sha256": _sha256(path), "size_bytes": int(path.stat().st_size)}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--max-steps-per-segment", type=int, default=3000)
    parser.add_argument("--waypoint-tolerance-m", type=float, default=1.00)
    parser.add_argument("--waypoint-stable-steps", type=int, default=20)
    parser.add_argument("--waypoint-max-speed-m-s", type=float, default=1.00)
    parser.add_argument("--horizontal-max-speed-m-s", type=float, default=4.50)
    parser.add_argument("--horizontal-position-to-velocity-gain", type=float, default=0.35)
    parser.add_argument("--horizontal-velocity-gain", type=float, default=1.80)
    parser.add_argument("--max-tilt-rad", type=float, default=0.23)
    parser.add_argument("--trace-stride", type=int, default=1)
    parser.add_argument("--representative-index", type=int, default=None)
    parser.add_argument("--video-width", type=int, default=640)
    parser.add_argument("--video-height", type=int, default=360)
    parser.add_argument("--video-frame-count", type=int, default=16)
    parser.add_argument("--video-fps", type=int, default=12)
    parser.add_argument("--video-warmup-frames", type=int, default=1)
    parser.add_argument("--video-rt-subframes", type=int, default=1)
    parser.add_argument("--command-only", action="store_true")
    parser.add_argument("--smoke-output", type=Path, help="Write a manifest-bound no-Isaac command smoke artifact.")
    return parser.parse_args()


def _bootstrap_isaac_paths() -> None:
    import sys

    isaaclab_root = ROOT.parents[2]
    source_root = isaaclab_root / "source"
    paths = [ROOT, ROOT / "scripts", ROOT.parents[1]]
    if source_root.is_dir():
        paths.extend(path for path in source_root.iterdir() if path.is_dir())
    for path in paths:
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def _load_job(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any], Path, Path]:
    manifest_path = args.job_manifest.resolve()
    raw = _read_json(manifest_path)
    if str(dict(raw.get("physical_execution") or {}).get("controller")) == "deterministic_velocity_limited_position_pd_v2_not_learned":
        from scripts.amend_t32_phase0_physical_arrival_gate_manifest import validate
    else:
        from scripts.build_t32_rivermark_layout_live_target_guard_manifest import validate
    manifest = validate(manifest_path)
    matching = [dict(row) for row in list(manifest.get("jobs") or []) if str(row.get("job_id")) == str(args.job_id)]
    if len(matching) != 1:
        raise ValueError(f"expected exactly one manifest job {args.job_id!r}, found {len(matching)}")
    job = matching[0]
    physical_output_dirs = dict(dict(manifest.get("physical_execution") or {}).get("output_dirs") or {})
    expected_output = Path(str(physical_output_dirs.get(str(job["job_id"])) or job["output_dir"])).resolve()
    output_dir = args.output_dir.resolve() if args.output_dir else expected_output
    if output_dir != expected_output:
        raise ValueError(f"physical output directory differs from JobManifest: {output_dir} != {expected_output}")
    static_result = Path(str(job["output_dir"])).resolve() / "target_live_guard_result.json"
    if not static_result.is_file():
        raise FileNotFoundError(f"physical guard requires the completed static guard result: {static_result}")
    static = _read_json(static_result)
    if str(static.get("gate_status")) != "pass_final_stage_target_geometry_render_guard_contact_pending":
        raise ValueError("physical guard requires a passing final-stage static target guard")
    if str(static.get("static_contract_sha256") or "") != str(manifest.get("static_contract_sha256") or ""):
        raise ValueError("physical guard requires a static result bound to the current static contract")
    if bool(static.get("physical_contact_trajectory_video_guard_passed")):
        raise ValueError("static result already claims a physical pass; refuse ambiguous overwrite")
    return manifest, job, output_dir, static_result


def _assert_frozen_arguments(manifest: dict[str, Any], args: argparse.Namespace) -> None:
    physical_contract = dict(manifest.get("physical_execution") or {})
    video_contract = dict(physical_contract.get("video") or {})
    expected = {
        "dt": float(physical_contract.get("physics_dt_s", -1.0)),
        "max_steps_per_segment": int(physical_contract.get("max_steps_per_segment", -1)),
        "waypoint_tolerance_m": float(physical_contract.get("waypoint_tolerance_m", -1.0)),
        "waypoint_stable_steps": int(physical_contract.get("waypoint_stable_steps", -1)),
        "waypoint_max_speed_m_s": float(physical_contract.get("waypoint_max_speed_m_s", -1.0)),
        "horizontal_max_speed_m_s": float(physical_contract.get("horizontal_max_speed_m_s", -1.0)),
        "horizontal_position_to_velocity_gain": float(physical_contract.get("horizontal_position_to_velocity_gain", -1.0)),
        "horizontal_velocity_gain": float(physical_contract.get("horizontal_velocity_gain", -1.0)),
        "max_tilt_rad": float(physical_contract.get("max_tilt_rad", -1.0)),
        "video_width": int(video_contract.get("width", -1)),
        "video_height": int(video_contract.get("height", -1)),
        "video_frame_count": int(video_contract.get("frame_count", -1)),
        "video_fps": int(video_contract.get("fps", -1)),
        "video_warmup_frames": int(video_contract.get("warmup_frames", -1)),
        "video_rt_subframes": int(video_contract.get("rt_subframes", -1)),
    }
    observed = {
        "dt": float(args.dt),
        "max_steps_per_segment": int(args.max_steps_per_segment),
        "waypoint_tolerance_m": float(args.waypoint_tolerance_m),
        "waypoint_stable_steps": int(args.waypoint_stable_steps),
        "waypoint_max_speed_m_s": float(args.waypoint_max_speed_m_s),
        "horizontal_max_speed_m_s": float(args.horizontal_max_speed_m_s),
        "horizontal_position_to_velocity_gain": float(args.horizontal_position_to_velocity_gain),
        "horizontal_velocity_gain": float(args.horizontal_velocity_gain),
        "max_tilt_rad": float(args.max_tilt_rad),
        "video_width": int(args.video_width),
        "video_height": int(args.video_height),
        "video_frame_count": int(args.video_frame_count),
        "video_fps": int(args.video_fps),
        "video_warmup_frames": int(args.video_warmup_frames),
        "video_rt_subframes": int(args.video_rt_subframes),
    }
    if observed != expected or int(args.trace_stride) != 1:
        raise ValueError("physical runner arguments differ from the frozen Phase-1 physical execution contract")


def _representative_target(audit: dict[str, Any], job_id: str, requested_index: int | None) -> tuple[int, dict[str, Any]]:
    targets = [dict(row) for row in list(audit.get("targets") or [])]
    if len(targets) != 32:
        raise ValueError(f"physical guard expected exactly 32 audit targets, got {len(targets)}")
    if requested_index is None:
        # The job hash fixes the choice before any physical or method outcome.
        requested_index = int(hashlib.sha256(job_id.encode("utf-8")).hexdigest()[:8], 16) % len(targets)
    if not 0 <= int(requested_index) < len(targets):
        raise ValueError(f"representative index out of range: {requested_index}")
    target = targets[int(requested_index)]
    route = list(target.get("canonical_route_waypoints_m") or [])
    if len(route) < 2 or any(not isinstance(row, list) or len(row) != 3 for row in route):
        raise ValueError("audit target does not contain a valid canonical route")
    if target.get("canonical_aabb_route_clear") is not True or target.get("approach_to_target_los_clear") is not True:
        raise ValueError("representative route was not statically legal")
    return int(requested_index), target


def _disable_presentation_drone_collisions(stage: Any) -> dict[str, Any]:
    """Disable only the static layout fleet, never collision proxy or building geometry.

    The layout USD contains an eight-CF2X presentation fleet at the launch pads.
    They are not actuator-owned by this runner and would create unrelated
    contacts with the single physical guard vehicle.  The operation is in-memory
    only and is explicitly recorded in the result artifact.
    """

    from pxr import UsdPhysics

    changed: list[str] = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not path.startswith("/World/Drones/") or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        api = UsdPhysics.CollisionAPI(prim)
        attr = api.GetCollisionEnabledAttr()
        if attr.IsValid():
            attr.Set(False)
            changed.append(path)
    return {
        "presentation_drone_collision_paths_disabled": changed,
        "presentation_drone_collision_disabled_count": len(changed),
        "layout_collision_proxy_paths_modified": [],
        "reason": "disable presentation-only static fleet collisions; retain final-stage layout collision proxies",
    }


def _open_stage(app: Any, path: Path) -> Any:
    import omni.usd

    context = omni.usd.get_context()
    if not context.open_stage(str(path)):
        raise RuntimeError(f"failed to open final USD stage: {path}")
    for _ in range(1200):
        app.update()
        stage = context.get_stage()
        loading = context.get_stage_loading_status()
        pending = int(loading[2]) if len(loading) >= 3 else 0
        if pending == 0 and stage is not None and stage.GetPseudoRoot().IsValid():
            for _ in range(20):
                app.update()
            return stage
    raise TimeoutError(f"timed out loading final USD stage: {path}")


def _point_aabb_distance(point: list[float], box: dict[str, Any]) -> float:
    lower = [float(value) for value in list(box["min"])[:3]]
    upper = [float(value) for value in list(box["max"])[:3]]
    squared = sum(max(lower[axis] - point[axis], 0.0, point[axis] - upper[axis]) ** 2 for axis in range(3))
    return math.sqrt(squared)


def _max_force(sensor: Any, torch: Any) -> float:
    force = getattr(sensor.data, "net_forces_w", None)
    if force is None:
        return 0.0
    try:
        return float(torch.linalg.norm(force.detach().float(), dim=-1).max().cpu().item())
    except Exception:
        return 0.0


def _cf2x_cfg(*, sim_utils: Any, MultirotorCfg: Any, ThrusterCfg: Any, usd_path: Path, dt: float) -> Any:
    arm = 0.046
    yaw_ratio = 0.006
    return MultirotorCfg(
        prim_path="/World/Phase1Live/Env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(usd_path),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                linear_damping=0.02,
                angular_damping=0.02,
                max_linear_velocity=12.0,
                max_angular_velocity=60.0,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=1,
            ),
        ),
        init_state=MultirotorCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
            lin_vel=(0.0, 0.0, 0.0),
            ang_vel=(0.0, 0.0, 0.0),
            rps={name: 0.0 for name in ("m1_prop", "m2_prop", "m3_prop", "m4_prop")},
        ),
        actuators={
            "thrusters": ThrusterCfg(
                dt=float(dt),
                thrust_range=(0.0, 0.18),
                max_thrust_rate=100000.0,
                thrust_const_range=(1.0e-6, 1.0e-6),
                tau_inc_range=(0.04, 0.06),
                tau_dec_range=(0.02, 0.03),
                torque_to_thrust_ratio=yaw_ratio,
                thruster_names_expr=["m1_prop", "m2_prop", "m3_prop", "m4_prop"],
            )
        },
        allocation_matrix=[
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [-arm, arm, arm, -arm],
            [-arm, -arm, arm, arm],
            [yaw_ratio, -yaw_ratio, yaw_ratio, -yaw_ratio],
        ],
        rotor_directions=[1, -1, 1, -1],
    )


def _pd_thrust(
    robot: Any,
    target: Any,
    base_thrust: Any,
    torch: Any,
    math_utils: Any,
    *,
    horizontal_max_speed_m_s: float,
    horizontal_position_to_velocity_gain: float,
    horizontal_velocity_gain: float,
    max_tilt_rad: float,
) -> Any:
    position = robot.data.root_pos_w
    velocity = robot.data.root_lin_vel_w
    roll, pitch, _ = math_utils.euler_xyz_from_quat(robot.data.root_quat_w)
    angular_velocity = robot.data.root_ang_vel_b
    collective = base_thrust * float(robot.num_thrusters)
    collective = collective + 0.15 * (target[:, 2] - position[:, 2]) - 0.10 * velocity[:, 2]
    horizontal_error = target[:, :2] - position[:, :2]
    horizontal_distance = torch.linalg.norm(horizontal_error, dim=1, keepdim=True)
    direction = horizontal_error / torch.clamp(horizontal_distance, min=1.0e-6)
    desired_speed = torch.clamp(
        float(horizontal_position_to_velocity_gain) * horizontal_distance,
        min=0.0,
        max=float(horizontal_max_speed_m_s),
    )
    desired_velocity = direction * desired_speed
    desired_acc_xy = float(horizontal_velocity_gain) * (desired_velocity - velocity[:, :2])
    desired_tilt = torch.clamp(
        desired_acc_xy / 9.81,
        min=-float(max_tilt_rad),
        max=float(max_tilt_rad),
    )
    wrench = torch.zeros((robot.num_instances, 6), device=robot.device, dtype=torch.float32)
    wrench[:, 2] = torch.clamp(collective, min=0.0, max=0.18 * float(robot.num_thrusters))
    wrench[:, 3] = 0.017 * (-desired_tilt[:, 1] - roll) - 0.0065 * angular_velocity[:, 0]
    wrench[:, 4] = 0.017 * (desired_tilt[:, 0] - pitch) - 0.0065 * angular_velocity[:, 1]
    wrench[:, 5] = -0.0015 * angular_velocity[:, 2]
    return torch.clamp((torch.linalg.pinv(robot.allocation_matrix) @ wrench.T).T, min=0.0, max=0.18)


def _image_nonblank(image: Any, np: Any) -> bool:
    from PIL import Image, ImageStat

    array = np.asarray(image)
    if array.ndim == 3 and array.shape[-1] == 4:
        array = array[..., :3]
    if array.dtype != np.uint8:
        maximum = float(np.nanmax(array)) if array.size else 0.0
        array = np.clip(array * 255.0 if maximum <= 1.5 else array, 0, 255).astype(np.uint8)
    picture = Image.fromarray(array)
    gray = np.asarray(picture.convert("L"), dtype=np.uint8)
    center = gray[gray.shape[0] // 4: 3 * gray.shape[0] // 4, gray.shape[1] // 4: 3 * gray.shape[1] // 4]
    stats = ImageStat.Stat(picture.convert("L"))
    return bool(float(stats.stddev[0]) > 4.0 and float(np.std(center)) > 3.0 and float(np.mean(gray <= 5)) < 0.98)


def _render_physical_trace_video(
    *, app: Any, stage: Any, trace: list[dict[str, Any]], target_xyz: list[float], output_dir: Path,
    drone_usd: Path, args: argparse.Namespace, np: Any,
) -> dict[str, Any]:
    """Render only measured physical trace points, labelled as a deterministic replay."""

    import carb
    import imageio
    import omni.replicator.core as rep
    from pxr import Gf, UsdGeom

    if not trace:
        raise ValueError("cannot render an empty physical trace")
    replay = UsdGeom.Xform.Define(stage, "/World/Phase1Live/MeasuredTraceReplayDrone")
    replay.GetPrim().GetReferences().AddReference(str(drone_usd))
    replay.ClearXformOpOrder()
    translate = replay.AddTranslateOp()
    replay.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 1.0))
    marker = UsdGeom.Sphere.Define(stage, "/World/Phase1Live/RepresentativeTarget")
    marker.CreateRadiusAttr(0.35)
    target_transform = UsdGeom.Xformable(marker.GetPrim())
    target_transform.ClearXformOpOrder()
    target_transform.AddTranslateOp().Set(Gf.Vec3d(*[float(value) for value in target_xyz]))
    UsdGeom.Gprim(marker.GetPrim()).CreateDisplayColorAttr().Set([Gf.Vec3f(1.0, 0.1, 0.08)])
    camera_path = "/World/Phase1Live/MeasuredTraceCamera"
    camera = UsdGeom.Camera.Define(stage, camera_path)
    camera.CreateFocalLengthAttr(15.0)
    camera.CreateHorizontalApertureAttr(28.0)
    camera.CreateVerticalApertureAttr(18.0)
    camera_xform = UsdGeom.Xformable(camera.GetPrim())
    camera_xform.ClearXformOpOrder()
    camera_xform.AddTranslateOp().Set(Gf.Vec3d(70.0, -82.0, 58.0))
    camera_xform.AddOrientOp().Set(Gf.Quatf(0.9301, Gf.Vec3f(0.2517, 0.0944, 0.2540)))
    carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)
    carb.settings.get_settings().set("rtx/post/dlss/execMode", 2)
    rep.orchestrator.set_capture_on_play(False)
    product = rep.create.render_product(camera_path, (int(args.video_width), int(args.video_height)))
    annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
    annotator.attach(product)
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / "physical_route_trace_replay.mp4"
    frame_dir = output_dir / "physical_route_trace_keyframes"
    frame_dir.mkdir(parents=True, exist_ok=True)
    frame_count = min(max(3, int(args.video_frame_count)), len(trace))
    selected_indices = sorted({round(index * (len(trace) - 1) / max(1, frame_count - 1)) for index in range(frame_count)})
    nonblank: list[bool] = []
    frames_written = 0
    keyframe_paths: list[dict[str, Any]] = []
    writer = imageio.get_writer(str(video_path), fps=max(1, int(args.video_fps)), codec="libx264", quality=8, macro_block_size=16)
    try:
        rep.orchestrator.preview()
        for _ in range(max(1, int(args.video_warmup_frames))):
            rep.orchestrator.step(
                rt_subframes=max(1, int(args.video_rt_subframes)), delta_time=0.0, pause_timeline=False
            )
            app.update()
        keyframe_indices = {selected_indices[0], selected_indices[len(selected_indices) // 2], selected_indices[-1]}
        for source_index in selected_indices:
            xyz = [float(value) for value in trace[source_index]["root_pos_w"]]
            translate.Set(Gf.Vec3d(*xyz))
            rep.orchestrator.step(
                rt_subframes=max(1, int(args.video_rt_subframes)), delta_time=0.0, pause_timeline=False
            )
            app.update()
            frame = annotator.get_data()
            if frame is None or not hasattr(frame, "shape") or not frame.size:
                raise RuntimeError(f"Replicator returned an empty frame at trace index {source_index}")
            image = np.asarray(frame)
            if image.ndim == 3 and image.shape[-1] == 4:
                image = image[..., :3]
            if image.dtype != np.uint8:
                maximum = float(np.nanmax(image)) if image.size else 0.0
                image = np.clip(image * 255.0 if maximum <= 1.5 else image, 0, 255).astype(np.uint8)
            writer.append_data(image.copy())
            frames_written += 1
            nonblank.append(_image_nonblank(image, np))
            if source_index in keyframe_indices:
                keyframe = frame_dir / f"trace_{source_index:06d}.png"
                imageio.imwrite(keyframe, image)
                keyframe_paths.append(_binding(keyframe))
    finally:
        writer.close()
        try:
            annotator.detach(product)
        except Exception:
            pass
        try:
            rep.orchestrator.stop()
        except Exception:
            pass
    return {
        "kind": "physical_trajectory_replay_from_per_step_measured_root_states",
        "video": _binding(video_path),
        "frames_written": int(frames_written),
        "requested_frame_count": int(frame_count),
        "nonblank_frame_count": int(sum(nonblank)),
        "all_rendered_frames_nonblank": bool(nonblank and all(nonblank)),
        "keyframes": keyframe_paths,
        "claim_boundary": "Replay visuals are reconstructed solely from recorded physical root states; they are not actor-on policy footage.",
    }


def _run(args: argparse.Namespace) -> dict[str, Any]:
    _bootstrap_isaac_paths()
    manifest, job, output_dir, static_result_path = _load_job(args)
    _assert_frozen_arguments(manifest, args)
    static = _read_json(static_result_path)
    audit_path = Path(str(dict(dict(job["target"])["audit_manifest"])["path"])).resolve()
    hidden_path = Path(str(dict(dict(job["target"])["hidden_manifest_evaluator_only"])["path"])).resolve()
    scene_path = Path(str(dict(job["scene_usda"])["path"])).resolve()
    bounds_path = Path(str(dict(job["final_stage_audit"])["path"])).resolve()
    audit, hidden, bounds = _read_json(audit_path), _read_json(hidden_path), _read_json(bounds_path)
    representative_index, target = _representative_target(audit, str(job["job_id"]), args.representative_index)
    hidden_rows = [dict(row) for row in list(hidden.get("targets") or [])]
    hidden_by_id = {str(row.get("target_id")): row for row in hidden_rows}
    audit_ids = {str(row.get("candidate_id")) for row in list(audit.get("targets") or [])}
    if len(hidden_by_id) != 32 or set(hidden_by_id) != audit_ids:
        raise ValueError("hidden/audit target identifier sets are not an exact 32-target match")
    target_id = str(target["candidate_id"])
    hidden_target = hidden_by_id.get(target_id)
    if hidden_target is None:
        raise ValueError("audit representative target has no hidden evaluator target")
    route = [[float(value) for value in row] for row in list(target["canonical_route_waypoints_m"])]
    if hidden_target.get("xyz_m") != target.get("xyz_m"):
        raise ValueError("hidden/audit target coordinate mismatch")
    boxes = [
        {"path": str(row["prim_path"]), "min": list(dict(row["observed_world_bounds_m"])["min"]), "max": list(dict(row["observed_world_bounds_m"])["max"])}
        for row in list(bounds.get("collision_proxy_rows") or [])
        if bool(row.get("passed"))
    ]
    if not boxes:
        raise ValueError("final-stage bounds audit contains no passing collision proxy rows")
    drone_usd = ROOT.parents[1] / "assets" / "new" / "cf2x.usd"
    if not drone_usd.is_file():
        raise FileNotFoundError(f"missing physical CF2X asset: {drone_usd}")

    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=bool(args.headless), enable_cameras=True).app
    try:
        import numpy as np
        import omni.usd
        import torch
        from pxr import Gf, UsdGeom

        import isaaclab.sim as sim_utils
        import isaaclab.utils.math as math_utils
        from isaaclab.sensors import ContactSensor, ContactSensorCfg
        from isaaclab_contrib.actuators import ThrusterCfg
        from isaaclab_contrib.assets import Multirotor, MultirotorCfg

        stage = _open_stage(app, scene_path)
        presentation_status = _disable_presentation_drone_collisions(stage)
        env = UsdGeom.Xform.Define(stage, "/World/Phase1Live/Env_0")
        env.ClearXformOpOrder()
        env.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0))
        sim_cfg = sim_utils.SimulationCfg(dt=float(args.dt), device=str(args.device))
        sim_cfg.gravity = (0.0, 0.0, -9.81)
        sim = sim_utils.SimulationContext(sim_cfg)
        robot = Multirotor(_cf2x_cfg(sim_utils=sim_utils, MultirotorCfg=MultirotorCfg, ThrusterCfg=ThrusterCfg, usd_path=drone_usd, dt=float(args.dt)))
        aggregate_sensor = ContactSensor(ContactSensorCfg(
            prim_path="/World/Phase1Live/Env_0/Robot/.*", update_period=0.0, history_length=1, force_threshold=0.01,
        ))
        sim.reset()
        robot.update(sim.cfg.dt)
        aggregate_sensor.reset()
        aggregate_sensor.update(sim.cfg.dt)
        if int(robot.num_instances) != 1:
            raise RuntimeError(f"expected one physical guard CF2X instance, got {robot.num_instances}")
        start = torch.tensor([route[0] + [1.0, 0.0, 0.0, 0.0]], device=robot.device, dtype=torch.float32)
        robot.reset()
        robot.write_root_pose_to_sim(start[:, :7])
        robot.write_root_velocity_to_sim(torch.zeros((1, 6), device=robot.device, dtype=torch.float32))
        robot.set_thrust_target(torch.zeros((1, int(robot.num_thrusters)), device=robot.device, dtype=torch.float32))
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(sim.cfg.dt)
        aggregate_sensor.update(sim.cfg.dt)
        base_thrust = torch.full((1,), 0.06935, device=robot.device, dtype=torch.float32)
        trace: list[dict[str, Any]] = []
        progress_path = output_dir / "physical_live_flight_progress.json"
        segment_reports: list[dict[str, Any]] = []
        global_step = 0
        max_aggregate_force = 0.0
        min_clearance = math.inf
        nonfinite_state = False
        safety_terminated = False
        safety_termination_reason: str | None = None
        _write_json(progress_path, {
            "schema": "md_qd_swarm_t32_rivermark_layout_live_flight_progress_v1",
            "created_utc": _utc_now(), "job_id": str(job["job_id"]), "status": "physical_route_running",
            "physics_steps_completed": 0, "route_segment_count": len(route) - 1,
        })
        for segment_index, waypoint in enumerate(route[1:]):
            target_tensor = torch.tensor([waypoint], device=robot.device, dtype=torch.float32)
            stable_steps = 0
            reached = False
            segment_min_clearance = math.inf
            segment_max_aggregate_force = 0.0
            segment_termination_reason: str | None = None
            for segment_step in range(max(1, int(args.max_steps_per_segment))):
                thrust = _pd_thrust(
                    robot,
                    target_tensor,
                    base_thrust,
                    torch,
                    math_utils,
                    horizontal_max_speed_m_s=float(args.horizontal_max_speed_m_s),
                    horizontal_position_to_velocity_gain=float(args.horizontal_position_to_velocity_gain),
                    horizontal_velocity_gain=float(args.horizontal_velocity_gain),
                    max_tilt_rad=float(args.max_tilt_rad),
                )
                robot.set_thrust_target(thrust)
                robot.write_data_to_sim()
                sim.step(render=False)
                robot.update(sim.cfg.dt)
                aggregate_sensor.update(sim.cfg.dt)
                position = [float(value) for value in robot.data.root_pos_w[0].detach().cpu().tolist()]
                velocity = [float(value) for value in robot.data.root_lin_vel_w[0].detach().cpu().tolist()]
                if not all(math.isfinite(value) for value in position + velocity):
                    nonfinite_state = True
                aggregate_force = _max_force(aggregate_sensor, torch)
                clearance = min(_point_aabb_distance(position, box) for box in boxes)
                distance_to_waypoint = math.dist(position, waypoint)
                speed_m_s = math.sqrt(sum(value * value for value in velocity))
                max_aggregate_force = max(max_aggregate_force, aggregate_force)
                min_clearance = min(min_clearance, clearance)
                segment_max_aggregate_force = max(segment_max_aggregate_force, aggregate_force)
                segment_min_clearance = min(segment_min_clearance, clearance)
                if global_step % max(1, int(args.trace_stride)) == 0:
                    trace.append({
                        "physics_step": int(global_step), "segment_index": int(segment_index), "segment_step": int(segment_step),
                        "route_waypoint_xyz_m": [float(value) for value in waypoint], "root_pos_w": position,
                        "root_lin_vel_w": velocity, "distance_to_waypoint_m": float(distance_to_waypoint),
                        "min_proxy_clearance_m": float(clearance), "aggregate_contact_force_n": float(aggregate_force),
                        "contact_counterpart_identity": "aggregate_all_contacts_only",
                    })
                global_step += 1
                if aggregate_force > HARD_CONTACT_THRESHOLD_N:
                    safety_terminated = True
                    safety_termination_reason = "aggregate_contact_exceeds_0_20_n"
                    segment_termination_reason = safety_termination_reason
                elif clearance + 1.0e-9 < AGENT_CLEARANCE_M:
                    safety_terminated = True
                    safety_termination_reason = "proxy_clearance_below_0_75_m"
                    segment_termination_reason = safety_termination_reason
                elif nonfinite_state:
                    safety_terminated = True
                    safety_termination_reason = "nonfinite_physical_state"
                    segment_termination_reason = safety_termination_reason
                if global_step % 250 == 0 or safety_terminated:
                    _write_json(progress_path, {
                        "schema": "md_qd_swarm_t32_rivermark_layout_live_flight_progress_v1",
                        "updated_utc": _utc_now(), "job_id": str(job["job_id"]), "status": "safety_terminated" if safety_terminated else "physical_route_running",
                        "physics_steps_completed": int(global_step), "segment_index": int(segment_index), "segment_step": int(segment_step),
                        "min_proxy_clearance_m": float(min_clearance), "max_aggregate_contact_force_n": float(max_aggregate_force),
                        "safety_termination_reason": safety_termination_reason,
                    })
                if safety_terminated:
                    break
                if (
                    distance_to_waypoint <= float(args.waypoint_tolerance_m)
                    and speed_m_s <= float(args.waypoint_max_speed_m_s)
                ):
                    stable_steps += 1
                else:
                    stable_steps = 0
                if stable_steps >= max(1, int(args.waypoint_stable_steps)):
                    reached = True
                    break
            segment_reports.append({
                "segment_index": int(segment_index), "waypoint_xyz_m": [float(value) for value in waypoint],
                "reached": bool(reached), "physics_steps": int(segment_step + 1),
                "min_proxy_clearance_m": float(segment_min_clearance),
                "max_aggregate_contact_force_n": float(segment_max_aggregate_force),
                "safety_termination_reason": segment_termination_reason,
            })
            if not reached or safety_terminated:
                break
        trace_payload = {
            "schema": TRACE_SCHEMA, "created_utc": _utc_now(), "job_id": str(job["job_id"]),
            "layout_id": str(job["layout_id"]), "geometry_owner": str(job["geometry_owner"]),
            "base_seed": int(dict(job["target"])["base_seed"]), "representative_target_index": int(representative_index),
            "representative_target_id": target_id, "trace_stride": int(args.trace_stride), "dt_s": float(args.dt),
            "route_waypoints_m": route, "steps_recorded": len(trace), "steps_simulated": int(global_step), "records": trace,
        }
        trace_path = output_dir / "physical_live_flight_trace.json"
        _write_json(trace_path, trace_payload)
        checks = {
            "frozen_static_guard_bound": str(static.get("job_id")) == str(job["job_id"]),
            "static_contract_bound": str(static.get("static_contract_sha256") or "") == str(manifest.get("static_contract_sha256") or ""),
            "all_segments_reached": len(segment_reports) == len(route) - 1 and all(bool(row["reached"]) for row in segment_reports),
            "per_step_trace_complete": len(trace) == int(global_step),
            "all_positions_finite": not nonfinite_state,
            "no_live_safety_termination": not safety_terminated,
            "physical_proxy_clearance_at_least_0_75_m": bool(min_clearance + 1.0e-9 >= AGENT_CLEARANCE_M),
            "aggregate_contact_never_exceeds_0_20_n": bool(max_aggregate_force <= HARD_CONTACT_THRESHOLD_N),
        }
        passed = bool(checks) and all(bool(value) for value in checks.values())
        # Keep this pre-shutdown object deliberately minimal.  The finalizer
        # reconstructs presentation/result fields from the frozen manifest in
        # a CPU-only process after the checkpoint is durable.
        representative_route = {
            "selection": "sha256(job_id) modulo 32 unless explicitly requested",
            "target_index": int(representative_index), "target_id": target_id,
            "stratum": str(target.get("stratum")), "waypoints_m": route,
        }
        observed = {
            "physics_steps": int(global_step), "min_proxy_clearance_m": float(min_clearance),
            "max_aggregate_contact_force_n": float(max_aggregate_force),
            "contact_counterpart_identity": "aggregate_only", "nonfinite_state": bool(nonfinite_state),
            "safety_terminated": bool(safety_terminated), "safety_termination_reason": safety_termination_reason,
        }
        run_config = {
            "device": str(args.device), "dt_s": float(args.dt),
            "max_steps_per_segment": int(args.max_steps_per_segment),
            "waypoint_tolerance_m": float(args.waypoint_tolerance_m),
            "waypoint_stable_steps": int(args.waypoint_stable_steps),
            "waypoint_max_speed_m_s": float(args.waypoint_max_speed_m_s), "trace_stride": int(args.trace_stride),
            "horizontal_max_speed_m_s": float(args.horizontal_max_speed_m_s),
            "horizontal_position_to_velocity_gain": float(args.horizontal_position_to_velocity_gain),
            "horizontal_velocity_gain": float(args.horizontal_velocity_gain),
            "max_tilt_rad": float(args.max_tilt_rad),
        }
        checkpoint_path = output_dir / "physical_live_flight_completion_checkpoint.json"
        checkpoint = {
            "schema": COMPLETION_CHECKPOINT_SCHEMA,
            "created_utc": _utc_now(),
            "checkpoint_state": "complete_route_execution_before_isaac_shutdown",
            "runner": _binding(Path(__file__).resolve()),
            "job_manifest": _binding(args.job_manifest.resolve()),
            "job_id": str(job["job_id"]),
            "layout_id": str(job["layout_id"]),
            "layout_split_role": str(job["layout_split_role"]),
            "geometry_owner": str(job["geometry_owner"]),
            "base_seed": int(dict(job["target"])["base_seed"]),
            "static_contract_sha256": str(manifest["static_contract_sha256"]),
            "static_guard_result": _binding(static_result_path),
            "trace": _binding(trace_path),
            "representative_route": representative_route,
            "run_config": run_config,
            "segments": list(segment_reports),
            "observed": observed,
            "all_segments_reached": bool(checks["all_segments_reached"]),
            "safety": {
                "safety_terminated": bool(safety_terminated),
                "safety_termination_reason": safety_termination_reason,
                "all_positions_finite": bool(checks["all_positions_finite"]),
            },
            "presentation_fleet_handling": dict(presentation_status),
            "checks": dict(checks),
            "physical_execution_guard_passed": bool(passed),
            "claim_boundary": "Immutable completion checkpoint only. It is not a video pass, learned-policy result, or QD/RL evidence.",
        }
        # The checkpoint is the durability boundary. A parent CPU process can
        # finalize it if native Isaac teardown terminates this worker early.
        _write_immutable_json(checkpoint_path, checkpoint)
        # Progress is deliberately post-checkpoint diagnostic telemetry.  A
        # native shutdown here cannot prevent the CPU finalizer from proving
        # (or rejecting) the completed trace.
        _write_json(progress_path, {
            "schema": "md_qd_swarm_t32_rivermark_layout_live_flight_progress_v1",
            "updated_utc": _utc_now(), "job_id": str(job["job_id"]),
            "status": "physical_route_complete" if not safety_terminated else "safety_terminated",
            "physics_steps_completed": int(global_step), "min_proxy_clearance_m": float(min_clearance),
            "max_aggregate_contact_force_n": float(max_aggregate_force), "safety_termination_reason": safety_termination_reason,
        })
        return {
            "schema": EXECUTION_RESULT_SCHEMA,
            "gate_status": "pass_phase1_physical_execution_guard_video_pending" if passed else "fail_phase1_physical_execution_guard",
            "job_id": str(job["job_id"]),
            "completion_checkpoint": _binding(checkpoint_path),
        }
    finally:
        try:
            app.close(wait_for_replicator=False, skip_cleanup=True)
        except TypeError:
            app.close()


def main() -> int:
    args = _parse_args()
    _bootstrap_isaac_paths()
    if bool(args.command_only):
        try:
            manifest, job, output_dir, static_result = _load_job(args)
            _assert_frozen_arguments(manifest, args)
            checks = {
                "manifest_and_static_contract_current": True,
                "frozen_parameter_bridge_current": True,
                "physical_result_not_already_present": not (output_dir / "physical_live_flight_execution_result.json").exists(),
                "completion_checkpoint_not_already_present": not (output_dir / "physical_live_flight_completion_checkpoint.json").exists(),
                "prior_trace_not_already_present": not (output_dir / "physical_live_flight_trace.json").exists(),
                "prior_progress_not_already_present": not (output_dir / "physical_live_flight_progress.json").exists(),
            }
            if not all(checks.values()):
                raise ValueError("physical execution result already exists; refuse overwrite")
            result = {
                "schema": "md_qd_swarm_t32_rivermark_physical_guard_command_smoke_v1",
                "created_utc": _utc_now(),
                "gate_status": "pass_phase1_physical_guard_command_smoke",
                "runner": str(Path(__file__).resolve()),
                "runner_sha256": _sha256(Path(__file__).resolve()),
                "dispatch_runner": dict(dict(manifest.get("physical_execution") or {}).get("dispatch_runner") or {}),
                "finalizer": dict(dict(manifest.get("physical_execution") or {}).get("finalizer") or {}),
                "job_manifest": {"path": str(args.job_manifest.resolve()), "sha256": _sha256(args.job_manifest.resolve()), "payload_sha256": str(manifest["payload_sha256"])},
                "job_manifest_payload_sha256": str(manifest["payload_sha256"]),
                "job_id": str(job["job_id"]),
                "output_dir": str(output_dir),
                "static_guard_result": _binding(static_result),
                "checks": checks,
                "claim_boundary": "Dispatch smoke only; it executes neither Isaac physics nor a learned policy.",
            }
            if args.smoke_output:
                _write_json(args.smoke_output.resolve(), result)
            print(json.dumps({"job_id": result["job_id"], "gate_status": result["gate_status"], "output": str(args.smoke_output.resolve()) if args.smoke_output else None}, indent=2))
            return 0
        except Exception as exc:
            print(json.dumps({"job_id": str(args.job_id), "gate_status": "fail_phase1_physical_guard_command_smoke", "error": repr(exc)}, indent=2))
            return 2
    checkpoint_path: Path | None = None
    try:
        manifest, _job, output_dir, _static = _load_job(args)
        _assert_frozen_arguments(manifest, args)
        candidate_result_path = output_dir / "physical_live_flight_execution_result.json"
        if candidate_result_path.exists():
            raise FileExistsError(f"physical execution result already exists; refuse overwrite: {candidate_result_path}")
        checkpoint_path = output_dir / "physical_live_flight_completion_checkpoint.json"
        if checkpoint_path.exists():
            raise FileExistsError(f"completion checkpoint already exists; finalize it instead of rerunning: {checkpoint_path}")
        for prior_path in (output_dir / "physical_live_flight_trace.json", output_dir / "physical_live_flight_progress.json"):
            if prior_path.exists():
                raise FileExistsError(f"prior incomplete execution artifact exists; archive it before a fresh run: {prior_path}")
        result = _run(args)
    except Exception as exc:
        result = {"schema": EXECUTION_RESULT_SCHEMA, "created_utc": _utc_now(), "gate_status": "fail_phase1_physical_execution_guard", "job_id": str(args.job_id), "error": repr(exc), "traceback": traceback.format_exc(), "physical_execution_guard_passed": False, "physical_contact_trajectory_video_guard_passed": False, "training_or_oracle_permission": False}
        print(json.dumps({"job_id": str(args.job_id), "gate_status": result["gate_status"], "completion_checkpoint": str(checkpoint_path) if checkpoint_path else None}, indent=2))
        return 2
    print(json.dumps({"job_id": str(args.job_id), "gate_status": result["gate_status"], "completion_checkpoint": str(checkpoint_path) if checkpoint_path else None}, indent=2))
    return 0 if result["gate_status"] == "pass_phase1_physical_execution_guard_video_pending" else 2


if __name__ == "__main__":
    raise SystemExit(main())
