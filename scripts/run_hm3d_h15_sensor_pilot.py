"""Measure the frozen H15 sensor matrix in one real Isaac Sim HM3D scene.

The pilot is a throughput admission run, not a search-policy benchmark.  It
uses the same static HM3D visual/collision stage, physics step, run horizon,
agent poses and failure denominator for all five sensor modes and N={2,4,6}.
The AUC field is intentionally zero because no task controller is selected at
H15; later P07/P08 own task-quality measurements.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.runtime.sensors import (  # noqa: E402
    SENSOR_PILOT_MODES,
    SensorProfile,
    SensorThroughputRecord,
)

RUNNER_VERSION = "hm3d-h15-real-sensor-row-v2"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite H15 evidence: {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _profile(mode: str) -> SensorProfile:
    if mode == "physics_only":
        return SensorProfile("physics-only-baseline", mode, 0.0, (), ())
    if mode == "sparse_range_3d":
        return SensorProfile(
            "sparse-range-3d-vfov90",
            mode,
            10.0,
            ("transit", "observe", "dwell", "map_update"),
            ("range_points", "source_observation_id"),
            range_enabled=True,
        )
    if mode == "low_resolution_depth":
        return SensorProfile(
            "depth-low-96",
            mode,
            5.0,
            ("transit", "observe", "dwell"),
            ("depth", "source_observation_id"),
            width=96,
            height=96,
            depth_enabled=True,
        )
    if mode == "depth_256":
        return SensorProfile(
            "depth-control-256",
            mode,
            5.0,
            ("transit", "observe", "dwell"),
            ("depth", "source_observation_id"),
            width=256,
            height=256,
            depth_enabled=True,
        )
    return SensorProfile(
        "rgbd-event-128",
        mode,
        5.0,
        ("observe", "dwell"),
        ("depth", "rgb", "source_observation_id"),
        width=128,
        height=128,
        rgb_enabled=True,
        depth_enabled=True,
    )


def parse_args() -> argparse.Namespace:
    # Keep static provenance checks importable in the ordinary test environment.
    # IsaacLab is required only when this executable is launched by isaaclab.bat.
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--visual-usd", type=Path, required=True)
    parser.add_argument("--collision-usd", type=Path, required=True)
    parser.add_argument("--camera-positions-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fleet-size", type=int, choices=(2, 4, 6), required=True)
    parser.add_argument("--mode", choices=SENSOR_PILOT_MODES, required=True)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--physics-dt-s", type=float, default=1.0 / 120.0)
    parser.add_argument("--seed", type=int, default=20260801)
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


def _validate_static_inputs(args: argparse.Namespace) -> None:
    """Reject scene/provenance mistakes before starting an Isaac process."""

    camera_positions = args.camera_positions_json.expanduser().resolve()
    for path in (
        args.visual_usd.expanduser().resolve(),
        args.collision_usd.expanduser().resolve(),
        camera_positions,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    payload = json.loads(camera_positions.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("scene_id") != args.scene_id:
        actual = payload.get("scene_id") if isinstance(payload, dict) else None
        raise ValueError(
            "camera position evidence scene mismatch before Isaac launch: "
            f"requested={args.scene_id!r}, evidence={actual!r}"
        )
    views = payload.get("views")
    if not isinstance(views, list) or len(views) < 6:
        raise ValueError("camera position evidence must contain at least six views")


def _quat_look_at_plus_x(
    eye: tuple[float, float, float], target: tuple[float, float, float]
) -> tuple[float, float, float, float]:
    import math

    dx = target[0] - eye[0]
    dy = target[1] - eye[1]
    dz = target[2] - eye[2]
    yaw = math.atan2(dy, dx)
    horizontal = max((dx * dx + dy * dy) ** 0.5, 1.0e-6)
    pitch = math.atan2(-dz, horizontal)
    q_yaw = (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))
    q_pitch = (math.cos(pitch / 2.0), 0.0, math.sin(pitch / 2.0), 0.0)
    w1, x1, y1, z1 = q_yaw
    w2, x2, y2, z2 = q_pitch
    result = (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )
    norm = sum(value * value for value in result) ** 0.5
    return tuple(value / norm for value in result)


def main(args: argparse.Namespace, simulation_app: Any) -> int:
    import isaaclab.sim as sim_utils
    import numpy as np
    import omni.physx
    import omni.usd
    import torch
    from isaaclab.sensors import TiledCamera, TiledCameraCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    from pxr import Gf, UsdGeom, UsdLux

    if args.steps < 30 or args.physics_dt_s <= 0.0 or args.seed < 0:
        raise ValueError("invalid H15 steps, physics dt or seed")
    paths = {
        "visual": args.visual_usd.expanduser().resolve(),
        "collision": args.collision_usd.expanduser().resolve(),
        "camera_positions": args.camera_positions_json.expanduser().resolve(),
        "output": args.output.expanduser().resolve(),
    }
    for name in ("visual", "collision", "camera_positions"):
        if not paths[name].is_file():
            raise FileNotFoundError(f"{name}: {paths[name]}")
    if paths["output"].exists():
        raise FileExistsError(f"refusing to overwrite H15 evidence: {paths['output']}")
    camera_source = json.loads(paths["camera_positions"].read_text(encoding="utf-8"))
    if not isinstance(camera_source, dict) or camera_source.get("scene_id") != args.scene_id:
        raise ValueError("camera position evidence scene mismatch")
    raw_positions = [row.get("camera_position_w_m") for row in camera_source.get("views", [])]
    if len(raw_positions) < 6:
        raise ValueError("H15 needs at least six independently audited HM3D camera positions")
    positions = [tuple(float(value) for value in row) for row in raw_positions[:6]]
    target = tuple(float(value) for value in np.mean(np.asarray(positions), axis=0))

    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    if stage is None:
        raise RuntimeError("Isaac Sim did not create a stage")
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    visual_root = UsdGeom.Xform.Define(stage, "/World/HM3DVisual")
    visual_root.GetPrim().GetReferences().AddReference(str(paths["visual"]))
    collision_root = UsdGeom.Xform.Define(stage, "/World/HM3DCollision")
    collision_root.GetPrim().GetReferences().AddReference(str(paths["collision"]))
    UsdGeom.Imageable(collision_root).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(500.0)
    for _ in range(12):
        simulation_app.update()
    sim = SimulationContext(
        SimulationCfg(dt=args.physics_dt_s, device=args.device, enable_scene_query_support=True)
    )
    interface = omni.physx.get_physx_scene_query_interface()
    comparison_id = f"h15-hm3d-train-{args.scene_id}-vfov90-v1"
    fleet_size = args.fleet_size
    mode = args.mode
    fleet_positions = positions[:fleet_size]
    profile = _profile(mode)
    camera = None
    if profile.rgb_enabled or profile.depth_enabled:
        agents_root = UsdGeom.Xform.Define(stage, "/World/H15Agents")
        for agent_index, origin in enumerate(fleet_positions):
            agent_root = UsdGeom.Xform.Define(stage, f"{agents_root.GetPath()}/Env_{agent_index}")
            agent_root.AddTranslateOp().Set(Gf.Vec3d(*origin))
        data_types = ["distance_to_image_plane"]
        if profile.rgb_enabled:
            data_types.insert(0, "rgb")
        camera_cfg = TiledCameraCfg(
            # The parent regex expands to N independent camera prims.  Tiled
            # rendering produces one real batched render, rather than
            # reusing one camera N times and under-measuring fleet pressure.
            prim_path="/World/H15Agents/Env_.*/sensor",
            offset=TiledCameraCfg.OffsetCfg(
                pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="world"
            ),
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0,
                horizontal_aperture=20.955,
                vertical_aperture=15.71625,
                clipping_range=(0.1, 20.0),
            ),
            width=profile.width,
            height=profile.height,
            data_types=data_types,
            depth_clipping_behavior="max",
            update_latest_camera_pose=True,
        )
        camera = TiledCamera(camera_cfg)
        sim.reset()
        camera.reset()
        if camera.num_instances != fleet_size:
            raise RuntimeError(
                "H15 camera batch count "
                f"{camera.num_instances} differs from fleet size {fleet_size}"
            )
    else:
        sim.reset()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    sensor_elapsed = 0.0
    sensor_frames = 0
    observations = [0] * fleet_size
    frame_period_steps = (
        max(1, round(1.0 / (profile.update_hz * args.physics_dt_s))) if profile.update_hz else 0
    )
    for step in range(args.steps):
        phase = "transit" if (mode != "event_driven_rgbd" or step < args.steps // 2) else "observe"
        frame_due = (
            profile.mode != "physics_only"
            and step % frame_period_steps == 0
            and phase in profile.allowed_phases
        )
        if frame_due:
            frame_start = time.perf_counter()
            if profile.mode == "sparse_range_3d":
                # One source-bound sparse 3-D range sweep per UAV: the
                # endpoint is from the same PhysX collision scene.
                for agent_index, origin in enumerate(fleet_positions):
                    for direction in (
                        (1.0, 0.0, 0.0),
                        (0.0, 1.0, 0.0),
                        (0.0, 0.0, 1.0),
                        (0.0, 0.0, -1.0),
                    ):
                        interface.raycast_closest(origin, direction, 20.0)
                    observations[agent_index] += 1
                    sensor_frames += 1
            else:
                if camera is None:
                    raise RuntimeError("camera profile failed to create a TiledCamera")
                camera.set_world_poses(
                    positions=torch.tensor(
                        fleet_positions, dtype=torch.float32, device=camera.device
                    ),
                    orientations=torch.tensor(
                        [_quat_look_at_plus_x(origin, target) for origin in fleet_positions],
                        dtype=torch.float32,
                        device=camera.device,
                    ),
                    convention="world",
                )
                sim.render()
                camera.update(sim.cfg.dt)
                # Transfer the whole N-camera batch.  The public observation
                # count is retained per vehicle rather than inferred later.
                for field in camera.data.output:
                    camera.data.output[field].detach().cpu()
                observations = [count + 1 for count in observations]
                sensor_frames += fleet_size
            sensor_elapsed += time.perf_counter() - frame_start
        sim.step(render=False)
    wall_elapsed = max(time.perf_counter() - start, 1.0e-9)
    simulated_seconds = args.steps * args.physics_dt_s
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        gpu_memory_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
    else:
        gpu_memory_mb = 0.0
    try:
        import psutil

        cpu_memory_mb = float(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024))
    except Exception:
        cpu_memory_mb = 0.0
    expected_frame_events = sum(
        1
        for step in range(args.steps)
        if profile.mode != "physics_only"
        and step % frame_period_steps == 0
        and (mode != "event_driven_rgbd" or step >= args.steps // 2)
    )
    expected_frames = expected_frame_events * fleet_size
    dropped = max(0, expected_frames - sensor_frames)
    record = SensorThroughputRecord(
        comparison_id=comparison_id,
        scene_id=args.scene_id,
        episode_id="h15-throughput-episode",
        fleet_size=fleet_size,
        profile=profile,
        physics_dt_s=args.physics_dt_s,
        planned_episodes=1,
        executed_episodes=1,
        failed_episodes=0,
        physics_real_time_factor=simulated_seconds / wall_elapsed,
        environment_steps_per_s=args.steps / wall_elapsed,
        sensor_frames_per_s=sensor_frames / wall_elapsed,
        render_time_s=sensor_elapsed,
        transfer_time_s=0.0,
        gpu_memory_mb=gpu_memory_mb,
        cpu_memory_mb=cpu_memory_mb,
        dropped_frames=dropped,
        observations_per_agent=tuple(observations),
        explored_free_flight_volume_auc_time=0.0,
        wall_clock_to_quality_s=wall_elapsed,
    )
    payload = {
        "schema_version": "hm3d-h15-sensor-row-v1",
        "status": "H15_REAL_SENSOR_ROW_COMPLETE",
        "synthetic": False,
        "evidence_class": "real_runtime_measurement",
        "runtime_run_id": f"isaac-hm3d-h15-{uuid.uuid4().hex}",
        "runtime_command_sha256": hashlib.sha256(
            "\0".join(str(value) for value in sys.argv).encode("utf-8")
        ).hexdigest(),
        "runner_version": RUNNER_VERSION,
        "source_observation_binding": True,
        "selection_partition": "train",
        "scene_id": args.scene_id,
        "visual_usd_sha256": _sha256(paths["visual"]),
        "collision_usd_sha256": _sha256(paths["collision"]),
        "camera_position_source_sha256": _sha256(paths["camera_positions"]),
        "pilot_claim_limit": (
            "Throughput and sensor-entitlement pilot only; AUC is intentionally zero "
            "and is not a task-quality result."
        ),
        "fleet_size": fleet_size,
        "mode": mode,
        "record": record.to_dict(),
    }
    _write_new(paths["output"], payload)
    print(
        json.dumps(
            {
                "status": payload["status"],
                "fleet_size": fleet_size,
                "mode": mode,
                "output": str(paths["output"]),
            },
            sort_keys=True,
        )
    )
    return 0


def _entrypoint() -> int:
    from isaaclab.app import AppLauncher

    args = parse_args()
    _validate_static_inputs(args)
    app = AppLauncher(args)
    exit_code = main(args, app.app)
    # Every matrix cell runs in a fresh process.  Isaac Sim 5.1's Kit shutdown
    # can hang indefinitely after a TiledCamera has rendered HM3D on Windows;
    # the measurement has already been atomically written by ``_write_new``.
    # Process isolation gives each next cell a clean renderer/PhysX instance.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)


if __name__ == "__main__":
    raise SystemExit(_entrypoint())
