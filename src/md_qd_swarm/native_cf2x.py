"""Verified CF2X swarm and sensor reset inside an already running Isaac app."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .runtime.local_belief import OnlineViewPose
from .runtime.receipts import ActionToken

THRUSTER_NAMES = ("m1_prop", "m2_prop", "m3_prop", "m4_prop")
CAMERA_OFFSET_BODY_M = (0.12, 0.0, 0.04)
HOVER_THRUST_PER_ROTOR_N = 0.06935
MAX_THRUST_PER_ROTOR_N = 0.18
MAX_SAFE_YAW_MOMENT_NM = 0.001
HORIZONTAL_POSITION_TO_SPEED_GAIN = 0.8
HORIZONTAL_VELOCITY_ERROR_GAIN = 1.2
VERTICAL_POSITION_TO_SPEED_GAIN = 1.0
VERTICAL_VELOCITY_ERROR_GAIN_N_PER_MPS = 0.20
MAX_DESIRED_3D_SPEED_MPS = 3.0
MAX_DESIRED_VERTICAL_SPEED_MPS = 2.0
CONTACT_HARD_FAIL_N = 0.01
AIR_DENSITY_KG_M3 = 1.225
CF2X_ROTOR_RADIUS_M = 0.0225
ENERGY_PROXY_MODEL_ID = "ideal-induced-power-lower-bound-v1"


@dataclass(frozen=True, slots=True)
class FixedSafeControlCommand:
    """One target-free bounded actuator command for the native CF2X batch."""

    thrust: Any
    desired_velocity_w: Any
    attitude_allocation_scale: Any
    yaw_allocation_scale: Any
    yaw_moment_limited: Any


def _camera_aperture(focal_length_mm: float, fov_deg: float) -> float:
    if not 0.0 < fov_deg < 180.0:
        raise ValueError("camera FOV must be in (0, 180) degrees")
    return 2.0 * focal_length_mm * math.tan(math.radians(fov_deg) / 2.0)


def _yaw_quaternion_wxyz(heading_deg: float) -> tuple[float, float, float, float]:
    half = math.radians(heading_deg) / 2.0
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def _camera_pitch_quaternion_wxyz(pitch_down_deg: float) -> tuple[float, float, float, float]:
    half = math.radians(pitch_down_deg) / 2.0
    return (math.cos(half), 0.0, math.sin(half), 0.0)


def _tensor_sha256(value: Any) -> str:
    tensor = value.detach().contiguous().cpu()
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def _ideal_induced_energy_j(
    thrust_steps_n: list[list[list[float]]], *, dt_s: float
) -> float:
    """Integrate ideal induced rotor power as a reproducible lower-bound proxy."""

    dt = float(dt_s)
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("energy integration time step must be finite and positive")
    disc_area_m2 = math.pi * CF2X_ROTOR_RADIUS_M**2
    denominator = math.sqrt(2.0 * AIR_DENSITY_KG_M3 * disc_area_m2)
    energy = 0.0
    for step in thrust_steps_n:
        for agent in step:
            for thrust in agent:
                value = float(thrust)
                if not math.isfinite(value) or value < 0.0:
                    raise ValueError("energy trace contains an invalid rotor thrust")
                energy += value**1.5 / denominator * dt
    return energy


def _resolve_action_token_routes(
    token: ActionToken,
    pose_table: tuple[OnlineViewPose, ...],
    *,
    fleet_size: int,
) -> tuple[tuple[OnlineViewPose, ...], ...]:
    if len(token.agent_route_pose_ids) != fleet_size:
        raise ValueError("ActionToken route count differs from the native fleet")
    by_id = {row.pose_id: row for row in pose_table}
    if len(by_id) != len(pose_table):
        raise ValueError("native ActionToken pose table contains duplicate IDs")
    routes: list[tuple[OnlineViewPose, ...]] = []
    for agent_index, (pose_ids, headings) in enumerate(
        zip(
            token.agent_route_pose_ids,
            token.agent_route_headings_deg,
            strict=True,
        )
    ):
        route: list[OnlineViewPose] = []
        for waypoint_index, (pose_id, heading) in enumerate(
            zip(pose_ids, headings, strict=True)
        ):
            pose = by_id.get(pose_id)
            if pose is None:
                raise ValueError(
                    f"ActionToken references unknown pose {agent_index}:{waypoint_index}"
                )
            if not math.isclose(
                pose.heading_deg,
                float(heading) % 360.0,
                rel_tol=0.0,
                abs_tol=1.0e-6,
            ):
                raise ValueError(
                    f"ActionToken heading contradicts pose {agent_index}:{waypoint_index}"
                )
            route.append(pose)
        routes.append(tuple(route))
    return tuple(routes)


def _euler_xyz_from_quaternion_wxyz(quaternion: Any) -> tuple[Any, Any, Any]:
    """Convert a normalized batched wxyz quaternion without importing Isaac utilities."""

    import torch

    if quaternion.ndim != 2 or quaternion.shape[1] != 4:
        raise ValueError("CF2X quaternion tensor must have shape [N, 4]")
    norm = torch.linalg.norm(quaternion, dim=1, keepdim=True)
    if bool(torch.any(norm <= 1.0e-8).item()):
        raise ValueError("CF2X quaternion tensor contains a degenerate rotation")
    w, x, y, z = (quaternion / norm).unbind(dim=1)
    roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = torch.asin(torch.clamp(2.0 * (w * y - z * x), min=-1.0, max=1.0))
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def _largest_feasible_allocation_scale(*, baseline: Any, delta: Any) -> Any:
    import torch

    if baseline.shape != delta.shape or baseline.ndim != 2:
        raise ValueError("allocator baseline and delta must share shape [N, rotor]")
    epsilon = 1.0e-8
    positive = delta > epsilon
    negative = delta < -epsilon
    limits = torch.full_like(delta, float("inf"))
    limits = torch.where(
        positive,
        (MAX_THRUST_PER_ROTOR_N - baseline) / delta,
        limits,
    )
    limits = torch.where(negative, baseline / (-delta), limits)
    return torch.clamp(torch.amin(limits, dim=1, keepdim=True), min=0.0, max=1.0)


def _fixed_safe_thrust(
    *,
    robot: Any,
    target_xyz: Any,
    target_yaw_deg: Any,
) -> FixedSafeControlCommand:
    """Compute legal rotor thrusts from public geometric set-points only."""

    import torch

    position = robot.data.root_pos_w
    velocity = robot.data.root_lin_vel_w
    roll, pitch, yaw = _euler_xyz_from_quaternion_wxyz(robot.data.root_quat_w)
    angular_velocity = robot.data.root_ang_vel_b
    if target_xyz.shape != position.shape:
        raise ValueError("CF2X target positions must have shape [fleet, 3]")
    target_yaw = torch.as_tensor(
        target_yaw_deg,
        device=robot.device,
        dtype=torch.float32,
    ).reshape(-1)
    if target_yaw.numel() == 1:
        target_yaw = target_yaw.repeat(int(robot.num_instances))
    if target_yaw.shape != yaw.shape:
        raise ValueError("CF2X target headings must contain one value per vehicle")

    horizontal_error = target_xyz[:, :2] - position[:, :2]
    horizontal_distance = torch.linalg.norm(horizontal_error, dim=1, keepdim=True)
    direction = horizontal_error / torch.clamp(horizontal_distance, min=1.0e-6)
    desired_horizontal_velocity = direction * torch.clamp(
        HORIZONTAL_POSITION_TO_SPEED_GAIN * horizontal_distance,
        min=0.0,
        max=MAX_DESIRED_3D_SPEED_MPS,
    )
    desired_vertical_velocity = torch.clamp(
        VERTICAL_POSITION_TO_SPEED_GAIN * (target_xyz[:, 2] - position[:, 2]),
        min=-MAX_DESIRED_VERTICAL_SPEED_MPS,
        max=MAX_DESIRED_VERTICAL_SPEED_MPS,
    ).reshape(-1, 1)
    desired_velocity_w = torch.cat(
        (desired_horizontal_velocity, desired_vertical_velocity), dim=1
    )
    desired_speed = torch.linalg.norm(desired_velocity_w, dim=1, keepdim=True)
    desired_velocity_w = desired_velocity_w * torch.clamp(
        MAX_DESIRED_3D_SPEED_MPS / torch.clamp(desired_speed, min=1.0e-6),
        max=1.0,
    )
    desired_acc_xy = HORIZONTAL_VELOCITY_ERROR_GAIN * (
        desired_velocity_w[:, :2] - velocity[:, :2]
    )
    cos_yaw = torch.cos(yaw)
    sin_yaw = torch.sin(yaw)
    desired_acc_body_x = cos_yaw * desired_acc_xy[:, 0] + sin_yaw * desired_acc_xy[:, 1]
    desired_acc_body_y = -sin_yaw * desired_acc_xy[:, 0] + cos_yaw * desired_acc_xy[:, 1]
    desired_tilt_pitch = torch.clamp(desired_acc_body_x / 9.81, min=-0.30, max=0.30)
    desired_tilt_roll = torch.clamp(-desired_acc_body_y / 9.81, min=-0.30, max=0.30)

    collective = HOVER_THRUST_PER_ROTOR_N * float(robot.num_thrusters)
    collective = collective + VERTICAL_VELOCITY_ERROR_GAIN_N_PER_MPS * (
        desired_velocity_w[:, 2] - velocity[:, 2]
    )
    target_yaw_rad = torch.deg2rad(target_yaw)
    yaw_error = torch.atan2(
        torch.sin(target_yaw_rad - yaw),
        torch.cos(target_yaw_rad - yaw),
    )
    wrench = torch.zeros(
        (int(robot.num_instances), 4),
        device=robot.device,
        dtype=torch.float32,
    )
    wrench[:, 0] = torch.clamp(
        collective,
        min=0.0,
        max=MAX_THRUST_PER_ROTOR_N * float(robot.num_thrusters),
    )
    wrench[:, 1] = 0.017 * (desired_tilt_roll - roll) - 0.0065 * angular_velocity[:, 0]
    wrench[:, 2] = 0.017 * (desired_tilt_pitch - pitch) - 0.0065 * angular_velocity[:, 1]
    raw_yaw_moment = 0.0040 * yaw_error - 0.0015 * angular_velocity[:, 2]
    wrench[:, 3] = torch.clamp(
        raw_yaw_moment,
        min=-MAX_SAFE_YAW_MOMENT_NM,
        max=MAX_SAFE_YAW_MOMENT_NM,
    )

    allocation = robot.allocation_matrix[[2, 3, 4, 5], :].to(
        device=robot.device,
        dtype=torch.float32,
    )
    try:
        collective_only = torch.zeros_like(wrench)
        collective_only[:, 0] = wrench[:, 0]
        collective_thrust = torch.linalg.solve(allocation, collective_only.T).T
        attitude_wrench = wrench.clone()
        attitude_wrench[:, 3] = 0.0
        attitude_delta = (
            torch.linalg.solve(allocation, attitude_wrench.T).T - collective_thrust
        )
        attitude_scale = _largest_feasible_allocation_scale(
            baseline=collective_thrust,
            delta=attitude_delta,
        )
        attitude_thrust = collective_thrust + attitude_scale * attitude_delta
        yaw_wrench = torch.zeros_like(wrench)
        yaw_wrench[:, 3] = wrench[:, 3]
        yaw_delta = torch.linalg.solve(allocation, yaw_wrench.T).T
        yaw_scale = _largest_feasible_allocation_scale(
            baseline=attitude_thrust,
            delta=yaw_delta,
        )
        thrust = attitude_thrust + yaw_scale * yaw_delta
    except RuntimeError as error:
        raise ValueError("CF2X allocation matrix is singular or incompatible") from error
    tolerance = 1.0e-5
    if not bool(torch.isfinite(thrust).all().item()) or bool(
        torch.any(thrust < -tolerance).item()
    ) or bool(torch.any(thrust > MAX_THRUST_PER_ROTOR_N + tolerance).item()):
        raise ValueError("CF2X allocator produced a non-finite or illegal thrust")
    return FixedSafeControlCommand(
        thrust=torch.clamp(thrust, min=0.0, max=MAX_THRUST_PER_ROTOR_N),
        desired_velocity_w=desired_velocity_w,
        attitude_allocation_scale=attitude_scale,
        yaw_allocation_scale=yaw_scale,
        yaw_moment_limited=(
            torch.abs(raw_yaw_moment - wrench[:, 3]).reshape(-1, 1) > 1.0e-8
        ),
    )


def _bounded_vertical_targets(
    start_positions: Any,
    *,
    minimum_altitude_m: float,
    maximum_altitude_m: float,
    offset_m: float = 0.45,
) -> Any:
    """Choose a public-start-relative pulse that stays inside the flight envelope."""

    import torch

    minimum = float(minimum_altitude_m)
    maximum = float(maximum_altitude_m)
    offset = float(offset_m)
    if not minimum < maximum or not 0.0 < offset < maximum - minimum:
        raise ValueError("vertical diagnostic envelope or offset is invalid")
    targets = start_positions.clone()
    upward = start_positions[:, 2] + offset <= maximum - 0.20
    downward = start_positions[:, 2] - offset >= minimum + 0.20
    if bool(torch.any(~upward & ~downward).item()):
        raise ValueError("flight envelope cannot contain a safe vertical diagnostic pulse")
    targets[:, 2] = torch.where(
        upward,
        start_positions[:, 2] + offset,
        start_positions[:, 2] - offset,
    )
    return targets


def _camera_frame_metrics(
    output: Mapping[str, Any], *, far_clip_m: float
) -> list[dict[str, float | int]]:
    import torch

    rgb = output["rgb"]
    depth = output["distance_to_image_plane"]
    semantic = output["semantic_segmentation"]
    if (
        rgb.ndim != 4
        or depth.ndim != 4
        or semantic.ndim != 4
        or rgb.shape[0] != depth.shape[0]
        or rgb.shape[0] != semantic.shape[0]
        or rgb.shape[-1] != 3
        or depth.shape[-1] != 1
        or semantic.shape[-1] != 1
    ):
        raise ValueError("native camera output shapes do not share the admitted ABI")
    rows: list[dict[str, float | int]] = []
    for index in range(int(rgb.shape[0])):
        rgb_row = rgb[index].to(dtype=torch.float32)
        depth_row = depth[index, ..., 0]
        finite = torch.isfinite(depth_row)
        non_far = finite & (depth_row < far_clip_m - 1.0e-3)
        rows.append(
            {
                "rgb_min": float(rgb_row.min().item()),
                "rgb_max": float(rgb_row.max().item()),
                "rgb_std": float(rgb_row.std().item()),
                "finite_depth_fraction": float(finite.to(torch.float32).mean().item()),
                "non_far_depth_fraction": float(
                    non_far.to(torch.float32).mean().item()
                ),
                "finite_depth_min_m": (
                    float(depth_row[finite].min().item()) if bool(finite.any()) else math.nan
                ),
                "finite_depth_max_m": (
                    float(depth_row[finite].max().item()) if bool(finite.any()) else math.nan
                ),
                "semantic_unique_id_count": int(torch.unique(semantic[index]).numel()),
            }
        )
    return rows


def _start_pose_rows(
    catalogue: Mapping[str, Any], episode: Mapping[str, Any]
) -> list[dict[str, Any]]:
    raw_starts = catalogue.get("start_poses")
    pose_ids = episode.get("agent_start_pose_ids")
    if not isinstance(raw_starts, list) or not isinstance(pose_ids, (list, tuple)):
        raise ValueError("native CF2X reset lacks public start poses")
    by_id = {
        str(row.get("pose_id")): row
        for row in raw_starts
        if isinstance(row, Mapping) and isinstance(row.get("pose_id"), str)
    }
    rows: list[dict[str, Any]] = []
    for pose_id in pose_ids:
        row = by_id.get(str(pose_id))
        if row is None:
            raise ValueError(f"native CF2X start pose is absent: {pose_id}")
        position = row.get("position_w_m")
        heading = row.get("heading_deg")
        if (
            not isinstance(position, list)
            or len(position) != 3
            or any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                for value in position
            )
            or isinstance(heading, bool)
            or not isinstance(heading, (int, float))
        ):
            raise ValueError(f"native CF2X start pose is malformed: {pose_id}")
        rows.append(
            {
                "pose_id": str(pose_id),
                "position_w_m": [float(value) for value in position],
                "heading_deg": float(heading),
            }
        )
    if len(rows) != int(episode.get("fleet_size", -1)):
        raise ValueError("native CF2X start count disagrees with fleet size")
    return rows


def _flight_altitude_bounds(catalogue: Mapping[str, Any]) -> tuple[float, float]:
    bounds = catalogue.get("flight_bounds_w_m")
    minimum = bounds.get("minimum") if isinstance(bounds, Mapping) else None
    maximum = bounds.get("maximum") if isinstance(bounds, Mapping) else None
    if (
        not isinstance(minimum, list)
        or not isinstance(maximum, list)
        or len(minimum) != 3
        or len(maximum) != 3
        or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in (*minimum, *maximum)
        )
    ):
        raise ValueError("native CF2X reset lacks valid public flight bounds")
    lower = float(minimum[2])
    upper = float(maximum[2])
    if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
        raise ValueError("native CF2X public altitude bounds are invalid")
    return lower, upper


def _create_environment_xform(path: str, translation: list[float]) -> None:
    import omni.usd
    from pxr import Gf, UsdGeom

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("native CF2X reset has no active USD stage")
    xform = UsdGeom.Xform.Define(stage, path)
    xform.AddTranslateOp().Set(Gf.Vec3d(*translation))


def _multirotor_cfg(robot_asset: Path, *, dt: float) -> Any:
    import isaaclab.sim as sim_utils
    from isaaclab_contrib.actuators import ThrusterCfg
    from isaaclab_contrib.assets import MultirotorCfg

    arm = 0.046
    yaw_ratio = 0.006
    allocation_matrix = [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        [-arm, arm, arm, -arm],
        [-arm, -arm, arm, arm],
        [yaw_ratio, -yaw_ratio, yaw_ratio, -yaw_ratio],
    ]
    return MultirotorCfg(
        prim_path="/World/NativeAgents/Env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(robot_asset),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                linear_damping=0.02,
                angular_damping=0.02,
                max_linear_velocity=25.0,
                max_angular_velocity=25.0,
                max_depenetration_velocity=1.0,
                enable_gyroscopic_forces=True,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=2,
            ),
            copy_from_source=False,
        ),
        init_state=MultirotorCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
            lin_vel=(0.0, 0.0, 0.0),
            ang_vel=(0.0, 0.0, 0.0),
            rps={name: 0.0 for name in THRUSTER_NAMES},
        ),
        actuators={
            "thrusters": ThrusterCfg(
                dt=dt,
                thrust_range=(0.0, 0.18),
                max_thrust_rate=100000.0,
                thrust_const_range=(1.0e-6, 1.0e-6),
                tau_inc_range=(0.04, 0.06),
                tau_dec_range=(0.02, 0.03),
                torque_to_thrust_ratio=yaw_ratio,
                thruster_names_expr=list(THRUSTER_NAMES),
            )
        },
        allocation_matrix=allocation_matrix,
        rotor_directions=[1, -1, 1, -1],
    )


@dataclass(slots=True)
class NativeCF2XSwarm:
    robot: Any
    camera: Any
    contact: Any
    start_rows: list[dict[str, Any]]
    dt: float
    horizontal_fov_deg: float
    vertical_fov_deg: float
    camera_pitch_deg: float
    far_clip_m: float
    minimum_altitude_m: float
    maximum_altitude_m: float

    @classmethod
    def spawn(
        cls,
        *,
        sim: Any,
        robot_asset: Path,
        catalogue: Mapping[str, Any],
        episode: Mapping[str, Any],
    ) -> NativeCF2XSwarm:
        import isaaclab.sim as sim_utils
        import torch
        from isaaclab.sensors import ContactSensor, ContactSensorCfg, TiledCamera, TiledCameraCfg
        from isaaclab_contrib.assets import Multirotor

        if not robot_asset.is_file():
            raise FileNotFoundError("verified CF2X robot asset is missing")
        starts = _start_pose_rows(catalogue, episode)
        minimum_altitude, maximum_altitude = _flight_altitude_bounds(catalogue)
        for index, row in enumerate(starts):
            _create_environment_xform(
                f"/World/NativeAgents/Env_{index}", row["position_w_m"]
            )
        robot = Multirotor(_multirotor_cfg(robot_asset, dt=float(sim.cfg.dt)))

        focal_length = 24.0
        horizontal_fov = float(episode["camera_horizontal_fov_deg"])
        vertical_fov = float(episode["camera_vertical_fov_deg"])
        pitch = float(episode["camera_pitch_deg"])
        recognition_range = float(episode["recognition_range_m"])
        far_clip = max(20.0, recognition_range + 2.0)
        camera = TiledCamera(
            TiledCameraCfg(
                prim_path="/World/NativeAgents/Env_.*/Robot/body/rgbd_camera",
                offset=TiledCameraCfg.OffsetCfg(
                    pos=CAMERA_OFFSET_BODY_M,
                    rot=_camera_pitch_quaternion_wxyz(pitch),
                    convention="world",
                ),
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=focal_length,
                    horizontal_aperture=_camera_aperture(focal_length, horizontal_fov),
                    vertical_aperture=_camera_aperture(focal_length, vertical_fov),
                    clipping_range=(0.1, far_clip),
                ),
                width=96,
                height=69,
                data_types=["rgb", "distance_to_image_plane", "semantic_segmentation"],
                colorize_semantic_segmentation=False,
                depth_clipping_behavior="max",
                update_latest_camera_pose=True,
            )
        )
        contact = ContactSensor(
            ContactSensorCfg(
                prim_path="/World/NativeAgents/Env_.*/Robot/.*",
                track_pose=False,
                track_air_time=True,
                force_threshold=0.01,
                history_length=1,
                debug_vis=False,
            )
        )

        sim.reset()
        robot.update(sim.cfg.dt)
        root_pose = torch.tensor(
            [
                [
                    *row["position_w_m"],
                    *_yaw_quaternion_wxyz(float(row["heading_deg"])),
                ]
                for row in starts
            ],
            device=robot.device,
            dtype=torch.float32,
        )
        root_velocity = torch.zeros((len(starts), 6), device=robot.device)
        robot.reset()
        robot.write_root_pose_to_sim(root_pose)
        robot.write_root_velocity_to_sim(root_velocity)
        robot.set_thrust_target(
            torch.full(
                (len(starts), int(robot.num_thrusters)),
                HOVER_THRUST_PER_ROTOR_N,
                device=robot.device,
            )
        )
        robot.write_data_to_sim()
        # A reset frame must not advance physics.  The thruster state starts at
        # zero RPS and cannot counter gravity within one integration step, so a
        # rendered ``sim.step`` injects a deterministic downward velocity before
        # the episode begins.  This mirrors IsaacLab's environment reset path:
        # propagate the written state to Fabric, then refresh RTX only.
        sim.forward()
        sim.render()
        robot.update(sim.cfg.dt)
        camera.update(sim.cfg.dt, force_recompute=True)
        contact.update(sim.cfg.dt, force_recompute=True)
        return cls(
            robot=robot,
            camera=camera,
            contact=contact,
            start_rows=starts,
            dt=float(sim.cfg.dt),
            horizontal_fov_deg=horizontal_fov,
            vertical_fov_deg=vertical_fov,
            camera_pitch_deg=pitch,
            far_clip_m=far_clip,
            minimum_altitude_m=minimum_altitude,
            maximum_altitude_m=maximum_altitude,
        )

    def reset_evidence(self) -> dict[str, Any]:
        import torch
        from isaaclab.utils import math as math_utils

        expected = torch.tensor(
            [row["position_w_m"] for row in self.start_rows],
            device=self.robot.device,
            dtype=torch.float32,
        )
        observed = self.robot.data.root_pos_w
        position_errors = torch.linalg.norm(observed - expected, dim=1)
        velocities = torch.linalg.norm(self.robot.data.root_lin_vel_w, dim=1)
        output = self.camera.data.output
        required_frames = ("rgb", "distance_to_image_plane", "semantic_segmentation")
        missing = [kind for kind in required_frames if kind not in output]
        frame_hashes = {
            kind: _tensor_sha256(output[kind]) for kind in required_frames if kind in output
        }
        frame_shapes = {
            kind: list(output[kind].shape) for kind in required_frames if kind in output
        }
        frame_metrics = (
            _camera_frame_metrics(output, far_clip_m=self.far_clip_m)
            if not missing
            else []
        )
        finite_depth = bool(
            frame_metrics
            and all(row["finite_depth_fraction"] == 1.0 for row in frame_metrics)
        )
        nonblank_depth = bool(
            frame_metrics
            and all(row["non_far_depth_fraction"] > 0.0 for row in frame_metrics)
        )
        nonblank_rgb = bool(
            frame_metrics and all(row["rgb_std"] > 0.0 for row in frame_metrics)
        )
        body_position = self.robot.data.root_pos_w
        body_quaternion = self.robot.data.root_quat_w
        camera_offset = torch.tensor(
            [CAMERA_OFFSET_BODY_M], device=self.robot.device, dtype=torch.float32
        ).repeat(len(self.start_rows), 1)
        camera_rotation = torch.tensor(
            [_camera_pitch_quaternion_wxyz(self.camera_pitch_deg)],
            device=self.robot.device,
            dtype=torch.float32,
        ).repeat(len(self.start_rows), 1)
        expected_camera_position, expected_camera_quaternion = (
            math_utils.combine_frame_transforms(
                body_position,
                body_quaternion,
                camera_offset,
                camera_rotation,
            )
        )
        observed_camera_position = self.camera.data.pos_w
        observed_camera_quaternion = self.camera.data.quat_w_world
        camera_position_error = torch.linalg.norm(
            observed_camera_position - expected_camera_position, dim=1
        )
        camera_orientation_error = torch.minimum(
            torch.linalg.norm(
                observed_camera_quaternion - expected_camera_quaternion, dim=1
            ),
            torch.linalg.norm(
                observed_camera_quaternion + expected_camera_quaternion, dim=1
            ),
        )
        intrinsics = self.camera.data.intrinsic_matrices
        observed_horizontal_fov = torch.rad2deg(
            2.0 * torch.atan(float(self.camera.cfg.width) / (2.0 * intrinsics[:, 0, 0]))
        )
        observed_vertical_fov = torch.rad2deg(
            2.0 * torch.atan(float(self.camera.cfg.height) / (2.0 * intrinsics[:, 1, 1]))
        )
        horizontal_fov_error = torch.abs(
            observed_horizontal_fov - self.horizontal_fov_deg
        )
        vertical_fov_error = torch.abs(observed_vertical_fov - self.vertical_fov_deg)
        contact_forces = self.contact.data.net_forces_w
        contact_shape = list(contact_forces.shape)
        return {
            "fleet_size": len(self.start_rows),
            "robot_num_instances": int(self.robot.num_instances),
            "robot_num_thrusters": int(self.robot.num_thrusters),
            "start_pose_ids": [row["pose_id"] for row in self.start_rows],
            "maximum_start_position_error_m": float(position_errors.max().item()),
            "maximum_reset_linear_speed_mps": float(velocities.max().item()),
            "camera_frame_shapes": frame_shapes,
            "camera_frame_sha256": frame_hashes,
            "camera_frame_metrics": frame_metrics,
            "camera_missing_outputs": missing,
            "camera_has_finite_depth": finite_depth,
            "camera_has_non_far_depth": nonblank_depth,
            "camera_has_nonconstant_rgb": nonblank_rgb,
            "camera_position_w_m": observed_camera_position.detach().cpu().tolist(),
            "camera_quaternion_wxyz": observed_camera_quaternion.detach().cpu().tolist(),
            "camera_intrinsic_matrices": intrinsics.detach().cpu().tolist(),
            "camera_observed_horizontal_fov_deg": (
                observed_horizontal_fov.detach().cpu().tolist()
            ),
            "camera_observed_vertical_fov_deg": (
                observed_vertical_fov.detach().cpu().tolist()
            ),
            "maximum_camera_mount_position_error_m": float(
                camera_position_error.max().item()
            ),
            "maximum_camera_mount_orientation_residual": float(
                camera_orientation_error.max().item()
            ),
            "maximum_camera_horizontal_fov_error_deg": float(
                horizontal_fov_error.max().item()
            ),
            "maximum_camera_vertical_fov_error_deg": float(
                vertical_fov_error.max().item()
            ),
            "contact_force_shape": contact_shape,
            "contact_force_sha256": _tensor_sha256(contact_forces),
            "dynamics_reset_verified": bool(
                int(self.robot.num_instances) == len(self.start_rows)
                and int(self.robot.num_thrusters) == 4
                and float(position_errors.max().item()) <= 0.05
                and float(velocities.max().item()) <= 0.05
            ),
            "sensor_reset_verified": bool(
                not missing
                and finite_depth
                and nonblank_depth
                and nonblank_rgb
                and float(camera_position_error.max().item()) <= 0.02
                and float(camera_orientation_error.max().item()) <= 1.0e-3
                and float(horizontal_fov_error.max().item()) <= 1.0
                and float(vertical_fov_error.max().item()) <= 1.0
            ),
            "contact_reset_verified": bool(contact_forces.numel() > 0),
            "renderer_reset_verified": nonblank_rgb,
        }

    def run_vertical_pulse_diagnostic(
        self,
        sim: Any,
        *,
        duration_s: float = 2.5,
        capture_interval_steps: int = 15,
        evaluator_capture: Callable[[int], Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Apply rotor thrust only and retain multi-frame non-formal evidence."""

        import torch
        from isaaclab.utils import math as math_utils

        duration = float(duration_s)
        if not math.isfinite(duration) or duration <= 0.0:
            raise ValueError("dynamic diagnostic duration must be finite and positive")
        if (
            not isinstance(capture_interval_steps, int)
            or isinstance(capture_interval_steps, bool)
            or capture_interval_steps < 1
        ):
            raise ValueError("capture interval must be a positive integer")
        step_count = max(2, math.ceil(duration / self.dt))
        initial_position = self.robot.data.root_pos_w.detach().clone()
        target_position = _bounded_vertical_targets(
            initial_position,
            minimum_altitude_m=self.minimum_altitude_m,
            maximum_altitude_m=self.maximum_altitude_m,
        )
        target_heading = torch.tensor(
            [row["heading_deg"] for row in self.start_rows],
            device=self.robot.device,
            dtype=torch.float32,
        )
        trace: list[dict[str, Any]] = []
        evaluator_capture_evidence: list[dict[str, Any]] = []
        thrust_rows: list[list[list[float]]] = []
        maximum_contact_force_n = 0.0
        maximum_speed_mps = 0.0
        minimum_thrust_n = math.inf
        maximum_thrust_n = 0.0
        minimum_attitude_scale = 1.0
        minimum_yaw_scale = 1.0
        yaw_limited_count = 0

        def capture(step_index: int) -> None:
            nonlocal maximum_contact_force_n
            output = self.camera.data.output
            body_position = self.robot.data.root_pos_w
            body_quaternion = self.robot.data.root_quat_w
            camera_offset = torch.tensor(
                [CAMERA_OFFSET_BODY_M],
                device=self.robot.device,
                dtype=torch.float32,
            ).repeat(len(self.start_rows), 1)
            camera_rotation = torch.tensor(
                [_camera_pitch_quaternion_wxyz(self.camera_pitch_deg)],
                device=self.robot.device,
                dtype=torch.float32,
            ).repeat(len(self.start_rows), 1)
            expected_position, expected_quaternion = math_utils.combine_frame_transforms(
                body_position,
                body_quaternion,
                camera_offset,
                camera_rotation,
            )
            camera_position_error = torch.linalg.norm(
                self.camera.data.pos_w - expected_position,
                dim=1,
            )
            camera_orientation_error = torch.minimum(
                torch.linalg.norm(
                    self.camera.data.quat_w_world - expected_quaternion,
                    dim=1,
                ),
                torch.linalg.norm(
                    self.camera.data.quat_w_world + expected_quaternion,
                    dim=1,
                ),
            )
            contact_forces = self.contact.data.net_forces_w
            contact_force = float(torch.linalg.norm(contact_forces, dim=-1).max().item())
            maximum_contact_force_n = max(maximum_contact_force_n, contact_force)
            timestamp_ns = int(round(step_index * self.dt * 1_000_000_000))
            trace.append(
                {
                    "step_index": step_index,
                    "timestamp_ns": timestamp_ns,
                    "body_position_w_m": body_position.detach().cpu().tolist(),
                    "body_quaternion_wxyz": body_quaternion.detach().cpu().tolist(),
                    "body_linear_velocity_w_mps": (
                        self.robot.data.root_lin_vel_w.detach().cpu().tolist()
                    ),
                    "camera_position_w_m": self.camera.data.pos_w.detach().cpu().tolist(),
                    "maximum_camera_mount_position_error_m": float(
                        camera_position_error.max().item()
                    ),
                    "maximum_camera_mount_orientation_residual": float(
                        camera_orientation_error.max().item()
                    ),
                    "rgb_sha256_by_agent": [
                        _tensor_sha256(output["rgb"][index])
                        for index in range(len(self.start_rows))
                    ],
                    "depth_sha256_by_agent": [
                        _tensor_sha256(output["distance_to_image_plane"][index])
                        for index in range(len(self.start_rows))
                    ],
                    "semantic_sha256_by_agent": [
                        _tensor_sha256(output["semantic_segmentation"][index])
                        for index in range(len(self.start_rows))
                    ],
                    "camera_frame_metrics": _camera_frame_metrics(
                        output,
                        far_clip_m=self.far_clip_m,
                    ),
                    "maximum_contact_force_n": contact_force,
                    "contact_force_sha256": _tensor_sha256(contact_forces),
                }
            )
            if evaluator_capture is not None:
                evaluator_capture_evidence.append(dict(evaluator_capture(timestamp_ns)))

        capture(0)
        for step_index in range(1, step_count + 1):
            command = _fixed_safe_thrust(
                robot=self.robot,
                target_xyz=target_position,
                target_yaw_deg=target_heading,
            )
            self.robot.set_thrust_target(command.thrust)
            self.robot.write_data_to_sim()
            thrust_rows.append(command.thrust.detach().cpu().tolist())
            minimum_thrust_n = min(minimum_thrust_n, float(command.thrust.min().item()))
            maximum_thrust_n = max(maximum_thrust_n, float(command.thrust.max().item()))
            minimum_attitude_scale = min(
                minimum_attitude_scale,
                float(command.attitude_allocation_scale.min().item()),
            )
            minimum_yaw_scale = min(
                minimum_yaw_scale,
                float(command.yaw_allocation_scale.min().item()),
            )
            yaw_limited_count += int(command.yaw_moment_limited.sum().item())
            capture_now = (
                step_index % capture_interval_steps == 0 or step_index == step_count
            )
            sim.step(render=capture_now)
            self.robot.update(self.dt)
            self.contact.update(self.dt, force_recompute=True)
            speed = float(
                torch.linalg.norm(self.robot.data.root_lin_vel_w, dim=1).max().item()
            )
            maximum_speed_mps = max(maximum_speed_mps, speed)
            if capture_now:
                self.camera.update(self.dt, force_recompute=True)
                capture(step_index)

        final_position = self.robot.data.root_pos_w.detach()
        displacement = torch.linalg.norm(final_position - initial_position, dim=1)
        target_error = torch.linalg.norm(final_position - target_position, dim=1)
        first_frame = trace[0]
        last_frame = trace[-1]
        frame_changed = [
            first_frame["rgb_sha256_by_agent"][index]
            != last_frame["rgb_sha256_by_agent"][index]
            for index in range(len(self.start_rows))
        ]
        maximum_camera_position_error = max(
            float(row["maximum_camera_mount_position_error_m"]) for row in trace
        )
        maximum_camera_orientation_error = max(
            float(row["maximum_camera_mount_orientation_residual"]) for row in trace
        )
        thrust_payload = repr(thrust_rows).encode("ascii")
        return {
            "formal": False,
            "diagnostic_kind": "public-start-relative-cf2x-vertical-pulse-v1",
            "private_target_information_used": False,
            "root_pose_writes_after_reset": 0,
            "control_application": "rotor-thrust-only",
            "control_step_count": step_count,
            "capture_count": len(trace),
            "duration_s": step_count * self.dt,
            "target_position_w_m": target_position.detach().cpu().tolist(),
            "final_position_w_m": final_position.cpu().tolist(),
            "displacement_m_by_agent": displacement.cpu().tolist(),
            "target_error_m_by_agent": target_error.cpu().tolist(),
            "minimum_thrust_n": minimum_thrust_n,
            "maximum_thrust_n": maximum_thrust_n,
            "minimum_attitude_allocation_scale": minimum_attitude_scale,
            "minimum_yaw_allocation_scale": minimum_yaw_scale,
            "yaw_moment_limited_count": yaw_limited_count,
            "maximum_speed_mps": maximum_speed_mps,
            "maximum_contact_force_n": maximum_contact_force_n,
            "rgb_frame_changed_by_agent": frame_changed,
            "maximum_camera_mount_position_error_m": maximum_camera_position_error,
            "maximum_camera_mount_orientation_residual": (
                maximum_camera_orientation_error
            ),
            "thrust_trace_sha256": hashlib.sha256(thrust_payload).hexdigest(),
            "dynamic_motion_observed": bool(torch.all(displacement > 0.05).item()),
            "dynamic_camera_freshness_observed": all(frame_changed),
            "dynamic_camera_mount_verified": bool(
                maximum_camera_position_error <= 0.02
                and maximum_camera_orientation_error <= 1.0e-3
            ),
            "trace": trace,
            "evaluator_capture_evidence": evaluator_capture_evidence,
        }

    def run_action_token_diagnostic(
        self,
        sim: Any,
        *,
        token: ActionToken,
        pose_table: tuple[OnlineViewPose, ...],
        waypoint_settle_time_s: float,
        dwell_time_s: float,
        waypoint_arrival_tolerance_m: float,
        flight_bounds_min_w_m: tuple[float, float, float],
        flight_bounds_max_w_m: tuple[float, float, float],
        communication_hold_s: float = 0.0,
        capture_interval_steps: int = 15,
        evaluator_capture: Callable[[int], Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Apply one admitted ActionToken using rotor thrust and no pose teleportation."""

        import torch

        routes = _resolve_action_token_routes(
            token,
            pose_table,
            fleet_size=len(self.start_rows),
        )
        dwell = float(dwell_time_s)
        if not math.isfinite(dwell) or dwell <= 0.0:
            raise ValueError("ActionToken dwell time must be finite and positive")
        waypoint_settle = float(waypoint_settle_time_s)
        if not math.isfinite(waypoint_settle) or waypoint_settle < 0.0:
            raise ValueError(
                "ActionToken waypoint settle time must be finite and non-negative"
            )
        arrival_tolerance = float(waypoint_arrival_tolerance_m)
        if not math.isfinite(arrival_tolerance) or arrival_tolerance <= 0.0:
            raise ValueError("ActionToken arrival tolerance must be finite and positive")
        if (
            not isinstance(capture_interval_steps, int)
            or isinstance(capture_interval_steps, bool)
            or capture_interval_steps < 1
        ):
            raise ValueError("capture interval must be a positive integer")
        communication_hold = float(communication_hold_s)
        if not math.isfinite(communication_hold) or communication_hold < 0.0:
            raise ValueError("communication hold must be finite and non-negative")
        lower = torch.tensor(
            flight_bounds_min_w_m,
            device=self.robot.device,
            dtype=torch.float32,
        )
        upper = torch.tensor(
            flight_bounds_max_w_m,
            device=self.robot.device,
            dtype=torch.float32,
        )
        if lower.shape != (3,) or upper.shape != (3,) or bool(torch.any(lower >= upper)):
            raise ValueError("ActionToken flight bounds must have positive 3-D extent")
        maximum_steps = max(1, math.floor(token.action_budget_s / self.dt + 1.0e-9))
        dwell_steps = max(1, math.ceil(dwell / self.dt))
        settle_steps = math.ceil(waypoint_settle / self.dt)
        route_indices = [0 for _ in routes]
        arrival_recorded = [[False for _ in route] for route in routes]
        required_settle_steps: list[list[int]] = []
        required_dwell_steps: list[list[int]] = []
        initial_position = self.robot.data.root_pos_w.detach().clone()
        for agent_index, route in enumerate(routes):
            preceding = tuple(float(value) for value in initial_position[agent_index].tolist())
            route_settle: list[int] = []
            route_dwell: list[int] = []
            for pose in route:
                distance = math.dist(preceding, pose.position_w_m)
                route_settle.append(settle_steps if distance > 1.0e-12 else 0)
                route_dwell.append(dwell_steps if pose.viewpoint_kind == "frontier" else 0)
                preceding = pose.position_w_m
            required_settle_steps.append(route_settle)
            required_dwell_steps.append(route_dwell)
        settle_remaining = [0 for _ in routes]
        dwell_remaining = [0 for _ in routes]
        hold_reset_count = [0 for _ in routes]
        arrivals: list[list[dict[str, Any]]] = [[] for _ in routes]
        applied_positions: list[list[list[float]]] = [[] for _ in routes]
        trace: list[dict[str, Any]] = []
        evaluator_capture_evidence: list[dict[str, Any]] = []
        thrust_rows: list[list[list[float]]] = []
        maximum_contact_force_n = 0.0
        maximum_speed_mps = 0.0
        minimum_thrust_n = math.inf
        maximum_thrust_n = 0.0
        minimum_attitude_scale = 1.0
        minimum_yaw_scale = 1.0
        yaw_limited_count = 0
        guard_intervention_count = 0
        guard_reasons: list[str] = []
        communication_hold_steps = math.ceil(communication_hold / self.dt)
        hold_steps_remaining = communication_hold_steps
        route_completed_step: int | None = None

        def capture(step_index: int) -> None:
            output = self.camera.data.output
            timestamp_ns = int(round(step_index * self.dt * 1_000_000_000))
            positions = self.robot.data.root_pos_w.detach().cpu().tolist()
            trace.append(
                {
                    "step_index": step_index,
                    "timestamp_ns": timestamp_ns,
                    "body_position_w_m": positions,
                    "body_quaternion_wxyz": (
                        self.robot.data.root_quat_w.detach().cpu().tolist()
                    ),
                    "body_linear_velocity_w_mps": (
                        self.robot.data.root_lin_vel_w.detach().cpu().tolist()
                    ),
                    "route_indices": list(route_indices),
                    "settle_remaining_steps": list(settle_remaining),
                    "dwell_remaining_steps": list(dwell_remaining),
                    "rgb_sha256_by_agent": [
                        _tensor_sha256(output["rgb"][index])
                        for index in range(len(self.start_rows))
                    ],
                    "depth_sha256_by_agent": [
                        _tensor_sha256(output["distance_to_image_plane"][index])
                        for index in range(len(self.start_rows))
                    ],
                    "semantic_sha256_by_agent": [
                        _tensor_sha256(output["semantic_segmentation"][index])
                        for index in range(len(self.start_rows))
                    ],
                    "camera_frame_metrics": _camera_frame_metrics(
                        output,
                        far_clip_m=self.far_clip_m,
                    ),
                    "maximum_contact_force_n": float(
                        torch.linalg.norm(self.contact.data.net_forces_w, dim=-1)
                        .max()
                        .item()
                    ),
                    "contact_force_sha256": _tensor_sha256(
                        self.contact.data.net_forces_w
                    ),
                }
            )
            if evaluator_capture is not None:
                evaluator_capture_evidence.append(dict(evaluator_capture(timestamp_ns)))

        capture(0)
        completed = False
        timed_out = False
        executed_steps = 0

        def admit_arrivals(position: Any, step_index: int) -> None:
            for agent_index, route in enumerate(routes):
                while route_indices[agent_index] < len(route):
                    waypoint_index = route_indices[agent_index]
                    pose = route[waypoint_index]
                    target = torch.tensor(
                        pose.position_w_m,
                        device=self.robot.device,
                        dtype=torch.float32,
                    )
                    error = float(
                        torch.linalg.norm(position[agent_index] - target).item()
                    )
                    if error > arrival_tolerance:
                        if arrival_recorded[agent_index][waypoint_index] and (
                            settle_remaining[agent_index] > 0
                            or dwell_remaining[agent_index] > 0
                        ):
                            settle_remaining[agent_index] = required_settle_steps[
                                agent_index
                            ][waypoint_index]
                            dwell_remaining[agent_index] = required_dwell_steps[
                                agent_index
                            ][waypoint_index]
                            hold_reset_count[agent_index] += 1
                        break
                    if not arrival_recorded[agent_index][waypoint_index]:
                        arrival_recorded[agent_index][waypoint_index] = True
                        settle_remaining[agent_index] = required_settle_steps[
                            agent_index
                        ][waypoint_index]
                        dwell_remaining[agent_index] = required_dwell_steps[
                            agent_index
                        ][waypoint_index]
                        arrivals[agent_index].append(
                            {
                                "pose_id": pose.pose_id,
                                "viewpoint_kind": pose.viewpoint_kind,
                                "arrival_step": step_index,
                                "arrival_error_m": error,
                                "required_settle_steps": required_settle_steps[
                                    agent_index
                                ][waypoint_index],
                                "required_dwell_steps": required_dwell_steps[
                                    agent_index
                                ][waypoint_index],
                                "applied_position_w_m": position[agent_index]
                                .detach()
                                .cpu()
                                .tolist(),
                            }
                        )
                    if (
                        settle_remaining[agent_index] > 0
                        or dwell_remaining[agent_index] > 0
                    ):
                        break
                    route_indices[agent_index] += 1

        for step_index in range(1, maximum_steps + 1):
            current_position = self.robot.data.root_pos_w.detach()
            admit_arrivals(current_position, step_index - 1)
            completed = all(
                route_index >= len(route)
                for route_index, route in zip(route_indices, routes, strict=True)
            )
            if completed:
                if route_completed_step is None:
                    route_completed_step = step_index - 1
                if hold_steps_remaining <= 0:
                    executed_steps = step_index - 1
                    break
            holding_for_communication = completed and hold_steps_remaining > 0

            target_position_rows: list[tuple[float, float, float]] = []
            target_headings: list[float] = []
            for agent_index, route in enumerate(routes):
                if route_indices[agent_index] >= len(route):
                    target_position_rows.append(tuple(route[-1].position_w_m))
                    target_headings.append(route[-1].heading_deg)
                else:
                    pose = route[route_indices[agent_index]]
                    target_position_rows.append(tuple(pose.position_w_m))
                    target_headings.append(pose.heading_deg)
            target_position = torch.tensor(
                target_position_rows,
                device=self.robot.device,
                dtype=torch.float32,
            )
            command = _fixed_safe_thrust(
                robot=self.robot,
                target_xyz=target_position,
                target_yaw_deg=target_headings,
            )
            self.robot.set_thrust_target(command.thrust)
            self.robot.write_data_to_sim()
            thrust_rows.append(command.thrust.detach().cpu().tolist())
            minimum_thrust_n = min(minimum_thrust_n, float(command.thrust.min().item()))
            maximum_thrust_n = max(maximum_thrust_n, float(command.thrust.max().item()))
            minimum_attitude_scale = min(
                minimum_attitude_scale,
                float(command.attitude_allocation_scale.min().item()),
            )
            minimum_yaw_scale = min(
                minimum_yaw_scale,
                float(command.yaw_allocation_scale.min().item()),
            )
            yaw_limited_count += int(command.yaw_moment_limited.sum().item())
            capture_now = (
                step_index % capture_interval_steps == 0
                or step_index == maximum_steps
            )
            sim.step(render=capture_now)
            self.robot.update(self.dt)
            self.contact.update(self.dt, force_recompute=True)
            executed_steps = step_index
            observed = self.robot.data.root_pos_w.detach()
            for agent_index, position in enumerate(observed.cpu().tolist()):
                applied_positions[agent_index].append(position)
            speed = float(
                torch.linalg.norm(self.robot.data.root_lin_vel_w, dim=1).max().item()
            )
            maximum_speed_mps = max(maximum_speed_mps, speed)
            contact_force = float(
                torch.linalg.norm(self.contact.data.net_forces_w, dim=-1).max().item()
            )
            maximum_contact_force_n = max(maximum_contact_force_n, contact_force)
            if contact_force > CONTACT_HARD_FAIL_N:
                guard_reasons.append("physical_contact")
            if bool(torch.any(observed < lower - 1.0e-6).item()) or bool(
                torch.any(observed > upper + 1.0e-6).item()
            ):
                guard_reasons.append("flight_bounds_violation")
            if guard_reasons:
                guard_intervention_count += 1
                if capture_now:
                    self.camera.update(self.dt, force_recompute=True)
                    capture(step_index)
                break

            for agent_index, route in enumerate(routes):
                if route_indices[agent_index] >= len(route):
                    continue
                pose = route[route_indices[agent_index]]
                if not arrival_recorded[agent_index][route_indices[agent_index]]:
                    continue
                error = float(
                    torch.linalg.norm(
                        observed[agent_index]
                        - torch.tensor(
                            pose.position_w_m,
                            device=self.robot.device,
                            dtype=torch.float32,
                        )
                    ).item()
                )
                if error <= arrival_tolerance:
                    if settle_remaining[agent_index] > 0:
                        settle_remaining[agent_index] -= 1
                    elif dwell_remaining[agent_index] > 0:
                        dwell_remaining[agent_index] -= 1
            admit_arrivals(observed, step_index)
            if capture_now:
                self.camera.update(self.dt, force_recompute=True)
                capture(step_index)
            if holding_for_communication:
                hold_steps_remaining -= 1
        else:
            timed_out = True

        final_position = self.robot.data.root_pos_w.detach()
        completed = all(
            route_index >= len(route)
            for route_index, route in zip(route_indices, routes, strict=True)
        )
        communication_hold_completed = hold_steps_remaining <= 0
        if (
            (not completed or not communication_hold_completed)
            and not guard_reasons
            and executed_steps >= maximum_steps
        ):
            timed_out = True
        final_errors = []
        for agent_index, route in enumerate(routes):
            final_errors.append(
                float(
                    torch.linalg.norm(
                        final_position[agent_index]
                        - torch.tensor(
                            route[-1].position_w_m,
                            device=self.robot.device,
                            dtype=torch.float32,
                        )
                    ).item()
                )
            )
        thrust_payload = repr(thrust_rows).encode("ascii")
        return {
            "formal": False,
            "diagnostic_kind": "action-token-bound-cf2x-route-v1",
            "private_target_information_used": False,
            "action_token_sha256": token.digest(),
            "root_pose_writes_after_reset": 0,
            "control_application": "rotor-thrust-only",
            "control_step_count": executed_steps,
            "capture_count": len(trace),
            "duration_s": executed_steps * self.dt,
            "action_budget_s": token.action_budget_s,
            "timing_model_id": "stop-to-stop-trapezoidal-v1",
            "waypoint_settle_time_s": waypoint_settle,
            "waypoint_settle_steps": settle_steps,
            "required_settle_steps_by_agent": required_settle_steps,
            "required_dwell_steps_by_agent": required_dwell_steps,
            "hold_reset_count_by_agent": hold_reset_count,
            "all_waypoint_holds_completed": bool(
                completed
                and all(value == 0 for value in settle_remaining)
                and all(value == 0 for value in dwell_remaining)
            ),
            "waypoint_arrival_tolerance_m": arrival_tolerance,
            "contact_hard_fail_n": CONTACT_HARD_FAIL_N,
            "route_completed": completed,
            "route_completed_step": route_completed_step,
            "communication_hold_requested_s": communication_hold,
            "communication_hold_steps": communication_hold_steps,
            "communication_hold_completed": communication_hold_completed,
            "timed_out": timed_out,
            "guard_intervention_count": guard_intervention_count,
            "guard_reasons": sorted(set(guard_reasons)),
            "route_indices": route_indices,
            "route_lengths": [len(route) for route in routes],
            "waypoint_arrivals": arrivals,
            "applied_agent_positions_w_m": applied_positions,
            "applied_pose_sample_count": sum(len(row) for row in applied_positions),
            "initial_position_w_m": initial_position.cpu().tolist(),
            "final_position_w_m": final_position.cpu().tolist(),
            "final_return_error_m_by_agent": final_errors,
            "minimum_thrust_n": minimum_thrust_n,
            "maximum_thrust_n": maximum_thrust_n,
            "minimum_attitude_allocation_scale": minimum_attitude_scale,
            "minimum_yaw_allocation_scale": minimum_yaw_scale,
            "yaw_moment_limited_count": yaw_limited_count,
            "maximum_speed_mps": maximum_speed_mps,
            "maximum_contact_force_n": maximum_contact_force_n,
            "thrust_trace_sha256": hashlib.sha256(thrust_payload).hexdigest(),
            "energy_proxy_model_id": ENERGY_PROXY_MODEL_ID,
            "energy_proxy_j": _ideal_induced_energy_j(thrust_rows, dt_s=self.dt),
            "energy_proxy_air_density_kg_m3": AIR_DENSITY_KG_M3,
            "energy_proxy_rotor_radius_m": CF2X_ROTOR_RADIUS_M,
            "trace": trace,
            "evaluator_capture_evidence": evaluator_capture_evidence,
        }
