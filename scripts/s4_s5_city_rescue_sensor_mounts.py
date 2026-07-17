"""Sensor mount helpers for S4/S5 city-only rescue diagnostics.

The cf2x USD asset is intentionally kept unchanged.  These helpers attach
IsaacLab sensors to the live cf2x body prims at runtime so future rescue runs
can move away from privileged target/root-state-only control.
"""

from __future__ import annotations

import argparse
import math
import traceback
from dataclasses import dataclass, field
from typing import Any

import torch

import isaaclab.sim as sim_utils
from isaaclab.sensors import (
    ContactSensor,
    ContactSensorCfg,
    Imu,
    ImuCfg,
    TiledCamera,
    TiledCameraCfg,
)
from isaaclab.sensors.ray_caster import RayCaster, RayCasterCfg, patterns


DEFAULT_SENSOR_PARENT_PRIM = "/World/Env_.*/Robot/body"
DEFAULT_SENSOR_CONTACT_PRIM = "/World/Env_.*/Robot/.*"
DEFAULT_SENSOR_MESH_TARGET = "/World/StaticScene"


def add_city_rescue_sensor_args(parser: argparse.ArgumentParser) -> None:
    """Add default-off runtime sensor mount options to a live-runner parser."""

    parser.add_argument(
        "--enable-city-rescue-sensors",
        action="store_true",
        help="Attach RayCaster/LiDAR, IMU, contact, and optional RGB-D sensors to cf2x body prims.",
    )
    parser.add_argument(
        "--sensor-parent-prim",
        default=DEFAULT_SENSOR_PARENT_PRIM,
        help="Prim expression for body-mounted IMU/RayCaster/RGB-D sensors.",
    )
    parser.add_argument(
        "--sensor-contact-prim",
        default=DEFAULT_SENSOR_CONTACT_PRIM,
        help="Prim expression for contact reporting across cf2x bodies.",
    )
    parser.add_argument(
        "--sensor-raycast-mesh-prim",
        default=DEFAULT_SENSOR_MESH_TARGET,
        help="Static-scene prim expression used as the RayCaster obstacle target.",
    )
    parser.add_argument(
        "--sensor-raycast-mesh-prims",
        nargs="*",
        default=None,
        help="Optional explicit list of RayCaster mesh prim targets. Overrides --sensor-raycast-mesh-prim.",
    )
    parser.add_argument("--sensor-debug-vis", action="store_true", help="Enable IsaacLab sensor debug visualization.")
    parser.add_argument("--sensor-strict", action="store_true", help="Raise if any requested sensor fails to mount.")
    parser.add_argument("--sensor-lidar-channels", type=int, default=16)
    parser.add_argument("--sensor-lidar-horizontal-res-deg", type=float, default=10.0)
    parser.add_argument("--sensor-lidar-horizontal-fov-deg", type=float, default=360.0)
    parser.add_argument("--sensor-lidar-vertical-fov-min-deg", type=float, default=-20.0)
    parser.add_argument("--sensor-lidar-vertical-fov-max-deg", type=float, default=20.0)
    parser.add_argument("--sensor-lidar-max-distance-m", type=float, default=35.0)
    parser.add_argument(
        "--sensor-lidar-update-interval-inner-steps",
        type=int,
        default=4,
        help="Fixed local-safety LiDAR cadence during motion. It never enables online mapping.",
    )
    parser.add_argument(
        "--enable-city-rescue-rgbd-camera",
        action="store_true",
        help="Also attach an RGB-D TiledCamera. Default off because it requires RTX rendering and is heavier.",
    )
    parser.add_argument("--sensor-camera-width", type=int, default=160)
    parser.add_argument("--sensor-camera-height", type=int, default=120)
    parser.add_argument("--sensor-camera-max-distance-m", type=float, default=45.0)
    parser.add_argument(
        "--enable-city-rescue-semantic-camera",
        action="store_true",
        help="Mount the evaluator-only forward semantic/depth TiledCamera required by camera_semantic_discovery_v2.",
    )
    parser.add_argument("--semantic-camera-width", type=int, default=160)
    parser.add_argument("--semantic-camera-height", type=int, default=120)
    parser.add_argument("--semantic-camera-max-depth-m", type=float, default=8.0)
    parser.add_argument("--semantic-camera-min-target-pixels", type=int, default=9)
    parser.add_argument("--semantic-camera-continuous-frames", type=int, default=3)
    parser.add_argument("--semantic-camera-depth-tolerance-m", type=float, default=0.35)
    parser.add_argument("--semantic-target-marker-radius-m", type=float, default=0.35)


def _safe_tensor(value: Any, *, max_items: int = 12) -> Any:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        tensor = value.detach()
        if tensor.numel() > max_items:
            flat = tensor.flatten()
            return [float(x) for x in flat[:max_items].cpu().tolist()]
        return tensor.cpu().tolist()
    return value


def _finite_stats(tensor: torch.Tensor | None) -> dict[str, Any]:
    if tensor is None:
        return {"available": False}
    values = tensor.detach().float().flatten()
    finite = values[torch.isfinite(values)]
    if finite.numel() == 0:
        return {"available": True, "finite_count": 0, "total_count": int(values.numel())}
    return {
        "available": True,
        "finite_count": int(finite.numel()),
        "total_count": int(values.numel()),
        "min": float(finite.min().cpu()),
        "mean": float(finite.mean().cpu()),
        "max": float(finite.max().cpu()),
    }


def _shape(value: Any) -> list[int] | None:
    if isinstance(value, torch.Tensor):
        return [int(dim) for dim in value.shape]
    return None


@dataclass
class MountedCityRescueSensors:
    enabled: bool
    strict: bool
    requires_render: bool = False
    mount_report: dict[str, Any] = field(default_factory=dict)
    lidar: RayCaster | None = None
    imu: Imu | None = None
    contact: ContactSensor | None = None
    rgbd_camera: TiledCamera | None = None
    semantic_camera: TiledCamera | None = None
    last_update_report: dict[str, Any] = field(default_factory=dict)
    update_counts: dict[str, int] = field(default_factory=dict)

    def reset(self) -> None:
        for sensor in (self.lidar, self.imu, self.contact, self.rgbd_camera, self.semantic_camera):
            if sensor is not None:
                sensor.reset()

    def update(
        self,
        dt: float,
        *,
        update_lidar: bool = True,
        update_imu: bool = True,
        update_contact: bool = True,
        update_rgbd_camera: bool = False,
        update_semantic_camera: bool = False,
        force_recompute: bool = False,
    ) -> dict[str, Any]:
        """Update only the explicitly scheduled sensors.

        Semantic camera updates must follow an explicit rendered public
        viewpoint dwell.  The generic physics-step path never renders it.
        """
        if not self.enabled:
            self.last_update_report = {"enabled": False}
            return self.last_update_report
        requested = {
            "lidar": bool(update_lidar),
            "imu": bool(update_imu),
            "contact": bool(update_contact),
            "rgbd_camera": bool(update_rgbd_camera),
            "semantic_camera": bool(update_semantic_camera),
        }
        report: dict[str, Any] = {
            "enabled": True,
            "updated": {},
            "requested": requested,
            "force_recompute": bool(force_recompute),
        }
        for name, sensor in (
            ("lidar", self.lidar),
            ("imu", self.imu),
            ("contact", self.contact),
            ("rgbd_camera", self.rgbd_camera),
            ("semantic_camera", self.semantic_camera),
        ):
            if sensor is None or not requested[name]:
                report["updated"][name] = False
                continue
            try:
                sensor.update(dt=float(dt), force_recompute=bool(force_recompute))
                report["updated"][name] = True
                self.update_counts[name] = int(self.update_counts.get(name, 0)) + 1
            except Exception as exc:
                report["updated"][name] = False
                report[f"{name}_update_error"] = repr(exc)
                if self.strict:
                    raise
        self.last_update_report = report
        return report

    def sample(self) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False}
        return {
            "enabled": True,
            "lidar": _sample_lidar(self.lidar),
            "imu": _sample_imu(self.imu),
            "contact": _sample_contact(self.contact),
            "rgbd_camera": _sample_camera(self.rgbd_camera),
            "semantic_camera": _sample_camera(self.semantic_camera),
        }

    def summary(self) -> dict[str, Any]:
        payload = {
            "enabled": bool(self.enabled),
            "strict": bool(self.strict),
            "requires_render": bool(self.requires_render),
            "mount_report": self.mount_report,
            "last_update_report": self.last_update_report,
            "update_counts": {name: int(count) for name, count in sorted(self.update_counts.items())},
            "online_mapping": False,
            "point_cloud_retained": False,
            "semantic_camera_schedule": "explicit_public_viewpoint_dwell_only",
        }
        payload["latest_sample"] = self.sample()
        return payload


def _sample_lidar(sensor: RayCaster | None) -> dict[str, Any]:
    if sensor is None:
        return {"mounted": False}
    try:
        data = sensor.data
        pos = data.pos_w
        hits = data.ray_hits_w
        distances = None
        usable_ranges = None
        if pos is not None and hits is not None:
            distances = torch.linalg.norm(hits - pos.unsqueeze(1), dim=-1)
            usable_ranges = torch.where(
                torch.isfinite(distances),
                torch.clamp(distances, min=0.0, max=float(sensor.cfg.max_distance)),
                torch.full_like(distances, float(sensor.cfg.max_distance)),
            )
        hit_count = int(torch.count_nonzero(torch.isfinite(distances)).detach().cpu()) if distances is not None else 0
        return {
            "mounted": True,
            "sensor_count": int(getattr(sensor, "_view", None).count) if getattr(sensor, "_view", None) else None,
            "num_rays": int(getattr(sensor, "num_rays", 0)),
            "max_distance_m": float(sensor.cfg.max_distance),
            "pos_w_shape": _shape(pos),
            "ray_hits_w_shape": _shape(hits),
            "hit_count": hit_count,
            "raw_hit_distance_stats_m": _finite_stats(distances),
            "range_stats_m": _finite_stats(usable_ranges),
            "range_first_values_m": _safe_tensor(usable_ranges[0] if usable_ranges is not None and usable_ranges.numel() else None),
        }
    except Exception as exc:
        return {"mounted": True, "sample_error": repr(exc)}


def _sample_imu(sensor: Imu | None) -> dict[str, Any]:
    if sensor is None:
        return {"mounted": False}
    try:
        data = sensor.data
        return {
            "mounted": True,
            "pos_w_shape": _shape(data.pos_w),
            "quat_w_shape": _shape(data.quat_w),
            "lin_acc_b_shape": _shape(data.lin_acc_b),
            "ang_vel_b_shape": _shape(data.ang_vel_b),
            "lin_acc_b_first": _safe_tensor(data.lin_acc_b[0] if data.lin_acc_b is not None and data.lin_acc_b.numel() else None),
            "ang_vel_b_first": _safe_tensor(data.ang_vel_b[0] if data.ang_vel_b is not None and data.ang_vel_b.numel() else None),
        }
    except Exception as exc:
        return {"mounted": True, "sample_error": repr(exc)}


def _sample_contact(sensor: ContactSensor | None) -> dict[str, Any]:
    if sensor is None:
        return {"mounted": False}
    try:
        forces = sensor.data.net_forces_w
        force_norm = torch.linalg.norm(forces, dim=-1) if forces is not None else None
        max_force = float(force_norm.max().detach().cpu()) if force_norm is not None and force_norm.numel() else None
        contact_count = (
            int(torch.count_nonzero(force_norm > float(sensor.cfg.force_threshold)).detach().cpu())
            if force_norm is not None and force_norm.numel()
            else 0
        )
        return {
            "mounted": True,
            "net_forces_w_shape": _shape(forces),
            "force_threshold_n": float(sensor.cfg.force_threshold),
            "contact_body_count_above_threshold": int(contact_count),
            "max_net_force_n": max_force,
            "force_norm_stats_n": _finite_stats(force_norm),
        }
    except Exception as exc:
        return {"mounted": True, "sample_error": repr(exc)}


def _sample_camera(sensor: TiledCamera | None) -> dict[str, Any]:
    if sensor is None:
        return {"mounted": False}
    try:
        output = sensor.data.output
        data_types: dict[str, Any] = {}
        for name, value in output.items():
            entry = {"shape": _shape(value)}
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                entry["stats"] = _finite_stats(value)
            data_types[name] = entry
        return {
            "mounted": True,
            "image_shape": list(sensor.data.image_shape) if sensor.data.image_shape is not None else None,
            "data_types": data_types,
        }
    except Exception as exc:
        return {"mounted": True, "sample_error": repr(exc)}


def create_city_rescue_sensor_suite(args: argparse.Namespace) -> MountedCityRescueSensors:
    """Create default-off city rescue sensors for the current live stage."""

    enabled = bool(getattr(args, "enable_city_rescue_sensors", False))
    strict = bool(getattr(args, "sensor_strict", False))
    report: dict[str, Any] = {
        "schema": "md_qd_swarm_city_rescue_sensor_mounts_v1",
        "enabled_requested": enabled,
        "sensor_parent_prim": str(getattr(args, "sensor_parent_prim", DEFAULT_SENSOR_PARENT_PRIM)),
        "sensor_contact_prim": str(getattr(args, "sensor_contact_prim", DEFAULT_SENSOR_CONTACT_PRIM)),
        "sensor_raycast_mesh_prim": str(getattr(args, "sensor_raycast_mesh_prim", DEFAULT_SENSOR_MESH_TARGET)),
        "sensor_raycast_mesh_prims": list(getattr(args, "sensor_raycast_mesh_prims", None) or []),
        "rgbd_camera_requested": bool(getattr(args, "enable_city_rescue_rgbd_camera", False)),
        "semantic_camera_requested": bool(getattr(args, "enable_city_rescue_semantic_camera", False)),
        "mounted": {},
        "errors": {},
        "claim_boundary": [
            "Sensors are mounted and sampled only; this does not yet make the policy obstacle-aware.",
            "The installed IsaacLab exposes single-mesh RayCaster; full city multi-mesh coverage needs a later mesh aggregation/upgrade step.",
            "Formal E8 runs must use the public mission manifest; hidden target coordinates are evaluator-only.",
            "RayCaster/Camera readings are not yet consumed by the QD executor in this branch.",
        ],
    }
    suite = MountedCityRescueSensors(
        enabled=enabled,
        strict=strict,
        # A semantic camera may be mounted without authorizing perpetual
        # rendering.  Callers must explicitly request its rendered dwell
        # frames after a public ViewPose reaches its bound position and yaw.
        requires_render=(
            bool(getattr(args, "enable_city_rescue_rgbd_camera", False))
            or (
                bool(getattr(args, "enable_city_rescue_semantic_camera", False))
                and not bool(getattr(args, "require_camera_viewpoint_route", False))
            )
        ),
        mount_report=report,
    )
    if not enabled:
        report["mounted"] = {"lidar": False, "imu": False, "contact": False, "rgbd_camera": False, "semantic_camera": False}
        return suite

    errors: list[Exception] = []
    suite.lidar = _try_mount(
        "lidar",
        lambda: _make_lidar(args),
        report=report,
        errors=errors,
    )
    suite.imu = _try_mount(
        "imu",
        lambda: Imu(
            ImuCfg(
                prim_path=str(getattr(args, "sensor_parent_prim", DEFAULT_SENSOR_PARENT_PRIM)),
                debug_vis=bool(getattr(args, "sensor_debug_vis", False)),
            )
        ),
        report=report,
        errors=errors,
    )
    suite.contact = _try_mount(
        "contact",
        lambda: ContactSensor(
            ContactSensorCfg(
                prim_path=str(getattr(args, "sensor_contact_prim", DEFAULT_SENSOR_CONTACT_PRIM)),
                track_pose=False,
                track_air_time=True,
                force_threshold=0.01,
                history_length=1,
                debug_vis=bool(getattr(args, "sensor_debug_vis", False)),
            )
        ),
        report=report,
        errors=errors,
    )
    if bool(getattr(args, "enable_city_rescue_rgbd_camera", False)):
        suite.rgbd_camera = _try_mount(
            "rgbd_camera",
            lambda: _make_rgbd_camera(args),
            report=report,
            errors=errors,
        )
    else:
        report["mounted"]["rgbd_camera"] = False
        report["rgbd_camera_disabled_reason"] = "default_off_expensive_rtx_sensor"

    if bool(getattr(args, "enable_city_rescue_semantic_camera", False)):
        suite.semantic_camera = _try_mount(
            "semantic_camera",
            lambda: _make_semantic_camera(args),
            report=report,
            errors=errors,
        )
    else:
        report["mounted"]["semantic_camera"] = False
        report["semantic_camera_disabled_reason"] = "camera_semantic_discovery_v2_not_requested"

    report["all_requested_mounted"] = bool(
        suite.lidar is not None
        and suite.imu is not None
        and suite.contact is not None
        and (not bool(getattr(args, "enable_city_rescue_rgbd_camera", False)) or suite.rgbd_camera is not None)
        and (not bool(getattr(args, "enable_city_rescue_semantic_camera", False)) or suite.semantic_camera is not None)
    )
    if strict and errors:
        raise RuntimeError(f"City rescue sensor mount failed: {report['errors']}")
    return suite


def _try_mount(name: str, factory, *, report: dict[str, Any], errors: list[Exception]):
    try:
        sensor = factory()
        report["mounted"][name] = True
        return sensor
    except Exception as exc:
        report["mounted"][name] = False
        report["errors"][name] = {"error": repr(exc), "traceback": traceback.format_exc()}
        errors.append(exc)
        return None


def _make_lidar(args: argparse.Namespace) -> RayCaster:
    channels = max(1, int(getattr(args, "sensor_lidar_channels", 16)))
    horizontal_res = max(0.1, float(getattr(args, "sensor_lidar_horizontal_res_deg", 10.0)))
    horizontal_fov = max(1.0, min(360.0, float(getattr(args, "sensor_lidar_horizontal_fov_deg", 360.0))))
    half = horizontal_fov / 2.0
    vertical_min = float(getattr(args, "sensor_lidar_vertical_fov_min_deg", -20.0))
    vertical_max = float(getattr(args, "sensor_lidar_vertical_fov_max_deg", 20.0))
    if not math.isfinite(vertical_min) or not math.isfinite(vertical_max) or vertical_min >= vertical_max:
        vertical_min, vertical_max = -20.0, 20.0
    mesh_prim_paths = [
        str(path)
        for path in (getattr(args, "sensor_raycast_mesh_prims", None) or [])
        if str(path).strip()
    ]
    if not mesh_prim_paths:
        mesh_prim_paths = [str(getattr(args, "sensor_raycast_mesh_prim", DEFAULT_SENSOR_MESH_TARGET))]
    cfg = RayCasterCfg(
        prim_path=str(getattr(args, "sensor_parent_prim", DEFAULT_SENSOR_PARENT_PRIM)),
        mesh_prim_paths=mesh_prim_paths,
        pattern_cfg=patterns.LidarPatternCfg(
            channels=channels,
            vertical_fov_range=(vertical_min, vertical_max),
            horizontal_fov_range=(-half, half),
            horizontal_res=horizontal_res,
        ),
        ray_alignment="base",
        max_distance=max(1.0, float(getattr(args, "sensor_lidar_max_distance_m", 35.0))),
        debug_vis=bool(getattr(args, "sensor_debug_vis", False)),
    )
    return RayCaster(cfg=cfg)


def _make_rgbd_camera(args: argparse.Namespace) -> TiledCamera:
    width = max(16, int(getattr(args, "sensor_camera_width", 160)))
    height = max(16, int(getattr(args, "sensor_camera_height", 120)))
    max_distance = max(1.0, float(getattr(args, "sensor_camera_max_distance_m", 45.0)))
    cfg = TiledCameraCfg(
        prim_path=str(getattr(args, "sensor_parent_prim", DEFAULT_SENSOR_PARENT_PRIM)) + "/rgbd_camera",
        offset=TiledCameraCfg.OffsetCfg(pos=(0.12, 0.0, 0.04), rot=(1.0, 0.0, 0.0, 0.0), convention="world"),
        spawn=sim_utils.PinholeCameraCfg(clipping_range=(0.05, max_distance)),
        width=width,
        height=height,
        data_types=["rgb", "distance_to_camera"],
        depth_clipping_behavior="max",
        debug_vis=bool(getattr(args, "sensor_debug_vis", False)),
    )
    return TiledCamera(cfg)


def _make_semantic_camera(args: argparse.Namespace) -> TiledCamera:
    """Attach the actual forward camera consumed by the v2 evaluator only.

    ``semantic_segmentation`` is deliberately non-colourized so the evaluator
    can count class-id pixels.  ``distance_to_image_plane`` is compared with
    the projection depth derived from this same camera's real intrinsics and
    pose.  Neither image nor depth reaches the route planner before a valid
    post-detection measurement is emitted.
    """

    width = max(16, int(getattr(args, "semantic_camera_width", 160)))
    height = max(16, int(getattr(args, "semantic_camera_height", 120)))
    max_depth = max(0.5, float(getattr(args, "semantic_camera_max_depth_m", 8.0)))
    cfg = TiledCameraCfg(
        prim_path=str(getattr(args, "sensor_parent_prim", DEFAULT_SENSOR_PARENT_PRIM)) + "/semantic_camera",
        offset=TiledCameraCfg.OffsetCfg(pos=(0.12, 0.0, 0.04), rot=(1.0, 0.0, 0.0, 0.0), convention="world"),
        spawn=sim_utils.PinholeCameraCfg(clipping_range=(0.05, max_depth)),
        width=width,
        height=height,
        data_types=["semantic_segmentation", "distance_to_image_plane"],
        colorize_semantic_segmentation=False,
        depth_clipping_behavior="max",
        debug_vis=bool(getattr(args, "sensor_debug_vis", False)),
    )
    return TiledCamera(cfg)


def spawn_evaluator_semantic_target_markers(
    *,
    target_xyz_w: list[tuple[float, float, float]],
    radius_m: float,
) -> dict[str, Any]:
    """Spawn non-colliding visual semantic targets after SimulationApp starts.

    This is intentionally evaluator-only: callers pass hidden target positions
    after policy construction, the resulting prims are excluded from route and
    LiDAR obstacle geometry, and only semantic-camera measurements can cross
    the evaluator/policy boundary.
    """

    radius_m = max(0.05, float(radius_m))
    marker_cfg = sim_utils.SphereCfg(
        radius=radius_m,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.92, 0.16, 0.08), emissive_color=(0.35, 0.03, 0.01)),
    )
    # IsaacLab's shape spawner still emits the legacy SemanticsAPI for its
    # semantic_tags field.  Isaac Sim 5.1's live TiledCamera emitted that
    # geometry as UNLABELLED in both direct and spawner-owned variants.  Use
    # Isaac Sim's current LabelsAPI helper--the same path its camera tests use.
    from isaacsim.core.utils.semantics import add_labels
    import isaacsim.core.utils.stage as stage_utils

    paths: list[str] = []
    for target_index, xyz in enumerate(target_xyz_w):
        path = f"/World/Mission/EvaluatorSemanticTargets/target_{target_index:02d}"
        prim = marker_cfg.func(path, marker_cfg, translation=tuple(float(value) for value in xyz))
        add_labels(prim, labels=["rescue_target"], instance_name="class")
        paths.append(path)
    # The official Isaac Sim camera tests flush stage updates after applying
    # LabelsAPI annotations and before camera reset.  Do the same here so a
    # TiledCamera render product cannot snapshot an unlabelled prim list.
    stage_utils.update_stage()
    stage_utils.update_stage()
    return {
        "schema": "md_qd_swarm_t32_evaluator_semantic_target_marker_v1",
        "target_count": len(paths),
        "radius_m": radius_m,
        "semantic_class": "rescue_target",
        "semantic_label_api": "isaacsim.core.utils.semantics.add_labels.LabelsAPI.class",
        "non_colliding": True,
        "policy_target_coordinates_available": False,
        "marker_paths": paths,
    }
