"""Isaac camera adapter for the target-free public local-belief ABI."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Any

from .runtime.local_belief import PublicDepthRay, PublicDepthRayBatch

CF2X_DYNAMIC_DEPTH_EXCLUSION_RADIUS_M = 0.20


def _tensor_sha256(value: Any) -> str:
    tensor = value.detach().contiguous().cpu()
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def _ray_batch_from_world_points(
    *,
    agent_index: int,
    timestamp_ns: int,
    origin_w_m: Sequence[float],
    frame_sha256: str,
    depth_values_m: Sequence[float],
    world_points_w_m: Sequence[Sequence[float]],
    far_clip_m: float,
    dynamic_exclusion_centres_w_m: Sequence[Sequence[float]] = (),
    dynamic_exclusion_radius_m: float = CF2X_DYNAMIC_DEPTH_EXCLUSION_RADIUS_M,
) -> PublicDepthRayBatch:
    """Bind sampled depth values to their unprojected world endpoints."""

    if len(depth_values_m) != len(world_points_w_m) or not depth_values_m:
        raise ValueError("sampled depth values and world points must align")
    far_clip = float(far_clip_m)
    if not math.isfinite(far_clip) or far_clip <= 0.0:
        raise ValueError("far clip must be finite and positive")
    origin = tuple(float(value) for value in origin_w_m)
    if len(origin) != 3 or any(not math.isfinite(value) for value in origin):
        raise ValueError("native camera origin must contain three finite values")
    dynamic_centres = tuple(
        tuple(float(value) for value in centre)
        for centre in dynamic_exclusion_centres_w_m
    )
    if any(
        len(centre) != 3 or any(not math.isfinite(value) for value in centre)
        for centre in dynamic_centres
    ):
        raise ValueError("dynamic depth exclusions require finite 3-D centres")
    exclusion_radius = float(dynamic_exclusion_radius_m)
    if not math.isfinite(exclusion_radius) or exclusion_radius <= 0.0:
        raise ValueError("dynamic depth exclusion radius must be finite and positive")
    rays: list[PublicDepthRay] = []
    for depth_value, endpoint_values in zip(
        depth_values_m, world_points_w_m, strict=True
    ):
        depth = float(depth_value)
        endpoint = tuple(float(value) for value in endpoint_values)
        if (
            not math.isfinite(depth)
            or depth <= 0.0
            or len(endpoint) != 3
            or any(not math.isfinite(value) for value in endpoint)
        ):
            continue
        delta = tuple(
            value - start for value, start in zip(endpoint, origin, strict=True)
        )
        distance = math.sqrt(sum(value * value for value in delta))
        if distance <= 1.0e-6:
            continue
        direction = tuple(value / distance for value in delta)
        hit = depth < far_clip - 1.0e-3
        dynamic_hit = hit and any(
            math.dist(endpoint, centre) <= exclusion_radius
            for centre in dynamic_centres
        )
        rays.append(
            PublicDepthRay(
                direction_w=direction,  # type: ignore[arg-type]
                distance_m=distance,
                hit=hit and not dynamic_hit,
            )
        )
    if not rays:
        raise ValueError("native depth frame produced no finite public rays")
    return PublicDepthRayBatch(
        agent_index=agent_index,
        timestamp_ns=timestamp_ns,
        origin_w_m=origin,  # type: ignore[arg-type]
        frame_sha256=frame_sha256,
        rays=tuple(rays),
    )


def public_depth_batches_from_camera(
    camera: Any,
    *,
    timestamp_ns: int,
    far_clip_m: float,
    pixel_stride: int = 8,
    dynamic_exclusion_centres_w_m: Sequence[Sequence[float]] = (),
    dynamic_exclusion_radius_m: float = CF2X_DYNAMIC_DEPTH_EXCLUSION_RADIUS_M,
) -> tuple[PublicDepthRayBatch, ...]:
    """Unproject a bounded, deterministic pixel grid using IsaacLab utilities."""

    if (
        not isinstance(pixel_stride, int)
        or isinstance(pixel_stride, bool)
        or pixel_stride < 1
    ):
        raise ValueError("depth pixel stride must be a positive integer")
    from isaaclab.sensors.camera.utils import create_pointcloud_from_depth

    depth = camera.data.output["distance_to_image_plane"]
    intrinsics = camera.data.intrinsic_matrices
    positions = camera.data.pos_w
    orientations = camera.data.quat_w_world
    if depth.ndim != 4 or depth.shape[-1] != 1:
        raise ValueError("native depth tensor does not match the admitted camera ABI")
    fleet_size, height, width, _channels = depth.shape
    if any(
        int(value.shape[0]) != int(fleet_size)
        for value in (intrinsics, positions, orientations)
    ):
        raise ValueError("native camera pose/intrinsic batches disagree")
    sample_indices = tuple(
        int(u * height + v)
        for u in range(pixel_stride // 2, int(width), pixel_stride)
        for v in range(pixel_stride // 2, int(height), pixel_stride)
    )
    if not sample_indices:
        raise ValueError("depth pixel stride samples no image pixels")
    batches: list[PublicDepthRayBatch] = []
    for agent_index in range(int(fleet_size)):
        depth_image = depth[agent_index, ..., 0]
        points = create_pointcloud_from_depth(
            intrinsics[agent_index],
            depth_image,
            keep_invalid=True,
            position=positions[agent_index],
            orientation=orientations[agent_index],
            device=depth.device,
        )
        flattened_depth = depth_image.transpose(0, 1).reshape(-1)
        sampled_depth = flattened_depth[list(sample_indices)].detach().cpu().tolist()
        sampled_points = points[list(sample_indices)].detach().cpu().tolist()
        batches.append(
            _ray_batch_from_world_points(
                agent_index=agent_index,
                timestamp_ns=timestamp_ns,
                origin_w_m=positions[agent_index].detach().cpu().tolist(),
                frame_sha256=_tensor_sha256(depth_image),
                depth_values_m=sampled_depth,
                world_points_w_m=sampled_points,
                far_clip_m=far_clip_m,
                dynamic_exclusion_centres_w_m=dynamic_exclusion_centres_w_m,
                dynamic_exclusion_radius_m=dynamic_exclusion_radius_m,
            )
        )
    return tuple(batches)
