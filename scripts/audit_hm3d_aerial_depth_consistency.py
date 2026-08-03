"""Measure aerial depth visibility against the matching HM3D PhysX collider.

The visual and collision USDs must have been converted from the same source GLB.
This is a runtime sensor audit, not a flight-policy rollout: it samples legal ESDF
camera positions, renders a real IsaacLab pinhole depth stream, and compares a
subsample of rendered rays with PhysX scene queries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--source-glb", type=Path, required=True)
    parser.add_argument("--visual-usd", type=Path, required=True)
    parser.add_argument("--collision-usd", type=Path, required=True)
    parser.add_argument("--collision-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution-m", type=float, default=0.25)
    parser.add_argument("--vehicle-clearance-m", type=float, default=0.30)
    parser.add_argument("--camera-width", type=int, default=160)
    parser.add_argument("--camera-height", type=int, default=120)
    parser.add_argument("--far-clip-m", type=float, default=20.0)
    parser.add_argument("--pixel-stride", type=int, default=8)
    parser.add_argument("--view-count", type=int, default=6)
    parser.add_argument("--seed", type=int, default=9137)
    parser.add_argument(
        "--reuse-camera-positions-from",
        type=Path,
        help=(
            "Prior flight-space/depth evidence from the identical scene and collider. "
            "When supplied, reuse its audited legal camera positions instead of "
            "rebuilding the ESDF."
        ),
    )
    parser.add_argument(
        "--collision-derivative-manifest",
        type=Path,
        help=(
            "Required only when reused positions were admitted on the source collision USD and "
            "the current collider is a no-transform, no-vertex-change derivative."
        ),
    )
    parser.add_argument("--max-distance-residual-m", type=float, default=0.25)
    parser.add_argument(
        "--max-pixel-center-outlier-fraction",
        type=float,
        default=0.01,
        help=(
            "Maximum fraction of rendered-hit/PhysX-hit rays whose pixel-center distance "
            "residual exceeds --max-distance-residual-m.  The report always retains the "
            "maximum residual; this threshold prevents a small mean from hiding systematic "
            "raster-to-ray disagreement."
        ),
    )
    parser.add_argument(
        "--diagnostic-samples-per-view",
        type=int,
        default=12,
        help=(
            "Retain the largest residual rays per view with their actual camera pose. "
            "Set to zero only for a compact non-diagnostic rerun."
        ),
    )
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


def _validate_runtime_args(args: argparse.Namespace) -> None:
    """Reject a camera audit before Isaac launches without camera rendering."""

    if not bool(getattr(args, "enable_cameras", False)):
        raise ValueError(
            "aerial depth consistency audit requires --enable_cameras; "
            "a headless Isaac application otherwise rejects TiledCamera at reset"
        )


def _load_triangle_mesh(usd_path: Path) -> Any:
    import trimesh
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"could not open collision USD: {usd_path}")
    xform_cache = UsdGeom.XformCache()
    vertices: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    vertex_offset = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points):
            raise ValueError(f"mesh has no valid points: {prim.GetPath()}")
        if not len(counts) or not np.all(counts == 3):
            raise ValueError(f"collision mesh must be triangulated: {prim.GetPath()}")
        if len(indices) != int(counts.sum()):
            raise ValueError(f"mesh indices are malformed: {prim.GetPath()}")
        matrix = np.asarray(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        world = (np.concatenate((points, np.ones((len(points), 1))), axis=1) @ matrix)[:, :3]
        vertices.append(world)
        faces.append(indices.reshape((-1, 3)) + vertex_offset)
        vertex_offset += len(points)
    if not vertices:
        raise ValueError(f"collision USD has no meshes: {usd_path}")
    return trimesh.Trimesh(
        vertices=np.concatenate(vertices, axis=0),
        faces=np.concatenate(faces, axis=0),
        process=False,
    )


def _validate_conversion(
    manifest_path: Path,
    scene_id: str,
    source: Path,
    collision: Path,
    collision_derivative_manifest: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("scene_id") != scene_id:
        raise ValueError("collision manifest scene mismatch")
    if Path(payload.get("source_glb", "")).resolve() != source:
        raise ValueError("collision manifest source path mismatch")
    if payload.get("source_glb_sha256") != _sha256(source):
        raise ValueError("source GLB hash changed after conversion")
    original_collision = Path(payload.get("output_usd", "")).resolve()
    original_collision_sha256 = payload.get("output_usd_sha256")
    if original_collision == collision:
        if original_collision_sha256 != _sha256(collision):
            raise ValueError("collision USD hash changed after conversion")
        return payload, None
    if collision_derivative_manifest is None:
        raise ValueError("collision manifest collider path mismatch")
    derivative = json.loads(collision_derivative_manifest.read_text(encoding="utf-8"))
    if not isinstance(derivative, dict):
        raise ValueError("collision derivative manifest must be a JSON object")
    if Path(derivative.get("source_collision_usd", "")).resolve() != original_collision:
        raise ValueError("collision derivative source collider path mismatch")
    if derivative.get("source_collision_usd_sha256") != original_collision_sha256:
        raise ValueError("collision derivative source collider hash mismatch")
    if Path(derivative.get("output_usd", "")).resolve() != collision:
        raise ValueError("collision derivative output collider path mismatch")
    if derivative.get("output_usd_sha256") != _sha256(collision):
        raise ValueError("collision derivative output collider hash mismatch")
    if derivative.get("source_glb_sha256") != _sha256(source):
        raise ValueError("collision derivative source GLB hash mismatch")
    operation = derivative.get("derivative")
    if not isinstance(operation, dict):
        raise ValueError("collision derivative lacks operation provenance")
    if operation.get("changes_vertex_positions") is not False:
        raise ValueError("collision derivative changes vertex positions")
    if operation.get("changes_world_transform") is not False:
        raise ValueError("collision derivative changes world transform")
    return payload, {
        "manifest": str(collision_derivative_manifest.resolve()),
        "manifest_sha256": _sha256(collision_derivative_manifest),
        "operation": operation.get("operation"),
    }


def _quat_multiply(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return (
        lw * rw - lx * rx - ly * ry - lz * rz,
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
    )


def _look_at_plus_x(eye: np.ndarray, target: np.ndarray) -> tuple[float, float, float, float]:
    delta = target - eye
    horizontal = math.hypot(float(delta[0]), float(delta[1]))
    if horizontal <= 1.0e-6:
        raise ValueError("camera target is vertically coincident with camera")
    yaw = math.atan2(float(delta[1]), float(delta[0]))
    pitch_down = math.atan2(-float(delta[2]), horizontal)
    q_yaw = (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))
    q_pitch = (math.cos(pitch_down / 2.0), 0.0, math.sin(pitch_down / 2.0), 0.0)
    result = _quat_multiply(q_yaw, q_pitch)
    norm = math.sqrt(sum(value * value for value in result))
    return tuple(value / norm for value in result)  # type: ignore[return-value]


def _sample_pixels(width: int, height: int, stride: int) -> tuple[tuple[int, int], ...]:
    if width < 1 or height < 1 or stride < 1:
        raise ValueError("camera width, height, and pixel stride must be positive")
    return tuple(
        (u, v)
        for v in range(stride // 2, height, stride)
        for u in range(stride // 2, width, stride)
    )


def _pointcloud_index(*, u: int, v: int, width: int, height: int) -> int:
    """Map a depth pixel to IsaacLab's documented u-major unprojection order."""

    if not (0 <= u < width and 0 <= v < height):
        raise ValueError("pixel lies outside the depth image")
    return u * height + v


def _distance_consistency_summary(
    residuals: list[float], *, max_distance_residual_m: float
) -> dict[str, float | int | None]:
    """Summarize measured ray-distance residuals without hiding outliers."""

    if not math.isfinite(max_distance_residual_m) or max_distance_residual_m <= 0.0:
        raise ValueError("max distance residual must be positive and finite")
    if not residuals:
        return {
            "distance_residual_inlier_count": 0,
            "distance_residual_inlier_fraction": 0.0,
            "distance_residual_outlier_count": 0,
            "distance_residual_outlier_fraction": 0.0,
            "distance_residual_max_m": None,
            "distance_residual_mean_m": None,
        }
    inliers = sum(residual <= max_distance_residual_m for residual in residuals)
    outliers = len(residuals) - inliers
    return {
        "distance_residual_inlier_count": inliers,
        "distance_residual_inlier_fraction": inliers / len(residuals),
        "distance_residual_outlier_count": outliers,
        "distance_residual_outlier_fraction": outliers / len(residuals),
        "distance_residual_max_m": max(residuals),
        "distance_residual_mean_m": sum(residuals) / len(residuals),
    }


def _array_sha256(array: np.ndarray) -> str:
    """Hash a dense numerical array with its shape and dtype contract."""

    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _surface_geometry_fingerprint(mesh: Any) -> dict[str, Any]:
    """Describe a mesh surface while treating indexing, winding and duplicates as equivalent.

    The collision derivative duplicates each triangle with reverse winding.  The
    visual/collision audit must therefore compare a canonical set of
    world-space triangles.  USD prim composition is also permitted to reorder
    vertices, so face *indices* are not an admissible geometry identity.
    """

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
        raise ValueError("mesh vertices must have shape (N, 3)")
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError("mesh faces must have shape (M, 3)")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("mesh faces index outside vertices")
    if not np.isfinite(vertices).all():
        raise ValueError("mesh vertices must be finite")

    # Canonicalize the surface in coordinates, not vertex indices.  The
    # lexicographic order makes winding and USD vertex reindexing irrelevant.
    triangle_vertices = vertices[faces]
    vertex_order = np.lexsort(
        (
            triangle_vertices[:, :, 2],
            triangle_vertices[:, :, 1],
            triangle_vertices[:, :, 0],
        ),
        axis=1,
    )
    canonical_triangles = np.take_along_axis(
        triangle_vertices, vertex_order[:, :, None], axis=1
    ).reshape(len(faces), 9)
    triangle_order = np.lexsort(
        tuple(canonical_triangles[:, column] for column in range(8, -1, -1))
    )
    canonical_triangles = np.ascontiguousarray(canonical_triangles[triangle_order])
    unique_mask = np.empty(len(canonical_triangles), dtype=bool)
    unique_mask[0] = True
    unique_mask[1:] = np.any(
        canonical_triangles[1:] != canonical_triangles[:-1], axis=1
    )
    unique_triangles = np.ascontiguousarray(canonical_triangles[unique_mask])
    return {
        "vertex_count": int(len(vertices)),
        "triangle_count": int(len(faces)),
        "canonical_triangle_count": int(len(unique_triangles)),
        "canonical_triangles_sha256": _array_sha256(unique_triangles),
        "bounds_min_m": [float(value) for value in vertices.min(axis=0)],
        "bounds_max_m": [float(value) for value in vertices.max(axis=0)],
    }


def _surface_geometries_equivalent(
    visual: dict[str, Any], collision: dict[str, Any]
) -> bool:
    """Return true only when world-space surface triangle sets agree."""

    keys = (
        "canonical_triangle_count",
        "canonical_triangles_sha256",
    )
    return all(visual.get(key) == collision.get(key) for key in keys)


def _retain_largest_residuals(
    rows: list[dict[str, Any]], *, sample_count: int
) -> list[dict[str, Any]]:
    """Keep bounded, deterministic ray diagnostics without hiding the worst mismatch."""

    if sample_count < 0:
        raise ValueError("diagnostic sample count must not be negative")
    return sorted(
        rows,
        key=lambda row: (
            -float(row.get("distance_residual_m") or -1.0),
            int(row["v"]),
            int(row["u"]),
        ),
    )[:sample_count]


def _load_reused_positions(
    path: Path,
    *,
    scene_id: str,
    source_sha256: str,
    collision_sha256: str,
    resolution_m: float,
    vehicle_clearance_m: float,
    view_count: int,
    collision_derivative_manifest: Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Reuse only positions whose parent evidence proves identical geometry settings."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("reused-position evidence must be a JSON object")
    if payload.get("scene_id") != scene_id:
        raise ValueError("reused-position scene mismatch")
    if payload.get("source_glb_sha256") != source_sha256:
        raise ValueError("reused-position source GLB hash mismatch")
    prior_collision_sha256 = payload.get("collision_usd_sha256")
    derivative_provenance: dict[str, Any] | None = None
    if prior_collision_sha256 != collision_sha256:
        if collision_derivative_manifest is None:
            raise ValueError("reused-position collision USD hash mismatch")
        derivative = json.loads(collision_derivative_manifest.read_text(encoding="utf-8"))
        if not isinstance(derivative, dict):
            raise ValueError("collision derivative manifest must be a JSON object")
        if derivative.get("source_glb_sha256") != source_sha256:
            raise ValueError("collision derivative source GLB hash mismatch")
        if derivative.get("output_usd_sha256") != collision_sha256:
            raise ValueError("collision derivative output USD hash mismatch")
        if derivative.get("source_collision_usd_sha256") != prior_collision_sha256:
            raise ValueError("collision derivative source USD does not match reused positions")
        operation = derivative.get("derivative")
        if (
            not isinstance(operation, dict)
            or operation.get("changes_vertex_positions") is not False
        ):
            raise ValueError("collision derivative changes vertex positions")
        if operation.get("changes_world_transform") is not False:
            raise ValueError("collision derivative changes world transform")
        derivative_provenance = {
            "manifest": str(collision_derivative_manifest.resolve()),
            "manifest_sha256": _sha256(collision_derivative_manifest),
            "operation": operation.get("operation"),
        }
    flight_space = payload.get("flight_space")
    if not isinstance(flight_space, dict):
        raise ValueError("reused-position evidence lacks flight-space report")
    if float(flight_space.get("resolution_m", -1.0)) != float(resolution_m):
        raise ValueError("reused-position ESDF resolution mismatch")
    if float(flight_space.get("vehicle_clearance_m", -1.0)) != float(vehicle_clearance_m):
        raise ValueError("reused-position vehicle-clearance mismatch")
    views = payload.get("views")
    if not isinstance(views, list) or len(views) != view_count:
        raise ValueError("reused-position view count mismatch")
    positions = np.asarray(
        [row.get("camera_position_w_m") for row in views],
        dtype=np.float64,
    )
    if positions.shape != (view_count, 3) or not np.all(np.isfinite(positions)):
        raise ValueError("reused-position evidence has invalid camera positions")
    source_report = {
        "reused": True,
        "source_evidence": str(path.resolve()),
        "source_evidence_sha256": _sha256(path),
        "flight_space_manifest_hash": flight_space.get("flight_space_manifest_hash"),
    }
    if derivative_provenance is not None:
        source_report["collision_derivative_provenance"] = derivative_provenance
    return positions, source_report


def main(args: argparse.Namespace, simulation_app: Any) -> int:
    _validate_runtime_args(args)
    sys.path.insert(0, str(ROOT / "src"))
    from aerocity_method.adapters.hm3d_runtime import (
        build_enclosed_esdf,
        select_spread_points,
    )

    source = args.source_glb.expanduser().resolve()
    visual = args.visual_usd.expanduser().resolve()
    collision = args.collision_usd.expanduser().resolve()
    manifest_path = args.collision_manifest.expanduser().resolve()
    for path in (source, visual, collision, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.camera_width < 16 or args.camera_height < 16 or args.view_count < 1:
        raise ValueError("camera dimensions and view count must be positive")
    if args.far_clip_m <= 1.0 or args.pixel_stride < 1:
        raise ValueError("far clip and pixel stride are invalid")
    if not math.isfinite(args.max_distance_residual_m) or args.max_distance_residual_m <= 0.0:
        raise ValueError("max distance residual must be positive and finite")
    if not 0.0 <= args.max_pixel_center_outlier_fraction <= 1.0:
        raise ValueError("max pixel-center outlier fraction must be in [0, 1]")
    if args.diagnostic_samples_per_view < 0:
        raise ValueError("diagnostic sample count must not be negative")
    if not str(args.device).startswith("cuda"):
        raise ValueError("aerial RTX-depth audit requires an Isaac Sim CUDA device")
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite aerial-depth audit evidence: {output}")
    derivative_manifest = None
    if args.collision_derivative_manifest is not None:
        derivative_manifest = args.collision_derivative_manifest.expanduser().resolve()
        if not derivative_manifest.is_file():
            raise FileNotFoundError(derivative_manifest)
    conversion, collision_derivative = _validate_conversion(
        manifest_path,
        args.scene_id,
        source,
        collision,
        collision_derivative_manifest=derivative_manifest,
    )
    mesh = _load_triangle_mesh(collision)
    visual_mesh = _load_triangle_mesh(visual)
    visual_geometry = _surface_geometry_fingerprint(visual_mesh)
    collision_geometry = _surface_geometry_fingerprint(mesh)
    surface_geometry_equivalent = _surface_geometries_equivalent(
        visual_geometry, collision_geometry
    )
    if args.reuse_camera_positions_from is None:
        arrays, flight_space = build_enclosed_esdf(
            mesh,
            resolution_m=args.resolution_m,
            vehicle_clearance_m=args.vehicle_clearance_m,
        )
        positions = select_spread_points(
            arrays,
            count=args.view_count,
            minimum_clearance_m=args.vehicle_clearance_m,
            seed=args.seed,
            largest_component_only=True,
        )
        position_source = {
            "reused": False,
            "selection": "select_spread_points(largest_component_only=true)",
            "seed": args.seed,
            "flight_space_manifest_hash": flight_space["flight_space_manifest_hash"],
        }
    else:
        reused_path = args.reuse_camera_positions_from.expanduser().resolve()
        if not reused_path.is_file():
            raise FileNotFoundError(reused_path)
        positions, position_source = _load_reused_positions(
            reused_path,
            scene_id=args.scene_id,
            source_sha256=_sha256(source),
            collision_sha256=_sha256(collision),
            resolution_m=args.resolution_m,
            vehicle_clearance_m=args.vehicle_clearance_m,
            view_count=args.view_count,
            collision_derivative_manifest=derivative_manifest,
        )
        prior_payload = json.loads(reused_path.read_text(encoding="utf-8"))
        flight_space = prior_payload["flight_space"]
    mesh_bounds = np.asarray(mesh.bounds, dtype=np.float64)
    target = mesh_bounds.mean(axis=0)
    sample_pixels = _sample_pixels(args.camera_width, args.camera_height, args.pixel_stride)

    # Isaac/RTX imports are deferred until after SimulationApp construction.
    import isaaclab.sim as sim_utils
    import omni.physx
    import omni.usd
    import torch
    from isaaclab.sensors import TiledCamera, TiledCameraCfg
    from isaaclab.sensors.camera.utils import create_pointcloud_from_depth
    from isaaclab.sim import SimulationCfg, SimulationContext
    from pxr import UsdGeom, UsdLux

    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    if stage is None:
        raise RuntimeError("Isaac Sim did not create a USD stage")
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    visual_root = UsdGeom.Xform.Define(stage, "/World/HM3DVisual")
    visual_root.GetPrim().GetReferences().AddReference(str(visual))
    collision_root = UsdGeom.Xform.Define(stage, "/World/HM3DCollision")
    collision_root.GetPrim().GetReferences().AddReference(str(collision))
    UsdGeom.Imageable(collision_root).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(500.0)
    dome.CreateColorAttr((1.0, 1.0, 1.0))
    for _ in range(12):
        simulation_app.update()

    sim = SimulationContext(
        SimulationCfg(
            dt=1.0 / 60.0,
            device=args.device,
            enable_scene_query_support=True,
        )
    )
    camera_cfg = TiledCameraCfg(
        prim_path="/World/HM3DDepthCamera",
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
            convention="world",
        ),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            horizontal_aperture=20.955,
            vertical_aperture=15.71625,
            clipping_range=(0.1, args.far_clip_m),
        ),
        width=args.camera_width,
        height=args.camera_height,
        data_types=["distance_to_image_plane"],
        depth_clipping_behavior="max",
        update_latest_camera_pose=True,
    )
    # Sensor internals (including ``device``) are populated only after reset.
    camera = TiledCamera(camera_cfg)
    sim.reset()
    camera.reset()
    interface = omni.physx.get_physx_scene_query_interface()
    torch_positions = torch.tensor(positions, dtype=torch.float32, device=camera.device)
    target_tensor = torch.tensor(target[None], dtype=torch.float32, device=camera.device)

    rows: list[dict[str, Any]] = []
    invalid_depth = 0
    total_pixels = 0
    comparable = 0
    matching = 0
    residuals: list[float] = []
    for index in range(args.view_count):
        pose = torch_positions[index : index + 1]
        # Let IsaacLab derive the OpenGL camera pose from the eye and target.
        # The previous hand-written world-frame quaternion reproduced the
        # requested camera position but could disagree with the renderer's
        # camera convention at oblique aerial views.  The public audit needs
        # the renderer ray and the PhysX ray to be the same ray.
        camera.set_world_poses_from_view(eyes=pose, targets=target_tensor)
        for _ in range(3):
            sim.render()
            camera.update(sim.cfg.dt)
        depth = camera.data.output["distance_to_image_plane"][0, ..., 0].detach().cpu().numpy()
        finite = np.isfinite(depth) & (depth > 0.0)
        invalid_count = int((~finite).sum())
        invalid_depth += invalid_count
        total_pixels += int(depth.size)
        rendered_hits = 0
        physx_hits = 0
        row_matching = 0
        row_residuals: list[float] = []
        origin = tuple(float(value) for value in camera.data.pos_w[0].detach().cpu().tolist())
        actual_quat_world = [
            float(value) for value in camera.data.quat_w_world[0].detach().cpu().tolist()
        ]
        actual_quat_ros = [
            float(value) for value in camera.data.quat_w_ros[0].detach().cpu().tolist()
        ]
        actual_quat_opengl = [
            float(value) for value in camera.data.quat_w_opengl[0].detach().cpu().tolist()
        ]
        ray_diagnostics: list[dict[str, Any]] = []
        pointcloud = create_pointcloud_from_depth(
            camera.data.intrinsic_matrices[0],
            camera.data.output["distance_to_image_plane"][0, ..., 0],
            keep_invalid=True,
            position=camera.data.pos_w[0],
            orientation=camera.data.quat_w_ros[0],
            device=camera.device,
        )
        for u, v in sample_pixels:
            rendered_distance = float(depth[v, u])
            render_hit = math.isfinite(rendered_distance) and (
                rendered_distance < args.far_clip_m - 1.0e-3
            )
            if render_hit:
                rendered_hits += 1
            endpoint = pointcloud[
                _pointcloud_index(
                    u=u,
                    v=v,
                    width=args.camera_width,
                    height=args.camera_height,
                )
            ].detach().cpu().numpy()
            if not np.all(np.isfinite(endpoint)):
                if render_hit:
                    raise RuntimeError("finite depth produced a non-finite point-cloud endpoint")
                continue
            direction_vector = endpoint - np.asarray(origin, dtype=np.float64)
            direction_norm = float(np.linalg.norm(direction_vector))
            if direction_norm <= 1.0e-6:
                continue
            direction = tuple(float(value / direction_norm) for value in direction_vector)
            hit = interface.raycast_closest(origin, direction, args.far_clip_m)
            physx_hit = bool(hit.get("hit")) and str(hit.get("rigidBody", "")).startswith(
                "/World/HM3DCollision/"
            )
            if physx_hit:
                physx_hits += 1
            if render_hit or physx_hit:
                comparable += 1
                if render_hit == physx_hit:
                    matching += 1
                    row_matching += 1
                if render_hit and physx_hit:
                    residual = abs(float(hit["distance"]) - direction_norm)
                    row_residuals.append(residual)
                    residuals.append(residual)
                else:
                    residual = None
                if args.diagnostic_samples_per_view:
                    ray_diagnostics.append(
                        {
                            "u": u,
                            "v": v,
                            "depth_image_plane_m": rendered_distance,
                            "render_hit": render_hit,
                            "pointcloud_endpoint_w_m": [float(value) for value in endpoint],
                            "ray_origin_w_m": list(origin),
                            "ray_direction_w_unit": list(direction),
                            "pointcloud_ray_distance_m": direction_norm,
                            "physx_hit": physx_hit,
                            "physx_hit_distance_m": (
                                float(hit["distance"]) if physx_hit else None
                            ),
                            "physx_rigid_body": (
                                str(hit.get("rigidBody", "")) if physx_hit else None
                            ),
                            "distance_residual_m": residual,
                        }
                    )
        rows.append(
            {
                "view_index": index,
                "requested_camera_position_w_m": [
                    float(value) for value in pose[0].detach().cpu().tolist()
                ],
                "camera_look_at_target_w_m": [float(value) for value in target.tolist()],
                "camera_position_w_m": [float(value) for value in origin],
                "camera_orientation_wxyz_world": actual_quat_world,
                "camera_orientation_wxyz_ros": actual_quat_ros,
                "camera_orientation_wxyz_opengl": actual_quat_opengl,
                "finite_depth_fraction": float(finite.mean()),
                "far_clip_fraction": float((depth >= args.far_clip_m - 1.0e-3).mean()),
                "sample_count": len(sample_pixels),
                "rendered_hit_count": rendered_hits,
                "physx_hit_count": physx_hits,
                "depth_physx_match_count": row_matching,
                "matching_distance_residual_max_m": max(row_residuals, default=None),
                "largest_residual_ray_diagnostics": _retain_largest_residuals(
                    ray_diagnostics,
                    sample_count=args.diagnostic_samples_per_view,
                ),
            }
        )

    invalid_fraction = invalid_depth / max(total_pixels, 1)
    match_fraction = matching / max(comparable, 1)
    residual_summary = _distance_consistency_summary(
        residuals,
        max_distance_residual_m=args.max_distance_residual_m,
    )
    report: dict[str, Any] = {
        "schema_version": "hm3d-aerial-depth-consistency-audit-v1",
        "status": "AERIAL_DEPTH_AUDIT_COMPLETE_NOT_P03_ADMITTED",
        "synthetic": False,
        "scene_id": args.scene_id,
        "source_glb": str(source),
        "source_glb_sha256": _sha256(source),
        "visual_usd": str(visual),
        "visual_usd_sha256": _sha256(visual),
        "collision_usd": str(collision),
        "collision_usd_sha256": _sha256(collision),
        "collision_manifest_sha256": _sha256(manifest_path),
        "collision_manifest_coordinate_transform_sha256": conversion[
            "coordinate_transform_sha256"
        ],
        "sensor": {
            "type": "IsaacLab.TiledCamera.PinholeCameraCfg",
            "device": str(args.device),
            "data_type": "distance_to_image_plane",
            "width": args.camera_width,
            "height": args.camera_height,
            "focal_length_mm": 24.0,
            "horizontal_aperture_mm": 20.955,
            "vertical_aperture_mm": 15.71625,
            "far_clip_m": args.far_clip_m,
            "pixel_stride": args.pixel_stride,
            "max_distance_residual_m": args.max_distance_residual_m,
            "max_pixel_center_outlier_fraction": args.max_pixel_center_outlier_fraction,
            "diagnostic_samples_per_view": args.diagnostic_samples_per_view,
        },
        "surface_geometry_equivalence": {
            "comparison": (
                "world-space canonical triangle coordinates; invariant to vertex "
                "indices, triangle winding, and duplicate reverse-wound faces"
            ),
            "visual": visual_geometry,
            "collision": collision_geometry,
            "equivalent": surface_geometry_equivalent,
        },
        "flight_space": flight_space,
        "camera_position_source": position_source,
        "view_count": args.view_count,
        "views": rows,
        "invalid_depth_fraction": invalid_fraction,
        "render_physx_disagreement_fraction": float(1.0 - match_fraction),
        "render_physx_comparable_ray_count": comparable,
        "render_physx_matching_ray_count": matching,
        "render_physx_match_fraction": match_fraction,
        **residual_summary,
        "aerial_view_count": len(rows),
        "pixel_center_residual_interpretation": {
            "comparison": "RTX rasterized depth reconstructed at the pixel center versus PhysX ray",
            "outlier_threshold_m": args.max_distance_residual_m,
            "outlier_fraction": residual_summary["distance_residual_outlier_fraction"],
            "maximum_residual_m": residual_summary["distance_residual_max_m"],
            "policy": (
                "The maximum is retained and never replaced by the mean. When surface geometry "
                "is exactly equivalent, rare residual outliers are treated as raster-to-center-ray "
                "discretization diagnostics; collision, ESDF and target LOS remain "
                "geometry/PhysX based."
            ),
        },
        "mesh_collision_consistent": bool(
            surface_geometry_equivalent
            and comparable > 0
            and match_fraction >= 0.995
            and residual_summary["distance_residual_outlier_fraction"]
            <= args.max_pixel_center_outlier_fraction
        ),
        "formal_p03_fields_not_claimed": {
            "fixed_altitude_control_run": False,
            "collision_replay_passed": False,
        },
        "required_followups": [
            "fixed-altitude counterfactual with identical method budget",
            "bind the independently measured collision replay",
            "evaluate explored free-flight volume from admitted views",
        ],
    }
    if collision_derivative is not None:
        report["collision_derivative_provenance"] = collision_derivative
    report["audit_sha256"] = _canonical_sha256(report)
    _write_json(output, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _entrypoint() -> int:
    from isaaclab.app import AppLauncher

    args = parse_args()
    _validate_runtime_args(args)
    app = AppLauncher(args)
    try:
        exit_code = main(args, app.app)
    except BaseException:
        # Kit shutdown can otherwise swallow the traceback that explains an
        # incomplete evidence file. Each invocation is isolated, so after a
        # complete report or traceback has been flushed the OS can reclaim it.
        import traceback

        traceback.print_exc()
        exit_code = 2
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)


if __name__ == "__main__":
    raise SystemExit(_entrypoint())
