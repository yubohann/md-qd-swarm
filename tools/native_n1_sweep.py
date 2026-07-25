"""Run a bounded native City-Lite raycast/depth N1 diagnostic sweep.

The sweep is deliberately non-admitted.  It regenerates evaluator-private N0
targets from a native geometry scan, samples a public flight-volume lattice at
three resolutions, uses PhysX scene-query raycasts as the coarse visibility
test, and checks a bounded set of those witnesses with a real Isaac camera.
The output records the sampling contract and remains ``formal=false`` until a
full public ViewPose universe and an independently validated N1 receipt exist.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_SCHEMA = "md-qd-swarm.native-n1-diagnostic-sweep.v1"
_RESOLUTION_STEPS = {"coarse": 12.0, "medium": 8.0, "fine": 4.0}
_RAY_TOLERANCE_M = 0.15
_POSE_TOLERANCE_M = 0.05
_FORWARD_ALIGNMENT_MIN = 0.999
_TARGET_RADIUS_M = 0.20


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="native-n1-sweep")
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--scene-contract", type=Path, required=True)
    parser.add_argument("--scenario-hash", required=True)
    parser.add_argument("--target-count", type=int, choices=(8, 16, 24, 32, 48, 64), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera-pitch-deg", type=float, default=15.0)
    parser.add_argument("--horizontal-fov-deg", type=float, default=104.0)
    parser.add_argument("--vertical-fov-deg", type=float, default=74.0)
    parser.add_argument("--recognition-range-m", type=float, default=10.0)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--height", type=int, default=72)
    parser.add_argument(
        "--max-render-checks",
        type=int,
        default=256,
        help="bounded camera renders per resolution; diagnostic only",
    )
    parser.add_argument("--headless", action="store_true", default=True)
    return parser


def _finite(value: Any, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise RuntimeError(f"{label} must be finite")
    return number


def _vec3(value: Sequence[float], label: str) -> tuple[float, float, float]:
    if len(value) != 3:
        raise RuntimeError(f"{label} must have three components")
    result = tuple(_finite(component, f"{label}[{index}]") for index, component in enumerate(value))
    return result  # type: ignore[return-value]


def _box_distance(point: Sequence[float], box: Any) -> float:
    distance_squared = 0.0
    for axis in range(3):
        coordinate = float(point[axis])
        lower = float(box.minimum[axis])
        upper = float(box.maximum[axis])
        if coordinate < lower:
            distance_squared += (lower - coordinate) ** 2
        elif coordinate > upper:
            distance_squared += (coordinate - upper) ** 2
    return math.sqrt(distance_squared)


def _lattice(bounds: Any, spacing: float) -> list[tuple[float, float, float]]:
    minimum = bounds.minimum
    maximum = bounds.maximum
    if spacing <= 0.0 or not math.isfinite(spacing):
        raise RuntimeError("ViewPose spacing must be finite and positive")
    points: list[tuple[float, float, float]] = []
    for x_index in range(max(1, int(math.floor((maximum[0] - minimum[0]) / spacing)) + 1)):
        x = min(maximum[0], minimum[0] + x_index * spacing)
        for y_index in range(max(1, int(math.floor((maximum[1] - minimum[1]) / spacing)) + 1)):
            y = min(maximum[1], minimum[1] + y_index * spacing)
            for z_index in range(max(1, int(math.floor((maximum[2] - minimum[2]) / spacing)) + 1)):
                z = min(maximum[2], minimum[2] + z_index * spacing)
                points.append((float(x), float(y), float(z)))
    return points


def _normalised_direction(
    origin: Sequence[float], target: Sequence[float]
) -> tuple[tuple[float, float, float], float]:
    delta = tuple(float(target[axis]) - float(origin[axis]) for axis in range(3))
    distance = math.sqrt(sum(component * component for component in delta))
    if not math.isfinite(distance) or distance <= 1.0e-6:
        raise RuntimeError("ViewPose and target must be distinct")
    return tuple(component / distance for component in delta), distance  # type: ignore[return-value]


def _ray_clear(
    query: Any, origin: Sequence[float], target: Sequence[float], max_range: float
) -> tuple[bool, dict[str, Any]]:
    direction, distance = _normalised_direction(origin, target)
    if distance > max_range:
        return False, {"reason": "range", "distance_m": distance}
    result = query.raycast_closest(
        tuple(origin), tuple(direction), float(distance + _RAY_TOLERANCE_M)
    )
    if not isinstance(result, Mapping):
        raise RuntimeError("PhysX raycast_closest returned a non-object result")
    hit = bool(result.get("hit", False))
    hit_distance = result.get("distance")
    if hit_distance is None:
        hit_distance_value = None
    else:
        hit_distance_value = _finite(hit_distance, "raycast distance")
    clear = (
        not hit or hit_distance_value is None or hit_distance_value >= distance - _RAY_TOLERANCE_M
    )
    return clear, {
        "hit": hit,
        "hit_distance_m": hit_distance_value,
        "target_distance_m": distance,
        "clear": clear,
    }


def _elevation_in_pitch_fov(
    origin: Sequence[float], target: Sequence[float], pitch_down_deg: float, vertical_fov_deg: float
) -> bool:
    dx = float(target[0]) - float(origin[0])
    dy = float(target[1]) - float(origin[1])
    dz = float(target[2]) - float(origin[2])
    horizontal = math.hypot(dx, dy)
    elevation_deg = math.degrees(math.atan2(dz, horizontal))
    return abs(elevation_deg + pitch_down_deg) <= vertical_fov_deg * 0.5


def _world_to_camera(
    stage: Any, prim_path: str, point: Sequence[float], pxr: Any
) -> tuple[float, float, float]:
    matrix = pxr.UsdGeom.XformCache(pxr.Usd.TimeCode.Default()).GetLocalToWorldTransform(
        stage.GetPrimAtPath(prim_path)
    )
    camera_point = matrix.GetInverse().Transform(pxr.Gf.Vec3d(*point))
    return tuple(float(camera_point[axis]) for axis in range(3))  # type: ignore[return-value]


def _image_2d(value: Any, np: Any) -> Any:
    array = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    array = np.asarray(array)
    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim != 2:
        raise RuntimeError(f"camera output is not a singleton image: shape={array.shape}")
    return array


def _semantic_target_ids(metadata: Any) -> tuple[int, ...]:
    """Extract renderer IDs whose public semantic label is ``search_target``."""

    found: set[int] = set()

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            id_to_labels = value.get("idToLabels")
            if isinstance(id_to_labels, Mapping):
                for raw_id, labels in id_to_labels.items():
                    label_text = json.dumps(labels, sort_keys=True).casefold()
                    if "search_target" not in label_text:
                        continue
                    try:
                        found.add(int(raw_id))
                    except (TypeError, ValueError):
                        raise RuntimeError(
                            f"semantic target label has a non-integer id: {raw_id!r}"
                        ) from None
            for child in value.values():
                visit(child)
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            for child in value:
                visit(child)

    visit(metadata)
    return tuple(sorted(found))


def _observed_semantic_id(rendered: Mapping[str, Any]) -> int | None:
    """Return the actual accepted pixel ID, never a metadata-only mapping."""

    if not rendered.get("semantic_ok"):
        return None
    raw_value = rendered.get("semantic_value")
    if raw_value is None or isinstance(raw_value, bool):
        return None
    try:
        numeric_value = float(raw_value)
    except (TypeError, ValueError):
        raise RuntimeError("observed semantic value is not numeric") from None
    if not math.isfinite(numeric_value) or numeric_value < 0.0:
        raise RuntimeError("observed semantic value is not a finite non-negative ID")
    integer_value = int(numeric_value)
    if numeric_value != integer_value:
        raise RuntimeError("observed semantic value is not an integer ID")
    return integer_value


def _intrinsics(camera: Any, np: Any) -> tuple[float, float, float, float]:
    raw = camera.data.intrinsic_matrices
    matrix = raw.detach().cpu().numpy() if hasattr(raw, "detach") else np.asarray(raw)
    matrix = np.asarray(matrix)
    while matrix.ndim > 2 and matrix.shape[0] == 1:
        matrix = matrix[0]
    if matrix.shape != (3, 3):
        raise RuntimeError(f"camera intrinsics have unexpected shape {matrix.shape}")
    values = tuple(float(matrix[row, column]) for row, column in ((0, 0), (1, 1), (0, 2), (1, 2)))
    if not all(math.isfinite(value) and value > 0.0 for value in values[:2]) or not all(
        math.isfinite(value) for value in values[2:]
    ):
        raise RuntimeError("camera intrinsics are not finite")
    return values


def _render_check(
    *,
    stage: Any,
    camera: Any,
    sim: Any,
    target: Any,
    pose: tuple[float, float, float],
    target_position: tuple[float, float, float],
    camera_path: str,
    author_look_at: Any,
    usd_pose_closure: Any,
    camera_semantic_metadata: Any,
    pxr: Any,
    np: Any,
) -> dict[str, Any]:
    author_look_at(stage, camera_path, eye=pose, target=target_position)
    sim.render()
    camera.update(0.0)
    # Direct USD authoring is the render-facing source of truth.  IsaacLab's
    # Fabric XformPrimView can retain the previous pose after a USD write; it
    # must be recorded as a diagnostic, not used to reject a valid render.
    usd_closure = usd_pose_closure(
        stage,
        camera_path,
        expected_eye=pose,
        expected_target=target_position,
    )
    usd_pose_error = _finite(usd_closure.get("position_error_m"), "USD camera pose error")
    usd_forward_alignment = _finite(
        usd_closure.get("forward_alignment_cosine"), "USD camera forward alignment"
    )
    if usd_pose_error > _POSE_TOLERANCE_M:
        raise RuntimeError(f"USD camera pose closure failed: {usd_pose_error:.6f} m")
    if usd_forward_alignment < _FORWARD_ALIGNMENT_MIN:
        raise RuntimeError(
            "USD camera forward closure failed: "
            f"cosine={usd_forward_alignment:.9f}"
        )
    camera_position = camera.data.pos_w
    observed = (
        camera_position.detach().cpu().numpy()
        if hasattr(camera_position, "detach")
        else np.asarray(camera_position)
    )
    observed = np.asarray(observed).reshape(-1, 3)
    if observed.shape[0] != 1:
        raise RuntimeError("N1 camera pose ABI is not singleton")
    fabric_pose_error = float(np.linalg.norm(observed[0] - np.asarray(pose, dtype=np.float64)))
    if not math.isfinite(fabric_pose_error):
        raise RuntimeError("Fabric camera pose error is not finite")
    camera_point = _world_to_camera(stage, camera_path, target_position, pxr)
    forward_depth = -camera_point[2]
    if forward_depth <= 0.0:
        return {
            "visible": False,
            "reason": "target_behind_camera",
            "usd_pose_error_m": usd_pose_error,
            "usd_forward_alignment_cosine": usd_forward_alignment,
            "fabric_pose_error_m": fabric_pose_error,
            "fabric_pose_stale": fabric_pose_error > _POSE_TOLERANCE_M,
        }
    fx, fy, cx, cy = _intrinsics(camera, np)
    u = int(round(fx * camera_point[0] / forward_depth + cx))
    v = int(round(cy - fy * camera_point[1] / forward_depth))
    depth = _image_2d(camera.data.output["distance_to_image_plane"], np)
    semantic = _image_2d(camera.data.output["semantic_segmentation"], np)
    semantic_metadata = camera_semantic_metadata(camera)
    target_semantic_ids = _semantic_target_ids(semantic_metadata)
    if not (0 <= u < depth.shape[1] and 0 <= v < depth.shape[0]):
        return {
            "visible": False,
            "reason": "target_outside_image",
            "usd_pose_error_m": usd_pose_error,
            "usd_forward_alignment_cosine": usd_forward_alignment,
            "fabric_pose_error_m": fabric_pose_error,
            "fabric_pose_stale": fabric_pose_error > _POSE_TOLERANCE_M,
            "semantic_target_ids": list(target_semantic_ids),
            "semantic_mapping_available": bool(target_semantic_ids),
        }
    depth_value = float(depth[v, u])
    semantic_value = int(semantic[v, u])
    depth_ok = math.isfinite(depth_value) and abs(depth_value - forward_depth) <= max(
        0.5, _TARGET_RADIUS_M * 2.5
    )
    semantic_ok = semantic_value in target_semantic_ids
    return {
        "visible": bool(depth_ok and semantic_ok),
        "depth_ok": depth_ok,
        "semantic_ok": semantic_ok,
        "depth_m": depth_value,
        "target_forward_depth_m": forward_depth,
        "semantic_value": semantic_value,
        "semantic_target_ids": list(target_semantic_ids),
        "semantic_mapping_available": bool(target_semantic_ids),
        "pixel_uv": [u, v],
        "usd_pose_error_m": usd_pose_error,
        "usd_forward_alignment_cosine": usd_forward_alignment,
        "fabric_pose_error_m": fabric_pose_error,
        "fabric_pose_stale": fabric_pose_error > _POSE_TOLERANCE_M,
        "intrinsics": [fx, fy, cx, cy],
    }


def _write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _scan(args: argparse.Namespace) -> dict[str, Any]:
    from rivermark_benchmark.isaac_capture import _activate_local_isaaclab_source

    if _activate_local_isaaclab_source() is None:
        raise RuntimeError("the local IsaacLab source could not be activated")
    from isaaclab.app import AppLauncher

    launcher = AppLauncher({"headless": bool(args.headless), "enable_cameras": True})
    app = launcher.app
    try:
        import isaaclab.sim as sim_utils
        import numpy as np
        import omni.usd
        from isaaclab.sensors import Camera, CameraCfg
        from omni.physx import get_physx_scene_query_interface
        from pxr import Gf, Usd, UsdGeom
        from rivermark_benchmark.citylite_scene import resolve_city_lite_authority
        from rivermark_benchmark.isaac_capture import (
            _author_camera_usd_look_at,
            _camera_semantic_metadata,
            _camera_usd_pose_closure_for_view,
            _compose_city_lite_stage,
            _extract_structural_aabbs,
            _make_scene,
            _spawn_collision_proxies,
        )

        from md_qd_swarm.native_evidence import (
            NativeGeometryScan,
            generate_native_targets,
            load_json,
        )

        if args.max_render_checks <= 0:
            raise RuntimeError("max-render-checks must be positive")
        if args.width < 32 or args.height < 24:
            raise RuntimeError("camera resolution is too small")
        pitch_down = _finite(args.camera_pitch_deg, "camera-pitch-deg")
        horizontal_fov = _finite(args.horizontal_fov_deg, "horizontal-fov-deg")
        vertical_fov = _finite(args.vertical_fov_deg, "vertical-fov-deg")
        max_range = _finite(args.recognition_range_m, "recognition-range-m")
        if (
            not 0.0 <= pitch_down < 90.0
            or not 1.0 < horizontal_fov < 179.0
            or not 1.0 < vertical_fov < 179.0
            or max_range <= 0.0
        ):
            raise RuntimeError("invalid camera geometry arguments")

        scan = NativeGeometryScan.from_payload(load_json(args.geometry))
        print("native-n1-sweep: scan-loaded", flush=True)
        targets = generate_native_targets(
            scan, scenario_hash=args.scenario_hash, target_count=args.target_count, seed=args.seed
        )
        omni.usd.get_context().new_stage()
        stage, static_evidence = _compose_city_lite_stage(
            resolve_city_lite_authority(args.scene_contract)
        )
        print("native-n1-sweep: city-composed", flush=True)
        structural_aabbs = _extract_structural_aabbs(stage)
        proxy_paths = _spawn_collision_proxies(stage, structural_aabbs)
        manifest = {
            "targets": [
                {"position_w_m": list(target.position), "radius_m": _TARGET_RADIUS_M}
                for target in targets
            ]
        }
        sim_cfg = sim_utils.SimulationCfg(dt=1.0 / 60.0, device="cuda:0")
        sim = sim_utils.SimulationContext(sim_cfg)
        print("native-n1-sweep: simulation-created", flush=True)
        target_paths = _make_scene(sim_utils, manifest)
        camera_path = "/World/N1Camera"
        camera_cfg = CameraCfg(
            prim_path=camera_path,
            offset=CameraCfg.OffsetCfg(
                pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="world"
            ),
            spawn=sim_utils.PinholeCameraCfg(clipping_range=(0.1, max(20.0, max_range + 2.0))),
            width=args.width,
            height=args.height,
            data_types=["rgb", "distance_to_image_plane", "semantic_segmentation"],
            colorize_semantic_segmentation=False,
            depth_clipping_behavior="max",
            update_latest_camera_pose=True,
        )
        camera = Camera(camera_cfg)
        print("native-n1-sweep: camera-created", flush=True)
        sim.reset()
        print("native-n1-sweep: simulation-reset", flush=True)
        query = get_physx_scene_query_interface()
        rows: list[dict[str, Any]] = []
        observed_semantic_target_ids: set[int] = set()
        for resolution_id, spacing in _RESOLUTION_STEPS.items():
            print(f"native-n1-sweep: resolution={resolution_id}", flush=True)
            positions = _lattice(scan.bounds, spacing)
            by_target: dict[str, list[dict[str, Any]]] = {
                target.target_id: [] for target in targets
            }
            for position_index, position in enumerate(positions):
                if any(_box_distance(position, box) < 0.75 for box in scan.protected_boxes):
                    continue
                for target_index, target in enumerate(targets):
                    target_position = target.position
                    direction, distance = _normalised_direction(position, target_position)
                    if distance > max_range or not _elevation_in_pitch_fov(
                        position, target_position, pitch_down, vertical_fov
                    ):
                        continue
                    clear, ray = _ray_clear(query, position, target_position, max_range)
                    if not clear:
                        continue
                    by_target[target.target_id].append(
                        {
                            "witness_id": (
                                f"{resolution_id}-p{position_index:05d}-t{target_index:03d}"
                            ),
                            "position_w_m": list(position),
                            "target_distance_m": distance,
                            "raycast": ray,
                            "direction_w": list(direction),
                        }
                    )
            for _target_index, target in enumerate(targets):
                candidates = by_target[target.target_id]
                checked = candidates[: args.max_render_checks]
                depth_witnesses: list[dict[str, Any]] = []
                for candidate in checked:
                    rendered = _render_check(
                        stage=stage,
                        camera=camera,
                        sim=sim,
                        target=target,
                        pose=tuple(candidate["position_w_m"]),
                        target_position=target.position,
                        camera_path=camera_path,
                        author_look_at=_author_camera_usd_look_at,
                        usd_pose_closure=_camera_usd_pose_closure_for_view,
                        camera_semantic_metadata=_camera_semantic_metadata,
                        pxr=type("PXR", (), {"Gf": Gf, "Usd": Usd, "UsdGeom": UsdGeom}),
                        np=np,
                    )
                    candidate["rendered_depth"] = rendered
                    # Only a semantic pixel that passed the target predicate is
                    # an observation.  Metadata mappings describe possible IDs,
                    # but do not prove that a target pixel was rendered.
                    observed_semantic_id = _observed_semantic_id(rendered)
                    if observed_semantic_id is not None:
                        observed_semantic_target_ids.add(observed_semantic_id)
                    if rendered.get("visible"):
                        depth_witnesses.append(candidate)
                checked_ids = {candidate["witness_id"] for candidate in checked}
                render_unchecked_ids = [
                    candidate["witness_id"]
                    for candidate in candidates
                    if candidate["witness_id"] not in checked_ids
                ]
                render_rejected_ids = [
                    candidate["witness_id"]
                    for candidate in checked
                    if not candidate.get("rendered_depth", {}).get("visible", False)
                ]
                rows.append(
                    {
                        "resolution_id": resolution_id,
                        "target_id": target.target_id,
                        "raycast_candidate_count": len(candidates),
                        "render_checked_count": len(checked),
                        "render_complete": len(checked) == len(candidates),
                        "render_unchecked_witness_ids": render_unchecked_ids,
                        "render_rejected_witness_ids": render_rejected_ids,
                        "raycast_witness_ids": [
                            candidate["witness_id"] for candidate in candidates
                        ],
                        "rendered_depth_witness_ids": [
                            candidate["witness_id"] for candidate in depth_witnesses
                        ],
                        "witnesses": checked,
                    }
                )
        payload = {
            "schema": _SCHEMA,
            "formal": False,
            "benchmark_admission": "not-admitted",
            "geometry_evidence_kind": "native-mesh-voxel-raycast-v1",
            "scene_id": scan.scene_id,
            "scan_sha256": scan.scan_sha256,
            "scenario_hash": args.scenario_hash,
            "target_count": len(targets),
            "seed": args.seed,
            "camera": {
                "pitch_down_deg": pitch_down,
                "horizontal_fov_deg": horizontal_fov,
                "vertical_fov_deg": vertical_fov,
                "recognition_range_m": max_range,
                "width": args.width,
                "height": args.height,
                "semantic_metadata": _camera_semantic_metadata(camera),
                "semantic_target_ids": list(
                    _semantic_target_ids(_camera_semantic_metadata(camera))
                ),
                "semantic_target_ids_observed": sorted(observed_semantic_target_ids),
            },
            "sampling": {
                "kind": "native-flight-volume-lattice-v1",
                "resolution_spacing_m": dict(_RESOLUTION_STEPS),
                "protected_clearance_m": 0.75,
                "render_budget_per_target_resolution": args.max_render_checks,
            },
            "stage_evidence": {
                "active_static_prim_count": static_evidence["active_static_prim_count"],
                "proxy_count": len(proxy_paths),
                "target_prim_count": len(target_paths),
            },
            "resolutions": rows,
            "claim_boundary": {
                "native_geometry_scan": True,
                "native_collider_raycast": True,
                "rendered_depth_semantic_checked": True,
                "full_public_viewpose_universe": False,
                "formal_n1": False,
                "n2_n5": False,
            },
        }
        _write(args.output, payload)
        print(f"native-n1-sweep: artifact-written={args.output}", flush=True)
        return payload
    except Exception as exc:
        failure = {
            "schema": _SCHEMA,
            "status": "failed",
            "formal": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        try:
            _write(args.output, failure)
            print(f"native-n1-sweep: failure-written={args.output}", flush=True)
        except Exception as write_error:
            print(f"native-n1-sweep: failure-write-error={write_error}", flush=True)
        raise
    finally:
        # IsaacLab's SimulationContext must release callbacks/Fabric before
        # Kit closes.  Leaving the context alive can keep a headless Python
        # process running after the artifact has been written.
        try:
            simulation = locals().get("sim")
            if simulation is not None:
                print("native-n1-sweep: cleanup-callbacks", flush=True)
                simulation.clear_all_callbacks()
                print("native-n1-sweep: cleanup-instance", flush=True)
                simulation.clear_instance()
                print("native-n1-sweep: cleanup-instance-done", flush=True)
        except Exception as cleanup_error:
            print(f"native-n1-sweep: cleanup-error={cleanup_error}", flush=True)
        finally:
            print("native-n1-sweep: cleanup-app-close", flush=True)
            # Replicator may report a still-running workflow after the last
            # bounded render. Waiting for it here can deadlock headless Kit;
            # the diagnostic has already synchronously consumed its frames.
            app.close(wait_for_replicator=False)
            print("native-n1-sweep: cleanup-app-close-done", flush=True)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        payload = _scan(args)
        print(
            json.dumps({"status": "scanned", "formal": False, "rows": len(payload["resolutions"])})
        )
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}))
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
