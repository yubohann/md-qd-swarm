"""Run one manifest-bound Phase-1 target guard on the final Isaac USD stage.

This runner proves only what it measures: final-stage asset loading, collision
proxy presence, target-route envelope clearance, approach-to-target visibility,
and a rendered target-context frame.  It detects whether the layout contains a
bound physical flight executor, but never upgrades static CF2X references into
physical contact or video evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--job-manifest", type=Path, required=True)
parser.add_argument("--job-id", required=True)
parser.add_argument("--output-dir", type=Path)
parser.add_argument("--width", type=int, default=960)
parser.add_argument("--height", type=int, default=540)
parser.add_argument("--warmup-frames", type=int, default=12)
parser.add_argument("--trajectory-step-m", type=float, default=0.25)
parser.add_argument("--headless", action="store_true", default=True)
ARGS = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

SIMULATION_APP = SimulationApp({"headless": bool(ARGS.headless)})

import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image, ImageStat  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdPhysics  # noqa: E402

from scripts.build_t32_rivermark_layout_live_target_guard_manifest import (  # noqa: E402
    RESULT_SCHEMA,
    _sha256,
    validate,
)


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        handle.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _open_stage(path: Path) -> Usd.Stage:
    context = omni.usd.get_context()
    if not context.open_stage(str(path)):
        raise RuntimeError(f"failed to open USD stage: {path}")
    for _ in range(900):
        SIMULATION_APP.update()
        stage = context.get_stage()
        loading = context.get_stage_loading_status()
        pending = int(loading[2]) if len(loading) >= 3 else 0
        if pending == 0 and stage is not None and stage.GetPseudoRoot().IsValid():
            for _ in range(24):
                SIMULATION_APP.update()
            return stage
    raise TimeoutError(f"timed out loading USD stage: {path}")


def _normalize(vector: np.ndarray, fallback: tuple[float, float, float]) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1.0e-9 else np.asarray(fallback, dtype=float)


def _matrix_to_quat_wxyz(matrix: np.ndarray) -> tuple[float, float, float, float]:
    m = np.asarray(matrix, dtype=float)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        values = (0.25 * scale, (m[2, 1] - m[1, 2]) / scale, (m[0, 2] - m[2, 0]) / scale, (m[1, 0] - m[0, 1]) / scale)
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        scale = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        values = ((m[2, 1] - m[1, 2]) / scale, 0.25 * scale, (m[0, 1] + m[1, 0]) / scale, (m[0, 2] + m[2, 0]) / scale)
    elif m[1, 1] > m[2, 2]:
        scale = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        values = ((m[0, 2] - m[2, 0]) / scale, (m[0, 1] + m[1, 0]) / scale, 0.25 * scale, (m[1, 2] + m[2, 1]) / scale)
    else:
        scale = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        values = ((m[1, 0] - m[0, 1]) / scale, (m[0, 2] + m[2, 0]) / scale, (m[1, 2] + m[2, 1]) / scale, 0.25 * scale)
    quat = np.asarray(values, dtype=float)
    quat /= max(float(np.linalg.norm(quat)), 1.0e-9)
    return tuple(float(value) for value in quat)


def _look_at_quat(eye: tuple[float, float, float], target: tuple[float, float, float]) -> tuple[float, float, float, float]:
    forward = _normalize(np.asarray(target, dtype=float) - np.asarray(eye, dtype=float), (0.0, 0.0, -1.0))
    up_ref = np.asarray((0.0, 0.0, 1.0), dtype=float)
    right = np.cross(forward, up_ref)
    if float(np.linalg.norm(right)) < 1.0e-7:
        right = np.cross(forward, np.asarray((0.0, 1.0, 0.0), dtype=float))
    right = _normalize(right, (1.0, 0.0, 0.0))
    up = _normalize(np.cross(right, forward), (0.0, 0.0, 1.0))
    backward = -forward
    return _matrix_to_quat_wxyz(np.asarray([
        [right[0], up[0], backward[0]],
        [right[1], up[1], backward[1]],
        [right[2], up[2], backward[2]],
    ], dtype=float))


def _add_marker(stage: Usd.Stage, path: str, xyz: tuple[float, float, float], radius: float, color: tuple[float, float, float]) -> None:
    sphere = UsdGeom.Sphere.Define(stage, path)
    sphere.CreateRadiusAttr(float(radius))
    xform = UsdGeom.Xformable(sphere.GetPrim())
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    imageable = UsdGeom.Gprim(sphere.GetPrim())
    imageable.CreateDisplayColorAttr().Set([Gf.Vec3f(*color)])


def _capture(stage: Usd.Stage, *, first_target: tuple[float, float, float], first_approach: tuple[float, float, float], path: Path) -> dict[str, Any]:
    _add_marker(stage, "/World/Phase1TargetGuard/Target", first_target, 0.45, (1.0, 0.05, 0.05))
    _add_marker(stage, "/World/Phase1TargetGuard/Approach", first_approach, 0.30, (0.05, 0.45, 1.0))
    camera_path = "/World/Phase1TargetGuard/Camera"
    camera = UsdGeom.Camera.Define(stage, camera_path)
    camera.CreateFocalLengthAttr(14.0)
    camera.CreateHorizontalApertureAttr(28.0)
    camera.CreateVerticalApertureAttr(18.0)
    eye = (68.0, -82.0, 58.0)
    xform = UsdGeom.Xformable(camera.GetPrim())
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*eye))
    quat = _look_at_quat(eye, (0.0, 0.0, 8.0))
    xform.AddOrientOp().Set(Gf.Quatf(quat[0], Gf.Vec3f(quat[1], quat[2], quat[3])))
    import carb

    settings = carb.settings.get_settings()
    settings.set("/omni/replicator/captureOnPlay", False)
    settings.set("rtx/post/dlss/execMode", 2)
    rep.orchestrator.set_capture_on_play(False)
    render_product = rep.create.render_product(camera_path, (int(ARGS.width), int(ARGS.height)))
    annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
    annotator.attach(render_product)
    try:
        rep.orchestrator.preview()
        for _ in range(max(1, int(ARGS.warmup_frames))):
            rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=False)
            SIMULATION_APP.update()
        frame = None
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=False)
            SIMULATION_APP.update()
            candidate = annotator.get_data()
            if candidate is not None and hasattr(candidate, "shape") and candidate.size:
                frame = candidate
                break
        if frame is None:
            raise RuntimeError("Replicator returned no RGB frame")
        image_array = np.asarray(frame)
        if image_array.ndim == 3 and image_array.shape[-1] == 4:
            image_array = image_array[..., :3]
        if image_array.dtype != np.uint8:
            image_array = np.clip(image_array * 255.0 if float(np.nanmax(image_array)) <= 1.5 else image_array, 0, 255).astype(np.uint8)
        image = Image.fromarray(image_array)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
        gray = np.asarray(image.convert("L"), dtype=np.uint8)
        stats = ImageStat.Stat(image.convert("L"))
        center = gray[gray.shape[0] // 4: 3 * gray.shape[0] // 4, gray.shape[1] // 4: 3 * gray.shape[1] // 4]
        nonblank = bool(
            float(stats.stddev[0]) > 4.0
            and float(np.std(center)) > 3.0
            and float(np.mean(gray <= 5)) < 0.98
            and path.stat().st_size > 10_000
        )
        return {
            "path": str(path),
            "sha256": _sha256(path),
            "size_bytes": int(path.stat().st_size),
            "width": int(image.width),
            "height": int(image.height),
            "mean_luma": float(stats.mean[0]),
            "std_luma": float(stats.stddev[0]),
            "nonblank": nonblank,
        }
    finally:
        annotator.detach(render_product)
        try:
            rep.orchestrator.stop()
        except Exception:
            pass


def _point_aabb_distance(point: tuple[float, float, float], building: dict[str, Any]) -> float:
    x0, x1, y0, y1 = [float(value) for value in building["aabb_xyxy_m"]]
    z0, z1 = 0.0, float(building["height_m"])
    squared = 0.0
    for value, lower, upper in zip(point, (x0, y0, z0), (x1, y1, z1)):
        delta = lower - value if value < lower else value - upper if value > upper else 0.0
        squared += delta * delta
    return math.sqrt(squared)


def _segment_samples(start: tuple[float, float, float], end: tuple[float, float, float], step_m: float) -> list[tuple[float, float, float]]:
    count = max(1, int(math.ceil(math.dist(start, end) / max(0.05, step_m))))
    return [tuple(start[axis] + index / count * (end[axis] - start[axis]) for axis in range(3)) for index in range(count + 1)]


def _route_guard(layout: dict[str, Any], audit: dict[str, Any], clearance_m: float) -> dict[str, Any]:
    starts = [tuple(float(value) for value in row) for row in list(layout["drone_starts_xyz_m"])]
    buildings = [dict(row) for row in list(layout["buildings"])]
    target_rows = [dict(row) for row in list(audit["targets"])]
    target_reports: list[dict[str, Any]] = []
    for target_row in target_rows:
        target = tuple(float(value) for value in target_row["xyz_m"])
        approach = tuple(float(value) for value in target_row["approach_xyz_m"])
        start = min(starts, key=lambda point: math.dist(point[:2], approach[:2]))
        route = [start, (start[0], start[1], 29.0), (approach[0], approach[1], 29.0), approach]
        route_samples = [sample for first, second in zip(route, route[1:]) for sample in _segment_samples(first, second, float(ARGS.trajectory_step_m))]
        route_min = min(_point_aabb_distance(sample, building) for sample in route_samples for building in buildings)
        los_samples = _segment_samples(approach, target, float(ARGS.trajectory_step_m))
        los_min = min(_point_aabb_distance(sample, building) for sample in los_samples for building in buildings)
        target_reports.append({
            "target_id": str(target_row["candidate_id"]),
            "stratum": str(target_row["stratum"]),
            "route_sample_count": len(route_samples),
            "route_min_proxy_clearance_m": float(route_min),
            "route_clearance_passed": bool(route_min + 1.0e-9 >= clearance_m),
            "approach_target_los_min_proxy_clearance_m": float(los_min),
            "approach_target_los_clear": bool(los_min > 1.0e-6),
            "canonical_static_route_clear": bool(target_row.get("canonical_aabb_route_clear")),
            "canonical_static_los_clear": bool(target_row.get("approach_to_target_los_clear")),
        })
    return {
        "agent_clearance_radius_m": float(clearance_m),
        "target_count": len(target_reports),
        "targets": target_reports,
        "all_route_clearance_passed": all(bool(row["route_clearance_passed"]) for row in target_reports),
        "all_los_clear_passed": all(bool(row["approach_target_los_clear"]) for row in target_reports),
    }


def _flight_executor_status(stage: Usd.Stage) -> dict[str, Any]:
    drone_prims = [prim for prim in stage.Traverse() if str(prim.GetPath()).startswith("/World/Drones/")]
    rigid_body_paths = [str(prim.GetPath()) for prim in drone_prims if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    collision_paths = [str(prim.GetPath()) for prim in drone_prims if prim.HasAPI(UsdPhysics.CollisionAPI)]
    return {
        "drone_prim_count": len(drone_prims),
        "drone_rigid_body_paths": rigid_body_paths,
        "drone_collision_paths": collision_paths,
        "layout_bound_live_flight_executor_present": bool(rigid_body_paths and collision_paths),
        "reason": (
            "layout USD contains physical drone bodies suitable for contact/trajectory execution"
            if rigid_body_paths and collision_paths
            else "layout USD contains visual CF2X references but no verified physical flight executor; contact/video flight evidence is pending"
        ),
    }


def main() -> int:
    manifest_path = ARGS.job_manifest.resolve()
    output_dir: Path | None = ARGS.output_dir.resolve() if ARGS.output_dir else None
    errors: list[str] = []
    result: dict[str, Any] = {
        "schema": RESULT_SCHEMA,
        "job_manifest": str(manifest_path),
        "job_manifest_sha256": _sha256(manifest_path) if manifest_path.is_file() else None,
        "job_id": ARGS.job_id,
        "runner": str(Path(__file__).resolve()),
        "runner_sha256": _sha256(Path(__file__).resolve()),
    }
    try:
        manifest = validate(manifest_path)
        result["static_contract_sha256"] = str(manifest["static_contract_sha256"])
        jobs = {str(job["job_id"]): dict(job) for job in list(manifest["jobs"])}
        job = jobs.get(ARGS.job_id)
        if job is None:
            raise ValueError(f"job ID is absent from JobManifest: {ARGS.job_id}")
        if output_dir is None:
            output_dir = Path(str(job["output_dir"])).resolve()
        layout = _read(Path(str(dict(job["layout"])["path"])))
        target_audit = _read(Path(str(dict(dict(job["target"])["audit_manifest"])["path"])))
        scene_path = Path(str(dict(job["scene_usda"])["path"]))
        stage = _open_stage(scene_path)
        proxy_paths = [f"/World/RivermarkLayout/CollisionProxies/{row['building_id']}_aabb" for row in list(layout["buildings"])]
        missing_proxy_paths = [path for path in proxy_paths if not stage.GetPrimAtPath(path).IsValid()]
        route = _route_guard(layout, target_audit, float(dict(manifest["execution"])["agent_clearance_radius_m"]))
        hidden_targets = list(_read(Path(str(dict(dict(job["target"])["hidden_manifest_evaluator_only"])["path"]))).get("targets") or [])
        if not hidden_targets:
            raise ValueError("hidden target manifest has no targets")
        first_target = tuple(float(value) for value in hidden_targets[0]["xyz_m"])
        first_audit = list(target_audit["targets"])[0]
        first_approach = tuple(float(value) for value in first_audit["approach_xyz_m"])
        capture = _capture(stage, first_target=first_target, first_approach=first_approach, path=output_dir / "target_guard_overview.png")
        executor = _flight_executor_status(stage)
        stage_geometry_render_passed = bool(
            not missing_proxy_paths
            and route["target_count"] == 32
            and route["all_route_clearance_passed"]
            and route["all_los_clear_passed"]
            and capture["nonblank"]
        )
        result.update({
            "layout_id": job["layout_id"],
            "layout_split_role": job["layout_split_role"],
            "geometry_owner": job["geometry_owner"],
            "base_seed": dict(job["target"])["base_seed"],
            "scene_usda": str(scene_path),
            "scene_usda_sha256": _sha256(scene_path),
            "missing_collision_proxy_paths": missing_proxy_paths,
            "route_guard": route,
            "render": capture,
            "flight_executor": executor,
            "final_stage_target_geometry_render_passed": stage_geometry_render_passed,
            "physical_contact_trajectory_video_guard_passed": False,
            "errors": errors,
            "gate_status": (
                "pass_final_stage_target_geometry_render_guard_contact_pending"
                if stage_geometry_render_passed
                else "fail_final_stage_target_geometry_or_render_guard"
            ),
            "claim_boundary": (
                "This runner checks the loaded final USD and analytical trajectory envelope. "
                "It records no physical contact or flight video pass unless a layout-bound physical executor is present and separately exercised."
            ),
        })
    except Exception as exc:  # Surface an execution failure as an artifact.
        errors.append(f"{type(exc).__name__}: {exc}")
        result.update({
            "errors": errors,
            "final_stage_target_geometry_render_passed": False,
            "physical_contact_trajectory_video_guard_passed": False,
            "gate_status": "fail_final_stage_target_geometry_or_render_guard",
        })
    finally:
        if output_dir is None:
            output_dir = ROOT / "paper_notes" / "t32_rivermark_layout_live_target_guard_phase1_20260712" / "unresolved_job"
        _write(output_dir / "target_live_guard_result.json", result)
        SIMULATION_APP.close()
    print(json.dumps({
        "job_id": ARGS.job_id,
        "gate_status": result["gate_status"],
        "output_dir": str(output_dir),
        "errors": result.get("errors") or [],
    }, indent=2))
    return 0 if result["gate_status"] == "pass_final_stage_target_geometry_render_guard_contact_pending" else 2


if __name__ == "__main__":
    raise SystemExit(main())
