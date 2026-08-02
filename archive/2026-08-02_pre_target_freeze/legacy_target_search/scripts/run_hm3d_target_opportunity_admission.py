"""Measure HM3D 3-D target opportunities and a fixed-height counterfactual.

This is an evaluator-only admission probe.  It never gives target coordinates,
surface normals, target counts, or LOS outcomes to a policy.  A public,
target-independent set of ESDF poses is built first.  Only afterwards does the
evaluator sample virtual surface-marker targets, reject zero-opportunity
placements, and compile legal confirmation receipts with same-scene PhysX
rays.  The matched fixed-height route has exactly the same number of poses,
dwell duration and elapsed observation horizon.

The output intentionally records aggregates and hashes only.  It is evidence
that a target contract is well posed; it is not a learned-controller result or
a replacement for the later multi-CF2X task-validity matrix.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.adapters.hm3d_runtime import build_enclosed_esdf
from aerocity_method.contracts.io import canonical_sha256
from aerocity_method.evaluation.hm3d_admission import (
    PublicProbePose,
    confirmed_recall_auc_time,
    farthest_spread_indices,
    make_dwell_witnesses,
    observable_target_ids,
    vertical_opportunity_fraction,
)
from aerocity_method.evaluation.target_search import (
    PrivateSearchTask,
    PrivateTargetTruth,
    SearchSensorContract,
    compile_opportunities,
)

RUNNER_VERSION = "hm3d-evaluator-target-opportunity-admission-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_new(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite measured evidence: {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--source-glb", type=Path, required=True)
    parser.add_argument("--collision-usd", type=Path, required=True)
    parser.add_argument("--collision-manifest", type=Path, required=True)
    parser.add_argument("--collision-derivative-manifest", type=Path, required=True)
    parser.add_argument("--flight-space-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260801)
    parser.add_argument("--target-count", type=int, default=12)
    parser.add_argument("--route-pose-count", type=int, default=36)
    parser.add_argument("--geometry-probe-count", type=int, default=96)
    parser.add_argument("--target-candidate-count", type=int, default=480)
    parser.add_argument("--resolution-m", type=float, default=0.25)
    parser.add_argument("--vehicle-clearance-m", type=float, default=0.30)
    parser.add_argument("--min-range-m", type=float, default=0.8)
    parser.add_argument("--max-range-m", type=float, default=8.0)
    parser.add_argument("--vertical-fov-degrees", type=float, default=120.0)
    parser.add_argument("--min-surface-facing-cosine", type=float, default=0.15)
    parser.add_argument("--dwell-seconds", type=float, default=0.4)
    parser.add_argument("--target-hit-tolerance-m", type=float, default=0.08)
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


ARGS = parse_args()
APP = AppLauncher(ARGS)
SIMULATION_APP = APP.app


def _load_collision_provenance(
    *,
    scene_id: str,
    source_glb: Path,
    collision_usd: Path,
    collision_manifest: Path,
    derivative_manifest: Path,
) -> dict[str, Any]:
    source = json.loads(collision_manifest.read_text(encoding="utf-8"))
    derivative = json.loads(derivative_manifest.read_text(encoding="utf-8"))
    if not isinstance(source, dict) or not isinstance(derivative, dict):
        raise ValueError("collision provenance manifests must be JSON objects")
    if source.get("scene_id") != scene_id:
        raise ValueError("collision conversion manifest scene mismatch")
    if Path(source.get("source_glb", "")).resolve() != source_glb:
        raise ValueError("collision conversion source GLB path mismatch")
    if source.get("source_glb_sha256") != _sha256(source_glb):
        raise ValueError("source GLB changed after collision conversion")
    source_collision = Path(source.get("output_usd", "")).resolve()
    if Path(derivative.get("source_collision_usd", "")).resolve() != source_collision:
        raise ValueError("derivative source collider mismatch")
    if derivative.get("source_collision_usd_sha256") != source.get("output_usd_sha256"):
        raise ValueError("derivative source collider hash mismatch")
    if Path(derivative.get("output_usd", "")).resolve() != collision_usd:
        raise ValueError("derivative output collider mismatch")
    if derivative.get("output_usd_sha256") != _sha256(collision_usd):
        raise ValueError("derivative collider hash mismatch")
    operation = derivative.get("derivative")
    if not isinstance(operation, dict):
        raise ValueError("derivative operation is missing")
    if operation.get("changes_vertex_positions") is not False:
        raise ValueError("derivative changes vertex positions")
    if operation.get("changes_world_transform") is not False:
        raise ValueError("derivative changes world transform")
    return {
        "conversion_manifest_sha256": _sha256(collision_manifest),
        "derivative_manifest_sha256": _sha256(derivative_manifest),
        "collision_usd_sha256": _sha256(collision_usd),
        "source_glb_sha256": _sha256(source_glb),
        "operation": operation.get("operation"),
    }


def _load_triangle_mesh(usd_path: Path) -> Any:
    import trimesh
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"could not open collision USD: {usd_path}")
    cache = UsdGeom.XformCache()
    vertices: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    offset = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points):
            raise ValueError(f"mesh lacks points: {prim.GetPath()}")
        if not len(counts) or not np.all(counts == 3) or len(indices) != int(counts.sum()):
            raise ValueError(f"mesh is not a valid triangulation: {prim.GetPath()}")
        transform = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        world = (np.column_stack((points, np.ones(len(points)))) @ transform)[:, :3]
        vertices.append(world)
        faces.append(indices.reshape((-1, 3)) + offset)
        offset += len(points)
    if not vertices:
        raise ValueError("collision USD contains no mesh triangles")
    return trimesh.Trimesh(
        vertices=np.concatenate(vertices, axis=0),
        faces=np.concatenate(faces, axis=0),
        process=False,
    )


def _largest_component_mask(arrays: dict[str, Any]) -> np.ndarray:
    free = np.asarray(arrays["free_mask"], dtype=bool)
    labels = np.asarray(arrays["component_labels"], dtype=np.int32)
    counts = np.bincount(labels[free])
    counts[0] = 0
    component = int(np.argmax(counts))
    if component == 0:
        raise ValueError("ESDF has no retained free-flight component")
    return free & (labels == component)


def _grid_points(arrays: dict[str, Any], mask: np.ndarray) -> np.ndarray:
    origin = np.asarray(arrays["origin_center_m"], dtype=np.float64)
    resolution = float(np.asarray(arrays["resolution_m"]).item())
    return origin + np.argwhere(mask).astype(np.float64) * resolution


def _public_routes(
    arrays: dict[str, Any], *, count: int, seed: int, dwell_seconds: float
) -> tuple[tuple[PublicProbePose, ...], tuple[PublicProbePose, ...], float]:
    component = _largest_component_mask(arrays)
    free_points = _grid_points(arrays, component)
    if len(free_points) < count:
        raise ValueError("largest free-flight component cannot supply the requested route")
    free_indices = farthest_spread_indices(free_points, count=count, seed=seed)
    free_route = tuple(
        PublicProbePose(
            pose_id=f"free-{index:03d}",
            timestamp_seconds=index * dwell_seconds,
            position=tuple(float(value) for value in free_points[selected]),
        )
        for index, selected in enumerate(free_indices.tolist())
    )

    active_z = np.flatnonzero(np.bincount(np.argwhere(component)[:, 2], minlength=component.shape[2]))
    if not len(active_z):
        raise ValueError("component has no active height slice")
    # A median active height is a preregistered fixed-altitude control.  Using
    # the densest slice would let the geometry audit choose an unusually strong
    # 2-D route and can invert the intended 3-D counterfactual.
    fixed_z_index = int(active_z[len(active_z) // 2])
    fixed_mask = component.copy()
    fixed_mask[:, :, :] &= np.indices(component.shape)[2] == fixed_z_index
    fixed_points = _grid_points(arrays, fixed_mask)
    if len(fixed_points) < count:
        raise ValueError("dominant fixed-height slice cannot supply the requested matched route")
    fixed_indices = farthest_spread_indices(fixed_points, count=count, seed=seed)
    fixed_route = tuple(
        PublicProbePose(
            pose_id=f"fixed-{index:03d}",
            timestamp_seconds=index * dwell_seconds,
            position=tuple(float(value) for value in fixed_points[selected]),
        )
        for index, selected in enumerate(fixed_indices.tolist())
    )
    return free_route, fixed_route, float(fixed_points[0, 2])


def _sample_surface_candidates(mesh: Any, *, count: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if count < 1:
        raise ValueError("surface candidate count must be positive")
    triangles = np.asarray(mesh.triangles, dtype=np.float64)
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = np.linalg.norm(cross, axis=1) * 0.5
    valid = np.flatnonzero(areas > 1.0e-10)
    if len(valid) == 0:
        raise ValueError("collision mesh has no non-degenerate triangles")
    probabilities = areas[valid] / areas[valid].sum()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(valid, size=count, replace=True, p=probabilities)
    u = rng.random(count)
    v = rng.random(count)
    flip = u + v > 1.0
    u[flip] = 1.0 - u[flip]
    v[flip] = 1.0 - v[flip]
    selected = triangles[chosen]
    points = selected[:, 0] + u[:, None] * (selected[:, 1] - selected[:, 0]) + v[:, None] * (selected[:, 2] - selected[:, 0])
    normals = cross[chosen]
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    return points, normals, chosen.astype(np.int64)


def _surface_visible(
    *,
    position: np.ndarray,
    normal: np.ndarray,
    poses: tuple[PublicProbePose, ...],
    interface: Any,
    min_range_m: float,
    max_range_m: float,
    vertical_fov_degrees: float,
    min_surface_facing_cosine: float,
    hit_tolerance_m: float,
) -> bool:
    half_vertical = math.radians(vertical_fov_degrees / 2.0)
    for pose in poses:
        origin = np.asarray(pose.position, dtype=np.float64)
        delta = position - origin
        distance = float(np.linalg.norm(delta))
        if not min_range_m <= distance <= max_range_m:
            continue
        direction = delta / distance
        if abs(math.asin(float(direction[2]))) > half_vertical:
            continue
        if float(np.dot(normal, -direction)) < min_surface_facing_cosine:
            continue
        hit = interface.raycast_closest(tuple(origin.tolist()), tuple(direction.tolist()), distance + hit_tolerance_m)
        if not hit.get("hit"):
            continue
        if not str(hit.get("rigidBody", "")).startswith("/World/HM3D/"):
            continue
        if abs(float(hit.get("distance", math.inf)) - distance) <= hit_tolerance_m:
            return True
    return False


def _select_private_targets(
    *,
    scene_id: str,
    episode_id: str,
    candidate_points: np.ndarray,
    candidate_normals: np.ndarray,
    candidate_faces: np.ndarray,
    free_route: tuple[PublicProbePose, ...],
    interface: Any,
    sensor: SearchSensorContract,
    target_count: int,
    hit_tolerance_m: float,
) -> tuple[PrivateTargetTruth, ...]:
    eligible: list[tuple[np.ndarray, np.ndarray, int]] = []
    for point, normal, face in zip(candidate_points, candidate_normals, candidate_faces, strict=True):
        if _surface_visible(
            position=point,
            normal=normal,
            poses=free_route,
            interface=interface,
            min_range_m=sensor.min_range_m,
            max_range_m=sensor.max_range_m,
            vertical_fov_degrees=sensor.vertical_fov_degrees,
            min_surface_facing_cosine=sensor.min_surface_facing_cosine,
            hit_tolerance_m=hit_tolerance_m,
        ):
            eligible.append((point, normal, int(face)))
    if len(eligible) < target_count:
        raise RuntimeError(
            f"only {len(eligible)} target-independent-route-visible surface candidates; need {target_count}"
        )

    # This is deliberately a candidate pool, not the final target list.  The
    # full compiler below applies the exact same FOV/LOS/dwell implementation
    # used for scoring before accepting a candidate.
    return tuple(
        PrivateTargetTruth(
            target_id=f"candidate-{index:04d}",
            episode_id=episode_id,
            scene_id=scene_id,
            position=tuple(float(value) for value in point),
            surface_normal=tuple(float(value) for value in normal),
            supporting_surface_id=f"triangle-{face}",
            target_kind="virtual-surface-marker",
        )
        for index, (point, normal, face) in enumerate(eligible)
    )


def _select_height_balanced_targets(
    candidates: tuple[PrivateTargetTruth, ...], *, target_count: int
) -> tuple[PrivateTargetTruth, ...]:
    """Freeze a height-balanced subset only after full contract validation."""

    if len(candidates) < target_count:
        raise RuntimeError("full opportunity compiler left too few legal target candidates")
    by_height = sorted(candidates, key=lambda row: row.position[2])
    bins = np.array_split(np.asarray(by_height, dtype=object), 3)
    selected: list[PrivateTargetTruth] = []
    cursor = 0
    while len(selected) < target_count:
        progressed = False
        for bucket in bins:
            if cursor < len(bucket) and len(selected) < target_count:
                selected.append(bucket[cursor])
                progressed = True
        cursor += 1
        if not progressed:
            break
    if len(selected) != target_count:
        raise RuntimeError("height-balanced target selection exhausted unexpectedly")
    return tuple(
        PrivateTargetTruth(
            target_id=f"target-{index:03d}",
            episode_id=source.episode_id,
            scene_id=source.scene_id,
            position=source.position,
            surface_normal=source.surface_normal,
            supporting_surface_id=source.supporting_surface_id,
            target_kind=source.target_kind,
        )
        for index, source in enumerate(selected)
    )


def _make_private_task(
    *, scene_id: str, episode_id: str, mesh: Any, sensor: SearchSensorContract, targets: tuple[PrivateTargetTruth, ...]
) -> PrivateSearchTask:
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    return PrivateSearchTask(
        task_instance_id=f"admission-{scene_id}",
        episode_id=episode_id,
        scene_id=scene_id,
        world_min=tuple(float(value) for value in bounds[0] - 0.01),
        world_max=tuple(float(value) for value in bounds[1] + 0.01),
        sensor_contract=sensor,
        targets=targets,
    )


def main() -> int:
    import omni.physx
    import omni.usd
    from isaaclab.sim import SimulationCfg, SimulationContext
    from pxr import UsdGeom

    if ARGS.seed < 0 or ARGS.target_count < 1 or ARGS.route_pose_count < 2:
        raise ValueError("seed, target-count and route-pose-count are invalid")
    if ARGS.geometry_probe_count < 1 or ARGS.target_candidate_count < ARGS.target_count:
        raise ValueError("candidate/probe counts are invalid")
    if not 0.05 <= ARGS.resolution_m <= 0.5 or ARGS.vehicle_clearance_m < ARGS.resolution_m / 2.0:
        raise ValueError("invalid ESDF resolution or vehicle clearance")
    if not 0.0 <= ARGS.min_range_m < ARGS.max_range_m:
        raise ValueError("invalid sensing range")
    if not 0.0 < ARGS.vertical_fov_degrees <= 180.0:
        raise ValueError("vertical FOV must be in (0, 180]")
    if not -1.0 <= ARGS.min_surface_facing_cosine <= 1.0 or ARGS.target_hit_tolerance_m <= 0.0:
        raise ValueError("invalid facing threshold or hit tolerance")

    paths = {
        "source_glb": ARGS.source_glb.expanduser().resolve(),
        "collision_usd": ARGS.collision_usd.expanduser().resolve(),
        "collision_manifest": ARGS.collision_manifest.expanduser().resolve(),
        "derivative_manifest": ARGS.collision_derivative_manifest.expanduser().resolve(),
        "flight_space_audit": ARGS.flight_space_audit.expanduser().resolve(),
        "output": ARGS.output.expanduser().resolve(),
    }
    for name in ("source_glb", "collision_usd", "collision_manifest", "derivative_manifest", "flight_space_audit"):
        if not paths[name].is_file():
            raise FileNotFoundError(f"{name}: {paths[name]}")
    if paths["output"].exists():
        raise FileExistsError(f"refusing to overwrite measured evidence: {paths['output']}")
    provenance = _load_collision_provenance(
        scene_id=ARGS.scene_id,
        source_glb=paths["source_glb"],
        collision_usd=paths["collision_usd"],
        collision_manifest=paths["collision_manifest"],
        derivative_manifest=paths["derivative_manifest"],
    )
    prior_flight = json.loads(paths["flight_space_audit"].read_text(encoding="utf-8"))
    if prior_flight.get("scene_id") != ARGS.scene_id:
        raise ValueError("flight-space audit scene mismatch")
    if prior_flight.get("source_glb_sha256") != provenance["source_glb_sha256"]:
        raise ValueError("flight-space audit source geometry mismatch")
    if prior_flight.get("collision_usd_sha256") != provenance["collision_usd_sha256"]:
        raise ValueError("flight-space audit collision geometry mismatch")
    if prior_flight.get("representation") != "voxel_esdf_3d" or prior_flight.get("dimension") != 3:
        raise ValueError("flight-space audit is not a 3-D ESDF")

    mesh = _load_triangle_mesh(paths["collision_usd"])
    arrays, rebuilt_flight_space = build_enclosed_esdf(
        mesh, resolution_m=ARGS.resolution_m, vehicle_clearance_m=ARGS.vehicle_clearance_m
    )
    if rebuilt_flight_space["flight_space_manifest_hash"] != prior_flight["flight_space"]["flight_space_manifest_hash"]:
        raise ValueError("rebuilt ESDF does not match the independently audited flight space")
    free_route, fixed_route, fixed_altitude_m = _public_routes(
        arrays, count=ARGS.route_pose_count, seed=ARGS.seed, dwell_seconds=ARGS.dwell_seconds
    )
    sensor = SearchSensorContract(
        min_range_m=ARGS.min_range_m,
        max_range_m=ARGS.max_range_m,
        horizontal_fov_degrees=360.0,
        vertical_fov_degrees=ARGS.vertical_fov_degrees,
        min_surface_facing_cosine=ARGS.min_surface_facing_cosine,
        dwell_seconds=ARGS.dwell_seconds,
        max_sample_gap_seconds=ARGS.dwell_seconds,
    )
    candidate_points, candidate_normals, candidate_faces = _sample_surface_candidates(
        mesh, count=ARGS.target_candidate_count, seed=ARGS.seed + 1
    )

    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    if stage is None:
        raise RuntimeError("Isaac Sim did not create a stage")
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    root = UsdGeom.Xform.Define(stage, "/World/HM3D")
    root.GetPrim().GetReferences().AddReference(str(paths["collision_usd"]))
    for _ in range(8):
        SIMULATION_APP.update()
    sim = SimulationContext(SimulationCfg(dt=1.0 / 120.0, device=ARGS.device, enable_scene_query_support=True))
    sim.reset()
    interface = omni.physx.get_physx_scene_query_interface()

    episode_id = f"admission-{ARGS.scene_id}-{ARGS.seed}"

    def los(origin: tuple[float, float, float], target: tuple[float, float, float]) -> bool:
        origin_array = np.asarray(origin, dtype=np.float64)
        delta = np.asarray(target, dtype=np.float64) - origin_array
        distance = float(np.linalg.norm(delta))
        if distance <= 1.0e-9:
            return False
        hit = interface.raycast_closest(
            tuple(origin_array.tolist()), tuple((delta / distance).tolist()), distance + ARGS.target_hit_tolerance_m
        )
        return bool(
            hit.get("hit")
            and str(hit.get("rigidBody", "")).startswith("/World/HM3D/")
            and abs(float(hit.get("distance", math.inf)) - distance) <= ARGS.target_hit_tolerance_m
        )

    free_witnesses = make_dwell_witnesses(free_route, episode_id=episode_id, dwell_seconds=ARGS.dwell_seconds)
    fixed_witnesses = make_dwell_witnesses(fixed_route, episode_id=episode_id, dwell_seconds=ARGS.dwell_seconds)
    candidate_targets = _select_private_targets(
        scene_id=ARGS.scene_id,
        episode_id=episode_id,
        candidate_points=candidate_points,
        candidate_normals=candidate_normals,
        candidate_faces=candidate_faces,
        free_route=free_route,
        interface=interface,
        sensor=sensor,
        target_count=ARGS.target_count,
        hit_tolerance_m=ARGS.target_hit_tolerance_m,
    )
    # Re-run every candidate through the exact evaluator compiler before the
    # height-balanced task subset is frozen.  This prevents a pre-filter that
    # uses a slightly different numerical predicate from admitting a target
    # that the actual opportunity contract would reject.
    legal_candidates: list[PrivateTargetTruth] = []
    for candidate in candidate_targets:
        candidate_task = _make_private_task(
            scene_id=ARGS.scene_id,
            episode_id=episode_id,
            mesh=mesh,
            sensor=sensor,
            targets=(candidate,),
        )
        candidate_audit = compile_opportunities(candidate_task, free_witnesses, los)
        if candidate_audit.status == "PASS":
            legal_candidates.append(candidate)
    targets = _select_height_balanced_targets(tuple(legal_candidates), target_count=ARGS.target_count)
    task = _make_private_task(
        scene_id=ARGS.scene_id, episode_id=episode_id, mesh=mesh, sensor=sensor, targets=targets
    )
    free_audit = compile_opportunities(task, free_witnesses, los)
    fixed_audit = compile_opportunities(task, fixed_witnesses, los)
    if free_audit.status != "PASS":
        raise RuntimeError(
            "target generator admitted a zero-opportunity target; "
            f"observable={free_audit.observable_targets}/{len(targets)}; "
            f"rejections={dict(free_audit.rejection_counts)}"
        )
    horizon_seconds = ARGS.route_pose_count * ARGS.dwell_seconds
    free_auc = confirmed_recall_auc_time(
        free_audit, target_ids=(target.target_id for target in targets), horizon_seconds=horizon_seconds
    )
    fixed_auc = confirmed_recall_auc_time(
        fixed_audit, target_ids=(target.target_id for target in targets), horizon_seconds=horizon_seconds
    )

    # Surface probes are distinct from task targets and are sampled before the
    # task is exposed to any method.  They quantify purely geometric vertical
    # observation pressure under the same public sensing entitlement.
    geometry_points, geometry_normals, geometry_faces = _sample_surface_candidates(
        mesh, count=ARGS.geometry_probe_count, seed=ARGS.seed + 2
    )
    probe_targets = tuple(
        PrivateTargetTruth(
            target_id=f"surface-{index:03d}",
            episode_id=episode_id,
            scene_id=ARGS.scene_id,
            position=tuple(float(value) for value in point),
            surface_normal=tuple(float(value) for value in normal),
            supporting_surface_id=f"triangle-{int(face)}",
            target_kind="geometry-surface-probe",
        )
        for index, (point, normal, face) in enumerate(zip(geometry_points, geometry_normals, geometry_faces, strict=True))
    )
    probe_task = _make_private_task(
        scene_id=ARGS.scene_id, episode_id=episode_id, mesh=mesh, sensor=sensor, targets=probe_targets
    )
    free_probe_audit = compile_opportunities(probe_task, free_witnesses, los)
    fixed_probe_audit = compile_opportunities(probe_task, fixed_witnesses, los)
    vertical_fraction = vertical_opportunity_fraction(
        free_height_visible_ids=observable_target_ids(free_probe_audit),
        fixed_height_visible_ids=observable_target_ids(fixed_probe_audit),
    )
    command = [str(value) for value in sys.argv]
    payload: dict[str, Any] = {
        "schema_version": "hm3d-target-opportunity-admission-v1",
        "status": "TARGET_OPPORTUNITY_AND_3D_COUNTERFACTUAL_COMPLETE",
        "synthetic": False,
        "evidence_class": "real_runtime",
        "runtime_run_id": f"isaac-hm3d-admission-{uuid.uuid4().hex}",
        "runtime_command_sha256": hashlib.sha256("\0".join(command).encode("utf-8")).hexdigest(),
        "runner_version": RUNNER_VERSION,
        "scene_id": ARGS.scene_id,
        "source_glb_sha256": provenance["source_glb_sha256"],
        "collision_usd_sha256": provenance["collision_usd_sha256"],
        "flight_space_manifest_hash": prior_flight["flight_space_manifest_hash"],
        "collision_provenance": provenance,
        "target_generator_sha256": _sha256(Path(__file__).resolve()),
        "target_seed": ARGS.seed,
        "target_family": "virtual-surface-marker-attached-to-HM3D-collision-triangle",
        "task_truth_storage": "evaluator-process-only-not-serialized",
        "method_private_truth_fields": [],
        "public_sensor_contract": sensor.to_method_contract(),
        "public_route_contract": {
            "route_generation": "ESDF-largest-component-farthest-spread-without-target-truth",
            "free_route_pose_count": len(free_route),
            "fixed_route_pose_count": len(fixed_route),
            "dwell_seconds": ARGS.dwell_seconds,
            "observation_horizon_seconds": horizon_seconds,
            "fixed_altitude_m": fixed_altitude_m,
            "fixed_altitude_selection": "median-active-height-slice",
            "free_route_hash": canonical_sha256([pose.position for pose in free_route]),
            "fixed_route_hash": canonical_sha256([pose.position for pose in fixed_route]),
        },
        "target_opportunity": {
            "target_candidates_considered": ARGS.target_candidate_count,
            "targets_total": len(targets),
            "observable_targets": free_audit.observable_targets,
            "zero_opportunity_targets": len(targets) - free_audit.observable_targets,
            "opportunities_total": len(free_audit.opportunities),
            "source_observation_ids_total": len(free_witnesses),
            "reachable": True,
            "range": True,
            "fov": True,
            "los": True,
            "surface_orientation": True,
            "dwell": True,
            "source_observation_binding": True,
            "rejection_counts": dict(free_audit.rejection_counts),
        },
        "fixed_altitude_counterfactual": {
            "run": True,
            "counterfactual_type": "matched-public-ESDF-sensor-route-with-same-pose-count-dwell-and-horizon",
            "policy_claim": "not-a-learned-policy-result",
            "free_height_confirmed_recall_auc_time": free_auc,
            "fixed_height_confirmed_recall_auc_time": fixed_auc,
            "free_minus_fixed_auc_delta": free_auc - fixed_auc,
            "free_height_observable_targets": free_audit.observable_targets,
            "fixed_height_observable_targets": fixed_audit.observable_targets,
        },
        "vertical_geometry_probe": {
            "probe_family": "evaluator-only-public-HM3D-surface-samples-not-task-targets",
            "candidates_total": ARGS.geometry_probe_count,
            "free_height_visible_surface_probes": len(observable_target_ids(free_probe_audit)),
            "fixed_height_visible_surface_probes": len(observable_target_ids(fixed_probe_audit)),
            "vertical_opportunity_fraction": vertical_fraction,
        },
        "claim_limit": (
            "Real Isaac/PhysX evaluator admission evidence for target legality and 3-D sensing pressure. "
            "It is not a CF2X flight-policy, H15 throughput, baseline, QD, RFG, RL or formal-result claim."
        ),
    }
    payload["audit_sha256"] = canonical_sha256(payload)
    _write_json_new(paths["output"], payload)
    print(json.dumps({"status": payload["status"], "scene_id": ARGS.scene_id, "output": str(paths["output"]), "free_minus_fixed_auc_delta": free_auc - fixed_auc, "vertical_opportunity_fraction": vertical_fraction}, sort_keys=True))
    sim.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
