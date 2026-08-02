"""Build target-free, coarse-ESDF routes for a clearly labelled HM3D preview.

This script exists to make visual-review recordings use the actual converted
HM3D USD mesh rather than manually guessed coordinates.  It is deliberately
not an admission for flight physics: the resulting routes still require the
separate collider, controller, and PhysX replay checks before they can appear
in a formal experiment.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.adapters.hm3d_runtime import build_enclosed_esdf, file_sha256  # noqa: E402
from aerocity_method.contracts.io import write_json_atomic  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--scene-usd", type=Path, required=True)
    parser.add_argument("--agent-count", type=int, default=6, choices=(2, 4, 6))
    parser.add_argument("--resolution-m", type=float, default=0.35)
    parser.add_argument("--vehicle-clearance-m", type=float, default=0.25)
    parser.add_argument("--route-clearance-m", type=float, default=0.35)
    parser.add_argument("--walk-steps", type=int, default=36)
    parser.add_argument("--seed", type=int, default=337)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _load_triangle_mesh(usd_path: Path) -> Any:
    """Load triangles directly from USD, avoiding GLB texture materialisation."""

    import numpy as np
    import trimesh
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"could not open USD: {usd_path}")
    xform_cache = UsdGeom.XformCache()
    points_rows: list[Any] = []
    face_rows: list[Any] = []
    vertex_offset = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        if points.size == 0 or counts.size == 0 or not np.all(counts == 3):
            raise ValueError(f"USD mesh must contain non-empty triangles: {prim.GetPath()}")
        if len(indices) != int(counts.sum()):
            raise ValueError(f"USD mesh face indices are malformed: {prim.GetPath()}")
        transform = np.asarray(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        homogeneous = np.concatenate((points, np.ones((len(points), 1))), axis=1)
        world_points = (homogeneous @ transform)[:, :3]
        points_rows.append(world_points)
        face_rows.append(indices.reshape((-1, 3)) + vertex_offset)
        vertex_offset += len(points)
    if not points_rows:
        raise ValueError(f"USD has no triangle meshes: {usd_path}")
    return trimesh.Trimesh(
        vertices=np.concatenate(points_rows, axis=0),
        faces=np.concatenate(face_rows, axis=0),
        process=False,
    )


def _largest_component_mask(arrays: dict[str, Any], minimum_clearance_m: float) -> Any:
    import numpy as np

    free = np.asarray(arrays["free_mask"], dtype=bool)
    labels = np.asarray(arrays["component_labels"], dtype=np.int32)
    distance = np.asarray(arrays["collision_distance_m"], dtype=np.float32)
    eligible = free & (distance >= minimum_clearance_m)
    counts = np.bincount(labels[eligible].reshape(-1))
    if len(counts) <= 1:
        raise ValueError("no route-eligible ESDF component")
    counts[0] = 0
    label = int(np.argmax(counts))
    if label == 0 or counts[label] == 0:
        raise ValueError("no non-empty route-eligible ESDF component")
    return eligible & (labels == label)


def _select_spread_indices(mask: Any, arrays: dict[str, Any], count: int, seed: int) -> Any:
    import numpy as np

    candidates = np.argwhere(mask)
    if len(candidates) < count:
        raise ValueError(f"only {len(candidates)} eligible route voxels for {count} agents")
    origin = np.asarray(arrays["origin_center_m"], dtype=np.float64)
    resolution = float(np.asarray(arrays["resolution_m"]).item())
    positions = origin + candidates.astype(np.float64) * resolution
    distance = np.asarray(arrays["collision_distance_m"], dtype=np.float32)[mask]
    rng = np.random.default_rng(seed)
    best = np.flatnonzero(np.isclose(distance, distance.max(), atol=1.0e-6))
    selected = [int(rng.choice(best))]
    nearest_sq = np.sum((positions - positions[selected[0]]) ** 2, axis=1)
    for _ in range(1, count):
        candidate = int(np.argmax(nearest_sq))
        selected.append(candidate)
        nearest_sq = np.minimum(nearest_sq, np.sum((positions - positions[candidate]) ** 2, axis=1))
    return candidates[np.asarray(selected, dtype=np.int64)]


def _local_walk(
    *, start: Any, mask: Any, steps: int, seed: int
) -> list[Any]:
    """Create a retraced six-connected walk; every segment stays in an ESDF voxel."""

    import numpy as np

    if steps < 4:
        raise ValueError("walk-steps must be at least four")
    rng = np.random.default_rng(seed)
    current = np.asarray(start, dtype=np.int64)
    route = [current.copy()]
    previous: Any | None = None
    deltas = np.asarray(
        ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)),
        dtype=np.int64,
    )
    visited: dict[tuple[int, int, int], int] = {tuple(current.tolist()): 1}
    for _ in range(steps):
        neighbors: list[Any] = []
        for delta in deltas:
            candidate = current + delta
            if np.any(candidate < 0) or np.any(candidate >= np.asarray(mask.shape)):
                continue
            if mask[tuple(candidate.tolist())]:
                neighbors.append(candidate)
        if not neighbors:
            raise RuntimeError("route walk reached a disconnected eligible voxel")
        # Prefer unvisited cells but retain a small random component, avoiding
        # a deterministic two-cell oscillation in narrow corridors.
        scores = np.asarray(
            [visited.get(tuple(point.tolist()), 0) for point in neighbors], dtype=np.float64
        )
        min_score = float(scores.min())
        preferred = [
            point for point, score in zip(neighbors, scores, strict=True) if score == min_score
        ]
        if previous is not None and len(preferred) > 1:
            without_reverse = [point for point in preferred if not np.array_equal(point, previous)]
            if without_reverse:
                preferred = without_reverse
        chosen = preferred[int(rng.integers(len(preferred)))]
        previous = current
        current = chosen
        route.append(current.copy())
        key = tuple(current.tolist())
        visited[key] = visited.get(key, 0) + 1
    return route + list(reversed(route[:-1]))


def _indices_to_points(indices: list[Any], arrays: dict[str, Any]) -> list[list[float]]:
    import numpy as np

    origin = np.asarray(arrays["origin_center_m"], dtype=np.float64)
    resolution = float(np.asarray(arrays["resolution_m"]).item())
    return [
        (origin + np.asarray(index, dtype=np.float64) * resolution).tolist()
        for index in indices
    ]


def main() -> int:
    args = parse_args()
    scene_usd = args.scene_usd.expanduser().resolve()
    if not scene_usd.is_file():
        raise FileNotFoundError(scene_usd)
    mesh = _load_triangle_mesh(scene_usd)
    arrays, flight_space = build_enclosed_esdf(
        mesh,
        resolution_m=args.resolution_m,
        vehicle_clearance_m=args.vehicle_clearance_m,
    )
    mask = _largest_component_mask(arrays, args.route_clearance_m)
    starts = _select_spread_indices(mask, arrays, args.agent_count, args.seed)
    routes = [
        _indices_to_points(
            _local_walk(
                start=start,
                mask=mask,
                steps=args.walk_steps,
                seed=args.seed + agent_id,
            ),
            arrays,
        )
        for agent_id, start in enumerate(starts)
    ]
    payload = {
        "schema_version": "hm3d-esdf-preview-route-sheet-v1",
        "status": "ENGINEERING_PREVIEW_ONLY",
        "scene_id": args.scene_id,
        "scene_usd": str(scene_usd),
        "scene_usd_sha256": file_sha256(scene_usd),
        "route_generation": {
            "method": "usd-triangle-mesh+coarse-3d-esdf+six-connected-retraced-walk-v1",
            "seed": args.seed,
            "resolution_m": args.resolution_m,
            "vehicle_clearance_m": args.vehicle_clearance_m,
            "route_clearance_m": args.route_clearance_m,
            "walk_steps_one_way": args.walk_steps,
            "largest_component_only": True,
        },
        "flight_space_preview": flight_space,
        "agent_count": args.agent_count,
        "routes_w_m": routes,
        "private_target_information_used": False,
        "formal_route_admission": False,
        "caveat": (
            "The route is bounded by a coarse mesh ESDF for visual review only. "
            "It has not passed physical collider, controller, or PhysX replay admission."
        ),
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output, payload)
    print(json.dumps({"route_sheet": str(output), "flight_space": flight_space}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
