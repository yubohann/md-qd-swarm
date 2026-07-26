"""Scan the project-owned City-Lite adapter into a non-admitted artifact.

This tool is intentionally Isaac-only.  It reads the static scene selected by
``md_qd_swarm.citylite_adapter`` and never imports an external benchmark or run
dataset.  The result remains ``formal=false`` until the full resolved USD layer
closure, ViewPose convergence, and downstream N1-N5 gates are admitted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_SCAN_SCHEMA = "md-qd-swarm.native-geometry-scan.v1"
_FAILURE_SCHEMA = "md-qd-swarm.native-geometry-scan-failure.v1"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="native-geometry-scan")
    parser.add_argument(
        "--scene-contract",
        type=Path,
        default=Path("examples/citylite_native_adapter_v1.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("debug/native_runs/geometry/geometry_scan.json"),
    )
    parser.add_argument(
        "--bounds",
        type=float,
        nargs=6,
        metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
        default=None,
        help="optional assertion of the contract's flight bounds in world metres",
    )
    parser.add_argument("--voxel-resolution-m", type=float, default=0.5)
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    return parser


def _box_overlap(
    minimum_a: Sequence[float],
    maximum_a: Sequence[float],
    minimum_b: Sequence[float],
    maximum_b: Sequence[float],
) -> bool:
    return all(
        float(minimum_a[axis]) <= float(maximum_b[axis])
        and float(maximum_a[axis]) >= float(minimum_b[axis])
        for axis in range(3)
    )


def _triangulate(
    points: Sequence[Sequence[float]],
    face_counts: Sequence[int],
    face_indices: Sequence[int],
    transform: Any,
    gf: Any,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    offset = 0
    for count_raw in face_counts:
        count = int(count_raw)
        if count < 3 or offset + count > len(face_indices):
            raise RuntimeError("USD mesh has an invalid face-index stream")
        local: list[int] = []
        for index in face_indices[offset : offset + count]:
            point_index = int(index)
            if point_index < 0 or point_index >= len(points):
                raise RuntimeError("USD mesh face references an invalid point")
            transformed = transform.Transform(gf.Vec3d(*points[point_index]))
            local.append(len(vertices))
            vertices.append(tuple(float(transformed[axis]) for axis in range(3)))
        for triangle in range(1, count - 1):
            faces.append((local[0], local[triangle], local[triangle + 1]))
        offset += count
    if offset != len(face_indices):
        raise RuntimeError("USD mesh has trailing face indices")
    return vertices, faces


def _cube_geometry(prim: Any, xform_cache: Any, usd_geom: Any, gf: Any) -> tuple[
    list[tuple[float, float, float]], list[tuple[int, int, int]]
]:
    cube = usd_geom.Cube(prim)
    size = float(cube.GetSizeAttr().Get())
    if not math.isfinite(size) or size <= 0.0:
        raise RuntimeError(f"USD Cube has an invalid size: {prim.GetPath()}")
    half = size * 0.5
    local = [
        (-half, -half, -half),
        (half, -half, -half),
        (half, half, -half),
        (-half, half, -half),
        (-half, -half, half),
        (half, -half, half),
        (half, half, half),
        (-half, half, half),
    ]
    transform = xform_cache.GetLocalToWorldTransform(prim)
    vertices = [
        tuple(float(value) for value in transform.Transform(gf.Vec3d(*point)))
        for point in local
    ]
    faces = [
        (0, 1, 2),
        (0, 2, 3),
        (4, 6, 5),
        (4, 7, 6),
        (0, 4, 5),
        (0, 5, 1),
        (1, 5, 6),
        (1, 6, 2),
        (2, 6, 7),
        (2, 7, 3),
        (3, 7, 4),
        (3, 4, 0),
    ]
    return vertices, faces


def _mesh_hash(
    path: str,
    vertices: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
) -> str:
    digest = hashlib.sha256()
    digest.update(path.encode("utf-8"))
    for vertex in vertices:
        digest.update(
            json.dumps([float(value) for value in vertex], separators=(",", ":")).encode()
        )
    for face in faces:
        digest.update(
            json.dumps([int(value) for value in face], separators=(",", ":")).encode()
        )
    return digest.hexdigest()


def _domain_meshes(
    stage: Any,
    domain: Any,
    xform_cache: Any,
    usd_geom: Any,
    gf: Any,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]], list[str]]:
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    source_paths: list[str] = []
    domain_minimum, domain_maximum = domain.minimum, domain.maximum
    root = stage.GetPrimAtPath(domain.source_prim)
    if not root.IsValid() or not root.IsActive():
        raise RuntimeError(f"support-domain prim is not active: {domain.source_prim}")
    # ``Prim.GetDescendants`` has triggered a native Kit abort on this City-Lite
    # reference in Isaac Sim 5.1.  The stage iterator is the supported path
    # used by the benchmark composition audit and avoids that binding bug.
    root_path = str(root.GetPath())
    candidates = [
        prim
        for prim in stage.Traverse()
        if (path := str(prim.GetPath())) == root_path
        or path.startswith(root_path + "/")
    ]
    for prim in candidates:
        path = str(prim.GetPath())
        active = prim.IsActive()
        if not active:
            continue
        is_mesh = prim.IsA(usd_geom.Mesh)
        is_cube = prim.IsA(usd_geom.Cube)
        if not (is_mesh or is_cube):
            continue
        if is_cube:
            mesh_vertices, mesh_faces = _cube_geometry(prim, xform_cache, usd_geom, gf)
        else:
            mesh = usd_geom.Mesh(prim)
            points = mesh.GetPointsAttr().Get()
            counts = mesh.GetFaceVertexCountsAttr().Get()
            indices = mesh.GetFaceVertexIndicesAttr().Get()
            if not points or not counts or not indices:
                continue
            mesh_vertices, mesh_faces = _triangulate(
                points,
                counts,
                indices,
                xform_cache.GetLocalToWorldTransform(prim),
                gf,
            )
            mesh_minimum = tuple(min(vertex[axis] for vertex in mesh_vertices) for axis in range(3))
            mesh_maximum = tuple(max(vertex[axis] for vertex in mesh_vertices) for axis in range(3))
            if not _box_overlap(domain_minimum, domain_maximum, mesh_minimum, mesh_maximum):
                continue
        base = len(vertices)
        vertices.extend(mesh_vertices)
        faces.extend((a + base, b + base, c + base) for a, b, c in mesh_faces)
        source_paths.append(path)
    return vertices, faces, sorted(set(source_paths))


def _voxel_metrics(
    vertices: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
    minimum: Sequence[float],
    maximum: Sequence[float],
    resolution_m: float,
) -> dict[str, Any]:
    """Compute bounded surface occupancy directly from native triangles.

    Isaac's imported City-Lite meshes include open, sub-resolution facade
    sheets.  Calling a third-party solid-fill voxelizer on those meshes can
    abort Kit, so this scanner samples triangle surfaces into the finite domain
    grid.  It is conservative native mesh evidence, not a claim of solid fill.
    """

    if not vertices or not faces:
        raise RuntimeError("support domain has no triangle mesh")
    lower = tuple(float(value) for value in minimum)
    upper = tuple(float(value) for value in maximum)
    if any(lower[axis] >= upper[axis] for axis in range(3)):
        raise RuntimeError("support domain bounds must have positive volume")
    grid_shape = [
        max(1, int(math.ceil((upper[axis] - lower[axis]) / resolution_m)))
        for axis in range(3)
    ]
    grid_count = math.prod(grid_shape)
    max_grid_count = 2_000_000
    if grid_count > max_grid_count:
        raise RuntimeError(
            "support domain voxel grid exceeds bounded scan capacity: "
            f"{grid_shape} ({grid_count} > {max_grid_count})"
        )

    def voxel_index(point: Sequence[float]) -> tuple[int, int, int] | None:
        indices: list[int] = []
        for axis in range(3):
            coordinate = float(point[axis])
            if not math.isfinite(coordinate):
                raise RuntimeError("native mesh contains a non-finite vertex")
            if coordinate < lower[axis] - 1e-9 or coordinate > upper[axis] + 1e-9:
                return None
            index = int(math.floor((coordinate - lower[axis]) / resolution_m))
            indices.append(max(0, min(grid_shape[axis] - 1, index)))
        return tuple(indices)  # type: ignore[return-value]

    occupied_voxels: set[tuple[int, int, int]] = set()
    for face in faces:
        if len(face) != 3:
            raise RuntimeError("native mesh faces must be triangles")
        try:
            p0, p1, p2 = (vertices[int(index)] for index in face)
        except (IndexError, TypeError, ValueError) as exc:
            raise RuntimeError("native mesh face references an invalid vertex") from exc
        steps = max(
            1,
            int(
                math.ceil(
                    max(math.dist(p0, p1), math.dist(p1, p2), math.dist(p2, p0))
                    / resolution_m
                )
            ),
        )
        if steps > 4096:
            raise RuntimeError("native mesh triangle exceeds bounded voxel sampling capacity")
        for start, end in ((p0, p1), (p1, p2), (p2, p0)):
            for sample in range(steps + 1):
                fraction = sample / steps
                point = tuple(
                    (1.0 - fraction) * float(start[axis])
                    + fraction * float(end[axis])
                    for axis in range(3)
                )
                index = voxel_index(point)
                if index is not None:
                    occupied_voxels.add(index)
        centroid = tuple(
            (float(p0[axis]) + float(p1[axis]) + float(p2[axis])) / 3.0
            for axis in range(3)
        )
        index = voxel_index(centroid)
        if index is not None:
            occupied_voxels.add(index)
    occupied = len(occupied_voxels)
    if occupied == 0:
        raise RuntimeError("support domain voxelization produced no occupied voxels")
    return {
        "voxel_resolution_m": resolution_m,
        "voxel_grid_shape": grid_shape,
        "occupied_voxel_count": occupied,
        "occupied_voxel_indices": [list(index) for index in sorted(occupied_voxels)],
        "voxel_grid_count": grid_count,
        "occupancy_fraction": occupied / grid_count,
        "watertight": False,
        "voxelization": "native_triangle_surface_sampling_clipped_to_domain",
    }


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _failure_payload(exc: Exception) -> dict[str, Any]:
    return {
        "schema": _FAILURE_SCHEMA,
        "status": "failed",
        "formal": False,
        "error_type": type(exc).__name__,
        "error": str(exc),
    }


def _artifact_exit_code(path: Path) -> tuple[int, str]:
    """Derive command success from a fresh worker artifact, not Kit shutdown."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return 1, f"native worker produced no readable artifact: {exc}"
    if not isinstance(payload, Mapping):
        return 1, "native worker artifact must be a JSON object"
    if payload.get("schema") == _FAILURE_SCHEMA or payload.get("status") == "failed":
        return 1, str(payload.get("error", "native worker reported failure"))
    domains = payload.get("domains")
    scan_sha256 = payload.get("scan_sha256")
    if (
        payload.get("schema") != _SCAN_SCHEMA
        or not isinstance(domains, list)
        or not domains
        or not isinstance(scan_sha256, str)
        or len(scan_sha256) != 64
    ):
        return 1, "native worker artifact is incomplete or has the wrong schema"
    return 0, ""


def _run_supervised(raw_argv: Sequence[str], output_path: Path) -> int:
    """Keep an Isaac-free parent alive to enforce artifact and exit semantics."""

    worker_argv = [argument for argument in raw_argv if argument != "--_worker"]
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), *worker_argv, "--_worker"],
        check=False,
    )
    artifact_code, artifact_error = _artifact_exit_code(output_path)
    if completed.returncode != 0 or artifact_code != 0:
        print(
            json.dumps(
                {
                    "status": "failed",
                    "worker_exit_code": completed.returncode,
                    "error": artifact_error or "native worker exited non-zero",
                }
            ),
            flush=True,
        )
        return 1
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "status": "scanned",
                "domain_count": len(payload["domains"]),
                "formal": False,
                "scan_sha256": payload["scan_sha256"],
            }
        ),
        flush=True,
    )
    return 0


def _scan(args: argparse.Namespace) -> dict[str, Any]:
    from md_qd_swarm.citylite_adapter import (
        activate_local_isaaclab_source,
        committed_source_state,
        compose_project_citylite_stage,
        extract_project_structural_aabbs,
        resolve_project_citylite_authority,
    )

    authority = resolve_project_citylite_authority(args.scene_contract)
    source_state = committed_source_state(Path(__file__))
    if args.bounds is not None:
        asserted_bounds = (
            (float(args.bounds[0]), float(args.bounds[2]), float(args.bounds[4])),
            (float(args.bounds[1]), float(args.bounds[3]), float(args.bounds[5])),
        )
        if asserted_bounds != (authority.flight_minimum, authority.flight_maximum):
            raise RuntimeError("--bounds must exactly match the project City-Lite contract")
    activate_local_isaaclab_source()
    from isaaclab.app import AppLauncher

    launcher = AppLauncher({"headless": bool(args.headless)})
    app = launcher.app
    print("native-geometry-scan: app-ready", flush=True)
    try:
        import omni.usd
        from pxr import Gf, Usd, UsdGeom

        omni.usd.get_context().new_stage()
        print("native-geometry-scan: stage-ready", flush=True)
        stage, static_evidence = compose_project_citylite_stage(authority)
        print("native-geometry-scan: city-composed", flush=True)
        domains = extract_project_structural_aabbs(stage, authority)
        print(f"native-geometry-scan: domains={len(domains)}", flush=True)
        xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        resolution = float(args.voxel_resolution_m)
        if not math.isfinite(resolution) or resolution <= 0.0:
            raise RuntimeError("voxel resolution must be finite and positive")
        domain_rows: list[dict[str, Any]] = []
        for index, domain in enumerate(domains):
            print(f"native-geometry-scan: domain={index} path={domain.source_prim}", flush=True)
            vertices, faces, source_paths = _domain_meshes(
                stage, domain, xform_cache, UsdGeom, Gf
            )
            print(
                "native-geometry-scan: "
                f"mesh domain={index} vertices={len(vertices)} faces={len(faces)}",
                flush=True,
            )
            metrics = _voxel_metrics(
                vertices, faces, domain.minimum, domain.maximum, resolution
            )
            domain_rows.append(
                {
                    "domain_id": f"native-domain-{index:04d}",
                    "structure_type": domain.category,
                    "aabb": {
                        "min": list(domain.minimum),
                        "max": list(domain.maximum),
                        "path": domain.source_prim,
                        "source_kind": domain.category,
                    },
                    "occupancy_fraction": metrics["occupancy_fraction"],
                    "voxel_resolution_m": metrics["voxel_resolution_m"],
                    "voxel_grid_shape": metrics["voxel_grid_shape"],
                    "occupied_voxel_count": metrics["occupied_voxel_count"],
                    "occupied_voxel_indices": metrics["occupied_voxel_indices"],
                    "voxel_grid_count": metrics["voxel_grid_count"],
                    "watertight": metrics["watertight"],
                    "voxelization": metrics["voxelization"],
                    "mesh_prim_count": len(source_paths),
                    "mesh_prim_paths": source_paths,
                    "mesh_sha256": _mesh_hash(domain.source_prim, vertices, faces),
                }
            )
        bounds = (
            authority.flight_minimum[0],
            authority.flight_maximum[0],
            authority.flight_minimum[1],
            authority.flight_maximum[1],
            authority.flight_minimum[2],
            authority.flight_maximum[2],
        )
        if bounds[0] >= bounds[1] or bounds[2] >= bounds[3] or bounds[4] >= bounds[5]:
            raise RuntimeError("native flight bounds must have positive volume")
        box = {
            "min": [bounds[0], bounds[2], bounds[4]],
            "max": [bounds[1], bounds[3], bounds[5]],
            "path": "/World/NativeFlightVolume",
            "source_kind": "native_flight_volume",
        }
        payload: dict[str, Any] = {
            "schema": _SCAN_SCHEMA,
            **source_state,
            # This scanner intentionally does not claim collider raycast or
            # rendered-depth evidence; those belong to the N1 sweep artifact.
            "geometry_evidence_kind": "native-mesh-voxel-v1",
            "scene_id": authority.scene_id,
            "scene_content_sha256": authority.scene_content_sha256,
            "generator_version": "project-native-geometry-scan-v3",
            "conditioning_dependencies": ["frozen_scene", "seed-independent-geometry"],
            "bounds": box,
            "protected_boxes": [row["aabb"] for row in domain_rows],
            "domains": domain_rows,
            "stage_evidence": {
                "active_static_prim_count": static_evidence["active_static_prim_count"],
                "native_collision_count": static_evidence["native_collision_count"],
                "mesh_domain_count": len(domain_rows),
                "composition_diagnostic_count": static_evidence[
                    "composition_diagnostic_count"
                ],
                "neutral_material_policy_gprim_count": static_evidence[
                    "neutral_material_policy_gprim_count"
                ],
                "static_gprim_missing_material_binding_count": static_evidence[
                    "static_gprim_missing_material_binding_count"
                ],
                "excluded_world_material_target_count": static_evidence[
                    "excluded_world_material_target_count"
                ],
                "approved_static_local_look_target_count": static_evidence[
                    "approved_static_local_look_target_count"
                ],
                "unexpected_missing_material_target_count": static_evidence[
                    "unexpected_missing_material_target_count"
                ],
                "static_gprim_rebound_to_project_material_count": static_evidence[
                    "static_gprim_rebound_to_project_material_count"
                ],
                "static_gprim_unresolved_material_binding_count": static_evidence[
                    "static_gprim_unresolved_material_binding_count"
                ],
                "adapter_contract_sha256": authority.contract_sha256,
                "formal_admission": False,
            },
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
        payload["scan_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
        # Persist before closing Kit.  On some Isaac/Windows combinations the
        # application shutdown path terminates the interpreter before control
        # returns to ``main``.
        print("native-geometry-scan: payload-ready", flush=True)
        _write(args.output, payload)
        print(f"native-geometry-scan: artifact-written={args.output}", flush=True)
        return payload
    except Exception as exc:
        failure = _failure_payload(exc)
        try:
            _write(args.output, failure)
            print(f"native-geometry-scan: failure-written={args.output}", flush=True)
        except Exception as write_error:
            print(
                f"native-geometry-scan: failure-write-error={write_error}",
                flush=True,
            )
        print(
            "native-geometry-scan: "
            f"scan-error-before-close={type(exc).__name__}: {exc}",
            flush=True,
        )
        raise
    finally:
        app.close()


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = _parser().parse_args(raw_argv)
    output_path: Path | None = None
    try:
        from md_qd_swarm.citylite_adapter import resolve_artifact_path

        output_path = resolve_artifact_path(args.output)
        args.output = output_path
        if not args._worker:
            return _run_supervised(raw_argv, output_path)
        payload = _scan(args)
        _write(args.output, payload)
        print(
            json.dumps(
                {
                    "status": "scanned",
                    "domain_count": len(payload["domains"]),
                    "formal": False,
                    "scan_sha256": payload["scan_sha256"],
                }
            ),
            flush=True,
        )
        return 0
    except Exception as exc:
        failure = _failure_payload(exc)
        if output_path is not None:
            try:
                _write(output_path, failure)
            except Exception as write_error:
                print(
                    json.dumps(
                        {"status": "failure-artifact-error", "error": str(write_error)}
                    ),
                    flush=True,
                )
        print(json.dumps({"status": "failed", "error": str(exc)}), flush=True)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
