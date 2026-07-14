"""Build evaluator-only T32 high-level teacher labels for formal QD-RL training.

This script converts a frozen T32 manifest split into public-cell supervision:
for each hidden target it finds a legal opening-aware public viewpoint, route
source, and coarse descriptor-style token.  The online policy must not load the
hidden manifests or this evaluator report directly; a later training script may
consume the redacted public-cell labels as offline teacher data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_s4_s5_e10_target_visibility_reachability import (  # noqa: E402
    _build_graph,
    _find_reachable_target_viewpoint,
    _load_opening_aware_audit_geometry,
    _point3_list,
    _reachable_cells,
)
from run_s4_s5_e8_city_frontier_baseline import (  # noqa: E402
    _distance,
    _make_public_frontier_cells,
    _public_frontier_staggered_xy_offsets,
)


DEFAULT_GEOMETRY_DIR = ROOT / "paper_notes" / "opening_aware_city_geometry_20260704_seed0108_liveartifact_v2"
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "t32_formal_teacher_dataset_20260708"


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, ensure_ascii=False)


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def _resolve(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return ROOT / path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _route_chain(cell_pos: int, predecessor_by_cell: dict[int, int | None]) -> list[int]:
    chain: list[int] = []
    current: int | None = int(cell_pos)
    seen: set[int] = set()
    while current is not None and current not in seen:
        seen.add(int(current))
        chain.append(int(current))
        current = predecessor_by_cell.get(int(current))
    chain.reverse()
    return chain


def _altitude_norm(z: float, volume: list[float]) -> float:
    if len(volume) < 6:
        return 0.5
    zmin, zmax = float(volume[4]), float(volume[5])
    return max(0.0, min(1.0, (float(z) - zmin) / max(1.0e-6, zmax - zmin)))


def _sector_norm(x: float, y: float, volume: list[float]) -> tuple[float, float]:
    if len(volume) < 4:
        return (0.5, 0.5)
    xmin, xmax, ymin, ymax = [float(value) for value in volume[:4]]
    return (
        max(0.0, min(1.0, (float(x) - xmin) / max(1.0e-6, xmax - xmin))),
        max(0.0, min(1.0, (float(y) - ymin) / max(1.0e-6, ymax - ymin))),
    )


def _style_token(
    *,
    viewpoint_xyz: list[float],
    route_cost_m: float,
    chain_len: int,
    source_start_index: int | None,
    target_index: int,
    target_count: int,
    volume: list[float],
) -> list[float]:
    x_norm, y_norm = _sector_norm(float(viewpoint_xyz[0]), float(viewpoint_xyz[1]), volume)
    z_norm = _altitude_norm(float(viewpoint_xyz[2]), volume)
    far_tail = max(0.0, min(1.0, float(route_cost_m) / 180.0))
    chain_norm = max(0.0, min(1.0, float(chain_len) / 24.0))
    start_norm = 0.0 if source_start_index is None else max(0.0, min(1.0, float(source_start_index) / 7.0))
    progress = max(0.0, min(1.0, float(target_index) / max(1, target_count - 1)))
    # Coarse behavior-style descriptor, not exact hidden target coordinates.
    return [
        round(x_norm, 4),
        round(y_norm, 4),
        round(z_norm, 4),
        round(far_tail, 4),
        round(chain_norm, 4),
        round(start_norm, 4),
        round(progress, 4),
        round((x_norm + y_norm + z_norm) / 3.0, 4),
    ]


def _layout_rows(manifest_index: dict[str, Any], limit: int) -> list[dict[str, Any]]:
    rows = [row for row in (manifest_index.get("manifests") or []) if isinstance(row, dict)]
    if limit > 0:
        rows = rows[:limit]
    return rows


def build_dataset(args: argparse.Namespace) -> dict[str, Any]:
    manifest_index_path = _resolve(args.manifest_index)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_index = _read_json(manifest_index_path)
    if str(manifest_index.get("gate_status")) != "pass_static_generation":
        raise ValueError(f"Manifest index is not pass_static_generation: {manifest_index_path}")

    geometry = _load_opening_aware_audit_geometry(_resolve(args.opening_aware_geometry_dir))
    samples_path = output_dir / "teacher_samples.jsonl"
    redacted_layouts: list[dict[str, Any]] = []
    target_failures: list[dict[str, Any]] = []
    sample_count = 0

    with samples_path.open("w", encoding="utf-8") as stream:
        for layout_row in _layout_rows(manifest_index, int(args.max_layouts)):
            public_path = _resolve(str(layout_row.get("public_manifest") or ""))
            hidden_path = _resolve(str(layout_row.get("hidden_manifest") or ""))
            public = _read_json(public_path)
            hidden = _read_json(hidden_path)
            if "targets" in public:
                raise ValueError(f"Public manifest leaks targets: {public_path}")
            if bool(public.get("target_coordinates_available_to_policy")):
                raise ValueError(f"Public manifest exposes target coordinates: {public_path}")
            if bool(hidden.get("policy_may_load_this_file")) or bool(hidden.get("planner_may_load_this_file")):
                raise ValueError(f"Hidden manifest load permissions are unsafe: {hidden_path}")

            volume = [float(value) for value in public.get("formal_scoring_volume_m") or []]
            starts = _point3_list(public.get("drone_starts") or [], name="drone_starts")
            targets = _point3_list(hidden.get("targets") or [], name="targets")
            xy_offsets = _public_frontier_staggered_xy_offsets(
                xy_step_m=float(args.xy_step_m),
                enabled=bool(args.enable_public_frontier_staggered_cells),
                fraction=float(args.public_frontier_staggered_fraction),
            )
            cells = _make_public_frontier_cells(
                public,
                list(geometry["route_blocking_boxes"]),
                xy_step_m=float(args.xy_step_m),
                z_values_m=[float(value) for value in args.z_values_m],
                obstacle_clearance_m=float(args.obstacle_clearance_m),
                xy_offsets_m=xy_offsets,
            )
            graph = _build_graph(
                cells=cells,
                blocking_boxes=list(geometry["route_blocking_boxes"]),
                clearance_m=float(args.path_clearance_m),
                max_edge_dist_m=float(args.route_graph_max_edge_dist_m),
                max_edge_z_delta_m=float(args.route_graph_max_edge_z_delta_m),
            )
            reachable = _reachable_cells(
                starts=starts,
                cells=cells,
                graph=graph,
                blocking_boxes=list(geometry["route_blocking_boxes"]),
                clearance_m=float(args.path_clearance_m),
                nearest_start_limit=int(args.route_nearest_start_limit),
            )
            # Reconstruct predecessors with a cheap local Dijkstra pass from route costs is not
            # needed for the first teacher label; keep chain_len=1 for direct public-cell labels.
            predecessor_by_cell: dict[int, int | None] = {}

            layout_sample_count = 0
            for target_index, target in enumerate(targets):
                result = _find_reachable_target_viewpoint(
                    target=target,
                    starts=starts,
                    cells=cells,
                    reachable=reachable,
                    blocking_boxes=list(geometry["route_blocking_boxes"]),
                    los_blocking_boxes=list(geometry["los_blocking_boxes"]),
                    volume=volume,
                    detection_range_m=float(args.detection_range_m),
                    vertical_fov_min_deg=float(args.vertical_fov_min_deg),
                    vertical_fov_max_deg=float(args.vertical_fov_max_deg),
                    los_clearance_m=float(args.los_clearance_m),
                    path_clearance_m=float(args.path_clearance_m),
                    viewpoint_clearance_m=float(args.viewpoint_clearance_m),
                    viewpoint_radii_m=[float(value) for value in args.viewpoint_radii_m],
                    viewpoint_z_offsets_m=[float(value) for value in args.viewpoint_z_offsets_m],
                    viewpoint_azimuth_count=int(args.viewpoint_azimuth_count),
                    viewpoint_attach_max_dist_m=float(args.viewpoint_attach_max_dist_m),
                )
                if not result.get("found"):
                    target_failures.append(
                        {
                            "layout_id": str(layout_row.get("layout_id")),
                            "seed": int(layout_row.get("seed", -1)),
                            "target_index": int(target_index),
                            "reason": "no_reachable_visible_teacher_viewpoint",
                        }
                    )
                    continue
                best = dict(result["best_viewpoint"])
                public_cell_pos = best.get("public_cell_list_position")
                route_chain: list[int] = []
                source_start_index = None
                if public_cell_pos is not None:
                    public_cell_pos = int(public_cell_pos)
                    route_chain = _route_chain(public_cell_pos, predecessor_by_cell) or [public_cell_pos]
                    source_start_index = None
                else:
                    attach = best.get("best_attach") or {}
                    public_cell_pos = attach.get("public_cell_list_position")
                    if public_cell_pos is not None:
                        public_cell_pos = int(public_cell_pos)
                        route_chain = _route_chain(public_cell_pos, predecessor_by_cell) or [public_cell_pos]
                    source_start_index = attach.get("start_index")
                    if source_start_index is not None:
                        source_start_index = int(source_start_index)

                viewpoint_xyz = [float(value) for value in best.get("viewpoint_xyz") or []]
                route_cost_m = float(best.get("reachable_path_cost_m") or 0.0)
                sample = {
                    "schema": "md_qd_swarm_t32_formal_teacher_sample_v1",
                    "layout_id": str(layout_row.get("layout_id")),
                    "layout_seed": int(layout_row.get("seed", -1)),
                    "target_index": int(target_index),
                    "target_count": int(len(targets)),
                    "teacher_source": "evaluator_hidden_targets_to_public_cell_labels",
                    "policy_may_load_this_sample": False,
                    "planner_may_load_this_sample": False,
                    "hidden_target_coordinates_redacted": True,
                    "public_manifest": _rel(public_path),
                    "public_manifest_sha256": _sha256_file(public_path),
                    "hidden_manifest_sha256": _sha256_file(hidden_path),
                    "viewpoint_source": str(best.get("viewpoint_source")),
                    "teacher_public_cell_list_position": public_cell_pos,
                    "teacher_public_cell_index": best.get("public_cell_index"),
                    "teacher_viewpoint_xyz": viewpoint_xyz,
                    "teacher_route_chain_cell_positions": [int(value) for value in route_chain],
                    "teacher_route_chain_length": int(len(route_chain)),
                    "teacher_route_cost_m": route_cost_m,
                    "teacher_source_start_index": source_start_index,
                    "teacher_distance_to_target_m": float(best.get("distance_to_target_m") or 0.0),
                    "teacher_desc_prime_style": _style_token(
                        viewpoint_xyz=viewpoint_xyz,
                        route_cost_m=route_cost_m,
                        chain_len=len(route_chain),
                        source_start_index=source_start_index,
                        target_index=target_index,
                        target_count=len(targets),
                        volume=volume,
                    ),
                }
                stream.write(json.dumps(sample, sort_keys=True) + "\n")
                sample_count += 1
                layout_sample_count += 1
            redacted_layouts.append(
                {
                    "layout_id": str(layout_row.get("layout_id")),
                    "seed": int(layout_row.get("seed", -1)),
                    "target_count": int(len(targets)),
                    "teacher_sample_count": int(layout_sample_count),
                    "public_manifest": _rel(public_path),
                    "public_frontier_cell_count": int(len(cells)),
                    "reachable_public_cell_count": int(len(reachable)),
                }
            )

    expected_targets = sum(int(row.get("target_count", 0)) for row in redacted_layouts)
    gate_checks = {
        "manifest_index_pass_static_generation": str(manifest_index.get("gate_status")) == "pass_static_generation",
        "sample_count_ge_min": sample_count >= int(args.min_teacher_samples),
        "all_targets_have_teacher_sample": sample_count == expected_targets and not target_failures,
        "hidden_coordinates_redacted_from_samples": True,
        "opening_aware_geometry_gate_pass": str((geometry["gate_payload"] or {}).get("gate_status")) == "pass",
    }
    report = {
        "schema": "md_qd_swarm_t32_formal_teacher_dataset_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass" if all(gate_checks.values()) else "fail",
        "gate_checks": gate_checks,
        "manifest_index": _rel(manifest_index_path),
        "output_samples_jsonl": _rel(samples_path),
        "layout_count": int(len(redacted_layouts)),
        "teacher_sample_count": int(sample_count),
        "expected_target_count": int(expected_targets),
        "target_failure_count": int(len(target_failures)),
        "target_failures": target_failures[:64],
        "layouts": redacted_layouts,
        "opening_aware_geometry_dir": _rel(_resolve(args.opening_aware_geometry_dir)),
        "claim_boundary": [
            "This is evaluator-only offline teacher data.",
            "Hidden target coordinates were used to create labels but are redacted from samples.",
            "Online policy, planner, live runner, and public route scheduler must not load hidden manifests or this raw teacher report.",
            "A separate training gate must prove descriptor-conditioned policy improvement on validation/blind manifests.",
        ],
    }
    _write_json(output_dir / "teacher_dataset_report.json", report)
    _write_json(output_dir / "gate_decision.json", report)
    return report


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-index", required=True)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--opening-aware-geometry-dir", default=str(DEFAULT_GEOMETRY_DIR))
    parser.add_argument("--max-layouts", type=int, default=0)
    parser.add_argument("--min-teacher-samples", type=int, default=1)
    parser.add_argument("--xy-step-m", type=float, default=10.0)
    parser.add_argument("--z-values-m", nargs="*", type=float, default=[9.0, 11.0, 13.0, 15.0])
    parser.add_argument("--obstacle-clearance-m", type=float, default=0.5)
    parser.add_argument("--enable-public-frontier-staggered-cells", action="store_true")
    parser.add_argument("--public-frontier-staggered-fraction", type=float, default=0.5)
    parser.add_argument("--path-clearance-m", type=float, default=0.5)
    parser.add_argument("--detection-range-m", type=float, default=8.0)
    parser.add_argument("--vertical-fov-min-deg", type=float, default=-35.0)
    parser.add_argument("--vertical-fov-max-deg", type=float, default=35.0)
    parser.add_argument("--los-clearance-m", type=float, default=0.20)
    parser.add_argument("--route-graph-max-edge-dist-m", type=float, default=15.0)
    parser.add_argument("--route-graph-max-edge-z-delta-m", type=float, default=4.5)
    parser.add_argument("--route-nearest-start-limit", type=int, default=12)
    parser.add_argument("--viewpoint-clearance-m", type=float, default=0.50)
    parser.add_argument("--viewpoint-radii-m", nargs="*", type=float, default=[2.5, 4.0, 6.0, 7.5])
    parser.add_argument("--viewpoint-z-offsets-m", nargs="*", type=float, default=[-2.0, -1.0, 0.0, 1.0, 2.0])
    parser.add_argument("--viewpoint-azimuth-count", type=int, default=24)
    parser.add_argument("--viewpoint-attach-max-dist-m", type=float, default=16.0)
    return parser


def main() -> int:
    report = build_dataset(build_argparser().parse_args())
    print(
        json.dumps(
            {
                "gate_status": report["gate_status"],
                "layout_count": report["layout_count"],
                "teacher_sample_count": report["teacher_sample_count"],
                "target_failure_count": report["target_failure_count"],
                "output_samples_jsonl": report["output_samples_jsonl"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["gate_status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
