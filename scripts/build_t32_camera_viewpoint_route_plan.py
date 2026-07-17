"""Build a frozen public default/survey fleet ViewPose plan for C3 v3.

The builder reads only the admitted City-Lite geometry, live parser defaults,
and a coverage contract derived from a passed real TiledCamera U10 calibration.
It runs *before* any hidden target manifest is sampled.  Its output is a
pre-registered input to both the sparse-3D target sampler and the future
forced action executor; it is not a label or a method-comparison result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for directory in (ROOT, SCRIPTS):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import build_t32_city_lite_runtime_admission as admission  # noqa: E402
import build_t32_camera_viewpoint_coverage_contract as coverage_builder  # noqa: E402
import derive_t32_rivermark_city_lite as city_lite  # noqa: E402
import t32_city_lite_legal_free_space_targets as target_geometry  # noqa: E402
from method.t32_qd_rl.camera_viewpoint_coverage import (  # noqa: E402
    PublicCameraViewpointCoverageContract,
)
from method.t32_qd_rl.camera_viewpoint_plan import build_fleet_viewpoint_plan  # noqa: E402


SCHEMA = "md_qd_swarm_t32_camera_semantic_fleet_viewpoint_plan_build_v1"
MIN_OFF_DEFAULT_ENDPOINT_DISTANCE_M = 12.0


class PlanBuildError(ValueError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise PlanBuildError(f"missing source-bound input: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PlanBuildError(f"invalid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise PlanBuildError(f"JSON object required: {path}")
    return value


def _distance(left: tuple[float, float, float], right: tuple[float, float, float]) -> float:
    return math.sqrt(sum((float(left[index]) - float(right[index])) ** 2 for index in range(3)))


def _clear_segment(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    *,
    boxes: list[dict[str, Any]],
    clearance_m: float,
) -> bool:
    return not any(
        target_geometry._segment_hits_inflated(
            start, end, box, xy=float(clearance_m), z=float(clearance_m)
        )
        for box in boxes
    )


def _index_for_xyz(
    point: list[float], public_cells: list[tuple[float, float, float]]
) -> int:
    matches = [
        index for index, candidate in enumerate(public_cells)
        if _distance(tuple(float(value) for value in point[:3]), candidate) <= 1.0e-6
    ]
    if len(matches) != 1:
        raise PlanBuildError("canonical fixed-default route does not map uniquely to public cells")
    return int(matches[0])


def _choose_off_default_routes(
    *,
    starts: list[tuple[float, float, float]],
    public_cells: list[tuple[float, float, float]],
    default_cells: list[int],
    boxes: list[dict[str, Any]],
    clearance_m: float,
    minimum_distance_m: float,
) -> tuple[list[list[int]], dict[str, Any]]:
    """Greedily allocate direct-clear, far-spread survey view cells.

    This deliberately knows nothing about targets.  The objective is a public
    geometric maximin score over distance from fixed-default endpoints and
    previously assigned survey cells; line clearance is checked against the
    same City-Lite obstacle boxes used for target legality.
    """

    chosen: list[int] = []
    candidate_counts: list[int] = []
    for agent_id, start in enumerate(starts):
        viable = [
            cell_id
            for cell_id, point in enumerate(public_cells)
            if cell_id not in set(default_cells)
            and _clear_segment(start, point, boxes=boxes, clearance_m=float(clearance_m))
            and min(_distance(point, public_cells[default]) for default in default_cells)
            >= float(minimum_distance_m)
        ]
        candidate_counts.append(len(viable))
        if not viable:
            raise PlanBuildError(
                f"agent {agent_id} has no public direct-clear off-default survey viewpoint"
            )
        ranked = sorted(
            viable,
            key=lambda cell_id: (
                min(_distance(public_cells[cell_id], public_cells[default]) for default in default_cells),
                min((_distance(public_cells[cell_id], public_cells[prior]) for prior in chosen), default=float("inf")),
                _distance(public_cells[cell_id], start),
                -int(cell_id),
            ),
            reverse=True,
        )
        selected = int(ranked[0])
        chosen.append(selected)
    if len(set(chosen)) != len(chosen):
        raise PlanBuildError("public survey allocation collapsed multiple agents to one viewpoint")
    return [[int(cell)] for cell in chosen], {
        "selection": "public_direct_clear_greedy_maximin_off_default_viewpoints_v1",
        "minimum_off_default_endpoint_distance_m": float(minimum_distance_m),
        "candidate_count_by_agent": candidate_counts,
        "selected_cell_positions": chosen,
        "target_coordinates_or_outcomes_consumed": False,
    }


def build(
    *,
    scene_contract_path: Path,
    coverage_contract_path: Path,
    calibration_result_path: Path,
    dwell_camera_frames: int,
) -> dict[str, Any]:
    scene_contract_path = scene_contract_path.resolve()
    coverage_contract_path = coverage_contract_path.resolve()
    calibration_result_path = calibration_result_path.resolve()
    scene = city_lite.validate_contract(scene_contract_path)
    if scene.get("gate_status") != "pass_city_lite_static_construction":
        raise PlanBuildError("City-Lite scene contract is not admitted")
    expected_coverage = coverage_builder.build(calibration_result=calibration_result_path)
    supplied_coverage = _read(coverage_contract_path)
    if supplied_coverage != expected_coverage:
        raise PlanBuildError("coverage contract is not exactly derived from the passed U10 calibration")
    coverage = PublicCameraViewpointCoverageContract.from_mapping(supplied_coverage)
    geometry = admission._mission_geometry(scene)
    final_usd = Path(
        str(dict(dict(scene.get("outputs") or {}).get("final_combined_usd") or {}).get("path") or "")
    ).resolve()
    if not final_usd.is_file():
        raise PlanBuildError("admitted City-Lite USD is missing")
    safety = target_geometry._parser_defaults()
    boxes, _ = target_geometry._obstacle_boxes(final_usd=final_usd, geometry=geometry)
    public_cells, planned_default = target_geometry._canonical_public_sensor_poses(
        geometry=geometry, boxes=boxes, safety=safety
    )
    starts = [tuple(float(value) for value in row[:3]) for row in list(geometry.get("drone_starts") or [])]
    if len(starts) != 8:
        raise PlanBuildError("City-Lite must contain eight public drone starts")
    default_routes_xyz = list(planned_default.get("routes") or [])
    if len(default_routes_xyz) != 8 or any(len(route) != 2 for route in default_routes_xyz):
        raise PlanBuildError("canonical fixed-default public route is incomplete")
    default_cells = [_index_for_xyz(list(route[1]), public_cells) for route in default_routes_xyz]
    fixed_routes = [[cell] for cell in default_cells]
    survey_routes, selection = _choose_off_default_routes(
        starts=starts,
        public_cells=public_cells,
        default_cells=default_cells,
        boxes=boxes,
        clearance_m=float(safety["route_clearance_m"]),
        minimum_distance_m=MIN_OFF_DEFAULT_ENDPOINT_DISTANCE_M,
    )
    plan = build_fleet_viewpoint_plan(
        public_cell_xyz=public_cells,
        agent_start_xyz=starts,
        fixed_default_route_cells_by_agent=fixed_routes,
        off_default_survey_route_cells_by_agent=survey_routes,
        dwell_camera_frames=int(dwell_camera_frames),
        scene_contract=_binding(scene_contract_path),
        runner=_binding(target_geometry.RUNNER),
        coverage_contract={**supplied_coverage, "contract_hash": coverage.contract_hash},
        generation={
            "schema": SCHEMA,
            "scene_id": city_lite.SCENE_ID,
            "default_source": dict(planned_default.get("contract") or {}),
            "survey_source": selection,
            "target_coordinates_or_outcomes_consumed": False,
        },
        camera_mount_offset_body_m=coverage.camera_mount_offset_body_m,
        camera_optical_yaw_offset_deg=float(coverage.camera_optical_yaw_offset_deg),
    )
    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-contract", type=Path, required=True)
    parser.add_argument("--coverage-contract", type=Path, required=True)
    parser.add_argument("--calibration-result", type=Path, required=True)
    parser.add_argument("--dwell-camera-frames", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        output = args.output.resolve()
        if output.exists() or not output.is_relative_to(ROOT):
            raise PlanBuildError("output must be a fresh project-local file")
        payload = build(
            scene_contract_path=args.scene_contract,
            coverage_contract_path=args.coverage_contract,
            calibration_result_path=args.calibration_result,
            dwell_camera_frames=int(args.dwell_camera_frames),
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"result": "pass", "output": str(output), "plan_sha256": payload["fleet_viewpoint_plan_sha256"]}))
        return 0
    except (PlanBuildError, OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    raise SystemExit(main())
