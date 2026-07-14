"""Audit an exported Rivermark layout USD against its immutable MapSpec.

Run this through IsaacLab Python after the layout scene builder exports a USDA.
It verifies final-stage collision-proxy world bounds only. Live physics, target
legality, trajectory, and visual non-interpenetration remain separate gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LAYOUT_ROOT = ROOT / "paper_notes" / "t32_rivermark_layout_family_20260712" / "layouts"
DEFAULT_SCENE_ROOT = ROOT / "isaaclab_high_fidelity_scenes"
RIVERMARK_REFERENCE_SCORING_EXTENT_M = (92.0, 92.0)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def _default_scene_usda(layout_id: str) -> Path:
    title = f"hi_fi_search_rescue_rivermark_layout_{layout_id.lower()}"
    return DEFAULT_SCENE_ROOT / title / f"{title}.usda"


def _bounds(minimum: Any, maximum: Any) -> dict[str, list[float]]:
    return {
        "min": [float(minimum[index]) for index in range(3)],
        "max": [float(maximum[index]) for index in range(3)],
    }


def _finite_nonempty_bounds(bounds: dict[str, list[float]]) -> bool:
    values = [float(value) for bound in ("min", "max") for value in bounds[bound]]
    extents = [bounds["max"][axis] - bounds["min"][axis] for axis in range(3)]
    return all(math.isfinite(value) for value in values) and all(float(value) > 0.05 for value in extents)


def _xy_overlap_fraction(reference: dict[str, list[float]], observed: dict[str, list[float]]) -> float:
    overlap_x = max(0.0, min(reference["max"][0], observed["max"][0]) - max(reference["min"][0], observed["min"][0]))
    overlap_y = max(0.0, min(reference["max"][1], observed["max"][1]) - max(reference["min"][1], observed["min"][1]))
    reference_area = max(1.0e-9, (reference["max"][0] - reference["min"][0]) * (reference["max"][1] - reference["min"][1]))
    return float((overlap_x * overlap_y) / reference_area)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-id", choices=tuple(f"L{index}" for index in range(10)), required=True)
    parser.add_argument("--layout-json", type=Path)
    parser.add_argument("--scene-usda", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tolerance-m", type=float, default=0.05)
    args = parser.parse_args()
    layout_path = (args.layout_json or DEFAULT_LAYOUT_ROOT / f"{args.layout_id}.json").resolve()
    scene_path = (args.scene_usda or _default_scene_usda(args.layout_id)).resolve()
    output_path = (
        args.output
        or layout_path.parent.parent / f"{args.layout_id}_final_stage_collision_bounds_audit.json"
    ).resolve()
    errors: list[str] = []
    if not layout_path.is_file():
        errors.append(f"layout MapSpec is missing: {layout_path}")
    if not scene_path.is_file():
        errors.append(f"exported scene USDA is missing: {scene_path}")
    if errors:
        payload = {
            "schema": "md_qd_swarm_t32_rivermark_layout_stage_audit_v1",
            "layout_id": args.layout_id,
            "errors": errors,
            "final_stage_bounds_extracted": False,
            "live_ready": False,
            "gate_status": "fail_final_stage_collision_bounds_audit",
        }
        _write_json(output_path, payload)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 2
    simulation_app = None
    try:
        # IsaacLab's lightweight ``-p`` wrapper does not expose pxr until the
        # Isaac Sim runtime initializes. This audit opens no physics episode.
        from isaacsim import SimulationApp  # type: ignore[import-not-found]

        simulation_app = SimulationApp({"headless": True})
        from pxr import Usd, UsdGeom  # type: ignore[import-not-found]
    except (ImportError, RuntimeError) as exc:
        payload = {
            "schema": "md_qd_swarm_t32_rivermark_layout_stage_audit_v1",
            "layout_id": args.layout_id,
            "errors": [f"pxr unavailable; run through IsaacLab Python: {exc}"],
            "final_stage_bounds_extracted": False,
            "live_ready": False,
            "gate_status": "fail_final_stage_collision_bounds_audit",
        }
        _write_json(output_path, payload)
        print(json.dumps(payload, indent=2, sort_keys=True))
        if simulation_app is not None:
            simulation_app.close()
        return 2

    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    if str(layout.get("layout_id")) != args.layout_id:
        errors.append("layout ID differs from MapSpec")
    stage = Usd.Stage.Open(str(scene_path))
    if stage is None:
        errors.append("USD stage could not be opened")
    rows: list[dict[str, Any]] = []
    visual_rows: list[dict[str, Any]] = []
    if stage is not None:
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        tolerance = float(args.tolerance_m)
        for building in layout.get("buildings") or []:
            building_id = str(building.get("building_id") or "")
            prim_path = f"/World/RivermarkLayout/CollisionProxies/{building_id}_aabb"
            prim = stage.GetPrimAtPath(prim_path)
            row: dict[str, Any] = {"building_id": building_id, "prim_path": prim_path}
            if not prim or not prim.IsValid():
                row["errors"] = ["collision proxy prim missing"]
                errors.append(f"{building_id}: collision proxy prim missing")
                rows.append(row)
                continue
            bbox = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            observed = _bounds(bbox.GetMin(), bbox.GetMax())
            aabb = [float(value) for value in building["aabb_xyxy_m"]]
            expected = {
                "min": [aabb[0], aabb[2], 0.0],
                "max": [aabb[1], aabb[3], float(building["height_m"])],
            }
            deltas = [
                abs(observed[bound][axis] - expected[bound][axis])
                for bound in ("min", "max")
                for axis in range(3)
            ]
            row.update({
                "expected_world_bounds_m": expected,
                "observed_world_bounds_m": observed,
                "maximum_abs_delta_m": max(deltas),
                "passed": max(deltas) <= tolerance,
            })
            if not row["passed"]:
                errors.append(f"{building_id}: proxy bound mismatch exceeds {tolerance} m")
            rows.append(row)
            visual_path = f"/World/RivermarkLayout/VisualBuildings/{building_id}"
            visual_prim = stage.GetPrimAtPath(visual_path)
            visual_row: dict[str, Any] = {"building_id": building_id, "prim_path": visual_path}
            if not visual_prim or not visual_prim.IsValid():
                visual_row["errors"] = ["visual building reference prim missing"]
                errors.append(f"{building_id}: visual building reference prim missing")
                visual_rows.append(visual_row)
                continue
            visual_bbox = cache.ComputeWorldBound(visual_prim).ComputeAlignedRange()
            observed_visual = _bounds(visual_bbox.GetMin(), visual_bbox.GetMax())
            proxy_extents = [expected["max"][axis] - expected["min"][axis] for axis in range(3)]
            visual_extents = [observed_visual["max"][axis] - observed_visual["min"][axis] for axis in range(3)]
            extent_ratios = [
                float(visual_extents[axis] / max(proxy_extents[axis], 1.0e-9)) for axis in range(3)
            ]
            proxy_center_xy = [
                0.5 * (expected["min"][axis] + expected["max"][axis]) for axis in range(2)
            ]
            visual_center_xy = [
                0.5 * (observed_visual["min"][axis] + observed_visual["max"][axis]) for axis in range(2)
            ]
            center_offset_xy_m = math.dist(proxy_center_xy, visual_center_xy)
            overlap_fraction = _xy_overlap_fraction(expected, observed_visual)
            finite_nonempty = _finite_nonempty_bounds(observed_visual)
            ratio_pass = all(0.20 <= value <= 4.0 for value in extent_ratios)
            center_pass = center_offset_xy_m <= max(6.0, 0.65 * math.hypot(proxy_extents[0], proxy_extents[1]))
            overlap_pass = overlap_fraction >= 0.20
            visual_passed = bool(finite_nonempty and ratio_pass and center_pass and overlap_pass)
            visual_row.update({
                "proxy_world_bounds_m": expected,
                "observed_visual_world_bounds_m": observed_visual,
                "visual_to_proxy_extent_ratio_xyz": extent_ratios,
                "visual_proxy_center_offset_xy_m": float(center_offset_xy_m),
                "visual_xy_overlap_fraction_of_proxy": float(overlap_fraction),
                "finite_nonempty": finite_nonempty,
                "extent_ratio_passed": ratio_pass,
                "center_alignment_passed": center_pass,
                "xy_overlap_passed": overlap_pass,
                "passed": visual_passed,
            })
            if not visual_passed:
                errors.append(f"{building_id}: visual asset bounds do not align with collision proxy")
            visual_rows.append(visual_row)
    world_bounds = [float(value) for value in layout.get("world_bounds_xy_m") or []]
    map_extent = [
        world_bounds[1] - world_bounds[0] if len(world_bounds) >= 4 else 0.0,
        world_bounds[3] - world_bounds[2] if len(world_bounds) >= 4 else 0.0,
    ]
    map_extent_passed = bool(
        map_extent[0] >= RIVERMARK_REFERENCE_SCORING_EXTENT_M[0]
        and map_extent[1] >= RIVERMARK_REFERENCE_SCORING_EXTENT_M[1]
    )
    if not map_extent_passed:
        errors.append("layout is smaller than the original Rivermark 92 m x 92 m scoring extent")
    payload = {
        "schema": "md_qd_swarm_t32_rivermark_layout_stage_audit_v2",
        "layout_id": args.layout_id,
        "layout_json": str(layout_path.relative_to(ROOT)),
        "layout_json_sha256": _sha256(layout_path),
        "scene_usda": str(scene_path),
        "scene_usda_sha256": _sha256(scene_path),
        "tolerance_m": float(args.tolerance_m),
        "collision_proxy_rows": rows,
        "visual_building_rows": visual_rows,
        "map_extent_contract": {
            "layout_extent_m": map_extent,
            "rivermark_reference_scoring_extent_m": list(RIVERMARK_REFERENCE_SCORING_EXTENT_M),
            "passed": map_extent_passed,
        },
        "errors": errors,
        "final_stage_bounds_extracted": not errors,
        "visual_asset_bounds_audited": bool(visual_rows) and all(bool(row.get("passed")) for row in visual_rows),
        "target_reachability_visibility_audited": False,
        "live_contact_trajectory_visual_guard_passed": False,
        "human_video_no_interpenetration_verified": False,
        "live_ready": False,
        "gate_status": (
            "pass_final_stage_geometry_bounds_live_guard_pending"
            if not errors
            else "fail_final_stage_geometry_bounds_audit"
        ),
        "rule": "This audit establishes final USD collision-proxy bounds, visible-building alignment, and map extent. It does not validate target legality, live contact, trajectory execution, or rendered video integrity.",
    }
    _write_json(output_path, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if simulation_app is not None:
        simulation_app.close()
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
