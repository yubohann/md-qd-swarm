"""Build and audit the deterministic Rivermark layout family.

The layout family changes urban topology without changing the asset, vehicle,
sensor, or physics family.  It is deliberately independent of F1-F9: those
axes are computed only after each layout has produced its own legal candidate
pool.  This script writes composable USDA layers and machine-readable MapSpec
artifacts, but does not claim that an Isaac live/contact/visual check ran.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "paper_notes" / "t32_rivermark_layout_family_20260712"
LAYOUT_VERSION = "t32_rivermark_layout_family_v3_20260712"
ASSET_ROOT = Path(os.environ.get(
    "MD_QD_SWARM_ISAAC_ASSET_ROOT",
    "E:/md_qd_swarm_assets/official_isaacsim_assets_5_1/extracted/Assets/Isaac/5.1/Isaac",
))
WORLD_BOUNDS = (-54.0, 54.0, -54.0, 54.0)
RIVERMARK_REFERENCE_SCORING_EXTENT_M = (92.0, 92.0)
CORRIDORS = (
    (-4.5, 4.5, -54.0, 54.0),
    (-54.0, 54.0, -4.5, 4.5),
)
OPEN_AREAS = (
    (-18.0, -8.0, 18.0, 30.0),
    (12.0, 24.0, -30.0, -18.0),
)
STARTS = (
    (-44.0, -46.0, 2.2),
    (-40.0, -46.0, 2.2),
    (-36.0, -46.0, 2.2),
    (-32.0, -46.0, 2.2),
    (-44.0, -42.0, 2.2),
    (-40.0, -42.0, 2.2),
    (-36.0, -42.0, 2.2),
    (-32.0, -42.0, 2.2),
)
LAYOUTS = (
    ("L0", "train", 2026071200),
    ("L1", "train", 2026071201),
    ("L2", "train", 2026071202),
    ("L3", "train", 2026071203),
    ("L4", "map_disjoint_inner_dev", 2026071204),
    ("L5", "map_disjoint_inner_dev", 2026071205),
    ("L6", "one_shot_validation", 2026071206),
    ("L7", "one_shot_validation", 2026071207),
    ("L8", "final_blind_holdout", 2026071208),
    ("L9", "final_blind_holdout", 2026071209),
)
BUILDING_ASSETS = (
    ("SM_Building_01", "Environments/Office/Props/SM_Building_01.usd", 9.5, 8.0, 20.0, 2.5, 2.5, 10.0),
    ("SM_Building_02", "Environments/Office/Props/SM_Building_02.usd", 11.0, 9.5, 24.0, 2.765858, 2.765858, 11.26084),
    ("SM_Building_03", "Environments/Office/Props/SM_Building_03.usd", 8.5, 10.5, 18.0, 2.028892, 2.028892, 8.115566),
)

@dataclass(frozen=True)
class Building:
    building_id: str
    asset_id: str
    asset_path: str
    x: float
    y: float
    yaw_deg: int
    width_m: float
    depth_m: float
    height_m: float
    native_width_m: float
    native_depth_m: float
    native_height_m: float

    @property
    def aabb(self) -> tuple[float, float, float, float]:
        if self.yaw_deg % 180 == 90:
            half_x, half_y = self.depth_m * 0.5, self.width_m * 0.5
        else:
            half_x, half_y = self.width_m * 0.5, self.depth_m * 0.5
        return (self.x - half_x, self.x + half_x, self.y - half_y, self.y + half_y)

    @property
    def visual_scale_xyz(self) -> tuple[float, float, float]:
        return (
            self.width_m / self.native_width_m,
            self.depth_m / self.native_depth_m,
            self.height_m / self.native_height_m,
        )


def _stable_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_payload(payload: Any) -> str:
    return hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rectangles_overlap(
    left: tuple[float, float, float, float], right: tuple[float, float, float, float], clearance: float
) -> bool:
    return not (
        left[1] + clearance <= right[0]
        or right[1] + clearance <= left[0]
        or left[3] + clearance <= right[2]
        or right[3] + clearance <= left[2]
    )


def _point_in_rect(point: tuple[float, float], rect: tuple[float, float, float, float], margin: float = 0.0) -> bool:
    x, y = point
    return rect[0] - margin <= x <= rect[1] + margin and rect[2] - margin <= y <= rect[3] + margin


def _candidate_centers() -> list[tuple[float, float]]:
    centers: list[tuple[float, float]] = []
    # Eight-by-eight parcels provide enough legal alternatives for the
    # frozen 12-16 building range after corridor/open/start exclusions.
    for x in (-44.0, -32.0, -20.0, -12.0, 12.0, 20.0, 32.0, 44.0):
        for y in (-44.0, -32.0, -20.0, -12.0, 12.0, 20.0, 32.0, 44.0):
            if any(_point_in_rect((x, y), corridor, margin=4.0) for corridor in CORRIDORS):
                continue
            if any(_point_in_rect((x, y), area, margin=3.0) for area in OPEN_AREAS):
                continue
            centers.append((x, y))
    return centers


def _safe_building(
    building: Building, existing: list[Building]
) -> bool:
    aabb = building.aabb
    if aabb[0] < WORLD_BOUNDS[0] + 2.0 or aabb[1] > WORLD_BOUNDS[1] - 2.0:
        return False
    if aabb[2] < WORLD_BOUNDS[2] + 2.0 or aabb[3] > WORLD_BOUNDS[3] - 2.0:
        return False
    if any(_rectangles_overlap(aabb, corridor, 2.0) for corridor in CORRIDORS):
        return False
    if any(_rectangles_overlap(aabb, area, 2.0) for area in OPEN_AREAS):
        return False
    if any(_point_in_rect((x, y), aabb, margin=4.0) for x, y, _z in STARTS):
        return False
    return not any(_rectangles_overlap(aabb, other.aabb, 2.0) for other in existing)


def _build_layout(layout_id: str, split_role: str, layout_seed: int) -> dict[str, Any]:
    rng = random.Random(layout_seed)
    centers = _candidate_centers()
    rng.shuffle(centers)
    desired_count = 12 + (layout_seed % 5)
    buildings: list[Building] = []
    for candidate in centers:
        if len(buildings) >= desired_count:
            break
        (
            asset_id,
            relative_asset,
            base_width,
            base_depth,
            base_height,
            native_width,
            native_depth,
            native_height,
        ) = BUILDING_ASSETS[len(buildings) % len(BUILDING_ASSETS)]
        scale = rng.choice((0.90, 1.00, 1.10))
        yaw_deg = rng.choice((0, 90, 180, 270))
        building = Building(
            building_id=f"building_{len(buildings):02d}",
            asset_id=asset_id,
            asset_path=str((ASSET_ROOT / relative_asset).as_posix()),
            x=round(candidate[0] + rng.choice((-1.0, 0.0, 1.0)), 3),
            y=round(candidate[1] + rng.choice((-1.0, 0.0, 1.0)), 3),
            yaw_deg=yaw_deg,
            width_m=round(base_width * scale, 3),
            depth_m=round(base_depth * scale, 3),
            height_m=round(base_height * scale, 3),
            native_width_m=float(native_width),
            native_depth_m=float(native_depth),
            native_height_m=float(native_height),
        )
        if _safe_building(building, buildings):
            buildings.append(building)
    if len(buildings) != desired_count:
        raise RuntimeError(f"{layout_id}: placed {len(buildings)}/{desired_count} buildings")
    public_pool: list[dict[str, float]] = []
    for x in range(-48, 49, 4):
        for y in range(-48, 49, 4):
            point = (float(x), float(y))
            if any(_point_in_rect(point, building.aabb, margin=1.5) for building in buildings):
                continue
            if any(_point_in_rect(point, corridor, margin=0.5) for corridor in CORRIDORS):
                continue
            if any(math.dist(point, (sx, sy)) < 6.0 for sx, sy, _z in STARTS):
                continue
            public_pool.append({"x": float(x), "y": float(y), "z": 2.0})
    payload = {
        "layout_id": layout_id,
        "split_role": split_role,
        "layout_seed": layout_seed,
        "asset_bundle": {
            "asset_root": str(ASSET_ROOT),
            "building_assets": [str((ASSET_ROOT / asset[1]).as_posix()) for asset in BUILDING_ASSETS],
            "same_assets_materials_uav_sensor_and_physics": True,
        },
        "world_bounds_xy_m": list(WORLD_BOUNDS),
        "map_extent_contract": {
            "width_m": float(WORLD_BOUNDS[1] - WORLD_BOUNDS[0]),
            "height_m": float(WORLD_BOUNDS[3] - WORLD_BOUNDS[2]),
            "rivermark_reference_scoring_width_m": float(RIVERMARK_REFERENCE_SCORING_EXTENT_M[0]),
            "rivermark_reference_scoring_height_m": float(RIVERMARK_REFERENCE_SCORING_EXTENT_M[1]),
            "not_smaller_than_rivermark_reference": True,
        },
        "corridors_xyxy_m": [list(row) for row in CORRIDORS],
        "open_areas_xyxy_m": [list(row) for row in OPEN_AREAS],
        "drone_starts_xyz_m": [list(row) for row in STARTS],
        "buildings": [
            asdict(building)
            | {
                "aabb_xyxy_m": list(building.aabb),
                "visual_scale_xyz": [float(value) for value in building.visual_scale_xyz],
            }
            for building in buildings
        ],
        "public_candidate_pool_xyz_m": public_pool,
        "candidate_pool_role": "layout_local_public_pool_for_post_layout_legality_and_F1_F3_scoring",
        "target_manifest_rule": {
            "target_count": 32,
            "same_layout_seed_and_geometry_owner_required": True,
            "g0t0_equals_g0t1": True,
            "g1t0_equals_g1t1": True,
            "f1_f3_relative_to_layout_local_legal_pool": True,
            "f4_f5_runtime_overlay_only": True,
            "f1_f9_not_map_level_factors": True,
        },
        "stage_contract": {
            "usda_composed": True,
            "static_proxy_collision_boxes_only": True,
            "final_usd_stage_bounds_extracted": False,
            "live_contact_trajectory_visual_guard_passed": False,
            "live_ready": False,
        },
        "layout_version": LAYOUT_VERSION,
    }
    payload["layout_hash"] = _sha256_payload(payload)
    return payload


def _usda(layout: dict[str, Any]) -> str:
    lines = ["#usda 1.0", "(", '    defaultPrim = "World"', ")", "", 'def Xform "World"', "{"]
    lines.extend(["    def Scope \"RivermarkLayoutFamily\"", "    {", f"        def Xform \"{layout['layout_id']}\"", "        {"])
    lines.extend(["            def Scope \"Buildings\"", "            {"])
    for row in layout["buildings"]:
        asset_path = str(row["asset_path"]).replace("\\", "/")
        lines.extend([
            f"                def Xform \"{row['building_id']}\" (",
            f"                    prepend references = @{asset_path}@",
            "                )",
            "                {",
            f"                    double3 xformOp:translate = ({row['x']}, {row['y']}, 0)",
            f"                    float xformOp:rotateZ = {row['yaw_deg']}",
            "                    uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateZ\"]",
            "                }",
        ])
    lines.extend(["            }", "            def Scope \"CollisionProxies\"", "            {"])
    for row in layout["buildings"]:
        lines.extend([
            f"                def Cube \"{row['building_id']}_aabb\" (",
            "                    prepend apiSchemas = [\"PhysicsCollisionAPI\"]",
            "                )",
            "                {",
            f"                    double3 xformOp:translate = ({row['x']}, {row['y']}, {row['height_m'] / 2.0})",
            f"                    double3 xformOp:scale = ({row['width_m']}, {row['depth_m']}, {row['height_m']})",
            "                    uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:scale\"]",
            "                    bool physics:collisionEnabled = true",
            "                }",
        ])
    lines.extend(["            }", "        }", "    }", "}", ""])
    return "\n".join(lines)


def _static_checks(layout: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    buildings = [
        Building(
            building_id=str(row["building_id"]), asset_id=str(row["asset_id"]), asset_path=str(row["asset_path"]),
            x=float(row["x"]), y=float(row["y"]), yaw_deg=int(row["yaw_deg"]),
            width_m=float(row["width_m"]), depth_m=float(row["depth_m"]), height_m=float(row["height_m"]),
            native_width_m=float(row["native_width_m"]), native_depth_m=float(row["native_depth_m"]),
            native_height_m=float(row["native_height_m"]),
        )
        for row in layout["buildings"]
    ]
    if not 12 <= len(buildings) <= 16:
        errors.append("building count is outside frozen [12, 16]")
    for index, building in enumerate(buildings):
        if not _safe_building(building, buildings[:index] + buildings[index + 1 :]):
            errors.append(f"unsafe building placement: {building.building_id}")
    starts = [tuple(row) for row in layout["drone_starts_xyz_m"]]
    if len(starts) != 8:
        errors.append("exactly eight launch points are required")
    for index, start in enumerate(starts):
        if any(_point_in_rect((float(start[0]), float(start[1])), building.aabb, margin=4.0) for building in buildings):
            errors.append(f"launch point intersects building clearance: {index}")
    if len(layout["public_candidate_pool_xyz_m"]) < 64:
        errors.append("legal public candidate pool has fewer than 64 points")
    extent = dict(layout.get("map_extent_contract") or {})
    if float(extent.get("width_m") or 0.0) < float(RIVERMARK_REFERENCE_SCORING_EXTENT_M[0]):
        errors.append("layout width is smaller than the Rivermark 92 m scoring reference")
    if float(extent.get("height_m") or 0.0) < float(RIVERMARK_REFERENCE_SCORING_EXTENT_M[1]):
        errors.append("layout height is smaller than the Rivermark 92 m scoring reference")
    if not bool(extent.get("not_smaller_than_rivermark_reference")):
        errors.append("Rivermark map-extent contract is missing")
    for building in buildings:
        if not Path(building.asset_path).is_file():
            errors.append(f"official building asset is missing: {building.asset_id}")
        if any(not math.isfinite(value) or value <= 0.0 for value in building.visual_scale_xyz):
            errors.append(f"invalid visual scale: {building.building_id}")
    if int(layout["target_manifest_rule"]["target_count"]) != 32:
        errors.append("layout target count must stay 32")
    if not bool(layout["target_manifest_rule"]["g0t0_equals_g0t1"]):
        errors.append("G0 target pairing contract missing")
    if not bool(layout["target_manifest_rule"]["g1t0_equals_g1t1"]):
        errors.append("G1 target pairing contract missing")
    if bool(layout["stage_contract"]["live_ready"]):
        errors.append("live_ready must remain false before Isaac live guard")
    body = dict(layout)
    observed_hash = body.pop("layout_hash", "")
    if observed_hash != _sha256_payload(body):
        errors.append("layout hash mismatch")
    return errors


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent, suffix=".tmp") as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def build(output_dir: Path) -> dict[str, Any]:
    layouts: list[dict[str, Any]] = []
    layout_dir = output_dir / "layouts"
    for layout_id, split_role, layout_seed in LAYOUTS:
        layout = _build_layout(layout_id, split_role, layout_seed)
        errors = _static_checks(layout)
        if errors:
            raise RuntimeError(f"{layout_id} static validation failed: {'; '.join(errors)}")
        layout_json = layout_dir / f"{layout_id}.json"
        layout_usda = layout_dir / f"{layout_id}.usda"
        _atomic_json(layout_json, layout)
        layout_usda.write_text(_usda(layout), encoding="utf-8", newline="\n")
        layouts.append({
            "layout_id": layout_id,
            "split_role": split_role,
            "layout_seed": layout_seed,
            "layout_hash": layout["layout_hash"],
            "layout_json": str(layout_json.relative_to(ROOT)),
            "layout_json_sha256": _sha256_file(layout_json),
            "layout_usda": str(layout_usda.relative_to(ROOT)),
            "layout_usda_sha256": _sha256_file(layout_usda),
            "static_candidate_count": len(layout["public_candidate_pool_xyz_m"]),
            "static_check_errors": [],
        })
    summary = {
        "schema": "md_qd_swarm_t32_rivermark_layout_family_v1",
        "layout_version": LAYOUT_VERSION,
        "asset_policy": "same_official_building_assets_road_material_contract_uav_sensor_physics",
        "layout_family_role": "map_level_nuisance_variation_not_F1_F9_factor",
        "layouts": layouts,
        "split": {
            "train_layouts": ["L0", "L1", "L2", "L3"],
            "inner_dev_layouts": ["L4", "L5"],
            "validation_layouts": ["L6", "L7"],
            "blind_layouts": ["L8", "L9"],
            "map_disjoint_across_partitions": True,
        },
        "map_extent_contract": {
            "layout_extent_m": [
                float(WORLD_BOUNDS[1] - WORLD_BOUNDS[0]),
                float(WORLD_BOUNDS[3] - WORLD_BOUNDS[2]),
            ],
            "rivermark_reference_scoring_extent_m": list(RIVERMARK_REFERENCE_SCORING_EXTENT_M),
            "layout_not_smaller_than_reference": True,
        },
        "required_before_training": [
            "final_usd_stage_collision_bounds_extraction",
            "layout_local_target_manifest_generation_and_legality_audit",
            "live_contact_trajectory_visual_guard_per_layout",
            "human_video_review_without_drone_building_interpenetration",
        ],
        "live_ready": False,
        "gate_status": "pass_static_layout_family_contract_live_validation_pending",
    }
    summary["payload_sha256"] = _sha256_payload(summary)
    _atomic_json(output_dir / "rivermark_layout_family.json", summary)
    return summary


def validate(output_dir: Path) -> dict[str, Any]:
    summary_path = output_dir / "rivermark_layout_family.json"
    if not summary_path.is_file():
        raise FileNotFoundError(summary_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    expected = {(layout_id, split_role, seed) for layout_id, split_role, seed in LAYOUTS}
    actual = {(str(row["layout_id"]), str(row["split_role"]), int(row["layout_seed"])) for row in summary.get("layouts", [])}
    if actual != expected:
        errors.append("layout split or seed registry differs from frozen L0-L9 family")
    for row in summary.get("layouts", []):
        layout_json = ROOT / str(row["layout_json"])
        layout_usda = ROOT / str(row["layout_usda"])
        if not layout_json.is_file() or not layout_usda.is_file():
            errors.append(f"missing composed artifact for {row.get('layout_id')}")
            continue
        if _sha256_file(layout_json) != str(row["layout_json_sha256"]):
            errors.append(f"layout JSON hash drift: {row.get('layout_id')}")
        if _sha256_file(layout_usda) != str(row["layout_usda_sha256"]):
            errors.append(f"layout USDA hash drift: {row.get('layout_id')}")
        layout = json.loads(layout_json.read_text(encoding="utf-8"))
        expected_layout = _build_layout(str(row["layout_id"]), str(row["split_role"]), int(row["layout_seed"]))
        if layout != expected_layout:
            errors.append(f"non-deterministic layout rebuild: {row.get('layout_id')}")
        errors.extend(f"{row.get('layout_id')}: {error}" for error in _static_checks(layout))
    gate = {
        "schema": "md_qd_swarm_t32_rivermark_layout_family_gate_v1",
        "layout_family_summary": str(summary_path.relative_to(ROOT)),
        "layout_family_summary_sha256": _sha256_file(summary_path),
        "errors": errors,
        "static_contract_passed": not errors,
        "live_ready": False,
        "gate_status": "pass_static_layout_family_contract_live_validation_pending" if not errors else "fail_static_layout_family_contract",
        "rule": "A static pass proves deterministic composition and proxy geometry only. It does not establish final-stage collision bounds, target reachability/visibility, live contact/trajectory safety, or visual non-interpenetration.",
    }
    gate["payload_sha256"] = _sha256_payload(gate)
    _atomic_json(output_dir / "rivermark_layout_family_gate.json", gate)
    return gate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "validate", "all"))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    output_dir = Path(args.output_dir).resolve()
    if args.command in {"build", "all"}:
        build(output_dir)
    if args.command in {"validate", "all"}:
        gate = validate(output_dir)
        print(json.dumps(gate, indent=2, sort_keys=True))
        return 0 if gate["static_contract_passed"] else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
