"""Build target-private G0/G1 layout-local 32-point pairing smoke artifacts.

This is a construction gate for the new layout family. It does not create
formal train/validation/blind manifests and does not run F4/F5 runtime events.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import tempfile
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
LAYOUT_ROOT = ROOT / "paper_notes" / "t32_rivermark_layout_family_20260712" / "layouts"
DEFAULT_OUTPUT = ROOT / "paper_notes" / "t32_rivermark_layout_target_pair_smoke_20260712"


def _runtime_scene_contract(layout: dict[str, Any]) -> dict[str, Any]:
    """Return public scene fields required by the live E8g runtime.

    The initial layout-pair artifacts were intentionally static-only.  A live
    rollout also needs the composed USD, start poses and bounded scoring
    volume.  These fields describe scene geometry only; target coordinates
    remain evaluator-only in the hidden manifest.
    """

    layout_id = str(layout["layout_id"]).lower()
    scene_path = (
        ROOT
        / "isaaclab_high_fidelity_scenes"
        / f"hi_fi_search_rescue_rivermark_layout_{layout_id}"
        / f"hi_fi_search_rescue_rivermark_layout_{layout_id}.usda"
    )
    if not scene_path.is_file():
        raise FileNotFoundError(f"missing composed layout USD: {scene_path}")
    bounds = [float(value) for value in layout["world_bounds_xy_m"]]
    starts = [[float(value) for value in row] for row in layout["drone_starts_xyz_m"]]
    if len(starts) != 8 or any(len(row) != 3 for row in starts):
        raise ValueError(f"{layout['layout_id']}: expected exactly eight 3D drone starts")
    return {
        "agent_count": 8,
        "drone_starts": starts,
        "formal_scoring_volume_m": [bounds[0], bounds[1], bounds[2], bounds[3], 0.5, 30.0],
        "usd_path": str(scene_path),
        "usd_sha256": _file_hash(scene_path),
        "runtime_manifest_role": "public_live_policy_planner_input",
    }


def _canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def _inside_building(point: tuple[float, float, float], building: dict[str, Any], margin: float = 0.0) -> bool:
    x0, x1, y0, y1 = [float(value) for value in building["aabb_xyxy_m"]]
    return (
        x0 - margin <= point[0] <= x1 + margin
        and y0 - margin <= point[1] <= y1 + margin
        and 0.0 - margin <= point[2] <= float(building["height_m"]) + margin
    )


def _segment_clear(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    buildings: list[dict[str, Any]],
    *,
    step_m: float = 0.5,
) -> bool:
    distance = math.dist(start, end)
    steps = max(1, int(math.ceil(distance / step_m)))
    for index in range(steps + 1):
        fraction = index / steps
        point = tuple(start[axis] + fraction * (end[axis] - start[axis]) for axis in range(3))
        if any(_inside_building(point, building, margin=0.15) for building in buildings):
            return False
    return True


def _candidate(
    layout_id: str,
    xyz: tuple[float, float, float],
    approach_xyz: tuple[float, float, float],
    stratum: str,
    launch_center: tuple[float, float],
    radial_normalizer: float,
) -> dict[str, Any]:
    radial = min(1.0, math.dist(xyz[:2], launch_center) / radial_normalizer)
    altitude = min(1.0, max(0.0, xyz[2] / 30.0))
    altitude_decoupling = min(1.0, abs(altitude - 0.35) / 0.65)
    angle = math.atan2(xyz[1] - launch_center[1], xyz[0] - launch_center[0])
    sector = int(((angle + math.pi) / (2.0 * math.pi)) * 8.0) % 8
    body = {
        "layout_id": layout_id,
        "xyz_m": [round(value, 3) for value in xyz],
        "approach_xyz_m": [round(value, 3) for value in approach_xyz],
        "stratum": stratum,
        "f1_altitude_decoupling_proxy": round(altitude_decoupling, 6),
        "f3_far_sector_tail_proxy": round(radial, 6),
        "sector_8": sector,
    }
    return {"candidate_id": _canonical_hash(body)[:20], **body}


def _public_candidates(layout: dict[str, Any]) -> list[dict[str, Any]]:
    layout_id = str(layout["layout_id"])
    starts = [tuple(float(value) for value in row) for row in layout["drone_starts_xyz_m"]]
    launch_center = (
        sum(row[0] for row in starts) / len(starts),
        sum(row[1] for row in starts) / len(starts),
    )
    bounds = [float(value) for value in layout["world_bounds_xy_m"]]
    radial_normalizer = max(
        math.dist(launch_center, corner)
        for corner in ((bounds[0], bounds[2]), (bounds[0], bounds[3]), (bounds[1], bounds[2]), (bounds[1], bounds[3]))
    )
    candidates = []
    for row in layout["public_candidate_pool_xyz_m"]:
        xyz = (float(row["x"]), float(row["y"]), float(row["z"]))
        candidates.append(_candidate(layout_id, xyz, xyz, "ground_open", launch_center, radial_normalizer))
    for building in layout["buildings"]:
        x0, x1, y0, y1 = [float(value) for value in building["aabb_xyxy_m"]]
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        height = float(building["height_m"])
        face_specs = (
            ((x0 - 0.75, cy), (x0 - 3.0, cy)),
            ((x1 + 0.75, cy), (x1 + 3.0, cy)),
            ((cx, y0 - 0.75), (cx, y0 - 3.0)),
            ((cx, y1 + 0.75), (cx, y1 + 3.0)),
        )
        for level_name, z in (("facade_low", 0.35 * height), ("facade_high", 0.72 * height)):
            for target_xy, approach_xy in face_specs:
                xyz = (target_xy[0], target_xy[1], z)
                approach = (approach_xy[0], approach_xy[1], z)
                if not (bounds[0] <= approach[0] <= bounds[1] and bounds[2] <= approach[1] <= bounds[3]):
                    continue
                if any(_inside_building(approach, other, margin=0.25) for other in layout["buildings"]):
                    continue
                candidates.append(_candidate(layout_id, xyz, approach, level_name, launch_center, radial_normalizer))
        roof_xyz = (cx, cy, min(28.0, height + 0.6))
        roof_approach = (cx, cy, min(29.5, height + 2.5))
        candidates.append(_candidate(layout_id, roof_xyz, roof_approach, "roof", launch_center, radial_normalizer))
    unique = {row["candidate_id"]: row for row in candidates}
    return [unique[key] for key in sorted(unique)]


def _diverse_select(
    candidates: list[dict[str, Any]],
    count: int,
    score: Callable[[dict[str, Any]], float],
    existing: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    selected = list(existing or [])
    available = list(candidates)
    added = []
    while len(added) < count and available:
        def objective(row: dict[str, Any]) -> tuple[float, str]:
            if selected:
                minimum_distance = min(
                    math.dist(row["xyz_m"], other["xyz_m"]) for other in selected
                )
            else:
                minimum_distance = 30.0
            return (2.0 * score(row) + min(1.0, minimum_distance / 30.0), row["candidate_id"])
        winner = max(available, key=objective)
        available.remove(winner)
        selected.append(winner)
        added.append(winner)
    if len(added) != count:
        raise RuntimeError(f"could select only {len(added)}/{count} targets")
    return added


def _select(layout: dict[str, Any], base_seed: int, geometry_owner: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates = _public_candidates(layout)
    if geometry_owner == "G0":
        rng = random.Random(f"{layout['layout_hash']}|{base_seed}|G0")
        selected = rng.sample(candidates, 32)
        rule = "seeded_exchangeable_sampling_over_layout_local_public_pool"
    elif geometry_owner == "G1":
        elevated = [row for row in candidates if row["stratum"] != "ground_open"]
        ground = [row for row in candidates if row["stratum"] == "ground_open"]
        elevated_selected = _diverse_select(
            elevated,
            16,
            lambda row: 0.58 * float(row["f1_altitude_decoupling_proxy"])
            + 0.42 * float(row["f3_far_sector_tail_proxy"]),
        )
        ground_selected = _diverse_select(
            ground,
            16,
            lambda row: float(row["f3_far_sector_tail_proxy"]),
            existing=elevated_selected,
        )
        selected = elevated_selected + ground_selected
        rule = "fixed_16_elevated_f1_plus_16_far_diverse_f3_layout_local_pressure"
    else:
        raise ValueError(geometry_owner)
    selected.sort(key=lambda row: row["candidate_id"])
    return selected, {
        "geometry_owner": geometry_owner,
        "selection_rule": rule,
        "public_candidate_count": len(candidates),
        "elevated_target_count": sum(row["stratum"] != "ground_open" for row in selected),
        "sector_count": len({int(row["sector_8"]) for row in selected}),
        "mean_f1_proxy": sum(float(row["f1_altitude_decoupling_proxy"]) for row in selected) / len(selected),
        "mean_f3_proxy": sum(float(row["f3_far_sector_tail_proxy"]) for row in selected) / len(selected),
    }


def _build_one(layout: dict[str, Any], base_seed: int, geometry_owner: str, output_dir: Path) -> dict[str, Any]:
    selected, selection = _select(layout, base_seed, geometry_owner)
    starts = [tuple(float(value) for value in row) for row in layout["drone_starts_xyz_m"]]
    audited_targets = []
    for row in selected:
        target = tuple(float(value) for value in row["xyz_m"])
        approach = tuple(float(value) for value in row["approach_xyz_m"])
        start = min(starts, key=lambda value: math.dist(value[:2], approach[:2]))
        cruise_z = 29.0
        waypoints = [
            start,
            (start[0], start[1], cruise_z),
            (approach[0], approach[1], cruise_z),
            approach,
        ]
        route_clear = all(
            _segment_clear(first, second, layout["buildings"])
            for first, second in zip(waypoints, waypoints[1:])
        )
        visibility_clear = _segment_clear(approach, target, layout["buildings"])
        audited_targets.append({
            **row,
            "canonical_route_waypoints_m": [[round(value, 3) for value in point] for point in waypoints],
            "canonical_aabb_route_clear": route_clear,
            "approach_to_target_los_clear": visibility_clear,
        })
    target_ids = [row["candidate_id"] for row in selected]
    stem = f"{layout['layout_id']}_seed{base_seed}_{geometry_owner.lower()}"
    public_path = output_dir / f"{stem}_public_manifest.json"
    hidden_path = output_dir / f"{stem}_hidden_manifest.json"
    audit_path = output_dir / f"{stem}_audit_manifest.json"
    runtime_scene = _runtime_scene_contract(layout)
    public = {
        "schema": "md_qd_swarm_t32_rivermark_layout_public_target_manifest_v1",
        "layout_id": layout["layout_id"],
        "layout_hash": layout["layout_hash"],
        "base_seed": base_seed,
        "seed": base_seed,
        "manifest_id": f"{layout['layout_id']}_seed{base_seed}_{geometry_owner.lower()}",
        "geometry_owner": geometry_owner,
        "target_count": 32,
        "target_ids": target_ids,
        "target_coordinates_present": False,
        "policy_loadable": True,
        "runtime_overlay_not_applied": True,
        **runtime_scene,
    }
    hidden = {
        "schema": "md_qd_swarm_t32_rivermark_layout_hidden_target_manifest_v1",
        "layout_id": layout["layout_id"],
        "layout_hash": layout["layout_hash"],
        "base_seed": base_seed,
        "geometry_owner": geometry_owner,
        "targets": [{"target_id": row["candidate_id"], "xyz_m": row["xyz_m"]} for row in selected],
        "policy_loadable": False,
        "audit_only": True,
    }
    audit = {
        "schema": "md_qd_swarm_t32_rivermark_layout_target_audit_manifest_v1",
        "layout_id": layout["layout_id"],
        "layout_hash": layout["layout_hash"],
        "base_seed": base_seed,
        "geometry_owner": geometry_owner,
        "selection": selection,
        "targets": audited_targets,
        "legality": {
            "all_target_ids_unique": len(set(target_ids)) == 32,
            "all_approach_points_clear": all(
                not any(_inside_building(tuple(row["approach_xyz_m"]), building, margin=0.2) for building in layout["buildings"])
                for row in selected
            ),
            "all_targets_have_approach": all(len(row["approach_xyz_m"]) == 3 for row in selected),
            "all_canonical_aabb_routes_clear": all(row["canonical_aabb_route_clear"] for row in audited_targets),
            "all_approach_target_los_clear": all(row["approach_to_target_los_clear"] for row in audited_targets),
        },
        "runtime_manifest_contract": {
            "public_usd_path_present": bool(runtime_scene["usd_path"]),
            "public_usd_hash_present": bool(runtime_scene["usd_sha256"]),
            "exactly_eight_public_drone_starts": len(runtime_scene["drone_starts"]) == 8,
            "scoring_volume_is_3d": len(runtime_scene["formal_scoring_volume_m"]) == 6,
            "target_coordinates_remain_hidden": True,
        },
    }
    _write(public_path, public)
    _write(hidden_path, hidden)
    _write(audit_path, audit)
    if not all(audit["legality"].values()) or not all(audit["runtime_manifest_contract"].values()):
        raise RuntimeError(f"{stem}: target legality construction failed")
    return {
        "geometry_owner": geometry_owner,
        "public_manifest": str(public_path.relative_to(ROOT)),
        "public_manifest_sha256": _file_hash(public_path),
        "hidden_manifest": str(hidden_path.relative_to(ROOT)),
        "hidden_manifest_sha256": _file_hash(hidden_path),
        "audit_manifest": str(audit_path.relative_to(ROOT)),
        "audit_manifest_sha256": _file_hash(audit_path),
        "selection": selection,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-ids", nargs="+", default=["L0", "L1", "L2", "L3", "L4", "L5"])
    parser.add_argument("--base-seed", type=int, default=2026079237)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    rows = []
    for ordinal, layout_id in enumerate([str(value).upper() for value in args.layout_ids]):
        layout_path = LAYOUT_ROOT / f"{layout_id}.json"
        layout = json.loads(layout_path.read_text(encoding="utf-8"))
        seed = int(args.base_seed) + ordinal
        g0 = _build_one(layout, seed, "G0", output_dir / layout_id)
        g1 = _build_one(layout, seed, "G1", output_dir / layout_id)
        rows.append({
            "layout_id": layout_id,
            "layout_hash": layout["layout_hash"],
            "base_seed": seed,
            "scenario_manifest_pairing": {
                "G0T0": g0["public_manifest_sha256"],
                "G0T1": g0["public_manifest_sha256"],
                "G1T0": g1["public_manifest_sha256"],
                "G1T1": g1["public_manifest_sha256"],
            },
            "G0": g0,
            "G1": g1,
            "pairing_passed": (
                g0["public_manifest_sha256"] != g1["public_manifest_sha256"]
            ),
        })
    errors = []
    for row in rows:
        pairing = row["scenario_manifest_pairing"]
        if not (
            pairing["G0T0"] == pairing["G0T1"]
            and pairing["G1T0"] == pairing["G1T1"]
            and pairing["G0T0"] != pairing["G1T0"]
        ):
            errors.append(f"{row['layout_id']}: invalid G/T manifest pairing")
    index = {
        "schema": "md_qd_swarm_t32_rivermark_layout_target_pair_smoke_v1",
        "layout_version": "t32_rivermark_layout_family_v3_20260712",
        "scope": "train_innerdev_construction_smoke_not_formal_manifests",
        "layouts": rows,
        "errors": errors,
        "gate_status": "pass_layout_local_g0_g1_target_pair_construction" if not errors else "fail_layout_target_pair_construction",
        "claim_boundary": "F1/F3 construction and public/hidden pairing only; final-stage visibility, live reachability, F4/F5 runtime events, and formal split manifests remain pending.",
    }
    _write(output_dir / "target_pair_smoke_index.json", index)
    print(json.dumps({"gate_status": index["gate_status"], "layout_count": len(rows), "errors": errors}, indent=2))
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
