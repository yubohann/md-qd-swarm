"""Audit high-fidelity search-rescue scene manifests.

This script is intentionally IsaacSim-free.  The heavy scene builder already
exports USD files and screenshots; this audit turns those artifacts into a
paper-facing task-readiness report that downstream evaluators can consume.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENE_ROOT = ROOT / "isaaclab_high_fidelity_scenes"
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "high_fidelity_scene_manifest_audit_2026-06-22"


def _point(item: Any) -> tuple[float, float, float] | None:
    if not isinstance(item, (list, tuple)) or len(item) < 2:
        return None
    z = item[2] if len(item) > 2 else 0.0
    try:
        return (float(item[0]), float(item[1]), float(z))
    except (TypeError, ValueError):
        return None


def _points(items: Any) -> list[tuple[float, float, float]]:
    if not isinstance(items, list):
        return []
    points: list[tuple[float, float, float]] = []
    for item in items:
        point = _point(item)
        if point is not None:
            points.append(point)
    return points


def _dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _path_length(points: list[tuple[float, float, float]]) -> float:
    return sum(_dist(a, b) for a, b in zip(points, points[1:]))


def _xy_spread(points: list[tuple[float, float, float]]) -> float:
    if len(points) <= 1:
        return 0.0
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return math.sqrt(pstdev(xs) ** 2 + pstdev(ys) ** 2)


def _z_span(points: list[tuple[float, float, float]]) -> float:
    if not points:
        return 0.0
    zs = [p[2] for p in points]
    return max(zs) - min(zs)


def _region_area(region: Any) -> float:
    if isinstance(region, list) and len(region) >= 4:
        try:
            return abs(float(region[2]) * float(region[3]))
        except (TypeError, ValueError):
            return 0.0
    return 0.0


def _scene_family(scene_key: str, task_type: str) -> str:
    raw = f"{scene_key} {task_type}".lower()
    if "forest" in raw or "mountain" in raw:
        return "mountain_forest_search"
    if "downtown" in raw or "highrise" in raw:
        return "urban_indoor_highrise_search"
    if "city" in raw or "rivermark" in raw:
        return "large_city_search"
    if "building" in raw or "office" in raw:
        return "enterable_building_search"
    if "warehouse" in raw:
        return "warehouse_occlusion_search"
    if "hospital" in raw:
        return "hospital_triage_search"
    if "collapse" in raw or "urban" in raw:
        return "urban_collapse_search"
    return "unknown_search_scene"


def _complexity_tag(scene_key: str, manifest: dict[str, Any]) -> str:
    text = json.dumps(manifest, ensure_ascii=False).lower()
    score = 0
    for token in ("city", "rivermark", "forest", "mountain", "warehouse", "hospital", "office", "occlusion", "collapse", "rubble"):
        if token in text:
            score += 1
    if scene_key in {"city", "forest"}:
        score += 2
    if score >= 5:
        return "high"
    if score >= 3:
        return "medium"
    return "low"


def _norm(value: float, scale: float) -> float:
    if scale <= 0.0:
        return 0.0
    return max(0.0, min(1.0, value / scale))


def _audit_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    mission = manifest.get("mission_semantics") or {}
    starts = _points(mission.get("drone_starts"))
    targets = _points(mission.get("targets"))
    waypoints = _points(mission.get("waypoints"))
    entry_points = _points(mission.get("entry_points"))
    indoor_waypoints = _points(mission.get("indoor_waypoints"))
    floor_levels = mission.get("floor_levels_m") if isinstance(mission.get("floor_levels_m"), list) else []
    anti_rules = mission.get("anti_exploit_rules") if isinstance(mission.get("anti_exploit_rules"), dict) else {}
    physical_ground_prims = mission.get("physical_ground_prims") if isinstance(mission.get("physical_ground_prims"), list) else []
    search_volume_bounds = mission.get("search_volume_bounds_m") if isinstance(mission.get("search_volume_bounds_m"), list) else []
    formal_scoring_volume = mission.get("formal_scoring_volume_m") if isinstance(mission.get("formal_scoring_volume_m"), list) else []
    closed_indoor_volume_proxy_prims = (
        mission.get("closed_indoor_volume_proxy_prims")
        if isinstance(mission.get("closed_indoor_volume_proxy_prims"), list)
        else []
    )
    target_credit_requires = mission.get("target_credit_requires") if isinstance(mission.get("target_credit_requires"), list) else []
    route_length = _path_length(waypoints)
    direct = _dist(waypoints[0], waypoints[-1]) if len(waypoints) >= 2 else 0.0
    tortuosity = route_length / direct if direct > 1e-9 else 0.0
    area = _region_area(mission.get("region"))
    scale = math.sqrt(area) if area > 0.0 else max(route_length, 1.0)
    screenshot = manifest.get("screenshot") or {}
    scene_key = str(manifest.get("scene_key") or path.parent.name)
    task_type = str(mission.get("task_type") or "")

    gates = {
        "usd_exported": bool(manifest.get("export_ok")) and Path(str(manifest.get("usd_path") or "")).is_file(),
        "screenshot_nonblank": bool(screenshot.get("nonblank")) and Path(str(screenshot.get("path") or "")).is_file(),
        "cf2x_reference_present": bool(manifest.get("cf2x_usd")),
        "has_search_region": area > 1.0,
        "has_multiple_targets": len(targets) >= 2,
        "has_route": len(waypoints) >= 4 and route_length > 1.0,
        "has_multi_drone_starts": len(starts) >= 2,
    }
    ready = all(gates.values())
    anti_exploit_gates = {
        "grounded_city_base_semantics": "terrain_surface_z_m" in mission and "street_surface_z_m" in mission,
        "physical_ground_prims_declared": len(physical_ground_prims) >= 2,
        "formal_search_volume_declared": len(search_volume_bounds) >= 6 and len(formal_scoring_volume) >= 6,
        "requires_entry_before_target_credit": bool(mission.get("requires_building_entry")) and bool(anti_rules.get("must_reach_entry_before_scoring_indoor_targets")),
        "entry_sequence_declared": bool(mission.get("entry_gate_sequence_required")),
        "has_explicit_entry_points": len(entry_points) >= 1,
        "has_indoor_waypoints": len(indoor_waypoints) >= 3,
        "closed_indoor_volume_proxy_declared": len(closed_indoor_volume_proxy_prims) >= 3,
        "cutaway_marked_debug_only": (not mission.get("visual_cutaway_for_debug_only")) or bool(anti_rules.get("visual_cutaway_is_debug_only_not_a_valid_entry")),
        "has_floor_bands": bool(mission.get("floor_search_bands_m")) or len(floor_levels) >= 2,
        "overflight_forbidden": bool(mission.get("overflight_forbidden")) and bool(anti_rules.get("roof_or_high_altitude_pass_does_not_score_targets")),
        "boundary_bypass_penalized": bool(anti_rules.get("outside_boundary_detour_is_violation")) or bool(anti_rules.get("trajectory_must_remain_inside_search_region")),
        "window_hover_penalized": bool(anti_rules.get("window_hover_without_entry_is_violation")),
        "target_credit_requirements_declared": len(target_credit_requires) >= 3,
    }
    rule_hardened = all(anti_exploit_gates.values())

    descriptor_probe = {
        "scene_scale": _norm(scale, 100.0),
        "route_tortuosity": _norm(tortuosity, 3.0),
        "start_dispersion": _norm(_xy_spread(starts), 40.0),
        "target_dispersion": _norm(_xy_spread(targets), 60.0),
        "vertical_profile": _norm(_z_span(waypoints + starts + targets), 30.0),
        "indoor_fraction": len(indoor_waypoints) / max(1, len(waypoints)),
    }
    task_diversity_score = mean(descriptor_probe.values()) if descriptor_probe else 0.0

    return {
        "scene_key": scene_key,
        "title": manifest.get("title"),
        "family": _scene_family(scene_key, task_type),
        "complexity_tag": _complexity_tag(scene_key, manifest),
        "manifest_path": str(path),
        "usd_path": manifest.get("usd_path"),
        "screenshot_path": screenshot.get("path"),
        "counts": {
            "starts": len(starts),
            "targets": len(targets),
            "waypoints": len(waypoints),
            "entry_points": len(entry_points),
            "indoor_waypoints": len(indoor_waypoints),
            "floor_levels": len(floor_levels),
        },
        "geometry": {
            "region_area_m2_proxy": area,
            "route_length_m_proxy": route_length,
            "route_direct_distance_m_proxy": direct,
            "route_tortuosity": tortuosity,
            "start_xy_spread_m_proxy": _xy_spread(starts),
            "target_xy_spread_m_proxy": _xy_spread(targets),
            "vertical_span_m_proxy": _z_span(waypoints + starts + targets),
        },
        "descriptor_probe": descriptor_probe,
        "task_diversity_score": task_diversity_score,
        "readiness_gates": gates,
        "anti_exploit_gates": anti_exploit_gates,
        "rule_hardened_against_shortcuts": rule_hardened,
        "ready_for_high_fidelity_rollout_wiring": ready,
        "intended_use": manifest.get("intended_use", "high_fidelity_validation_layer"),
    }


def _collect(scene_root: Path) -> list[Path]:
    return sorted(scene_root.glob("*/**/*_manifest.json"))


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    rows = report["scenes"]
    lines = [
        "# High-Fidelity Scene Manifest Audit",
        "",
        "This audit checks whether exported IsaacLab/IsaacSim scenes contain reusable search-rescue task semantics, not just visual assets.",
        "",
        f"- Scene root: `{report['scene_root']}`",
        f"- Scene count: {report['scene_count']}",
        f"- Ready scenes: {report['ready_scene_count']}",
        f"- Mean task diversity score: {report['mean_task_diversity_score']:.3f}",
        "",
        "| Scene | Family | Ready | Rule-hardened | Complexity | Starts | Targets | Waypoints | Indoor WPs | Floors | Area proxy | Route proxy | Diversity | Screenshot |",
        "|---|---|:---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        counts = row["counts"]
        geom = row["geometry"]
        lines.append(
            "| {scene} | {family} | {ready} | {hardened} | {complexity} | {starts} | {targets} | {waypoints} | {indoor} | {floors} | {area:.1f} | {route:.1f} | {diversity:.3f} | `{shot}` |".format(
                scene=row["title"],
                family=row["family"],
                ready="yes" if row["ready_for_high_fidelity_rollout_wiring"] else "no",
                hardened="yes" if row["rule_hardened_against_shortcuts"] else "no",
                complexity=row["complexity_tag"],
                starts=counts["starts"],
                targets=counts["targets"],
                waypoints=counts["waypoints"],
                indoor=counts["indoor_waypoints"],
                floors=counts["floor_levels"],
                area=geom["region_area_m2_proxy"],
                route=geom["route_length_m_proxy"],
                diversity=row["task_diversity_score"],
                shot=row.get("screenshot_path") or "",
            )
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            "- Use `downtown`, `city`, `forest`, `building`, `warehouse`, `hospital`, and `urban` as the high-fidelity scene family.",
            "- Treat `Rule-hardened=yes` scenes as the primary anti-shortcut validation layer; ordinary ready scenes are useful for visual/domain diversity but weaker for claims about indoor search constraints.",
            "- Treat these scenes as the IsaacLab validation layer until a candidate-policy rollout adapter consumes `drone_starts`, `targets`, `waypoints`, and `region`.",
            "- Keep SAREnv as a low-diversity boundary/diagnostic evaluator, not the main QD victory domain.",
            "- Do not claim rotor-level policy learning from these scene manifests alone; they only certify task geometry and visual assets.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-root", default=str(DEFAULT_SCENE_ROOT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()

    scene_root = Path(args.scene_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scenes = [_audit_manifest(path) for path in _collect(scene_root)]
    scores = [float(row["task_diversity_score"]) for row in scenes]
    report = {
        "schema": "md_qd_swarm_high_fidelity_scene_manifest_audit_v1",
        "scene_root": str(scene_root),
        "scene_count": len(scenes),
        "ready_scene_count": sum(1 for row in scenes if row["ready_for_high_fidelity_rollout_wiring"]),
        "mean_task_diversity_score": mean(scores) if scores else 0.0,
        "scenes": scenes,
        "next_required_step": "wire manifest mission_semantics into a deterministic candidate-policy rollout adapter",
    }
    json_path = output_dir / "high_fidelity_scene_manifest_audit.json"
    md_path = output_dir / "high_fidelity_scene_manifest_audit.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    _write_markdown(report, md_path)
    print(json.dumps({"json": str(json_path), "md": str(md_path), "ready": report["ready_scene_count"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
