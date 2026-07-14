"""Audit high-fidelity scene manifests for anti-shortcut experiment rules.

This is a scene contract audit, not an algorithm-score audit.  It checks that a
scene has enough explicit rule geometry and manifest semantics to support
urban/indoor UAV search-rescue claims without obvious shortcut leakage.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENE_ROOT = ROOT / "isaaclab_high_fidelity_scenes"
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "patch149_scene_rule_contract_audit"

REQUIRED_TARGET_CREDIT_RULES = {
    "inside_formal_scoring_volume",
    "entry_gate_sequence_before_indoor_target_credit",
    "minimum_indoor_waypoint_fraction",
    "floor_band_match_for_target_floor",
    "no_window_or_cutaway_line_of_sight_credit",
}

REQUIRED_ANTI_EXPLOIT_RULES = {
    "grounded_city_base_required",
    "trajectory_must_remain_inside_search_region",
    "must_reach_entry_before_scoring_indoor_targets",
    "target_credit_requires_indoor_waypoint_coverage",
    "roof_or_high_altitude_pass_does_not_score_targets",
    "window_hover_without_entry_is_violation",
    "outside_boundary_detour_is_violation",
    "formal_scoring_volume_enforced",
    "floor_band_deviation_is_violation",
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _point(item: Any) -> tuple[float, float, float] | None:
    if not isinstance(item, (list, tuple)) or len(item) < 2:
        return None
    try:
        z = item[2] if len(item) > 2 else 0.0
        return (float(item[0]), float(item[1]), float(z))
    except (TypeError, ValueError):
        return None


def _points(items: Any) -> list[tuple[float, float, float]]:
    if not isinstance(items, list):
        return []
    return [point for item in items if (point := _point(item)) is not None]


def _float(value: Any, default: float = 0.0) -> float:
    try:
        value = float(value)
        if math.isnan(value) or math.isinf(value):
            return default
        return value
    except (TypeError, ValueError):
        return default


def _prim_leaf(path: str) -> str:
    return str(path).rstrip("/").split("/")[-1]


def _usd_has_prim(usd_text: str, prim_path: str) -> bool:
    leaf = re.escape(_prim_leaf(prim_path))
    return bool(re.search(rf'\b(?:def|over)(?:\s+\w+)?\s+"{leaf}"', usd_text))


def _usd_prim_has_collision(usd_text: str, prim_path: str) -> bool:
    leaf = re.escape(_prim_leaf(prim_path))
    match = re.search(rf'\b(?:def|over)\s+\w+\s+"{leaf}"\s*\((.*?)\)\s*\{{', usd_text, flags=re.DOTALL)
    if not match:
        return False
    return "PhysicsCollisionAPI" in match.group(1)


def _inside_bounds(point: tuple[float, float, float], bounds: list[Any], *, tol: float = 1e-6) -> bool:
    if len(bounds) < 6:
        return False
    xmin, xmax, ymin, ymax, zmin, zmax = [_float(item) for item in bounds[:6]]
    x, y, z = point
    return xmin - tol <= x <= xmax + tol and ymin - tol <= y <= ymax + tol and zmin - tol <= z <= zmax + tol


def _inside_any_floor_band(point: tuple[float, float, float], bands: list[Any], tolerance: float) -> bool:
    z = point[2]
    for raw in bands:
        if not isinstance(raw, list) or len(raw) < 2:
            continue
        lo, hi = _float(raw[0]), _float(raw[1])
        if lo - tolerance <= z <= hi + tolerance:
            return True
    return False


def _add_issue(bucket: list[str], condition: bool, message: str) -> None:
    if not condition:
        bucket.append(message)


def audit_manifest(path: Path) -> dict[str, Any]:
    manifest = _read_json(path)
    mission = manifest.get("mission_semantics") if isinstance(manifest.get("mission_semantics"), dict) else {}
    usd_path = Path(str(manifest.get("usd_path") or ""))
    usd_text = usd_path.read_text(encoding="utf-8", errors="ignore") if usd_path.is_file() else ""

    failures: list[str] = []
    warnings: list[str] = []
    scene_key = str(manifest.get("scene_key") or path.parent.name)
    requires_entry = bool(mission.get("requires_building_entry"))
    visual_cutaway = bool(mission.get("visual_cutaway_for_debug_only"))
    target_markers_debug_only = bool(mission.get("target_markers_debug_only"))
    formal_sensor_ignores_debug_markers = bool(mission.get("formal_sensor_ignores_debug_markers"))
    debug_marker_prims = list(mission.get("debug_marker_prims") or [])

    _add_issue(failures, usd_path.is_file(), f"USD missing: {usd_path}")
    _add_issue(failures, bool(mission), "mission_semantics missing")
    _add_issue(failures, bool(mission.get("physical_ground_prims")), "physical_ground_prims missing")
    _add_issue(failures, bool(mission.get("closed_indoor_volume_proxy_prims")) or not requires_entry, "closed indoor proxy prims missing")
    _add_issue(failures, bool(mission.get("search_volume_bounds_m")), "search_volume_bounds_m missing")
    _add_issue(failures, bool(mission.get("formal_scoring_volume_m")), "formal_scoring_volume_m missing")

    missing_credit = sorted(REQUIRED_TARGET_CREDIT_RULES - set(mission.get("target_credit_requires") or []))
    _add_issue(failures, not missing_credit, "target_credit_requires missing: " + ", ".join(missing_credit))
    anti_rules = mission.get("anti_exploit_rules") if isinstance(mission.get("anti_exploit_rules"), dict) else {}
    missing_anti = sorted(item for item in REQUIRED_ANTI_EXPLOIT_RULES if not bool(anti_rules.get(item)))
    _add_issue(failures, not missing_anti, "anti_exploit_rules missing/false: " + ", ".join(missing_anti))

    if usd_text:
        for prim in mission.get("physical_ground_prims") or []:
            _add_issue(failures, _usd_has_prim(usd_text, str(prim)), f"ground prim absent in USD: {prim}")
            _add_issue(failures, _usd_prim_has_collision(usd_text, str(prim)), f"ground prim lacks PhysicsCollisionAPI: {prim}")
        for prim in mission.get("closed_indoor_volume_proxy_prims") or []:
            _add_issue(failures, _usd_has_prim(usd_text, str(prim)), f"closed-indoor proxy absent in USD: {prim}")
        for prim in mission.get("formal_front_wall_prims") or []:
            _add_issue(failures, _usd_has_prim(usd_text, str(prim)), f"formal front wall absent in USD: {prim}")
            _add_issue(failures, _usd_prim_has_collision(usd_text, str(prim)), f"formal front wall lacks PhysicsCollisionAPI: {prim}")

    formal_volume = list(mission.get("formal_scoring_volume_m") or [])
    search_bounds = list(mission.get("search_volume_bounds_m") or [])
    region = list(mission.get("region") or [])
    if len(formal_volume) >= 6:
        formal_width = _float(formal_volume[1]) - _float(formal_volume[0])
        formal_depth = _float(formal_volume[3]) - _float(formal_volume[2])
        foundation_x = 2.0 * _float(mission.get("foundation_half_extent_x_m"))
        foundation_y = 2.0 * _float(mission.get("foundation_half_extent_y_m"))
        surrounding_x = 2.0 * _float(mission.get("surrounding_terrain_half_extent_x_m"))
        surrounding_y = 2.0 * _float(mission.get("surrounding_terrain_half_extent_y_m"))
        _add_issue(failures, foundation_x >= formal_width and foundation_y >= formal_depth, "foundation does not cover formal scoring volume")
        if surrounding_x > 0.0 or surrounding_y > 0.0:
            _add_issue(failures, surrounding_x >= foundation_x and surrounding_y >= foundation_y, "surrounding terrain is smaller than city foundation")
    if len(region) >= 4 and len(formal_volume) >= 6:
        _add_issue(
            warnings,
            _float(region[2]) <= (_float(formal_volume[1]) - _float(formal_volume[0])) + 1e-6
            and _float(region[3]) <= (_float(formal_volume[3]) - _float(formal_volume[2])) + 1e-6,
            "2D search region is larger than formal scoring volume",
        )
    if search_bounds and formal_volume:
        _add_issue(warnings, search_bounds == formal_volume, "search bounds and formal scoring volume differ; check if intentional")

    starts = _points(mission.get("drone_starts"))
    waypoints = _points(mission.get("waypoints"))
    targets = _points(mission.get("targets"))
    entry_points = _points(mission.get("entry_points"))
    indoor_waypoints = _points(mission.get("indoor_waypoints"))
    for label, points in (("start", starts), ("waypoint", waypoints), ("target", targets), ("entry", entry_points), ("indoor_waypoint", indoor_waypoints)):
        for index, point in enumerate(points):
            _add_issue(failures, _inside_bounds(point, formal_volume), f"{label}[{index}] outside formal scoring volume: {point}")

    floor_bands = list(mission.get("floor_search_bands_m") or [])
    floor_tolerance = _float(mission.get("floor_band_tolerance_m"), 0.0)
    if requires_entry:
        _add_issue(failures, bool(entry_points), "requires entry but entry_points are missing")
        _add_issue(failures, bool(indoor_waypoints), "requires entry but indoor_waypoints are missing")
        minimum_floor_transitions = int(_float(anti_rules.get("minimum_floor_transition_count"), 0.0))
        needs_multi_floor_bands = minimum_floor_transitions > 0 or len(mission.get("floor_levels_m") or []) >= 2
        _add_issue(failures, len(floor_bands) >= 1, "indoor task needs at least one floor band")
        _add_issue(
            failures,
            (not needs_multi_floor_bands) or len(floor_bands) >= 2,
            "indoor multi-floor task needs at least two floor bands",
        )
        for index, target in enumerate(targets):
            _add_issue(failures, _inside_any_floor_band(target, floor_bands, floor_tolerance), f"target[{index}] is outside all floor bands: {target}")
        for index, point in enumerate(indoor_waypoints):
            _add_issue(warnings, _inside_any_floor_band(point, floor_bands, floor_tolerance), f"indoor waypoint[{index}] outside floor bands: {point}")

    if visual_cutaway:
        _add_issue(failures, bool(anti_rules.get("visual_cutaway_is_debug_only_not_a_valid_entry")), "cutaway present but not explicitly debug-only/no-entry")
        _add_issue(failures, "no_window_or_cutaway_line_of_sight_credit" in set(mission.get("target_credit_requires") or []), "cutaway present but line-of-sight no-credit rule missing")

    if debug_marker_prims:
        _add_issue(failures, target_markers_debug_only, "debug marker prims exist but target_markers_debug_only is false/missing")
        _add_issue(failures, formal_sensor_ignores_debug_markers, "debug marker prims exist but formal_sensor_ignores_debug_markers is false/missing")
        _add_issue(
            failures,
            "debug_target_markers_not_sensor_observations" in set(mission.get("target_credit_requires") or []),
            "debug marker no-sensor rule missing from target_credit_requires",
        )
        for prim in debug_marker_prims:
            _add_issue(warnings, _usd_has_prim(usd_text, str(prim)), f"debug marker prim listed but absent in USD: {prim}")
    elif "victim_beacon" in usd_text or "IndoorTargets" in usd_text:
        warnings.append("USD appears to contain target markers, but debug_marker_prims is not declared")

    screenshot = manifest.get("screenshot") if isinstance(manifest.get("screenshot"), dict) else {}
    extra = manifest.get("extra_screenshots") if isinstance(manifest.get("extra_screenshots"), list) else []
    if screenshot:
        screenshot_path = Path(str(screenshot.get("path") or ""))
        _add_issue(warnings, screenshot_path.is_file(), f"overview screenshot missing: {screenshot_path}")
        _add_issue(warnings, bool(screenshot.get("nonblank", False)), "overview screenshot is not marked nonblank")
    if scene_key == "downtown":
        extra_views = {str(item.get("view")) for item in extra if isinstance(item, dict)}
        _add_issue(warnings, "street_entry_low" in extra_views, "downtown street_entry_low QA screenshot missing")
        _add_issue(warnings, "tower_cutaway_indoor" in extra_views, "downtown tower_cutaway_indoor debug screenshot missing")

    passed = not failures
    return {
        "scene_key": scene_key,
        "manifest": str(path),
        "usd_path": str(usd_path),
        "passed": passed,
        "failure_count": len(failures),
        "warning_count": len(warnings),
        "failures": failures,
        "warnings": warnings,
        "rule_summary": {
            "requires_building_entry": requires_entry,
            "visual_cutaway_for_debug_only": visual_cutaway,
            "target_markers_debug_only": target_markers_debug_only,
            "formal_sensor_ignores_debug_markers": formal_sensor_ignores_debug_markers,
            "debug_marker_count": len(debug_marker_prims),
            "physical_ground_count": len(mission.get("physical_ground_prims") or []),
            "closed_indoor_proxy_count": len(mission.get("closed_indoor_volume_proxy_prims") or []),
            "grounding_version": mission.get("grounding_version"),
        },
    }


def _write_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# High-Fidelity Scene Rule Contract Audit",
        "",
        f"- Scene root: `{payload['scene_root']}`",
        f"- Manifests: `{payload['manifest_count']}`",
        f"- Passed: `{payload['passed_count']}/{payload['manifest_count']}`",
        "",
        "| Scene | Passed | Failures | Warnings | Grounding | Ground prims | Indoor proxies | Debug markers |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for item in payload["scenes"]:
        summary = item["rule_summary"]
        lines.append(
            "| "
            + " | ".join(
                [
                    item["scene_key"],
                    str(item["passed"]),
                    str(item["failure_count"]),
                    str(item["warning_count"]),
                    str(summary.get("grounding_version") or ""),
                    str(summary.get("physical_ground_count", 0)),
                    str(summary.get("closed_indoor_proxy_count", 0)),
                    str(summary.get("debug_marker_count", 0)),
                ]
            )
            + " |"
        )
    for item in payload["scenes"]:
        if not item["failures"] and not item["warnings"]:
            continue
        lines.extend(["", f"## {item['scene_key']}", ""])
        if item["failures"]:
            lines.append("Failures:")
            lines.extend(f"- {failure}" for failure in item["failures"])
        if item["warnings"]:
            lines.append("")
            lines.append("Warnings:")
            lines.extend(f"- {warning}" for warning in item["warnings"])
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- This audit only proves that the scene contract is explicit enough to support rule-aware evaluation.",
            "- It does not prove rotor-level quadrotor control, perception realism, or closed-loop IsaacLab policy performance.",
            "- Any formal experiment using visible debug markers must also prove that formal sensors and scoring ignore them.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-root", default=str(DEFAULT_SCENE_ROOT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--scene-key", default="")
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    scene_root = Path(args.scene_root)
    manifests = sorted(scene_root.glob("*/**/*_manifest.json"))
    if args.scene_key:
        manifests = [path for path in manifests if args.scene_key.lower() in str(path).lower()]
    scenes = [audit_manifest(path) for path in manifests]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "md_qd_swarm_high_fidelity_scene_rule_contract_audit_v1",
        "scene_root": str(scene_root),
        "manifest_count": len(scenes),
        "passed_count": sum(1 for scene in scenes if scene["passed"]),
        "scenes": scenes,
        "all_passed": bool(scenes) and all(scene["passed"] for scene in scenes),
    }
    json_path = output_dir / "scene_rule_contract_audit.json"
    md_path = output_dir / "scene_rule_contract_audit.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    _write_markdown(payload, md_path)
    print(json.dumps({"json": str(json_path), "md": str(md_path), "all_passed": payload["all_passed"]}, indent=2))
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
