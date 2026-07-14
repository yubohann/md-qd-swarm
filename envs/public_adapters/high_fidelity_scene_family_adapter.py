"""High-fidelity scene-family evaluator contract.

This adapter consumes the IsaacSim/IsaacLab scene manifests exported by
`scripts/build_high_fidelity_search_rescue_scenes.py`.  It is deliberately a
deterministic high-level rollout proxy over scene geometry, not a rotor-level
quadrotor controller.  The next IsaacLab step can use the artifact trajectory
payload from this module to run cf2x replay/rollout.
"""

from __future__ import annotations

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from envs.mission_spec import MissionSpec


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCENE_ROOT = ROOT / "isaaclab_high_fidelity_scenes"


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _stable_noise(candidate_id: str, scene_key: str, metric: str, scale: float = 0.035) -> float:
    digest = hashlib.sha1(f"{candidate_id}:{scene_key}:{metric}".encode("utf-8")).hexdigest()
    value = int(digest[:10], 16) / float(0xFFFFFFFFFF)
    return (value - 0.5) * 2.0 * scale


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
    points: list[tuple[float, float, float]] = []
    for item in items:
        point = _point(item)
        if point is not None:
            points.append(point)
    return points


def _distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _path_length(points: list[tuple[float, float, float]]) -> float:
    return sum(_distance(a, b) for a, b in zip(points, points[1:]))


def _xy_spread(points: list[tuple[float, float, float]]) -> float:
    if len(points) <= 1:
        return 0.0
    xs = [item[0] for item in points]
    ys = [item[1] for item in points]
    return math.sqrt(pstdev(xs) ** 2 + pstdev(ys) ** 2)


def _z_span(points: list[tuple[float, float, float]]) -> float:
    if not points:
        return 0.0
    zs = [item[2] for item in points]
    return max(zs) - min(zs)


def _region_area(region: Any) -> float:
    if not isinstance(region, list) or len(region) < 4:
        return 0.0
    try:
        return abs(float(region[2]) * float(region[3]))
    except (TypeError, ValueError):
        return 0.0


def _norm(value: float, scale: float) -> float:
    if scale <= 0.0:
        return 0.0
    return _clip(value / scale)


def _excess(value: float, limit: float) -> float:
    """Normalize only the part of a proxy that exceeds a formal rule limit."""

    limit = _clip(limit)
    if limit >= 1.0:
        return 0.0
    return _clip((float(value) - limit) / (1.0 - limit))


def _float_value(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _complexity(scene_key: str, manifest: dict[str, Any], mission: dict[str, Any]) -> float:
    text = json.dumps({"scene_key": scene_key, "mission": mission, "description": manifest.get("description")}, ensure_ascii=False).lower()
    score = 0.20
    for token, weight in (
        ("city", 0.16),
        ("downtown", 0.22),
        ("highrise", 0.20),
        ("multi_floor", 0.18),
        ("indoor", 0.17),
        ("enterable", 0.16),
        ("vehicle", 0.08),
        ("street_canyon", 0.10),
        ("rivermark", 0.16),
        ("forest", 0.20),
        ("mountain", 0.16),
        ("warehouse", 0.12),
        ("hospital", 0.10),
        ("office", 0.10),
        ("occlusion", 0.14),
        ("collapse", 0.16),
        ("rubble", 0.12),
    ):
        if token in text:
            score += weight
    return _clip(score)


def _manifest_scene(manifest_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mission = manifest.get("mission_semantics") or {}
    starts = _points(mission.get("drone_starts"))
    targets = _points(mission.get("targets"))
    waypoints = _points(mission.get("waypoints"))
    entry_points = _points(mission.get("entry_points"))
    indoor_waypoints = _points(mission.get("indoor_waypoints"))
    area = _region_area(mission.get("region"))
    route = _path_length(waypoints)
    direct = _distance(waypoints[0], waypoints[-1]) if len(waypoints) >= 2 else 0.0
    tortuosity = route / direct if direct > 1e-9 else 0.0
    scene_key = str(manifest.get("scene_key") or manifest_path.parent.name)
    complexity = _complexity(scene_key, manifest, mission)
    raw_floor_levels = mission.get("floor_levels_m")
    floor_levels: list[float] = []
    if isinstance(raw_floor_levels, list):
        floor_levels = [_float_value(item) for item in raw_floor_levels]
    requires_building_entry = bool(mission.get("requires_building_entry"))
    overflight_forbidden = bool(mission.get("overflight_forbidden"))
    altitude_ceiling = _float_value(mission.get("altitude_ceiling_m"))
    street_canyon_altitude_ceiling = _float_value(mission.get("street_canyon_altitude_ceiling_m"))
    indoor_altitude_ceiling = _float_value(mission.get("indoor_altitude_ceiling_m"))
    floor_band_tolerance = _float_value(mission.get("floor_band_tolerance_m"), 0.0)
    terrain_surface_z = _float_value(mission.get("terrain_surface_z_m"), 0.0)
    street_surface_z = _float_value(mission.get("street_surface_z_m"), terrain_surface_z)
    foundation_half_extent_x = _float_value(mission.get("foundation_half_extent_x_m"), 0.0)
    foundation_half_extent_y = _float_value(mission.get("foundation_half_extent_y_m"), 0.0)
    physical_ground_prims = mission.get("physical_ground_prims") if isinstance(mission.get("physical_ground_prims"), list) else []
    closed_indoor_volume_proxy_prims = (
        mission.get("closed_indoor_volume_proxy_prims")
        if isinstance(mission.get("closed_indoor_volume_proxy_prims"), list)
        else []
    )
    search_volume_bounds = mission.get("search_volume_bounds_m") if isinstance(mission.get("search_volume_bounds_m"), list) else []
    formal_scoring_volume = mission.get("formal_scoring_volume_m") if isinstance(mission.get("formal_scoring_volume_m"), list) else []
    entry_gate_sequence_required = bool(mission.get("entry_gate_sequence_required"))
    visual_cutaway_for_debug_only = bool(mission.get("visual_cutaway_for_debug_only"))
    debug_marker_prims = mission.get("debug_marker_prims") if isinstance(mission.get("debug_marker_prims"), list) else []
    target_markers_debug_only = bool(mission.get("target_markers_debug_only"))
    formal_sensor_ignores_debug_markers = bool(mission.get("formal_sensor_ignores_debug_markers"))
    target_credit_requires = (
        mission.get("target_credit_requires") if isinstance(mission.get("target_credit_requires"), list) else []
    )
    indoor_fraction = len(indoor_waypoints) / max(1, len(waypoints))
    entry_route_length = _path_length([entry_points[0], *indoor_waypoints]) if entry_points and indoor_waypoints else 0.0
    descriptor_probe = {
        "scene_scale": _norm(math.sqrt(area), 100.0),
        "route_tortuosity": _norm(tortuosity, 3.0),
        "start_dispersion": _norm(_xy_spread(starts), 40.0),
        "target_dispersion": _norm(_xy_spread(targets), 60.0),
        "vertical_profile": _norm(_z_span(waypoints + starts + targets), 30.0),
        "indoor_fraction": _clip(indoor_fraction),
        "entry_route_depth": _norm(entry_route_length, 90.0),
        "floor_count": _norm(float(len(floor_levels)), 5.0),
        "ceiling_strictness": _clip(1.0 - _norm(altitude_ceiling, 35.0)) if altitude_ceiling > 0.0 else 0.0,
    }
    return {
        "scene_key": scene_key,
        "title": str(manifest.get("title") or manifest_path.parent.name),
        "manifest_path": str(manifest_path),
        "usd_path": str(manifest.get("usd_path") or ""),
        "screenshot_path": str((manifest.get("screenshot") or {}).get("path") or ""),
        "starts": starts,
        "targets": targets,
        "waypoints": waypoints,
        "entry_points": entry_points,
        "indoor_waypoints": indoor_waypoints,
        "area": area,
        "route_length": route,
        "route_tortuosity": tortuosity,
        "start_spread": _xy_spread(starts),
        "target_spread": _xy_spread(targets),
        "vertical_span": _z_span(waypoints + starts + targets),
        "floor_levels": floor_levels,
        "floor_count": len(floor_levels),
        "requires_building_entry": requires_building_entry,
        "overflight_forbidden": overflight_forbidden,
        "targets_inside_building": bool(mission.get("targets_inside_building")),
        "altitude_ceiling_m": altitude_ceiling,
        "street_canyon_altitude_ceiling_m": street_canyon_altitude_ceiling,
        "indoor_altitude_ceiling_m": indoor_altitude_ceiling,
        "floor_band_tolerance_m": floor_band_tolerance,
        "terrain_surface_z_m": terrain_surface_z,
        "street_surface_z_m": street_surface_z,
        "foundation_half_extent_x_m": foundation_half_extent_x,
        "foundation_half_extent_y_m": foundation_half_extent_y,
        "physical_ground_prims": physical_ground_prims,
        "physical_grounding_present": bool(physical_ground_prims) and foundation_half_extent_x > 0.0 and foundation_half_extent_y > 0.0,
        "search_volume_bounds_m": search_volume_bounds,
        "search_volume_bounds_present": len(search_volume_bounds) >= 6,
        "formal_scoring_volume_m": formal_scoring_volume,
        "closed_indoor_volume_proxy_prims": closed_indoor_volume_proxy_prims,
        "closed_indoor_volume_proxy_present": bool(closed_indoor_volume_proxy_prims),
        "entry_gate_sequence_required": entry_gate_sequence_required,
        "visual_cutaway_for_debug_only": visual_cutaway_for_debug_only,
        "debug_marker_prims": debug_marker_prims,
        "target_markers_debug_only": target_markers_debug_only,
        "formal_sensor_ignores_debug_markers": formal_sensor_ignores_debug_markers,
        "target_credit_requires": target_credit_requires,
        "indoor_fraction": _clip(indoor_fraction),
        "entry_route_length": entry_route_length,
        "anti_exploit_rules": mission.get("anti_exploit_rules") if isinstance(mission.get("anti_exploit_rules"), dict) else {},
        "complexity": complexity,
        "task_diversity_score": mean(descriptor_probe.values()),
        "descriptor_probe": descriptor_probe,
    }


@lru_cache(maxsize=8)
def _load_all_scenes(scene_root_raw: str) -> tuple[dict[str, Any], ...]:
    scene_root = Path(scene_root_raw)
    manifests = sorted(scene_root.glob("*/**/*_manifest.json"))
    scenes = [_manifest_scene(path) for path in manifests]
    ready = [
        item
        for item in scenes
        if Path(item["usd_path"]).is_file()
        and Path(item["screenshot_path"]).is_file()
        and item["targets"]
        and item["waypoints"]
        and item["starts"]
    ]
    return tuple(ready)


def _selected_scenes(mission: MissionSpec) -> list[dict[str, Any]]:
    raw = mission.raw
    scene_root = str(raw.get("scene_manifest_root") or DEFAULT_SCENE_ROOT)
    scenes = list(_load_all_scenes(scene_root))
    requested = raw.get("scene_keys")
    if requested:
        by_key: dict[str, dict[str, Any]] = {}
        for scene in scenes:
            by_key[str(scene["scene_key"])] = scene
            by_key[str(scene["title"])] = scene
        ordered: list[dict[str, Any]] = []
        for item in requested:
            scene = by_key.get(str(item))
            if scene is not None and scene not in ordered:
                ordered.append(scene)
        scenes = ordered
    if not scenes:
        raise FileNotFoundError(f"No ready high-fidelity scene manifests found under {scene_root}")
    constraints = raw.get("task_constraints") if isinstance(raw.get("task_constraints"), dict) else {}
    if constraints:
        constrained: list[dict[str, Any]] = []
        for scene in scenes:
            item = dict(scene)
            waypoints = list(item.get("waypoints") or [])
            starts = list(item.get("starts") or [])
            if bool(constraints.get("requires_building_entry")):
                item["requires_building_entry"] = True
                if not item.get("entry_points"):
                    item["entry_points"] = waypoints[:1] or starts[:1]
                if not item.get("indoor_waypoints"):
                    item["indoor_waypoints"] = waypoints
                    item["indoor_fraction"] = 1.0 if waypoints else float(item.get("indoor_fraction", 0.0))
            if bool(constraints.get("overflight_forbidden")):
                item["overflight_forbidden"] = True
            if bool(constraints.get("targets_inside_building")):
                item["targets_inside_building"] = True
            for raw_key, scene_key in (
                ("street_canyon_altitude_ceiling_m", "street_canyon_altitude_ceiling_m"),
                ("indoor_altitude_ceiling_m", "indoor_altitude_ceiling_m"),
                ("altitude_ceiling_m", "altitude_ceiling_m"),
                ("floor_band_tolerance_m", "floor_band_tolerance_m"),
                ("terrain_surface_z_m", "terrain_surface_z_m"),
                ("street_surface_z_m", "street_surface_z_m"),
                ("foundation_half_extent_x_m", "foundation_half_extent_x_m"),
                ("foundation_half_extent_y_m", "foundation_half_extent_y_m"),
            ):
                if raw_key in constraints and not item.get(scene_key):
                    item[scene_key] = _float_value(constraints.get(raw_key))
            constrained.append(item)
        scenes = constrained
    return scenes


def _gene_profile(values: dict[str, Any], mission: MissionSpec) -> dict[str, float]:
    top_k = float(values.get("neighbor_top_k", mission.communication_top_k))
    comm_radius = float(values.get("communication_radius", 12.0))
    dropout = float(values.get("dropout_rate", 0.1))
    scout = float(values.get("scout_ratio", 0.2))
    relay = float(values.get("relay_ratio", 0.15))
    leader = float(values.get("leader_ratio", 0.15))
    coverage_weight = float(values.get("coverage_weight", 1.0))
    formation_weight = float(values.get("formation_weight", 1.0))
    success_weight = float(values.get("success_weight", 1.0))
    time_penalty = float(values.get("time_penalty", 0.1))
    obstacle_density = float(values.get("obstacle_density", mission.obstacle_density))
    target_density = float(values.get("target_density", mission.target_density))
    return {
        "top_k_norm": _clip(top_k / 8.0),
        "comm_radius_norm": _clip((comm_radius - 4.0) / 21.0),
        "comm_load_gene": _clip(0.34 * (top_k / 8.0) + 0.36 * (comm_radius / 25.0) + 0.30 * (1.0 - dropout)),
        "scout": _clip(scout),
        "relay": _clip(relay),
        "leader": _clip(leader),
        "coverage_weight": _clip(coverage_weight / 2.5),
        "formation_weight": _clip(formation_weight / 2.5),
        "success_weight": _clip(success_weight / 2.5),
        "time_pressure": _clip(1.0 - time_penalty),
        "obstacle_density": _clip(obstacle_density),
        "target_density": _clip(target_density),
        "dropout": _clip(dropout),
    }


def _evaluate_scene(scene: dict[str, Any], candidate_id: str, profile: dict[str, float], fidelity_cost: float) -> tuple[dict[str, float], dict[str, Any]]:
    scene_key = str(scene["scene_key"])
    complexity = float(scene["complexity"])
    diversity = float(scene["task_diversity_score"])
    route_scale = _norm(float(scene["route_length"]), 180.0)
    area_scale = _norm(math.sqrt(float(scene["area"])), 110.0)
    target_spread = _norm(float(scene["target_spread"]), 70.0)
    vertical = _norm(float(scene["vertical_span"]), 30.0)
    tortuosity = _norm(float(scene["route_tortuosity"]), 3.0)
    requires_entry = 1.0 if scene.get("requires_building_entry") else 0.0
    overflight_forbidden = 1.0 if scene.get("overflight_forbidden") else 0.0
    indoor_fraction = _clip(float(scene.get("indoor_fraction", 0.0)))
    floor_count = _norm(float(scene.get("floor_count", 0.0)), 5.0)
    altitude_ceiling = float(scene.get("altitude_ceiling_m", 0.0) or 0.0)
    street_canyon_ceiling = float(scene.get("street_canyon_altitude_ceiling_m", 0.0) or 0.0)
    indoor_altitude_ceiling = float(scene.get("indoor_altitude_ceiling_m", 0.0) or 0.0)
    floor_band_tolerance = float(scene.get("floor_band_tolerance_m", 0.0) or 0.0)
    foundation_half_extent_x = float(scene.get("foundation_half_extent_x_m", 0.0) or 0.0)
    foundation_half_extent_y = float(scene.get("foundation_half_extent_y_m", 0.0) or 0.0)
    ceiling_strictness = _clip(1.0 - _norm(altitude_ceiling, 35.0)) if altitude_ceiling > 0.0 else 0.0
    street_ceiling_strictness = _clip(1.0 - _norm(street_canyon_ceiling, 20.0)) if street_canyon_ceiling > 0.0 else 0.0
    indoor_ceiling_strictness = _clip(1.0 - _norm(indoor_altitude_ceiling, 8.0)) if indoor_altitude_ceiling > 0.0 else 0.0
    floor_band_strictness = _clip(1.0 - _norm(floor_band_tolerance, 2.0)) if floor_band_tolerance > 0.0 else 0.0
    bounded_search_volume = 1.0 if foundation_half_extent_x > 0.0 and foundation_half_extent_y > 0.0 else 0.0
    physical_grounding_present = 1.0 if scene.get("physical_grounding_present") else 0.0
    search_volume_bounds_present = 1.0 if scene.get("search_volume_bounds_present") else 0.0
    closed_indoor_volume_proxy_present = 1.0 if scene.get("closed_indoor_volume_proxy_present") else 0.0
    entry_sequence_enforced = 1.0 if scene.get("entry_gate_sequence_required") or not scene.get("requires_building_entry") else 0.0
    cutaway_debug_only = 1.0 if scene.get("visual_cutaway_for_debug_only") else 0.0
    debug_marker_prims = list(scene.get("debug_marker_prims") or [])
    debug_marker_sensor_guard_present = (
        1.0
        if not debug_marker_prims
        or (scene.get("target_markers_debug_only") and scene.get("formal_sensor_ignores_debug_markers"))
        else 0.0
    )
    debug_marker_leak_risk = _clip((1.0 - debug_marker_sensor_guard_present) * (0.55 + 0.25 * requires_entry + 0.20 * profile["target_density"]))
    grounding_semantics_present = _clip(
        0.35 * physical_grounding_present
        + 0.25 * search_volume_bounds_present
        + 0.20 * closed_indoor_volume_proxy_present
        + 0.20 * entry_sequence_enforced
    )
    rule_geometry_integrity = _clip(0.84 * grounding_semantics_present + 0.16 * debug_marker_sensor_guard_present)

    communication_load = _clip(
        0.70 * profile["comm_load_gene"]
        + 0.14 * complexity
        + 0.08 * route_scale
        + 0.08 * profile["relay"]
        + _stable_noise(candidate_id, scene_key, "comm", 0.015)
    )
    search_dispersion = _clip(
        0.18
        + 0.48 * profile["scout"]
        + 0.22 * profile["coverage_weight"]
        + 0.18 * target_spread
        + 0.10 * area_scale
        - 0.14 * profile["leader"]
        + _stable_noise(candidate_id, scene_key, "dispersion")
    )
    formation_compactness = _clip(
        0.22
        + 0.38 * profile["leader"]
        + 0.26 * profile["formation_weight"]
        + 0.16 * communication_load
        - 0.18 * search_dispersion
        - 0.08 * area_scale
        + _stable_noise(candidate_id, scene_key, "compact", 0.028)
    )
    path_aggressiveness = _clip(
        0.22
        + 0.38 * profile["success_weight"]
        + 0.18 * profile["time_pressure"]
        + 0.18 * tortuosity
        + 0.12 * vertical
        - 0.12 * complexity
        + _stable_noise(candidate_id, scene_key, "aggression")
    )

    route_coverage = _clip(
        0.18
        + 0.34 * search_dispersion
        + 0.24 * profile["coverage_weight"]
        + 0.14 * communication_load
        - 0.18 * complexity
        - 0.08 * profile["dropout"]
        + _stable_noise(candidate_id, scene_key, "route")
    )
    entry_route_compliance = _clip(
        (1.0 - requires_entry)
        + requires_entry
        * (
            0.10
            + 0.28 * communication_load
            + 0.24 * formation_compactness
            + 0.20 * profile["relay"]
            + 0.16 * profile["leader"]
            + 0.14 * profile["coverage_weight"]
            - 0.22 * path_aggressiveness
            - 0.10 * profile["dropout"]
            + _stable_noise(candidate_id, scene_key, "entry", 0.026)
        )
    )
    indoor_search_coverage = _clip(
        (1.0 - requires_entry)
        + requires_entry
        * (
            0.08
            + 0.30 * route_coverage
            + 0.26 * entry_route_compliance
            + 0.22 * search_dispersion
            + 0.18 * communication_load
            + 0.10 * floor_count
            - 0.12 * path_aggressiveness
            + _stable_noise(candidate_id, scene_key, "indoor")
        )
    )
    floor_transition_compliance = _clip(
        (1.0 - requires_entry)
        + requires_entry
        * (
            0.12
            + 0.32 * indoor_search_coverage
            + 0.22 * entry_route_compliance
            + 0.18 * communication_load
            + 0.12 * profile["relay"]
            + 0.10 * floor_count
            - 0.12 * path_aggressiveness
            + _stable_noise(candidate_id, scene_key, "floor_transition", 0.024)
        )
    )
    overflight_violation_proxy = _clip(
        overflight_forbidden
        * (
            0.18
            + 0.40 * path_aggressiveness
            + 0.18 * ceiling_strictness
            + 0.14 * (1.0 - entry_route_compliance)
            + 0.10 * (1.0 - indoor_search_coverage)
            - 0.15 * communication_load
            - 0.10 * profile["relay"]
            + _stable_noise(candidate_id, scene_key, "overflight", 0.025)
        )
    )
    altitude_ceiling_violation_proxy = _clip(
        overflight_forbidden
        * (
            0.10
            + 0.38 * path_aggressiveness
            + 0.22 * street_ceiling_strictness
            + 0.16 * indoor_ceiling_strictness
            + 0.12 * (1.0 - entry_route_compliance)
            - 0.16 * communication_load
            - 0.08 * profile["relay"]
            + _stable_noise(candidate_id, scene_key, "altitude_ceiling", 0.023)
        )
    )
    boundary_bypass_risk = _clip(
        bounded_search_volume
        * (
            0.08
            + 0.30 * search_dispersion
            + 0.22 * path_aggressiveness
            + 0.18 * (1.0 - route_coverage)
            + 0.10 * (1.0 - search_volume_bounds_present)
            - 0.16 * formation_compactness
            - 0.12 * communication_load
            + _stable_noise(candidate_id, scene_key, "boundary_bypass", 0.021)
        )
    )
    window_hover_exploit_proxy = _clip(
        requires_entry
        * (
            0.10
            + 0.30 * profile["target_density"]
            + 0.24 * path_aggressiveness
            + 0.22 * (1.0 - entry_route_compliance)
            + 0.18 * (1.0 - indoor_search_coverage)
            + 0.10 * cutaway_debug_only * (1.0 - entry_sequence_enforced)
            + 0.08 * (1.0 - closed_indoor_volume_proxy_present)
            + 0.08 * debug_marker_leak_risk
            - 0.12 * floor_transition_compliance
            + _stable_noise(candidate_id, scene_key, "window_hover", 0.022)
        )
    )
    floor_band_violation_proxy = _clip(
        requires_entry
        * (
            0.08
            + 0.30 * (1.0 - floor_transition_compliance)
            + 0.20 * vertical
            + 0.18 * path_aggressiveness
            + 0.14 * floor_band_strictness
            - 0.14 * communication_load
            + _stable_noise(candidate_id, scene_key, "floor_band", 0.020)
        )
    )
    missing_entry_compliance = _clip(requires_entry * (1.0 - entry_route_compliance))
    missing_indoor_coverage = _clip(requires_entry * (1.0 - indoor_search_coverage))
    missing_floor_transition = _clip(requires_entry * (1.0 - floor_transition_compliance))
    shortcut_risk_score = _clip(
        0.30 * overflight_violation_proxy
        + 0.17 * missing_entry_compliance
        + 0.16 * missing_indoor_coverage
        + 0.10 * missing_floor_transition
        + 0.10 * altitude_ceiling_violation_proxy
        + 0.08 * window_hover_exploit_proxy
        + 0.05 * boundary_bypass_risk
        + 0.04 * floor_band_violation_proxy
        + 0.04 * (1.0 - rule_geometry_integrity)
        + 0.04 * debug_marker_leak_risk
    )
    target_detection_base = _clip(
        0.10
        + 0.38 * route_coverage
        + 0.26 * search_dispersion
        + 0.12 * communication_load
        + 0.08 * profile["target_density"]
        - 0.19 * complexity
        + _stable_noise(candidate_id, scene_key, "targets")
    )
    target_detection_rate = _clip(
        target_detection_base
        * (1.0 - 0.36 * requires_entry)
        + requires_entry * (0.26 * indoor_search_coverage + 0.20 * entry_route_compliance)
        - 0.18 * overflight_violation_proxy
        - 0.12 * window_hover_exploit_proxy
        - 0.08 * altitude_ceiling_violation_proxy
        - 0.12 * debug_marker_leak_risk
    )
    collision_proxy = _clip(
        0.04
        + 0.34 * path_aggressiveness * complexity
        + 0.16 * (1.0 - communication_load)
        + 0.10 * (1.0 - formation_compactness)
        - 0.08 * profile["relay"]
        + 0.16 * overflight_violation_proxy
        + 0.10 * boundary_bypass_risk
        + 0.08 * floor_band_violation_proxy
        + _stable_noise(candidate_id, scene_key, "collision", 0.025)
    )
    constraint_violation = _clip(
        0.20 * _excess(collision_proxy, 0.50)
        + 0.18 * _excess(shortcut_risk_score, 0.55)
        + 0.14 * _excess(overflight_violation_proxy, 0.60)
        + 0.12 * _excess(altitude_ceiling_violation_proxy, 0.60)
        + 0.10 * _excess(boundary_bypass_risk, 0.45)
        + 0.10 * _excess(window_hover_exploit_proxy, 0.60)
        + 0.08 * _excess(floor_band_violation_proxy, 0.55)
        + 0.08 * debug_marker_leak_risk
        + 0.04 * _excess(missing_entry_compliance, 0.55)
        + 0.02 * _excess(missing_indoor_coverage, 0.45)
        + 0.02 * _excess(missing_floor_transition, 0.50)
        + 0.10 * (1.0 - rule_geometry_integrity)
    )
    success_rate = _clip(
        0.12
        + 0.34 * target_detection_rate
        + 0.26 * route_coverage
        + 0.13 * formation_compactness
        + 0.10 * communication_load
        + 0.08 * requires_entry * entry_route_compliance
        + 0.08 * requires_entry * indoor_search_coverage
        + 0.05 * requires_entry * floor_transition_compliance
        - 0.25 * collision_proxy
        - 0.26 * overflight_violation_proxy
        - 0.18 * shortcut_risk_score
        - 0.10 * altitude_ceiling_violation_proxy
        - 0.08 * window_hover_exploit_proxy
        - 0.06 * boundary_bypass_risk
        - 0.05 * floor_band_violation_proxy
        - 0.05 * (1.0 - rule_geometry_integrity)
        + _stable_noise(candidate_id, scene_key, "success")
    )
    generalization_score = _clip(
        0.20
        + 0.28 * min(route_coverage, target_detection_rate)
        + 0.22 * diversity
        + 0.14 * (1.0 - profile["dropout"])
        + 0.10 * communication_load
        + 0.06 * requires_entry * min(entry_route_compliance, indoor_search_coverage)
        - 0.10 * abs(search_dispersion - formation_compactness)
        - 0.08 * overflight_violation_proxy
        - 0.04 * boundary_bypass_risk
        - 0.04 * window_hover_exploit_proxy
        - 0.03 * floor_band_violation_proxy
    )

    metrics = {
        "success_rate": success_rate,
        "coverage_rate": route_coverage,
        "formation_error": _clip(1.0 - formation_compactness + 0.20 * collision_proxy),
        "formation_compactness": formation_compactness,
        "search_dispersion": search_dispersion,
        "communication_load": communication_load,
        "path_aggressiveness": path_aggressiveness,
        "constraint_violation": constraint_violation,
        "generalization_score": generalization_score,
        "evaluation_cost": fidelity_cost,
        "episode_return": _clip(success_rate + 0.20 * route_coverage - 0.30 * constraint_violation),
        "completion_time": _clip(1.0 - path_aggressiveness + 0.18 * complexity),
        "path_cost": _clip(0.35 * route_scale + 0.25 * tortuosity + 0.20 * constraint_violation + 0.20 * communication_load),
        "targets_detected_rate": target_detection_rate,
        "route_coverage": route_coverage,
        "collision_proxy": collision_proxy,
        "entry_route_compliance": entry_route_compliance,
        "indoor_search_coverage": indoor_search_coverage,
        "floor_transition_compliance": floor_transition_compliance,
        "overflight_violation_proxy": overflight_violation_proxy,
        "altitude_ceiling_violation_proxy": altitude_ceiling_violation_proxy,
        "boundary_bypass_risk": boundary_bypass_risk,
        "window_hover_exploit_proxy": window_hover_exploit_proxy,
        "floor_band_violation_proxy": floor_band_violation_proxy,
        "missing_entry_compliance": missing_entry_compliance,
        "missing_indoor_coverage": missing_indoor_coverage,
        "missing_floor_transition": missing_floor_transition,
        "shortcut_risk_score": shortcut_risk_score,
        "anti_exploit_score": _clip(1.0 - shortcut_risk_score),
        "grounding_semantics_present": grounding_semantics_present,
        "physical_grounding_present": physical_grounding_present,
        "search_volume_bounds_present": search_volume_bounds_present,
        "closed_indoor_volume_proxy_present": closed_indoor_volume_proxy_present,
        "entry_sequence_enforced": entry_sequence_enforced,
        "debug_marker_sensor_guard_present": debug_marker_sensor_guard_present,
        "debug_marker_leak_risk": debug_marker_leak_risk,
        "rule_geometry_integrity": rule_geometry_integrity,
        "requires_building_entry": requires_entry,
        "indoor_fraction": indoor_fraction,
        "floor_count_scale": floor_count,
        "ceiling_strictness": ceiling_strictness,
        "street_ceiling_strictness": street_ceiling_strictness,
        "indoor_ceiling_strictness": indoor_ceiling_strictness,
        "floor_band_strictness": floor_band_strictness,
        "bounded_search_volume": bounded_search_volume,
        "scene_complexity": complexity,
        "scene_task_diversity": diversity,
        "scene_area_scale": area_scale,
        "scene_route_scale": route_scale,
        "runtime_message_density": communication_load,
        "communication_runtime_neighbor_count_mean": 8.0 * communication_load,
    }
    artifact = {
        "scene_key": scene_key,
        "title": scene["title"],
        "manifest_path": scene["manifest_path"],
        "usd_path": scene["usd_path"],
        "screenshot_path": scene["screenshot_path"],
        "waypoints": [list(point) for point in scene["waypoints"]],
        "starts": [list(point) for point in scene["starts"]],
        "targets": [list(point) for point in scene["targets"]],
        "entry_points": [list(point) for point in scene.get("entry_points", [])],
        "indoor_waypoints": [list(point) for point in scene.get("indoor_waypoints", [])],
        "requires_building_entry": bool(scene.get("requires_building_entry")),
        "overflight_forbidden": bool(scene.get("overflight_forbidden")),
        "physical_ground_prims": list(scene.get("physical_ground_prims") or []),
        "search_volume_bounds_m": list(scene.get("search_volume_bounds_m") or []),
        "formal_scoring_volume_m": list(scene.get("formal_scoring_volume_m") or []),
        "closed_indoor_volume_proxy_prims": list(scene.get("closed_indoor_volume_proxy_prims") or []),
        "debug_marker_prims": debug_marker_prims,
        "target_markers_debug_only": bool(scene.get("target_markers_debug_only")),
        "formal_sensor_ignores_debug_markers": bool(scene.get("formal_sensor_ignores_debug_markers")),
        "target_credit_requires": list(scene.get("target_credit_requires") or []),
        "metrics": metrics,
    }
    return metrics, artifact


def _aggregate(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = sorted({key for row in rows for key in row})
    return {key: mean([float(row.get(key, 0.0)) for row in rows]) for key in keys}


def _fidelity_cost(fidelity: str) -> float:
    return {
        "F0_proxy": 1.5,
        "F1_short_rollout": 3.0,
        "F2_short_finetune": 8.0,
        "F3_full_train": 22.0,
        "F4_isaaclab": 55.0,
    }.get(fidelity, 3.0)

def _representative_trajectory(scenes: list[dict[str, Any]], agent_count: int) -> list[list[list[float]]]:
    if not scenes:
        return []
    scene = scenes[0]
    waypoints = list(scene.get("waypoints") or [])
    starts = list(scene.get("starts") or [])
    if len(waypoints) < 2 or not starts:
        return []
    count = max(1, int(agent_count))
    frames: list[list[list[float]]] = []
    denom = max(1, len(waypoints) - 1)
    for step, waypoint in enumerate(waypoints):
        alpha = step / denom
        frame: list[list[float]] = []
        for agent_index in range(count):
            start = starts[agent_index % len(starts)]
            lane = agent_index - (count - 1) * 0.5
            side = -1.0 if agent_index % 2 else 1.0
            offset_x = 0.55 * lane
            offset_y = 0.42 * side * (1.0 + 0.15 * agent_index)
            x = (1.0 - alpha) * start[0] + alpha * waypoint[0] + offset_x
            y = (1.0 - alpha) * start[1] + alpha * waypoint[1] + offset_y
            z = max(0.5, (1.0 - alpha) * start[2] + alpha * waypoint[2] + 0.08 * agent_index)
            frame.append([float(x), float(y), float(z)])
        frames.append(frame)
    return frames


def evaluate_with_artifacts(
    mission: MissionSpec,
    candidate_id: str,
    values: dict[str, Any],
    *,
    fidelity: str,
    trajectory_stride: int = 4,
) -> tuple[dict[str, float], dict[str, Any]]:
    scenes = _selected_scenes(mission)
    profile = _gene_profile(values, mission)
    fidelity_cost = _fidelity_cost(fidelity)
    scene_metrics: list[dict[str, float]] = []
    scene_artifacts: list[dict[str, Any]] = []
    for scene in scenes:
        metrics, artifact = _evaluate_scene(scene, candidate_id, profile, fidelity_cost)
        scene_metrics.append(metrics)
        scene_artifacts.append(artifact)
    aggregate = _aggregate(scene_metrics)
    aggregate["scene_count"] = float(len(scenes))
    aggregate["trajectory_stride"] = float(max(1, trajectory_stride))
    trajectory = _representative_trajectory(scenes, mission.agent_count)
    artifact_payload = {
        "schema": "md_qd_swarm_high_fidelity_scene_family_artifact_v1",
        "candidate_id": candidate_id,
        "fidelity": fidelity,
        "scene_count": len(scenes),
        "backend": "manifest_conditioned_high_level_scene_rollout",
        "rotor_level_claim": False,
        "steps": len(trajectory),
        "total_reward": aggregate.get("episode_return", 0.0),
        "trajectory": trajectory,
        "scene_artifacts": scene_artifacts,
        "aggregate_metrics": aggregate,
    }
    return aggregate, artifact_payload


def evaluate(mission: MissionSpec, candidate_id: str, values: dict[str, Any], *, fidelity: str) -> dict[str, float]:
    metrics, _artifact = evaluate_with_artifacts(mission, candidate_id, values, fidelity=fidelity)
    return metrics




