"""Generate T4/T8/T16 hidden-target manifests for the Rivermark city task.

The generator writes three artifacts per target-count/seed layout:

* public manifest: policy/planner input, no target coordinates.
* hidden manifest: evaluator-only target coordinates.
* audit scene manifest: target coordinates for static layout audits only.

This script does not prove USD obstacle clearance or sensor line-of-sight by
itself.  It creates deterministic, leakage-separated candidate layouts and
records which downstream audits are still required.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import heapq
import json
import math
import random
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.experiment_protocol import (  # noqa: E402
    load_t32_behavior_pressure_contract,
)


BEHAVIOR_PRESSURE_CONTRACT = load_t32_behavior_pressure_contract()
BEHAVIOR_PRESSURE_AXES = BEHAVIOR_PRESSURE_CONTRACT["axes"]
CITY_DIR = ROOT / "isaaclab_high_fidelity_scenes" / "hi_fi_search_rescue_rivermark_city"
DEFAULT_BASE_PUBLIC = CITY_DIR / "hi_fi_search_rescue_rivermark_city_public_mission_manifest.json"
DEFAULT_BASE_HIDDEN = CITY_DIR / "hi_fi_search_rescue_rivermark_city_evaluator_hidden_targets.json"
DEFAULT_BASE_SCENE = CITY_DIR / "hi_fi_search_rescue_rivermark_city_manifest.json"
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "s4_s5_e10_target_density_manifolds_20260701"
CHALLENGE_FAMILY_CHOICES = [
    "mix",
    "f1_f6_composite",
    "f1_altitude_decoupled",
    "f2_opening_los",
    "f3_far_sector_tail",
    "f4_chain_continuity",
    "f5_post_confirm_debt",
    "f6_decoy_coverage",
]
CHALLENGE_FAMILY_IMPLEMENTATION_STATUS = {
    "mix": "legacy_nearest_challenge_or_standard",
    "f1_f6_composite": "selected_composite_v1b_f1_f3_f6_seed_diverse_with_f2_f4_f5_diagnostics",
    "f1_altitude_decoupled": "v0_partial_f1_only",
    "f2_opening_los": "v2_opening_los_proxy",
    "f3_far_sector_tail": "v0_partial_f3_only",
    "f4_chain_continuity": "v2_public_route_chain_proxy",
    "f5_post_confirm_debt": "v2_public_only_early_late_debt_proxy",
    "f6_decoy_coverage": "v0_partial_f6_only",
}
COMPOSITE_V2_IMPLEMENTED_COMPONENTS = [
    "f1_altitude_decoupled",
    "f2_opening_los",
    "f3_far_sector_tail",
    "f4_chain_continuity",
    "f5_post_confirm_debt",
    "f6_decoy_coverage",
]
DIAGNOSTIC_FAMILY_PROPOSAL_CONFIGS: dict[str, dict[str, Any]] = {
    "f7_delayed_reveal_bottleneck_unlock": {
        "implementation_status": "diagnostic_proposal_only_not_generated_not_main_table",
        "intended_pressure": "delayed reveal after a route bottleneck; tests whether QD+RL keeps long-horizon exploration alive.",
        "expected_qdrl_signal": "descriptor-conditioned long-horizon search style and runtime retask timing.",
        "promotion_gate": [
            "static proxy score exists in manifest metadata",
            "target generation logic is implemented in a new versioned profile",
            "audit + live sanity show route-bottleneck behavior without hidden leakage",
            "paired train256 gate shows oracle headroom before validation64 use",
        ],
    },
    "f8_cooperative_handoff_split_confirm": {
        "implementation_status": "diagnostic_proposal_only_not_generated_not_main_table",
        "intended_pressure": "agents must split search and confirmation instead of collapsing onto the same target.",
        "expected_qdrl_signal": "actor chooses search/confirm/continue roles from candidates while QD keeps role-diverse styles.",
        "promotion_gate": [
            "confirm and search role telemetry is present",
            "post-confirm / handoff routes are executed by the route planner",
            "actor-on beats actor-off on paired handoff diagnostics",
        ],
    },
    "f9_ambiguity_cluster_symmetry_breaking": {
        "implementation_status": "diagnostic_proposal_only_not_generated_not_main_table",
        "intended_pressure": "ambiguous clusters and repeated-coverage traps where greedy utility can waste agents.",
        "expected_qdrl_signal": "descriptor-guided diversity plus RL rejection of high-proxy low-return candidates.",
        "promotion_gate": [
            "cluster ambiguity can be measured without target-coordinate leakage",
            "candidate pool contains both tempting duplicate candidates and useful alternatives",
            "no_desc / shuffled_desc ablations degrade relative to proposed",
        ],
    },
}
DIAGNOSTIC_FAMILY_PROPOSAL_CHOICES = sorted(DIAGNOSTIC_FAMILY_PROPOSAL_CONFIGS.keys())


def _axis_generator_keys(axis_ids: list[str]) -> list[str]:
    return [str(BEHAVIOR_PRESSURE_AXES[axis_id]["generator_key"]) for axis_id in axis_ids]


def _selected_composite_profile_configs() -> dict[str, dict[str, Any]]:
    """Build generator profiles from the versioned behavior-pressure contract."""

    profiles: dict[str, dict[str, Any]] = {}
    combinations = BEHAVIOR_PRESSURE_CONTRACT["combination_registry"]
    for profile_id, registered in BEHAVIOR_PRESSURE_CONTRACT["generator_profiles"].items():
        config = copy.deepcopy(registered)
        static_axes = [str(value) for value in config.pop("static_selection_axes", [])]
        diagnostic_axes = [str(value) for value in config.pop("diagnostic_axes", [])]
        combination_id = config.get("combination_id")
        combination = combinations.get(combination_id) if combination_id else None
        config["selected_components"] = _axis_generator_keys(static_axes)
        config["diagnostic_components"] = _axis_generator_keys(diagnostic_axes)
        config["static_selection_axes"] = static_axes
        config["diagnostic_axes"] = diagnostic_axes
        config["hypothesis_axes"] = list((combination or {}).get("hypothesis_axes") or static_axes)
        config["actoroff_micro_probe_allowed"] = bool(
            (combination or {}).get("actoroff_micro_probe_allowed", False)
        )
        config["descriptor_causality_probe_allowed"] = bool(
            (combination or {}).get("descriptor_causality_probe_allowed", False)
        )
        for field in (
            "scenario_cell_id",
            "geometry_factor_level",
            "task_pressure_factor_level",
            "static_geometry_owner_profile_id",
            "task_pressure_overlay_id",
            "telemetry_only_axes",
            "detector_strata_axes",
        ):
            if combination is not None and field in combination:
                config[field] = copy.deepcopy(combination[field])
        if combination is not None:
            required_factor_fields = {
                "scenario_cell_id",
                "geometry_factor_level",
                "task_pressure_factor_level",
                "static_geometry_owner_profile_id",
                "task_pressure_overlay_id",
            }
            missing = sorted(required_factor_fields - set(combination))
            if missing:
                raise ValueError(
                    f"Behavior-pressure combination {combination_id!r} lacks scenario fields: {missing}"
                )
        config["behavior_pressure_contract_version"] = str(
            BEHAVIOR_PRESSURE_CONTRACT["contract_version"]
        )
        config["behavior_pressure_contract_sha256"] = str(
            BEHAVIOR_PRESSURE_CONTRACT["_contract_sha256"]
        )
        profiles[str(profile_id)] = config
    return profiles


SELECTED_COMPOSITE_PROFILE_CONFIGS = _selected_composite_profile_configs()
SELECTED_COMPOSITE_PROFILE_CHOICES = sorted(SELECTED_COMPOSITE_PROFILE_CONFIGS.keys())
DEFAULT_SELECTED_COMPOSITE_PROFILE = "v2b_selected_f1_f3_f6_diagnostic_f2_f4_f5"
ACTIVE_SELECTED_COMPOSITE_PROFILE = DEFAULT_SELECTED_COMPOSITE_PROFILE
COMPOSITE_SELECTED_COMPONENTS = list(
    SELECTED_COMPOSITE_PROFILE_CONFIGS[DEFAULT_SELECTED_COMPOSITE_PROFILE]["selected_components"]
)
COMPOSITE_DIAGNOSTIC_COMPONENTS = list(
    SELECTED_COMPOSITE_PROFILE_CONFIGS[DEFAULT_SELECTED_COMPOSITE_PROFILE]["diagnostic_components"]
)
SELECTED_COMPOSITE_VERSION = str(
    SELECTED_COMPOSITE_PROFILE_CONFIGS[DEFAULT_SELECTED_COMPOSITE_PROFILE]["composite_version"]
)
NEAREST_CHALLENGE_SELECTION_POOL_SIZE = 6
NEAREST_CHALLENGE_SELECTION_SCORE_WINDOW = 0.12
HISTORICAL_LOCAL_GROUND_CACHE_SCHEMA = "md_qd_swarm_t32_city_historical_ground_support_cache_v1"


def _selected_composite_profile_metadata() -> dict[str, Any]:
    payload = copy.deepcopy(SELECTED_COMPOSITE_PROFILE_CONFIGS[str(ACTIVE_SELECTED_COMPOSITE_PROFILE)])
    payload["selected_composite_profile"] = str(ACTIVE_SELECTED_COMPOSITE_PROFILE)
    static_geometry_owner = str(
        payload.get("static_geometry_owner_profile_id") or ACTIVE_SELECTED_COMPOSITE_PROFILE
    )
    owner_payload = SELECTED_COMPOSITE_PROFILE_CONFIGS.get(static_geometry_owner, payload)
    scoring_mode = str(payload.get("static_scoring_mode") or "")
    if scoring_mode == "inherit_static_geometry_owner":
        scoring_mode = str(owner_payload.get("static_scoring_mode") or "contract_profile_focus_v4")
    payload["static_geometry_manifest_reused"] = (
        static_geometry_owner != str(ACTIVE_SELECTED_COMPOSITE_PROFILE)
    )
    payload["resolved_static_scoring_mode"] = scoring_mode
    if scoring_mode == "eligible_public_geometry_seeded_sampling_v1":
        payload["selection_score_version"] = "eligible_public_geometry_seeded_sampling_v1"
    elif static_geometry_owner == DEFAULT_SELECTED_COMPOSITE_PROFILE:
        payload["selection_score_version"] = "nearest_challenge_base_v2b_frozen"
    elif str(ACTIVE_SELECTED_COMPOSITE_PROFILE).startswith("v4_"):
        payload["selection_score_version"] = "nearest_challenge_plus_contract_profile_focus_v4"
    else:
        payload["selection_score_version"] = "nearest_challenge_plus_profile_focus_v3_legacy"
    payload["available_parameterized_search_profiles"] = list(SELECTED_COMPOSITE_PROFILE_CHOICES)
    payload["profile_claim_boundary"] = [
        "F1-F9 are related behavior-pressure axes/proxies, not independent or orthogonal task families.",
        "Only the frozen v2b control may be reused as the current formal448 distribution.",
        "Legacy v3 profiles are calibration aliases and cannot unlock collection.",
        "Fresh holdout has three static geometry owners: historical v2b anchor, scenario G0 generator-neutral/base, and G1 F1+F3. T0/T1 reuse the exact owner manifest within each scenario G level.",
        "Generator-neutral/base means no F1-F9 pressure score is optimized after legality filtering; it is not a real-world or SAREnv-calibrated neutral distribution.",
        "Static F4/F5 values are correlates, F6 is telemetry-only for new claims, and F9 static score is metadata while runtime F9 is a post-build public-state detector/forced-oracle sampling stratum.",
    ]
    return payload


def _diagnostic_family_proposal_metadata() -> dict[str, Any]:
    return {
        "proposal_status": "metadata_only_not_challenge_family_choice_not_main_table",
        "proposal_families": copy.deepcopy(DIAGNOSTIC_FAMILY_PROPOSAL_CONFIGS),
        "proposal_choices": list(DIAGNOSTIC_FAMILY_PROPOSAL_CHOICES),
        "claim_boundary": [
            "F7/F8 are diagnostic proposals only; F9 has a runtime post-build detector but remains static metadata in this generator.",
            "F7/F8/F9 static scores do not alter target selection, required family gates, or formal table membership.",
            "F7/F8 promotion requires versioned generation plus audits; F9 mechanism claims require annotation integrity and matched-public-state replay evidence.",
        ],
    }


def _apply_selected_composite_profile(profile_name: str) -> None:
    global ACTIVE_SELECTED_COMPOSITE_PROFILE
    global COMPOSITE_SELECTED_COMPONENTS
    global COMPOSITE_DIAGNOSTIC_COMPONENTS
    global SELECTED_COMPOSITE_VERSION
    profile = str(profile_name).strip()
    if profile not in SELECTED_COMPOSITE_PROFILE_CONFIGS:
        raise ValueError(f"Unknown selected_composite_profile={profile!r}")
    payload = dict(SELECTED_COMPOSITE_PROFILE_CONFIGS[profile])
    ACTIVE_SELECTED_COMPOSITE_PROFILE = profile
    COMPOSITE_SELECTED_COMPONENTS = list(payload["selected_components"])
    COMPOSITE_DIAGNOSTIC_COMPONENTS = list(payload["diagnostic_components"])
    SELECTED_COMPOSITE_VERSION = str(payload["composite_version"])
    CHALLENGE_FAMILY_IMPLEMENTATION_STATUS["f1_f6_composite"] = str(payload["implementation_status"])


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _canonical_sha256(payload: dict[str, Any]) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def _resolve_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return ROOT / path


def _point3(value: Any, *, name: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        raise ValueError(f"{name} must be xyz, got {value!r}")
    return (float(value[0]), float(value[1]), float(value[2]))


def _distance_xy(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return float(math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


def _distance3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return float(
        math.sqrt(
            (float(a[0]) - float(b[0])) ** 2
            + (float(a[1]) - float(b[1])) ** 2
            + (float(a[2]) - float(b[2])) ** 2
        )
    )


def _box_center(box: dict[str, Any]) -> tuple[float, float, float]:
    mn = [float(value) for value in box.get("min", [0.0, 0.0, 0.0])[:3]]
    mx = [float(value) for value in box.get("max", [0.0, 0.0, 0.0])[:3]]
    return ((mn[0] + mx[0]) * 0.5, (mn[1] + mx[1]) * 0.5, (mn[2] + mx[2]) * 0.5)


def _distance_point_to_box(point: tuple[float, float, float], box: dict[str, Any]) -> float:
    mn = [float(value) for value in box.get("min", [0.0, 0.0, 0.0])[:3]]
    mx = [float(value) for value in box.get("max", [0.0, 0.0, 0.0])[:3]]
    deltas = []
    for axis in range(3):
        value = float(point[axis])
        if value < mn[axis]:
            deltas.append(mn[axis] - value)
        elif value > mx[axis]:
            deltas.append(value - mx[axis])
        else:
            deltas.append(0.0)
    return float(math.sqrt(sum(delta * delta for delta in deltas)))


def _base_ground_from(base_ground_zs: list[float]) -> float:
    if base_ground_zs:
        sorted_ground = sorted(float(value) for value in base_ground_zs)
        return float(sorted_ground[len(sorted_ground) // 2])
    return 6.0


def _sector_id(point: tuple[float, float, float], volume: list[float]) -> str:
    xmin, xmax, ymin, ymax, _, _ = [float(v) for v in volume[:6]]
    x_mid = 0.5 * (xmin + xmax)
    y_mid = 0.5 * (ymin + ymax)
    ew = "west" if point[0] < x_mid else "east"
    ns = "south" if point[1] < y_mid else "north"
    return f"{ns}_{ew}"


def _candidate_xy_grid(
    volume: list[float],
    *,
    mode: str = "legacy",
    target_candidate_xy_step_m: float = 4.0,
) -> list[tuple[float, float]]:
    xmin, xmax, ymin, ymax, _, _ = [float(v) for v in volume[:6]]
    if str(mode).strip().lower() == "dense":
        step = max(1.0, float(target_candidate_xy_step_m))
        margin = 1.5
        xs: list[float] = []
        x = xmin + margin
        while x <= xmax - margin + 1e-6:
            xs.append(round(float(x), 3))
            x += step
        ys: list[float] = []
        y = ymin + margin
        while y <= ymax - margin + 1e-6:
            ys.append(round(float(y), 3))
            y += step
        return [(float(x), float(y)) for y in ys for x in xs]
    xs = [
        xmin + 4.0,
        xmin + 10.0,
        xmin + 18.0,
        xmin + 30.0,
        xmin + 42.0,
        xmax - 34.0,
        xmax - 22.0,
        xmax - 12.0,
        xmax - 4.0,
    ]
    ys = [
        ymin + 18.0,
        ymin + 26.0,
        ymin + 34.0,
        ymin + 46.0,
        ymin + 58.0,
        ymax - 18.0,
        ymax - 8.0,
    ]
    out: list[tuple[float, float]] = []
    for y in ys:
        for x in xs:
            out.append((max(xmin + 1.5, min(xmax - 1.5, x)), max(ymin + 1.5, min(ymax - 1.5, y))))
    return out


def _height_offsets(
    count: int,
    *,
    min_span_m: float,
    min_pairwise_delta_m: float,
    mode: str = "unique",
) -> list[float]:
    if count <= 0:
        return []
    if str(mode).strip().lower() == "density_bins":
        low = 0.8
        high = max(low + min_span_m + 2.0, 10.8)
        bin_count = max(4, min(8, int(math.ceil(math.sqrt(float(count))))))
        if bin_count == 1:
            bins = [low]
        else:
            step = max(float(min_pairwise_delta_m), (high - low) / float(bin_count - 1))
            bins = [low + step * i for i in range(bin_count)]
        return [round(float(bins[i % len(bins)]), 3) for i in range(count)]
    low = 0.8
    high = max(low + min_span_m + 2.0, 10.8)
    if count == 1:
        return [low]
    step = (high - low) / float(count - 1)
    offsets = [low + step * i for i in range(count)]
    if min(abs(a - b) for i, a in enumerate(offsets) for b in offsets[i + 1 :]) < min_pairwise_delta_m:
        step = float(min_pairwise_delta_m)
        offsets = [low + step * i for i in range(count)]
    return [round(value, 3) for value in offsets]


def _build_target_placement_context(
    *,
    public_manifest: dict[str, Any],
    volume: list[float],
) -> dict[str, Any]:
    from audit_s4_s5_e8_city_target_obstacle_overlap import (
        _is_ground_like,
        _is_mission_or_helper,
        _is_rivermark_drivable_surface,
        _load_collision_boxes,
        _load_visual_obstacle_boxes,
    )

    usd_path = _resolve_path(str(public_manifest.get("usd_path") or ""))
    boxes, collision_summary = _load_collision_boxes(usd_path)
    visual_obstacle_boxes, visual_stage_summary = _load_visual_obstacle_boxes(usd_path, volume)
    ground_boxes = [
        box
        for box in boxes
        if bool(box.get("is_leaf_collision_prim"))
        and _is_rivermark_drivable_surface(str(box.get("path") or ""))
        and not bool(box.get("is_debug_or_robot"))
    ]
    obstacle_boxes = [
        box
        for box in boxes
        if bool(box.get("is_leaf_collision_prim"))
        and not _is_mission_or_helper(str(box.get("path") or ""))
        and not bool(box.get("is_ground_like"))
        and not _is_ground_like(str(box.get("path") or ""))
        and not bool(box.get("is_debug_or_robot"))
    ]
    return {
        "ground_boxes": ground_boxes,
        "obstacle_boxes": obstacle_boxes,
        "visual_obstacle_boxes": visual_obstacle_boxes,
        "collision_summary": collision_summary,
        "visual_stage_summary": visual_stage_summary,
    }


def _load_opening_aware_generation_geometry(geometry_dir: Path) -> dict[str, Any]:
    geometry_dir = _resolve_path(geometry_dir)
    route_path = geometry_dir / "opening_aware_route_graph_costs.json"
    los_path = geometry_dir / "opening_aware_los_boxes.json"
    gate_path = geometry_dir / "gate_decision.json"
    contract_path = geometry_dir / "geometry_contract.json"
    for path in (route_path, los_path, gate_path, contract_path):
        if not path.is_file():
            raise FileNotFoundError(f"Opening-aware geometry artifact missing: {path}")
    route_payload = _read_json(route_path)
    los_payload = _read_json(los_path)
    gate_payload = _read_json(gate_path)
    contract_payload = _read_json(contract_path)
    if str(gate_payload.get("gate_status")) != "pass":
        raise ValueError(f"Opening-aware geometry gate is not pass: {gate_path}")
    return {
        "geometry_dir": str(geometry_dir),
        "route_payload": route_payload,
        "los_payload": los_payload,
        "gate_payload": gate_payload,
        "contract_payload": contract_payload,
        "route_blocking_boxes": list(route_payload.get("hard_block_boxes") or []),
        "route_soft_cost_boxes": list(route_payload.get("soft_cost_boxes") or []),
        "los_blocking_boxes": list(los_payload.get("hard_block_boxes") or []),
        "route_path": str(route_path),
        "route_sha256": _file_sha256(route_path),
        "los_path": str(los_path),
        "los_sha256": _file_sha256(los_path),
        "contract_path": str(contract_path),
        "contract_sha256": _file_sha256(contract_path),
    }


def _opening_aware_static_placement_context(opening_geometry: dict[str, Any]) -> dict[str, Any]:
    """Conservative no-USD placement filter backed by a passing geometry artifact."""

    hard_boxes = list(opening_geometry["route_blocking_boxes"])
    los_boxes = list(opening_geometry["los_blocking_boxes"])
    if not hard_boxes or not los_boxes:
        raise ValueError("opening-aware placement fallback requires nonempty route and LOS hard boxes")
    return {
        "ground_boxes": [],
        "obstacle_boxes": hard_boxes,
        "visual_obstacle_boxes": los_boxes,
        "placement_context_source": "opening_aware_static_geometry_fallback_v1",
        "opening_aware_geometry_dir": opening_geometry["geometry_dir"],
        "opening_aware_route_graph_costs_sha256": opening_geometry["route_sha256"],
        "opening_aware_los_boxes_sha256": opening_geometry["los_sha256"],
        "opening_aware_geometry_contract_sha256": opening_geometry["contract_sha256"],
    }


def _load_historical_local_ground_support_cache(
    *,
    cache_path_value: str,
    expected_sha256: str,
    volume: list[float],
    target_candidate_grid_mode: str,
    target_candidate_xy_step_m: float,
) -> dict[str, Any]:
    """Load immutable City ground support when bare USD omits terrain sublayers.

    This is deliberately narrower than a geometry fallback: every support XY
    must be an exact member of the current candidate grid and the supplied raw
    file and canonical payload hashes must both match.  It cannot provide an
    interpolated or global-median height for a coordinate that was not frozen
    by the historical City generator family.
    """

    if not str(cache_path_value).strip() or not str(expected_sha256).strip():
        raise ValueError(
            "local_drivable_surface with no direct USD ground boxes requires "
            "--historical-local-ground-cache and --historical-local-ground-cache-sha256"
        )
    cache_path = _resolve_path(cache_path_value).resolve()
    try:
        cache_path.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise ValueError("historical local-ground cache must be project-local") from exc
    if not cache_path.is_file():
        raise FileNotFoundError(f"historical local-ground cache is missing: {cache_path}")
    actual_sha256 = _file_sha256(cache_path)
    if actual_sha256 != str(expected_sha256).strip().lower():
        raise ValueError("historical local-ground cache raw SHA-256 mismatch")
    cache = _read_json(cache_path)
    if cache.get("schema") != HISTORICAL_LOCAL_GROUND_CACHE_SCHEMA:
        raise ValueError("historical local-ground cache schema mismatch")
    canonical_payload = {key: value for key, value in cache.items() if key != "payload_sha256"}
    if str(cache.get("payload_sha256") or "") != _canonical_sha256(canonical_payload):
        raise ValueError("historical local-ground cache canonical payload SHA-256 mismatch")
    checks = dict(cache.get("checks") or {})
    if (
        cache.get("gate_status") != "pass_city_historical_local_ground_support_cache"
        or int(cache.get("candidate_count", -1)) != 129
        or int(cache.get("sample_count", -1)) != 8192
        or not all(
            checks.get(key) is True
            for key in (
                "exact_fixed_source_manifest_count",
                "exact_expected_sample_count",
                "exact_expected_unique_xy_count",
                "xy_ground_height_consistent",
                "no_current_city_collection_seed_present",
                "contains_no_return_action_policy_or_current_target_fields",
            )
        )
    ):
        raise ValueError("historical local-ground cache provenance/check contract failed")
    expected_grid = {
        (round(float(x), 3), round(float(y), 3))
        for x, y in _candidate_xy_grid(
            volume,
            mode=str(target_candidate_grid_mode),
            target_candidate_xy_step_m=float(target_candidate_xy_step_m),
        )
    }
    support_by_xy: dict[tuple[float, float], float] = {}
    for row in list(cache.get("candidates") or []):
        if not isinstance(row, dict):
            raise ValueError("historical local-ground cache candidate is malformed")
        try:
            x, y = round(float(row["x"]), 3), round(float(row["y"]), 3)
            ground_z = round(float(row["ground_z"]), 6)
            support_count = int(row["historical_support_count"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("historical local-ground cache candidate fields are malformed") from exc
        if not math.isfinite(x) or not math.isfinite(y) or not math.isfinite(ground_z) or support_count <= 0:
            raise ValueError("historical local-ground cache candidate values are invalid")
        key = (x, y)
        if key in support_by_xy or key not in expected_grid:
            raise ValueError("historical local-ground cache coordinate mismatch with current candidate grid")
        support_by_xy[key] = ground_z
    if len(support_by_xy) != 129:
        raise ValueError("historical local-ground cache support count mismatch")
    return {
        "historical_local_ground_support_by_xy": support_by_xy,
        "historical_local_ground_cache": {
            "path": str(cache_path),
            "sha256": actual_sha256,
            "payload_sha256": str(cache["payload_sha256"]),
            "candidate_count": len(support_by_xy),
            "sample_count": int(cache["sample_count"]),
        },
    }


def _local_ground_top_for_xy(
    *,
    x: float,
    y: float,
    placement_context: dict[str, Any],
) -> float | None:
    support_by_xy = placement_context.get("historical_local_ground_support_by_xy")
    if support_by_xy is not None:
        return support_by_xy.get((round(float(x), 3), round(float(y), 3)))
    point = (float(x), float(y), 0.0)
    from audit_s4_s5_e8_city_target_obstacle_overlap import _point_inside_box_xy

    ground_cover = [box for box in placement_context["ground_boxes"] if _point_inside_box_xy(point, box)]
    top_surface_ground_cover = [
        box for box in ground_cover if "/top_surfaces/" in str(box.get("path") or "").lower()
    ]
    ground_reference_boxes = top_surface_ground_cover or ground_cover
    if not ground_reference_boxes:
        return None
    return max(float(box["max"][2]) for box in ground_reference_boxes)


def _make_target_at_offset(
    *,
    x: float,
    y: float,
    offset: float,
    volume: list[float],
    base_ground_zs: list[float],
    target_ground_mode: str,
    placement_context: dict[str, Any] | None,
) -> tuple[tuple[float, float, float], float] | None:
    zmax = float(volume[5])
    zmin = float(volume[4])
    mode = str(target_ground_mode).strip().lower()
    if mode == "local_drivable_surface":
        if placement_context is None:
            return None
        ground_top = _local_ground_top_for_xy(x=float(x), y=float(y), placement_context=placement_context)
        if ground_top is None:
            return None
        z = float(ground_top) + float(offset)
        if not (zmin + 0.5 <= z <= zmax - 0.5):
            return None
        return ((round(float(x), 3), round(float(y), 3), round(float(z), 6)), round(float(ground_top), 6))

    base_ground = _base_ground_from(base_ground_zs)
    z = max(zmin + 0.5, min(zmax - 0.5, base_ground + float(offset)))
    return ((round(float(x), 3), round(float(y), 3), round(float(z), 6)), round(float(z) - float(offset), 6))


def _target_placement_audit_filter_pass(
    *,
    target: tuple[float, float, float],
    placement_context: dict[str, Any] | None,
    target_radius_m: float,
    target_height_m: float,
    min_recommended_clearance_m: float,
) -> bool:
    if placement_context is None:
        return True
    from audit_s4_s5_e8_city_target_obstacle_overlap import (
        _horizontal_distance_to_box,
        _target_overlaps_box,
        _vertical_interval_overlaps,
    )

    obstacle_boxes = placement_context["obstacle_boxes"]
    visual_obstacle_boxes = placement_context["visual_obstacle_boxes"]
    if any(
        _target_overlaps_box(
            target,
            box,
            target_radius_m=float(target_radius_m),
            target_height_m=float(target_height_m),
        )
        for box in obstacle_boxes
    ):
        return False
    if any(
        _target_overlaps_box(
            target,
            box,
            target_radius_m=float(target_radius_m),
            target_height_m=float(target_height_m),
        )
        for box in visual_obstacle_boxes
    ):
        return False
    vertical_obstacle_boxes = [
        box for box in obstacle_boxes if _vertical_interval_overlaps(target, box, target_height_m=float(target_height_m))
    ]
    if not vertical_obstacle_boxes:
        return True
    min_clearance = min(
        max(0.0, _horizontal_distance_to_box(target, box) - float(target_radius_m))
        for box in vertical_obstacle_boxes
    )
    return bool(min_clearance >= float(min_recommended_clearance_m))


def _layout_metrics(
    *,
    starts: list[tuple[float, float, float]],
    targets: list[tuple[float, float, float]],
    ground_zs: list[float],
    offsets: list[float],
    volume: list[float],
    min_start_target_xy_m: float,
    min_pairwise_target_xy_m: float,
    min_target_z_span_m: float,
    min_pairwise_target_z_delta_m: float,
    allow_repeated_target_altitudes: bool = False,
    target_ground_mode: str = "global_median",
) -> dict[str, Any]:
    start_target_distances = [_distance_xy(start, target) for start in starts for target in targets]
    target_pair_xy = [
        _distance_xy(targets[i], targets[j]) for i in range(len(targets)) for j in range(i + 1, len(targets))
    ]
    z_values = [float(target[2]) for target in targets]
    z_deltas = [abs(z_values[i] - z_values[j]) for i in range(len(z_values)) for j in range(i + 1, len(z_values))]
    unique_z_values = sorted(set(round(value, 3) for value in z_values))
    unique_z_deltas = [
        abs(unique_z_values[i] - unique_z_values[j])
        for i in range(len(unique_z_values))
        for j in range(i + 1, len(unique_z_values))
    ]
    offset_values = [float(value) for value in offsets]
    unique_offset_values = sorted(set(round(value, 3) for value in offset_values))
    unique_offset_deltas = [
        abs(unique_offset_values[i] - unique_offset_values[j])
        for i in range(len(unique_offset_values))
        for j in range(i + 1, len(unique_offset_values))
    ]
    repeated_altitude_min_unique_count = min(4, max(1, len(targets)))
    if allow_repeated_target_altitudes:
        diversity_values = offset_values if str(target_ground_mode).strip().lower() == "local_drivable_surface" else z_values
        diversity_unique_values = (
            unique_offset_values if str(target_ground_mode).strip().lower() == "local_drivable_surface" else unique_z_values
        )
        diversity_unique_deltas = (
            unique_offset_deltas if str(target_ground_mode).strip().lower() == "local_drivable_surface" else unique_z_deltas
        )
        height_diversity_pass = bool(
            len(diversity_unique_values) >= repeated_altitude_min_unique_count
            and (max(diversity_values) - min(diversity_values) if diversity_values else 0.0) >= min_target_z_span_m
            and (min(diversity_unique_deltas) if diversity_unique_deltas else 999.0) >= min_pairwise_target_z_delta_m
        )
    else:
        height_diversity_pass = bool(
            len(set(round(v, 3) for v in z_values)) == len(z_values)
            and (max(z_values) - min(z_values) if z_values else 0.0) >= min_target_z_span_m
            and (min(z_deltas) if z_deltas else 999.0) >= min_pairwise_target_z_delta_m
        )
    sector_counts: dict[str, int] = {}
    for target in targets:
        sector = _sector_id(target, volume)
        sector_counts[sector] = sector_counts.get(sector, 0) + 1
    xmin, xmax, ymin, ymax, zmin, zmax = [float(v) for v in volume[:6]]
    inside_volume = all(
        xmin <= x <= xmax and ymin <= y <= ymax and zmin <= z <= zmax for x, y, z in targets
    )
    return {
        "target_count": len(targets),
        "target_z_values_m": z_values,
        "target_z_span_m": float(max(z_values) - min(z_values)) if z_values else 0.0,
        "target_min_pairwise_z_delta_m": float(min(z_deltas)) if z_deltas else 0.0,
        "target_unique_z_values_m": unique_z_values,
        "target_unique_z_count": len(unique_z_values),
        "target_min_pairwise_unique_z_delta_m": float(min(unique_z_deltas)) if unique_z_deltas else None,
        "target_unique_offset_values_m": unique_offset_values,
        "target_unique_offset_count": len(unique_offset_values),
        "target_min_pairwise_unique_offset_delta_m": (
            float(min(unique_offset_deltas)) if unique_offset_deltas else None
        ),
        "target_ground_mode": str(target_ground_mode),
        "allow_repeated_target_altitudes": bool(allow_repeated_target_altitudes),
        "target_offsets_above_ground_m": offsets,
        "target_offset_span_m": float(max(offsets) - min(offsets)) if offsets else 0.0,
        "ground_zs_m": ground_zs,
        "min_start_target_xy_m": float(min(start_target_distances)) if start_target_distances else None,
        "min_pairwise_target_xy_m": float(min(target_pair_xy)) if target_pair_xy else None,
        "sector_counts": sector_counts,
        "sector_count_nonzero": len(sector_counts),
        "inside_formal_volume": inside_volume,
        "height_diversity_pass": bool(height_diversity_pass),
        "start_target_distance_pass": bool(
            start_target_distances and min(start_target_distances) >= min_start_target_xy_m
        ),
        "pairwise_target_distance_pass": bool(not target_pair_xy or min(target_pair_xy) >= min_pairwise_target_xy_m),
        "sector_diversity_pass": len(sector_counts) >= min(4, max(1, len(targets) // 2)),
    }


def _choose_targets(
    *,
    rng: random.Random,
    starts: list[tuple[float, float, float]],
    volume: list[float],
    count: int,
    base_ground_zs: list[float],
    min_start_target_xy_m: float,
    min_pairwise_target_xy_m: float,
    min_target_z_span_m: float,
    min_pairwise_target_z_delta_m: float,
    target_candidate_grid_mode: str,
    target_candidate_xy_step_m: float,
    target_altitude_mode: str,
    target_ground_mode: str,
    placement_context: dict[str, Any] | None,
    enforce_target_placement_audit_filter: bool,
    target_radius_m: float,
    target_height_m: float,
    min_recommended_clearance_m: float,
) -> tuple[list[tuple[float, float, float]], list[float], list[float]]:
    candidates = _candidate_xy_grid(
        volume,
        mode=target_candidate_grid_mode,
        target_candidate_xy_step_m=target_candidate_xy_step_m,
    )
    rng.shuffle(candidates)
    offsets = _height_offsets(
        count,
        min_span_m=min_target_z_span_m,
        min_pairwise_delta_m=min_pairwise_target_z_delta_m,
        mode=target_altitude_mode,
    )
    selected_xy: list[tuple[float, float]] = []
    sector_seen: set[str] = set()
    for x, y in candidates:
        provisional = (float(x), float(y), 11.0)
        if min(_distance_xy(start, provisional) for start in starts) < min_start_target_xy_m:
            continue
        if any(math.hypot(x - ox, y - oy) < min_pairwise_target_xy_m for ox, oy in selected_xy):
            continue
        sector = _sector_id(provisional, volume)
        if len(selected_xy) < min(4, count) and sector in sector_seen:
            continue
        selected_xy.append((float(x), float(y)))
        sector_seen.add(sector)
        if len(selected_xy) >= count:
            break
    if len(selected_xy) < count:
        for x, y in candidates:
            if (float(x), float(y)) in selected_xy:
                continue
            provisional = (float(x), float(y), 11.0)
            if min(_distance_xy(start, provisional) for start in starts) < min_start_target_xy_m:
                continue
            if any(math.hypot(x - ox, y - oy) < 0.75 * min_pairwise_target_xy_m for ox, oy in selected_xy):
                continue
            selected_xy.append((float(x), float(y)))
            if len(selected_xy) >= count:
                break
    if len(selected_xy) < count:
        raise RuntimeError(f"Could not generate {count} targets under distance constraints")

    ground_zs: list[float] = []
    targets: list[tuple[float, float, float]] = []
    for index, (x, y) in enumerate(selected_xy):
        offset = float(offsets[index])
        made = _make_target_at_offset(
            x=float(x),
            y=float(y),
            offset=offset,
            volume=volume,
            base_ground_zs=base_ground_zs,
            target_ground_mode=str(target_ground_mode),
            placement_context=placement_context,
        )
        if made is None:
            raise RuntimeError("Selected XY could not be assigned a valid target altitude")
        target, ground_z = made
        if bool(enforce_target_placement_audit_filter) and not _target_placement_audit_filter_pass(
            target=target,
            placement_context=placement_context,
            target_radius_m=float(target_radius_m),
            target_height_m=float(target_height_m),
            min_recommended_clearance_m=float(min_recommended_clearance_m),
        ):
            raise RuntimeError("Selected target failed placement audit filter")
        ground_zs.append(float(ground_z))
        targets.append(target)
    return targets, ground_zs, offsets


def _reachable_cells_with_predecessors(
    *,
    starts: list[tuple[float, float, float]],
    cells: list[Any],
    graph: dict[int, list[tuple[int, float]]],
    blocking_boxes: list[dict[str, Any]],
    clearance_m: float,
    nearest_start_limit: int,
) -> tuple[dict[int, float], dict[int, int | None], dict[int, int | None]]:
    from run_s4_s5_e8_city_frontier_baseline import _line_is_publicly_safe

    heap: list[tuple[float, int]] = []
    dist_by_cell: dict[int, float] = {}
    predecessor_by_cell: dict[int, int | None] = {}
    source_start_by_cell: dict[int, int | None] = {}
    for start_index, start in enumerate(starts):
        ranked = sorted(
            (
                (index, _distance3(start, tuple(float(value) for value in cell.xyz[:3])))
                for index, cell in enumerate(cells)
            ),
            key=lambda item: item[1],
        )
        start_entries: list[tuple[int, float]] = []
        for index, dist in ranked:
            cell_xyz = tuple(float(value) for value in cells[index].xyz[:3])
            if _line_is_publicly_safe(start, cell_xyz, blocking_boxes, clearance_m=float(clearance_m)):
                start_entries.append((int(index), float(dist)))
                if len(start_entries) >= max(1, int(nearest_start_limit)):
                    break
        for index, dist in start_entries:
            if index not in dist_by_cell or dist < dist_by_cell[index]:
                dist_by_cell[index] = float(dist)
                predecessor_by_cell[index] = None
                source_start_by_cell[index] = int(start_index)
                heapq.heappush(heap, (float(dist), int(index)))
    while heap:
        cost, index = heapq.heappop(heap)
        if cost > dist_by_cell.get(index, float("inf")):
            continue
        for nxt, edge_cost in graph.get(index, []):
            new_cost = cost + float(edge_cost)
            nxt = int(nxt)
            if new_cost < dist_by_cell.get(nxt, float("inf")):
                dist_by_cell[nxt] = float(new_cost)
                predecessor_by_cell[nxt] = int(index)
                source_start_by_cell[nxt] = source_start_by_cell.get(int(index))
                heapq.heappush(heap, (float(new_cost), nxt))
    return dist_by_cell, predecessor_by_cell, source_start_by_cell


def _route_chain_positions(cell_pos: int, predecessor_by_cell: dict[int, int | None]) -> list[int]:
    chain: list[int] = []
    current: int | None = int(cell_pos)
    seen: set[int] = set()
    while current is not None and current not in seen:
        seen.add(int(current))
        chain.append(int(current))
        current = predecessor_by_cell.get(int(current))
    chain.reverse()
    return chain


def _build_visibility_context(
    *,
    public_manifest: dict[str, Any],
    starts: list[tuple[float, float, float]],
    volume: list[float],
    xy_step_m: float,
    z_values_m: list[float],
    obstacle_clearance_m: float,
    path_clearance_m: float,
    route_graph_max_edge_dist_m: float,
    route_graph_max_edge_z_delta_m: float,
    route_nearest_start_limit: int,
    geometry_source: str = "legacy_visual",
    opening_aware_geometry_dir: str | Path = "",
) -> dict[str, Any]:
    from audit_s4_s5_e10_target_visibility_reachability import _build_graph
    from audit_s4_s5_e8_city_3d_task_difficulty import _is_blocking_box
    from audit_s4_s5_e8_city_target_obstacle_overlap import _load_visual_obstacle_boxes
    from run_s4_s5_e8_city_frontier_baseline import _make_public_frontier_cells

    usd_path = _resolve_path(str(public_manifest.get("usd_path") or ""))
    opening_geometry: dict[str, Any] | None = None
    geometry_source_norm = str(geometry_source).strip().lower()
    if geometry_source_norm == "opening_aware":
        opening_geometry = _load_opening_aware_generation_geometry(Path(str(opening_aware_geometry_dir)))
        visual_summary = {
            "geometry_source": "opening_aware",
            "opening_aware_geometry_dir": opening_geometry["geometry_dir"],
            "opening_aware_gate_status": (opening_geometry["gate_payload"] or {}).get("gate_status"),
            "route_geometry_source": (opening_geometry["route_payload"] or {}).get(
                "geometry_source", "opening_aware_route_graph_costs_v1"
            ),
            "los_geometry_source": (opening_geometry["los_payload"] or {}).get(
                "geometry_source", "opening_aware_los_v1"
            ),
            "route_hard_block_box_count": len(opening_geometry["route_blocking_boxes"]),
            "route_soft_cost_box_count": len(opening_geometry["route_soft_cost_boxes"]),
            "los_hard_block_box_count": len(opening_geometry["los_blocking_boxes"]),
            "route_sha256": opening_geometry["route_sha256"],
            "los_sha256": opening_geometry["los_sha256"],
            "contract_sha256": opening_geometry["contract_sha256"],
        }
        route_blocking_boxes = list(opening_geometry["route_blocking_boxes"])
        los_blocking_boxes = list(opening_geometry["los_blocking_boxes"])
        route_soft_cost_boxes = list(opening_geometry["route_soft_cost_boxes"])
    else:
        visual_boxes, visual_summary = _load_visual_obstacle_boxes(usd_path, volume)
        route_blocking_boxes = [
            box for box in visual_boxes if _is_blocking_box(box, min_height_m=1.5, min_footprint_area_m2=4.0)
        ]
        los_blocking_boxes = list(route_blocking_boxes)
        route_soft_cost_boxes = []
    cells = _make_public_frontier_cells(
        public_manifest,
        route_blocking_boxes,
        xy_step_m=float(xy_step_m),
        z_values_m=[float(value) for value in z_values_m],
        obstacle_clearance_m=float(obstacle_clearance_m),
    )
    graph = _build_graph(
        cells=cells,
        blocking_boxes=route_blocking_boxes,
        clearance_m=float(path_clearance_m),
        max_edge_dist_m=float(route_graph_max_edge_dist_m),
        max_edge_z_delta_m=float(route_graph_max_edge_z_delta_m),
    )
    reachable, route_predecessor_by_cell, route_source_start_by_cell = _reachable_cells_with_predecessors(
        starts=starts,
        cells=cells,
        graph=graph,
        blocking_boxes=route_blocking_boxes,
        clearance_m=float(path_clearance_m),
        nearest_start_limit=int(route_nearest_start_limit),
    )
    return {
        "blocking_boxes": route_blocking_boxes,
        "route_blocking_boxes": route_blocking_boxes,
        "los_blocking_boxes": los_blocking_boxes,
        "route_soft_cost_boxes": route_soft_cost_boxes,
        "graph": graph,
        "cells": cells,
        "reachable": reachable,
        "route_predecessor_by_cell": route_predecessor_by_cell,
        "route_source_start_by_cell": route_source_start_by_cell,
        "starts": starts,
        "volume": volume,
        "visual_summary": visual_summary,
        "geometry_source": geometry_source_norm,
        "route_geometry_source": visual_summary.get("route_geometry_source", "legacy_visual_blocking_boxes_v1"),
        "los_geometry_source": visual_summary.get("los_geometry_source", "legacy_visual_blocking_boxes_v1"),
        "opening_aware_geometry_dir": "" if opening_geometry is None else str(opening_geometry["geometry_dir"]),
        "opening_aware_route_graph_costs_sha256": None if opening_geometry is None else opening_geometry["route_sha256"],
        "opening_aware_los_boxes_sha256": None if opening_geometry is None else opening_geometry["los_sha256"],
        "opening_aware_geometry_contract_sha256": None if opening_geometry is None else opening_geometry["contract_sha256"],
        "public_frontier_cell_count": int(len(cells)),
        "reachable_public_cell_count": int(len(reachable)),
    }


def _is_target_visible_reachable(
    *,
    target: tuple[float, float, float],
    visibility_context: dict[str, Any],
    detection_range_m: float,
    vertical_fov_min_deg: float,
    vertical_fov_max_deg: float,
    los_clearance_m: float,
    min_reachable_visible_cells: int,
) -> bool:
    from audit_s4_s5_e10_target_visibility_reachability import (
        _point_clear_of_boxes,
        _visible_from_pose,
    )

    route_blocking_boxes = list(visibility_context.get("route_blocking_boxes") or visibility_context["blocking_boxes"])
    los_blocking_boxes = list(visibility_context.get("los_blocking_boxes") or route_blocking_boxes)
    enable_family_diagnostic_scores = bool(visibility_context.get("enable_family_diagnostic_scores"))
    route_soft_cost_boxes = list(visibility_context.get("route_soft_cost_boxes") or []) if enable_family_diagnostic_scores else []
    route_predecessor_by_cell = (
        dict(visibility_context.get("route_predecessor_by_cell") or {}) if enable_family_diagnostic_scores else {}
    )
    route_source_start_by_cell = (
        dict(visibility_context.get("route_source_start_by_cell") or {}) if enable_family_diagnostic_scores else {}
    )
    if not _point_clear_of_boxes(
        target,
        route_blocking_boxes,
        clearance_m=0.25,
    ):
        return False

    reachable_visible_count = 0
    for cell_pos in visibility_context["reachable"]:
        cell = visibility_context["cells"][int(cell_pos)]
        cell_xyz = tuple(float(value) for value in cell.xyz[:3])
        visible, _ = _visible_from_pose(
            cell_xyz,
            target,
            los_blocking_boxes,
            detection_range_m=float(detection_range_m),
            vertical_fov_min_deg=float(vertical_fov_min_deg),
            vertical_fov_max_deg=float(vertical_fov_max_deg),
            los_clearance_m=float(los_clearance_m),
        )
        if visible:
            reachable_visible_count += 1
            if reachable_visible_count >= int(min_reachable_visible_cells):
                return True
    return False


def _target_visibility_stats(
    *,
    target: tuple[float, float, float],
    visibility_context: dict[str, Any],
    detection_range_m: float,
    vertical_fov_min_deg: float,
    vertical_fov_max_deg: float,
    los_clearance_m: float,
) -> dict[str, Any]:
    from audit_s4_s5_e10_target_visibility_reachability import (
        _point_clear_of_boxes,
        _visible_from_pose,
    )

    route_blocking_boxes = list(visibility_context.get("route_blocking_boxes") or visibility_context["blocking_boxes"])
    los_blocking_boxes = list(visibility_context.get("los_blocking_boxes") or route_blocking_boxes)
    enable_family_diagnostic_scores = bool(visibility_context.get("enable_family_diagnostic_scores"))
    route_soft_cost_boxes = list(visibility_context.get("route_soft_cost_boxes") or []) if enable_family_diagnostic_scores else []
    route_predecessor_by_cell = (
        dict(visibility_context.get("route_predecessor_by_cell") or {}) if enable_family_diagnostic_scores else {}
    )
    route_source_start_by_cell = (
        dict(visibility_context.get("route_source_start_by_cell") or {}) if enable_family_diagnostic_scores else {}
    )
    if not _point_clear_of_boxes(
        target,
        route_blocking_boxes,
        clearance_m=0.25,
    ):
        return {
            "target_clear_of_route_boxes": False,
            "reachable_visible_count": 0,
            "best_reachable_path_cost_m": None,
            "best_public_cell_list_position": None,
            "best_route_chain_cell_count": 0,
            "best_route_chain_tail_cell_positions": [],
            "best_route_source_start_index": None,
            "nearest_opening_distance_m": None,
            "nearest_opening_geometry_class": None,
            "visible_public_z_values_m": [],
        }

    reachable_records: list[dict[str, Any]] = []
    visible_z_values: set[float] = set()
    for cell_pos, path_cost in visibility_context["reachable"].items():
        cell = visibility_context["cells"][int(cell_pos)]
        cell_xyz = tuple(float(value) for value in cell.xyz[:3])
        visible, _ = _visible_from_pose(
            cell_xyz,
            target,
            los_blocking_boxes,
            detection_range_m=float(detection_range_m),
            vertical_fov_min_deg=float(vertical_fov_min_deg),
            vertical_fov_max_deg=float(vertical_fov_max_deg),
            los_clearance_m=float(los_clearance_m),
        )
        if not visible:
            continue
        visible_z_values.add(round(float(cell_xyz[2]), 3))
        chain_positions = (
            _route_chain_positions(int(cell_pos), route_predecessor_by_cell)
            if enable_family_diagnostic_scores
            else []
        )
        nearest_opening: dict[str, Any] | None = None
        if route_soft_cost_boxes:
            opening_records = []
            for box in route_soft_cost_boxes:
                target_dist = _distance_point_to_box(target, box)
                cell_dist = _distance_point_to_box(cell_xyz, box)
                opening_records.append(
                    {
                        "distance_m": float(min(target_dist, cell_dist)),
                        "target_distance_m": float(target_dist),
                        "public_cell_distance_m": float(cell_dist),
                        "geometry_class": str(box.get("geometry_class") or "unknown"),
                    }
                )
            opening_records.sort(key=lambda item: float(item["distance_m"]))
            nearest_opening = opening_records[0] if opening_records else None
        reachable_records.append(
            {
                "public_cell_list_position": int(cell_pos),
                "reachable_path_cost_m": float(path_cost),
                "public_cell_z_m": float(cell_xyz[2]),
                "distance_to_target_m": float(
                    math.sqrt(
                        (float(cell_xyz[0]) - float(target[0])) ** 2
                        + (float(cell_xyz[1]) - float(target[1])) ** 2
                        + (float(cell_xyz[2]) - float(target[2])) ** 2
                    )
                ),
                "vertical_gap_m": float(cell_xyz[2]) - float(target[2]),
                "route_chain_cell_count": int(len(chain_positions)),
                "route_chain_tail_cell_positions": [int(value) for value in chain_positions[-6:]],
                "route_source_start_index": route_source_start_by_cell.get(int(cell_pos)),
                "nearest_opening": nearest_opening,
            }
        )
    reachable_records.sort(
        key=lambda item: (
            float(item["reachable_path_cost_m"]),
            int(item["public_cell_list_position"]),
        )
    )
    best = reachable_records[0] if reachable_records else None
    return {
        "target_clear_of_route_boxes": True,
        "reachable_visible_count": int(len(reachable_records)),
        "best_reachable_path_cost_m": (
            float(best["reachable_path_cost_m"]) if best is not None else None
        ),
        "best_public_cell_list_position": (
            int(best["public_cell_list_position"]) if best is not None else None
        ),
        "best_public_cell_z_m": float(best["public_cell_z_m"]) if best is not None else None,
        "best_distance_to_target_m": float(best["distance_to_target_m"]) if best is not None else None,
        "best_vertical_gap_m": float(best["vertical_gap_m"]) if best is not None else None,
        "best_route_chain_cell_count": int(best.get("route_chain_cell_count") or 0) if best is not None else 0,
        "best_route_chain_tail_cell_positions": (
            [int(value) for value in best.get("route_chain_tail_cell_positions", [])] if best is not None else []
        ),
        "best_route_source_start_index": best.get("route_source_start_index") if best is not None else None,
        "nearest_opening_distance_m": (
            float((best.get("nearest_opening") or {}).get("distance_m"))
            if best is not None and best.get("nearest_opening") is not None
            else None
        ),
        "nearest_opening_target_distance_m": (
            float((best.get("nearest_opening") or {}).get("target_distance_m"))
            if best is not None and best.get("nearest_opening") is not None
            else None
        ),
        "nearest_opening_public_cell_distance_m": (
            float((best.get("nearest_opening") or {}).get("public_cell_distance_m"))
            if best is not None and best.get("nearest_opening") is not None
            else None
        ),
        "nearest_opening_geometry_class": (
            str((best.get("nearest_opening") or {}).get("geometry_class"))
            if best is not None and best.get("nearest_opening") is not None
            else None
        ),
        "visible_public_z_values_m": sorted(float(value) for value in visible_z_values),
        "visibility_geometry_source": str(visibility_context.get("geometry_source") or "legacy_visual"),
        "route_geometry_source": str(visibility_context.get("route_geometry_source") or "legacy_visual_blocking_boxes_v1"),
        "los_geometry_source": str(visibility_context.get("los_geometry_source") or "legacy_visual_blocking_boxes_v1"),
    }


def _nearest_challenge_score(
    *,
    stats: dict[str, Any],
    offset: float,
    public_frontier_cell_count: int,
    rng: random.Random,
    challenge_family: str = "mix",
) -> float:
    visible_count = max(1, int(stats.get("reachable_visible_count") or 0))
    best_path = float(stats.get("best_reachable_path_cost_m") or 0.0)
    best_pos = int(stats.get("best_public_cell_list_position") or 0)
    cell_count = max(1, int(public_frontier_cell_count))
    opening_distance = stats.get("nearest_opening_distance_m")
    opening_score = 0.0
    if opening_distance is not None:
        opening_score = max(0.0, 1.0 - float(opening_distance) / 18.0)
        if str(stats.get("nearest_opening_geometry_class") or "") == "door_or_storefront_entry":
            opening_score = min(1.0, opening_score + 0.20)
    route_chain_score = min(1.0, float(stats.get("best_route_chain_cell_count") or 0) / 8.0)
    rarity_score = 1.0 / float(visible_count)
    path_score = min(1.0, best_path / 160.0)
    late_cell_score = float(best_pos) / float(max(1, cell_count - 1))
    altitude_extreme_score = 1.0 if float(offset) <= 2.8 or float(offset) >= 8.8 else 0.35
    z_layer_count = len(stats.get("visible_public_z_values_m") or [])
    z_specificity_score = 1.0 / float(max(1, z_layer_count))
    base_score = float(
        4.0 * rarity_score
        + 2.0 * path_score
        + 1.25 * late_cell_score
        + 1.0 * altitude_extreme_score
        + 0.75 * z_specificity_score
        + 0.90 * opening_score
        + 0.75 * route_chain_score
        + rng.random() * 1.0e-4
    )
    if str(challenge_family).strip().lower() != "f1_f6_composite":
        return base_score
    active_config = SELECTED_COMPOSITE_PROFILE_CONFIGS[str(ACTIVE_SELECTED_COMPOSITE_PROFILE)]
    static_geometry_owner = str(
        active_config.get("static_geometry_owner_profile_id") or ACTIVE_SELECTED_COMPOSITE_PROFILE
    )
    owner_config = SELECTED_COMPOSITE_PROFILE_CONFIGS.get(static_geometry_owner, active_config)
    scoring_mode = str(active_config.get("static_scoring_mode") or "")
    if scoring_mode == "inherit_static_geometry_owner":
        scoring_mode = str(owner_config.get("static_scoring_mode") or "contract_profile_focus_v4")
    if scoring_mode == "eligible_public_geometry_seeded_sampling_v1":
        # Seeded exchangeable ordering after public legality filtering.  This
        # is generator-neutral with respect to F1-F9 scores, not a claim that
        # the resulting distribution is uniform or empirically realistic.
        return float(rng.random())
    if static_geometry_owner == DEFAULT_SELECTED_COMPOSITE_PROFILE:
        # The formal448 v2b distribution was generated before profile-focused
        # scoring existed.  Keep its exact base-score behavior as the frozen
        # control; applying the v3 search objective here would silently mutate
        # the control while retaining the same profile name.
        return base_score

    f1_score = max(altitude_extreme_score, z_specificity_score)
    f2_score = opening_score
    f3_score = max(path_score, late_cell_score)
    f4_score = max(route_chain_score, 0.50 * f3_score + 0.50 * late_cell_score)
    f5_score = max(0.65 * f3_score + 0.35 * (1.0 if float(offset) >= 6.8 else 0.25), late_cell_score)
    f6_score = max(
        1.0 - min(1.0, (float(visible_count) / float(max(1, public_frontier_cell_count))) / 0.05),
        1.0 if visible_count <= 2 else 0.0,
    )
    component_scores = {
        "f1_altitude_decoupled": float(f1_score),
        "f2_opening_los": float(f2_score),
        "f3_far_sector_tail": float(f3_score),
        "f4_chain_continuity": float(f4_score),
        "f5_post_confirm_debt": float(f5_score),
        "f6_decoy_coverage": float(f6_score),
    }
    selected_scores = [component_scores.get(name, 0.0) for name in COMPOSITE_SELECTED_COMPONENTS]
    diagnostic_scores = [component_scores.get(name, 0.0) for name in COMPOSITE_DIAGNOSTIC_COMPONENTS]
    selected_mean = sum(selected_scores) / float(max(1, len(selected_scores)))
    selected_min = min(selected_scores) if selected_scores else 0.0
    diagnostic_mean = sum(diagnostic_scores) / float(max(1, len(diagnostic_scores))) if diagnostic_scores else 0.0
    profile_focus_score = 4.0 * selected_mean + 1.5 * selected_min - 1.0 * diagnostic_mean
    return float(base_score + profile_focus_score)


def _choose_from_high_score_pool(
    eligible: list[tuple[float, tuple[float, float, float], float, dict[str, Any]]],
    *,
    rng: random.Random,
    pool_size: int = NEAREST_CHALLENGE_SELECTION_POOL_SIZE,
    score_window: float = NEAREST_CHALLENGE_SELECTION_SCORE_WINDOW,
) -> tuple[float, tuple[float, float, float], float, dict[str, Any]]:
    """Pick a seed-specific target while preserving nearest-challenge difficulty."""
    if not eligible:
        raise ValueError("eligible must not be empty")
    best_score = float(eligible[0][0])
    pool = [
        item
        for item in eligible[: max(1, int(pool_size))]
        if float(item[0]) >= best_score - max(0.0, float(score_window))
    ]
    if not pool:
        pool = eligible[:1]
    weights = [math.exp((float(item[0]) - best_score) / 0.15) for item in pool]
    total = sum(weights)
    if total <= 0.0:
        return pool[0]
    draw = rng.random() * total
    acc = 0.0
    for item, weight in zip(pool, weights):
        acc += float(weight)
        if draw <= acc:
            return item
    return pool[-1]


def _challenge_family_tags_no_xyz(
    *,
    stats: dict[str, Any],
    offset: float,
    public_frontier_cell_count: int,
) -> tuple[list[str], dict[str, float]]:
    cell_count = max(1, int(public_frontier_cell_count))
    visible_count = max(0, int(stats.get("reachable_visible_count") or 0))
    best_path = float(stats.get("best_reachable_path_cost_m") or 0.0)
    best_pos = int(stats.get("best_public_cell_list_position") or 0)
    z_layer_count = len(stats.get("visible_public_z_values_m") or [])
    visible_ratio = float(visible_count) / float(cell_count)
    late_cell_ratio = float(best_pos) / float(max(1, cell_count - 1))
    offset_value = float(offset)
    opening_distance = stats.get("nearest_opening_distance_m")
    opening_class = str(stats.get("nearest_opening_geometry_class") or "")
    opening_score = 0.0
    if opening_distance is not None:
        opening_score = max(0.0, 1.0 - float(opening_distance) / 18.0)
        if opening_class == "door_or_storefront_entry":
            opening_score = min(1.0, opening_score + 0.20)
    route_chain_count = int(stats.get("best_route_chain_cell_count") or 0)

    f1_score = max(
        1.0 if offset_value <= 2.8 or offset_value >= 8.8 else 0.0,
        1.0 / float(max(1, z_layer_count)),
    )
    f2_score = opening_score
    f3_score = max(min(1.0, best_path / 160.0), late_cell_ratio)
    f4_score = max(min(1.0, float(route_chain_count) / 8.0), 0.50 * f3_score + 0.50 * late_cell_ratio)
    f5_score = max(0.65 * f3_score + 0.35 * (1.0 if offset_value >= 6.8 else 0.25), late_cell_ratio)
    f6_score = max(
        1.0 - min(1.0, visible_ratio / 0.05),
        1.0 if visible_count <= 2 else 0.0,
    )
    f7_proposal_score = min(
        1.0,
        0.40 * f3_score + 0.35 * f4_score + 0.25 * (1.0 if visible_count <= 2 else 0.0),
    )
    f8_proposal_score = min(
        1.0,
        0.40 * f4_score + 0.30 * f5_score + 0.30 * min(1.0, float(visible_count) / 4.0),
    )
    f9_proposal_score = min(
        1.0,
        0.45 * f6_score + 0.35 * (1.0 if visible_count <= 3 else 0.0) + 0.20 * late_cell_ratio,
    )

    tags: list[str] = []
    if f1_score >= 0.75:
        tags.append("f1_altitude_decoupled")
    if f2_score >= 0.35:
        tags.append("f2_opening_los")
    if f3_score >= 0.55:
        tags.append("f3_far_sector_tail")
    if f4_score >= 0.55:
        tags.append("f4_chain_continuity")
    if f5_score >= 0.65:
        tags.append("f5_post_confirm_debt")
    if f6_score >= 0.75:
        tags.append("f6_decoy_coverage")
    if not tags:
        tags.append("nearest_challenge_mix")

    return (
        tags,
        {
            "f1_altitude_decoupled_score": float(round(f1_score, 6)),
            "f2_opening_los_score": float(round(f2_score, 6)),
            "f3_far_sector_tail_score": float(round(f3_score, 6)),
            "f4_chain_continuity_score": float(round(f4_score, 6)),
            "f5_post_confirm_debt_score": float(round(f5_score, 6)),
            "f6_decoy_coverage_score": float(round(f6_score, 6)),
            "f7_delayed_reveal_bottleneck_unlock_proposal_score": float(round(f7_proposal_score, 6)),
            "f8_cooperative_handoff_split_confirm_proposal_score": float(round(f8_proposal_score, 6)),
            "f9_ambiguity_cluster_symmetry_breaking_proposal_score": float(round(f9_proposal_score, 6)),
            "diagnostic_proposal_scores_are_metadata_only": 1.0,
            "reachable_visible_count": float(visible_count),
            "visible_public_cell_ratio": float(round(visible_ratio, 6)),
            "best_public_cell_late_ratio": float(round(late_cell_ratio, 6)),
            "best_route_chain_cell_count": float(route_chain_count),
        },
    )


def _challenge_family_requirements(challenge_family: str) -> list[str]:
    family = str(challenge_family).strip().lower()
    if family == "f1_f6_composite":
        return list(COMPOSITE_SELECTED_COMPONENTS)
    if family in set(COMPOSITE_V2_IMPLEMENTED_COMPONENTS):
        return [family]
    return []


def _challenge_family_gate_from_stats(
    *,
    challenge_family: str,
    selected_stats: list[dict[str, Any]],
) -> dict[str, Any]:
    family = str(challenge_family).strip().lower()
    implemented = _challenge_family_requirements(family)
    counts = {name: 0 for name in COMPOSITE_V2_IMPLEMENTED_COMPONENTS}
    for stat in selected_stats:
        for tag in stat.get("challenge_family_tags") or []:
            if tag in counts:
                counts[tag] += 1
    missing_required = [name for name in implemented if counts.get(name, 0) <= 0]
    return {
        "challenge_family": family,
        "challenge_family_implementation_status": CHALLENGE_FAMILY_IMPLEMENTATION_STATUS.get(family, "unknown"),
        "selected_composite_profile": (
            str(ACTIVE_SELECTED_COMPOSITE_PROFILE) if family == "f1_f6_composite" else None
        ),
        "candidate_family_components": list(COMPOSITE_V2_IMPLEMENTED_COMPONENTS)
        if family == "f1_f6_composite"
        else implemented,
        "selected_family_components": implemented,
        "diagnostic_family_components": list(COMPOSITE_DIAGNOSTIC_COMPONENTS)
        if family == "f1_f6_composite"
        else [],
        "challenge_family_required_components": implemented,
        "challenge_family_required_components_v0": implemented,
        "challenge_family_required_components_v2": implemented,
        "challenge_family_component_counts": counts,
        "challenge_family_missing_required_components": missing_required,
        "challenge_family_missing_required_components_v0": missing_required,
        "challenge_family_missing_required_components_v2": missing_required,
        "challenge_family_gate_pass": not missing_required,
        "selected_composite_profile_metadata": (
            _selected_composite_profile_metadata() if family == "f1_f6_composite" else None
        ),
        "diagnostic_family_proposals": _diagnostic_family_proposal_metadata(),
    }


def _choose_nearest_challenge_targets(
    *,
    rng: random.Random,
    starts: list[tuple[float, float, float]],
    volume: list[float],
    count: int,
    base_ground_zs: list[float],
    min_start_target_xy_m: float,
    min_pairwise_target_xy_m: float,
    min_target_z_span_m: float,
    min_pairwise_target_z_delta_m: float,
    target_candidate_grid_mode: str,
    target_candidate_xy_step_m: float,
    target_altitude_mode: str,
    target_ground_mode: str,
    placement_context: dict[str, Any] | None,
    enforce_target_placement_audit_filter: bool,
    target_radius_m: float,
    target_height_m: float,
    min_recommended_clearance_m: float,
    visibility_context: dict[str, Any],
    detection_range_m: float,
    vertical_fov_min_deg: float,
    vertical_fov_max_deg: float,
    los_clearance_m: float,
    min_reachable_visible_cells: int,
    challenge_family: str = "mix",
    nearest_challenge_selection_pool_size: int = NEAREST_CHALLENGE_SELECTION_POOL_SIZE,
    nearest_challenge_selection_score_window: float = NEAREST_CHALLENGE_SELECTION_SCORE_WINDOW,
) -> tuple[list[tuple[float, float, float]], list[float], list[float], dict[str, Any]]:
    candidates_xy = _candidate_xy_grid(
        volume,
        mode=target_candidate_grid_mode,
        target_candidate_xy_step_m=target_candidate_xy_step_m,
    )
    offsets = _height_offsets(
        count,
        min_span_m=min_target_z_span_m,
        min_pairwise_delta_m=min_pairwise_target_z_delta_m,
        mode=target_altitude_mode,
    )
    selected: list[tuple[float, float, float]] = []
    ground_zs: list[float] = []
    selected_stats: list[dict[str, Any]] = []
    sector_seen: set[str] = set()
    public_frontier_cell_count = int(visibility_context.get("public_frontier_cell_count") or 0)

    for target_index, offset in enumerate(offsets):
        scored: list[tuple[float, tuple[float, float, float], float, dict[str, Any]]] = []
        rejection_counts = {
            "no_local_ground": 0,
            "too_close_to_start": 0,
            "placement_audit": 0,
            "not_publicly_reachable_visible": 0,
        }
        local_xy = list(candidates_xy)
        rng.shuffle(local_xy)
        for x, y in local_xy:
            made = _make_target_at_offset(
                x=float(x),
                y=float(y),
                offset=float(offset),
                volume=volume,
                base_ground_zs=base_ground_zs,
                target_ground_mode=str(target_ground_mode),
                placement_context=placement_context,
            )
            if made is None:
                rejection_counts["no_local_ground"] += 1
                continue
            target, ground_z = made
            if min(_distance_xy(start, target) for start in starts) < min_start_target_xy_m:
                rejection_counts["too_close_to_start"] += 1
                continue
            if bool(enforce_target_placement_audit_filter) and not _target_placement_audit_filter_pass(
                target=target,
                placement_context=placement_context,
                target_radius_m=float(target_radius_m),
                target_height_m=float(target_height_m),
                min_recommended_clearance_m=float(min_recommended_clearance_m),
            ):
                rejection_counts["placement_audit"] += 1
                continue
            stats = _target_visibility_stats(
                target=target,
                visibility_context=visibility_context,
                detection_range_m=float(detection_range_m),
                vertical_fov_min_deg=float(vertical_fov_min_deg),
                vertical_fov_max_deg=float(vertical_fov_max_deg),
                los_clearance_m=float(los_clearance_m),
            )
            if int(stats.get("reachable_visible_count") or 0) < int(min_reachable_visible_cells):
                rejection_counts["not_publicly_reachable_visible"] += 1
                continue
            score = _nearest_challenge_score(
                stats=stats,
                offset=float(offset),
                public_frontier_cell_count=public_frontier_cell_count,
                rng=rng,
                challenge_family=str(challenge_family),
            )
            scored.append((float(score), target, float(ground_z), stats))
        scored.sort(key=lambda item: item[0], reverse=True)
        selected_target: tuple[float, float, float] | None = None
        selected_ground: float | None = None
        selected_stat: dict[str, Any] | None = None
        selected_score: float | None = None
        pairwise_scales = (1.0,) if str(challenge_family).strip().lower() == "f1_f6_composite" else (1.0, 0.85, 0.70)
        for relax_sector in (False, True):
            for pairwise_scale in pairwise_scales:
                eligible: list[tuple[float, tuple[float, float, float], float, dict[str, Any]]] = []
                for score, target, ground_z, stats in scored:
                    if any(
                        _distance_xy(existing, target) < pairwise_scale * float(min_pairwise_target_xy_m)
                        for existing in selected
                    ):
                        continue
                    sector = _sector_id(target, volume)
                    if (
                        not relax_sector
                        and target_index < min(4, count)
                        and len(sector_seen) < min(4, count)
                        and sector in sector_seen
                    ):
                        continue
                    eligible.append((float(score), target, float(ground_z), stats))
                if eligible:
                    score, target, ground_z, stats = _choose_from_high_score_pool(
                        eligible,
                        rng=rng,
                        pool_size=int(nearest_challenge_selection_pool_size),
                        score_window=float(nearest_challenge_selection_score_window),
                    )
                    selected_target = target
                    selected_ground = float(ground_z)
                    selected_stat = dict(stats)
                    selected_score = float(score)
                    sector_seen.add(_sector_id(target, volume))
                if selected_target is not None:
                    break
            if selected_target is not None:
                break
        if selected_target is None or selected_ground is None or selected_stat is None:
            selection_reason = "no_candidate_survived_public_filters" if not scored else "selected_candidates_conflicted_with_diversity_constraints"
            raise RuntimeError(
                f"Could not generate nearest-challenge target {target_index + 1}/{count} "
                f"under current public-frontier and sensor constraints; reason={selection_reason}; "
                f"offset_m={float(offset):.6f}; grid_candidates={len(local_xy)}; "
                f"scored_candidates={len(scored)}; rejection_counts={rejection_counts}"
            )
        selected.append(selected_target)
        ground_zs.append(float(selected_ground))
        selected_stat["nearest_challenge_score"] = float(selected_score or 0.0)
        selected_stat["target_offset_above_ground_m"] = float(offset)
        selected_stat["sector_id"] = _sector_id(selected_target, volume)
        tags, family_scores = _challenge_family_tags_no_xyz(
            stats=selected_stat,
            offset=float(offset),
            public_frontier_cell_count=public_frontier_cell_count,
        )
        selected_stat["challenge_family_tags"] = tags
        selected_stat["challenge_family_scores_no_xyz"] = family_scores
        selected_stats.append(selected_stat)

    visible_counts = [int(item.get("reachable_visible_count") or 0) for item in selected_stats]
    best_costs = [
        float(item["best_reachable_path_cost_m"])
        for item in selected_stats
        if item.get("best_reachable_path_cost_m") is not None
    ]
    challenge_gate = _challenge_family_gate_from_stats(
        challenge_family=str(challenge_family),
        selected_stats=selected_stats,
    )
    return (
        selected,
        ground_zs,
        offsets,
        {
            "target_distribution_mode": "nearest_challenge",
            "challenge_family": str(challenge_family).strip().lower(),
            "challenge_family_metadata_no_target_xyz": True,
            "nearest_challenge_design_goal": (
                "Stress greedy nearest-frontier coverage using legal targets with sparse or late reachable "
                "public-view opportunities, without leaking hidden target coordinates to policy/planner inputs."
            ),
            "f1_f6_composite_version": (
                SELECTED_COMPOSITE_VERSION
                if str(challenge_family).strip().lower() == "f1_f6_composite"
                else None
            ),
            "selected_composite_profile": (
                str(ACTIVE_SELECTED_COMPOSITE_PROFILE)
                if str(challenge_family).strip().lower() == "f1_f6_composite"
                else None
            ),
            "formal_f1_f6_composite": False,
            "formal_selected_family_composite": str(challenge_family).strip().lower() == "f1_f6_composite",
            "implemented_family_components": (
                list(COMPOSITE_V2_IMPLEMENTED_COMPONENTS)
                if str(challenge_family).strip().lower() == "f1_f6_composite"
                else _challenge_family_requirements(str(challenge_family))
            ),
            "selected_family_components": (
                list(COMPOSITE_SELECTED_COMPONENTS)
                if str(challenge_family).strip().lower() == "f1_f6_composite"
                else _challenge_family_requirements(str(challenge_family))
            ),
            "diagnostic_family_components": (
                list(COMPOSITE_DIAGNOSTIC_COMPONENTS)
                if str(challenge_family).strip().lower() == "f1_f6_composite"
                else []
            ),
            "missing_family_components": (
                []
                if str(challenge_family).strip().lower() == "f1_f6_composite"
                else []
            ),
            **challenge_gate,
            "nearest_challenge_reachable_visible_counts": visible_counts,
            "nearest_challenge_min_reachable_visible_count": min(visible_counts) if visible_counts else None,
            "nearest_challenge_max_reachable_visible_count": max(visible_counts) if visible_counts else None,
            "nearest_challenge_only_one_visible_target_count": sum(1 for value in visible_counts if int(value) == 1),
            "nearest_challenge_best_path_costs_m": best_costs,
            "nearest_challenge_mean_best_path_cost_m": (
                float(sum(best_costs) / len(best_costs)) if best_costs else None
            ),
            "nearest_challenge_seed_diversity_selection_pool_size": int(nearest_challenge_selection_pool_size),
            "nearest_challenge_seed_diversity_selection_score_window": float(
                nearest_challenge_selection_score_window
            ),
            "nearest_challenge_target_stats_no_xyz": selected_stats,
        },
    )


def _choose_visible_reachable_targets(
    *,
    rng: random.Random,
    starts: list[tuple[float, float, float]],
    volume: list[float],
    count: int,
    base_ground_zs: list[float],
    min_start_target_xy_m: float,
    min_pairwise_target_xy_m: float,
    min_target_z_span_m: float,
    min_pairwise_target_z_delta_m: float,
    target_candidate_grid_mode: str,
    target_candidate_xy_step_m: float,
    target_altitude_mode: str,
    target_ground_mode: str,
    placement_context: dict[str, Any] | None,
    enforce_target_placement_audit_filter: bool,
    target_radius_m: float,
    target_height_m: float,
    min_recommended_clearance_m: float,
    visibility_context: dict[str, Any],
    detection_range_m: float,
    vertical_fov_min_deg: float,
    vertical_fov_max_deg: float,
    los_clearance_m: float,
    min_reachable_visible_cells: int,
) -> tuple[list[tuple[float, float, float]], list[float], list[float]]:
    candidates_xy = _candidate_xy_grid(
        volume,
        mode=target_candidate_grid_mode,
        target_candidate_xy_step_m=target_candidate_xy_step_m,
    )
    offsets = _height_offsets(
        count,
        min_span_m=min_target_z_span_m,
        min_pairwise_delta_m=min_pairwise_target_z_delta_m,
        mode=target_altitude_mode,
    )
    selected: list[tuple[float, float, float]] = []
    ground_zs: list[float] = []
    sector_seen: set[str] = set()

    for target_index, offset in enumerate(offsets):
        local_xy = list(candidates_xy)
        rng.shuffle(local_xy)
        selected_target: tuple[float, float, float] | None = None
        selected_ground: float | None = None
        for relax_sector in (False, True):
            for pairwise_scale in (1.0, 0.85, 0.70):
                for x, y in local_xy:
                    made = _make_target_at_offset(
                        x=float(x),
                        y=float(y),
                        offset=float(offset),
                        volume=volume,
                        base_ground_zs=base_ground_zs,
                        target_ground_mode=str(target_ground_mode),
                        placement_context=placement_context,
                    )
                    if made is None:
                        continue
                    target, ground_z = made
                    if min(_distance_xy(start, target) for start in starts) < min_start_target_xy_m:
                        continue
                    if any(
                        _distance_xy(existing, target) < pairwise_scale * float(min_pairwise_target_xy_m)
                        for existing in selected
                    ):
                        continue
                    sector = _sector_id(target, volume)
                    if (
                        not relax_sector
                        and target_index < min(4, count)
                        and len(sector_seen) < min(4, count)
                        and sector in sector_seen
                    ):
                        continue
                    if not _is_target_visible_reachable(
                        target=target,
                        visibility_context=visibility_context,
                        detection_range_m=float(detection_range_m),
                        vertical_fov_min_deg=float(vertical_fov_min_deg),
                        vertical_fov_max_deg=float(vertical_fov_max_deg),
                        los_clearance_m=float(los_clearance_m),
                        min_reachable_visible_cells=int(min_reachable_visible_cells),
                    ):
                        continue
                    if bool(enforce_target_placement_audit_filter) and not _target_placement_audit_filter_pass(
                        target=target,
                        placement_context=placement_context,
                        target_radius_m=float(target_radius_m),
                        target_height_m=float(target_height_m),
                        min_recommended_clearance_m=float(min_recommended_clearance_m),
                    ):
                        continue
                    selected_target = target
                    selected_ground = float(ground_z)
                    sector_seen.add(sector)
                    break
                if selected_target is not None:
                    break
            if selected_target is not None:
                break
        if selected_target is None or selected_ground is None:
            raise RuntimeError(
                f"Could not generate visible/reachable target {target_index + 1}/{count} "
                f"under current public-frontier and sensor constraints"
            )
        selected.append(selected_target)
        ground_zs.append(float(selected_ground))
    return selected, ground_zs, offsets


def _public_manifest(
    *,
    base_public: dict[str, Any],
    target_count: int,
    seed: int,
    change_id: str,
) -> dict[str, Any]:
    payload = copy.deepcopy(base_public)
    payload["schema"] = "md_qd_swarm_s4_s5_e10_city_public_target_density_manifest_v1"
    payload["change_id"] = change_id
    payload["target_count"] = int(target_count)
    payload["target_density_seed"] = int(seed)
    payload["manifest_role"] = "policy_planner_training_public_input"
    payload["policy_may_load_this_file"] = True
    payload["target_coordinates_available_to_policy"] = False
    payload["evaluator_hidden_manifest_required"] = True
    payload["claim_boundary"] = (
        "Public target-density manifest. It intentionally contains no target coordinates; "
        "only evaluator hidden manifests may contain targets."
    )
    payload.pop("targets", None)
    payload.pop("source_scene_manifest_path", None)
    payload.pop("hidden_manifest_path", None)
    payload["forbidden_policy_inputs"] = sorted(
        set(payload.get("forbidden_policy_inputs") or [])
        | {"hidden target coordinates", "evaluator_hidden_target_manifest"}
    )
    payload["mission_manifest_hash_sha256"] = _canonical_sha256(payload)
    return payload


def _hidden_manifest(
    *,
    base_hidden: dict[str, Any],
    public_payload: dict[str, Any],
    public_path: Path,
    targets: list[tuple[float, float, float]],
    ground_zs: list[float],
    offsets: list[float],
    seed: int,
    change_id: str,
) -> dict[str, Any]:
    payload = copy.deepcopy(base_hidden)
    payload["schema"] = "md_qd_swarm_s4_s5_e10_city_evaluator_hidden_target_density_manifest_v1"
    payload["change_id"] = change_id
    payload["target_count"] = len(targets)
    payload["target_density_seed"] = int(seed)
    payload["targets"] = [[float(x), float(y), float(z)] for x, y, z in targets]
    payload["target_ground_zs"] = [float(value) for value in ground_zs]
    payload["target_offsets_above_ground_m"] = [float(value) for value in offsets]
    payload["public_manifest_path"] = str(public_path)
    payload["public_manifest_hash_sha256"] = str(public_payload.get("mission_manifest_hash_sha256"))
    payload["planner_may_load_this_file"] = False
    payload["policy_may_load_this_file"] = False
    payload["warmstart_label_builder_may_load_this_file"] = False
    payload.pop("target_confirm_dwell_s", None)
    payload["target_confirm_policy"] = "brief_event_gated_hover_until_confirmation_then_release"
    payload["target_confirm_fixed_wall_time_s"] = None
    payload["manifest_role"] = "evaluator_only_hidden_target_truth"
    payload["claim_boundary"] = (
        "Evaluator-only target-density hidden manifest. Any actor/planner/training "
        "observation path containing these coordinates before detection is invalid."
    )
    payload["hidden_manifest_hash_sha256"] = _canonical_sha256(payload)
    return payload


def _audit_scene_manifest(
    *,
    base_scene: dict[str, Any],
    targets: list[tuple[float, float, float]],
    ground_zs: list[float],
    offsets: list[float],
    target_count: int,
    seed: int,
    public_path: Path,
    hidden_path: Path,
    change_id: str,
) -> dict[str, Any]:
    payload = copy.deepcopy(base_scene)
    mission = copy.deepcopy(payload.get("mission_semantics") or {})
    mission["targets"] = [[float(x), float(y), float(z)] for x, y, z in targets]
    mission["target_ground_zs"] = [float(value) for value in ground_zs]
    mission["target_offsets_above_ground_m"] = [float(value) for value in offsets]
    mission["target_count"] = int(target_count)
    mission["target_density_seed"] = int(seed)
    mission["public_manifest_path"] = str(public_path)
    mission["hidden_manifest_path"] = str(hidden_path)
    payload["mission_semantics"] = mission
    payload["schema"] = "md_qd_swarm_s4_s5_e10_city_target_density_audit_scene_manifest_v1"
    payload["change_id"] = change_id
    payload["target_density_seed"] = int(seed)
    payload["target_count"] = int(target_count)
    payload["manifest_role"] = "static_audit_only_contains_hidden_targets"
    payload["policy_may_load_this_file"] = False
    payload["planner_may_load_this_file"] = False
    payload["claim_boundary"] = (
        "Audit scene manifest contains hidden targets and must not be loaded by actor, "
        "planner, or training observation code."
    )
    payload["audit_scene_manifest_hash_sha256"] = _canonical_sha256(payload)
    return payload


def generate(
    *,
    base_public_path: Path,
    base_hidden_path: Path,
    base_scene_path: Path,
    output_dir: Path,
    target_counts: list[int],
    seeds: list[int],
    min_start_target_xy_m: float,
    min_pairwise_target_xy_m: float,
    min_target_z_span_m: float,
    min_pairwise_target_z_delta_m: float,
    require_target_visibility_reachability: bool,
    xy_step_m: float,
    z_values_m: list[float],
    obstacle_clearance_m: float,
    path_clearance_m: float,
    detection_range_m: float,
    vertical_fov_min_deg: float,
    vertical_fov_max_deg: float,
    los_clearance_m: float,
    route_graph_max_edge_dist_m: float,
    route_graph_max_edge_z_delta_m: float,
    route_nearest_start_limit: int,
    min_reachable_visible_cells: int,
    target_candidate_grid_mode: str,
    target_candidate_xy_step_m: float,
    target_altitude_mode: str,
    target_distribution_mode: str,
    challenge_family: str,
    geometry_source: str,
    opening_aware_geometry_dir: str,
    allow_repeated_target_altitudes: bool,
    target_ground_mode: str,
    historical_local_ground_cache: str,
    historical_local_ground_cache_sha256: str,
    enforce_target_placement_audit_filter: bool,
    target_radius_m: float,
    target_height_m: float,
    min_recommended_clearance_m: float,
    max_selection_attempts: int,
    nearest_challenge_selection_pool_size: int,
    nearest_challenge_selection_score_window: float,
) -> dict[str, Any]:
    base_public = _read_json(base_public_path)
    base_hidden = _read_json(base_hidden_path)
    base_scene = _read_json(base_scene_path)
    starts = [_point3(item, name="drone_starts") for item in base_public.get("drone_starts") or []]
    if len(starts) != 8 or int(base_public.get("agent_count") or 0) != 8:
        raise ValueError("Target-density generation requires exactly 8 public starts")
    volume = [float(value) for value in base_public.get("formal_scoring_volume_m") or []]
    if len(volume) < 6:
        raise ValueError("Public manifest lacks formal_scoring_volume_m")
    base_ground_zs = [float(value) for value in base_hidden.get("target_ground_zs") or []] or [6.0]
    placement_context: dict[str, Any] | None = None
    placement_context_source = "not_required"
    historical_local_ground_cache_binding: dict[str, Any] | None = None
    if str(target_ground_mode).strip().lower() == "local_drivable_surface" or bool(
        enforce_target_placement_audit_filter
    ):
        try:
            placement_context = _build_target_placement_context(public_manifest=base_public, volume=volume)
            placement_context_source = "usd_collision_and_visual_boxes"
        except ModuleNotFoundError as exc:
            if (
                exc.name != "pxr"
                or str(geometry_source).strip().lower() != "opening_aware"
                or str(target_ground_mode).strip().lower() != "global_median"
            ):
                raise
            opening_geometry = _load_opening_aware_generation_geometry(Path(str(opening_aware_geometry_dir)))
            placement_context = _opening_aware_static_placement_context(opening_geometry)
            placement_context_source = str(placement_context["placement_context_source"])
    if str(target_ground_mode).strip().lower() == "local_drivable_surface":
        if placement_context is None:
            raise ValueError("local_drivable_surface requires a target placement context")
        if not list(placement_context.get("ground_boxes") or []):
            support_context = _load_historical_local_ground_support_cache(
                cache_path_value=str(historical_local_ground_cache),
                expected_sha256=str(historical_local_ground_cache_sha256),
                volume=volume,
                target_candidate_grid_mode=str(target_candidate_grid_mode),
                target_candidate_xy_step_m=float(target_candidate_xy_step_m),
            )
            placement_context.update(support_context)
            historical_local_ground_cache_binding = dict(support_context["historical_local_ground_cache"])
            placement_context_source = "usd_collision_visual_plus_historical_city_local_ground_support_cache_v1"
        elif str(historical_local_ground_cache).strip() or str(historical_local_ground_cache_sha256).strip():
            raise ValueError(
                "historical local-ground cache is only permitted when direct USD ground boxes are unavailable"
            )
    visibility_context: dict[str, Any] | None = None
    if bool(require_target_visibility_reachability):
        visibility_context = _build_visibility_context(
            public_manifest=base_public,
            starts=starts,
            volume=volume,
            xy_step_m=float(xy_step_m),
            z_values_m=[float(value) for value in z_values_m],
            obstacle_clearance_m=float(obstacle_clearance_m),
            path_clearance_m=float(path_clearance_m),
            route_graph_max_edge_dist_m=float(route_graph_max_edge_dist_m),
            route_graph_max_edge_z_delta_m=float(route_graph_max_edge_z_delta_m),
            route_nearest_start_limit=int(route_nearest_start_limit),
            geometry_source=str(geometry_source),
            opening_aware_geometry_dir=str(opening_aware_geometry_dir),
        )
    if str(target_distribution_mode) == "nearest_challenge" and visibility_context is None:
        raise ValueError("target_distribution_mode=nearest_challenge requires visibility/reachability filtering")
    challenge_family = str(challenge_family).strip().lower()
    if challenge_family not in CHALLENGE_FAMILY_CHOICES:
        raise ValueError(f"Unknown challenge_family={challenge_family!r}")
    if challenge_family != "mix" and str(target_distribution_mode) != "nearest_challenge":
        raise ValueError(
            "challenge_family other than mix requires target_distribution_mode=nearest_challenge "
            "so the generated layout has public-frontier visibility/path metadata"
        )
    if challenge_family != "mix" and visibility_context is None:
        raise ValueError("challenge_family other than mix requires visibility/reachability filtering")
    if visibility_context is not None:
        # Route predecessors and opening-aware soft boxes are already public
        # geometry products.  Older runs never enabled their diagnostic path,
        # so F2 was always null/zero and F4 silently fell back to a correlated
        # path-cost proxy.  Enable the repaired path only for the versioned v4
        # hypotheses.  Frozen v2b and legacy v3 aliases retain their historical
        # score behavior and provenance.  This never changes policy inputs or
        # permits hidden-target access.
        visibility_context["enable_family_diagnostic_scores"] = bool(
            str(target_distribution_mode) == "nearest_challenge"
            and str(ACTIVE_SELECTED_COMPOSITE_PROFILE).startswith("v4_")
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, Any]] = []
    hard_failures: list[str] = []
    for target_count in target_counts:
        for seed in seeds:
            print(
                f"[plan02-generator] layout start target_count={int(target_count)} seed={int(seed)}",
                file=sys.stderr,
                flush=True,
            )
            targets: list[tuple[float, float, float]] = []
            ground_zs: list[float] = []
            offsets: list[float] = []
            metrics: dict[str, Any] = {}
            selection_metadata: dict[str, Any] = {}
            last_error: str | None = None
            selection_attempt_count = 0
            layout_gate_passed = False
            for attempt in range(max(1, int(max_selection_attempts))):
                selection_attempt_count = int(attempt) + 1
                rng = random.Random((int(seed) * 1009) + (int(target_count) * 9176) + int(attempt) * 104729)
                try:
                    selection_metadata = {}
                    if visibility_context is not None and str(target_distribution_mode) == "nearest_challenge":
                        targets, ground_zs, offsets, selection_metadata = _choose_nearest_challenge_targets(
                            rng=rng,
                            starts=starts,
                            volume=volume,
                            count=int(target_count),
                            base_ground_zs=base_ground_zs,
                            min_start_target_xy_m=float(min_start_target_xy_m),
                            min_pairwise_target_xy_m=float(min_pairwise_target_xy_m),
                            min_target_z_span_m=float(min_target_z_span_m),
                            min_pairwise_target_z_delta_m=float(min_pairwise_target_z_delta_m),
                            target_candidate_grid_mode=str(target_candidate_grid_mode),
                            target_candidate_xy_step_m=float(target_candidate_xy_step_m),
                            target_altitude_mode=str(target_altitude_mode),
                            target_ground_mode=str(target_ground_mode),
                            placement_context=placement_context,
                            enforce_target_placement_audit_filter=bool(enforce_target_placement_audit_filter),
                            target_radius_m=float(target_radius_m),
                            target_height_m=float(target_height_m),
                            min_recommended_clearance_m=float(min_recommended_clearance_m),
                            visibility_context=visibility_context,
                            detection_range_m=float(detection_range_m),
                            vertical_fov_min_deg=float(vertical_fov_min_deg),
                            vertical_fov_max_deg=float(vertical_fov_max_deg),
                            los_clearance_m=float(los_clearance_m),
                            min_reachable_visible_cells=int(min_reachable_visible_cells),
                            challenge_family=challenge_family,
                            nearest_challenge_selection_pool_size=int(nearest_challenge_selection_pool_size),
                            nearest_challenge_selection_score_window=float(nearest_challenge_selection_score_window),
                        )
                    elif visibility_context is not None:
                        targets, ground_zs, offsets = _choose_visible_reachable_targets(
                            rng=rng,
                            starts=starts,
                            volume=volume,
                            count=int(target_count),
                            base_ground_zs=base_ground_zs,
                            min_start_target_xy_m=float(min_start_target_xy_m),
                            min_pairwise_target_xy_m=float(min_pairwise_target_xy_m),
                            min_target_z_span_m=float(min_target_z_span_m),
                            min_pairwise_target_z_delta_m=float(min_pairwise_target_z_delta_m),
                            target_candidate_grid_mode=str(target_candidate_grid_mode),
                            target_candidate_xy_step_m=float(target_candidate_xy_step_m),
                            target_altitude_mode=str(target_altitude_mode),
                            target_ground_mode=str(target_ground_mode),
                            placement_context=placement_context,
                            enforce_target_placement_audit_filter=bool(enforce_target_placement_audit_filter),
                            target_radius_m=float(target_radius_m),
                            target_height_m=float(target_height_m),
                            min_recommended_clearance_m=float(min_recommended_clearance_m),
                            visibility_context=visibility_context,
                            detection_range_m=float(detection_range_m),
                            vertical_fov_min_deg=float(vertical_fov_min_deg),
                            vertical_fov_max_deg=float(vertical_fov_max_deg),
                            los_clearance_m=float(los_clearance_m),
                            min_reachable_visible_cells=int(min_reachable_visible_cells),
                        )
                    else:
                        targets, ground_zs, offsets = _choose_targets(
                            rng=rng,
                            starts=starts,
                            volume=volume,
                            count=int(target_count),
                            base_ground_zs=base_ground_zs,
                            min_start_target_xy_m=float(min_start_target_xy_m),
                            min_pairwise_target_xy_m=float(min_pairwise_target_xy_m),
                            min_target_z_span_m=float(min_target_z_span_m),
                            min_pairwise_target_z_delta_m=float(min_pairwise_target_z_delta_m),
                            target_candidate_grid_mode=str(target_candidate_grid_mode),
                            target_candidate_xy_step_m=float(target_candidate_xy_step_m),
                            target_altitude_mode=str(target_altitude_mode),
                            target_ground_mode=str(target_ground_mode),
                            placement_context=placement_context,
                            enforce_target_placement_audit_filter=bool(enforce_target_placement_audit_filter),
                            target_radius_m=float(target_radius_m),
                            target_height_m=float(target_height_m),
                            min_recommended_clearance_m=float(min_recommended_clearance_m),
                        )
                except RuntimeError as exc:
                    last_error = str(exc)
                    if selection_attempt_count == 1 or selection_attempt_count % 4 == 0:
                        print(
                            f"[plan02-generator] layout retry target_count={int(target_count)} "
                            f"seed={int(seed)} attempt={int(selection_attempt_count)} error={last_error}",
                            file=sys.stderr,
                            flush=True,
                        )
                    continue
                metrics = _layout_metrics(
                    starts=starts,
                    targets=targets,
                    ground_zs=ground_zs,
                    offsets=offsets,
                    volume=volume,
                    min_start_target_xy_m=float(min_start_target_xy_m),
                    min_pairwise_target_xy_m=float(min_pairwise_target_xy_m),
                    min_target_z_span_m=float(min_target_z_span_m),
                    min_pairwise_target_z_delta_m=float(min_pairwise_target_z_delta_m),
                    allow_repeated_target_altitudes=bool(allow_repeated_target_altitudes),
                    target_ground_mode=str(target_ground_mode),
                )
                if selection_metadata:
                    metrics.update(selection_metadata)
                metric_gates = {
                    "target_count_match": len(targets) == int(target_count),
                    "inside_formal_volume": bool(metrics["inside_formal_volume"]),
                    "height_diversity_pass": bool(metrics["height_diversity_pass"]),
                    "start_target_distance_pass": bool(metrics["start_target_distance_pass"]),
                    "pairwise_target_distance_pass": bool(metrics["pairwise_target_distance_pass"]),
                    "sector_diversity_pass": bool(metrics["sector_diversity_pass"]),
                    "challenge_family_gate_pass": bool(metrics.get("challenge_family_gate_pass", True)),
                }
                failed_metric_gates = [name for name, passed in metric_gates.items() if not passed]
                if not failed_metric_gates:
                    last_error = None
                    layout_gate_passed = True
                    break
                last_error = f"layout gates failed: {','.join(failed_metric_gates)}"
            if not targets or not metrics or not layout_gate_passed:
                print(
                    f"[plan02-generator] layout failed target_count={int(target_count)} seed={int(seed)} "
                    f"attempts={int(selection_attempt_count)} last_error={last_error}",
                    file=sys.stderr,
                    flush=True,
                )
                raise RuntimeError(
                    f"Could not generate target-density layout T{int(target_count):02d}_seed{int(seed)}: {last_error}"
                )
            layout_id = f"T{int(target_count):02d}_seed{int(seed)}"
            layout_dir = output_dir / layout_id
            change_id = f"s4_s5_e10_city_target_density_{layout_id}_20260701"
            public_path = layout_dir / f"target_density_{layout_id}_public_manifest.json"
            hidden_path = layout_dir / f"target_density_{layout_id}_hidden_manifest.json"
            audit_path = layout_dir / f"target_density_{layout_id}_audit_scene_manifest.json"
            public_payload = _public_manifest(
                base_public=base_public,
                target_count=int(target_count),
                seed=int(seed),
                change_id=change_id,
            )
            public_payload["target_placement_context_source"] = placement_context_source
            public_payload["historical_local_ground_cache"] = historical_local_ground_cache_binding
            hidden_payload = _hidden_manifest(
                base_hidden=base_hidden,
                public_payload=public_payload,
                public_path=public_path,
                targets=targets,
                ground_zs=ground_zs,
                offsets=offsets,
                seed=int(seed),
                change_id=change_id,
            )
            hidden_payload["target_placement_context_source"] = placement_context_source
            hidden_payload["historical_local_ground_cache"] = historical_local_ground_cache_binding
            audit_payload = _audit_scene_manifest(
                base_scene=base_scene,
                targets=targets,
                ground_zs=ground_zs,
                offsets=offsets,
                target_count=int(target_count),
                seed=int(seed),
                public_path=public_path,
                hidden_path=hidden_path,
                change_id=change_id,
            )
            audit_payload["target_placement_context_source"] = placement_context_source
            audit_payload["historical_local_ground_cache"] = historical_local_ground_cache_binding
            _write_json(public_path, public_payload)
            _write_json(hidden_path, hidden_payload)
            _write_json(audit_path, audit_payload)
            checks = {
                "target_count_match": len(targets) == int(target_count),
                "public_manifest_has_no_targets": "targets" not in public_payload,
                "public_manifest_has_no_source_scene_manifest_path": "source_scene_manifest_path" not in public_payload,
                "hidden_manifest_evaluator_only": not bool(hidden_payload.get("policy_may_load_this_file"))
                and not bool(hidden_payload.get("planner_may_load_this_file")),
                "audit_scene_for_policy_forbidden": not bool(audit_payload.get("policy_may_load_this_file"))
                and not bool(audit_payload.get("planner_may_load_this_file")),
                "inside_formal_volume": bool(metrics["inside_formal_volume"]),
                "height_diversity_pass": bool(metrics["height_diversity_pass"]),
                "start_target_distance_pass": bool(metrics["start_target_distance_pass"]),
                "pairwise_target_distance_pass": bool(metrics["pairwise_target_distance_pass"]),
                "sector_diversity_pass": bool(metrics["sector_diversity_pass"]),
                "challenge_family_gate_pass": bool(metrics.get("challenge_family_gate_pass", True)),
            }
            failed = [name for name, passed in checks.items() if not passed]
            if failed:
                hard_failures.append(f"{layout_id}:{','.join(failed)}")
            manifest_rows.append(
                {
                    "layout_id": layout_id,
                    "target_count": int(target_count),
                    "seed": int(seed),
                    "public_manifest": _rel(public_path),
                    "hidden_manifest": _rel(hidden_path),
                    "audit_scene_manifest": _rel(audit_path),
                    "public_manifest_file_sha256": _file_sha256(public_path),
                    "hidden_manifest_file_sha256": _file_sha256(hidden_path),
                    "audit_scene_manifest_file_sha256": _file_sha256(audit_path),
                    "checks": checks,
                    "metrics": metrics,
                    "selection_attempt_count": int(selection_attempt_count),
                    "downstream_audits_required": [
                        "USD target-obstacle overlap audit",
                        "USD visual straight-line blockage audit",
                        "public coverage visibility audit",
                        "live cf2x ContactSensor/OOB smoke",
                    ],
                }
            )
            print(
                f"[plan02-generator] layout complete target_count={int(target_count)} seed={int(seed)} "
                f"attempts={int(selection_attempt_count)}",
                file=sys.stderr,
                flush=True,
            )
    counts = {str(count): sum(1 for row in manifest_rows if int(row["target_count"]) == int(count)) for count in target_counts}
    family_component_totals: dict[str, int] = {}
    family_missing_components: set[str] = set()
    f1_f6_versions: set[str] = set()
    formal_flags: set[bool] = set()
    for row in manifest_rows:
        metrics = row.get("metrics") or {}
        for name, value in (metrics.get("challenge_family_component_counts") or {}).items():
            family_component_totals[str(name)] = family_component_totals.get(str(name), 0) + int(value or 0)
        for name in metrics.get("missing_family_components") or []:
            family_missing_components.add(str(name))
        if metrics.get("f1_f6_composite_version") is not None:
            f1_f6_versions.add(str(metrics.get("f1_f6_composite_version")))
        if metrics.get("formal_f1_f6_composite") is not None:
            formal_flags.add(bool(metrics.get("formal_f1_f6_composite")))
    f1_f6_composite_version = None
    if f1_f6_versions:
        f1_f6_composite_version = (
            sorted(f1_f6_versions)[0] if len(f1_f6_versions) == 1 else sorted(f1_f6_versions)
        )
    formal_f1_f6_composite = bool(formal_flags and all(formal_flags))
    report = {
        "schema": "md_qd_swarm_s4_s5_e10_city_target_density_manifolds_v1",
        "change_id": "s4_s5_e10_city_target_density_manifolds_20260701",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass_static_generation" if not hard_failures else "fail",
        "hard_failures": hard_failures,
        "target_counts": [int(value) for value in target_counts],
        "seeds": [int(value) for value in seeds],
        "layout_count_by_target_count": counts,
        "layout_count": len(manifest_rows),
        "base_public_manifest": str(base_public_path),
        "base_hidden_manifest": str(base_hidden_path),
        "base_scene_manifest": str(base_scene_path),
        "base_public_manifest_sha256": _file_sha256(base_public_path),
        "base_hidden_manifest_sha256": _file_sha256(base_hidden_path),
        "base_scene_manifest_sha256": _file_sha256(base_scene_path),
        "constraints": {
            "agent_count": 8,
            "min_start_target_xy_m": float(min_start_target_xy_m),
            "min_pairwise_target_xy_m": float(min_pairwise_target_xy_m),
            "min_target_z_span_m": float(min_target_z_span_m),
            "min_pairwise_target_z_delta_m": float(min_pairwise_target_z_delta_m),
            "formal_scoring_volume_m": volume,
            "require_target_visibility_reachability": bool(require_target_visibility_reachability),
            "xy_step_m": float(xy_step_m),
            "z_values_m": [float(value) for value in z_values_m],
            "obstacle_clearance_m": float(obstacle_clearance_m),
            "path_clearance_m": float(path_clearance_m),
            "detection_range_m": float(detection_range_m),
            "vertical_fov_min_deg": float(vertical_fov_min_deg),
            "vertical_fov_max_deg": float(vertical_fov_max_deg),
            "los_clearance_m": float(los_clearance_m),
            "route_graph_max_edge_dist_m": float(route_graph_max_edge_dist_m),
            "route_graph_max_edge_z_delta_m": float(route_graph_max_edge_z_delta_m),
            "route_nearest_start_limit": int(route_nearest_start_limit),
            "min_reachable_visible_cells": int(min_reachable_visible_cells),
            "target_candidate_grid_mode": str(target_candidate_grid_mode),
            "target_candidate_xy_step_m": float(target_candidate_xy_step_m),
            "max_selection_attempts": int(max_selection_attempts),
            "nearest_challenge_selection_pool_size": int(nearest_challenge_selection_pool_size),
            "nearest_challenge_selection_score_window": float(nearest_challenge_selection_score_window),
            "target_altitude_mode": str(target_altitude_mode),
            "target_distribution_mode": str(target_distribution_mode),
            "challenge_family": str(challenge_family),
            "challenge_family_implementation_status": CHALLENGE_FAMILY_IMPLEMENTATION_STATUS.get(
                str(challenge_family), "unknown"
            ),
            "f1_f6_composite_version": f1_f6_composite_version,
            "selected_composite_profile": (
                str(ACTIVE_SELECTED_COMPOSITE_PROFILE) if str(challenge_family) == "f1_f6_composite" else None
            ),
            "formal_f1_f6_composite": bool(formal_f1_f6_composite),
            "candidate_family_components": list(COMPOSITE_V2_IMPLEMENTED_COMPONENTS)
            if str(challenge_family) == "f1_f6_composite"
            else _challenge_family_requirements(str(challenge_family)),
            "selected_family_components": list(COMPOSITE_SELECTED_COMPONENTS)
            if str(challenge_family) == "f1_f6_composite"
            else _challenge_family_requirements(str(challenge_family)),
            "diagnostic_family_components": list(COMPOSITE_DIAGNOSTIC_COMPONENTS)
            if str(challenge_family) == "f1_f6_composite"
            else [],
            "selected_composite_profile_metadata": (
                _selected_composite_profile_metadata() if str(challenge_family) == "f1_f6_composite" else None
            ),
            "diagnostic_family_proposals": _diagnostic_family_proposal_metadata(),
            "challenge_family_component_totals": family_component_totals,
            "missing_family_components": sorted(family_missing_components),
            "geometry_source": str(geometry_source),
            "opening_aware_geometry_dir": str(_resolve_path(opening_aware_geometry_dir))
            if str(opening_aware_geometry_dir).strip()
            else "",
            "opening_aware_route_graph_costs_sha256": (visibility_context or {}).get(
                "opening_aware_route_graph_costs_sha256"
            ),
            "opening_aware_los_boxes_sha256": (visibility_context or {}).get("opening_aware_los_boxes_sha256"),
            "opening_aware_geometry_contract_sha256": (visibility_context or {}).get(
                "opening_aware_geometry_contract_sha256"
            ),
            "allow_repeated_target_altitudes": bool(allow_repeated_target_altitudes),
            "target_ground_mode": str(target_ground_mode),
            "historical_local_ground_cache": historical_local_ground_cache_binding,
            "enforce_target_placement_audit_filter": bool(enforce_target_placement_audit_filter),
            "target_placement_context_source": placement_context_source,
            "historical_local_ground_cache": historical_local_ground_cache_binding,
            "target_radius_m": float(target_radius_m),
            "target_height_m": float(target_height_m),
            "min_recommended_clearance_m": float(min_recommended_clearance_m),
        },
        "visibility_context_summary": {
            "public_frontier_cell_count": int((visibility_context or {}).get("public_frontier_cell_count") or 0),
            "reachable_public_cell_count": int((visibility_context or {}).get("reachable_public_cell_count") or 0),
            "visual_obstacle_source_used": bool(visibility_context is not None),
            "target_placement_context_used": bool(placement_context is not None),
            "target_placement_context_source": placement_context_source,
            "target_placement_ground_box_count": (
                len(placement_context["ground_boxes"]) if placement_context is not None else None
            ),
            "target_placement_obstacle_box_count": (
                len(placement_context["obstacle_boxes"]) if placement_context is not None else None
            ),
            "target_placement_visual_obstacle_box_count": (
                len(placement_context["visual_obstacle_boxes"]) if placement_context is not None else None
            ),
            "geometry_source": (visibility_context or {}).get("geometry_source"),
            "route_geometry_source": (visibility_context or {}).get("route_geometry_source"),
            "los_geometry_source": (visibility_context or {}).get("los_geometry_source"),
            "route_soft_cost_box_count": len((visibility_context or {}).get("route_soft_cost_boxes") or []),
            "opening_aware_geometry_dir": (visibility_context or {}).get("opening_aware_geometry_dir"),
            "opening_aware_route_graph_costs_sha256": (visibility_context or {}).get(
                "opening_aware_route_graph_costs_sha256"
            ),
            "opening_aware_los_boxes_sha256": (visibility_context or {}).get("opening_aware_los_boxes_sha256"),
            "opening_aware_geometry_contract_sha256": (visibility_context or {}).get(
                "opening_aware_geometry_contract_sha256"
            ),
        },
        "public_leakage_contract": {
            "public_manifest_contains_targets": False,
            "hidden_manifest_policy_may_load": False,
            "audit_scene_manifest_policy_may_load": False,
            "manifest_index_policy_may_load": False,
            "manifest_index_contains_hidden_target_coordinates": False,
        },
        "manifest_index_role": "evaluator_audit_index_no_target_xyz",
        "policy_may_load_this_index": False,
        "manifests": manifest_rows,
        "claim_boundary": [
            "This generator only creates leakage-separated target-density manifests.",
            "Static generation pass is not a USD obstacle-overlap, line-of-sight, or live-arrival proof.",
            "Policy/planner code may load only public manifests; hidden/audit manifests and this index are evaluator/audit only.",
        ],
    }
    _write_json(output_dir / "manifest_index.json", report)
    _write_json(output_dir / "gate_decision.json", report)
    return report


def _parse_int_list(value: str) -> list[int]:
    out: list[int] = []
    for item in str(value).split(","):
        item = item.strip()
        if item:
            out.append(int(item))
    return out


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-public", default=str(DEFAULT_BASE_PUBLIC))
    parser.add_argument("--base-hidden", default=str(DEFAULT_BASE_HIDDEN))
    parser.add_argument("--base-scene", default=str(DEFAULT_BASE_SCENE))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--target-counts", default="4,8,16")
    parser.add_argument("--seeds", default="2026070100,2026070101,2026070102,2026070103,2026070104,2026070105,2026070106,2026070107,2026070108,2026070109")
    parser.add_argument("--min-start-target-xy-m", type=float, default=20.0)
    parser.add_argument("--min-pairwise-target-xy-m", type=float, default=9.0)
    parser.add_argument("--min-target-z-span-m", type=float, default=5.0)
    parser.add_argument("--min-pairwise-target-z-delta-m", type=float, default=0.45)
    parser.add_argument(
        "--skip-target-visibility-reachability-filter",
        action="store_true",
        help="Disable USD-aware public-frontier visibility/reachability filtering. Diagnostic only.",
    )
    parser.add_argument(
        "--no-simulation-app",
        action="store_true",
        help="Do not create a SimulationApp; use when launched under an IsaacLab Python environment for static generation.",
    )
    parser.add_argument("--xy-step-m", type=float, default=10.0)
    parser.add_argument("--z-values-m", nargs="*", type=float, default=[9.0, 11.0, 13.0, 15.0])
    parser.add_argument("--obstacle-clearance-m", type=float, default=0.5)
    parser.add_argument("--path-clearance-m", type=float, default=0.5)
    parser.add_argument("--detection-range-m", type=float, default=8.0)
    parser.add_argument("--vertical-fov-min-deg", type=float, default=-35.0)
    parser.add_argument("--vertical-fov-max-deg", type=float, default=35.0)
    parser.add_argument("--los-clearance-m", type=float, default=0.20)
    parser.add_argument("--route-graph-max-edge-dist-m", type=float, default=15.0)
    parser.add_argument("--route-graph-max-edge-z-delta-m", type=float, default=4.5)
    parser.add_argument("--route-nearest-start-limit", type=int, default=12)
    parser.add_argument("--min-reachable-visible-cells", type=int, default=1)
    parser.add_argument(
        "--target-candidate-grid-mode",
        choices=["legacy", "dense"],
        default="legacy",
        help="XY candidate grid for hidden targets. Use dense only for high target-count stress tests.",
    )
    parser.add_argument("--target-candidate-xy-step-m", type=float, default=4.0)
    parser.add_argument("--max-selection-attempts", type=int, default=96)
    parser.add_argument("--nearest-challenge-selection-pool-size", type=int, default=NEAREST_CHALLENGE_SELECTION_POOL_SIZE)
    parser.add_argument(
        "--nearest-challenge-selection-score-window",
        type=float,
        default=NEAREST_CHALLENGE_SELECTION_SCORE_WINDOW,
    )
    parser.add_argument(
        "--target-altitude-mode",
        choices=["unique", "density_bins"],
        default="unique",
        help="unique preserves legacy per-target z uniqueness; density_bins allows repeated altitude bands for T32+.",
    )
    parser.add_argument(
        "--target-distribution-mode",
        choices=["standard", "nearest_challenge"],
        default="standard",
        help=(
            "standard samples legal target-density layouts; nearest_challenge selects legal targets with sparse/late "
            "public-frontier visibility to stress greedy nearest-frontier baselines."
        ),
    )
    parser.add_argument(
        "--challenge-family",
        choices=CHALLENGE_FAMILY_CHOICES,
        default="mix",
        help=(
            "Challenge-family label for T32+ target generation. mix preserves existing behavior. "
            "f1_f6_composite emits a versioned selected-family composite. Use "
            "--selected-composite-profile to choose which components are hard-selected."
        ),
    )
    parser.add_argument(
        "--selected-composite-profile",
        choices=SELECTED_COMPOSITE_PROFILE_CHOICES,
        default=DEFAULT_SELECTED_COMPOSITE_PROFILE,
        help=(
            "Versioned selected-family composite profile used only when --challenge-family=f1_f6_composite. "
            "Default preserves the current v2b selected F1/F3/F6 behavior. "
            "Legacy v3 profiles are calibration aliases.  Current v4 hypotheses separate static selection "
            "axes from runtime interventions and proposal-only axes."
        ),
    )
    parser.add_argument(
        "--geometry-source",
        choices=["legacy_visual", "opening_aware"],
        default="legacy_visual",
        help=(
            "Geometry source used while selecting visibility/reachability-constrained targets. "
            "opening_aware separates public-route hard/soft costs from LOS hard blockers."
        ),
    )
    parser.add_argument(
        "--opening-aware-geometry-dir",
        default="",
        help="Directory containing opening_aware_route_graph_costs.json, opening_aware_los_boxes.json, and gate_decision.json.",
    )
    parser.add_argument(
        "--allow-repeated-target-altitudes",
        action="store_true",
        help="Evaluate height diversity over unique altitude bands instead of requiring every target z to be unique.",
    )
    parser.add_argument(
        "--target-ground-mode",
        choices=["global_median", "local_drivable_surface"],
        default="global_median",
        help=(
            "global_median preserves legacy target z placement; local_drivable_surface places dense targets "
            "relative to the local Rivermark drivable/top-surface height."
        ),
    )
    parser.add_argument(
        "--historical-local-ground-cache",
        default="",
        help=(
            "Immutable project-local City ground-support cache. Required, together with its raw SHA-256, "
            "only when local_drivable_surface placement has no direct USD ground boxes."
        ),
    )
    parser.add_argument(
        "--historical-local-ground-cache-sha256",
        default="",
        help="Expected raw-byte SHA-256 for --historical-local-ground-cache; prevents stale cache substitution.",
    )
    parser.add_argument(
        "--enforce-target-placement-audit-filter",
        action="store_true",
        help="Reject candidate targets that would fail the USD obstacle/visual-overlap placement audit.",
    )
    parser.add_argument("--target-radius-m", type=float, default=0.40)
    parser.add_argument("--target-height-m", type=float, default=1.60)
    parser.add_argument("--min-recommended-clearance-m", type=float, default=0.25)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    _apply_selected_composite_profile(str(args.selected_composite_profile))
    print("[plan02-generator] main entered", file=sys.stderr, flush=True)
    app = None
    if not bool(args.skip_target_visibility_reachability_filter) and not bool(args.no_simulation_app):
        from isaacsim import SimulationApp

        print("[plan02-generator] starting SimulationApp", file=sys.stderr, flush=True)
        app = SimulationApp({"headless": True})
        print("[plan02-generator] SimulationApp ready", file=sys.stderr, flush=True)
    try:
        print("[plan02-generator] calling generate", file=sys.stderr, flush=True)
        try:
            report = generate(
                base_public_path=Path(args.base_public),
                base_hidden_path=Path(args.base_hidden),
                base_scene_path=Path(args.base_scene),
                output_dir=Path(args.output_dir),
                target_counts=_parse_int_list(args.target_counts),
                seeds=_parse_int_list(args.seeds),
                min_start_target_xy_m=float(args.min_start_target_xy_m),
                min_pairwise_target_xy_m=float(args.min_pairwise_target_xy_m),
                min_target_z_span_m=float(args.min_target_z_span_m),
                min_pairwise_target_z_delta_m=float(args.min_pairwise_target_z_delta_m),
                require_target_visibility_reachability=not bool(args.skip_target_visibility_reachability_filter),
                xy_step_m=float(args.xy_step_m),
                z_values_m=[float(value) for value in args.z_values_m],
                obstacle_clearance_m=float(args.obstacle_clearance_m),
                path_clearance_m=float(args.path_clearance_m),
                detection_range_m=float(args.detection_range_m),
                vertical_fov_min_deg=float(args.vertical_fov_min_deg),
                vertical_fov_max_deg=float(args.vertical_fov_max_deg),
                los_clearance_m=float(args.los_clearance_m),
                route_graph_max_edge_dist_m=float(args.route_graph_max_edge_dist_m),
                route_graph_max_edge_z_delta_m=float(args.route_graph_max_edge_z_delta_m),
                route_nearest_start_limit=int(args.route_nearest_start_limit),
                min_reachable_visible_cells=int(args.min_reachable_visible_cells),
                target_candidate_grid_mode=str(args.target_candidate_grid_mode),
                target_candidate_xy_step_m=float(args.target_candidate_xy_step_m),
                max_selection_attempts=int(args.max_selection_attempts),
                nearest_challenge_selection_pool_size=int(args.nearest_challenge_selection_pool_size),
                nearest_challenge_selection_score_window=float(args.nearest_challenge_selection_score_window),
                target_altitude_mode=str(args.target_altitude_mode),
                target_distribution_mode=str(args.target_distribution_mode),
                challenge_family=str(args.challenge_family),
                geometry_source=str(args.geometry_source),
                opening_aware_geometry_dir=str(args.opening_aware_geometry_dir),
                allow_repeated_target_altitudes=bool(args.allow_repeated_target_altitudes),
                target_ground_mode=str(args.target_ground_mode),
                historical_local_ground_cache=str(args.historical_local_ground_cache),
                historical_local_ground_cache_sha256=str(args.historical_local_ground_cache_sha256),
                enforce_target_placement_audit_filter=bool(args.enforce_target_placement_audit_filter),
                target_radius_m=float(args.target_radius_m),
                target_height_m=float(args.target_height_m),
                min_recommended_clearance_m=float(args.min_recommended_clearance_m),
            )
        except BaseException:
            print("[plan02-generator] generate failed", file=sys.stderr, flush=True)
            traceback.print_exc(file=sys.stderr)
            raise
        print("[plan02-generator] generate returned", file=sys.stderr, flush=True)
        print(
            json.dumps(
                {
                    "gate_status": report["gate_status"],
                    "challenge_family": report["constraints"].get("challenge_family"),
                    "challenge_family_implementation_status": report["constraints"].get(
                        "challenge_family_implementation_status"
                    ),
                    "f1_f6_composite_version": report["constraints"].get("f1_f6_composite_version"),
                    "selected_composite_profile": report["constraints"].get("selected_composite_profile"),
                    "formal_f1_f6_composite": report["constraints"].get("formal_f1_f6_composite"),
                    "geometry_source": report["constraints"].get("geometry_source"),
                    "route_geometry_source": report["visibility_context_summary"].get("route_geometry_source"),
                    "los_geometry_source": report["visibility_context_summary"].get("los_geometry_source"),
                    "layout_count_by_target_count": report["layout_count_by_target_count"],
                    "hard_failures": report["hard_failures"],
                    "visibility_context_summary": report.get("visibility_context_summary"),
                },
                indent=2,
                sort_keys=True,
            )
        )
        manifest_path = Path(args.output_dir) / "manifest_index.json"
        if not manifest_path.exists():
            raise RuntimeError(f"Generation finished without manifest_index.json: {manifest_path}")
    finally:
        if app is not None:
            try:
                print("[plan02-generator] closing SimulationApp", file=sys.stderr, flush=True)
                app.close(skip_cleanup=True)
            except TypeError:
                app.close()


if __name__ == "__main__":
    main()
