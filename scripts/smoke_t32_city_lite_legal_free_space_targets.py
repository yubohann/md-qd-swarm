"""CPU-only acceptance smoke for City-Lite legal-free-space hidden targets.

It composes the final USD with OpenUSD only.  It never imports AppLauncher,
starts Kit, Isaac, or a simulation process.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import build_t32_city_lite_runtime_admission as admission
import derive_t32_rivermark_city_lite as city_lite
import t32_city_lite_legal_free_space_targets as targets


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ValueError(f"refusing to overwrite smoke result: {path}")
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _checks(rows: list[dict], audit: dict) -> dict[str, bool]:
    required_audit = (
        "all_targets_clear_of_inflated_obstacles", "all_targets_have_approach_witness",
        "all_targets_have_visibility_witness", "minimum_3d_separation_passed",
        "stratified_quota_passed", "planned_default_tube_noncollapse_passed",
        "planned_default_tube_direct_detection_exclusion_passed",
        "all_targets_have_nondefault_public_sensor_visibility_witness",
        "geometry_audit_source_bound",
    )
    return {
        "target_count_32": len(rows) == 32,
        "opaque_ids_unique": len({str(row.get("target_id")) for row in rows}) == 32,
        "target_row_schema_strict": all(set(row) == {"target_id", "xyz_m"} and len(row["xyz_m"]) == 3 for row in rows),
        "all_geometry_audits_pass": all(audit.get(key) is True for key in required_audit),
        "planned_default_direct_detection_is_excluded": audit.get("planned_default_tube_used_for_sampling") is True
        and audit.get("planned_default_tube_direct_detection_count") == 0,
        "alternate_public_sensor_witness_is_retained": audit.get(
            "all_targets_have_nondefault_public_sensor_visibility_witness"
        ) is True
        and min(audit.get("nondefault_public_sensor_visibility_witness_count_by_target") or [0]) > 0,
        "target_discovery_is_explicit_geometry_proxy_not_raw_lidar_classifier": audit.get(
            "target_detection_model"
        ) == "evaluator_range_vertical_fov_line_of_sight_proxy_v1" and audit.get(
            "target_detection_model_is_raw_lidar_semantic_classifier"
        ) is False,
        "target_visibility_predicate_source_is_bound": isinstance(
            audit.get("target_visibility_predicate_source"), dict
        ) and bool(dict(audit.get("target_visibility_predicate_source") or {}).get("sha256")),
        "no_simulation_app_started": dict(audit.get("geometry_source") or {}).get("no_app_usd_bootstrap", {}).get("simulation_app_started") is False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-contract", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=619203847)
    args = parser.parse_args()
    scene = city_lite.validate_contract(args.scene_contract.resolve())
    geometry = admission._mission_geometry(scene)
    final_usd = Path(str(dict(dict(scene.get("outputs") or {}).get("final_combined_usd") or {}).get("path") or "")).resolve()
    g0, g0_audit = targets.generate(seed=args.seed, final_usd=final_usd, geometry=geometry, profile="G0")
    g0_repeat, g0_repeat_audit = targets.generate(seed=args.seed, final_usd=final_usd, geometry=geometry, profile="G0")
    g0_other, _ = targets.generate(seed=args.seed + 1, final_usd=final_usd, geometry=geometry, profile="G0")
    g1, g1_audit = targets.generate(seed=args.seed, final_usd=final_usd, geometry=geometry, profile="G1")
    public = {"target_ids": [row["target_id"] for row in g0], "target_coordinates_available_to_policy": False}
    checks = {
        **{f"g0_{key}": value for key, value in _checks(g0, g0_audit).items()},
        **{f"g1_{key}": value for key, value in _checks(g1, g1_audit).items()},
        "same_seed_deterministic": g0 == g0_repeat and g0_audit["target_coordinate_order_sha256"] == g0_repeat_audit["target_coordinate_order_sha256"],
        "different_seed_changes_exact_targets": g0 != g0_other,
        "g0_g1_pre_registered_f1_f3_profiles_differ": g0_audit["profile"] != g1_audit["profile"] and g0_audit["fixed_xy_sector_by_height_band_quota"] != g1_audit["fixed_xy_sector_by_height_band_quota"],
        "public_manifest_contains_no_coordinates": "targets" not in public and all("xyz" not in key.lower() for key in public),
    }
    payload = {
        "schema": "md_qd_swarm_t32_city_lite_legal_free_space_target_smoke_v1",
        "scene_id": scene.get("scene_id"),
        "final_usd": g0_audit["geometry_source"]["final_usd"],
        "checks": checks,
        "g0_audit_summary": {key: g0_audit[key] for key in ("profile", "fixed_xy_sector_by_height_band_quota", "minimum_realized_3d_separation_m", "planned_default_tube_min_distance_m", "planned_default_tube_median_distance_m", "planned_default_sensor_tube", "target_coordinate_order_sha256")},
        "g1_audit_summary": {key: g1_audit[key] for key in ("profile", "fixed_xy_sector_by_height_band_quota", "minimum_realized_3d_separation_m", "planned_default_tube_min_distance_m", "planned_default_tube_median_distance_m", "planned_default_sensor_tube", "target_coordinate_order_sha256")},
        "result": "pass" if all(checks.values()) else "fail",
        "claim_boundary": "CPU-only OpenUSD geometry validation; no Isaac/Kit process, runtime admission, C3 label, or performance claim.",
    }
    _write(args.output.resolve(), payload)
    print(json.dumps({"result": payload["result"], "checks": len(checks)}, sort_keys=True))
    return 0 if payload["result"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
