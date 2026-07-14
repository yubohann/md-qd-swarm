"""Smoke the public-geometry F2 diagnostic wiring without creating evidence rows.

The audit may read an evaluator-only historical hidden manifest solely to probe
the generator's offline diagnostic functions.  It never exports coordinates and
does not alter or reinterpret the historical result as fresh-seed evidence.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import generate_s4_s5_city_target_density_manifolds as generator  # noqa: E402


DEFAULT_MANIFEST_INDEX = ROOT / (
    "paper_notes/s4_s5_e10_target_density_T32_selected_f1_f3_f6_qd_core_"
    "v3_profile_static_sanity_20260711b_qd_core_openingaware_route_los/manifest_index.json"
)
DEFAULT_OUTPUT = ROOT / "T32_SPLIT_PLANS_2026-07-07/F2_OPENING_DIAGNOSTIC_SOURCE_AUDIT.json"


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _resolve(path_text: str | Path) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-index", default=str(DEFAULT_MANIFEST_INDEX))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    index_path = _resolve(args.manifest_index)
    index = _read_json(index_path)
    constraints = index.get("constraints") or {}
    manifests = index.get("manifests") or []
    if not manifests:
        raise ValueError("Manifest index contains no layouts")
    public_path = _resolve(str(index["base_public_manifest"]))
    hidden_path = _resolve(str(manifests[0]["hidden_manifest"]))
    public = _read_json(public_path)
    hidden = _read_json(hidden_path)
    if bool(hidden.get("policy_may_load_this_file", True)):
        raise ValueError("Expected evaluator-only hidden manifest")

    starts = [
        generator._point3(item, name="drone_starts")
        for item in public.get("drone_starts") or []
    ]
    context = generator._build_visibility_context(
        public_manifest=public,
        starts=starts,
        volume=[float(value) for value in public.get("formal_scoring_volume_m") or []],
        xy_step_m=float(constraints["xy_step_m"]),
        z_values_m=[float(value) for value in constraints["z_values_m"]],
        obstacle_clearance_m=float(constraints["obstacle_clearance_m"]),
        path_clearance_m=float(constraints["path_clearance_m"]),
        route_graph_max_edge_dist_m=float(constraints["route_graph_max_edge_dist_m"]),
        route_graph_max_edge_z_delta_m=float(constraints["route_graph_max_edge_z_delta_m"]),
        route_nearest_start_limit=int(constraints["route_nearest_start_limit"]),
        geometry_source=str(constraints["geometry_source"]),
        opening_aware_geometry_dir=str(constraints["opening_aware_geometry_dir"]),
    )
    context["enable_family_diagnostic_scores"] = True

    rows: list[dict[str, Any]] = []
    for raw_target in hidden.get("targets") or []:
        stats = generator._target_visibility_stats(
            target=tuple(float(value) for value in raw_target),
            visibility_context=context,
            detection_range_m=float(constraints["detection_range_m"]),
            vertical_fov_min_deg=float(constraints["vertical_fov_min_deg"]),
            vertical_fov_max_deg=float(constraints["vertical_fov_max_deg"]),
            los_clearance_m=float(constraints["los_clearance_m"]),
        )
        distance = stats.get("nearest_opening_distance_m")
        opening_class = str(stats.get("nearest_opening_geometry_class") or "")
        score = 0.0
        if distance is not None:
            score = max(0.0, 1.0 - float(distance) / 18.0)
            if opening_class == "door_or_storefront_entry":
                score = min(1.0, score + 0.20)
        rows.append(
            {
                "opening_distance_m": None if distance is None else float(distance),
                "opening_class": opening_class,
                "f2_score": float(score),
                "route_chain_cell_count": int(stats.get("best_route_chain_cell_count") or 0),
            }
        )

    nonnull = [row for row in rows if row["opening_distance_m"] is not None]
    f2_tag_count = sum(float(row["f2_score"]) >= 0.35 for row in rows)
    nonzero_chain_count = sum(int(row["route_chain_cell_count"]) > 0 for row in rows)
    source_ready = bool(
        rows
        and len(nonnull) == len(rows)
        and f2_tag_count > 0
        and nonzero_chain_count == len(rows)
    )
    report = {
        "schema": "md_qd_swarm_t32_f2_opening_diagnostic_source_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "passed": source_ready,
        "error_count": 0 if source_ready else 1,
        "diagnostic_source_ready": source_ready,
        "validated_opening_contribution_ready": False,
        "historical_layout_role": "wiring_smoke_only_not_fresh_support",
        "target_probe_count": len(rows),
        "nonnull_opening_count": len(nonnull),
        "f2_tag_threshold_count": int(f2_tag_count),
        "nonzero_route_chain_count": int(nonzero_chain_count),
        "opening_distance_min_m": min(float(row["opening_distance_m"]) for row in nonnull),
        "opening_distance_max_m": max(float(row["opening_distance_m"]) for row in nonnull),
        "public_soft_opening_box_count": len(context.get("route_soft_cost_boxes") or []),
        "provenance": {
            "manifest_index": str(index_path),
            "manifest_index_sha256": _sha256(index_path),
            "public_manifest": str(public_path),
            "public_manifest_sha256": _sha256(public_path),
            "evaluator_hidden_probe_manifest": str(hidden_path),
            "evaluator_hidden_probe_manifest_sha256": _sha256(hidden_path),
            "target_coordinates_exported": False,
        },
        "claim_boundary": [
            "This proves the public opening/route diagnostic source is wired and non-degenerate.",
            "It does not change the historical 20260711b F2=0 artifact.",
            "It is not fresh-seed support, a paired opening-aware ablation, or a realism claim.",
            "Hidden target coordinates are used only inside this evaluator audit and are never written to output.",
        ],
    }
    output = _resolve(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "passed": source_ready,
                "target_probe_count": len(rows),
                "f2_tag_threshold_count": int(f2_tag_count),
            },
            indent=2,
        )
    )
    return 0 if source_ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
