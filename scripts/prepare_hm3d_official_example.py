"""Prepare a conservative 3D flight-space artifact from an official HM3D example."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.adapters.hm3d_runtime import (
    OFFICIAL_EXAMPLE_TIER,
    audit_asset_scope,
    build_enclosed_esdf,
    file_sha256,
    geometry_audit,
    lock_asset,
    select_spread_points,
)
from aerocity_method.contracts.io import write_json_atomic


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build engineering-only HM3D example provenance and 3D ESDF"
    )
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--glb", type=Path, required=True)
    parser.add_argument("--usd", type=Path)
    parser.add_argument("--semantic-glb", type=Path)
    parser.add_argument("--resolution-m", type=float, default=0.20)
    parser.add_argument("--vehicle-clearance-m", type=float, default=0.18)
    parser.add_argument("--waypoint-clearance-m", type=float, default=0.30)
    parser.add_argument("--waypoint-count", type=int, default=18)
    parser.add_argument("--seed", type=int, default=337)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = [
        lock_asset(
            args.glb,
            scene_id=args.scene_id,
            split="example",
            asset_tier=OFFICIAL_EXAMPLE_TIER,
            asset_kind="render_glb",
        )
    ]
    for path, kind in ((args.usd, "isaac_usd"), (args.semantic_glb, "semantic_glb")):
        if path is not None:
            records.append(
                lock_asset(
                    path,
                    scene_id=args.scene_id,
                    split="example",
                    asset_tier=OFFICIAL_EXAMPLE_TIER,
                    asset_kind=kind,
                )
            )
    mesh, geometry = geometry_audit(args.glb)
    arrays, flight_space = build_enclosed_esdf(
        mesh,
        resolution_m=args.resolution_m,
        vehicle_clearance_m=args.vehicle_clearance_m,
    )

    import numpy as np

    npz_path = args.output_dir / "flight_space_3d.npz"
    np.savez_compressed(npz_path, **arrays)
    waypoints = select_spread_points(
        arrays,
        count=args.waypoint_count,
        minimum_clearance_m=args.waypoint_clearance_m,
        seed=args.seed,
    )
    waypoint_path = args.output_dir / "public_waypoints.json"
    waypoint_payload = {
        "schema_version": "hm3d-public-waypoints-v1",
        "scene_id": args.scene_id,
        "source": "vehicle-clear 3D ESDF; no evaluator truth",
        "private_target_information_used": False,
        "waypoints_w_m": waypoints.tolist(),
    }
    write_json_atomic(waypoint_path, waypoint_payload)
    report = {
        "schema_version": "hm3d-official-example-preparation-v1",
        "scene_id": args.scene_id,
        "asset_scope": audit_asset_scope(records),
        "assets": [row.to_dict() for row in records],
        "geometry": geometry,
        "flight_space": {
            **flight_space,
            "npz_path": str(npz_path.resolve()),
            "npz_sha256": file_sha256(npz_path),
        },
        "public_waypoints": {
            "path": str(waypoint_path.resolve()),
            "sha256": file_sha256(waypoint_path),
            "count": len(waypoints),
        },
        "formal_experiment_start_authorized": False,
        "formal_results_authorized": False,
    }
    report_path = args.output_dir / "preparation_report.json"
    write_json_atomic(report_path, report)
    print(json.dumps({"status": report["asset_scope"]["status"], "report": str(report_path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
