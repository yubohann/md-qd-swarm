"""Materialize public, depth-free HM3D episode-reset candidates.

The artifact is evaluator-side initialization evidence only.  It contains
world-space candidate points selected from the admitted collision-derived
free-space mask, but no mesh, ESDF, occupancy, room, floor, RGB, or depth
data.  P07 performs the final PhysX separation/relay check for every method.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.adapters.hm3d_runtime import build_enclosed_esdf, select_spread_points
from aerocity_method.contracts.io import canonical_sha256
from aerocity_method.runtime.hm3d_cf2x_backend import _load_collision_triangle_mesh


SCHEMA_VERSION = "hm3d-target-free-initial-position-candidates-v1"
CONTINUOUS_RESET_CLEARANCE_M = 0.45
TERMINAL_RESET_CLEARANCE_M = 0.60


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object required: {path}")
    return payload


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite initial-position artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--collision-usd", type=Path, required=True)
    parser.add_argument("--flight-space-audit", type=Path, required=True)
    parser.add_argument("--p03-artifact", type=Path, required=True)
    parser.add_argument("--candidate-count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    collision = args.collision_usd.expanduser().resolve()
    audit_path = args.flight_space_audit.expanduser().resolve()
    p03_path = args.p03_artifact.expanduser().resolve()
    output = args.output.expanduser().resolve()
    for path in (collision, audit_path, p03_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.candidate_count < 12:
        raise ValueError("at least twelve public candidates are required")
    audit = _read_json(audit_path)
    p03 = _read_json(p03_path)
    if audit.get("scene_id") != args.scene_id or p03.get("schema_version") != "hm3d-target-free-flight-space-admission-v1":
        raise ValueError("scene or P03 schema mismatch")
    rows = p03.get("scenes")
    matching = [row for row in rows if isinstance(row, dict) and row.get("scene_id") == args.scene_id]
    if len(matching) != 1 or matching[0].get("split") != args.split:
        raise ValueError("P03 does not contain the requested scene/split")
    scene_row = matching[0]
    if audit.get("flight_space_manifest_hash") != scene_row.get("flight_space_manifest_hash"):
        raise ValueError("initial-position source is not bound to the admitted P03 flight space")
    if audit.get("collision_usd_sha256") != _sha256(collision):
        raise ValueError("collision USD changed after the flight-space audit")
    flight_space = audit.get("flight_space")
    if not isinstance(flight_space, dict):
        raise ValueError("flight-space audit lacks evaluator geometry")
    if flight_space.get("resolution_m") != 0.25 or flight_space.get("vehicle_clearance_m") != 0.3:
        raise ValueError("unexpected initial-position geometry contract")

    mesh = _load_collision_triangle_mesh(collision)
    arrays, rebuilt = build_enclosed_esdf(mesh, resolution_m=0.25, vehicle_clearance_m=0.3)
    if rebuilt.get("flight_space_manifest_hash") != flight_space.get("flight_space_manifest_hash"):
        raise ValueError("rebuilt evaluator geometry differs from P03")
    points = select_spread_points(
        arrays,
        count=args.candidate_count,
        minimum_clearance_m=TERMINAL_RESET_CLEARANCE_M,
        seed=args.seed,
        largest_component_only=True,
    )
    candidates = [[float(value) for value in point] for point in points]
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "TARGET_FREE_INITIAL_POSITION_CANDIDATES_READY",
        "synthetic": False,
        "evidence_class": "evaluator_geometry_only",
        "scene_id": args.scene_id,
        "split": args.split,
        "collision_usd_sha256": _sha256(collision),
        "flight_space_manifest_hash": audit["flight_space_manifest_hash"],
        "p03_artifact_sha256": p03.get("p03_artifact_sha256"),
        "selection": {
            "method": "deterministic_farthest_spread_free_voxel_centres",
            "seed": args.seed,
            "candidate_count": len(candidates),
            "resolution_m": 0.25,
            "vehicle_clearance_m": 0.3,
            "continuous_reset_clearance_m": CONTINUOUS_RESET_CLEARANCE_M,
            "terminal_reset_clearance_m": TERMINAL_RESET_CLEARANCE_M,
            "largest_component_only": True,
        },
        "candidates": candidates,
        "method_visibility": {
            "purpose": "common_episode_reset_candidates_only",
            "method_receives_after_reset": [
                "own_initial_pose",
                "own_sparse_range_receipts",
                "delivered_public_map_deltas",
                "execution_and_safety_receipts",
            ],
            "forbidden": [
                "complete_mesh",
                "private_esdf",
                "truth_occupancy_map",
                "room_or_floor_labels",
                "rgb",
                "depth",
            ],
        },
    }
    payload["artifact_sha256"] = canonical_sha256(payload)
    _write_new(output, payload)
    print(json.dumps({"status": payload["status"], "output": str(output), "artifact_sha256": payload["artifact_sha256"], "candidate_count": len(candidates)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
