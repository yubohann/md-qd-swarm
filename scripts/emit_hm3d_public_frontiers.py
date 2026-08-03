"""Materialize receipt-provenanced HM3D public frontiers for QD calibration.

This utility is intentionally a bridge between a completed real CF2X decision
and the next public candidate-emission decision.  It accepts no mesh, ESDF,
semantic annotation, target, or manually supplied waypoint coordinates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.contracts.io import write_json_atomic  # noqa: E402
from aerocity_method.runtime.hm3d_belief import PublicRangeRayReceipt  # noqa: E402
from aerocity_method.runtime.hm3d_public_frontiers import (  # noqa: E402
    emit_public_sparse_range_frontiers,
    team_belief_from_public_receipts,
)


def _origin(raw: str) -> tuple[float, float, float]:
    parts = tuple(part.strip() for part in raw.split(","))
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("belief origin must be X,Y,Z")
    try:
        return tuple(float(part) for part in parts)  # type: ignore[return-value]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("belief origin must be numeric") from exc


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("execution record must be a JSON object")
    return payload


def _receipts(payload: dict[str, Any]) -> tuple[PublicRangeRayReceipt, ...]:
    profile = payload.get("sensor_profile")
    if not isinstance(profile, dict) or profile.get("mode") != "sparse_range_3d":
        raise ValueError("execution record is not a sparse-range HM3D run")
    if profile.get("rgb_enabled") is not False or profile.get("depth_enabled") is not False:
        raise ValueError("public frontier emission requires the frozen camera-free sensor contract")
    rows = payload.get("public_range_ray_receipts")
    if not isinstance(rows, list) or not rows:
        raise ValueError(
            "execution record has no raw public range receipts; it cannot seed a QD emitter"
        )
    parsed: list[PublicRangeRayReceipt] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("public range receipt must be an object")
        parsed.append(
            PublicRangeRayReceipt(
                observation_id=row["observation_id"],
                agent_id=row["agent_id"],
                timestamp_s=row["timestamp_s"],
                origin_m=tuple(row["origin_m"]),
                endpoint_m=tuple(row["endpoint_m"]),
                hit_occupied=row["hit_occupied"],
            )
        )
    return tuple(parsed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-record", type=Path, required=True)
    parser.add_argument(
        "--belief-origin-m",
        type=_origin,
        help="Only needed for legacy records that predate public_belief_origin_m.",
    )
    parser.add_argument("--resolution-m", type=float, required=True)
    parser.add_argument("--maximum-frontiers", type=int, default=24)
    parser.add_argument("--minimum-supporting-receipts", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source_path = args.execution_record.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite immutable frontier emission: {output_path}")
    payload = _read(source_path)
    scene_id = payload.get("scene_id")
    if not isinstance(scene_id, str) or not scene_id:
        raise ValueError("execution record lacks scene_id")
    recorded_origin = payload.get("public_belief_origin_m")
    if args.belief_origin_m is not None:
        belief_origin = args.belief_origin_m
    elif isinstance(recorded_origin, (list, tuple)) and len(recorded_origin) == 3:
        belief_origin = tuple(float(value) for value in recorded_origin)
    else:
        raise ValueError(
            "execution record predates public_belief_origin_m; pass --belief-origin-m X,Y,Z"
        )
    receipts = _receipts(payload)
    belief = team_belief_from_public_receipts(
        scene_id=scene_id,
        receipts=receipts,
        resolution_m=args.resolution_m,
        origin_m=belief_origin,
    )
    emission = emit_public_sparse_range_frontiers(
        belief,
        maximum_frontiers=args.maximum_frontiers,
        minimum_supporting_receipts=args.minimum_supporting_receipts,
    )
    if len(emission.frontiers) < 2:
        raise ValueError("public receipts did not produce enough frontier proposals")
    output = {
        "schema_version": "hm3d-public-range-frontier-emission-v1",
        "status": "QD_PUBLIC_FRONTIER_EMISSION_READY",
        "synthetic": False,
        "formal_result": False,
        "claim_limit": "Emitter calibration only; evaluator route guard remains required.",
        "scene_id": scene_id,
        "source_execution_record_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "source_execution_runtime_record_sha256": payload.get("runtime_record_sha256"),
        "belief_origin_m": belief_origin,
        "resolution_m": args.resolution_m,
        "frontier_emission": emission.to_dict(),
    }
    write_json_atomic(output_path, output)
    print(
        json.dumps(
            {
                "status": output["status"],
                "frontier_count": len(emission.frontiers),
                "output": str(output_path),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
