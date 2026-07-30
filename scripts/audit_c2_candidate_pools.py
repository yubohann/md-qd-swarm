"""Audit evaluator-private geometry candidate headroom in all C2 maps."""

# ruff: noqa: E402, I001

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.adapters.c2_private_target_candidates import (
    C2CandidateGenerationContract,
    C2MapBounds,
    C2OccupancyGrid,
)
from aerocity_method.contracts.io import read_json_object, write_json_atomic


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(root: Path, config_path: Path) -> dict[str, Any]:
    config = read_json_object(config_path)
    if config.get("schema_version") != "c2-candidate-pool-audit-v1":
        raise ValueError("candidate-pool audit schema mismatch")
    if config.get("benchmark_id") != "C2-Explorer-MARSIM":
        raise ValueError("candidate-pool benchmark mismatch")
    contract = C2CandidateGenerationContract(
        resolution_m=float(config["resolution_m"]),
        outward_clearance_m=float(config["outward_clearance_m"]),
        boundary_margin_m=float(config["boundary_margin_m"]),
        minimum_candidate_pool=1,
    )
    rows: list[dict[str, Any]] = []
    for scene in config["scenes"]:
        if not isinstance(scene, dict):
            raise ValueError("candidate-pool scene must be an object")
        scene_id = str(scene["scene_id"])
        pcd = (root / str(scene["pcd_path"])).resolve()
        if not pcd.is_file():
            raise FileNotFoundError(pcd)
        if _sha256(pcd) != str(scene["pcd_sha256"]):
            raise ValueError(f"{scene_id}: PCD hash mismatch")
        grid = C2OccupancyGrid.from_xyz_pcd(pcd, resolution_m=contract.resolution_m)
        result = grid.generate_private_surface_candidates(
            scene_id=scene_id,
            bounds=C2MapBounds(
                world_min=tuple(scene["world_min"]),
                world_max=tuple(scene["world_max"]),
            ),
            contract=contract,
        )
        aggregate = result.to_evaluator_aggregate()
        aggregate["pcd_encoding"] = "ascii_or_binary_xyz"
        aggregate["candidate_headroom_status"] = (
            "GEOMETRY_HEADROOM_PRESENT"
            if aggregate["candidate_pool_size"]
            else "NO_GEOMETRY_HEADROOM"
        )
        rows.append(aggregate)
    return {
        "schema_version": "c2-candidate-pool-audit-v1",
        "benchmark_id": "C2-Explorer-MARSIM",
        "status": "PASS",
        "scenes": rows,
        "claim_limit": config["claim_limit"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/external/c2_candidate_pool_audit.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.root.resolve(), args.config.resolve())
    write_json_atomic(args.output, report)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
