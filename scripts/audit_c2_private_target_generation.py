"""Generate and aggregate evaluator-private C2 development target tasks."""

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
from aerocity_method.adapters.c2_private_target_generator import (
    C2PrivateTargetGenerationContract,
    generate_private_search_task,
    private_task_aggregate,
)
from aerocity_method.adapters.c2_target_task_contract import C2TargetSearchContract
from aerocity_method.contracts.io import read_json_object, write_json_atomic


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(root: Path, config_path: Path) -> dict[str, Any]:
    config = read_json_object(config_path)
    if config.get("schema_version") != "c2-private-target-generator-v1":
        raise ValueError("private target generator schema mismatch")
    pool_config = read_json_object(root / str(config["candidate_pool_config"]))
    sensor_config = C2TargetSearchContract.load(
        root / str(config["sensor_contract_config"])
    )
    sensor_contract = sensor_config.sensor_contract
    generation_contract = C2PrivateTargetGenerationContract(
        target_count=int(config["target_count"]),
        minimum_pairwise_spacing_m=float(config["minimum_pairwise_spacing_m"]),
    )
    candidate_contract = C2CandidateGenerationContract(
        resolution_m=float(pool_config["resolution_m"]),
        outward_clearance_m=float(pool_config["outward_clearance_m"]),
        boundary_margin_m=float(pool_config["boundary_margin_m"]),
        minimum_candidate_pool=1,
        observation_standoff_m=float(config["visibility_corridor"]["observation_standoff_m"]),
        corridor_sample_step_m=float(config["visibility_corridor"]["corridor_sample_step_m"]),
    )
    rows: list[dict[str, Any]] = []
    for scene in pool_config["scenes"]:
        pcd = (root / str(scene["pcd_path"])).resolve()
        if _sha256(pcd) != str(scene["pcd_sha256"]):
            raise ValueError(f"{scene['scene_id']}: PCD hash mismatch")
        grid = C2OccupancyGrid.from_xyz_pcd(pcd, resolution_m=candidate_contract.resolution_m)
        candidate_audit = grid.generate_private_surface_candidates(
            scene_id=str(scene["scene_id"]),
            bounds=C2MapBounds(
                world_min=tuple(scene["world_min"]),
                world_max=tuple(scene["world_max"]),
            ),
            contract=candidate_contract,
            sensor_contract=sensor_contract,
        )
        task = generate_private_search_task(
            candidate_audit,
            task_instance_id=f"{config['task_instance_prefix']}-{scene['scene_id']}",
            episode_id=str(config["episode_id"]),
            world_min=tuple(scene["world_min"]),
            world_max=tuple(scene["world_max"]),
            sensor_contract=sensor_contract,
            generation_contract=generation_contract,
        )
        aggregate = private_task_aggregate(task)
        aggregate["candidate_pool_size"] = len(candidate_audit.candidates)
        aggregate["visibility_corridor"] = {
            "enabled": candidate_audit.contract.visibility_corridor_enabled,
            "observation_standoff_m": candidate_audit.contract.observation_standoff_m,
            "corridor_sample_step_m": candidate_audit.contract.corridor_sample_step_m,
        }
        aggregate["method_view_keys"] = sorted(task.to_method_view())
        rows.append(aggregate)
    return {
        "schema_version": "c2-private-target-generator-v1",
        "benchmark_id": "C2-Explorer-MARSIM",
        "status": "DEVELOPMENT_ONLY",
        "scenes": rows,
        "claim_limit": config["claim_limit"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/external/c2_private_target_generation.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.root.resolve(), args.config.resolve())
    write_json_atomic(args.output, report)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
