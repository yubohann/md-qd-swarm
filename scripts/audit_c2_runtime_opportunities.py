"""Compile a private C2 runtime witness into a public target-search aggregate."""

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

from aerocity_method.adapters.c2_native_sdf_los import (
    compile_native_sdf_opportunities,
    evidence_from_evaluator_private_dict,
)
from aerocity_method.adapters.c2_private_opportunity_calibration import C2PcdLineOfSight
from aerocity_method.adapters.c2_private_target_candidates import (
    C2CandidateGenerationContract,
    C2MapBounds,
    C2OccupancyGrid,
)
from aerocity_method.adapters.c2_private_target_generator import (
    C2PrivateTargetGenerationContract,
    generate_private_search_task,
)
from aerocity_method.adapters.c2_runtime_observation import artifact_from_evaluator_private_dict
from aerocity_method.adapters.c2_target_task_contract import C2TargetSearchContract
from aerocity_method.contracts.io import read_json_object, write_json_atomic
from aerocity_method.evaluation.target_search import (
    compile_opportunities,
    summarize_confirmed_recall,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _private_task(root: Path, config: dict[str, Any], scene_id: str, episode_id: str):
    pool_config = read_json_object(root / str(config["candidate_pool_config"]))
    sensor_contract = C2TargetSearchContract.load(
        root / str(config["sensor_contract_config"])
    ).sensor_contract
    scene = next(
        (row for row in pool_config["scenes"] if row["scene_id"] == scene_id),
        None,
    )
    if not isinstance(scene, dict):
        raise ValueError("runtime C2 scene is not registered for private target generation")
    pcd_path = (root / str(scene["pcd_path"])).resolve()
    if _sha256(pcd_path) != str(scene["pcd_sha256"]):
        raise ValueError("frozen C2 PCD hash mismatch")
    candidate_contract = C2CandidateGenerationContract(
        resolution_m=float(pool_config["resolution_m"]),
        outward_clearance_m=float(pool_config["outward_clearance_m"]),
        boundary_margin_m=float(pool_config["boundary_margin_m"]),
        minimum_candidate_pool=1,
        observation_standoff_m=float(config["visibility_corridor"]["observation_standoff_m"]),
        corridor_sample_step_m=float(config["visibility_corridor"]["corridor_sample_step_m"]),
    )
    grid = C2OccupancyGrid.from_xyz_pcd(pcd_path, resolution_m=candidate_contract.resolution_m)
    candidates = grid.generate_private_surface_candidates(
        scene_id=scene_id,
        bounds=C2MapBounds(
            world_min=tuple(scene["world_min"]),
            world_max=tuple(scene["world_max"]),
        ),
        contract=candidate_contract,
        sensor_contract=sensor_contract,
    )
    task = generate_private_search_task(
        candidates,
        task_instance_id=f"{config['task_instance_prefix']}-{scene_id}",
        episode_id=episode_id,
        world_min=tuple(scene["world_min"]),
        world_max=tuple(scene["world_max"]),
        sensor_contract=sensor_contract,
        generation_contract=C2PrivateTargetGenerationContract(
            target_count=int(config["target_count"]),
            minimum_pairwise_spacing_m=float(config["minimum_pairwise_spacing_m"]),
        ),
    )
    return task, grid


def audit(
    root: Path,
    private_witness_path: Path,
    *,
    config_path: Path,
    evaluation_horizon_seconds: float,
    native_sdf_los_path: Path | None = None,
) -> dict[str, Any]:
    raw_witness = read_json_object(private_witness_path)
    if raw_witness.get("evaluation_timestamp_semantics") != (
        "seconds_since_post_warmup_window_start"
    ):
        return {
            "schema_version": "c2-runtime-opportunity-audit-v1",
            "benchmark_id": "C2-Explorer-MARSIM",
            "scene_id": raw_witness.get("map"),
            "status": "NOT_READY",
            "reason": "EVALUATION_TIMESTAMP_BASIS_MISSING",
            "claim_limit": (
                "No target opportunity or score is emitted unless witness timestamps are "
                "relative to the frozen evaluation window."
            ),
        }
    artifact = artifact_from_evaluator_private_dict(raw_witness)
    scene_id = raw_witness.get("map")
    if not isinstance(scene_id, str):
        raise ValueError("private C2 observation artifact map is missing")
    aggregate = artifact.to_evaluator_aggregate()
    if artifact.status != "PASS":
        return {
            "schema_version": "c2-runtime-opportunity-audit-v1",
            "benchmark_id": "C2-Explorer-MARSIM",
            "scene_id": scene_id,
            "runtime_observation": aggregate,
            "status": "NOT_READY",
            "reason": "RUNTIME_OBSERVATION_LINEAGE_INVALID",
            "claim_limit": "No target opportunity or score is emitted for invalid runtime lineage.",
        }
    config = read_json_object(config_path)
    if config.get("schema_version") != "c2-private-target-generator-v1":
        raise ValueError("C2 runtime target configuration schema mismatch")
    task, grid = _private_task(root, config, scene_id, artifact.episode_id)
    if native_sdf_los_path is None:
        opportunity = compile_opportunities(task, artifact.witnesses, C2PcdLineOfSight(grid))
        geometry_evidence = {
            "source": "frozen-pcd-approximation",
            "admission_status": "NOT_ADMISSIBLE_FOR_C2B",
        }
    else:
        native_evidence = evidence_from_evaluator_private_dict(
            read_json_object(native_sdf_los_path)
        )
        opportunity = compile_native_sdf_opportunities(
            task, artifact.witnesses, native_evidence
        )
        geometry_evidence = native_evidence.to_evaluator_aggregate()
    if opportunity.input_errors:
        return {
            "schema_version": "c2-runtime-opportunity-audit-v1",
            "benchmark_id": "C2-Explorer-MARSIM",
            "scene_id": scene_id,
            "runtime_observation": aggregate,
            "geometry_evidence": geometry_evidence,
            "opportunity_audit": opportunity.to_evaluator_aggregate(),
            "status": "NOT_READY",
            "reason": "OPPORTUNITY_LINEAGE_INVALID",
            "claim_limit": (
                "No score is emitted when the evaluator cannot bind every required native "
                "SDF LOS verdict to runtime observation lineage."
            ),
        }
    score = summarize_confirmed_recall(
        task,
        opportunity,
        evaluation_horizon_seconds=evaluation_horizon_seconds,
    )
    return {
        "schema_version": "c2-runtime-opportunity-audit-v1",
        "benchmark_id": "C2-Explorer-MARSIM",
        "scene_id": scene_id,
        "runtime_observation": aggregate,
        "geometry_evidence": geometry_evidence,
        "opportunity_audit": opportunity.to_evaluator_aggregate(),
        "confirmed_recall": score.to_evaluator_aggregate(),
        "status": "PASS",
        "claim_limit": (
            "Development-only evaluator-side geometry-search result. It has no detector or "
            "target asset, and does not establish an admitted external benchmark or method result."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--private-witness", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "external" / "c2_private_target_generation.json",
    )
    parser.add_argument("--evaluation-horizon-seconds", type=float, default=30.0)
    parser.add_argument(
        "--native-sdf-los",
        type=Path,
        help="Evaluator-private C2 live-SDF LOS ledger; without it the result remains diagnostic.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.evaluation_horizon_seconds <= 0.0:
        raise ValueError("evaluation_horizon_seconds must be positive")
    report = audit(
        args.root.resolve(),
        args.private_witness.resolve(),
        config_path=args.config.resolve(),
        evaluation_horizon_seconds=args.evaluation_horizon_seconds,
        native_sdf_los_path=(
            args.native_sdf_los.resolve() if args.native_sdf_los is not None else None
        ),
    )
    write_json_atomic(args.output, report)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if report["status"] == "PASS" else 8


if __name__ == "__main__":
    raise SystemExit(main())
