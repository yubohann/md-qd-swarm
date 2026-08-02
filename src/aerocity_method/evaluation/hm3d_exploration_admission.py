"""P04/P05 assembly for the target-free HM3D exploration protocol.

The evaluator can retain collision geometry and the frozen free-volume
denominator.  This module makes the boundary explicit: policy code gets only
source-bound range receipts, local belief state, delivered map deltas and
execution receipts.  It deliberately has no semantic-target schema.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from aerocity_method.contracts.io import canonical_sha256, require_sha256
from aerocity_method.runtime.sensors import SensorProfile

P04_SCHEMA_VERSION = "hm3d-exploration-public-contract-v1"
P05_SCHEMA_VERSION = "hm3d-exploration-freeze-v1"
_SPLITS = frozenset({"train", "validation", "test"})
_REQUIRED_P01_FIELDS = frozenset({"dataset_version", "license_id", "scenes"})


def _payload(artifact: Mapping[str, Any], *, expected_kind: str | None = None) -> dict[str, Any]:
    source = dict(artifact)
    payload = source.get("payload", source)
    if not isinstance(payload, dict):
        raise ValueError("artifact payload must be an object")
    if expected_kind is not None and source.get("kind", expected_kind) != expected_kind:
        raise ValueError(f"artifact kind must be {expected_kind}")
    return payload


def _asset_assignments(p01_artifact: Mapping[str, Any]) -> tuple[dict[str, str], ...]:
    p01 = _payload(p01_artifact, expected_kind="asset_lock")
    if not _REQUIRED_P01_FIELDS.issubset(p01):
        raise ValueError("P01 asset lock is missing required fields")
    if p01.get("dataset_version") != "hm3d-v0.2":
        raise ValueError("P01 must lock HM3D v0.2")
    scenes = p01["scenes"]
    if not isinstance(scenes, list) or len(scenes) < 3:
        raise ValueError("P01 requires at least three locked scenes")
    assignments: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in scenes:
        if not isinstance(row, dict):
            raise ValueError("P01 scene row must be an object")
        scene_id, split, digest = row.get("scene_id"), row.get("split"), row.get("sha256")
        if not isinstance(scene_id, str) or not scene_id or scene_id in seen:
            raise ValueError("P01 has duplicate or missing scene IDs")
        if split not in _SPLITS:
            raise ValueError("P01 contains an unsupported split")
        require_sha256(digest, "P01 scene sha256")
        seen.add(scene_id)
        assignments.append({"scene_id": scene_id, "split": split, "asset_sha256": digest})
    return tuple(sorted(assignments, key=lambda row: row["scene_id"]))


def _camera_free_profile(p06_artifact: Mapping[str, Any]) -> SensorProfile:
    p06 = _payload(p06_artifact)
    # P06 deliberately separates the reusable contract from its local audit
    # report.  The contract is the one later method runs bind to, so it has no
    # redundant H15 status field; source-observation binding and a real runtime
    # identity are the portable evidence invariants.
    if p06.get("source_observation_binding") is not True:
        raise ValueError("P06 must preserve source-observation binding")
    if p06.get("evidence_class") != "real_runtime_measurement":
        raise ValueError("P06 must be based on real runtime measurement")
    if not isinstance(p06.get("runtime_run_id"), str) or not p06["runtime_run_id"]:
        raise ValueError("P06 must identify its real runtime run")
    raw_profile = p06.get("selected_profile")
    if not isinstance(raw_profile, dict):
        raise ValueError("P06 lacks selected sensor profile")
    profile = SensorProfile.from_dict(raw_profile)
    if profile.mode != "sparse_range_3d" or not profile.range_enabled:
        raise ValueError("P06 must freeze sparse_range_3d")
    if profile.rgb_enabled or profile.depth_enabled or profile.width or profile.height:
        raise ValueError("formal exploration profile must remain camera-free")
    if set(profile.public_fields) != {"range_points", "source_observation_id"}:
        raise ValueError("P06 sparse-range public fields changed")
    frozen_hash = p06.get("selected_profile_hash", profile.entitlement_hash)
    if frozen_hash != profile.entitlement_hash:
        raise ValueError("P06 selected profile hash mismatch")
    return profile


def assemble_p04_public_contract(
    p01_artifact: Mapping[str, Any], p06_artifact: Mapping[str, Any]
) -> dict[str, Any]:
    """Construct P04 using a P01 asset identity and real camera-free P06 run."""

    assignments = _asset_assignments(p01_artifact)
    profile = _camera_free_profile(p06_artifact)
    p01 = _payload(p01_artifact, expected_kind="asset_lock")
    p06 = _payload(p06_artifact)
    return {
        "schema_version": P04_SCHEMA_VERSION,
        "status": "P04_PUBLIC_OBSERVATION_AND_RECEIPT_CONTRACT_READY",
        "formal_result": False,
        "dataset_version": p01["dataset_version"],
        "asset_manifest_sha256": canonical_sha256(assignments),
        "runtime_sensor_evidence_sha256": canonical_sha256(p06),
        "sensor_profile": profile.to_dict(),
        "sensor_profile_sha256": profile.entitlement_hash,
        "method_visible_inputs": [
            "source_bound_sparse_range_receipts",
            "local_observed_voxel_belief",
            "delivered_public_map_deltas",
            "execution_and_safety_receipts",
            "public_time_energy_and_communication_budget",
        ],
        "belief_contract": {
            "schema_version": "hm3d-public-voxel-belief-v1",
            "update_rule": "range_ray_free_and_terminal_occupied_only",
            "duplicate_observation_rule": "source_observation_id_is_idempotent",
            "map_merge_rule": "delivered_message_receipt_only",
        },
        "execution_receipt_contract": {
            "schema_version": "hm3d-multi-uav-exploration-v1",
            "binds": [
                "candidate_hash",
                "applied_trajectory",
                "source_observation_ids",
                "map_delta_delivery_ids",
                "energy_collision_and_guard_outcomes",
            ],
            "planned_trajectory_is_not_executed_evidence": True,
        },
        "evaluator_only": {
            "allowed": ["collision_geometry", "free_flight_volume_denominator"],
            "forbidden_to_method": [
                "complete_mesh",
                "private_esdf",
                "truth_occupancy_map",
                "semantic_annotation_coordinates",
            ],
        },
        "semantic_goal_setting": "not_part_of_this_task",
        "no_manual_per_scene_goal_points": True,
    }


def assemble_p05_freeze(
    p01_artifact: Mapping[str, Any], p04_contract: Mapping[str, Any], *, global_seed: int = 20260802
) -> dict[str, Any]:
    """Freeze split, episode determinism, evaluation resolution and common budget."""

    if not isinstance(global_seed, int) or isinstance(global_seed, bool) or global_seed < 0:
        raise ValueError("global_seed must be a non-negative integer")
    assignments = _asset_assignments(p01_artifact)
    p04 = dict(p04_contract)
    if p04.get("schema_version") != P04_SCHEMA_VERSION:
        raise ValueError("P05 requires a P04 public exploration contract")
    if p04.get("status") != "P04_PUBLIC_OBSERVATION_AND_RECEIPT_CONTRACT_READY":
        raise ValueError("P05 requires a ready P04 contract")
    profile_hash = p04.get("sensor_profile_sha256")
    require_sha256(profile_hash, "P04 sensor profile sha256")
    counts = {split: sum(row["split"] == split for row in assignments) for split in sorted(_SPLITS)}
    if not counts["train"] or not counts["validation"] or not counts["test"]:
        raise ValueError("P05 requires nonempty scene-level train/validation/test splits")
    return {
        "schema_version": P05_SCHEMA_VERSION,
        "status": "P05_EXPLORATION_PROTOCOL_FROZEN_FOR_DEVELOPMENT",
        "formal_result": False,
        "dataset_version": "hm3d-v0.2",
        "scene_assignments": list(assignments),
        "split_manifest_sha256": canonical_sha256(assignments),
        "scene_counts": counts,
        "development_splits": ["train", "validation"],
        "test_used_for_development": False,
        "test_access_count_before_freeze": 0,
        "episode_seed_schedule": {
            "global_seed": global_seed,
            "derivation": "sha256(global_seed|split|scene_id|repetition) mod 2^31",
            "repetitions_per_scene": 5,
            "resampling_after_result": False,
        },
        "shared_runtime_budget": {
            "fleet_sizes": [2, 4, 6],
            "physics_dt_s": 1.0 / 120.0,
            "episode_horizon_s": 60.0,
            "decision_horizon_s": 15.0,
            "candidate_limit": 8,
            "minimum_static_clearance_m": 0.30,
            "minimum_inter_agent_separation_m": 0.50,
        },
        "evaluation_contract": {
            "metric_id": "Explored-Free-Flight-Volume-AUC_time",
            "evaluator_voxel_resolution_m": 0.25,
            "coverage_rule": "only_observed_free_voxels_count",
            "time_integral": "trapezoidal_over_physical_time",
        },
        "sensor_profile_sha256": profile_hash,
        "p04_contract_sha256": canonical_sha256(p04),
        "semantic_goal_setting": "not_part_of_this_task",
    }


__all__ = [
    "P04_SCHEMA_VERSION",
    "P05_SCHEMA_VERSION",
    "assemble_p04_public_contract",
    "assemble_p05_freeze",
]
