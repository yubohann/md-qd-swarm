"""P04/P05 assembly for the target-free HM3D exploration protocol.

The evaluator can retain collision geometry and the frozen free-volume
denominator.  This module makes the boundary explicit: policy code gets only
source-bound range receipts, local belief state, delivered map deltas and
execution receipts.  It deliberately has no semantic-target schema.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from aerocity_method.contracts.io import canonical_sha256, require_sha256
from aerocity_method.runtime.sensors import SensorProfile

P03_SCHEMA_VERSION = "hm3d-target-free-flight-space-admission-v1"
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


def _real_p02_vehicle_hash(p02_artifact: Mapping[str, Any]) -> str:
    """Return the CF2X identity admitted by the real A-B-A reset witness."""

    source = dict(p02_artifact)
    if (
        source.get("kind") != "runtime_aba_reset"
        or source.get("measured") is not True
        or source.get("synthetic") is not False
    ):
        raise ValueError("P02 must be a measured non-synthetic A-B-A artifact")
    p02 = _payload(p02_artifact, expected_kind="runtime_aba_reset")
    if p02.get("evidence_class") != "real_runtime_measurement":
        raise ValueError("P02 must be based on a real runtime measurement")
    aba = p02.get("aba_reset")
    if not isinstance(aba, dict) or aba.get("passed") is not True:
        raise ValueError("P02 A-B-A reset has not passed")
    vehicle_hash = p02.get("vehicle_collider_sha256")
    require_sha256(vehicle_hash, "P02 vehicle collider sha256")
    return vehicle_hash


def _positive_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0.0:
        raise ValueError(f"{label} must be positive")
    return float(value)


def _artifact_hash(artifact: Mapping[str, Any], field: str) -> str:
    value = artifact.get(field)
    require_sha256(value, field)
    return value


def _target_free_p03_scene_row(
    *,
    assignment: Mapping[str, str],
    flight_space_audit: Mapping[str, Any],
    collision_replay: Mapping[str, Any],
    vertical_counterfactual: Mapping[str, Any],
    p02_vehicle_hash: str,
) -> dict[str, object]:
    """Join independent real scene witnesses without admitting evaluator truth to policy.

    The source artifacts retain richer geometry diagnostics.  This function
    copies only immutable identities and evaluator-side denominator metadata
    into P03; no mesh, ESDF values, floor labels, goals, semantic labels, RGB,
    or depth fields can cross this boundary.
    """

    scene_id = assignment["scene_id"]
    source_hash = assignment["asset_sha256"]
    if flight_space_audit.get("schema_version") != "hm3d-collision-flight-space-audit-v1":
        raise ValueError("P03 flight-space audit schema is unsupported")
    if (
        flight_space_audit.get("synthetic") is not False
        or flight_space_audit.get("scene_id") != scene_id
        or flight_space_audit.get("source_glb_sha256") != source_hash
        or flight_space_audit.get("dimension") != 3
        or flight_space_audit.get("representation") != "voxel_esdf_3d"
        or flight_space_audit.get("resolution_m") != 0.25
        or flight_space_audit.get("vehicle_clearance_m") != 0.30
    ):
        raise ValueError("P03 flight-space audit does not match the frozen 3D scene contract")
    flight_space = flight_space_audit.get("flight_space")
    if not isinstance(flight_space, dict):
        raise ValueError("P03 flight-space audit lacks flight-space evidence")
    if (
        flight_space.get("representation") != "voxel_esdf_3d"
        or flight_space.get("resolution_m") != 0.25
        or flight_space.get("vehicle_clearance_m") != 0.30
        or flight_space.get("outside_space_rejected") is not True
        or flight_space.get("physx_collision_replay_required") is not True
    ):
        raise ValueError("P03 flight-space evaluator geometry is not fail-closed")
    free_volume_m3 = _positive_number(
        flight_space.get("free_flight_volume_m3"), "P03 free-flight volume"
    )
    collision_hash = _artifact_hash(flight_space_audit, "collision_usd_sha256")
    flight_manifest_hash = _artifact_hash(flight_space_audit, "flight_space_manifest_hash")
    _artifact_hash(flight_space, "flight_space_manifest_hash")
    flight_audit_hash = _artifact_hash(flight_space_audit, "audit_sha256")

    if collision_replay.get("schema_version") != "hm3d-cf2x-physx-collision-replay-v1":
        raise ValueError("P03 collision replay schema is unsupported")
    if (
        collision_replay.get("status") != "COLLISION_REPLAY_PASSED"
        or collision_replay.get("passed") is not True
        or collision_replay.get("measured") is not True
        or collision_replay.get("synthetic") is not False
        or collision_replay.get("scene_id") != scene_id
        or collision_replay.get("source_glb_sha256") != source_hash
        or collision_replay.get("collision_usd_sha256") != collision_hash
        or collision_replay.get("cf2x_usd_sha256") != p02_vehicle_hash
    ):
        raise ValueError("P03 collision replay does not match P01/P02/flight-space evidence")

    if (
        vertical_counterfactual.get("schema_version")
        != "hm3d-p03-target-free-vertical-counterfactual-v1"
        or vertical_counterfactual.get("status") != "P03_VERTICAL_COUNTERFACTUAL_COMPLETE"
        or vertical_counterfactual.get("evidence_class") != "real_runtime"
        or vertical_counterfactual.get("synthetic") is not False
        or vertical_counterfactual.get("scene_id") != scene_id
        or vertical_counterfactual.get("source_glb_sha256") != source_hash
        or vertical_counterfactual.get("collision_usd_sha256") != collision_hash
        or vertical_counterfactual.get("flight_space_manifest_hash") != flight_manifest_hash
        or vertical_counterfactual.get("sensor_profile") != "sparse-range-3d-vfov90"
    ):
        raise ValueError("P03 vertical counterfactual does not match the target-free scene")
    fixed = vertical_counterfactual.get("fixed_altitude_counterfactual")
    probe = vertical_counterfactual.get("vertical_geometry_probe")
    free_height = vertical_counterfactual.get("free_height")
    fixed_height = vertical_counterfactual.get("fixed_height")
    if (
        not isinstance(fixed, dict)
        or fixed.get("run") is not True
        or not isinstance(probe, dict)
        or not isinstance(free_height, dict)
        or not isinstance(fixed_height, dict)
        or not isinstance(free_height.get("accepted_range_receipts_total"), int)
        or free_height["accepted_range_receipts_total"] <= 0
        or not isinstance(fixed_height.get("accepted_range_receipts_total"), int)
        or fixed_height["accepted_range_receipts_total"] <= 0
        or not isinstance(probe.get("free_height_only_confirmed_free_voxels"), int)
        or probe["free_height_only_confirmed_free_voxels"] <= 0
    ):
        raise ValueError("P03 vertical counterfactual lacks real sparse-range opportunity evidence")
    counterfactual_hash = _artifact_hash(vertical_counterfactual, "counterfactual_sha256")
    return {
        "scene_id": scene_id,
        "split": assignment["split"],
        "source_glb_sha256": source_hash,
        "collision_usd_sha256": collision_hash,
        "flight_space_manifest_hash": flight_manifest_hash,
        "flight_space_evaluator_hash": flight_space["flight_space_manifest_hash"],
        "flight_space_audit_sha256": flight_audit_hash,
        "collision_replay_sha256": canonical_sha256(dict(collision_replay)),
        "vertical_counterfactual_sha256": counterfactual_hash,
        "resolution_m": 0.25,
        "vehicle_clearance_m": 0.30,
        "free_flight_volume_m3": free_volume_m3,
        "free_flight_validated": True,
        "collision_replay_passed": True,
        "vertical_counterfactual_passed": True,
        "public_range_receipts_verified": True,
    }


def assemble_target_free_p03_p04_p05(
    p01_artifact: Mapping[str, Any],
    p02_artifact: Mapping[str, Any],
    p06_artifact: Mapping[str, Any],
    flight_space_audits: Sequence[Mapping[str, Any]],
    collision_replays: Sequence[Mapping[str, Any]],
    vertical_counterfactuals: Sequence[Mapping[str, Any]],
    *,
    global_seed: int = 20260802,
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    """Assemble the formal target-free P03/P04/P05 chain.

    This is deliberately separate from legacy target-opportunity assembly.  It
    accepts only train/validation scene witnesses and establishes the exact
    hashes consumed by the online P07 worker.
    """

    assignments = _asset_assignments(p01_artifact)
    p02_vehicle_hash = _real_p02_vehicle_hash(p02_artifact)

    def index_by_scene(
        rows: Sequence[Mapping[str, Any]], label: str
    ) -> dict[str, Mapping[str, Any]]:
        indexed: dict[str, Mapping[str, Any]] = {}
        for row in rows:
            scene_id = row.get("scene_id")
            if not isinstance(scene_id, str) or not scene_id or scene_id in indexed:
                raise ValueError(f"{label} must contain unique non-empty scene IDs")
            indexed[scene_id] = row
        return indexed

    flight_by_scene = index_by_scene(flight_space_audits, "P03 flight-space audits")
    replay_by_scene = index_by_scene(collision_replays, "P03 collision replays")
    vertical_by_scene = index_by_scene(vertical_counterfactuals, "P03 vertical counterfactuals")
    evidence_scene_ids = set(flight_by_scene) | set(replay_by_scene) | set(vertical_by_scene)
    assignment_by_scene = {row["scene_id"]: row for row in assignments}
    if not evidence_scene_ids or not evidence_scene_ids <= set(assignment_by_scene):
        raise ValueError("P03 evidence contains a scene not locked by P01")
    if any(assignment_by_scene[scene_id]["split"] == "test" for scene_id in evidence_scene_ids):
        raise ValueError("P03 development admission must not access a test scene")
    if set(flight_by_scene) != evidence_scene_ids or set(replay_by_scene) != evidence_scene_ids or set(vertical_by_scene) != evidence_scene_ids:
        raise ValueError("P03 needs one flight, replay, and vertical witness per scene")
    rows = [
        _target_free_p03_scene_row(
            assignment=assignment_by_scene[scene_id],
            flight_space_audit=flight_by_scene[scene_id],
            collision_replay=replay_by_scene[scene_id],
            vertical_counterfactual=vertical_by_scene[scene_id],
            p02_vehicle_hash=p02_vehicle_hash,
        )
        for scene_id in sorted(evidence_scene_ids)
    ]
    observed_splits = {str(row["split"]) for row in rows}
    if not {"train", "validation"} <= observed_splits:
        raise ValueError("P03 development admission needs both train and validation scene evidence")
    p03: dict[str, object] = {
        "schema_version": P03_SCHEMA_VERSION,
        "status": "P03_TARGET_FREE_FLIGHT_SPACE_ADMITTED",
        "synthetic": False,
        "formal_result": False,
        "evidence_class": "real_runtime_and_evaluator_geometry",
        "task_boundary": {
            "semantic_goal_setting": "not_part_of_this_task",
            "manual_per_scene_goal_points": False,
            "method_may_not_read": [
                "complete_mesh",
                "private_esdf",
                "truth_occupancy_map",
                "semantic_annotation_coordinates",
                "rgb",
                "depth",
                "floor_or_room_labels",
            ],
        },
        "p01_asset_manifest_sha256": canonical_sha256(list(assignments)),
        "p02_vehicle_collider_sha256": p02_vehicle_hash,
        "scenes": rows,
    }
    p03["p03_artifact_sha256"] = canonical_sha256(p03)

    p04 = dict(assemble_p04_public_contract(p01_artifact, p06_artifact))
    p04["p03_artifact_sha256"] = p03["p03_artifact_sha256"]
    p04["evaluation_denominator_sha256"] = canonical_sha256(rows)
    p04["evaluation_denominator_policy"] = (
        "P03 frozen free-flight volume is evaluator-only; method code receives only its hash."
    )
    p04["public_contract_sha256"] = canonical_sha256(p04)

    p05 = dict(assemble_p05_freeze(p01_artifact, p04, global_seed=global_seed))
    p05["p03_artifact_sha256"] = p03["p03_artifact_sha256"]
    p05["evaluation_denominator_sha256"] = p04["evaluation_denominator_sha256"]
    p05["public_contract_sha256"] = p04["public_contract_sha256"]
    p05["freeze_sha256"] = canonical_sha256(p05)
    return p03, p04, p05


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
    "P03_SCHEMA_VERSION",
    "P04_SCHEMA_VERSION",
    "P05_SCHEMA_VERSION",
    "assemble_target_free_p03_p04_p05",
    "assemble_p04_public_contract",
    "assemble_p05_freeze",
]
