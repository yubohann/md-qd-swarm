from __future__ import annotations

from copy import deepcopy

import pytest

from aerocity_method.contracts.io import canonical_sha256
from aerocity_method.evaluation.hm3d_communication_contract import (
    HM3DCommunicationContract,
)
from aerocity_method.evaluation.hm3d_single_rl_training import (
    sample_from_p07_training_record,
    train_single_rl_baseline,
    training_scene_ids_from_split_manifest,
)


def _split_manifest() -> dict[str, object]:
    assignments = [
        {"scene_id": "00000-kfPV7w3FaU5", "split": "train", "asset_sha256": "a" * 64},
        {"scene_id": "00002-FxCkHAfgh7A", "split": "train", "asset_sha256": "b" * 64},
        {"scene_id": "00807-rsggHU7g7dh", "split": "validation", "asset_sha256": "c" * 64},
    ]
    return {
        "scene_assignments": assignments,
        "split_manifest_sha256": canonical_sha256(assignments),
    }


def _communication_contract() -> dict[str, object]:
    return {
        "schema_version": "hm3d-public-communication-contract-v1",
        "contract_id": "p07-test-intermittent",
        "mode": "intermittent_rendezvous",
        "claim_scope": "benchmark_networking_condition_not_rf_propagation",
        "network": {
            "model": "range_los_undirected_relay_graph_v1",
            "maximum_range_m": 10.0,
            "line_of_sight_required": True,
            "base_latency_s": 0.05,
            "per_hop_latency_s": 0.02,
            "loss_probability": 0.0,
        },
        "message_policy": {
            "message_type": "public_sparse_range_map_update",
            "update_hz": 10.0,
            "time_to_live_s": 0.5,
        },
        "admission": {
            "require_final_relay_connected": True,
            "require_all_recipient_outcomes_resolved": True,
            "minimum_delivered_recipient_fraction": 1.0,
            "maximum_dropped_recipient_count": 0,
            "maximum_expired_recipient_count": 0,
            "continuous_connectivity_required": False,
            "maximum_disconnected_duration_s": None,
        },
    }


def _raw(
    *,
    scene_id: str = "00000-kfPV7w3FaU5",
    episode_id: str = "rl-train-episode-0",
    action: int = 0,
    strategy: str = "random",
) -> dict[str, object]:
    public_context = {
        "schema_version": "aerocity-method-m0-v1",
        "context_id": "rl-train-context",
        "episode_id": episode_id,
        "decision_id": "decision0",
        "agent_features": [
            {"agent_id": "uav0", "features": [1.0, 1.0]},
            {"agent_id": "uav1", "features": [1.0, 1.0]},
        ],
        "public_features": {"sparse_range_schedule_hz": 10.0},
        "preferences": {},
        "budget": {"time_remaining_s": 40.0},
    }
    selection = {
        "strategy": strategy,
        "selected_candidate_id": f"candidate-{action}",
        "selected_manifest_hash": ("d" if action == 0 else "e") * 64,
    }
    execution = {
        "collision_count": 0,
        "out_of_bounds_count": 0,
        "executed_fragment_count": 4,
        "failed_fragment_count": 0,
        "reusable_fragment_count": 0,
        "provenance": [{"reason_code": "EXECUTION_MATCHED", "allowed": True}],
        "manifest_hash": selection["selected_manifest_hash"],
        "receipt_hashes": [("1" if action == 0 else "2") * 64],
        "total_energy_used_j": 12.5 + action,
    }
    emitted: dict[str, object] = {
        "schema_version": "hm3d-p07-single-rl-train-transition-v1",
        "claim_limit": "test-only public terminal transition",
        "scene_id": scene_id,
        "public_context_hash": canonical_sha256(public_context),
        "public_candidate_pool_hash": "b" * 64,
        "context_features": [0.5, 1.0, 1.0, 2.0 / 6.0],
        "candidate_features": [[0.1, 0.2, 0.3, 1.0, 2.0], [0.2, 0.3, 0.4, 0.5, 3.0]],
        "legal_mask": [True, True],
        "selected_action_index": action,
        "selected_candidate_id": selection["selected_candidate_id"],
        "selected_manifest_hash": selection["selected_manifest_hash"],
        "reward_confirmed_recall_auc_time": 0.25 + 0.1 * action,
        "cost_energy_j": execution["total_energy_used_j"],
        "duration_s": 40.0,
        "done": True,
        "receipt_hash": canonical_sha256(
            {
                "manifest_hash": selection["selected_manifest_hash"],
                "receipt_hashes": execution["receipt_hashes"],
            }
        ),
    }
    emitted["transition_sha256"] = canonical_sha256(emitted)
    payload: dict[str, object] = {
        "schema_version": "hm3d-p07-physx-execution-smoke-v2",
        "status": "P07_EXECUTION_SMOKE_COMPLETE",
        "synthetic": False,
        "formal_result": False,
        "p07_task_validity_closed": False,
        "strategy": strategy,
        "selection_partition": "train",
        "scene_id": scene_id,
        "public_episode_id": episode_id,
        "public_context": public_context,
        "public_context_hash": canonical_sha256(public_context),
        "public_candidate_pool_hash": "b" * 64,
        "fleet_size": 2,
        "action_budget_s": 40.0,
        "candidate_limit": 2,
        "physics_dt_s": 1.0 / 120.0,
        "receipt_time_tolerance_s": 0.25,
        "communication_contract": _communication_contract(),
        "communication_contract_sha256": canonical_sha256(_communication_contract()),
        "engineering_debug": {
            "execution": {
                "communication": {
                    "relay_total_step_count": 100,
                    "relay_connected_step_count": 95,
                    "relay_connected_step_fraction": 0.95,
                    "longest_disconnected_duration_s": 0.05,
                    "final_graph": {"fully_relay_connected": True},
                },
                "message_delivery": {
                    "outcome_counts_after_close": {
                        "DELIVERED": 10,
                        "DROPPED": 0,
                        "EXPIRED": 0,
                    },
                    "expected_recipient_outcomes": 10,
                    "resolved_recipient_outcomes": 10,
                    "maximum_delivery_age_s": 0.1,
                },
            }
        },
        "selection": selection,
        "execution": execution,
        "single_rl_training_transition": emitted,
        "evaluator_private_task_probe": {
            "status": "P07_PRIVATE_EPISODE_PROBE_COMPLETE",
            "selection_after_task_freeze": True,
            "task_recipe_hash": "c" * 64,
            "target_generation": {
                "evaluator_manifest_hash": "f" * 64,
                "target_denominator": 4,
                "target_family": "virtual-surface-marker",
            },
            "score": {
                "evaluator_manifest_hash": "f" * 64,
                "target_denominator": 4,
                "confirmed_target_count": 2,
                "confirmed_recall_auc_time": emitted["reward_confirmed_recall_auc_time"],
            },
        },
    }
    contract = HM3DCommunicationContract(payload["communication_contract"])
    execution_debug = payload["engineering_debug"]["execution"]
    payload["communication_contract_audit"] = contract.audit_worker_evidence(
        execution_debug["communication"], execution_debug["message_delivery"]
    )
    payload["runtime_record_sha256"] = canonical_sha256(payload)
    return payload


def test_training_ingestion_binds_actual_receipt_reward_and_frozen_train_split() -> None:
    manifest = _split_manifest()
    sample = sample_from_p07_training_record(
        _raw(), allowed_train_scene_ids=training_scene_ids_from_split_manifest(manifest)
    )
    assert sample.transition.reward == pytest.approx(0.25)
    assert sample.transition.cost == pytest.approx(12.5)
    assert sample.transition.done is True


def test_training_ingestion_rejects_mutated_reward_or_non_train_scene() -> None:
    manifest = _split_manifest()
    allowed = training_scene_ids_from_split_manifest(manifest)
    altered = deepcopy(_raw())
    transition = altered["single_rl_training_transition"]
    assert isinstance(transition, dict)
    transition["reward_confirmed_recall_auc_time"] = 0.99
    transition["transition_sha256"] = canonical_sha256(
        {key: value for key, value in transition.items() if key != "transition_sha256"}
    )
    altered["runtime_record_sha256"] = canonical_sha256(
        {key: value for key, value in altered.items() if key != "runtime_record_sha256"}
    )
    with pytest.raises(ValueError, match="exactly equal"):
        sample_from_p07_training_record(altered, allowed_train_scene_ids=allowed)
    with pytest.raises(ValueError, match="absent from the frozen P05 train split"):
        sample_from_p07_training_record(
            _raw(scene_id="00807-rsggHU7g7dh"), allowed_train_scene_ids=allowed
        )


def test_training_performs_real_updates_and_records_only_train_rollout_provenance() -> None:
    manifest = _split_manifest()
    allowed = training_scene_ids_from_split_manifest(manifest)
    samples = (
        sample_from_p07_training_record(
            _raw(episode_id="episode-a", action=0), allowed_train_scene_ids=allowed
        ),
        sample_from_p07_training_record(
            _raw(episode_id="episode-a", action=1), allowed_train_scene_ids=allowed
        ),
        sample_from_p07_training_record(
            _raw(scene_id="00002-FxCkHAfgh7A", episode_id="episode-b", action=0),
            allowed_train_scene_ids=allowed,
        ),
        sample_from_p07_training_record(
            _raw(scene_id="00002-FxCkHAfgh7A", episode_id="episode-b", action=1),
            allowed_train_scene_ids=allowed,
        ),
    )
    checkpoint, provenance = train_single_rl_baseline(
        samples,
        split_manifest_sha256=str(manifest["split_manifest_sha256"]),
        updates=2,
        hidden_dim=8,
        seed=17,
        minimum_rollouts=4,
        minimum_scenes=2,
    )
    assert checkpoint["training_partition"] == "train"
    assert checkpoint["training_updates"] == 2
    assert provenance["rollout_count"] == 4
    assert provenance["model"]["archive"] is False
    assert provenance["model"]["rfg"] is False
