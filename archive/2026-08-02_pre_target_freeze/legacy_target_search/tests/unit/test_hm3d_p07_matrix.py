from __future__ import annotations

from copy import deepcopy

import pytest

from aerocity_method.contracts.io import canonical_sha256
from aerocity_method.evaluation.hm3d_communication_contract import (
    HM3DCommunicationContract,
)
from aerocity_method.evaluation.hm3d_p07_matrix import (
    P07ProbeRecord,
    assemble_p07_task_validity_pilot,
)
from aerocity_method.evaluation.hm3d_preflight import TASK_VALIDITY_METHODS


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


def _raw(method: str, *, metric: float = 0.25, timeout: bool = False) -> dict[str, object]:
    provenance = [
        {
            "reason_code": "TRANSIT_TIMEOUT" if timeout else "EXECUTION_MATCHED",
            "allowed": not timeout,
        }
    ]
    public_context = {
        "schema_version": "aerocity-method-m0-v1",
        "context_id": "p07-paired-context",
        "episode_id": "p07-paired-episode",
        "decision_id": "decision0",
        "agent_features": [
            {"agent_id": "uav0", "features": [1.0, 1.0]},
            {"agent_id": "uav1", "features": [1.0, 1.0]},
        ],
        "public_features": {"sparse_range_schedule_hz": 10.0},
        "preferences": {},
        "budget": {"time_remaining_s": 40.0},
    }
    payload: dict[str, object] = {
        "schema_version": "hm3d-p07-physx-execution-smoke-v2",
        "status": "P07_EXECUTION_SMOKE_COMPLETE",
        "synthetic": False,
        "formal_result": False,
        "p07_task_validity_closed": False,
        "strategy": method,
        "selection_partition": "train",
        "scene_id": "00244-E64sjs3Dyfd",
        "public_episode_id": "p07-paired-episode",
        "public_context": public_context,
        "public_context_hash": canonical_sha256(public_context),
        "public_candidate_pool_hash": "b" * 64,
        "fleet_size": 2,
        "action_budget_s": 40.0,
        "candidate_limit": 4,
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
        "execution": {
            "collision_count": 0,
            "out_of_bounds_count": 0,
            "executed_fragment_count": 2 if timeout else 4,
            "failed_fragment_count": 2 if timeout else 0,
            "reusable_fragment_count": 0,
            "provenance": provenance,
        },
        "evaluator_private_task_probe": {
            "status": "P07_PRIVATE_EPISODE_PROBE_COMPLETE",
            "selection_after_task_freeze": True,
            "task_recipe_hash": "c" * 64,
            "target_generation": {
                "evaluator_manifest_hash": "d" * 64,
                "target_denominator": 4,
                "target_family": "virtual-surface-marker",
            },
            "score": {
                "evaluator_manifest_hash": "d" * 64,
                "target_denominator": 4,
                "confirmed_target_count": 2,
                "confirmed_recall_auc_time": metric,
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


def _probes() -> tuple[P07ProbeRecord, ...]:
    return tuple(
        P07ProbeRecord.from_raw(method, _raw(method, metric=0.1 + index * 0.05))
        for index, method in enumerate(TASK_VALIDITY_METHODS)
    )


def test_p07_pilot_uses_a_complete_paired_frozen_method_order_and_cannot_close_p07() -> None:
    payload = assemble_p07_task_validity_pilot(
        _probes(),
        matrix_run_id="p07-pilot-001",
        sensor_profile_sha256="e" * 64,
        communication_contract_sha256=canonical_sha256(_communication_contract()),
    )
    candidate = payload["preflight_payload_candidate"]
    assert payload["status"] == "P07_TASK_VALIDITY_PILOT_COMPLETE"
    assert payload["p07_task_validity_closed"] is False
    assert candidate["task_validity_passed"] is False
    assert [row["method_id"] for row in candidate["rows"]] == list(TASK_VALIDITY_METHODS)
    assert candidate["rows"][-1]["reads_private_truth"] is True
    assert candidate["rows"][-1]["ranked"] is False


def test_p07_pilot_rejects_a_task_identity_drift() -> None:
    probes = list(_probes())
    changed = deepcopy(_raw("frontier_3d"))
    changed["public_candidate_pool_hash"] = "1" * 64
    changed["runtime_record_sha256"] = canonical_sha256(
        {key: value for key, value in changed.items() if key != "runtime_record_sha256"}
    )
    probes[1] = P07ProbeRecord.from_raw("frontier_3d", changed)
    with pytest.raises(ValueError, match="not a paired task matrix"):
        assemble_p07_task_validity_pilot(
            probes,
            matrix_run_id="p07-pilot-drift",
            sensor_profile_sha256="e" * 64,
            communication_contract_sha256=canonical_sha256(_communication_contract()),
        )


def test_p07_pilot_rejects_private_target_geometry_in_a_worker_record() -> None:
    raw = _raw("random")
    private = raw["evaluator_private_task_probe"]
    assert isinstance(private, dict)
    private["target_positions"] = [[1.0, 2.0, 3.0]]
    raw["runtime_record_sha256"] = canonical_sha256(
        {key: value for key, value in raw.items() if key != "runtime_record_sha256"}
    )
    with pytest.raises(ValueError, match="forbidden evaluator-private"):
        P07ProbeRecord.from_raw("random", raw)


def test_p07_pilot_rejects_an_unhashed_public_context_payload() -> None:
    raw = _raw("random")
    context = raw["public_context"]
    assert isinstance(context, dict)
    context["context_id"] = "drifted-context"
    raw["runtime_record_sha256"] = canonical_sha256(
        {key: value for key, value in raw.items() if key != "runtime_record_sha256"}
    )
    with pytest.raises(ValueError, match="does not match public_context_hash"):
        P07ProbeRecord.from_raw("random", raw)


def test_p07_pilot_keeps_a_timeout_as_a_complete_episode_denominator() -> None:
    record = P07ProbeRecord.from_raw("random", _raw("random", timeout=True))
    assert (record.planned, record.executed, record.failed, record.timeout) == (1, 0, 0, 1)
