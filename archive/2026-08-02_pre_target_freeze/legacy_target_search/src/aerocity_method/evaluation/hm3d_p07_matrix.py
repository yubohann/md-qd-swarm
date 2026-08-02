"""Fail-closed assembly of real HM3D P07 task-validity pilot evidence.

The Isaac worker owns target truth and writes only a narrow aggregate score.
This module consumes those immutable per-method records, proves that the
methods saw the same private task and public candidate authority, and produces
a *pilot* artifact.  It intentionally cannot assert that P07 is closed: one
decision per method is useful for integration debugging, not a task-validity
claim or a baseline ranking.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from aerocity_method.contracts.io import canonical_sha256, finite_number, require_identifier
from aerocity_method.evaluation.hm3d_communication_contract import (
    HM3DCommunicationContract,
)
from aerocity_method.evaluation.hm3d_preflight import PRIMARY_METRIC, TASK_VALIDITY_METHODS

P07_MATRIX_PILOT_SCHEMA_VERSION = "hm3d-p07-task-validity-pilot-v1"
_RAW_SCHEMA_VERSION = "hm3d-p07-physx-execution-smoke-v2"
_COMPLETE_STATUS = "P07_EXECUTION_SMOKE_COMPLETE"
_FORBIDDEN_PRIVATE_KEYS = frozenset(
    {
        "target_id",
        "target_ids",
        "target_position",
        "target_positions",
        "normal",
        "normals",
        "triangle_id",
        "triangle_ids",
        "source_observation_id",
        "source_observation_ids",
    }
)


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{name} must be a SHA-256 digest")
    int(value, 16)
    return value


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _unit_interval(value: Any, name: str) -> float:
    resolved = finite_number(value, name)
    if not 0.0 <= resolved <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return resolved


def _assert_private_aggregate(value: Any, path: str = "evaluator_private_task_probe") -> None:
    """Reject accidental serialization of evaluator-private target geometry."""

    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} has a non-string key")
            if key.casefold() in _FORBIDDEN_PRIVATE_KEYS:
                raise ValueError(f"{path} serializes forbidden evaluator-private field {key}")
            _assert_private_aggregate(child, f"{path}.{key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, child in enumerate(value):
            _assert_private_aggregate(child, f"{path}[{index}]")


@dataclass(frozen=True, slots=True)
class P07ProbeRecord:
    """The non-sensitive identity, denominator and score from one Isaac worker."""

    method_id: str
    raw_record_sha256: str
    partition: str
    scene_id: str
    public_episode_id: str
    public_context_hash: str
    public_candidate_pool_hash: str
    evaluator_manifest_hash: str
    task_recipe_hash: str
    target_denominator: int
    fleet_size: int
    action_budget_s: float
    candidate_limit: int
    physics_dt_s: float
    receipt_time_tolerance_s: float
    communication_contract_sha256: str
    communication_mode: str
    relay_total_step_count: int
    relay_connected_step_count: int
    relay_connected_step_fraction: float
    delivered_recipient_count: int
    expected_recipient_outcomes: int
    communication_contract_passed: bool
    planned: int
    executed: int
    failed: int
    timeout: int
    oom: int
    other_failed: int
    confirmed_recall_auc_time: float
    final_confirmed_recall: float
    reads_private_truth: bool
    oracle_only: bool
    ranked: bool
    fragment_counts: tuple[tuple[str, int], ...]

    def __post_init__(self) -> None:
        require_identifier(self.method_id, "method_id")
        _sha(self.raw_record_sha256, "raw_record_sha256")
        if self.partition not in {"train", "validation"}:
            raise ValueError("P07 pilot may only use train or validation")
        for name in (
            "scene_id",
            "public_episode_id",
            "public_context_hash",
            "public_candidate_pool_hash",
            "evaluator_manifest_hash",
            "task_recipe_hash",
        ):
            value = getattr(self, name)
            if name.endswith("hash"):
                _sha(value, name)
            else:
                require_identifier(value, name)
        _integer(self.target_denominator, "target_denominator", minimum=1)
        _integer(self.fleet_size, "fleet_size", minimum=1)
        _integer(self.candidate_limit, "candidate_limit", minimum=self.fleet_size)
        for name in ("action_budget_s", "physics_dt_s"):
            if finite_number(getattr(self, name), name) <= 0.0:
                raise ValueError(f"{name} must be positive")
        if finite_number(self.receipt_time_tolerance_s, "receipt_time_tolerance_s") < 0.0:
            raise ValueError("receipt_time_tolerance_s must be non-negative")
        _sha(self.communication_contract_sha256, "communication_contract_sha256")
        if self.communication_mode not in {
            "intermittent_rendezvous",
            "continuous_relay",
            "disconnected_stress",
        }:
            raise ValueError("unsupported communication mode")
        relay_total = _integer(
            self.relay_total_step_count, "relay_total_step_count", minimum=1
        )
        relay_connected = _integer(
            self.relay_connected_step_count, "relay_connected_step_count"
        )
        if relay_connected > relay_total:
            raise ValueError("relay connected steps exceed total steps")
        relay_fraction = _unit_interval(
            self.relay_connected_step_fraction, "relay_connected_step_fraction"
        )
        if abs(relay_fraction - relay_connected / relay_total) > 1.0e-12:
            raise ValueError("relay connected fraction disagrees with raw counts")
        delivered = _integer(self.delivered_recipient_count, "delivered_recipient_count")
        expected = _integer(
            self.expected_recipient_outcomes, "expected_recipient_outcomes", minimum=1
        )
        if delivered > expected:
            raise ValueError("delivered recipients exceed expected recipients")
        if not isinstance(self.communication_contract_passed, bool):
            raise ValueError("communication_contract_passed must be boolean")
        counts = {
            name: _integer(getattr(self, name), name)
            for name in ("planned", "executed", "failed", "timeout", "oom", "other_failed")
        }
        if counts["planned"] != 1 or sum(counts[name] for name in counts if name != "planned") != 1:
            raise ValueError("a P07 probe must contribute exactly one complete episode denominator")
        _unit_interval(self.confirmed_recall_auc_time, "confirmed_recall_auc_time")
        _unit_interval(self.final_confirmed_recall, "final_confirmed_recall")
        oracle = self.method_id == "evaluator_oracle"
        if self.reads_private_truth is not oracle or self.oracle_only is not oracle:
            raise ValueError("only evaluator_oracle may read private truth")
        if self.ranked is oracle:
            raise ValueError("evaluator_oracle must remain unranked")
        counts_tuple = tuple(self.fragment_counts)
        if not counts_tuple or any(
            not isinstance(name, str) or _integer(value, f"fragment_counts.{name}") < 0
            for name, value in counts_tuple
        ):
            raise ValueError("fragment_counts must be a non-empty non-negative summary")
        object.__setattr__(self, "fragment_counts", counts_tuple)

    @classmethod
    def from_raw(cls, method_id: str, payload: Mapping[str, Any]) -> P07ProbeRecord:
        """Parse one immutable Isaac worker result without target-truth access."""

        require_identifier(method_id, "method_id")
        if payload.get("schema_version") != _RAW_SCHEMA_VERSION:
            raise ValueError("P07 probe schema mismatch")
        if payload.get("synthetic") is not False or payload.get("formal_result") is not False:
            raise ValueError("P07 pilot requires a non-synthetic non-formal worker record")
        if payload.get("p07_task_validity_closed") is not False:
            raise ValueError("worker records may not close P07 directly")
        if payload.get("strategy") != method_id:
            raise ValueError("probe method_id differs from the worker strategy")
        public_context = _mapping(payload.get("public_context"), "public_context")
        public_context_hash = _sha(payload.get("public_context_hash"), "public_context_hash")
        if canonical_sha256(public_context) != public_context_hash:
            raise ValueError("public context payload does not match public_context_hash")
        raw_hash = payload.get("runtime_record_sha256")
        _sha(raw_hash, "runtime_record_sha256")
        hash_payload = dict(payload)
        hash_payload.pop("runtime_record_sha256", None)
        if canonical_sha256(hash_payload) != raw_hash:
            raise ValueError("P07 worker record SHA-256 does not match its contents")
        if payload.get("status") != _COMPLETE_STATUS:
            raise ValueError("a failed Isaac worker is not a scoreable P07 task probe")
        communication_contract_payload = _mapping(
            payload.get("communication_contract"), "communication_contract"
        )
        communication_contract = HM3DCommunicationContract(communication_contract_payload)
        communication_contract_sha256 = _sha(
            payload.get("communication_contract_sha256"), "communication_contract_sha256"
        )
        if communication_contract.digest != communication_contract_sha256:
            raise ValueError("communication contract payload does not match its SHA-256")
        engineering = _mapping(payload.get("engineering_debug"), "engineering_debug")
        engineering_execution = _mapping(
            engineering.get("execution"), "engineering_debug.execution"
        )
        communication_audit = communication_contract.audit_worker_evidence(
            _mapping(
                engineering_execution.get("communication"),
                "engineering_debug.execution.communication",
            ),
            _mapping(
                engineering_execution.get("message_delivery"),
                "engineering_debug.execution.message_delivery",
            ),
        )
        serialized_communication_audit = _mapping(
            payload.get("communication_contract_audit"), "communication_contract_audit"
        )
        if canonical_sha256(communication_audit) != canonical_sha256(
            serialized_communication_audit
        ):
            raise ValueError("communication audit does not match raw worker evidence")
        if communication_audit["passed"] is not True:
            raise ValueError("worker record fails its frozen communication contract")
        private = _mapping(
            payload.get("evaluator_private_task_probe"), "evaluator_private_task_probe"
        )
        _assert_private_aggregate(private)
        if private.get("status") != "P07_PRIVATE_EPISODE_PROBE_COMPLETE":
            raise ValueError("P07 worker lacks a completed evaluator-private task probe")
        if private.get("selection_after_task_freeze") is not True:
            raise ValueError("strategy selection must occur after the evaluator task is frozen")
        generation = _mapping(private.get("target_generation"), "target_generation")
        score = _mapping(private.get("score"), "score")
        evaluator_manifest_hash = _sha(
            score.get("evaluator_manifest_hash"), "score.evaluator_manifest_hash"
        )
        if generation.get("evaluator_manifest_hash") != evaluator_manifest_hash:
            raise ValueError("target generation and score disagree on evaluator task identity")
        target_denominator = _integer(
            score.get("target_denominator"), "score.target_denominator", minimum=1
        )
        generated_denominator = _integer(
            generation.get("target_denominator"), "generation.target_denominator", minimum=1
        )
        if generated_denominator != target_denominator:
            raise ValueError("target generation and score disagree on denominator")
        execution = _mapping(payload.get("execution"), "execution")
        provenance = execution.get("provenance")
        if not isinstance(provenance, list):
            raise ValueError("execution provenance must be a list")
        reason_codes = {
            str(_mapping(item, "execution.provenance item").get("reason_code", ""))
            for item in provenance
        }
        collision_count = _integer(execution.get("collision_count"), "execution.collision_count")
        out_of_bounds_count = _integer(
            execution.get("out_of_bounds_count"), "execution.out_of_bounds_count"
        )
        failed_fragments = _integer(
            execution.get("failed_fragment_count"), "execution.failed_fragment_count"
        )
        has_non_timeout_failure = failed_fragments and "TRANSIT_TIMEOUT" not in reason_codes
        if collision_count or out_of_bounds_count or has_non_timeout_failure:
            outcome = (0, 1, 0, 0, 0)
        elif "TRANSIT_TIMEOUT" in reason_codes:
            outcome = (0, 0, 1, 0, 0)
        else:
            outcome = (1, 0, 0, 0, 0)
        return cls(
            method_id=method_id,
            raw_record_sha256=raw_hash,
            partition=str(payload.get("selection_partition")),
            scene_id=str(payload.get("scene_id")),
            public_episode_id=str(payload.get("public_episode_id")),
            public_context_hash=public_context_hash,
            public_candidate_pool_hash=str(payload.get("public_candidate_pool_hash")),
            evaluator_manifest_hash=evaluator_manifest_hash,
            task_recipe_hash=_sha(private.get("task_recipe_hash"), "task_recipe_hash"),
            target_denominator=target_denominator,
            fleet_size=_integer(payload.get("fleet_size"), "fleet_size", minimum=1),
            action_budget_s=finite_number(payload.get("action_budget_s"), "action_budget_s"),
            candidate_limit=_integer(payload.get("candidate_limit"), "candidate_limit", minimum=1),
            physics_dt_s=finite_number(payload.get("physics_dt_s"), "physics_dt_s"),
            receipt_time_tolerance_s=finite_number(
                payload.get("receipt_time_tolerance_s"), "receipt_time_tolerance_s"
            ),
            communication_contract_sha256=communication_contract_sha256,
            communication_mode=str(communication_audit["mode"]),
            relay_total_step_count=_integer(
                communication_audit["relay_total_step_count"], "relay_total_step_count", minimum=1
            ),
            relay_connected_step_count=_integer(
                communication_audit["relay_connected_step_count"],
                "relay_connected_step_count",
            ),
            relay_connected_step_fraction=_unit_interval(
                communication_audit["relay_connected_step_fraction"],
                "relay_connected_step_fraction",
            ),
            delivered_recipient_count=_integer(
                communication_audit["delivered_recipient_count"],
                "delivered_recipient_count",
            ),
            expected_recipient_outcomes=_integer(
                communication_audit["expected_recipient_outcomes"],
                "expected_recipient_outcomes",
                minimum=1,
            ),
            communication_contract_passed=True,
            planned=1,
            executed=outcome[0],
            failed=outcome[1],
            timeout=outcome[2],
            oom=outcome[3],
            other_failed=outcome[4],
            confirmed_recall_auc_time=_unit_interval(
                score.get("confirmed_recall_auc_time"), "score.confirmed_recall_auc_time"
            ),
            final_confirmed_recall=(
                _integer(score.get("confirmed_target_count"), "score.confirmed_target_count")
                / target_denominator
            ),
            reads_private_truth=method_id == "evaluator_oracle",
            oracle_only=method_id == "evaluator_oracle",
            ranked=method_id != "evaluator_oracle",
            fragment_counts=(
                ("planned_fragments", len(provenance)),
                (
                    "executed_fragments",
                    _integer(
                        execution.get("executed_fragment_count"),
                        "execution.executed_fragment_count",
                    ),
                ),
                ("failed_fragments", failed_fragments),
                (
                    "reusable_fragments",
                    _integer(
                        execution.get("reusable_fragment_count"),
                        "execution.reusable_fragment_count",
                    ),
                ),
            ),
        )

    def to_preflight_row(
        self, *, budget_sha256: str, sensor_profile_sha256: str
    ) -> dict[str, object]:
        return {
            "method_id": self.method_id,
            "deployed": True,
            "reads_private_truth": self.reads_private_truth,
            "oracle_only": self.oracle_only,
            "ranked": self.ranked,
            "budget_sha256": _sha(budget_sha256, "budget_sha256"),
            "sensor_profile_sha256": _sha(sensor_profile_sha256, "sensor_profile_sha256"),
            "communication_contract_sha256": self.communication_contract_sha256,
            "communication_contract_passed": self.communication_contract_passed,
            "relay_connected_step_fraction": self.relay_connected_step_fraction,
            "delivered_recipient_fraction": (
                self.delivered_recipient_count / self.expected_recipient_outcomes
            ),
            "planned": self.planned,
            "executed": self.executed,
            "failed": self.failed,
            "timeout": self.timeout,
            "oom": self.oom,
            "other_failed": self.other_failed,
            "confirmed_recall_auc_time": self.confirmed_recall_auc_time,
            "final_confirmed_recall": self.final_confirmed_recall,
        }

    def public_diagnostics(self) -> dict[str, object]:
        return {
            "method_id": self.method_id,
            "raw_record_sha256": self.raw_record_sha256,
            "fragment_counts": dict(self.fragment_counts),
            "communication_mode": self.communication_mode,
            "relay_total_step_count": self.relay_total_step_count,
            "relay_connected_step_count": self.relay_connected_step_count,
            "delivered_recipient_count": self.delivered_recipient_count,
            "expected_recipient_outcomes": self.expected_recipient_outcomes,
        }


def assemble_p07_task_validity_pilot(
    probes: Sequence[P07ProbeRecord],
    *,
    matrix_run_id: str,
    sensor_profile_sha256: str,
    communication_contract_sha256: str,
) -> dict[str, object]:
    """Assemble a non-closing P07 pilot only when every comparison is paired."""

    require_identifier(matrix_run_id, "matrix_run_id")
    sensor_hash = _sha(sensor_profile_sha256, "sensor_profile_sha256")
    communication_hash = _sha(communication_contract_sha256, "communication_contract_sha256")
    rows = tuple(probes)
    by_method = {row.method_id: row for row in rows}
    if len(by_method) != len(rows) or tuple(by_method) != TASK_VALIDITY_METHODS:
        raise ValueError("P07 pilot requires each frozen method exactly once and in frozen order")
    pairing_fields = (
        "partition",
        "scene_id",
        "public_episode_id",
        "public_context_hash",
        "public_candidate_pool_hash",
        "evaluator_manifest_hash",
        "task_recipe_hash",
        "target_denominator",
        "fleet_size",
        "action_budget_s",
        "candidate_limit",
        "physics_dt_s",
        "receipt_time_tolerance_s",
        "communication_contract_sha256",
        "communication_mode",
    )
    anchor = rows[0]
    for row in rows[1:]:
        drift = [name for name in pairing_fields if getattr(row, name) != getattr(anchor, name)]
        if drift:
            raise ValueError(f"P07 pilot is not a paired task matrix; drifted={drift}")
    if anchor.communication_contract_sha256 != communication_hash:
        raise ValueError(
            "P07 assembler communication hash differs from the worker-bound contract"
        )
    budget_payload = {
        "fleet_size": anchor.fleet_size,
        "action_budget_s": anchor.action_budget_s,
        "candidate_limit": anchor.candidate_limit,
        "physics_dt_s": anchor.physics_dt_s,
        "receipt_time_tolerance_s": anchor.receipt_time_tolerance_s,
        "sensor_profile_sha256": sensor_hash,
        "communication_contract_sha256": communication_hash,
    }
    budget_sha256 = canonical_sha256(budget_payload)
    preflight_payload = {
        "evidence_class": "real_runtime_measurement",
        "runtime_run_id": matrix_run_id,
        "runtime_command_sha256": canonical_sha256(
            {
                "matrix_run_id": matrix_run_id,
                "raw_record_sha256": [row.raw_record_sha256 for row in rows],
            }
        ),
        "partition": anchor.partition,
        "budget_sha256": budget_sha256,
        "sensor_profile_sha256": sensor_hash,
        "primary_metric": PRIMARY_METRIC,
        "rows": [
            row.to_preflight_row(
                budget_sha256=budget_sha256, sensor_profile_sha256=sensor_hash
            )
            for row in rows
        ],
        # One matched decision is an integration pilot only. A later P07 admission
        # must aggregate pre-registered independent episodes before this can turn true.
        "task_validity_passed": False,
    }
    return {
        "schema_version": P07_MATRIX_PILOT_SCHEMA_VERSION,
        "status": "P07_TASK_VALIDITY_PILOT_COMPLETE",
        "synthetic": False,
        "formal_result": False,
        "p07_task_validity_closed": False,
        "claim_limit": (
            "One paired real-runtime task pilot. It checks P07 integration and denominators, "
            "but cannot close P07, rank a baseline, or authorize P08/P09/formal training."
        ),
        "matrix_identity": {
            "matrix_run_id": matrix_run_id,
            "scene_id": anchor.scene_id,
            "partition": anchor.partition,
            "public_episode_id": anchor.public_episode_id,
            "public_context_hash": anchor.public_context_hash,
            "public_candidate_pool_hash": anchor.public_candidate_pool_hash,
            "evaluator_manifest_hash": anchor.evaluator_manifest_hash,
            "task_recipe_hash": anchor.task_recipe_hash,
            "target_denominator": anchor.target_denominator,
        },
        "budget_contract": {**budget_payload, "budget_sha256": budget_sha256},
        "preflight_payload_candidate": preflight_payload,
        "raw_probe_diagnostics": [row.public_diagnostics() for row in rows],
    }


__all__ = [
    "P07_MATRIX_PILOT_SCHEMA_VERSION",
    "P07ProbeRecord",
    "assemble_p07_task_validity_pilot",
]
