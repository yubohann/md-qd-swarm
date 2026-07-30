"""Evaluator-side feasibility bracket for the C2 geometry-search task.

This module decides whether a fixed C2 task is useful *before* any QD+RL
training starts.  It consumes aggregates only: no target position, target ID,
sensor pose, or source-observation lineage may enter its input artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aerocity_method.adapters.c2 import C2Protocol
from aerocity_method.adapters.c2_target_task_contract import C2TargetSearchContract
from aerocity_method.contracts.io import (
    finite_number,
    read_json_object,
    require_identifier,
    require_sha256,
)
from aerocity_method.contracts.privacy import PublicBoundaryError, walk_public_payload

C2_FEASIBILITY_BRACKET_SCHEMA_VERSION = "c2-feasibility-bracket-v1"
C2_FEASIBILITY_RUN_SCHEMA_VERSION = "c2-feasibility-run-v1"
_RUN_KINDS = frozenset({"native_frontier", "public_sweep", "evaluator_oracle"})
_PUBLIC_RUN_KINDS = frozenset({"native_frontier", "public_sweep"})


def _require_exact_fields(payload: dict[str, Any], expected: set[str], label: str) -> None:
    if set(payload) != expected:
        raise ValueError(f"{label} fields mismatch")


def _positive_int(value: Any, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _unit_interval(value: Any, label: str) -> float:
    value = finite_number(value, label)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{label} must lie in [0, 1]")
    return value


@dataclass(frozen=True, slots=True)
class C2FeasibilityRunSlot:
    run_id: str
    run_kind: str
    target_visibility: str
    result_path: str

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> C2FeasibilityRunSlot:
        _require_exact_fields(
            payload,
            {"run_id", "run_kind", "target_visibility", "result_path"},
            "C2 feasibility run slot",
        )
        run_id = require_identifier(str(payload["run_id"]), "C2 feasibility run_id")
        run_kind = str(payload["run_kind"])
        if run_kind not in _RUN_KINDS:
            raise ValueError("C2 feasibility run_kind is unsupported")
        visibility = str(payload["target_visibility"])
        expected_visibility = "public_only" if run_kind in _PUBLIC_RUN_KINDS else "evaluator_only"
        if visibility != expected_visibility:
            raise ValueError("C2 feasibility run visibility does not match its role")
        result_path = str(payload["result_path"])
        if not result_path or Path(result_path).is_absolute():
            raise ValueError("C2 feasibility result_path must be a non-empty relative path")
        return cls(run_id, run_kind, visibility, result_path)


@dataclass(frozen=True, slots=True)
class C2FeasibilityThresholds:
    min_valid_targets: int
    min_oracle_final_recall: float
    min_public_baseline_final_recall: float
    max_public_baseline_final_recall: float
    min_oracle_advantage: float

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> C2FeasibilityThresholds:
        _require_exact_fields(
            payload,
            {
                "min_valid_targets",
                "min_oracle_final_recall",
                "min_public_baseline_final_recall",
                "max_public_baseline_final_recall",
                "min_oracle_advantage",
            },
            "C2 feasibility thresholds",
        )
        result = cls(
            min_valid_targets=_positive_int(payload["min_valid_targets"], "min_valid_targets"),
            min_oracle_final_recall=_unit_interval(
                payload["min_oracle_final_recall"], "min_oracle_final_recall"
            ),
            min_public_baseline_final_recall=_unit_interval(
                payload["min_public_baseline_final_recall"],
                "min_public_baseline_final_recall",
            ),
            max_public_baseline_final_recall=_unit_interval(
                payload["max_public_baseline_final_recall"],
                "max_public_baseline_final_recall",
            ),
            min_oracle_advantage=_unit_interval(
                payload["min_oracle_advantage"], "min_oracle_advantage"
            ),
        )
        if result.min_public_baseline_final_recall > result.max_public_baseline_final_recall:
            raise ValueError("C2 public baseline feasibility interval is inverted")
        return result


@dataclass(frozen=True, slots=True)
class C2FeasibilityPolicy:
    policy_id: str
    public_context: dict[str, Any]
    slots: tuple[C2FeasibilityRunSlot, ...]
    thresholds: C2FeasibilityThresholds
    protocol_path: str
    observation_contract_path: str
    claim_limit: str

    @classmethod
    def load(cls, root: Path, config_path: Path) -> C2FeasibilityPolicy:
        payload = read_json_object(config_path)
        _require_exact_fields(
            payload,
            {
                "schema_version",
                "benchmark_id",
                "policy_id",
                "protocol_path",
                "observation_contract_path",
                "public_context",
                "run_slots",
                "thresholds",
                "claim_limit",
            },
            "C2 feasibility policy",
        )
        if payload["schema_version"] != C2_FEASIBILITY_BRACKET_SCHEMA_VERSION:
            raise ValueError("C2 feasibility policy schema mismatch")
        if payload["benchmark_id"] != "C2-Explorer-MARSIM":
            raise ValueError("C2 feasibility policy benchmark mismatch")
        policy_id = require_identifier(str(payload["policy_id"]), "C2 feasibility policy_id")
        context = payload["public_context"]
        if not isinstance(context, dict):
            raise ValueError("C2 feasibility public_context must be an object")
        _require_exact_fields(
            context,
            {
                "scene_id",
                "agent_count",
                "initial_positions",
                "evaluation_horizon_seconds",
                "quadrotor_execution",
            },
            "C2 feasibility public_context",
        )
        require_identifier(str(context["scene_id"]), "C2 feasibility scene_id")
        _positive_int(context["agent_count"], "C2 feasibility agent_count")
        positions = context["initial_positions"]
        if not isinstance(positions, list) or len(positions) != context["agent_count"]:
            raise ValueError("C2 feasibility initial_positions must match agent_count")
        for index, position in enumerate(positions):
            if not isinstance(position, list) or len(position) != 3:
                raise ValueError("C2 feasibility initial_positions must contain xyz triples")
            for axis, value in enumerate(position):
                finite_number(value, f"initial_positions[{index}][{axis}]")
        horizon = finite_number(
            context["evaluation_horizon_seconds"], "evaluation_horizon_seconds"
        )
        if horizon <= 0.0:
            raise ValueError("C2 feasibility evaluation_horizon_seconds must be positive")
        if context["quadrotor_execution"] != "upstream_marsim_pid_and_dynamics":
            raise ValueError("C2 feasibility requires upstream MARSIM quadrotor execution")
        walk_public_payload(context)

        slots_raw = payload["run_slots"]
        if not isinstance(slots_raw, list):
            raise ValueError("C2 feasibility run_slots must be a list")
        slots = tuple(C2FeasibilityRunSlot.from_dict(row) for row in slots_raw)
        if len(slots) != 3 or {slot.run_kind for slot in slots} != _RUN_KINDS:
            raise ValueError("C2 feasibility policy requires exactly three distinct run roles")
        if len({slot.run_id for slot in slots}) != len(slots):
            raise ValueError("C2 feasibility run IDs must be unique")
        thresholds_raw = payload["thresholds"]
        if not isinstance(thresholds_raw, dict):
            raise ValueError("C2 feasibility thresholds must be an object")
        protocol_path = str(payload["protocol_path"])
        contract_path = str(payload["observation_contract_path"])
        if not protocol_path or not contract_path:
            raise ValueError("C2 feasibility contract paths must be non-empty")
        protocol = C2Protocol.load(root / protocol_path)
        registered_scenes = {
            scene for _, scenes in protocol.scene_splits for scene in scenes
        }
        if context["scene_id"] not in registered_scenes:
            raise ValueError("C2 feasibility scene is absent from the registered protocol")
        C2TargetSearchContract.load(root / contract_path)
        claim_limit = str(payload["claim_limit"])
        if not claim_limit.strip():
            raise ValueError("C2 feasibility claim_limit must be non-empty")
        return cls(
            policy_id=policy_id,
            public_context=context,
            slots=slots,
            thresholds=C2FeasibilityThresholds.from_dict(thresholds_raw),
            protocol_path=protocol_path,
            observation_contract_path=contract_path,
            claim_limit=claim_limit,
        )


@dataclass(frozen=True, slots=True)
class C2FeasibilityRun:
    run_id: str
    run_kind: str
    target_visibility: str
    evaluator_manifest_hash: str
    valid_target_count: int
    final_confirmed_recall: float
    confirmed_recall_auc: float
    runtime_witness_count: int
    opportunity_status: str
    status: str

    @classmethod
    def from_dict(cls, payload: dict[str, Any], policy: C2FeasibilityPolicy) -> C2FeasibilityRun:
        _require_exact_fields(
            payload,
            {
                "schema_version",
                "benchmark_id",
                "policy_id",
                "run_id",
                "run_kind",
                "target_visibility",
                "public_context",
                "runtime_observation",
                "opportunity_audit",
                "confirmed_recall",
                "status",
                "claim_limit",
            },
            "C2 feasibility run",
        )
        if payload["schema_version"] != C2_FEASIBILITY_RUN_SCHEMA_VERSION:
            raise ValueError("C2 feasibility run schema mismatch")
        if payload["benchmark_id"] != "C2-Explorer-MARSIM":
            raise ValueError("C2 feasibility run benchmark mismatch")
        if payload["policy_id"] != policy.policy_id:
            raise ValueError("C2 feasibility run policy ID mismatch")
        if payload["public_context"] != policy.public_context:
            raise ValueError("C2 feasibility run public context mismatch")
        run_id = require_identifier(str(payload["run_id"]), "C2 feasibility run_id")
        run_kind = str(payload["run_kind"])
        visibility = str(payload["target_visibility"])
        slot = next((row for row in policy.slots if row.run_id == run_id), None)
        if slot is None or slot.run_kind != run_kind or slot.target_visibility != visibility:
            raise ValueError("C2 feasibility run does not match a pre-registered slot")
        runtime = payload["runtime_observation"]
        opportunity = payload["opportunity_audit"]
        recall = payload["confirmed_recall"]
        if not all(isinstance(row, dict) for row in (runtime, opportunity, recall)):
            raise ValueError("C2 feasibility aggregates must be objects")
        try:
            walk_public_payload(runtime)
            walk_public_payload(opportunity)
            walk_public_payload(recall)
        except PublicBoundaryError as exc:
            raise ValueError("C2 feasibility aggregate violates the public boundary") from exc
        # ``OpportunityAudit.status`` is NOT_READY when a valid public
        # trajectory simply yields no legal target opportunity.  That is a
        # meaningful low-scoring baseline outcome, not invalid evidence.  The
        # fail-closed condition is an input/lineage error, which must remain
        # rejected here.
        if payload["status"] != "PASS":
            raise ValueError("C2 feasibility run status is not passed")
        if opportunity.get("input_errors"):
            raise ValueError("C2 feasibility opportunity lineage contains input errors")
        if not isinstance(opportunity.get("structurally_legal_targets"), int):
            raise ValueError("C2 feasibility opportunity denominator is missing")
        if runtime.get("status") != "PASS":
            raise ValueError("C2 feasibility runtime observation is not passed")
        witness_count = _positive_int(
            runtime.get("accepted_witness_count"), "accepted_witness_count"
        )
        manifest = require_sha256(
            str(recall.get("evaluator_manifest_hash")), "evaluator_manifest_hash"
        )
        if opportunity.get("evaluator_manifest_hash") != manifest:
            raise ValueError("C2 feasibility opportunity and score hashes differ")
        valid_count = _positive_int(recall.get("valid_target_count"), "valid_target_count")
        if opportunity.get("structurally_legal_targets") != valid_count:
            raise ValueError("C2 feasibility legal target count differs from the score denominator")
        final_recall = _unit_interval(
            recall.get("final_confirmed_recall"), "final_confirmed_recall"
        )
        auc = _unit_interval(recall.get("confirmed_recall_auc"), "confirmed_recall_auc")
        if recall.get("evaluation_horizon_seconds") != policy.public_context[
            "evaluation_horizon_seconds"
        ]:
            raise ValueError("C2 feasibility evaluation horizon mismatch")
        if not str(payload["claim_limit"]).strip():
            raise ValueError("C2 feasibility run claim_limit must be non-empty")
        return cls(
            run_id=run_id,
            run_kind=run_kind,
            target_visibility=visibility,
            evaluator_manifest_hash=manifest,
            valid_target_count=valid_count,
            final_confirmed_recall=final_recall,
            confirmed_recall_auc=auc,
            runtime_witness_count=witness_count,
            opportunity_status=str(opportunity["status"]),
            status=str(payload["status"]),
        )

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "run_kind": self.run_kind,
            "target_visibility": self.target_visibility,
            "evaluator_manifest_hash": self.evaluator_manifest_hash,
            "valid_target_count": self.valid_target_count,
            "final_confirmed_recall": self.final_confirmed_recall,
            "confirmed_recall_auc": self.confirmed_recall_auc,
            "runtime_witness_count": self.runtime_witness_count,
            "opportunity_status": self.opportunity_status,
            "status": self.status,
        }


def audit_c2_feasibility_bracket(root: Path, config_path: Path) -> dict[str, Any]:
    """Audit the three pre-registered runs without treating a missing row as zero."""

    root = root.resolve()
    policy = C2FeasibilityPolicy.load(root, config_path)
    rows: list[C2FeasibilityRun] = []
    errors: list[str] = []
    for slot in policy.slots:
        result_path = root / slot.result_path
        if not result_path.is_file():
            errors.append(f"RESULT_MISSING:{slot.run_id}")
            continue
        try:
            rows.append(C2FeasibilityRun.from_dict(read_json_object(result_path), policy))
        except (ValueError, OSError) as exc:
            errors.append(f"RESULT_INVALID:{slot.run_id}:{type(exc).__name__}")

    by_kind = {row.run_kind: row for row in rows}
    if len({row.evaluator_manifest_hash for row in rows}) > 1:
        errors.append("EVALUATOR_MANIFEST_HASH_MISMATCH")
    if len({row.valid_target_count for row in rows}) > 1:
        errors.append("SCORE_DENOMINATOR_MISMATCH")
    if rows and any(
        row.valid_target_count < policy.thresholds.min_valid_targets for row in rows
    ):
        errors.append("INSUFFICIENT_VALID_TARGETS")
    native = by_kind.get("native_frontier")
    sweep = by_kind.get("public_sweep")
    oracle = by_kind.get("evaluator_oracle")
    public_scores = [row.final_confirmed_recall for row in (native, sweep) if row is not None]
    best_public = max(public_scores) if public_scores else None
    if (
        oracle is not None
        and oracle.final_confirmed_recall < policy.thresholds.min_oracle_final_recall
    ):
        errors.append("ORACLE_FLOOR_NOT_MET")
    if best_public is not None:
        if best_public < policy.thresholds.min_public_baseline_final_recall:
            errors.append("PUBLIC_BASELINE_FLOOR_NOT_MET")
        if best_public > policy.thresholds.max_public_baseline_final_recall:
            errors.append("PUBLIC_BASELINE_CEILING_EXCEEDED")
    if oracle is not None and best_public is not None:
        if oracle.final_confirmed_recall - best_public < policy.thresholds.min_oracle_advantage:
            errors.append("ORACLE_ADVANTAGE_NOT_MET")
        if oracle.final_confirmed_recall + 1e-12 < best_public:
            errors.append("ORACLE_BELOW_PUBLIC_BASELINE")

    status = "PASS" if len(rows) == len(policy.slots) and not errors else "NOT_READY"
    return {
        "schema_version": C2_FEASIBILITY_BRACKET_SCHEMA_VERSION,
        "benchmark_id": "C2-Explorer-MARSIM",
        "policy_id": policy.policy_id,
        "status": status,
        "public_context": policy.public_context,
        "thresholds": {
            "min_valid_targets": policy.thresholds.min_valid_targets,
            "min_oracle_final_recall": policy.thresholds.min_oracle_final_recall,
            "min_public_baseline_final_recall": policy.thresholds.min_public_baseline_final_recall,
            "max_public_baseline_final_recall": policy.thresholds.max_public_baseline_final_recall,
            "min_oracle_advantage": policy.thresholds.min_oracle_advantage,
        },
        "run_results": [row.to_public_dict() for row in sorted(rows, key=lambda row: row.run_id)],
        "errors": sorted(set(errors)),
        "claim_limit": (
            "Task feasibility bracket only. It is not a QD+RL/RFG result and does not admit "
            "C2 as a final benchmark until overlay, baseline matrix, and failure denominator "
            "gates are independently closed. "
            + policy.claim_limit
        ),
    }
