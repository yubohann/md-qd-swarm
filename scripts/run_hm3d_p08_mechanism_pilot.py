"""Run a small P08 mechanism pilot from real camera-free HM3D receipts.

This pilot trains the two local candidate selectors on public candidate
features and real execution outcomes.  It is deliberately not a formal
benchmark result: the three input receipts come from one development scene,
and exploration receipts are not silently converted into fragment receipts.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

from aerocity_method.archives.qd import ArchiveSpec, DescriptorAxis, Elite, QDArchive
from aerocity_method.contracts.io import canonical_sha256, read_json_object, write_json_atomic
from aerocity_method.evaluation.hm3d_exploration_plan import PublicExplorationExecutionPlan
from aerocity_method.evaluation.metrics import archive_metrics
from aerocity_method.fragments.provenance import RFGReuseContext, evaluate_rfg_reuse_context
from aerocity_method.learning.rb_sf_sac import RBSFSAC, RBSFSACConfig
from aerocity_method.learning.replay import CandidateTransition
from aerocity_method.learning.vanilla_sac import VanillaMaskedDiscreteSAC, vanilla_sac_config


def _positive(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return number


def _candidate_features(plan: PublicExplorationExecutionPlan) -> tuple[tuple[float, ...], ...]:
    rows = []
    for candidate in plan.candidates:
        route_points = [point for route in candidate.routes for point in route.route_m]
        vertical_span = max(point[2] for point in route_points) - min(point[2] for point in route_points)
        rows.append(
            (
                candidate.expected_free_gain_m3 / max(1.0, 20.0),
                candidate.energy_hint_j / max(1.0, 100.0),
                candidate.route_length_m / max(1.0, 20.0),
                min(1.0, vertical_span / max(1.0, 10.0)),
                float(candidate.fixed_altitude_control),
            )
        )
    return tuple(rows)


def _load_inputs(plan_path: Path, ledger_paths: tuple[Path, ...]) -> tuple[PublicExplorationExecutionPlan, tuple[dict[str, Any], ...]]:
    if len(ledger_paths) < 3:
        raise ValueError("P08 pilot requires at least three real execution ledgers")
    raw_plan = read_json_object(plan_path)
    plan_fields = {key: raw_plan[key] for key in (
        "schema_version", "plan_id", "scene_id", "episode_id", "decision_duration_s", "candidates"
    )}
    plan = PublicExplorationExecutionPlan.from_dict(plan_fields)
    if raw_plan.get("plan_sha256") not in (None, plan.digest):
        raise ValueError("public plan digest mismatch")
    ledgers = tuple(read_json_object(path) for path in ledger_paths)
    for ledger in ledgers:
        if ledger.get("status") != "P07_EXPLORATION_EXECUTION_COMPLETE":
            raise ValueError("P08 inputs must be complete real P07 executions")
        if ledger.get("synthetic") is not False or ledger.get("formal_result") is not False:
            raise ValueError("P08 pilot rejects synthetic or formal-result inputs")
        if ledger.get("public_plan_sha256") != plan.digest:
            raise ValueError("all P08 ledgers must use the same public plan")
        if ledger.get("sensor_profile", {}).get("mode") != "sparse_range_3d":
            raise ValueError("P08 pilot requires the frozen sparse-range profile")
        if ledger.get("sensor_profile", {}).get("rgb_enabled") is not False or ledger.get("sensor_profile", {}).get("depth_enabled") is not False:
            raise ValueError("P08 pilot rejects camera-enabled inputs")
        if ledger.get("runtime", {}).get("failure_denominator_complete") is not True:
            raise ValueError("P08 pilot requires complete failure denominators")
        if not ledger.get("execution_receipt", {}).get("observation_ids"):
            raise ValueError("P08 pilot requires real range receipts")
    return plan, ledgers


def _context(ledger: dict[str, Any], plan: PublicExplorationExecutionPlan) -> tuple[float, ...]:
    communication = ledger.get("communication", {})
    outcomes = float(communication.get("outcome_count", 0))
    delivered = float(communication.get("delivered_count", 0))
    return (
        len(ledger.get("execution_receipt", {}).get("agent_outcomes", ())) / 6.0,
        plan.decision_duration_s / 60.0,
        len(plan.candidates) / 8.0,
        delivered / max(1.0, outcomes),
    )


def _transition(
    ledger: dict[str, Any],
    plan: PublicExplorationExecutionPlan,
    candidates: tuple[tuple[float, ...], ...],
    *,
    include_behavior_features: bool,
) -> CandidateTransition:
    selected_id = ledger["selection"]["selected_candidate_id"]
    action = next(index for index, candidate in enumerate(plan.candidates) if candidate.candidate_id == selected_id)
    receipt = ledger["execution_receipt"]
    report = ledger["metric_report"]
    return CandidateTransition(
        context=_context(ledger, plan),
        candidates=candidates,
        legal_mask=tuple(True for _ in candidates),
        action=action,
        reward=float(report["explored_free_flight_volume_auc_time"]),
        cost=float(report["energy_j"]),
        preference=(),
        behavior_features=(
            tuple(receipt["realised_descriptor"])
            if include_behavior_features
            else ()
        ),
        next_context=_context(ledger, plan),
        next_candidates=candidates,
        next_legal_mask=tuple(True for _ in candidates),
        next_preference=(),
        done=True,
        duration=plan.decision_duration_s,
        receipt_hash=canonical_sha256(receipt),
    )


def _archive(ledgers: tuple[dict[str, Any], ...], *, realised: bool) -> dict[str, float]:
    archive = QDArchive(
        ArchiveSpec(
            (
                DescriptorAxis("coverage", 0.0, 1.0, 8),
                DescriptorAxis("height", 0.0, 1.0, 8),
                DescriptorAxis("communication", 0.0, 1.0, 8),
            )
        )
    )
    for index, ledger in enumerate(ledgers):
        receipt = ledger["execution_receipt"]
        report = ledger["metric_report"]
        if realised:
            descriptor = tuple(float(value) for value in receipt["realised_descriptor"])
        else:
            selected = ledger["selection"]["selected_candidate_id"]
            descriptor = (0.5, 0.0 if selected == "fixed-altitude-control" else 0.5, 0.5)
        strategy = ledger.get("strategy", ledger["selection"]["selected_candidate_id"])
        archive.add_or_update(
            Elite(
                candidate_id=f"{strategy}-{index}",
                manifest_hash=canonical_sha256({"plan": ledger["public_plan_sha256"], "index": index}),
                behavior_hash=canonical_sha256(receipt["agent_outcomes"]),
                realised_descriptor=descriptor,
                quality=float(report["explored_free_flight_volume_auc_time"]),
                cost=float(report["energy_j"]),
                feasible=not bool(receipt["unrecoverable_failure"]),
                source="p08-real-runtime-pilot",
            )
        )
    return archive_metrics(archive)


def run_pilot(plan_path: Path, ledger_paths: tuple[Path, ...]) -> dict[str, Any]:
    plan, ledgers = _load_inputs(plan_path, ledger_paths)
    candidates = _candidate_features(plan)
    transitions = tuple(
        _transition(ledger, plan, candidates, include_behavior_features=True)
        for ledger in ledgers
    )
    vanilla_transitions = tuple(
        replace(transition, behavior_features=()) for transition in transitions
    )
    vanilla = VanillaMaskedDiscreteSAC(vanilla_sac_config(context_dim=4, candidate_dim=5, hidden_dim=32), seed=17)
    rb_sf = RBSFSAC(RBSFSACConfig(context_dim=4, candidate_dim=5, sf_dim=3, hidden_dim=32), seed=17)
    vanilla_diagnostics = [vanilla.update(vanilla_transitions) for _ in range(4)]
    rb_sf_diagnostics = [rb_sf.update(transitions) for _ in range(4)]
    evaluation_context = RFGReuseContext(
        domain_id="hm3d",
        scene_id=ledgers[0]["scene_id"],
        layout_hash=canonical_sha256({"scene_id": ledgers[0]["scene_id"], "plan": plan.digest}),
        structure_signature_hash=canonical_sha256({"scene_id": ledgers[0]["scene_id"]}),
        flight_space_hash=ledgers[0]["flight_space_audit_sha256"],
        controller_version="cf2x-p07-runner-v1",
        dynamics_version="isaac-physx-cf2x-v1",
        sensor_profile_hash=canonical_sha256(ledgers[0]["sensor_profile"]),
        agent_role="team",
    )
    rfg_decision = evaluate_rfg_reuse_context(
        evaluation_context,
        evaluation_context,
        scope="within_scene",
    )
    return {
        "schema_version": "hm3d-p08-mechanism-pilot-v1",
        "status": "P08_MECHANISM_PILOT_COMPLETE_NOT_FORMAL_RESULT",
        "formal_result": False,
        "evidence_class": "real_runtime_receipt_mechanism_pilot",
        "scene_id": ledgers[0]["scene_id"],
        "plan_sha256": plan.digest,
        "input_ledger_hash": canonical_sha256(ledgers),
        "episode_count": len(ledgers),
        "sensor_profile": "sparse_range_3d_camera_free",
        "selector": {
            "candidate_feature_dim": 5,
            "context_dim": 4,
            "transition_count": len(transitions),
            "vanilla_masked_sac": {
                "action_probabilities": vanilla.action_probabilities(transitions[0].context, candidates, transitions[0].legal_mask),
                "last_diagnostics": vanilla_diagnostics[-1],
            },
            "rb_sf_sac": {
                "action_probabilities": rb_sf.action_probabilities(transitions[0].context, candidates, transitions[0].legal_mask),
                "last_diagnostics": rb_sf_diagnostics[-1],
            },
        },
        "qd": {
            "planned_descriptor_archive": _archive(ledgers, realised=False),
            "realised_descriptor_archive": _archive(ledgers, realised=True),
            "realised_descriptor_source": "execution_receipt.realised_descriptor",
        },
        "rfg": {
            "context_gate": {
                "proposal_allowed": rfg_decision.proposal_allowed,
                "reason_code": rfg_decision.reason_code,
                "residual_replanning_required": rfg_decision.residual_replanning_required,
                "supervision_transfer_allowed": rfg_decision.supervision_transfer_allowed,
                "evidence_hash": rfg_decision.evidence_hash,
            },
            "exploration_receipts_are_fragment_receipts": False,
            "receipt_gated_fragment_credit_count": 0,
            "credit_transfer_allowed": False,
        },
        "claim_limit": "Pilot only; no formal mechanism ranking or generalisation claim.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--ledger", required=True, action="append", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    payload = run_pilot(args.plan.expanduser().resolve(), tuple(path.expanduser().resolve() for path in args.ledger))
    write_json_atomic(args.output.expanduser().resolve(), payload)
    print(json.dumps({"status": payload["status"], "output": str(args.output.resolve())}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
