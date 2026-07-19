"""Focused CPU smoke for the corrected coupled high-level QD+RL core."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.qdr_high_level_core import (  # noqa: E402
    CandidateHeadroomRecord,
    CoupledQDRCore,
    DescriptorExecutionRecord,
    PublicContext,
    PublicFeatureABI,
    QDRCoreError,
    QDRVariant,
    REAL_ROLLOUT_SOURCE,
    RealRolloutEvidence,
    ResourceContract,
    RouteCandidate,
    admit_candidate_headroom,
    audit_descriptor_execution,
    audit_route_descriptor_catalogue,
)
from method.t32_qd_rl.qdr_forward_authority import (  # noqa: E402
    load_fast_qdr_forward_authority,
)


def sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def make_candidate(
    index: int,
    *,
    action_id: str | None = None,
    correlated: bool = False,
    route_sha256: str | None = None,
    emitter_kind: str = "static_catalogue",
    parent_route_sha256: str = "",
    emission_request_sha256: str = "",
    tokens: tuple[str, ...] | None = None,
) -> RouteCandidate:
    x_level = index % 4
    y_level = x_level if correlated else index // 4
    spatial = 0.16 + 0.18 * x_level
    efficiency = 0.18 + 0.26 * y_level
    components = {
        "altitude_coverage": spatial,
        "spatial_dispersion": spatial,
        "team_nonoverlap": efficiency,
        "workload_balance": efficiency,
        "route_time_efficiency": efficiency,
    }
    return RouteCandidate(
        action_id=action_id or f"static_{index:02d}",
        route_sha256=route_sha256 or sha(f"route-{index}"),
        descriptor=(spatial, efficiency),
        descriptor_components=components,
        public_action_features={
            "public_volume_coverage": 0.22 + 0.04 * index,
            "predicted_route_time_efficiency": efficiency,
            "predicted_team_nonoverlap": efficiency,
            "predicted_workload_balance": 0.95 - 0.03 * (index % 4),
        },
        public_route_tokens=tokens or (f"vp-{index}-a", f"vp-{index}-b"),
        safe_route_proof_sha256=sha(f"safe-proof-{index}"),
        emitter_kind=emitter_kind,
        parent_route_sha256=parent_route_sha256,
        emission_request_sha256=emission_request_sha256,
    )


def expect_failure(callback, expected_text: str) -> None:
    try:
        callback()
    except QDRCoreError as exc:
        if expected_text not in str(exc):
            raise AssertionError(f"unexpected failure: {exc}") from exc
    else:
        raise AssertionError("expected QDRCoreError")


def evidence_for(
    decision,
    candidate: RouteCandidate,
    *,
    reward: float,
    source_contract: str = REAL_ROLLOUT_SOURCE,
    scientific_eligibility: bool = True,
) -> RealRolloutEvidence:
    return RealRolloutEvidence(
        decision_id=decision.decision_id,
        decision_phase=decision.decision_phase,
        action_id=candidate.action_id,
        selected_route_sha256=candidate.route_sha256,
        executed_route_sha256=candidate.route_sha256,
        route_lineage_sha256=sha(f"lineage-{candidate.route_sha256}"),
        artifact_sha256=sha(f"artifact-{decision.decision_id}"),
        source_contract=source_contract,
        execution_segment_complete=True,
        execution_valid=True,
        scientific_eligibility=scientific_eligibility,
        incremental_normalized_confirmed_auc=reward,
        realized_descriptor=candidate.descriptor,
        realized_descriptor_trace_sha256=sha(f"descriptor-trace-{candidate.route_sha256}"),
        admission_sha256=sha("execution-admission"),
    )


def run(output: Path) -> dict:
    machine_authority = load_fast_qdr_forward_authority()
    machine_authority.require_prephysics_compatibility()
    abi = PublicFeatureABI.freeze(
        context_feature_names=(
            "public_fleet_pose_summary",
            "public_executed_volume_ratio",
            "public_remaining_route_budget",
            "public_safety_state",
        ),
        action_feature_names=(
            "public_volume_coverage",
            "predicted_route_time_efficiency",
            "predicted_team_nonoverlap",
            "predicted_workload_balance",
        ),
    )
    resource = ResourceContract()
    phase0 = PublicContext(
        context_id="city_lite_final_single_start",
        source_sha256=sha("public-context-source"),
        decision_phase=0,
        features={
            "public_fleet_pose_summary": 0.30,
            "public_executed_volume_ratio": 0.00,
            "public_remaining_route_budget": 1.00,
            "public_safety_state": 1.00,
        },
    )
    phase1 = PublicContext(
        context_id="city_lite_final_single_start",
        source_sha256=sha("public-context-source"),
        decision_phase=1,
        features={
            "public_fleet_pose_summary": 0.42,
            "public_executed_volume_ratio": 0.33,
            "public_remaining_route_budget": 0.66,
            "public_safety_state": 1.00,
        },
    )
    candidates = tuple(make_candidate(index) for index in range(12))
    variants = {variant.variant_id: variant for variant in QDRVariant.factorial()}

    expect_failure(
        lambda: PublicFeatureABI.freeze(
            context_feature_names=("hidden_target_count",),
            action_feature_names=("public_volume_coverage",),
        ),
        "not public",
    )
    expect_failure(
        lambda: CoupledQDRCore(feature_abi=abi, resource_contract=resource).ask(
            context=PublicContext(
                context_id="bad",
                source_sha256=sha("bad-context"),
                decision_phase=0,
                features={
                    "public_fleet_pose_summary": 0.3,
                    "public_executed_volume_ratio": 0.0,
                    "public_remaining_route_budget": 1.0,
                    "public_extra_unfrozen_feature": 1.0,
                },
            ),
            candidates=candidates,
            variant=variants["Q0R0"],
            deterministic=True,
        ),
        "features differ from frozen ABI",
    )

    core = CoupledQDRCore(feature_abi=abi, resource_contract=resource, seed=20260719)
    q0r0 = core.ask(context=phase0, candidates=candidates, variant=variants["Q0R0"], deterministic=True)
    q0r1 = core.ask(context=phase0, candidates=candidates, variant=variants["Q0R1"], deterministic=True)
    q1r0 = core.ask(context=phase0, candidates=candidates, variant=variants["Q1R0"], deterministic=True)
    q1r1 = core.ask(context=phase0, candidates=candidates, variant=variants["Q1R1"], deterministic=True)
    assert q0r0.slate_route_sha256s == q0r1.slate_route_sha256s
    assert q1r0.slate_route_sha256s == q1r1.slate_route_sha256s
    for decision in (q0r0, q0r1, q1r0, q1r1):
        del core.pending[decision.decision_id]

    actor_before_probe = core.ask(
        context=phase0, candidates=candidates, variant=variants["Q0R1"], deterministic=True
    )
    del core.pending[actor_before_probe.decision_id]
    core._actor_weights["action:public_volume_coverage"] = -10.0
    first = core.ask(context=phase0, candidates=candidates, variant=variants["Q1R1"], deterministic=True)
    actor_before = core.actor_sha256
    archive_before = core.archive_sha256
    selected = next(row for row in candidates if row.route_sha256 == first.selected_route_sha256)
    expect_failure(
        lambda: core.tell(
            evidence_for(
                first,
                selected,
                reward=0.72,
                source_contract="integration_rehearsal_only",
                scientific_eligibility=False,
            )
        ),
        "not the final real-execution contract",
    )
    receipt = core.tell(evidence_for(first, selected, reward=0.72))
    assert receipt.actor_updated and receipt.archive_updated
    assert core.actor_sha256 != actor_before and core.archive_sha256 != archive_before

    actor_after_probe = core.ask(
        context=phase0, candidates=candidates, variant=variants["Q0R1"], deterministic=True
    )
    assert actor_after_probe.slate_sha256 == actor_before_probe.slate_sha256
    assert actor_after_probe.action_probabilities != actor_before_probe.action_probabilities
    del core.pending[actor_after_probe.decision_id]

    second = core.ask(context=phase0, candidates=candidates, variant=variants["Q1R1"], deterministic=True)
    assert second.generation == 1
    assert second.slate_sha256 != q1r1.slate_sha256
    del core.pending[second.decision_id]

    def public_safety_repair(request) -> RouteCandidate:
        return make_candidate(
            13,
            action_id="emitted_phase0_route",
            route_sha256=sha("emitted-route-phase0"),
            emitter_kind="archive_mutation",
            parent_route_sha256=request.parent_route_sha256,
            emission_request_sha256=request.request_sha256,
            tokens=(request.parent_route_tokens[1], "vp-public-repaired"),
        )

    emitted = core.emit_from_archive(
        decision_phase=0,
        repair_callback=public_safety_repair,
        known_route_hashes=tuple(row.route_sha256 for row in candidates),
    )
    assert emitted.route_sha256 not in {row.route_sha256 for row in candidates}
    emitted_decision = core.ask(
        context=phase0,
        candidates=candidates,
        variant=variants["Q1R1"],
        deterministic=True,
        require_emitted_execution=True,
    )
    assert emitted_decision.selected_route_sha256 == emitted.route_sha256
    emitted_receipt = core.tell(evidence_for(emitted_decision, emitted, reward=0.61))
    assert emitted_receipt.archive_updated

    phase1_qd = core.ask(context=phase1, candidates=candidates, variant=variants["Q1R0"], deterministic=True)
    assert emitted.route_sha256 not in phase1_qd.slate_route_sha256s
    del core.pending[phase1_qd.decision_id]

    descriptor_audit = audit_route_descriptor_catalogue(candidates)
    assert descriptor_audit.passed
    correlated_audit = audit_route_descriptor_catalogue(
        tuple(make_candidate(index, correlated=True) for index in range(12))
    )
    assert not correlated_audit.passed and correlated_audit.high_correlation
    descriptor_execution = audit_descriptor_execution(
        candidates=candidates,
        records=tuple(
            DescriptorExecutionRecord(
                route_sha256=candidates[index].route_sha256,
                executed_route_sha256=candidates[index].route_sha256,
                realized_descriptor=candidates[index].descriptor,
                realized_descriptor_trace_sha256=sha(f"realized-{index}"),
                planner_guard_trace_sha256=sha(f"planner-guard-{index}"),
                execution_valid=True,
            )
            for index in (0, 1, 4, 5)
        ),
    )
    assert descriptor_execution.passed

    headroom_records = tuple(
        CandidateHeadroomRecord(
            action_id=candidates[index].action_id,
            route_sha256=candidates[index].route_sha256,
            executed_route_sha256=candidates[index].route_sha256,
            route_lineage_sha256=sha(f"headroom-lineage-{index}"),
            artifact_sha256=sha(f"headroom-artifact-{index}"),
            artifact_class="headroom_pilot_real",
            source_contract=REAL_ROLLOUT_SOURCE,
            execution_valid=True,
            candidate_return=(0.12, 0.27, 0.18, 0.41)[index],
            deterministic_public_scorer_return=(0.16, 0.16, 0.20, 0.31)[index],
        )
        for index in range(4)
    )
    headroom = admit_candidate_headroom(headroom_records)
    assert headroom.passed
    expect_failure(
        lambda: CandidateHeadroomRecord(
            action_id="rehearsal",
            route_sha256=sha("rehearsal-route"),
            executed_route_sha256=sha("rehearsal-route"),
            route_lineage_sha256=sha("rehearsal-lineage"),
            artifact_sha256=sha("rehearsal-artifact"),
            artifact_class="integration_rehearsal",
            source_contract=REAL_ROLLOUT_SOURCE,
            execution_valid=True,
            candidate_return=0.9,
            deterministic_public_scorer_return=0.0,
        ),
        "not a real pilot",
    )

    with TemporaryDirectory() as tmp:
        checkpoint = core.save_checkpoint(Path(tmp) / "qdr_checkpoint.json")
        restored = CoupledQDRCore.load_checkpoint(checkpoint)
        assert restored.actor_sha256 == core.actor_sha256
        assert restored.archive_sha256 == core.archive_sha256
        original = core.ask(context=phase0, candidates=candidates, variant=variants["Q1R1"], deterministic=True)
        reloaded = restored.ask(context=phase0, candidates=candidates, variant=variants["Q1R1"], deterministic=True)
        assert original.action_probabilities == reloaded.action_probabilities
        assert original.selected_route_sha256 == reloaded.selected_route_sha256

    resource_hashes = set()
    for variant in variants.values():
        variant_core = CoupledQDRCore(feature_abi=abi, resource_contract=resource, seed=9)
        decision = variant_core.ask(context=phase0, candidates=candidates, variant=variant, deterministic=True)
        resource_hashes.add(decision.resource_contract_sha256)
    assert resource_hashes == {resource.contract_sha256}

    report = {
        "schema": "md_qd_swarm_high_level_qdr_core_smoke_v2",
        "pass": True,
        "synthetic_values_are_training_ineligible": True,
        "checks": {
            "public_feature_allowlist_rejects_hidden_or_extra_fields": True,
            "u100_has_three_frozen_macro_decisions": resource.macro_decision_boundaries == (0, 34, 67),
            "q0_variants_share_static_catalogue": q0r0.slate_route_sha256s == q0r1.slate_route_sha256s,
            "q1_variants_share_archive_emitter_slate": q1r0.slate_route_sha256s == q1r1.slate_route_sha256s,
            "rehearsal_evidence_is_rejected_by_tell": True,
            "real_q1r1_tell_changes_actor_and_archive": receipt.actor_updated and receipt.archive_updated,
            "next_qd_ask_depends_on_archive": second.slate_sha256 != q1r1.slate_sha256,
            "emitter_produces_and_executes_novel_route": emitted_receipt.archive_updated,
            "phase_stratification_blocks_phase0_elite_from_phase1_slate": emitted.route_sha256 not in phase1_qd.slate_route_sha256s,
            "descriptor_catalogue_detects_diversity_and_correlation": descriptor_audit.passed and not correlated_audit.passed,
            "descriptor_execution_chain_is_intact": descriptor_execution.passed,
            "headroom_gate_requires_real_nontrivial_pilot": headroom.passed,
            "machine_authority_matches_core_and_forward_plan": True,
            "checkpoint_reload_preserves_policy_and_archive": True,
            "all_factorial_variants_share_resource_contract": len(resource_hashes) == 1,
        },
        "actor_sha256": core.actor_sha256,
        "archive_sha256": core.archive_sha256,
        "resource_contract_sha256": resource.contract_sha256,
        "descriptor_pearson_correlation": descriptor_audit.pearson_correlation,
        "headroom_record_count": headroom.record_count,
        "machine_authority_task_id": machine_authority.task_id,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "debug" / "t32_qdr_high_level_core_smoke_20260719_002" / "report.json",
    )
    args = parser.parse_args()
    print(json.dumps(run(args.output), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
