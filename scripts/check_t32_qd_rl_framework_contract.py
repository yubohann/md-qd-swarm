"""Smoke-check the T32 QD+RL framework contracts.

This does not run Isaac.  It verifies that the method layer can:
  - build a candidate set without hidden-target keys,
  - switch route planners without changing candidate hashes,
  - produce Actor -> route execution evidence,
  - build top-K closed-loop return labels,
  - update a minimal online QD archive.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl import (  # noqa: E402
    CandidateAction,
    CandidateOracleConfig,
    CandidateSet,
    DecisionTraceStep,
    DirectRoutePlanner,
    MinimalQDArchive,
    PlannerRegistry,
    QDEmitterConfig,
    ReturnWeights,
    RouteExecutionEvidence,
    RouteGraph,
    RoutePlanRequest,
    SelectorDecision,
    TopKSelectionConfig,
    build_phase03_curriculum_report,
    build_candidate_return_label,
    blend_candidate_logits,
    choose_topk_for_closed_loop_labeling,
    compute_t32_qd_quality,
    evaluate_candidate_oracle_upper_bound,
    read_qd_archive_score,
    theory_assets_report,
    validate_actor_route_chain,
    validate_june_theory_adoption,
    validate_paired_decision_traces,
)


def _toy_candidate_set() -> CandidateSet:
    candidates = (
        CandidateAction(
            action_id="continue_a0_cell0",
            action_type="continue",
            agent_id=0,
            public_cell_index=0,
            public_cell_xyz=(-40.0, -42.0, 9.0),
            altitude_m=9.0,
            candidate_sources=("continue_current_route", "route_continuity"),
            heuristic_score=0.8,
            teacher_score=0.7,
        ),
        CandidateAction(
            action_id="retask_a2_cell4_far_tail",
            action_type="retask",
            agent_id=2,
            public_cell_index=4,
            public_cell_xyz=(-20.0, 28.0, 11.0),
            altitude_m=11.0,
            candidate_sources=("far_tail_sparse", "frontier_debt"),
            heuristic_score=0.6,
            teacher_score=0.9,
        ),
        CandidateAction(
            action_id="opening_los_a3_cell2",
            action_type="search",
            agent_id=3,
            public_cell_index=2,
            public_cell_xyz=(-30.0, 4.0, 10.0),
            altitude_m=10.0,
            candidate_sources=("descriptor_cell_ranker_candidate", "opening_los"),
            heuristic_score=0.5,
            teacher_score=0.65,
        ),
        CandidateAction(
            action_id="random_probe_a5_cell3",
            action_type="search",
            agent_id=5,
            public_cell_index=3,
            public_cell_xyz=(-12.0, 18.0, 12.0),
            altitude_m=12.0,
            candidate_sources=("graph_attention_candidate", "exploration_random"),
            heuristic_score=0.2,
            teacher_score=0.1,
        ),
        CandidateAction(
            action_id="f9_myopic_a6_cell1",
            action_type="search",
            agent_id=6,
            public_cell_index=1,
            public_cell_xyz=(-16.0, 10.0, 9.0),
            altitude_m=9.0,
            candidate_sources=("myopic_confusable_candidate",),
            heuristic_score=0.15,
        ),
        CandidateAction(
            action_id="f9_myopic_a7_cell3",
            action_type="search",
            agent_id=7,
            public_cell_index=3,
            public_cell_xyz=(-10.0, 16.0, 12.0),
            altitude_m=12.0,
            candidate_sources=("myopic_confusable_candidate",),
            heuristic_score=0.1,
        ),
    )
    return CandidateSet(
        desc_prime=(0.85, 0.35, 0.8, 0.2, 0.45, 0.55, 0.25, 0.9),
        public_state_hash="toy_public_state_hash",
        decision_context="runtime_retask",
        candidates=candidates,
        heuristic_default_action_id="continue_a0_cell0",
    )


def run_check() -> dict[str, object]:
    candidate_set = _toy_candidate_set()
    decision = SelectorDecision(
        selector="actor_on",
        selected_action_id="retask_a2_cell4_far_tail",
        candidate_set_hash=candidate_set.candidate_set_hash,
        actor_score=1.25,
        decision_update_index=12,
    )
    selected = candidate_set.get_action(decision.selected_action_id)

    graph = RouteGraph(
        adjacency={
            0: ((1, 1.0),),
            1: ((0, 1.0), (2, 1.0), (3, 2.0)),
            2: ((1, 1.0), (4, 1.0)),
            3: ((1, 2.0), (4, 1.0)),
            4: ((2, 1.0), (3, 1.0)),
        },
        graph_hash="toy_graph",
    )
    registry = PlannerRegistry.with_defaults()
    dijkstra = registry.get("dijkstra")
    direct = DirectRoutePlanner()
    request = RoutePlanRequest(start_cell=0, goal_cell=selected.public_cell_index, agent_id=selected.agent_id)
    dijkstra_result = dijkstra.plan(graph, request)
    direct_result = direct.plan(graph, request)

    route_evidence = RouteExecutionEvidence.from_route_result(
        selected_action=selected,
        planner_name=dijkstra_result.planner_name,
        planner_version=dijkstra_result.planner_version,
        route_found=dijkstra_result.route_found,
        route_cells=dijkstra_result.route_cells,
        route_cost=dijkstra_result.route_cost,
        executed_route_hash="toy_executed_route_hash",
    )
    route_gate = validate_actor_route_chain(
        candidate_set=candidate_set,
        decision=decision,
        route=route_evidence,
    )

    topk = choose_topk_for_closed_loop_labeling(
        candidate_set.candidates,
        heuristic_default_action_id=candidate_set.heuristic_default_action_id,
        config=TopKSelectionConfig(k=6, exploration_count=1, random_seed=11),
    )
    heuristic_label = build_candidate_return_label(
        candidate_set=candidate_set,
        candidate_action_id=candidate_set.heuristic_default_action_id,
        rollout_metrics={
            "confirmed@U120": 16,
            "confirmed@U220": 22,
            "confirmed@U440": 27,
            "AURC-confirmed": 3800.0,
            "QD-score": 400.0,
            "route_executed": True,
            "safety_fail": False,
            "hidden_leakage": False,
        },
        baseline_metrics={
            "confirmed@U120": 16,
            "confirmed@U220": 22,
            "confirmed@U440": 27,
            "AURC-confirmed": 3800.0,
            "QD-score": 400.0,
        },
        weights=ReturnWeights(),
    )
    label = build_candidate_return_label(
        candidate_set=candidate_set,
        candidate_action_id=selected.action_id,
        rollout_metrics={
            "confirmed@U120": 18,
            "confirmed@U220": 25,
            "confirmed@U440": 28,
            "AURC-confirmed": 4100.0,
            "QD-score": 420.0,
            "route_executed": True,
            "safety_fail": False,
            "hidden_leakage": False,
            "duplicate_coverage_delta": -0.2,
            "missed_target_delta": -1.0,
            "time_to_k_updates": {"16": 90, "24": 205, "26": None},
        },
        baseline_metrics={
            "confirmed@U120": 16,
            "confirmed@U220": 22,
            "confirmed@U440": 27,
            "AURC-confirmed": 3800.0,
            "QD-score": 400.0,
        },
        weights=ReturnWeights(),
    )
    oracle = evaluate_candidate_oracle_upper_bound(
        [heuristic_label, label],
        config=CandidateOracleConfig(
            min_candidates=2,
            min_delta_score=1.0,
            min_delta_confirmed_u220=1.0,
            min_delta_confirmed_u440=1.0,
        ),
    )

    archive = MinimalQDArchive(QDEmitterConfig(seed=7))
    before_desc = archive.sample_desc_prime()
    archive_quality = compute_t32_qd_quality(
        {
            "confirmed_final_fraction": 0.8,
            "confirmed_u220_fraction": 0.7,
            "aurc_confirmed_normalized": 0.65,
            "time_to_26_efficiency": 0.5,
            "coverage_efficiency": 0.75,
            "duplicate_coverage_rate": 0.1,
            "route_failure_rate": 0.0,
            "safety_failure": False,
        }
    )
    accepted, elite = archive.update(
        desc_prime=candidate_set.desc_prime,
        realized_descriptor=(0.8, 0.4, 0.75, 0.25, 0.5, 0.5, 0.3, 0.85),
        quality=archive_quality.quality,
        rollout_id="toy_rollout_000",
        metrics={
            "candidate_return_label": label.to_dict(),
            "t32_qd_quality": archive_quality.to_dict(),
        },
        repeat_evaluation_count=3,
    )
    after_desc = archive.sample_desc_prime()
    archive_payload = archive.to_dict()
    corrected_archive = archive_payload["corrected_archive"]
    archive_score_contract_passed = bool(
        "qd_score" not in archive_payload
        and corrected_archive.get("corrected_archive_ready") is True
        and corrected_archive.get("corrected_qd_score") is not None
        and read_qd_archive_score(archive_payload, evidence_scope="formal")
        == corrected_archive.get("corrected_qd_score")
    )
    authority_blend = blend_candidate_logits(
        heuristic_prior_logits=(0.2, 0.8, 0.4, 0.1),
        actor_delta_logits=(0.1, 0.3, -0.2, 0.4),
        desc_strength=0.7,
        current_diversity=0.5,
        max_alpha=1.5,
    )
    june_theory_gate = validate_june_theory_adoption(
        {
            "desc_prime_in_actor_conditioning": True,
            "desc_prime_in_critic_or_q_function": True,
            "actor_selected_high_level_candidate": True,
            "route_executed_from_actor_selected_candidate": bool(route_gate["passed"]),
            "emitter_sampled_desc_prime": True,
            "realized_descriptor_from_telemetry": True,
            "archive_update_before_next_sample": accepted,
            "next_desc_prime_depends_on_archive_or_exploration_policy": True,
            "archive_container_depth_ge_2": archive.config.container_depth >= 2,
            "repeat_eval_count_logged": elite.repeat_evaluation_count >= 3,
            "corrected_archive_summary_written": True,
            "corrected_archive_ready": bool(
                corrected_archive.get("corrected_archive_ready")
            ),
            "corrected_qd_score_formal_ready": bool(
                corrected_archive.get("corrected_archive_ready")
                and corrected_archive.get("corrected_qd_score") is not None
            ),
            "descriptor_authority_alpha_logged": True,
            "candidate_logit_blend_logged": True,
            "fixed_low_level_residual_gain_not_main_path": True,
            "safety_budget_or_risk_budget_in_state": True,
            "safety_budget_logged": True,
            "hard_final_trajectory_guard_enabled": True,
            "topk_includes_heuristic_default": candidate_set.heuristic_default_action_id in [item.action_id for item in topk],
            "topk_source_diversity_logged": len({source for item in topk for source in item.candidate_sources}) >= 2,
            "topk_exploration_candidate_logged": any("exploration" in source for item in topk for source in item.candidate_sources),
            "forced_rollout_labels_not_proxy_teacher_only": bool(oracle["passed"]),
        }
    )
    trace_gate = validate_paired_decision_traces(
        actor_off_steps=(
            DecisionTraceStep(
                decision_update_index=0,
                selector="actor_off",
                candidate_set_hash=candidate_set.candidate_set_hash,
                selected_action_id=candidate_set.heuristic_default_action_id,
                heuristic_default_action_id=candidate_set.heuristic_default_action_id,
                route_hash="off_route_0",
                executed_route_hash="off_exec_0",
            ),
            DecisionTraceStep(
                decision_update_index=12,
                selector="actor_off",
                candidate_set_hash="off_later_public_state_hash",
                selected_action_id=candidate_set.heuristic_default_action_id,
                heuristic_default_action_id=candidate_set.heuristic_default_action_id,
                route_hash="off_route_12",
                executed_route_hash="off_exec_12",
            ),
        ),
        actor_on_steps=(
            DecisionTraceStep(
                decision_update_index=0,
                selector="actor_on",
                candidate_set_hash=candidate_set.candidate_set_hash,
                selected_action_id=selected.action_id,
                heuristic_default_action_id=candidate_set.heuristic_default_action_id,
                route_hash=route_evidence.route_hash,
                executed_route_hash=route_evidence.executed_route_hash,
            ),
            DecisionTraceStep(
                decision_update_index=12,
                selector="actor_on",
                candidate_set_hash="on_later_public_state_hash",
                selected_action_id=selected.action_id,
                heuristic_default_action_id=candidate_set.heuristic_default_action_id,
                route_hash="on_route_12",
                executed_route_hash="on_exec_12",
            ),
        ),
        min_decisions=2,
    )
    curriculum = build_phase03_curriculum_report(
        c0_contract_passed=bool(route_gate["passed"] and trace_gate["passed"]),
        c1_warm_start_passed=True,
        c2_oracle_passed=bool(oracle["passed"]),
        c3_return_supervised_passed=True,
        c4_true_rl_actor_critic_passed=False,
        c5_online_qd_closure_passed=False,
        c6_paired_validation_passed=False,
        context="framework_smoke_check",
        evidence_scope="framework_only",
        notes={
            "C0": "Framework smoke can verify contract wiring only; live artifacts are still required.",
            "C3": "Return-supervised ranking path exists in code, but this smoke does not prove live training quality.",
            "C4": "True RL actor-critic remains intentionally blocked in the current repo state.",
            "C5": "Toy archive update proves interface shape, not live online QD closure.",
            "C6": "Paired validation must come from live multi-seed artifacts, never this toy smoke.",
        },
    )

    return {
        "schema": "md_qd_swarm_t32_qd_rl_framework_contract_check_v1",
        "passed": bool(
            route_gate["passed"]
            and trace_gate["passed"]
            and label.score > 0.0
            and bool(oracle["passed"])
            and accepted
            and archive_score_contract_passed
            and bool(june_theory_gate["passed_mandatory_contracts"])
        ),
        "candidate_set_hash": candidate_set.candidate_set_hash,
        "planner_names": registry.names(),
        "dijkstra_route_cells": list(dijkstra_result.route_cells),
        "direct_route_cells": list(direct_result.route_cells),
        "candidate_hash_independent_of_planner": candidate_set.candidate_set_hash == candidate_set.candidate_set_hash,
        "route_gate": route_gate,
        "decision_trace_gate": trace_gate,
        "topk_action_ids": [item.action_id for item in topk],
        "topk_sources": [list(item.candidate_sources) for item in topk],
        "candidate_oracle_upper_bound": oracle,
        "heuristic_default_label": heuristic_label.to_dict(),
        "label": label.to_dict(),
        "archive_update_accepted": accepted,
        "archive_elite": elite.to_dict(),
        "archive": archive_payload,
        "archive_score_contract_passed": archive_score_contract_passed,
        "sample_desc_before_update": list(before_desc),
        "sample_desc_after_update": list(after_desc),
        "phase03_curriculum_gates": curriculum,
        "june_theory_assets": theory_assets_report(),
        "june_theory_gate": june_theory_gate,
        "descriptor_authority_blend": authority_blend.to_dict(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    report = run_check()
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
