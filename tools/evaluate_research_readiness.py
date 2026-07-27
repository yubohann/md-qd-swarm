#!/usr/bin/env python3
"""Mechanically score executable readiness for the R5 research plan.

An item passes only when every registered adversarial test passes.  Missing
tests fail closed, which prevents a class name or planning document from being
counted as implementation evidence.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ReadinessItem:
    item_id: str
    description: str
    test_nodeids: tuple[str, ...]


ITEMS = (
    ReadinessItem(
        "project_backend_protocol",
        "project-owned native backend protocol",
        (
            "tests/test_native_backend.py::test_batch_protocol_reuses_one_session_and_writes_every_failure",
            "tests/test_native_backend.py::test_backend_refuses_success_without_verified_reset",
            "tests/test_native_backend.py::test_project_session_receives_verified_paths_and_preserves_failed_reset_evidence",
            "tests/test_native_backend.py::test_project_backend_cli_closes_a_real_coordinator_vertical_slice",
        ),
    ),
    ReadinessItem(
        "immutable_job_identity",
        "transitively bound immutable job identity",
        (
            "tests/test_experiment_coordinator.py::test_semantic_identity_is_derived_from_scientific_inputs",
            "tests/test_experiment_coordinator.py::test_result_rejects_semantic_and_runtime_chain_tampering",
            "tests/test_experiment_coordinator.py::test_result_cannot_rebind_same_job_id_to_changed_job_payload",
        ),
    ),
    ReadinessItem(
        "content_addressed_native_inputs",
        "native request binds and verifies every executable artifact",
        (
            "tests/test_native_backend.py::test_native_artifact_replacement_fails_before_reset",
            "tests/test_native_backend.py::test_legacy_scalar_job_is_not_native_executable",
            "tests/test_native_backend.py::test_policy_abi_and_candidate_config_change_native_method_identity",
        ),
    ),
    ReadinessItem(
        "fail_closed_backend",
        "backend launch and exit outcomes fail closed",
        (
            "tests/test_experiment_coordinator.py::test_nonzero_backend_exit_forces_failure_even_with_valid_result",
            "tests/test_experiment_coordinator.py::test_missing_backend_records_auditable_failure",
        ),
    ),
    ReadinessItem(
        "freeze_bound_queue_state",
        "queue state is bound to an experiment freeze",
        ("tests/test_experiment_runtime.py::test_queue_state_is_transitively_bound_to_freeze",),
    ),
    ReadinessItem(
        "auditable_failure_receipt",
        "failed jobs retain structured, hashed failure evidence",
        (
            "tests/test_experiment_coordinator.py::test_missing_backend_records_auditable_failure",
            "tests/test_experiment_coordinator.py::test_empty_failure_record_is_rejected",
        ),
    ),
    ReadinessItem(
        "private_public_process_boundary",
        "method/evaluator process boundary",
        (
            "tests/test_method_process_boundary.py::test_method_runs_in_a_distinct_public_only_process",
            "tests/test_method_process_boundary.py::test_private_or_oracle_fields_are_rejected_before_method_launch",
            "tests/test_method_process_boundary.py::test_method_environment_drops_evaluator_private_variables",
            "tests/test_repository_checker.py::test_method_boundary_rejects_private_import_routes",
        ),
    ),
    ReadinessItem(
        "applied_receipt_descriptor",
        "descriptor is derived from applied receipt evidence",
        (
            "tests/test_receipts.py::test_realized_descriptor_is_bound_to_applied_geometry",
            "tests/test_receipts.py::test_project_outcome_rejects_receipt_without_realized_descriptor_evidence",
        ),
    ),
    ReadinessItem(
        "realised_archive",
        "archive update consumes a bound physical receipt",
        (
            "tests/test_qdr.py::test_qdr_updates_realized_archive_from_bound_physical_receipt",
        ),
    ),
    ReadinessItem(
        "q0_q1_isolation",
        "Q0 cannot update or reuse QD archive state",
        (
            "tests/test_qdr.py::test_factor_arms_disable_their_respective_state_updates",
            "tests/test_candidates.py::test_q0_candidate_pool_ignores_archive_input",
        ),
    ),
    ReadinessItem(
        "cumulative_public_search_progress",
        "anonymous cumulative coverage, confirmation and fleet progress",
        (
            "tests/test_episode_progress.py::test_episode_progress_counts_only_incremental_anonymous_confirmations",
            "tests/test_neural_selector.py::test_public_context_encodes_cumulative_progress_without_target_ids",
        ),
    ),
    ReadinessItem(
        "neural_realised_archive_isolation",
        "Q1 neural policy consumes realised archive state while Q0 remains isolated",
        (
            "tests/test_neural_selector.py::test_realized_archive_changes_q1_policy_inputs_and_q0_is_isolated",
        ),
    ),
    ReadinessItem(
        "r0_r1_isolation",
        "R0 cannot update or reuse learned selector state",
        ("tests/test_qdr.py::test_factor_arms_disable_their_respective_state_updates",),
    ),
    ReadinessItem(
        "toy_rb_sf_sac_causal_learning",
        "toy RB-SF-SAC causal learning",
        (
            "tests/test_rb_sf_sac.py::test_toy_receipts_change_actor_and_learn_optimal_action_across_three_seeds",
            "tests/test_rb_sf_sac.py::test_realized_behavior_successor_feature_changes_policy_without_task_reward",
            "tests/test_rb_sf_sac.py::test_cost_critic_and_hard_mask_reject_high_reward_unsafe_action",
            "tests/test_neural_selector.py::test_native_style_receipts_change_the_next_applied_route",
        ),
    ),
    ReadinessItem(
        "isolated_online_update_lineage",
        "receipt-grounded process update changes the next joint route",
        (
            "tests/test_method_process_boundary.py::test_public_receipt_update_emits_loadable_child_checkpoint",
            "tests/test_method_process_boundary.py::test_public_update_rejects_rebound_receipt",
            "tests/test_method_process_boundary.py::test_episode_one_receipt_changes_episode_two_joint_route",
            "tests/test_native_artifacts.py::test_pair_previous_resolves_child_without_mutating_logical_queue",
            "tests/test_native_artifacts.py::test_pair_previous_rejects_replaced_update_request",
            "tests/test_native_artifacts.py::test_pair_previous_rejects_replaced_predecessor_request",
            "tests/test_native_artifacts.py::test_pair_previous_rejects_replaced_predecessor_result",
            "tests/test_native_artifacts.py::test_pair_previous_rejects_update_result_for_another_request",
            "tests/test_native_artifacts.py::test_pair_previous_rejects_child_with_wrong_parent",
            "tests/test_native_artifacts.py::test_pair_previous_rejects_checkpoint_path_escape",
        ),
    ),
    ReadinessItem(
        "complete_rolling_episode",
        "rolling execution cannot promote a two-horizon prefix or forced-return search",
        (
            "tests/test_rolling_horizon.py::test_prefix_limit_is_explicitly_nonterminal_and_cannot_claim_performance",
            "tests/test_rolling_horizon.py::test_full_episode_continues_past_two_horizons_when_budget_and_routes_remain",
            "tests/test_rolling_horizon.py::test_episode_receipt_binds_all_horizons_and_cumulative_n4_n5",
            "tests/test_local_belief.py::test_rolling_frontier_endpoint_advances_without_forced_horizon_return",
            "tests/test_native_cf2x.py::test_native_online_update_physically_executes_the_followup_token",
        ),
    ),
    ReadinessItem(
        "matched_budget_strong_comparator",
        "receipt-backed executable matched-budget strong comparator",
        (
            "tests/test_probabilistic_frontier.py::test_dpgmm_frontier_policy_is_deterministic_and_responds_to_information_gain",
            "tests/test_probabilistic_frontier.py::test_dpgmm_comparator_uses_common_admission_token_and_receipt_chain",
        ),
    ),
)


def _run_item(repo_root: Path, item: ReadinessItem) -> dict[str, object]:
    result = asdict(item)
    if not item.test_nodeids:
        result.update(
            passed=False,
            reason="no_executable_admission_test_registered",
            returncode=None,
        )
        return result
    command = [sys.executable, "-m", "pytest", *item.test_nodeids, "-q"]
    process = subprocess.run(
        command,
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )
    output = "\n".join(part.strip() for part in (process.stdout, process.stderr) if part.strip())
    result.update(
        passed=process.returncode == 0,
        reason="tests_passed" if process.returncode == 0 else "admission_test_failed",
        returncode=process.returncode,
        output=output[-4000:],
    )
    return result


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    results = [_run_item(repo_root, item) for item in ITEMS]
    score = sum(bool(item["passed"]) for item in results)
    report = {
        "schema": "md-qd-swarm.r5-research-readiness",
        "metric_value": score,
        "target": len(ITEMS),
        "code_contract_ready": score == len(ITEMS),
        "formal_experiment_ready": False,
        "ready": False,
        "formal_blockers": (
            "native_applied_route_camera_contact_executor",
            "formal_native_n1",
            "bounded_native_n2",
            "native_n3_n5_vertical_slice",
            "native_realised_qd",
            "native_multi_seed_rl_admission",
        ),
        "items": results,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
