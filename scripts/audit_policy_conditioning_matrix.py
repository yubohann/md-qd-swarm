"""Create the cross-benchmark policy-conditioning audit matrix.

The matrix answers one paper-critical question for every platform row:
does desc_prime/gene condition behavior generation, or only a goal/reward/archive
side channel?  It also records current gate limits so an interface pass is not
mistaken for paper-ready evidence.
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.policy_conditioning_contract import PolicyConditioningEvidence, contract_manifest  # noqa: E402


OUTPUT_DIR = ROOT / "paper_notes" / "policy_conditioning_audit_matrix_20260627"
E0_GATE = ROOT / "paper_notes" / "s4_s5_opq_executor_interface_e0_20260627" / "gate_decision.json"
ESCENE_GATE = ROOT / "paper_notes" / "s4_s5_scene_render_rule_qa_20260627" / "gate_decision.json"
E2_NOUSD_GATE = ROOT / "paper_notes" / "s4_s5_e2_descriptor_live_smoke_nousd_20260627" / "gate_decision.json"
E2_USD_FAIL_GATE = ROOT / "paper_notes" / "s4_s5_e2_descriptor_live_smoke_usd_fail_20260627" / "gate_decision.json"
E2_USD_REPAIR_GATE = (
    ROOT / "paper_notes" / "s4_s5_e2_descriptor_live_smoke_usd_repair_20260627" / "gate_decision.json"
)
E2_USD_NODYNAMIC_GATE = (
    ROOT / "paper_notes" / "s4_s5_e2_descriptor_live_smoke_usd_nodynamic_20260627" / "gate_decision.json"
)
E3_SMALL_GATE = ROOT / "paper_notes" / "s4_s5_e3_small_gate_20260627" / "gate_decision.json"
E4_S5_PREP_GATE = (
    ROOT / "paper_notes" / "s4_s5_e4_s5_stress_transfer_prep_20260627" / "gate_decision.json"
)
E4S_SCENE_SCORING_GATE = (
    ROOT
    / "paper_notes"
    / "s4_s5_e4s_scene_specific_s5_scoring_permission_20260627"
    / "gate_decision.json"
)
E4T_SCENE_TASK_TEMPLATE_GATE = (
    ROOT
    / "paper_notes"
    / "s4_s5_e4t_formation_step12_targetmap_20260627"
    / "gate_decision.json"
)
E4U_INTERNAL_SCENE_TASK_GATE = (
    ROOT
    / "paper_notes"
    / "s4_s5_e4u_descriptor_internal_scene_task_command_gate_20260627"
    / "gate_decision.json"
)
E4X_SCENE_TASK_WARMSTART_LIVE_GATE = (
    ROOT
    / "paper_notes"
    / "s4_s5_e4x_scene_task_warmstart_target_direction_limiter_live_gate_20260627"
    / "gate_decision.json"
)
E4Y_FORMAL_BASELINE_FAIRNESS_PREP_GATE = (
    ROOT
    / "paper_notes"
    / "s4_s5_e4y_formal_baseline_fairness_prep_20260627"
    / "gate_decision.json"
)
E4Z_FORMAL_VOLUME_FREEZE_GATE = (
    ROOT
    / "paper_notes"
    / "s4_s5_e4z_formal_volume_freeze_20260627"
    / "gate_decision.json"
)
E5A_FORMAL_SEED_BASELINE_FREEZE_GATE = (
    ROOT
    / "paper_notes"
    / "s4_s5_e5a_formal_seed_baseline_freeze_20260627"
    / "gate_decision.json"
)
E5B_FORMAL_COMMAND_SMOKE_GATE = (
    ROOT
    / "paper_notes"
    / "s4_s5_e5b_formal_command_smoke_20260627"
    / "gate_decision.json"
)
E5C_FORMAL_COMMAND_SMOKE_ABLATION_ORACLE_GATE = (
    ROOT
    / "paper_notes"
    / "s4_s5_e5c_formal_command_smoke_ablation_oracle_20260627"
    / "gate_decision.json"
)
E5D_STRONG_REFERENCE_COMMAND_SMOKE_GATE = (
    ROOT
    / "paper_notes"
    / "s4_s5_e5d_strong_reference_command_smoke_20260628"
    / "gate_decision.json"
)
QDAX_PATCH343 = (
    ROOT
    / "paper_notes"
    / "swevo_reference_pack_2026-06-23"
    / "qdax_brax_gymnasium_qdrl_adapter_2026-06-24"
    / "debug"
    / "patch343_qdax_equal_budget_summary_2026-06-25"
    / "patch343_qdax_equal_budget_summary.json"
)
QDAX_Q0_Q1_GATE = ROOT / "paper_notes" / "qdax_brax_q0_q1_descriptor_actor_20260627" / "gate_decision.json"
QDAX_Q1_REPORT = (
    ROOT / "paper_notes" / "qdax_brax_q0_q1_descriptor_actor_20260627" / "q1_descriptor_actor_interface_report.json"
)
QDAX_Q2_GATE = ROOT / "paper_notes" / "qdax_brax_q2_descriptor_actor_small_20260627" / "q2_descriptor_actor_gate_decision.json"
QDAX_Q2R_GATE = (
    ROOT
    / "paper_notes"
    / "qdax_brax_q2r_descriptor_landing_repair_20260627"
    / "q2r_descriptor_landing_gate_decision.json"
)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def _claim_role_for_row(row: dict[str, Any]) -> str:
    platform = str(row.get("platform", ""))
    if platform == "IsaacLab_S4_S5_E0_executor":
        if row.get("direct_policy_authority") and row.get("details", {}).get("e4x_scene_task_warmstart_live_gate_status") == "pass":
            return "s4_s5_e4x_learned_scene_task_warmstart_diagnostic_evidence"
        if row.get("direct_policy_authority") and row.get("details", {}).get("e4u_internal_scene_task_gate_status") == "pass":
            return "s4_s5_e4u_descriptor_internal_scene_task_command_diagnostic_evidence"
        if row.get("direct_policy_authority") and row.get("details", {}).get("e4t_scene_task_template_gate_status") == "pass":
            return "s4_s5_e4t_scene_task_template_diagnostic_evidence"
        if row.get("direct_policy_authority") and row.get("details", {}).get("e4s_scene_scoring_gate_status") == "pass":
            return "s4_s5_e4s_scene_specific_scoring_diagnostic_evidence"
        if row.get("direct_policy_authority") and row.get("details", {}).get("e4_s5_prep_gate_status") == "pass":
            return "s4_s5_e4_s5_prep_downgraded_proxy_evidence"
        if row.get("direct_policy_authority") and row.get("details", {}).get("e3_small_gate_status") == "pass":
            return "s4_s5_e3_small_gate_downgraded_candidate_evidence"
        if row.get("direct_policy_authority") and row.get("details", {}).get("e_scene_gate_status") == "pass":
            return "s4_s5_candidate_method_evidence_after_scene_gate_before_e3"
        return "executor_interface_survival_only_until_e_scene_and_e2_e5"
    if platform == "QDax_Brax_descriptor_actor_Q1":
        if row.get("direct_policy_authority"):
            return "qdax_brax_descriptor_actor_support_only_until_q2_q3"
        return "support_only_pending_q0_q1_interface_audit"
    if platform == "MARVEL_OPQ_boundary":
        return "official_2d_boundary_and_design_source_only"
    return str(row.get("allowed_claim_role", "diagnostic_or_appendix_only"))


def _build_rows() -> list[dict[str, Any]]:
    e0 = _read_json(E0_GATE)
    escene = _read_json(ESCENE_GATE)
    e2_nousd = _read_json(E2_NOUSD_GATE)
    e2_usd_fail = _read_json(E2_USD_FAIL_GATE)
    e2_usd_repair = _read_json(E2_USD_REPAIR_GATE)
    e2_usd_nodynamic = _read_json(E2_USD_NODYNAMIC_GATE)
    e3_small = _read_json(E3_SMALL_GATE)
    e4_s5_prep = _read_json(E4_S5_PREP_GATE)
    e4s_scene_scoring = _read_json(E4S_SCENE_SCORING_GATE)
    e4t_scene_task_template = _read_json(E4T_SCENE_TASK_TEMPLATE_GATE)
    e4u_internal_scene_task = _read_json(E4U_INTERNAL_SCENE_TASK_GATE)
    e4x_scene_task_warmstart_live = _read_json(E4X_SCENE_TASK_WARMSTART_LIVE_GATE)
    e4y_formal_baseline_fairness_prep = _read_json(E4Y_FORMAL_BASELINE_FAIRNESS_PREP_GATE)
    e4z_formal_volume_freeze = _read_json(E4Z_FORMAL_VOLUME_FREEZE_GATE)
    e5a_formal_seed_baseline_freeze = _read_json(E5A_FORMAL_SEED_BASELINE_FREEZE_GATE)
    e5b_formal_command_smoke = _read_json(E5B_FORMAL_COMMAND_SMOKE_GATE)
    e5c_formal_command_smoke_ablation_oracle = _read_json(E5C_FORMAL_COMMAND_SMOKE_ABLATION_ORACLE_GATE)
    e5d_strong_reference_command_smoke = _read_json(E5D_STRONG_REFERENCE_COMMAND_SMOKE_GATE)
    patch343 = _read_json(QDAX_PATCH343)
    qdax_q0_q1 = _read_json(QDAX_Q0_Q1_GATE)
    qdax_q1 = _read_json(QDAX_Q1_REPORT)
    qdax_q2 = _read_json(QDAX_Q2_GATE)
    qdax_q2r = _read_json(QDAX_Q2R_GATE)

    rows: list[PolicyConditioningEvidence] = [
        PolicyConditioningEvidence(
            platform="IsaacLab_S4_S5_E0_executor",
            evidence_role="S4/S5 E0-hard executor-interface survival gate",
            qd_variable="desc_prime + free_layout_gene",
            low_level_controller="hover_pd_safety_mediation_proxy",
            external_controller_role="safety_filter_only",
            desc_prime_in_actor_observation=bool(e0.get("direct_policy_authority")),
            actor_input_receives_layout_gene=True,
            policy_input_contains_descriptor_target=True,
            learned_executor_policy=bool(e0.get("learned_executor_policy")),
            qd_variable_only_changes_goal_or_slot=bool(e0.get("qd_variable_only_changes_goal_or_slot")),
            realized_archive_feedback=False,
            archive_updates_from_realized_descriptor=False,
            support_only=True,
            evidence_files=(
                str(E0_GATE),
                str(ESCENE_GATE),
                str(E2_NOUSD_GATE),
                str(E2_USD_FAIL_GATE),
                str(E2_USD_REPAIR_GATE),
                str(E2_USD_NODYNAMIC_GATE),
                str(E3_SMALL_GATE),
                str(E4_S5_PREP_GATE),
                str(E4S_SCENE_SCORING_GATE),
                str(E4T_SCENE_TASK_TEMPLATE_GATE),
                str(E4U_INTERNAL_SCENE_TASK_GATE),
                str(E4X_SCENE_TASK_WARMSTART_LIVE_GATE),
                str(E4Y_FORMAL_BASELINE_FAIRNESS_PREP_GATE),
                str(E4Z_FORMAL_VOLUME_FREEZE_GATE),
                str(E5A_FORMAL_SEED_BASELINE_FREEZE_GATE),
                str(E5B_FORMAL_COMMAND_SMOKE_GATE),
                str(E5C_FORMAL_COMMAND_SMOKE_ABLATION_ORACLE_GATE),
                str(E5D_STRONG_REFERENCE_COMMAND_SMOKE_GATE),
                "method/s4_s5_descriptor_role_segment_executor.py",
                "scripts/audit_s4_s5_opq_executor_interface.py",
            ),
            details={
                "e0_gate_status": e0.get("gate_status"),
                "e_scene_gate_status": escene.get("gate_status"),
                "e_scene_artifact_qa_pass": escene.get("e_scene_artifact_qa_pass"),
                "e_scene_permission_pass": escene.get("e_scene_permission_pass"),
                "e3_claim_specific_permission_pass": escene.get("e3_claim_specific_permission_pass"),
                "e2_diagnostic_allowed": escene.get("e2_diagnostic_allowed"),
                "paper_main_table_permission_pass": escene.get("paper_main_table_permission_pass"),
                "e3_small_gate_status": e3_small.get("gate_status"),
                "e3_proposed_z_span_delta_mean_m": e3_small.get("proposed_z_span_delta_mean_m"),
                "e3_proposed_pairwise_delta_mean_m": e3_small.get("proposed_pairwise_delta_mean_m"),
                "e3_best_weak_z_span_delta_mean_m": e3_small.get("best_weak_z_span_delta_mean_m"),
                "e3_best_weak_pairwise_delta_mean_m": e3_small.get("best_weak_pairwise_delta_mean_m"),
                "e3_paper_scale_main_table_allowed": e3_small.get("paper_scale_main_table_allowed"),
                "e4_s5_prep_gate_status": e4_s5_prep.get("gate_status"),
                "e4_s5_prep_scene_keys": e4_s5_prep.get("scene_keys"),
                "e4_s5_prep_paper_scale_main_table_allowed": e4_s5_prep.get("paper_scale_main_table_allowed"),
                "e4_s5_prep_formal_e4_e5_allowed": e4_s5_prep.get("formal_e4_e5_allowed"),
                "e4_s5_prep_proposed_z_span_delta_mean_m": e4_s5_prep.get("proposed_z_span_delta_mean_m"),
                "e4_s5_prep_proposed_pairwise_delta_mean_m": e4_s5_prep.get("proposed_pairwise_delta_mean_m"),
                "e4_s5_prep_scene_specific_task_scoring_available": e4_s5_prep.get(
                    "scene_specific_task_scoring_available"
                ),
                "e4_s5_prep_scene_specific_dynamics_claim_allowed": e4_s5_prep.get(
                    "scene_specific_dynamics_claim_allowed"
                ),
                "e4_s5_prep_scene_metric_differentiation_warning": e4_s5_prep.get(
                    "scene_metric_differentiation_warning"
                ),
                "e4s_scene_scoring_gate_status": e4s_scene_scoring.get("gate_status"),
                "e4s_scene_specific_task_scoring_available": e4s_scene_scoring.get(
                    "scene_specific_task_scoring_available"
                ),
                "e4s_scene_specific_task_success_pass": e4s_scene_scoring.get("scene_specific_task_success_pass"),
                "e4s_paper_scale_e4_e5_permission_pass": e4s_scene_scoring.get(
                    "paper_scale_e4_e5_permission_pass"
                ),
                "e4s_proposed_best_task_quality_mean": e4s_scene_scoring.get(
                    "proposed_best_task_quality_mean"
                ),
                "e4s_best_weak_task_quality_mean": e4s_scene_scoring.get("best_weak_task_quality_mean"),
                "e4s_proposed_vs_best_weak_task_quality_margin": e4s_scene_scoring.get(
                    "proposed_vs_best_weak_task_quality_margin"
                ),
                "e4s_manifest_explicit_formal_volume_pass": e4s_scene_scoring.get(
                    "manifest_explicit_formal_volume_pass"
                ),
                "e4s_derived_region_volume_used": e4s_scene_scoring.get("derived_region_volume_used"),
                "e4t_scene_task_template_gate_status": e4t_scene_task_template.get("gate_status"),
                "e4t_task_guidance_probe_pass": e4t_scene_task_template.get("task_guidance_probe_pass"),
                "e4t_template_probe_only": e4t_scene_task_template.get("template_probe_only"),
                "e4t_proposed_method_success_claim_allowed": e4t_scene_task_template.get(
                    "proposed_method_success_claim_allowed"
                ),
                "e4t_paper_scale_e4_e5_permission_pass": e4t_scene_task_template.get(
                    "paper_scale_e4_e5_permission_pass"
                ),
                "e4t_mean_task_quality_score": e4t_scene_task_template.get("mean_task_quality_score"),
                "e4t_min_target_coverage_rate": e4t_scene_task_template.get("min_target_coverage_rate"),
                "e4t_scene_task_guidance_mode": (e4t_scene_task_template.get("task_probe_config") or {}).get(
                    "scene_task_guidance_mode"
                ),
                "e4u_internal_scene_task_gate_status": e4u_internal_scene_task.get("gate_status"),
                "e4u_descriptor_internal_scene_task_command_gate_pass": e4u_internal_scene_task.get(
                    "descriptor_internal_scene_task_command_gate_pass"
                ),
                "e4u_template_probe_only": e4u_internal_scene_task.get("template_probe_only"),
                "e4u_external_scene_task_guidance_mode": (e4u_internal_scene_task.get("task_probe_config") or {}).get(
                    "external_scene_task_guidance_mode"
                ),
                "e4u_executor_mode": (e4u_internal_scene_task.get("task_probe_config") or {}).get("executor_mode"),
                "e4u_learned_scene_task_policy_claim_allowed": e4u_internal_scene_task.get(
                    "learned_scene_task_policy_claim_allowed"
                ),
                "e4u_paper_scale_e4_e5_permission_pass": e4u_internal_scene_task.get(
                    "paper_scale_e4_e5_permission_pass"
                ),
                "e4u_mean_task_quality_score": e4u_internal_scene_task.get("mean_task_quality_score"),
                "e4u_min_target_coverage_rate": e4u_internal_scene_task.get("min_target_coverage_rate"),
                "e4x_scene_task_warmstart_live_gate_status": e4x_scene_task_warmstart_live.get("gate_status"),
                "e4x_learned_scene_task_warmstart_live_gate_pass": e4x_scene_task_warmstart_live.get(
                    "learned_scene_task_warmstart_live_gate_pass"
                ),
                "e4x_diagnostic_proposed_method_task_success_claim_allowed": e4x_scene_task_warmstart_live.get(
                    "diagnostic_proposed_method_task_success_claim_allowed"
                ),
                "e4x_paper_scale_e4_e5_permission_pass": e4x_scene_task_warmstart_live.get(
                    "paper_scale_e4_e5_permission_pass"
                ),
                "e4x_formal_e4_e5_allowed": e4x_scene_task_warmstart_live.get("formal_e4_e5_allowed"),
                "e4x_executor_mode": (e4x_scene_task_warmstart_live.get("task_probe_config") or {}).get(
                    "executor_mode"
                ),
                "e4x_external_scene_task_guidance_mode": (
                    e4x_scene_task_warmstart_live.get("task_probe_config") or {}
                ).get("external_scene_task_guidance_mode"),
                "e4x_all_scene_task_smoke_pass": (
                    e4x_scene_task_warmstart_live.get("checks") or {}
                ).get("all_scene_task_smoke_pass"),
                "e4x_all_rows_use_learned_scene_task_warmstart_executor": (
                    e4x_scene_task_warmstart_live.get("checks") or {}
                ).get("all_rows_use_learned_scene_task_warmstart_executor"),
                "e4x_mean_task_quality_score": e4x_scene_task_warmstart_live.get("mean_task_quality_score"),
                "e4x_min_target_coverage_rate": e4x_scene_task_warmstart_live.get("min_target_coverage_rate"),
                "e4x_min_boundary_inside_ratio": e4x_scene_task_warmstart_live.get("min_boundary_inside_ratio"),
                "e4x_min_mean_agent_path_length_m": e4x_scene_task_warmstart_live.get(
                    "min_mean_agent_path_length_m"
                ),
                "e4y_formal_baseline_fairness_prep_gate_status": e4y_formal_baseline_fairness_prep.get(
                    "gate_status"
                ),
                "e4y_formal_baseline_fairness_prep_pass": e4y_formal_baseline_fairness_prep.get(
                    "formal_baseline_fairness_prep_pass"
                ),
                "e4y_paper_scale_e4_e5_permission_pass": e4y_formal_baseline_fairness_prep.get(
                    "paper_scale_e4_e5_permission_pass"
                ),
                "e4y_formal_e4_e5_allowed": e4y_formal_baseline_fairness_prep.get("formal_e4_e5_allowed"),
                "e4y_formal_blockers": e4y_formal_baseline_fairness_prep.get("formal_blockers"),
                "e4y_allowed_next_step": e4y_formal_baseline_fairness_prep.get("allowed_next_step"),
                "e4z_formal_volume_freeze_gate_status": e4z_formal_volume_freeze.get("gate_status"),
                "e4z_formal_volume_freeze_pass": e4z_formal_volume_freeze.get("formal_volume_freeze_pass"),
                "e4z_paper_scale_e4_e5_permission_pass": e4z_formal_volume_freeze.get(
                    "paper_scale_e4_e5_permission_pass"
                ),
                "e4z_formal_e4_e5_allowed": e4z_formal_volume_freeze.get("formal_e4_e5_allowed"),
                "e4z_all_explicit_formal_volumes_present": (
                    e4z_formal_volume_freeze.get("checks") or {}
                ).get("all_explicit_formal_volumes_present"),
                "e4z_all_explicit_volumes_match_region_rule": (
                    e4z_formal_volume_freeze.get("checks") or {}
                ).get("all_explicit_volumes_match_region_rule"),
                "e4z_allowed_next_step": e4z_formal_volume_freeze.get("allowed_next_step"),
                "e5a_formal_seed_baseline_freeze_gate_status": e5a_formal_seed_baseline_freeze.get(
                    "gate_status"
                ),
                "e5a_formal_seed_count": e5a_formal_seed_baseline_freeze.get("formal_seed_count"),
                "e5a_command_row_count": e5a_formal_seed_baseline_freeze.get("command_row_count"),
                "e5a_command_manifest_only": e5a_formal_seed_baseline_freeze.get("command_manifest_only"),
                "e5a_weak_baselines_do_not_read_desc_or_private_targets": (
                    e5a_formal_seed_baseline_freeze.get("checks") or {}
                ).get("weak_baselines_do_not_read_desc_or_private_targets"),
                "e5a_strong_baseline_blockers": e5a_formal_seed_baseline_freeze.get("strong_baseline_blockers"),
                "e5a_paper_scale_e4_e5_permission_pass": e5a_formal_seed_baseline_freeze.get(
                    "paper_scale_e4_e5_permission_pass"
                ),
                "e5a_formal_e4_e5_allowed": e5a_formal_seed_baseline_freeze.get("formal_e4_e5_allowed"),
                "e5b_formal_command_smoke_gate_status": e5b_formal_command_smoke.get("gate_status"),
                "e5b_executed": e5b_formal_command_smoke.get("executed"),
                "e5b_command_row_count": e5b_formal_command_smoke.get("command_row_count"),
                "e5b_paper_scale_e4_e5_permission_pass": e5b_formal_command_smoke.get(
                    "paper_scale_e4_e5_permission_pass"
                ),
                "e5b_formal_e4_e5_allowed": e5b_formal_command_smoke.get("formal_e4_e5_allowed"),
                "e5b_executed_rows_live_reports_pass_or_capped": (
                    e5b_formal_command_smoke.get("checks") or {}
                ).get("executed_required_rows_pass_or_ablation_failures_recorded"),
                "e5c_formal_command_smoke_ablation_oracle_gate_status": e5c_formal_command_smoke_ablation_oracle.get(
                    "gate_status"
                ),
                "e5c_executed": e5c_formal_command_smoke_ablation_oracle.get("executed"),
                "e5c_execute_window": e5c_formal_command_smoke_ablation_oracle.get("execute_window"),
                "e5c_executed_required_rows_pass_or_ablation_failures_recorded": (
                    e5c_formal_command_smoke_ablation_oracle.get("checks") or {}
                ).get("executed_required_rows_pass_or_ablation_failures_recorded"),
                "e5c_executed_ablation_failure_rows": e5c_formal_command_smoke_ablation_oracle.get(
                    "executed_ablation_failure_rows"
                ),
                "e5c_paper_scale_e4_e5_permission_pass": e5c_formal_command_smoke_ablation_oracle.get(
                    "paper_scale_e4_e5_permission_pass"
                ),
                "e5c_formal_e4_e5_allowed": e5c_formal_command_smoke_ablation_oracle.get("formal_e4_e5_allowed"),
                "e5d_strong_reference_command_smoke_gate_status": e5d_strong_reference_command_smoke.get(
                    "gate_status"
                ),
                "e5d_change_id": e5d_strong_reference_command_smoke.get("change_id"),
                "e5d_schema": e5d_strong_reference_command_smoke.get("schema"),
                "e5d_executed": e5d_strong_reference_command_smoke.get("executed"),
                "e5d_execute_window": e5d_strong_reference_command_smoke.get("execute_window"),
                "e5d_command_row_count": e5d_strong_reference_command_smoke.get("command_row_count"),
                "e5d_matching_task_strong_reference_present": (
                    e5d_strong_reference_command_smoke.get("checks") or {}
                ).get("matching_task_strong_reference_present"),
                "e5d_strong_references_not_counted_as_weak_baselines": (
                    e5d_strong_reference_command_smoke.get("checks") or {}
                ).get("strong_references_not_counted_as_weak_baselines"),
                "e5d_executed_required_rows_pass_or_ablation_failures_recorded": (
                    e5d_strong_reference_command_smoke.get("checks") or {}
                ).get("executed_required_rows_pass_or_ablation_failures_recorded"),
                "e5d_paper_scale_e4_e5_permission_pass": e5d_strong_reference_command_smoke.get(
                    "paper_scale_e4_e5_permission_pass"
                ),
                "e5d_formal_e4_e5_allowed": e5d_strong_reference_command_smoke.get("formal_e4_e5_allowed"),
                "e2_nousd_diagnostic_gate_status": e2_nousd.get("gate_status"),
                "e2_nousd_descriptor_ablation_direction_pass": e2_nousd.get("descriptor_ablation_direction_pass"),
                "e2_usd_loaded_gate_status": e2_usd_fail.get("gate_status"),
                "e2_usd_loaded_failure_boundary": e2_usd_fail.get("blocking_reasons"),
                "e2_usd_static_reference_repair_gate_status": e2_usd_repair.get("gate_status"),
                "e2_usd_static_reference_repair_failure_boundary": e2_usd_repair.get("blocking_reasons"),
                "e2_usd_no_dynamic_repair_gate_status": e2_usd_nodynamic.get("gate_status"),
                "e2_usd_no_dynamic_descriptor_ablation_direction_pass": e2_usd_nodynamic.get(
                    "descriptor_ablation_direction_pass"
                ),
                "correction_energy_ratio": e0.get("correction_energy_ratio"),
                "scene_render_rule_qa_pass": escene.get("scene_render_rule_qa_pass"),
                "support_only_reason": (
                    "S4/S5 has direct authority plus downgraded E3, E4/S5-prep, E4S scene-scoring, E4T "
                    "scene-task template diagnostics, E4U executor-internal scene-task command diagnostics, E4X "
                    "learned/warmstarted scene-task live diagnostics, E4Y formal baseline/fairness preparation, "
                    "E4Z formal-volume freeze, E5A formal seed/baseline command freeze, E5B command-smoke, E5C "
                    "ablation/oracle command-smoke, and E5D strong-reference command-smoke when present, but "
                    "paper-scale E4/E5 tables, full command-matrix aggregation, superiority claims, and S5b rule "
                    "claims remain blocked."
                ),
            },
        ),
        PolicyConditioningEvidence(
            platform="IsaacLab_S4_S5_legacy_goal_slot_routes",
            evidence_role="Historical S4/S5 goal/slot/waypoint residual routes",
            qd_variable="gene or desc_prime as goal/slot/waypoint/reference",
            low_level_controller="hover_pd_or_safety_controller",
            external_controller_role="dominant_controller",
            qd_variable_only_changes_goal_or_slot=True,
            realized_archive_feedback=True,
            archive_updates_from_realized_descriptor=True,
            support_only=False,
            evidence_files=(
                "S4_S5_SCENE_RENDERING_AUDIT_2026-06-27.md",
                "DESCRIPTOR_INTERNAL_EXECUTOR_CROSS_BENCHMARK_PLAN_2026-06-27.md",
            ),
            details={
                "historical_pitfall": "goal_slot_waypoint_only_authority",
                "claim_boundary": "diagnostic or repair asset only",
            },
        ),
        PolicyConditioningEvidence(
            platform="QDax_Brax_descriptor_actor_Q1",
            evidence_role="QDax/Brax Q0-Q1 descriptor-internal actor audit",
            qd_variable="desc_prime/archive_cell + Brax observation",
            low_level_controller="brax_env_dynamics",
            external_controller_role="none",
            desc_prime_in_actor_observation=bool(qdax_q1.get("desc_prime_in_actor_observation")),
            policy_input_contains_descriptor_target=bool(qdax_q1.get("policy_input_contains_descriptor_target")),
            learned_executor_policy=bool(qdax_q1.get("q1_gate_status") == "pass"),
            qd_variable_only_changes_goal_or_slot=False,
            realized_archive_feedback=False,
            archive_updates_from_realized_descriptor=False,
            support_only=True,
            evidence_files=(
                str(QDAX_PATCH343),
                str(QDAX_Q0_Q1_GATE),
                str(QDAX_Q1_REPORT),
                str(QDAX_Q2_GATE),
                str(QDAX_Q2R_GATE),
                "method/qdax_brax_descriptor_internal_actor.py",
                "method/qdax_brax_descriptor_landing_repair.py",
                "scripts/audit_qdax_brax_descriptor_actor_interface.py",
                "scripts/run_qdax_brax_descriptor_actor_q2r_repair_gate.py",
            ),
            details={
                "q0_q1_status": qdax_q0_q1.get("gate_status", "pending_or_missing"),
                "q1_gate_status": qdax_q1.get("q1_gate_status"),
                "q2_gate_status": qdax_q2.get("gate_status", "pending_or_missing"),
                "q2_failure_classes": qdax_q2.get("failure_classes", []),
                "q2r_gate_status": qdax_q2r.get("gate_status", "pending_or_missing"),
                "q2r_repair_gate_status": qdax_q2r.get("repair_gate_status"),
                "q2r_full_q2_unlock": qdax_q2r.get("full_q2_unlock"),
                "q2r_failure_classes": qdax_q2r.get("failure_classes", []),
                "q2r_descriptor_landing_actor_beats_all_weak_on_corrected_archive_qd": (
                    qdax_q2r.get("q2r_checks", {}) or {}
                ).get("descriptor_landing_actor_beats_all_weak_on_corrected_archive_qd"),
                "q2r_shuffled_desc_ablation_worsens_descriptor_landing": (
                    qdax_q2r.get("q2r_checks", {}) or {}
                ).get("shuffled_desc_ablation_worsens_descriptor_landing"),
                "q2r_matched_map_elites_available_for_full_q2_unlock": (
                    qdax_q2r.get("q2r_checks", {}) or {}
                ).get("matched_map_elites_available_for_full_q2_unlock"),
                "patch343_boundary": "readiness/equal-budget plumbing only",
                "patch343_summary_present": bool(patch343),
                "paper_ready_gate_status": patch343.get("paper_ready_gate_status"),
                "support_only_reason": (
                    "Q1 actor-interface audit passed, but Q2 failed and Q2R did not unlock full Q2; "
                    "Q3/Q4 are blocked until shuffled-desc specificity and matched MAP-Elites/no-collapse are repaired."
                ),
            },
        ),
        PolicyConditioningEvidence(
            platform="QDax_Brax_patch343_tiny_rows",
            evidence_role="Existing QDax/Brax Patch343 tiny equal-budget rows",
            qd_variable="novelty/uncertain PGA-ME support variables",
            low_level_controller="brax_env_dynamics",
            external_controller_role="none",
            qd_variable_only_changes_goal_or_slot=False,
            realized_archive_feedback=True,
            archive_updates_from_realized_descriptor=True,
            support_only=True,
            evidence_files=(str(QDAX_PATCH343),),
            details={
                "local_rows_completed_with_raw_reeval": patch343.get("local_rows_completed_with_raw_reeval"),
                "official_dcrl_rows_completed": patch343.get("official_dcrl_rows_completed"),
                "official_dcrl_full_stack_verified": patch343.get("official_dcrl_full_stack_verified"),
                "claim_boundary": "environment readiness/support only; not descriptor-internal actor proof",
            },
        ),
        PolicyConditioningEvidence(
            platform="MARVEL_OPQ_boundary",
            evidence_role="Official 2D MARVEL boundary and design source",
            qd_variable="OPQ/desc_prime route descriptors",
            low_level_controller="official_marvel_worker",
            external_controller_role="main_behavior_generator",
            qd_variable_only_changes_goal_or_slot=True,
            realized_archive_feedback=True,
            archive_updates_from_realized_descriptor=True,
            support_only=True,
            evidence_files=(
                "MARVEL_OPQ_TOPVENUE_NEURAL_NETWORK_PLAN_2026-06-26.md",
                "MARVEL_OPQ_FAILURE_BOUNDARY_DECISION_2026-06-27.md",
            ),
            details={
                "role": "official_2d_boundary_and_design_source",
                "continuation_allowed": False,
                "claim_boundary": "not main rescue/drone evidence",
            },
        ),
        PolicyConditioningEvidence(
            platform="GCBF_CBF_safety_reference",
            evidence_role="Strong safety controller reference",
            qd_variable="none or controller safety state",
            low_level_controller="GCBF+/CBF",
            external_controller_role="strong_safety_controller",
            strong_safety_controller_reference=True,
            support_only=True,
            evidence_files=("DESCRIPTOR_INTERNAL_EXECUTOR_CROSS_BENCHMARK_PLAN_2026-06-27.md",),
            details={
                "baseline_role": "strong_safety_reference_not_weak_baseline",
            },
        ),
    ]

    payload_rows: list[dict[str, Any]] = []
    required = [
        "direct_policy_authority",
        "support_only",
        "abstraction_layer",
        "allowed_claim_role",
        "forbidden_claims",
        "qd_variable_only_changes_goal_or_slot",
        "learned_executor_policy",
        "desc_prime_in_actor_observation",
        "actor_input_receives_layout_gene",
        "policy_input_contains_descriptor_target",
    ]
    for item in rows:
        row = item.to_dict()
        row["allowed_claim_role"] = _claim_role_for_row(row)
        row["matrix_required_fields_present"] = all(field in row for field in required)
        payload_rows.append(row)
    return payload_rows


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "platform",
        "evidence_role",
        "direct_policy_authority",
        "support_only",
        "abstraction_layer",
        "allowed_claim_role",
        "qd_variable_only_changes_goal_or_slot",
        "learned_executor_policy",
        "desc_prime_in_actor_observation",
        "actor_input_receives_layout_gene",
        "policy_input_contains_descriptor_target",
        "gate_status",
        "forbidden_claims",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            item = {field: row.get(field) for field in fields}
            item["forbidden_claims"] = ";".join(row.get("forbidden_claims") or [])
            writer.writerow(item)


def _write_md(rows: list[dict[str, Any]], path: Path) -> None:
    lines = [
        "# Policy-Conditioning Audit Matrix",
        "",
        "This matrix records behavior-authority status.  It is not a paper-success table.",
        "",
        "| Platform | Direct authority | Support only | Abstraction layer | Allowed role | Forbidden claims |",
        "|---|---:|---:|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["platform"]),
                    str(row["direct_policy_authority"]),
                    str(row["support_only"]),
                    str(row["abstraction_layer"]),
                    str(row["allowed_claim_role"]),
                    "<br>".join(row.get("forbidden_claims") or []),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            "- S4/S5 E0 has direct executor authority, but is support/interface evidence until E_scene and E2-E5 pass.",
            "- S4/S5 E3 small gate can be candidate evidence only when its downgraded gate passes; it is still not a paper-scale table.",
            "- S4/S5 E4/S5 prep can be proxy stress-transfer evidence only.",
            "- S4/S5 E4S scene-specific scoring can be diagnostic scoring evidence only; task-success, explicit formal volumes, and S5b rule claims remain blocked.",
            "- S4/S5 E4X learned/warmstarted scene-task live gate can be diagnostic proposed-method evidence only; paper-scale E4/E5 remains blocked.",
            "- S4/S5 E4Y can prepare formal baseline/fairness requirements only; it does not unlock formal E4/E5.",
            "- S4/S5 E4Z can freeze explicit formal volumes only; it does not run baselines or unlock formal E4/E5.",
            "- S4/S5 E5A/E5B/E5C/E5D can freeze and smoke-test the formal command matrix only; full matrix execution, aggregation, and superiority claims remain blocked.",
            "- Legacy S4/S5 goal/slot routes remain blocked as descriptor-internal executor evidence.",
            "- QDax/Brax Q1 has descriptor-internal actor authority, but Q2 and Q2R currently fail to unlock Q3/Q4.",
            "- MARVEL remains boundary/design-source evidence only.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = _build_rows()
    payload = {
        "schema": "md_qd_swarm_cross_benchmark_policy_conditioning_matrix_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "contract": contract_manifest(),
        "rows": rows,
        "gate_status": "pass" if all(row["matrix_required_fields_present"] for row in rows) else "fail",
        "claim_boundary": [
        "This matrix is an audit artifact, not paper success evidence.",
        "S4/S5 E4/S5 prep, E4S scene scoring, E4T scene-task template probes, E4U executor-internal scene-task template gates, E4X learned/warmstarted scene-task live gates, E4Y baseline/fairness prep, E4Z formal-volume freeze, and E5A/E5B/E5C/E5D formal command-matrix prep are diagnostic/prep evidence only and do not unlock paper-scale E4/E5.",
        "QDax/Brax remains support-only until Q2/Q3 pass.",
        ],
    }
    _write_json(OUTPUT_DIR / "policy_conditioning_audit_matrix.json", payload)
    _write_csv(rows, OUTPUT_DIR / "policy_conditioning_audit_matrix.csv")
    _write_md(rows, OUTPUT_DIR / "policy_conditioning_audit_matrix.md")
    print(json.dumps({"gate_status": payload["gate_status"], "output_dir": str(OUTPUT_DIR)}, indent=2))
    return 0 if payload["gate_status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
