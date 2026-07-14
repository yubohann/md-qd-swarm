"""Audit executable artifacts against the MD-QD-Swarm implementation plan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mdqd.io import read_json, write_json


PLAN_BASENAME = "MD-QD-Swarm\u4ece\u96f6\u5230\u5b8c\u6210\u5b9e\u65bd\u8ba1\u5212_2026-06-18"


CHECKS = [
    ("phase0_notes_md", f"../gt_hsfp_stage1/notes/{PLAN_BASENAME}.md"),
    ("phase0_notes_html", f"../gt_hsfp_stage1/notes/{PLAN_BASENAME}.html"),
    ("phase1_missions_rescue", "configs/missions/rescue_search_3d.yaml"),
    ("phase1_missions_formation", "configs/missions/formation_passage_3d.yaml"),
    ("phase1_public_sarenv_adapter", "envs/public_adapters/sarenv_adapter.py"),
    ("phase1_public_marvel_adapter", "envs/public_adapters/marvel_adapter.py"),
    ("phase1_public_benchmark_registry", "configs/public_benchmarks.yaml"),
    ("phase1_public_benchmark_check", "scripts/check_public_benchmarks.py"),
    ("phase1_marvel_official_smoke_script", "scripts/run_marvel_official_smoke.py"),
    ("phase1_marvel_official_candidate_bridge_script", "scripts/run_marvel_official_candidates.py"),
    ("phase1_marvel_official_candidate_summary_script", "scripts/summarize_marvel_official_candidates.py"),
    ("phase1_marvel_official_multiseed_summary_script", "scripts/summarize_marvel_official_multiseed.py"),
    ("phase1_marvel_policy_injection_audit_script", "scripts/audit_marvel_policy_injection.py"),
    ("phase1_marvel_policy_injection_summary_script", "scripts/summarize_marvel_policy_injection.py"),
    ("phase1_marvel_policy_distillation_script", "scripts/run_marvel_policy_distillation.py"),
    ("phase1_marvel_guarded_distillation_script", "scripts/run_marvel_guarded_distillation_matrix.py"),
    ("phase1_sarenv_official_smoke_script", "scripts/run_sarenv_official_smoke.py"),
    ("phase1_sarenv_official_candidate_bridge_script", "scripts/run_sarenv_official_candidates.py"),
    ("phase1_sarenv_official_candidate_summary_script", "scripts/summarize_sarenv_official_candidates.py"),
    ("phase1_sarenv_official_outer_adapter", "envs/public_adapters/sarenv_official_adapter.py"),
    ("phase2_numpy_inner_rl", "rl/learners/mappo_learner.py"),
    ("phase2_torch_gpu_inner_rl", "rl/learners/torch_mappo_learner.py"),
    ("phase3_mdqd_outer", "algorithms/md_qd_swarm.py"),
    ("phase4_ccos", "mdqd/operators.py"),
    ("phase4_esmfo", "mdqd/fidelity_scheduler.py"),
    ("phase4_descriptor_calibration", "mdqd/fidelity_calibration.py"),
    ("phase4_active_official_promotion", "scripts/run_sarenv_active_promotion.py"),
    ("phase5_isaaclab_scene_builder", "envs/isaaclab_adapter/scene_builder.py"),
    ("phase5_export_scene_script", "scripts/export_isaaclab_scene.py"),
    ("phase6_f4_eval_script", "scripts/run_isaaclab_eval.py"),
    ("phase6_isaacsim_scene_smoke", "scripts/run_isaacsim_scene_smoke.py"),
    ("phase6_isaacsim_policy_replay", "scripts/run_isaacsim_inference_replay.py"),
    ("phase6_isaacsim_dynamic_replay", "scripts/run_isaacsim_dynamic_replay.py"),
    ("phase6_cf2x_multirotor_smoke", "scripts/run_cf2x_multirotor_smoke.py"),
    ("phase6_cf2x_timing_sweep_analysis", "scripts/analyze_cf2x_timing_sweep.py"),
    ("phase6_cf2x_tracker_telemetry_analysis", "scripts/analyze_cf2x_tracker_telemetry.py"),
    ("phase6_cf2x_tracker_dataset_builder", "scripts/build_cf2x_tracker_dataset.py"),
    ("phase6_cf2x_tracker_imitation_train", "scripts/train_cf2x_tracker_imitation.py"),
    ("phase6_cf2x_tracker_imitation_progress", "scripts/analyze_cf2x_tracker_imitation_progress.py"),
    ("phase6_cf2x_tracker_shadow_inference_analysis", "scripts/analyze_cf2x_tracker_shadow_inference.py"),
    ("phase6_cf2x_guarded_tracker_control_analysis", "scripts/analyze_cf2x_guarded_tracker_control.py"),
    ("phase6_cf2x_guarded_tracker_robustness_analysis", "scripts/analyze_cf2x_guarded_tracker_robustness.py"),
    ("phase6_cf2x_guarded_tracker_collective_analysis", "scripts/analyze_cf2x_guarded_tracker_collective.py"),
    ("phase6_cf2x_guarded_tracker_patch116_robustness_analysis", "scripts/analyze_cf2x_guarded_tracker_patch116_robustness.py"),
    ("phase7_matrix_script", "scripts/run_smoke_matrix.py"),
    ("phase7_pymoo_baseline_script", "scripts/run_pymoo_baseline.py"),
    ("phase7_pyribs_baseline_script", "scripts/run_pyribs_baseline.py"),
    ("phase7_portfolio_official_search", "scripts/run_portfolio_official_search.py"),
    ("phase7_adaptive_portfolio_official_search", "scripts/run_adaptive_portfolio_official_search.py"),
    ("phase7_portfolio_component_attribution", "scripts/analyze_portfolio_component_attribution.py"),
    ("phase7_descriptor_steering_error", "scripts/analyze_descriptor_steering_error.py"),
    ("phase7_patch80_pvoi_gated_config", "configs/algorithms/md_qd_swarm_scout_refine_pvoi_gated_pop16.yaml"),
    ("phase8_ablation_script", "scripts/run_ablation_matrix.py"),
    ("phase9_plot_script", "scripts/plot_figures.py"),
    ("phase9_paper_suite", "scripts/run_paper_experiment_suite.py"),
    ("phase9_paper_report", "scripts/collect_paper_report.py"),
    ("phase9_fidelity_gap_analysis", "scripts/analyze_fidelity_gap.py"),
    ("phase9_parallel_gpu_train", "scripts/run_parallel_gpu_train.py"),
    ("phase9_checkpoint_eval_summary", "scripts/summarize_checkpoint_evals.py"),
    ("phase9_official_response_learnability", "scripts/analyze_official_response_learnability.py"),
    ("phase10_status", "STATUS.md"),
    ("phase10_theory_note", "paper_notes/MD-QD-Swarm_SWEVO_manuscript_draft_2026-06-19.md"),
    ("phase10_theory_hardening_script", "scripts/analyze_theory_hardening.py"),
    ("phase10_patch117_theory_closure_script", "scripts/analyze_patch117_theory_closure.py"),
    ("phase10_patch118_descriptor_validity_script", "scripts/analyze_descriptor_validity_patch118.py"),
    ("phase10_patch119_pvoi_term_ablation_script", "scripts/analyze_pvoi_term_ablation_patch119.py"),
    ("phase10_patch120_active_pvoi_runner", "scripts/run_adaptive_portfolio_official_search.py"),
    ("phase10_patch129_learned_descriptor_encoder_script", "scripts/train_learned_descriptor_encoder_patch129.py"),
    ("phase10_patch130_three_upgrade_decision", "paper_notes/patch130_three_upgrade_trend_decision.json"),
    ("phase10_patch131_landing_aware_descriptor_script", "scripts/analyze_landing_aware_learned_descriptor_patch131.py"),
    ("phase10_patch131_landing_aware_decision", "paper_notes/patch131_landing_aware_learned_descriptor/patch131_decision.json"),
    ("phase10_patch132_hierarchical_descriptor_script", "scripts/analyze_hierarchical_learned_descriptor_patch132.py"),
    ("phase10_patch132_hierarchical_summary_script", "scripts/summarize_patch132_hierarchical.py"),
    ("phase10_patch132_hierarchical_decision", "paper_notes/patch132_hierarchical_learned_descriptor/patch132_decision.json"),
    ("phase10_patch133_runtime_communication_script", "scripts/analyze_runtime_communication_telemetry_patch133.py"),
    ("phase10_patch134_telemetry_learned_descriptor_script", "scripts/analyze_telemetry_learned_descriptor_patch134.py"),
    ("phase10_patch135_guarded_shadow_script", "scripts/analyze_guarded_learned_descriptor_shadow_patch135.py"),
    ("phase10_patch136_soft_archive_shadow_script", "scripts/analyze_soft_archive_shadow_patch136.py"),
    ("phase10_patch137_descriptor_prediction_repair_shadow_script", "scripts/analyze_descriptor_prediction_repair_patch137.py"),
    ("phase10_patch138_inverse_proposal_support_script", "scripts/analyze_inverse_proposal_support_patch138.py"),
    ("phase10_patch79_theory_note", "paper_notes/patch79_descriptor_conditioned_theory/patch79_theory_hardening.md"),
]


ARTIFACT_GLOBS = [
    ("gpu_check", "results/system_checks/gpu_isaaclab_check.json"),
    ("public_benchmark_availability", "results/public_benchmarks/public_benchmark_availability.json"),
    ("marvel_official_smoke", "results/public_benchmarks/marvel_official_smoke*.json"),
    ("marvel_official_candidate_bridge", "results/public_benchmarks/marvel_official_candidates*/marvel_official_candidate_bridge.json"),
    ("marvel_official_candidate_bridge_comparison", "paper_notes/marvel_official_candidate_bridge_comparison.json"),
    ("marvel_official_multiseed_summary", "paper_notes/patch112_marvel_official_multiseed/marvel_official_multiseed_summary.json"),
    ("marvel_policy_injection_audit", "results/public_benchmarks/marvel_policy_injection_patch113_*/marvel_policy_injection_audit.json"),
    ("marvel_policy_injection_summary", "paper_notes/patch113_marvel_policy_injection_audit/marvel_policy_injection_summary.json"),
    ("marvel_policy_injection_decision", "paper_notes/patch113_marvel_policy_injection_audit/patch113_decision.json"),
    ("marvel_policy_distillation_smoke", "results/public_benchmarks/marvel_policy_distillation_patch114_*/marvel_policy_distillation_smoke.json"),
    ("marvel_policy_distillation_checkpoint", "results/public_benchmarks/marvel_policy_distillation_patch114_*/candidate_distilled_policy_checkpoint.pth"),
    ("marvel_policy_distillation_decision", "paper_notes/patch114_marvel_policy_distillation/patch114_decision.json"),
    ("marvel_guarded_distillation_matrix", "results/public_benchmarks/marvel_guarded_distillation_patch115_*/marvel_guarded_distillation_matrix.json"),
    ("marvel_guarded_distillation_checkpoint", "results/public_benchmarks/marvel_guarded_distillation_patch115_*/checkpoints/*_candidate_distilled_policy.pth"),
    ("marvel_guarded_distillation_decision", "paper_notes/patch115_marvel_guarded_distillation/patch115_decision.json"),
    ("cf2x_guarded_tracker_patch116_robustness", "paper_notes/cf2x_guarded_tracker_patch116_robustness/cf2x_guarded_tracker_patch116_robustness.json"),
    ("cf2x_guarded_tracker_patch116_decision", "paper_notes/cf2x_guarded_tracker_patch116_robustness/patch116_decision.json"),
    ("sarenv_official_smoke", "results/public_benchmarks/sarenv_official*.json"),
    ("sarenv_official_candidate_bridge", "results/public_benchmarks/sarenv_official_candidates*/sarenv_official_candidate_bridge.json"),
    ("sarenv_official_candidate_bridge_comparison", "paper_notes/sarenv_official_candidate_bridge_comparison.json"),
    ("gpu_training_result", "results/inner_rl/*torch*/training_result.json"),
    ("checkpoint_eval", "results/checkpoint_eval/*/checkpoint_eval.json"),
    ("isaaclab_scene_payload", "results/isaaclab_scenes/*_scene_payload.json"),
    ("isaaclab_f4_eval", "results/isaaclab_eval/*/isaaclab_eval_summary.json"),
    ("isaacsim_scene_smoke", "results/isaacsim_scene_smoke/*_isaacsim_scene_report.json"),
    ("isaacsim_policy_replay", "results/isaacsim_policy_replay/*/*_policy_replay_report.json"),
    ("isaacsim_dynamic_replay", "results/isaacsim_dynamic_replay/*/*_dynamic_replay_report.json"),
    ("outer_matrix_summary", "figures/*/comparison.md"),
    ("pymoo_baseline_summary", "results/pymoo_*/*summary_compact.json"),
    ("pyribs_baseline_summary", "results/pyribs_*/*summary_compact.json"),
    ("paper_experiment_report", "paper_notes/paper_experiment_report.json"),
    ("fidelity_gap_analysis", "paper_notes/fidelity_gap_analysis/fidelity_gap_analysis.json"),
    ("archive_entropy_proxy", "paper_notes/fidelity_gap_analysis/archive_entropy_proxy.csv"),
    ("fidelity_gap_figure", "figures/fidelity_gap_analysis/narrow_to_expanded_retention.svg"),
    ("patch18_calibrated_bridge_summary", "paper_notes/patch18_calibrated_official_bridge/sarenv_official_bridge_multiseed_summary.json"),
    ("patch18_calibrated_bridge_figure", "figures/patch18_calibrated_official_bridge/patch18_official_likelihood.svg"),
    ("patch18_calibrated_f4_eval", "results/isaaclab_eval/patch18_calibrated_evidence_sarenv_s7_top5/isaaclab_eval_summary.json"),
    ("patch19_active_promotion", "results/public_benchmarks/sarenv_active_promotion*/active_promotion_summary.json"),
    ("patch19_active_promotion_bridge_like", "results/public_benchmarks/sarenv_active_promotion*/sarenv_official_candidate_bridge.json"),
    ("patch19_active_promotion_figure", "figures/patch19_active_official_promotion/patch19_official_likelihood.svg"),
    ("patch20_feedback_generation", "figures/patch20_feedback_generation/patch20_feedback_generation.json"),
    ("patch25_formalheavy_active_promotion", "paper_notes/patch25_formalheavy_active_promotion/patch25_summary.json"),
    ("patch25_formalheavy_active_promotion_deltas", "paper_notes/patch25_formalheavy_active_promotion/patch25_paired_deltas.json"),
    ("patch26_sarenv_official_outer_loop", "paper_notes/patch26_sarenv_official_outer_loop/patch26_summary.json"),
    ("patch41_high_fidelity_archive_regret", "paper_notes/high_fidelity_archive_regret/high_fidelity_archive_regret.json"),
    ("patch41_high_fidelity_archive_regret_md", "paper_notes/high_fidelity_archive_regret/high_fidelity_archive_regret.md"),
    ("patch42_sarenv_official_outer_loop", "paper_notes/patch42_sarenv_official_outer_loop/patch42_summary.json"),
    ("patch42_sarenv_official_outer_loop_md", "paper_notes/patch42_sarenv_official_outer_loop/patch42_summary.md"),
    ("patch42_high_fidelity_archive_regret", "paper_notes/high_fidelity_archive_regret_patch42_b36/high_fidelity_archive_regret.json"),
    ("patch42_high_fidelity_archive_regret_md", "paper_notes/high_fidelity_archive_regret_patch42_b36/high_fidelity_archive_regret.md"),
    ("patch45_scout_refine_pop16_outer", "paper_notes/patch45_scout_refine_pop16_official_outer_loop/patch42_summary.json"),
    ("patch45_scout_refine_pop16_regret", "paper_notes/high_fidelity_archive_regret_patch45_scout_refine_pop16_b36/high_fidelity_archive_regret.json"),
    ("patch45_threeway_regret", "paper_notes/high_fidelity_archive_regret_patch45_threeway_scout_refine_pop16_b36/high_fidelity_archive_regret.json"),
    ("patch46_balanced_scout_refine_outer", "paper_notes/patch46_scout_refine_balanced_pop16_official_outer_loop/patch42_summary.json"),
    ("patch46_balanced_scout_refine_regret", "paper_notes/high_fidelity_archive_regret_patch46_scout_refine_balanced_pop16_b36/high_fidelity_archive_regret.json"),
    ("patch47_scout_refine_pop16_budget72_outer", "paper_notes/patch47_scout_refine_pop16_official_outer_b72/patch42_summary.json"),
    ("patch47_scout_refine_pop16_budget72_outer_md", "paper_notes/patch47_scout_refine_pop16_official_outer_b72/patch42_summary.md"),
    ("patch47_scout_refine_pop16_budget72_regret", "paper_notes/high_fidelity_archive_regret_patch47_scout_refine_pop16_b72/high_fidelity_archive_regret.json"),
    ("patch47_scout_refine_pop16_budget72_regret_md", "paper_notes/high_fidelity_archive_regret_patch47_scout_refine_pop16_b72/high_fidelity_archive_regret.md"),
    ("patch48_vetted_official_baselines_outer", "paper_notes/patch48_vetted_official_baselines_b72/patch42_summary.json"),
    ("patch48_vetted_official_baselines_outer_md", "paper_notes/patch48_vetted_official_baselines_b72/patch42_summary.md"),
    ("patch48_vetted_official_baselines_regret", "paper_notes/high_fidelity_archive_regret_patch48_vetted_baselines_b72/high_fidelity_archive_regret.json"),
    ("patch48_vetted_official_baselines_regret_md", "paper_notes/high_fidelity_archive_regret_patch48_vetted_baselines_b72/high_fidelity_archive_regret.md"),
    ("patch50_mdqd_age2_portfolio_outer", "paper_notes/patch50_mdqd_age2_portfolio_b72/patch42_summary.json"),
    ("patch50_mdqd_age2_portfolio_outer_md", "paper_notes/patch50_mdqd_age2_portfolio_b72/patch42_summary.md"),
    ("patch50_mdqd_age2_portfolio_regret", "paper_notes/high_fidelity_archive_regret_patch50_portfolio_vs_patch48_b72/high_fidelity_archive_regret.json"),
    ("patch50_mdqd_age2_portfolio_regret_md", "paper_notes/high_fidelity_archive_regret_patch50_portfolio_vs_patch48_b72/high_fidelity_archive_regret.md"),
    ("patch81_coverage_portfolio_outer", "paper_notes/patch81_coverage_portfolio_b72/patch42_summary.json"),
    ("patch81_coverage_portfolio_outer_md", "paper_notes/patch81_coverage_portfolio_b72/patch42_summary.md"),
    ("patch81_coverage_portfolio_decision_json", "paper_notes/patch81_coverage_portfolio_b72/patch81_decision.json"),
    ("patch81_coverage_portfolio_decision_md", "paper_notes/patch81_coverage_portfolio_b72/patch81_decision.md"),
    ("patch81_coverage_portfolio_regret", "paper_notes/high_fidelity_archive_regret_patch81_coverage_portfolio_vs_patch50_b72/high_fidelity_archive_regret.json"),
    ("patch81_coverage_portfolio_regret_md", "paper_notes/high_fidelity_archive_regret_patch81_coverage_portfolio_vs_patch50_b72/high_fidelity_archive_regret.md"),
    ("patch82_portfolio_component_attribution_json", "paper_notes/patch82_portfolio_component_attribution/portfolio_component_attribution.json"),
    ("patch82_portfolio_component_attribution_md", "paper_notes/patch82_portfolio_component_attribution/portfolio_component_attribution.md"),
    ("patch82_portfolio_component_attribution_rows_csv", "paper_notes/patch82_portfolio_component_attribution/portfolio_component_attribution_rows.csv"),
    ("patch82_portfolio_component_attribution_aggregate_csv", "paper_notes/patch82_portfolio_component_attribution/portfolio_component_attribution_aggregate.csv"),
    ("patch83_adaptive_portfolio_outer", "paper_notes/patch83_adaptive_portfolio_b72/patch42_summary.json"),
    ("patch83_adaptive_portfolio_outer_md", "paper_notes/patch83_adaptive_portfolio_b72/patch42_summary.md"),
    ("patch83_adaptive_portfolio_decision_json", "paper_notes/patch83_adaptive_portfolio_b72/patch83_decision.json"),
    ("patch83_adaptive_portfolio_decision_md", "paper_notes/patch83_adaptive_portfolio_b72/patch83_decision.md"),
    ("patch83_adaptive_portfolio_regret_json", "paper_notes/high_fidelity_archive_regret_patch83_adaptive_portfolio_vs_patch50_patch81_b72/high_fidelity_archive_regret.json"),
    ("patch83_adaptive_portfolio_regret_md", "paper_notes/high_fidelity_archive_regret_patch83_adaptive_portfolio_vs_patch50_patch81_b72/high_fidelity_archive_regret.md"),
    ("patch84_strict_adaptive_portfolio_outer", "paper_notes/patch84_strict_adaptive_portfolio_b72/patch42_summary.json"),
    ("patch84_strict_adaptive_portfolio_outer_md", "paper_notes/patch84_strict_adaptive_portfolio_b72/patch42_summary.md"),
    ("patch84_strict_adaptive_portfolio_decision_json", "paper_notes/patch84_strict_adaptive_portfolio_b72/patch84_decision.json"),
    ("patch84_strict_adaptive_portfolio_decision_md", "paper_notes/patch84_strict_adaptive_portfolio_b72/patch84_decision.md"),
    ("patch84_strict_adaptive_portfolio_regret_json", "paper_notes/high_fidelity_archive_regret_patch84_strict_adaptive_vs_patch50_patch81_patch83_b72/high_fidelity_archive_regret.json"),
    ("patch84_strict_adaptive_portfolio_regret_md", "paper_notes/high_fidelity_archive_regret_patch84_strict_adaptive_vs_patch50_patch81_patch83_b72/high_fidelity_archive_regret.md"),
    ("patch85_soft_split_adaptive_portfolio_outer", "paper_notes/patch85_soft_split_adaptive_portfolio_b72/patch42_summary.json"),
    ("patch85_soft_split_adaptive_portfolio_outer_md", "paper_notes/patch85_soft_split_adaptive_portfolio_b72/patch42_summary.md"),
    ("patch85_soft_split_adaptive_portfolio_decision_json", "paper_notes/patch85_soft_split_adaptive_portfolio_b72/patch85_decision.json"),
    ("patch85_soft_split_adaptive_portfolio_decision_md", "paper_notes/patch85_soft_split_adaptive_portfolio_b72/patch85_decision.md"),
    ("patch85_soft_split_adaptive_portfolio_regret_json", "paper_notes/high_fidelity_archive_regret_patch85_soft_split_vs_patch50_patch81_patch83_patch84_b72/high_fidelity_archive_regret.json"),
    ("patch85_soft_split_adaptive_portfolio_regret_md", "paper_notes/high_fidelity_archive_regret_patch85_soft_split_vs_patch50_patch81_patch83_patch84_b72/high_fidelity_archive_regret.md"),
    ("patch86_region_gain_adaptive_portfolio_outer", "paper_notes/patch86_region_gain_adaptive_portfolio_b72/patch42_summary.json"),
    ("patch86_region_gain_adaptive_portfolio_outer_md", "paper_notes/patch86_region_gain_adaptive_portfolio_b72/patch42_summary.md"),
    ("patch86_region_gain_adaptive_portfolio_decision_json", "paper_notes/patch86_region_gain_adaptive_portfolio_b72/patch86_decision.json"),
    ("patch86_region_gain_adaptive_portfolio_decision_md", "paper_notes/patch86_region_gain_adaptive_portfolio_b72/patch86_decision.md"),
    ("patch86_region_gain_adaptive_portfolio_regret_json", "paper_notes/high_fidelity_archive_regret_patch86_region_gain_vs_patch50_patch81_patch83_patch84_patch85_b72/high_fidelity_archive_regret.json"),
    ("patch86_region_gain_adaptive_portfolio_regret_md", "paper_notes/high_fidelity_archive_regret_patch86_region_gain_vs_patch50_patch81_patch83_patch84_patch85_b72/high_fidelity_archive_regret.md"),
    ("patch87_region_frontier_adaptive_portfolio_outer", "paper_notes/patch87_region_frontier_adaptive_portfolio_b72/patch42_summary.json"),
    ("patch87_region_frontier_adaptive_portfolio_outer_md", "paper_notes/patch87_region_frontier_adaptive_portfolio_b72/patch42_summary.md"),
    ("patch87_region_frontier_adaptive_portfolio_decision_json", "paper_notes/patch87_region_frontier_adaptive_portfolio_b72/patch87_decision.json"),
    ("patch87_region_frontier_adaptive_portfolio_decision_md", "paper_notes/patch87_region_frontier_adaptive_portfolio_b72/patch87_decision.md"),
    ("patch87_region_frontier_adaptive_portfolio_regret_json", "paper_notes/high_fidelity_archive_regret_patch87_region_frontier_vs_patch50_patch81_patch83_patch84_patch85_patch86_b72/high_fidelity_archive_regret.json"),
    ("patch87_region_frontier_adaptive_portfolio_regret_md", "paper_notes/high_fidelity_archive_regret_patch87_region_frontier_vs_patch50_patch81_patch83_patch84_patch85_patch86_b72/high_fidelity_archive_regret.md"),
    ("patch88_descriptor_steering_error_json", "paper_notes/patch88_descriptor_steering_error/descriptor_steering_error_audit.json"),
    ("patch88_descriptor_steering_error_md", "paper_notes/patch88_descriptor_steering_error/descriptor_steering_error_audit.md"),
    ("patch88_descriptor_steering_error_entries_csv", "paper_notes/patch88_descriptor_steering_error/descriptor_steering_error_entries.csv"),
    ("patch88_descriptor_steering_error_runs_csv", "paper_notes/patch88_descriptor_steering_error/descriptor_steering_error_runs.csv"),
    ("patch88_descriptor_steering_error_aggregate_csv", "paper_notes/patch88_descriptor_steering_error/descriptor_steering_error_aggregate.csv"),
    ("patch89_region_gain_prescreen_outer", "paper_notes/patch89_region_gain_prescreen_official_outer_b72/patch42_summary.json"),
    ("patch89_region_gain_prescreen_outer_md", "paper_notes/patch89_region_gain_prescreen_official_outer_b72/patch42_summary.md"),
    ("patch89_region_frontier_prescreen_outer", "paper_notes/patch89_region_frontier_prescreen_official_outer_b72/patch42_summary.json"),
    ("patch89_region_frontier_prescreen_outer_md", "paper_notes/patch89_region_frontier_prescreen_official_outer_b72/patch42_summary.md"),
    ("patch89_prescreen_decision_json", "paper_notes/patch89_prescreen_adaptive_portfolio_b72/patch89_decision.json"),
    ("patch89_prescreen_decision_md", "paper_notes/patch89_prescreen_adaptive_portfolio_b72/patch89_decision.md"),
    ("patch89_prescreen_steering_json", "paper_notes/patch89_prescreen_descriptor_steering_b72/descriptor_steering_error_audit.json"),
    ("patch89_prescreen_steering_md", "paper_notes/patch89_prescreen_descriptor_steering_b72/descriptor_steering_error_audit.md"),
    ("patch89_prescreen_regret_json", "paper_notes/high_fidelity_archive_regret_patch89_prescreen_vs_patch50_patch81_patch83_patch84_patch85_patch86_patch87_b72/high_fidelity_archive_regret.json"),
    ("patch89_prescreen_regret_md", "paper_notes/high_fidelity_archive_regret_patch89_prescreen_vs_patch50_patch81_patch83_patch84_patch85_patch86_patch87_b72/high_fidelity_archive_regret.md"),
    ("patch90_target_acquisition_outer", "paper_notes/patch90_target_acquisition_prescreen_official_outer_b36/patch42_summary.json"),
    ("patch90_target_acquisition_outer_md", "paper_notes/patch90_target_acquisition_prescreen_official_outer_b36/patch42_summary.md"),
    ("patch90_target_acquisition_decision_json", "paper_notes/patch90_target_acquisition_prescreen_b36/patch90_decision.json"),
    ("patch90_target_acquisition_decision_md", "paper_notes/patch90_target_acquisition_prescreen_b36/patch90_decision.md"),
    ("patch90_target_acquisition_steering_json", "paper_notes/patch90_target_acquisition_descriptor_steering_b36/descriptor_steering_error_audit.json"),
    ("patch90_target_acquisition_steering_md", "paper_notes/patch90_target_acquisition_descriptor_steering_b36/descriptor_steering_error_audit.md"),
    ("patch90_target_acquisition_regret_json", "paper_notes/high_fidelity_archive_regret_patch90_target_acquisition_b36/high_fidelity_archive_regret.json"),
    ("patch90_target_acquisition_regret_md", "paper_notes/high_fidelity_archive_regret_patch90_target_acquisition_b36/high_fidelity_archive_regret.md"),
    ("patch91_inverse_target_acquisition_outer", "paper_notes/patch91_inverse_target_acquisition_official_outer_b36/patch42_summary.json"),
    ("patch91_inverse_target_acquisition_outer_md", "paper_notes/patch91_inverse_target_acquisition_official_outer_b36/patch42_summary.md"),
    ("patch91_inverse_target_acquisition_decision_json", "paper_notes/patch91_inverse_target_acquisition_b36/patch91_decision.json"),
    ("patch91_inverse_target_acquisition_decision_md", "paper_notes/patch91_inverse_target_acquisition_b36/patch91_decision.md"),
    ("patch91_inverse_target_acquisition_steering_json", "paper_notes/patch91_inverse_target_acquisition_descriptor_steering_b36/descriptor_steering_error_audit.json"),
    ("patch91_inverse_target_acquisition_steering_md", "paper_notes/patch91_inverse_target_acquisition_descriptor_steering_b36/descriptor_steering_error_audit.md"),
    ("patch91_inverse_target_acquisition_regret_json", "paper_notes/high_fidelity_archive_regret_patch91_inverse_target_acquisition_b36/high_fidelity_archive_regret.json"),
    ("patch91_inverse_target_acquisition_regret_md", "paper_notes/high_fidelity_archive_regret_patch91_inverse_target_acquisition_b36/high_fidelity_archive_regret.md"),
    ("patch92_descriptor_landing_script", "scripts/analyze_descriptor_landing_learnability.py"),
    ("patch92_descriptor_landing_json", "paper_notes/patch92_descriptor_landing_learnability/descriptor_landing_learnability.json"),
    ("patch92_descriptor_landing_md", "paper_notes/patch92_descriptor_landing_learnability/descriptor_landing_learnability.md"),
    ("patch92_descriptor_landing_metrics_csv", "paper_notes/patch92_descriptor_landing_learnability/descriptor_landing_model_metrics.csv"),
    ("patch92_descriptor_landing_feature_importance_csv", "paper_notes/patch92_descriptor_landing_learnability/descriptor_landing_feature_importance.csv"),
    ("patch92_descriptor_landing_cell_frequency_csv", "paper_notes/patch92_descriptor_landing_learnability/descriptor_landing_cell_frequency.csv"),
    ("patch92_descriptor_landing_decision_json", "paper_notes/patch92_descriptor_landing_learnability/patch92_decision.json"),
    ("patch92_descriptor_landing_decision_md", "paper_notes/patch92_descriptor_landing_learnability/patch92_decision.md"),
    ("patch93_learned_target_acquisition_outer", "paper_notes/patch93_learned_target_acquisition_official_outer_b36/patch42_summary.json"),
    ("patch93_learned_target_acquisition_outer_md", "paper_notes/patch93_learned_target_acquisition_official_outer_b36/patch42_summary.md"),
    ("patch93_learned_target_acquisition_decision_json", "paper_notes/patch93_learned_target_acquisition_b36/patch93_decision.json"),
    ("patch93_learned_target_acquisition_decision_md", "paper_notes/patch93_learned_target_acquisition_b36/patch93_decision.md"),
    ("patch93_learned_target_acquisition_steering_json", "paper_notes/patch93_learned_target_acquisition_descriptor_steering_b36/descriptor_steering_error_audit.json"),
    ("patch93_learned_target_acquisition_steering_md", "paper_notes/patch93_learned_target_acquisition_descriptor_steering_b36/descriptor_steering_error_audit.md"),
    ("patch93_learned_target_acquisition_regret_json", "paper_notes/high_fidelity_archive_regret_patch93_learned_target_acquisition_b36/high_fidelity_archive_regret.json"),
    ("patch93_learned_target_acquisition_regret_md", "paper_notes/high_fidelity_archive_regret_patch93_learned_target_acquisition_b36/high_fidelity_archive_regret.md"),
    ("patch94_learned_archive_gain_outer", "paper_notes/patch94_learned_archive_gain_official_outer_b36/patch42_summary.json"),
    ("patch94_learned_archive_gain_outer_md", "paper_notes/patch94_learned_archive_gain_official_outer_b36/patch42_summary.md"),
    ("patch94_learned_archive_gain_decision_json", "paper_notes/patch94_learned_archive_gain_b36/patch94_decision.json"),
    ("patch94_learned_archive_gain_decision_md", "paper_notes/patch94_learned_archive_gain_b36/patch94_decision.md"),
    ("patch94_learned_archive_gain_steering_json", "paper_notes/patch94_learned_archive_gain_descriptor_steering_b36/descriptor_steering_error_audit.json"),
    ("patch94_learned_archive_gain_steering_md", "paper_notes/patch94_learned_archive_gain_descriptor_steering_b36/descriptor_steering_error_audit.md"),
    ("patch94_learned_archive_gain_regret_json", "paper_notes/high_fidelity_archive_regret_patch94_learned_archive_gain_b36/high_fidelity_archive_regret.json"),
    ("patch94_learned_archive_gain_regret_md", "paper_notes/high_fidelity_archive_regret_patch94_learned_archive_gain_b36/high_fidelity_archive_regret.md"),
    ("patch94_learned_archive_gain_b72_outer", "paper_notes/patch94_learned_archive_gain_official_outer_b72/patch42_summary.json"),
    ("patch94_learned_archive_gain_b72_outer_md", "paper_notes/patch94_learned_archive_gain_official_outer_b72/patch42_summary.md"),
    ("patch94_learned_archive_gain_b72_decision_json", "paper_notes/patch94_learned_archive_gain_b72/patch94_decision.json"),
    ("patch94_learned_archive_gain_b72_decision_md", "paper_notes/patch94_learned_archive_gain_b72/patch94_decision.md"),
    ("patch94_learned_archive_gain_b72_steering_json", "paper_notes/patch94_learned_archive_gain_descriptor_steering_b72/descriptor_steering_error_audit.json"),
    ("patch94_learned_archive_gain_b72_steering_md", "paper_notes/patch94_learned_archive_gain_descriptor_steering_b72/descriptor_steering_error_audit.md"),
    ("patch94_learned_archive_gain_b72_regret_json", "paper_notes/high_fidelity_archive_regret_patch94_learned_archive_gain_b72/high_fidelity_archive_regret.json"),
    ("patch94_learned_archive_gain_b72_regret_md", "paper_notes/high_fidelity_archive_regret_patch94_learned_archive_gain_b72/high_fidelity_archive_regret.md"),
    ("patch99_official_response_learnability_script", "scripts/analyze_official_response_learnability.py"),
    ("patch99_official_response_learnability_json", "paper_notes/patch99_official_response_learnability_b36_recent/official_response_learnability.json"),
    ("patch99_official_response_learnability_md", "paper_notes/patch99_official_response_learnability_b36_recent/official_response_learnability.md"),
    ("patch100_official_response_b36_outer", "paper_notes/patch100_official_response_surrogate_b36/patch42_summary.json"),
    ("patch100_official_response_b36_outer_md", "paper_notes/patch100_official_response_surrogate_b36/patch42_summary.md"),
    ("patch100_official_response_b36_regret_json", "paper_notes/high_fidelity_archive_regret_patch100_official_response_b36/high_fidelity_archive_regret.json"),
    ("patch100_official_response_b36_regret_md", "paper_notes/high_fidelity_archive_regret_patch100_official_response_b36/high_fidelity_archive_regret.md"),
    ("patch100_official_response_b36_steering_json", "paper_notes/patch100_official_response_descriptor_steering_b36/descriptor_steering_error_audit.json"),
    ("patch100_official_response_b36_steering_md", "paper_notes/patch100_official_response_descriptor_steering_b36/descriptor_steering_error_audit.md"),
    ("patch100_official_response_b72_outer", "paper_notes/patch100_official_response_surrogate_b72/patch42_summary.json"),
    ("patch100_official_response_b72_outer_md", "paper_notes/patch100_official_response_surrogate_b72/patch42_summary.md"),
    ("patch100_official_response_b72_regret_json", "paper_notes/high_fidelity_archive_regret_patch100_official_response_b72/high_fidelity_archive_regret.json"),
    ("patch100_official_response_b72_regret_md", "paper_notes/high_fidelity_archive_regret_patch100_official_response_b72/high_fidelity_archive_regret.md"),
    ("patch100_official_response_b72_steering_json", "paper_notes/patch100_official_response_descriptor_steering_b72/descriptor_steering_error_audit.json"),
    ("patch100_official_response_b72_steering_md", "paper_notes/patch100_official_response_descriptor_steering_b72/descriptor_steering_error_audit.md"),
    ("patch100_official_response_decision_json", "paper_notes/patch100_official_response_surrogate_b72/patch100_decision.json"),
    ("patch100_official_response_decision_md", "paper_notes/patch100_official_response_surrogate_b72/patch100_decision.md"),
    ("patch27_centralized_critic_inner_rl", "results/inner_rl/patch27_centralized_critic*/training_result.json"),
    ("patch27_centralized_critic_checkpoint_eval", "results/checkpoint_eval/patch27_centralized_critic*/checkpoint_eval.json"),
    ("patch27_centralized_critic_gpu_monitor", "results/gpu_monitor/patch27_centralized_critic*/parallel_gpu_train_summary.json"),
    ("patch27_centralized_critic_summary", "paper_notes/patch27_centralized_critic_gpu_smoke/gpu_training_summary.json"),
    ("patch27_centralized_critic_long_summary", "paper_notes/patch27_centralized_critic_long_20260620/gpu_training_summary.json"),
    ("patch28_stabilized_critic_inner_rl", "results/inner_rl/patch28_stabilized_critic*/training_result.json"),
    ("patch28_stabilized_critic_checkpoint_eval", "results/checkpoint_eval/patch28_stabilized_critic*/checkpoint_eval.json"),
    ("patch28_stabilized_critic_gpu_monitor", "results/gpu_monitor/patch28_stabilized_critic*/parallel_gpu_train_summary.json"),
    ("patch28_stabilized_critic_training_summary", "paper_notes/patch28_stabilized_critic_probe_20260620/gpu_training_summary.json"),
    ("patch28_stabilized_critic_checkpoint_summary", "paper_notes/patch28_stabilized_critic_probe_20260620/checkpoint_eval_summary.json"),
    ("patch29_patch28_policy_replay", "results/isaacsim_policy_replay/patch28_stabilized_critic_probe_20260620_*/*_policy_replay_report.json"),
    ("patch29_patch28_dynamic_replay", "results/isaacsim_dynamic_replay/patch28_stabilized_critic_probe_20260620_*/*_dynamic_replay_report.json"),
    ("patch29_patch28_cf2x_video", "results/videos/patch28_*_cf2x_isaacsim.mp4"),
    ("patch29_patch28_cf2x_render_summary", "results/videos/patch28_*_cf2x_isaacsim.render_summary.json"),
    ("patch31_dynamic_selection_gpu_monitor", "results/gpu_monitor/patch31_dynamic_checkpoint_selection_smoke_20260620/parallel_gpu_train_summary.json"),
    ("patch31_dynamic_checkpoint_selection", "results/dynamic_checkpoint_selection/patch31_dynamic_checkpoint_selection_smoke_20260620_*_s149/dynamic_checkpoint_selection.json"),
    ("patch31_selected_dynamic_replay", "results/isaacsim_dynamic_replay/patch31_dynamic_selector_selected_*_s149/*_dynamic_replay_report.json"),
    ("patch32_controller_calibration_selection", "results/dynamic_checkpoint_selection/patch32_controller_*_s149/dynamic_checkpoint_selection.json"),
    ("patch39_dynamic_safety_selection", "results/dynamic_checkpoint_selection/patch39_initial_spacing_repair_robust4_safety_selector_formation_s149/dynamic_checkpoint_selection.json"),
    ("patch39_dynamic_safety_replay", "results/isaacsim_dynamic_replay/patch39_initial_spacing_repair_robust4_safety_selector_formation_s149_seed*/*_dynamic_replay_report.json"),
    ("patch51_cf2x_multirotor_smoke_report", "results/isaaclab_multirotor_cf2x_smoke/cf2x_multirotor_smoke_report.json"),
    ("patch51_cf2x_multirotor_smoke_usd", "results/isaaclab_multirotor_cf2x_smoke/cf2x_multirotor_smoke_scene.usda"),
    ("patch52_cf2x_multirotor_envelope_report", "results/isaaclab_multirotor_cf2x_envelope_patch52/cf2x_multirotor_smoke_report.json"),
    ("patch52_cf2x_multirotor_envelope_usd", "results/isaaclab_multirotor_cf2x_envelope_patch52/cf2x_multirotor_smoke_scene.usda"),
    ("patch53_cf2x_multirotor_hover_pd_report", "results/isaaclab_multirotor_cf2x_hover_pd_patch53/cf2x_multirotor_smoke_report.json"),
    ("patch53_cf2x_multirotor_hover_pd_usd", "results/isaaclab_multirotor_cf2x_hover_pd_patch53/cf2x_multirotor_smoke_scene.usda"),
    ("patch53_cf2x_multirotor_hover_pd_low_sweep_report", "results/isaaclab_multirotor_cf2x_hover_pd_patch53_low_sweep/cf2x_multirotor_smoke_report.json"),
    ("patch53_cf2x_multirotor_hover_pd_low_sweep_usd", "results/isaaclab_multirotor_cf2x_hover_pd_patch53_low_sweep/cf2x_multirotor_smoke_scene.usda"),
    ("patch54_cf2x_multirotor_lateral_tuned_report", "results/isaaclab_multirotor_cf2x_hover_pd_patch54_lateral_tuned/cf2x_multirotor_smoke_report.json"),
    ("patch54_cf2x_multirotor_lateral_tuned_usd", "results/isaaclab_multirotor_cf2x_hover_pd_patch54_lateral_tuned/cf2x_multirotor_smoke_scene.usda"),
    ("patch55_cf2x_multirotor_waypoint_bridge_report", "results/isaaclab_multirotor_cf2x_hover_pd_patch55_waypoint_bridge/cf2x_multirotor_smoke_report.json"),
    ("patch55_cf2x_multirotor_waypoint_bridge_usd", "results/isaaclab_multirotor_cf2x_hover_pd_patch55_waypoint_bridge/cf2x_multirotor_smoke_scene.usda"),
    ("patch56_cf2x_multirotor_policy_trajectory_bridge_report", "results/isaaclab_multirotor_cf2x_hover_pd_patch56_policy_trajectory_bridge_tuned/cf2x_multirotor_smoke_report.json"),
    ("patch56_cf2x_multirotor_policy_trajectory_bridge_usd", "results/isaaclab_multirotor_cf2x_hover_pd_patch56_policy_trajectory_bridge_tuned/cf2x_multirotor_smoke_scene.usda"),
    ("patch57_cf2x_multirotor_multiagent_policy_trajectory_bridge_report", "results/isaaclab_multirotor_cf2x_hover_pd_patch57_multiagent_policy_trajectory_bridge/cf2x_multirotor_smoke_report.json"),
    ("patch57_cf2x_multirotor_multiagent_policy_trajectory_bridge_usd", "results/isaaclab_multirotor_cf2x_hover_pd_patch57_multiagent_policy_trajectory_bridge/cf2x_multirotor_smoke_scene.usda"),
    ("patch58_cf2x_multirotor_dense_multiagent_policy_trajectory_bridge_report", "results/isaaclab_multirotor_cf2x_hover_pd_patch58_dense_multiagent_policy_trajectory_bridge/cf2x_multirotor_smoke_report.json"),
    ("patch58_cf2x_multirotor_dense_multiagent_policy_trajectory_bridge_usd", "results/isaaclab_multirotor_cf2x_hover_pd_patch58_dense_multiagent_policy_trajectory_bridge/cf2x_multirotor_smoke_scene.usda"),
    ("patch59_cf2x_multirotor_formation_dense_multiagent_policy_trajectory_bridge_report", "results/isaaclab_multirotor_cf2x_hover_pd_patch59_formation_dense_multiagent_policy_trajectory_bridge/cf2x_multirotor_smoke_report.json"),
    ("patch59_cf2x_multirotor_formation_dense_multiagent_policy_trajectory_bridge_usd", "results/isaaclab_multirotor_cf2x_hover_pd_patch59_formation_dense_multiagent_policy_trajectory_bridge/cf2x_multirotor_smoke_scene.usda"),
    ("patch60_cf2x_multirotor_online_policy_dense_multiagent_command_bridge_report", "results/isaaclab_multirotor_cf2x_hover_pd_patch60_online_policy_dense_multiagent_command_bridge_full/cf2x_multirotor_smoke_report.json"),
    ("patch60_cf2x_multirotor_online_policy_dense_multiagent_command_bridge_usd", "results/isaaclab_multirotor_cf2x_hover_pd_patch60_online_policy_dense_multiagent_command_bridge_full/cf2x_multirotor_smoke_scene.usda"),
    ("patch60_cf2x_multirotor_online_policy_generated_trajectory", "results/isaaclab_multirotor_cf2x_hover_pd_patch60_online_policy_dense_multiagent_command_bridge_full/cf2x_online_policy_trajectory.json"),
    ("patch61_cf2x_multirotor_online_formation_dense_multiagent_command_bridge_report", "results/isaaclab_multirotor_cf2x_hover_pd_patch61_online_formation_dense_multiagent_command_bridge/cf2x_multirotor_smoke_report.json"),
    ("patch61_cf2x_multirotor_online_formation_dense_multiagent_command_bridge_usd", "results/isaaclab_multirotor_cf2x_hover_pd_patch61_online_formation_dense_multiagent_command_bridge/cf2x_multirotor_smoke_scene.usda"),
    ("patch61_cf2x_multirotor_online_formation_generated_trajectory", "results/isaaclab_multirotor_cf2x_hover_pd_patch61_online_formation_dense_multiagent_command_bridge/cf2x_online_policy_trajectory.json"),
    ("patch62_cf2x_multirotor_online_rescue_slow_timing_dense_multiagent_command_bridge_report", "results/isaaclab_multirotor_cf2x_hover_pd_patch62_online_rescue_slow_timing_dense_multiagent_command_bridge/cf2x_multirotor_smoke_report.json"),
    ("patch62_cf2x_multirotor_online_rescue_slow_timing_dense_multiagent_command_bridge_usd", "results/isaaclab_multirotor_cf2x_hover_pd_patch62_online_rescue_slow_timing_dense_multiagent_command_bridge/cf2x_multirotor_smoke_scene.usda"),
    ("patch62_cf2x_multirotor_online_rescue_slow_timing_generated_trajectory", "results/isaaclab_multirotor_cf2x_hover_pd_patch62_online_rescue_slow_timing_dense_multiagent_command_bridge/cf2x_online_policy_trajectory.json"),
    ("patch63_cf2x_multirotor_online_formation_slow_timing_dense_multiagent_command_bridge_report", "results/isaaclab_multirotor_cf2x_hover_pd_patch63_online_formation_slow_timing_dense_multiagent_command_bridge/cf2x_multirotor_smoke_report.json"),
    ("patch63_cf2x_multirotor_online_formation_slow_timing_dense_multiagent_command_bridge_usd", "results/isaaclab_multirotor_cf2x_hover_pd_patch63_online_formation_slow_timing_dense_multiagent_command_bridge/cf2x_multirotor_smoke_scene.usda"),
    ("patch63_cf2x_multirotor_online_formation_slow_timing_generated_trajectory", "results/isaaclab_multirotor_cf2x_hover_pd_patch63_online_formation_slow_timing_dense_multiagent_command_bridge/cf2x_online_policy_trajectory.json"),
    ("patch64_cf2x_multirotor_online_formation_mid_timing_dense_multiagent_command_bridge_report", "results/isaaclab_multirotor_cf2x_hover_pd_patch64_online_formation_mid_timing_dense_multiagent_command_bridge/cf2x_multirotor_smoke_report.json"),
    ("patch64_cf2x_multirotor_online_formation_mid_timing_dense_multiagent_command_bridge_usd", "results/isaaclab_multirotor_cf2x_hover_pd_patch64_online_formation_mid_timing_dense_multiagent_command_bridge/cf2x_multirotor_smoke_scene.usda"),
    ("patch64_cf2x_multirotor_online_formation_mid_timing_generated_trajectory", "results/isaaclab_multirotor_cf2x_hover_pd_patch64_online_formation_mid_timing_dense_multiagent_command_bridge/cf2x_online_policy_trajectory.json"),
    ("patch65_cf2x_multirotor_online_rescue_mid_timing_dense_multiagent_command_bridge_report", "results/isaaclab_multirotor_cf2x_hover_pd_patch65_online_rescue_mid_timing_dense_multiagent_command_bridge/cf2x_multirotor_smoke_report.json"),
    ("patch65_cf2x_multirotor_online_rescue_mid_timing_dense_multiagent_command_bridge_usd", "results/isaaclab_multirotor_cf2x_hover_pd_patch65_online_rescue_mid_timing_dense_multiagent_command_bridge/cf2x_multirotor_smoke_scene.usda"),
    ("patch65_cf2x_multirotor_online_rescue_mid_timing_generated_trajectory", "results/isaaclab_multirotor_cf2x_hover_pd_patch65_online_rescue_mid_timing_dense_multiagent_command_bridge/cf2x_online_policy_trajectory.json"),
    ("patch66_cf2x_timing_sweep_summary", "paper_notes/cf2x_timing_sweep_patch66/cf2x_timing_sweep_summary.json"),
    ("patch66_cf2x_timing_sweep_markdown", "paper_notes/cf2x_timing_sweep_patch66/cf2x_timing_sweep_summary.md"),
    ("patch66_cf2x_timing_sweep_csv", "paper_notes/cf2x_timing_sweep_patch66/cf2x_timing_sweep_summary.csv"),
    ("patch67_cf2x_rescue_tracker_telemetry_report", "results/isaaclab_multirotor_cf2x_hover_pd_patch67_rescue_best_timing_tracker_telemetry/cf2x_multirotor_smoke_report.json"),
    ("patch67_cf2x_rescue_tracker_telemetry_json", "results/isaaclab_multirotor_cf2x_hover_pd_patch67_rescue_best_timing_tracker_telemetry/cf2x_tracking_telemetry.json"),
    ("patch67_cf2x_formation_tracker_telemetry_report", "results/isaaclab_multirotor_cf2x_hover_pd_patch67_formation_best_timing_tracker_telemetry/cf2x_multirotor_smoke_report.json"),
    ("patch67_cf2x_formation_tracker_telemetry_json", "results/isaaclab_multirotor_cf2x_hover_pd_patch67_formation_best_timing_tracker_telemetry/cf2x_tracking_telemetry.json"),
    ("patch68_cf2x_tracker_telemetry_summary", "paper_notes/cf2x_tracker_telemetry_patch68/cf2x_tracker_telemetry_summary.json"),
    ("patch68_cf2x_tracker_telemetry_markdown", "paper_notes/cf2x_tracker_telemetry_patch68/cf2x_tracker_telemetry_summary.md"),
    ("patch68_cf2x_tracker_telemetry_csv", "paper_notes/cf2x_tracker_telemetry_patch68/cf2x_tracker_telemetry_timeseries.csv"),
    ("patch68_cf2x_tracker_telemetry_figure", "figures/cf2x_tracker_telemetry_patch68/cf2x_tracker_telemetry_timeseries.svg"),
    ("patch69_cf2x_rescue_action_labeled_tracker_telemetry_report", "results/isaaclab_multirotor_cf2x_hover_pd_patch69_rescue_action_labeled_tracker_telemetry/cf2x_multirotor_smoke_report.json"),
    ("patch69_cf2x_rescue_action_labeled_tracker_telemetry_json", "results/isaaclab_multirotor_cf2x_hover_pd_patch69_rescue_action_labeled_tracker_telemetry/cf2x_tracking_telemetry.json"),
    ("patch69_cf2x_formation_action_labeled_tracker_telemetry_report", "results/isaaclab_multirotor_cf2x_hover_pd_patch69_formation_action_labeled_tracker_telemetry/cf2x_multirotor_smoke_report.json"),
    ("patch69_cf2x_formation_action_labeled_tracker_telemetry_json", "results/isaaclab_multirotor_cf2x_hover_pd_patch69_formation_action_labeled_tracker_telemetry/cf2x_tracking_telemetry.json"),
    ("patch70_cf2x_tracker_dataset_summary", "paper_notes/cf2x_tracker_dataset_patch70/cf2x_tracker_dataset_summary.json"),
    ("patch70_cf2x_tracker_dataset_jsonl", "paper_notes/cf2x_tracker_dataset_patch70/cf2x_tracker_dataset.jsonl"),
    ("patch70_cf2x_tracker_dataset_csv", "paper_notes/cf2x_tracker_dataset_patch70/cf2x_tracker_dataset.csv"),
    ("patch70_cf2x_tracker_dataset_npz", "paper_notes/cf2x_tracker_dataset_patch70/cf2x_tracker_dataset.npz"),
    ("patch71_cf2x_tracker_imitation_summary", "results/cf2x_tracker_imitation_patch71/cf2x_tracker_imitation_summary.json"),
    ("patch71_cf2x_tracker_imitation_model", "results/cf2x_tracker_imitation_patch71/cf2x_tracker_imitation_model.pt"),
    ("patch71_cf2x_tracker_imitation_predictions", "results/cf2x_tracker_imitation_patch71/cf2x_tracker_imitation_val_predictions.csv"),
    ("patch72_cf2x_tracker_imitation_error_summary", "results/cf2x_tracker_imitation_patch72_error_audit/cf2x_tracker_imitation_summary.json"),
    ("patch72_cf2x_tracker_imitation_error_model", "results/cf2x_tracker_imitation_patch72_error_audit/cf2x_tracker_imitation_model.pt"),
    ("patch72_cf2x_tracker_imitation_error_predictions", "results/cf2x_tracker_imitation_patch72_error_audit/cf2x_tracker_imitation_val_predictions.csv"),
    ("patch73_cf2x_rescue_early_dense_tracker_report", "results/isaaclab_multirotor_cf2x_hover_pd_patch73_rescue_early_dense_tracker_telemetry/cf2x_multirotor_smoke_report.json"),
    ("patch73_cf2x_rescue_early_dense_tracker_json", "results/isaaclab_multirotor_cf2x_hover_pd_patch73_rescue_early_dense_tracker_telemetry/cf2x_tracking_telemetry.json"),
    ("patch73_cf2x_formation_early_dense_tracker_report", "results/isaaclab_multirotor_cf2x_hover_pd_patch73_formation_early_dense_tracker_telemetry/cf2x_multirotor_smoke_report.json"),
    ("patch73_cf2x_formation_early_dense_tracker_json", "results/isaaclab_multirotor_cf2x_hover_pd_patch73_formation_early_dense_tracker_telemetry/cf2x_tracking_telemetry.json"),
    ("patch73_cf2x_tracker_dataset_summary", "paper_notes/cf2x_tracker_dataset_patch73_early_dense/cf2x_tracker_dataset_summary.json"),
    ("patch73_cf2x_tracker_imitation_summary", "results/cf2x_tracker_imitation_patch73_early_dense/cf2x_tracker_imitation_summary.json"),
    ("patch74_cf2x_tracker_imitation_summary", "results/cf2x_tracker_imitation_patch74_early_dense_balanced_split/cf2x_tracker_imitation_summary.json"),
    ("patch74_cf2x_tracker_imitation_model", "results/cf2x_tracker_imitation_patch74_early_dense_balanced_split/cf2x_tracker_imitation_model.pt"),
    ("patch74_cf2x_tracker_imitation_predictions", "results/cf2x_tracker_imitation_patch74_early_dense_balanced_split/cf2x_tracker_imitation_val_predictions.csv"),
    ("patch74_cf2x_tracker_imitation_progress_json", "paper_notes/cf2x_tracker_imitation_patch74_progress/cf2x_tracker_imitation_progress_summary.json"),
    ("patch74_cf2x_tracker_imitation_progress_md", "paper_notes/cf2x_tracker_imitation_patch74_progress/cf2x_tracker_imitation_progress_summary.md"),
    ("patch75_cf2x_rescue_tracker_shadow_report", "results/isaaclab_multirotor_cf2x_hover_pd_patch75_rescue_tracker_shadow_inference/cf2x_multirotor_smoke_report.json"),
    ("patch75_cf2x_rescue_tracker_shadow_json", "results/isaaclab_multirotor_cf2x_hover_pd_patch75_rescue_tracker_shadow_inference/cf2x_tracking_telemetry.json"),
    ("patch75_cf2x_rescue_tracker_shadow_usd", "results/isaaclab_multirotor_cf2x_hover_pd_patch75_rescue_tracker_shadow_inference/cf2x_multirotor_smoke_scene.usda"),
    ("patch75_cf2x_formation_tracker_shadow_report", "results/isaaclab_multirotor_cf2x_hover_pd_patch75_formation_tracker_shadow_inference/cf2x_multirotor_smoke_report.json"),
    ("patch75_cf2x_formation_tracker_shadow_json", "results/isaaclab_multirotor_cf2x_hover_pd_patch75_formation_tracker_shadow_inference/cf2x_tracking_telemetry.json"),
    ("patch75_cf2x_formation_tracker_shadow_usd", "results/isaaclab_multirotor_cf2x_hover_pd_patch75_formation_tracker_shadow_inference/cf2x_multirotor_smoke_scene.usda"),
    ("patch75_cf2x_tracker_shadow_summary_json", "paper_notes/cf2x_tracker_shadow_patch75/cf2x_tracker_shadow_patch75_summary.json"),
    ("patch75_cf2x_tracker_shadow_summary_csv", "paper_notes/cf2x_tracker_shadow_patch75/cf2x_tracker_shadow_patch75_summary.csv"),
    ("patch75_cf2x_tracker_shadow_summary_md", "paper_notes/cf2x_tracker_shadow_patch75/cf2x_tracker_shadow_patch75_summary.md"),
    ("patch76_cf2x_rescue_guarded_tracker_report", "results/isaaclab_multirotor_cf2x_patch76_rescue_guarded_blend_state_g00075_a005_xy010/cf2x_multirotor_smoke_report.json"),
    ("patch76_cf2x_rescue_guarded_tracker_json", "results/isaaclab_multirotor_cf2x_patch76_rescue_guarded_blend_state_g00075_a005_xy010/cf2x_tracking_telemetry.json"),
    ("patch76_cf2x_formation_guarded_tracker_report", "results/isaaclab_multirotor_cf2x_patch76_formation_guarded_blend_state_g00075_a005_xy010/cf2x_multirotor_smoke_report.json"),
    ("patch76_cf2x_formation_guarded_tracker_json", "results/isaaclab_multirotor_cf2x_patch76_formation_guarded_blend_state_g00075_a005_xy010/cf2x_tracking_telemetry.json"),
    ("patch76_cf2x_guarded_tracker_summary_json", "paper_notes/cf2x_guarded_tracker_patch76/cf2x_guarded_tracker_patch76_summary.json"),
    ("patch76_cf2x_guarded_tracker_summary_csv", "paper_notes/cf2x_guarded_tracker_patch76/cf2x_guarded_tracker_patch76_summary.csv"),
    ("patch76_cf2x_guarded_tracker_summary_md", "paper_notes/cf2x_guarded_tracker_patch76/cf2x_guarded_tracker_patch76_summary.md"),
    ("patch77_cf2x_guarded_tracker_robustness_reports", "results/isaaclab_multirotor_cf2x_patch77_*/*cf2x_multirotor_smoke_report.json"),
    ("patch77_cf2x_guarded_tracker_robustness_json", "paper_notes/cf2x_guarded_tracker_patch77_robustness/cf2x_guarded_tracker_patch77_robustness.json"),
    ("patch77_cf2x_guarded_tracker_robustness_csv", "paper_notes/cf2x_guarded_tracker_patch77_robustness/cf2x_guarded_tracker_patch77_robustness.csv"),
    ("patch77_cf2x_guarded_tracker_robustness_md", "paper_notes/cf2x_guarded_tracker_patch77_robustness/cf2x_guarded_tracker_patch77_robustness.md"),
    ("patch78_cf2x_guarded_tracker_collective_reports", "results/isaaclab_multirotor_cf2x_patch78_*/*cf2x_multirotor_smoke_report.json"),
    ("patch78_cf2x_guarded_tracker_collective_json", "paper_notes/cf2x_guarded_tracker_patch78_collective/cf2x_guarded_tracker_patch78_collective.json"),
    ("patch78_cf2x_guarded_tracker_collective_csv", "paper_notes/cf2x_guarded_tracker_patch78_collective/cf2x_guarded_tracker_patch78_collective.csv"),
    ("patch78_cf2x_guarded_tracker_collective_md", "paper_notes/cf2x_guarded_tracker_patch78_collective/cf2x_guarded_tracker_patch78_collective.md"),
    ("patch79_theory_hardening_note", "paper_notes/patch79_descriptor_conditioned_theory/patch79_theory_hardening.md"),
    ("patch79_theory_hardening_summary", "paper_notes/patch79_descriptor_conditioned_theory/patch79_theory_hardening_summary.json"),
    ("patch79_theory_hardening_audit_md", "paper_notes/patch79_descriptor_conditioned_theory/patch79_theory_hardening_audit.md"),
    ("patch117_theory_closure_note", "paper_notes/patch117_theory_closure/patch117_theory_closure.md"),
    ("patch117_theory_closure_audit", "paper_notes/patch117_theory_closure/patch117_theory_closure_audit.json"),
    ("patch117_theory_closure_decision", "paper_notes/patch117_theory_closure/patch117_decision.json"),
    ("patch118_descriptor_validity_script", "scripts/analyze_descriptor_validity_patch118.py"),
    ("patch118_descriptor_validity_json", "paper_notes/patch118_descriptor_validity/descriptor_validity_patch118.json"),
    ("patch118_descriptor_validity_md", "paper_notes/patch118_descriptor_validity/descriptor_validity_patch118.md"),
    ("patch118_descriptor_validity_relationships_csv", "paper_notes/patch118_descriptor_validity/descriptor_validity_relationships.csv"),
    ("patch118_descriptor_validity_ablation_csv", "paper_notes/patch118_descriptor_validity/descriptor_validity_ablation.csv"),
    ("patch118_descriptor_validity_cells_csv", "paper_notes/patch118_descriptor_validity/descriptor_validity_cells.csv"),
    ("patch118_descriptor_validity_decision_json", "paper_notes/patch118_descriptor_validity/patch118_decision.json"),
    ("patch118_descriptor_validity_decision_md", "paper_notes/patch118_descriptor_validity/patch118_decision.md"),
    ("patch119_pvoi_term_ablation_script", "scripts/analyze_pvoi_term_ablation_patch119.py"),
    ("patch119_pvoi_term_ablation_json", "paper_notes/patch119_pvoi_term_ablation/pvoi_term_ablation_patch119.json"),
    ("patch119_pvoi_term_ablation_md", "paper_notes/patch119_pvoi_term_ablation/pvoi_term_ablation_patch119.md"),
    ("patch119_pvoi_term_ablation_selected_summary_csv", "paper_notes/patch119_pvoi_term_ablation/pvoi_term_ablation_selected_policy_summary.csv"),
    ("patch119_pvoi_term_ablation_comparison_summary_csv", "paper_notes/patch119_pvoi_term_ablation/pvoi_term_ablation_comparison_summary.csv"),
    ("patch119_pvoi_term_ablation_decision_json", "paper_notes/patch119_pvoi_term_ablation/patch119_decision.json"),
    ("patch119_pvoi_term_ablation_decision_md", "paper_notes/patch119_pvoi_term_ablation/patch119_decision.md"),
    ("patch120_active_pvoi_outer_summary", "paper_notes/patch120_active_pvoi_response_b36/patch42_summary.json"),
    ("patch120_active_pvoi_outer_md", "paper_notes/patch120_active_pvoi_response_b36/patch42_summary.md"),
    ("patch120_active_pvoi_decision_json", "paper_notes/patch120_active_pvoi_response_b36/patch120_decision.json"),
    ("patch120_active_pvoi_decision_md", "paper_notes/patch120_active_pvoi_response_b36/patch120_decision.md"),
    ("patch120_active_pvoi_regret_json", "paper_notes/high_fidelity_archive_regret_patch120_active_pvoi_core_b36/high_fidelity_archive_regret.json"),
    ("patch120_active_pvoi_regret_md", "paper_notes/high_fidelity_archive_regret_patch120_active_pvoi_core_b36/high_fidelity_archive_regret.md"),
    ("patch120_active_pvoi_steering_json", "paper_notes/patch120_active_pvoi_response_descriptor_steering_b36/descriptor_steering_error_audit.json"),
    ("patch120_active_pvoi_steering_md", "paper_notes/patch120_active_pvoi_response_descriptor_steering_b36/descriptor_steering_error_audit.md"),
    ("patch121_active_pvoi_quality_guard_outer_summary", "paper_notes/patch121_active_pvoi_quality_guard_response_b36/patch42_summary.json"),
    ("patch121_active_pvoi_quality_guard_outer_md", "paper_notes/patch121_active_pvoi_quality_guard_response_b36/patch42_summary.md"),
    ("patch121_active_pvoi_quality_guard_decision_json", "paper_notes/patch121_active_pvoi_quality_guard_response_b36/patch121_decision.json"),
    ("patch121_active_pvoi_quality_guard_decision_md", "paper_notes/patch121_active_pvoi_quality_guard_response_b36/patch121_decision.md"),
    ("patch121_active_pvoi_quality_guard_regret_json", "paper_notes/high_fidelity_archive_regret_patch121_active_pvoi_quality_guard_b36/high_fidelity_archive_regret.json"),
    ("patch121_active_pvoi_quality_guard_regret_md", "paper_notes/high_fidelity_archive_regret_patch121_active_pvoi_quality_guard_b36/high_fidelity_archive_regret.md"),
    ("patch121_active_pvoi_quality_guard_steering_json", "paper_notes/patch121_active_pvoi_quality_guard_response_descriptor_steering_b36/descriptor_steering_error_audit.json"),
    ("patch121_active_pvoi_quality_guard_steering_md", "paper_notes/patch121_active_pvoi_quality_guard_response_descriptor_steering_b36/descriptor_steering_error_audit.md"),
    ("patch122_posterior_gap_active_pvoi_outer_summary", "paper_notes/patch122_posterior_gap_active_pvoi_response_b36/patch42_summary.json"),
    ("patch122_posterior_gap_active_pvoi_outer_md", "paper_notes/patch122_posterior_gap_active_pvoi_response_b36/patch42_summary.md"),
    ("patch122_posterior_gap_active_pvoi_decision_json", "paper_notes/patch122_posterior_gap_active_pvoi_response_b36/patch122_decision.json"),
    ("patch122_posterior_gap_active_pvoi_decision_md", "paper_notes/patch122_posterior_gap_active_pvoi_response_b36/patch122_decision.md"),
    ("patch122_posterior_gap_active_pvoi_regret_json", "paper_notes/high_fidelity_archive_regret_patch122_posterior_gap_active_pvoi_b36/high_fidelity_archive_regret.json"),
    ("patch122_posterior_gap_active_pvoi_regret_md", "paper_notes/high_fidelity_archive_regret_patch122_posterior_gap_active_pvoi_b36/high_fidelity_archive_regret.md"),
    ("patch122_posterior_gap_active_pvoi_steering_json", "paper_notes/patch122_posterior_gap_active_pvoi_response_descriptor_steering_b36/descriptor_steering_error_audit.json"),
    ("patch122_posterior_gap_active_pvoi_steering_md", "paper_notes/patch122_posterior_gap_active_pvoi_response_descriptor_steering_b36/descriptor_steering_error_audit.md"),
    ("patch123_feasible_posterior_gap_outer_summary", "paper_notes/patch123_feasible_posterior_gap_response_b36/patch42_summary.json"),
    ("patch123_feasible_posterior_gap_outer_md", "paper_notes/patch123_feasible_posterior_gap_response_b36/patch42_summary.md"),
    ("patch123_feasible_posterior_gap_decision_json", "paper_notes/patch123_feasible_posterior_gap_response_b36/patch123_decision.json"),
    ("patch123_feasible_posterior_gap_decision_md", "paper_notes/patch123_feasible_posterior_gap_response_b36/patch123_decision.md"),
    ("patch123_feasible_posterior_gap_regret_json", "paper_notes/high_fidelity_archive_regret_patch123_feasible_posterior_gap_b36/high_fidelity_archive_regret.json"),
    ("patch123_feasible_posterior_gap_regret_md", "paper_notes/high_fidelity_archive_regret_patch123_feasible_posterior_gap_b36/high_fidelity_archive_regret.md"),
    ("patch123_feasible_posterior_gap_steering_json", "paper_notes/patch123_feasible_posterior_gap_response_descriptor_steering_b36/descriptor_steering_error_audit.json"),
    ("patch123_feasible_posterior_gap_steering_md", "paper_notes/patch123_feasible_posterior_gap_response_descriptor_steering_b36/descriptor_steering_error_audit.md"),
    ("patch124_inverse_feasible_posterior_gap_outer_summary", "paper_notes/patch124_inverse_feasible_posterior_gap_response_b36/patch42_summary.json"),
    ("patch124_inverse_feasible_posterior_gap_outer_md", "paper_notes/patch124_inverse_feasible_posterior_gap_response_b36/patch42_summary.md"),
    ("patch124_inverse_feasible_posterior_gap_decision_json", "paper_notes/patch124_inverse_feasible_posterior_gap_response_b36/patch124_decision.json"),
    ("patch124_inverse_feasible_posterior_gap_decision_md", "paper_notes/patch124_inverse_feasible_posterior_gap_response_b36/patch124_decision.md"),
    ("patch124_inverse_feasible_posterior_gap_regret_json", "paper_notes/high_fidelity_archive_regret_patch124_inverse_feasible_posterior_gap_b36/high_fidelity_archive_regret.json"),
    ("patch124_inverse_feasible_posterior_gap_regret_md", "paper_notes/high_fidelity_archive_regret_patch124_inverse_feasible_posterior_gap_b36/high_fidelity_archive_regret.md"),
    ("patch124_inverse_feasible_posterior_gap_steering_json", "paper_notes/patch124_inverse_feasible_posterior_gap_response_descriptor_steering_b36/descriptor_steering_error_audit.json"),
    ("patch124_inverse_feasible_posterior_gap_steering_md", "paper_notes/patch124_inverse_feasible_posterior_gap_response_descriptor_steering_b36/descriptor_steering_error_audit.md"),
    ("patch125_coverage_gated_inverse_pvoi_outer_summary", "paper_notes/patch125_coverage_gated_inverse_pvoi_response_b36/patch42_summary.json"),
    ("patch125_coverage_gated_inverse_pvoi_outer_md", "paper_notes/patch125_coverage_gated_inverse_pvoi_response_b36/patch42_summary.md"),
    ("patch125_coverage_gated_inverse_pvoi_decision_json", "paper_notes/patch125_coverage_gated_inverse_pvoi_response_b36/patch125_decision.json"),
    ("patch125_coverage_gated_inverse_pvoi_decision_md", "paper_notes/patch125_coverage_gated_inverse_pvoi_response_b36/patch125_decision.md"),
    ("patch125_coverage_gated_inverse_pvoi_regret_json", "paper_notes/high_fidelity_archive_regret_patch125_coverage_gated_inverse_pvoi_b36/high_fidelity_archive_regret.json"),
    ("patch125_coverage_gated_inverse_pvoi_regret_md", "paper_notes/high_fidelity_archive_regret_patch125_coverage_gated_inverse_pvoi_b36/high_fidelity_archive_regret.md"),
    ("patch125_coverage_gated_inverse_pvoi_steering_json", "paper_notes/patch125_coverage_gated_inverse_pvoi_response_descriptor_steering_b36/descriptor_steering_error_audit.json"),
    ("patch125_coverage_gated_inverse_pvoi_steering_md", "paper_notes/patch125_coverage_gated_inverse_pvoi_response_descriptor_steering_b36/descriptor_steering_error_audit.md"),
    ("patch126_quality_preserving_coverage_gated_inverse_pvoi_outer_summary", "paper_notes/patch126_quality_preserving_coverage_gated_inverse_pvoi_response_b36/patch42_summary.json"),
    ("patch126_quality_preserving_coverage_gated_inverse_pvoi_outer_md", "paper_notes/patch126_quality_preserving_coverage_gated_inverse_pvoi_response_b36/patch42_summary.md"),
    ("patch126_quality_preserving_coverage_gated_inverse_pvoi_decision_json", "paper_notes/patch126_quality_preserving_coverage_gated_inverse_pvoi_response_b36/patch126_decision.json"),
    ("patch126_quality_preserving_coverage_gated_inverse_pvoi_decision_md", "paper_notes/patch126_quality_preserving_coverage_gated_inverse_pvoi_response_b36/patch126_decision.md"),
    ("patch126_quality_preserving_coverage_gated_inverse_pvoi_regret_json", "paper_notes/high_fidelity_archive_regret_patch126_quality_preserving_coverage_gated_inverse_pvoi_b36_s7_s11_s19/high_fidelity_archive_regret.json"),
    ("patch126_quality_preserving_coverage_gated_inverse_pvoi_regret_md", "paper_notes/high_fidelity_archive_regret_patch126_quality_preserving_coverage_gated_inverse_pvoi_b36_s7_s11_s19/high_fidelity_archive_regret.md"),
    ("patch126_quality_preserving_coverage_gated_inverse_pvoi_steering_json", "paper_notes/patch126_quality_preserving_coverage_gated_inverse_pvoi_response_descriptor_steering_b36/descriptor_steering_error_audit.json"),
    ("patch126_quality_preserving_coverage_gated_inverse_pvoi_steering_md", "paper_notes/patch126_quality_preserving_coverage_gated_inverse_pvoi_response_descriptor_steering_b36/descriptor_steering_error_audit.md"),
    ("patch127_cell_pareto_nodegrade_outer_summary", "paper_notes/patch127_cell_pareto_nodegrade_response_b36/patch42_summary.json"),
    ("patch127_cell_pareto_nodegrade_outer_md", "paper_notes/patch127_cell_pareto_nodegrade_response_b36/patch42_summary.md"),
    ("patch127_cell_pareto_nodegrade_decision_json", "paper_notes/patch127_cell_pareto_nodegrade_response_b36/patch127_decision.json"),
    ("patch127_cell_pareto_nodegrade_decision_md", "paper_notes/patch127_cell_pareto_nodegrade_response_b36/patch127_decision.md"),
    ("patch127_cell_pareto_nodegrade_regret_json", "paper_notes/high_fidelity_archive_regret_patch127_cell_pareto_nodegrade_b36_s7_s11_s19/high_fidelity_archive_regret.json"),
    ("patch127_cell_pareto_nodegrade_regret_md", "paper_notes/high_fidelity_archive_regret_patch127_cell_pareto_nodegrade_b36_s7_s11_s19/high_fidelity_archive_regret.md"),
    ("patch127_cell_pareto_nodegrade_steering_json", "paper_notes/patch127_cell_pareto_nodegrade_response_descriptor_steering_b36/descriptor_steering_error_audit.json"),
    ("patch127_cell_pareto_nodegrade_steering_md", "paper_notes/patch127_cell_pareto_nodegrade_response_descriptor_steering_b36/descriptor_steering_error_audit.md"),
    ("patch128_2027_method_pivot_plan", "paper_notes/patch128_learned_descriptor_pivot/patch128_2027_method_pivot_plan.json"),
    ("patch128_learned_descriptor_dataset", "paper_notes/patch128_learned_descriptor_pivot/dataset_summary.json"),
    ("patch128_learned_descriptor_audit", "paper_notes/patch128_learned_descriptor_pivot/learned_descriptor_audit.json"),
    ("patch128_trajectory_contract_smoke_dataset", "paper_notes/patch128_trajectory_contract_smoke_dataset/dataset_summary.json"),
    ("patch128_trajectory_contract_smoke_evaluations", "results/patch128_trajectory_contract_smoke_s128/evaluations.jsonl"),
    ("patch128_trajectory_contract_smoke_artifacts", "results/patch128_trajectory_contract_smoke_s128/trajectories/*.json"),
    ("patch129_trajectory_collect_b24_dataset", "paper_notes/patch128_trajectory_collect_b24_s129_dataset/dataset_summary.json"),
    ("patch129_trajectory_collect_b24_audit", "paper_notes/patch128_trajectory_collect_b24_s129_audit/learned_descriptor_audit.json"),
    ("patch129_encoder_smoke_json", "paper_notes/patch129_learned_descriptor_encoder_smoke/learned_descriptor_encoder_smoke.json"),
    ("patch129_encoder_smoke_model", "paper_notes/patch129_learned_descriptor_encoder_smoke/learned_descriptor_encoder_smoke.pt"),
    ("patch129_sarenv_trajectory_artifacts", "results/patch128_trajectory_collect_sarenv_b24_s129/trajectories/*.json"),
    ("patch129_marvel_trajectory_artifacts", "results/patch128_trajectory_collect_marvel_b24_s129/trajectories/*.json"),
    ("patch130_three_upgrade_decision_json", "paper_notes/patch130_three_upgrade_trend_decision.json"),
    ("patch130_three_upgrade_decision_md", "paper_notes/patch130_three_upgrade_trend_decision.md"),
    ("patch130_trajectory_collect_b72_dataset", "paper_notes/patch130_trajectory_collect_b72_s130_dataset/dataset_summary.json"),
    ("patch130_trajectory_collect_b72_audit", "paper_notes/patch130_trajectory_collect_b72_s130_audit/learned_descriptor_audit.json"),
    ("patch130_encoder_smoke_json", "paper_notes/patch130_learned_descriptor_encoder_b72_s130/learned_descriptor_encoder_smoke.json"),
    ("patch130_encoder_smoke_model", "paper_notes/patch130_learned_descriptor_encoder_b72_s130/learned_descriptor_encoder_smoke.pt"),
    ("patch130_sarenv_trajectory_artifacts", "results/patch130_trajectory_collect_sarenv_b72_s130/trajectories/*.json"),
    ("patch130_marvel_trajectory_artifacts", "results/patch130_trajectory_collect_marvel_b72_s130/trajectories/*.json"),
    ("patch131_landing_aware_json", "paper_notes/patch131_landing_aware_learned_descriptor/landing_aware_learned_descriptor.json"),
    ("patch131_landing_aware_model", "paper_notes/patch131_landing_aware_learned_descriptor/landing_aware_learned_descriptor.pt"),
    ("patch131_landing_aware_decision_json", "paper_notes/patch131_landing_aware_learned_descriptor/patch131_decision.json"),
    ("patch131_landing_aware_decision_md", "paper_notes/patch131_landing_aware_learned_descriptor/patch131_decision.md"),
    ("patch131_landing_aware_variant_jsons", "paper_notes/patch131_landing_aware_learned_descriptor*/landing_aware_learned_descriptor.json"),
    ("patch132_hierarchical_json", "paper_notes/patch132_hierarchical_learned_descriptor/hierarchical_learned_descriptor.json"),
    ("patch132_hierarchical_model", "paper_notes/patch132_hierarchical_learned_descriptor/hierarchical_learned_descriptor.pt"),
    ("patch132_hierarchical_decision_json", "paper_notes/patch132_hierarchical_learned_descriptor/patch132_decision.json"),
    ("patch132_hierarchical_decision_md", "paper_notes/patch132_hierarchical_learned_descriptor/patch132_decision.md"),
    ("patch132_hierarchical_variant_jsons", "paper_notes/patch132_hierarchical_learned_descriptor*/hierarchical_learned_descriptor.json"),
    ("patch133_runtime_communication_json", "paper_notes/patch133_runtime_communication_telemetry/runtime_communication_telemetry.json"),
    ("patch133_runtime_communication_md", "paper_notes/patch133_runtime_communication_telemetry/runtime_communication_telemetry.md"),
    ("patch133_runtime_communication_evaluations", "results/patch133_runtime_communication_telemetry_smoke/evaluations.jsonl"),
    ("patch133_runtime_communication_dataset", "paper_notes/patch133_runtime_communication_telemetry_dataset/dataset_summary.json"),
    ("patch133_runtime_communication_dataset_rows", "paper_notes/patch133_runtime_communication_telemetry_dataset/learned_descriptor_dataset.jsonl"),
    ("patch134_telemetry_descriptor_json", "paper_notes/patch134_telemetry_learned_descriptor/telemetry_learned_descriptor.json"),
    ("patch134_telemetry_descriptor_md", "paper_notes/patch134_telemetry_learned_descriptor/telemetry_learned_descriptor.md"),
    ("patch134_telemetry_descriptor_model", "paper_notes/patch134_telemetry_learned_descriptor/telemetry_learned_descriptor.pt"),
    ("patch134_telemetry_dataset", "paper_notes/patch134_telemetry_collect_b72_s134_dataset/dataset_summary.json"),
    ("patch134_telemetry_dataset_rows", "paper_notes/patch134_telemetry_collect_b72_s134_dataset/learned_descriptor_dataset.jsonl"),
    ("patch135_guarded_shadow_json", "paper_notes/patch135_guarded_learned_descriptor_shadow_b36/patch135_guarded_learned_descriptor_shadow.json"),
    ("patch135_guarded_shadow_md", "paper_notes/patch135_guarded_learned_descriptor_shadow_b36/patch135_guarded_learned_descriptor_shadow.md"),
    ("patch135_guarded_shadow_aggregate_csv", "paper_notes/patch135_guarded_learned_descriptor_shadow_b36/patch135_shadow_aggregate.csv"),
    ("patch135_guarded_shadow_rows_csv", "paper_notes/patch135_guarded_learned_descriptor_shadow_b36/patch135_shadow_rows.csv"),
    ("patch136_soft_archive_shadow_json", "paper_notes/patch136_soft_archive_shadow_b36/patch136_soft_archive_shadow.json"),
    ("patch136_soft_archive_shadow_md", "paper_notes/patch136_soft_archive_shadow_b36/patch136_soft_archive_shadow.md"),
    ("patch136_soft_archive_shadow_aggregate_csv", "paper_notes/patch136_soft_archive_shadow_b36/patch136_shadow_aggregate.csv"),
    ("patch136_soft_archive_shadow_rows_csv", "paper_notes/patch136_soft_archive_shadow_b36/patch136_shadow_rows.csv"),
    ("patch137_descriptor_prediction_repair_shadow_json", "paper_notes/patch137_descriptor_prediction_repair_shadow_b36/patch137_descriptor_prediction_repair_shadow.json"),
    ("patch137_descriptor_prediction_repair_shadow_md", "paper_notes/patch137_descriptor_prediction_repair_shadow_b36/patch137_descriptor_prediction_repair_shadow.md"),
    ("patch137_descriptor_prediction_repair_shadow_aggregate_csv", "paper_notes/patch137_descriptor_prediction_repair_shadow_b36/patch137_shadow_aggregate.csv"),
    ("patch137_descriptor_prediction_repair_shadow_rows_csv", "paper_notes/patch137_descriptor_prediction_repair_shadow_b36/patch137_shadow_rows.csv"),
    ("patch137_descriptor_prediction_repair_prediction_summary_csv", "paper_notes/patch137_descriptor_prediction_repair_shadow_b36/patch137_prediction_summary.csv"),
    ("patch137_descriptor_prediction_repair_prediction_rows_csv", "paper_notes/patch137_descriptor_prediction_repair_shadow_b36/patch137_prediction_rows.csv"),
    ("patch138_inverse_proposal_support_json", "paper_notes/patch138_inverse_proposal_support_shadow_b36/patch138_inverse_proposal_support_shadow.json"),
    ("patch138_inverse_proposal_support_md", "paper_notes/patch138_inverse_proposal_support_shadow_b36/patch138_inverse_proposal_support_shadow.md"),
    ("patch138_inverse_proposal_support_aggregate_csv", "paper_notes/patch138_inverse_proposal_support_shadow_b36/patch138_shadow_aggregate.csv"),
    ("patch138_inverse_proposal_support_rows_csv", "paper_notes/patch138_inverse_proposal_support_shadow_b36/patch138_shadow_rows.csv"),
    ("patch138_inverse_proposal_support_prediction_summary_csv", "paper_notes/patch138_inverse_proposal_support_shadow_b36/patch138_prediction_summary.csv"),
    ("patch138_inverse_proposal_support_support_summary_csv", "paper_notes/patch138_inverse_proposal_support_shadow_b36/patch138_support_summary.csv"),
    ("patch139_inverse_landing_outer_summary", "paper_notes/patch139_inverse_landing_official_b36/patch42_summary.json"),
    ("patch139_inverse_landing_outer_md", "paper_notes/patch139_inverse_landing_official_b36/patch42_summary.md"),
    ("patch139_inverse_landing_vs_random_regret_json", "paper_notes/high_fidelity_archive_regret_patch139_inverse_landing_vs_random_b36/high_fidelity_archive_regret.json"),
    ("patch139_inverse_landing_vs_random_regret_md", "paper_notes/high_fidelity_archive_regret_patch139_inverse_landing_vs_random_b36/high_fidelity_archive_regret.md"),
    ("patch139_inverse_landing_core_regret_json", "paper_notes/high_fidelity_archive_regret_patch139_inverse_landing_core_b36/high_fidelity_archive_regret.json"),
    ("patch139_inverse_landing_core_regret_md", "paper_notes/high_fidelity_archive_regret_patch139_inverse_landing_core_b36/high_fidelity_archive_regret.md"),
    ("patch140_quality_split_outer_summary", "paper_notes/patch140_quality_split_official_b36/patch42_summary.json"),
    ("patch140_quality_split_outer_md", "paper_notes/patch140_quality_split_official_b36/patch42_summary.md"),
    ("patch140_quality_split_vs_random_regret_json", "paper_notes/high_fidelity_archive_regret_patch140_quality_split_vs_random_b36/high_fidelity_archive_regret.json"),
    ("patch140_quality_split_vs_random_regret_md", "paper_notes/high_fidelity_archive_regret_patch140_quality_split_vs_random_b36/high_fidelity_archive_regret.md"),
    ("patch140_quality_split_core_regret_json", "paper_notes/high_fidelity_archive_regret_patch140_quality_split_core_b36/high_fidelity_archive_regret.json"),
    ("patch140_quality_split_core_regret_md", "paper_notes/high_fidelity_archive_regret_patch140_quality_split_core_b36/high_fidelity_archive_regret.md"),
    ("patch141_quality_veto_outer_summary", "paper_notes/patch141_quality_veto_official_b36/patch42_summary.json"),
    ("patch141_quality_veto_outer_md", "paper_notes/patch141_quality_veto_official_b36/patch42_summary.md"),
    ("patch141_quality_veto_core_regret_json", "paper_notes/high_fidelity_archive_regret_patch141_quality_veto_core_b36/high_fidelity_archive_regret.json"),
    ("patch141_quality_veto_core_regret_md", "paper_notes/high_fidelity_archive_regret_patch141_quality_veto_core_b36/high_fidelity_archive_regret.md"),
    ("patch142_elite_replay_outer_summary", "paper_notes/patch142_elite_replay_official_b36/patch42_summary.json"),
    ("patch142_elite_replay_outer_md", "paper_notes/patch142_elite_replay_official_b36/patch42_summary.md"),
    ("patch142_elite_replay_core_regret_json", "paper_notes/high_fidelity_archive_regret_patch142_elite_replay_core_b36/high_fidelity_archive_regret.json"),
    ("patch142_elite_replay_core_regret_md", "paper_notes/high_fidelity_archive_regret_patch142_elite_replay_core_b36/high_fidelity_archive_regret.md"),
    ("patch143_isaaclab_aerial_scene_note", "paper_notes/MD-QD-Swarm_FINAL_PLAN_critical_review_isaaclab_scene_search_2026-06-21.md"),
    ("patch143_isaaclab_aerial_scene_audit_json", "paper_notes/patch143_isaaclab_aerial_scene_search/patch143_isaaclab_aerial_scene_asset_audit.json"),
    ("patch143_isaaclab_aerial_scene_audit_md", "paper_notes/patch143_isaaclab_aerial_scene_search/patch143_isaaclab_aerial_scene_asset_audit.md"),
    ("patch80_pvoi_gated_outer_summary", "paper_notes/patch80_pvoi_gated_official_outer_b36/patch42_summary.json"),
    ("patch80_pvoi_gated_outer_md", "paper_notes/patch80_pvoi_gated_official_outer_b36/patch42_summary.md"),
    ("patch80_pvoi_gated_decision_json", "paper_notes/patch80_pvoi_gated_official_outer_b36/patch80_decision.json"),
    ("patch80_pvoi_gated_decision_md", "paper_notes/patch80_pvoi_gated_official_outer_b36/patch80_decision.md"),
    ("patch80_pvoi_gated_regret_json", "paper_notes/high_fidelity_archive_regret_patch80_pvoi_gated_b36/high_fidelity_archive_regret.json"),
    ("patch80_pvoi_gated_regret_md", "paper_notes/high_fidelity_archive_regret_patch80_pvoi_gated_b36/high_fidelity_archive_regret.md"),
    ("parallel_gpu_monitor", "results/gpu_monitor/*/parallel_gpu_train_summary.json"),
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/plan_audit.json")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _exists(root: Path, rel: str) -> bool:
    return (root / rel).resolve().exists()


def _glob_exists(root: Path, pattern: str) -> list[str]:
    return [str(path) for path in root.glob(pattern)]


def _gpu_ok(root: Path) -> bool:
    path = root / "results/system_checks/gpu_isaaclab_check.json"
    if not path.exists():
        return False
    payload = read_json(path)
    return bool(payload.get("ready_for_gpu_smoke"))


def _patch69_action_labels(root: Path) -> dict[str, Any]:
    required_fields = [
        "thrust_target_by_env_n",
        "applied_thrust_by_env_n",
        "wrench_target_body_frame",
    ]
    paths = {
        "rescue": root
        / "results/isaaclab_multirotor_cf2x_hover_pd_patch69_rescue_action_labeled_tracker_telemetry/cf2x_tracking_telemetry.json",
        "formation": root
        / "results/isaaclab_multirotor_cf2x_hover_pd_patch69_formation_action_labeled_tracker_telemetry/cf2x_tracking_telemetry.json",
    }
    runs: dict[str, Any] = {}
    for mission, path in paths.items():
        if not path.exists():
            runs[mission] = {"ok": False, "path": str(path), "reason": "missing"}
            continue
        payload = read_json(path)
        records = payload.get("records") or []
        first = records[0] if records else {}
        present = {field: field in first for field in required_fields}
        runs[mission] = {
            "ok": bool(records) and all(present.values()),
            "path": str(path),
            "sample_count": payload.get("sample_count", len(records)),
            "record_count": len(records),
            "fields_present": present,
        }
    return {"ok": all(item.get("ok") for item in runs.values()), "runs": runs}


def _patch70_dataset(root: Path) -> dict[str, Any]:
    path = root / "paper_notes/cf2x_tracker_dataset_patch70/cf2x_tracker_dataset_summary.json"
    if not path.exists():
        return {"ok": False, "path": str(path), "reason": "missing"}
    payload = read_json(path)
    outputs = payload.get("outputs") or {}
    expected = {
        "rows": 366,
        "feature_dim": 17,
        "label_dim": 10,
        "observed_dim": 4,
    }
    expected_ok = all(payload.get(key) == value for key, value in expected.items())
    outputs_ok = all(outputs.get(key) and Path(outputs[key]).exists() for key in ["jsonl", "csv", "npz"])
    return {
        "ok": bool(expected_ok and outputs_ok),
        "path": str(path),
        "expected": expected,
        "observed": {key: payload.get(key) for key in expected},
        "outputs": outputs,
    }


def _patch71_imitation(root: Path) -> dict[str, Any]:
    path = root / "results/cf2x_tracker_imitation_patch71/cf2x_tracker_imitation_summary.json"
    if not path.exists():
        return {"ok": False, "path": str(path), "reason": "missing"}
    payload = read_json(path)
    outputs = payload.get("outputs") or {}
    outputs_ok = all(outputs.get(key) and Path(outputs[key]).exists() for key in ["model", "predictions_csv"])
    expected_ok = (
        payload.get("rows") == 366
        and payload.get("input_dim") == 17
        and payload.get("output_dim") == 10
        and str(payload.get("device")) == "cuda:0"
        and payload.get("val_metrics", {}).get("thrust_mae_n") is not None
    )
    return {
        "ok": bool(outputs_ok and expected_ok),
        "path": str(path),
        "rows": payload.get("rows"),
        "train_rows": payload.get("train_rows"),
        "val_rows": payload.get("val_rows"),
        "device": payload.get("device"),
        "peak_torch_memory_mib": payload.get("peak_torch_memory_mib"),
        "val_metrics": payload.get("val_metrics"),
        "outputs": outputs,
    }


def _patch72_imitation_error_audit(root: Path) -> dict[str, Any]:
    path = root / "results/cf2x_tracker_imitation_patch72_error_audit/cf2x_tracker_imitation_summary.json"
    if not path.exists():
        return {"ok": False, "path": str(path), "reason": "missing"}
    payload = read_json(path)
    outputs = payload.get("outputs") or {}
    outputs_ok = all(outputs.get(key) and Path(outputs[key]).exists() for key in ["model", "predictions_csv"])
    per_label = payload.get("val_per_label_mae") or {}
    worst = payload.get("worst_val_label_error") or {}
    expected_ok = (
        payload.get("rows") == 366
        and payload.get("input_dim") == 17
        and payload.get("output_dim") == 10
        and str(payload.get("device")) == "cuda:0"
        and "wrench_fz_n" in per_label
        and bool(worst.get("label"))
    )
    return {
        "ok": bool(outputs_ok and expected_ok),
        "path": str(path),
        "device": payload.get("device"),
        "val_per_label_mae": per_label,
        "worst_val_label_error": worst,
        "outputs": outputs,
    }


def _patch73_early_dense_dataset(root: Path) -> dict[str, Any]:
    path = root / "paper_notes/cf2x_tracker_dataset_patch73_early_dense/cf2x_tracker_dataset_summary.json"
    if not path.exists():
        return {"ok": False, "path": str(path), "reason": "missing"}
    payload = read_json(path)
    outputs = payload.get("outputs") or {}
    inputs = payload.get("inputs") or []
    expected = {
        "rows": 1314,
        "feature_dim": 17,
        "label_dim": 10,
        "observed_dim": 4,
    }
    expected_ok = all(payload.get(key) == value for key, value in expected.items())
    outputs_ok = all(outputs.get(key) and Path(outputs[key]).exists() for key in ["jsonl", "csv", "npz"])
    dense_ok = len(inputs) == 2 and all(int(item.get("sample_count", 0)) >= 100 for item in inputs)
    return {
        "ok": bool(expected_ok and outputs_ok and dense_ok),
        "path": str(path),
        "expected": expected,
        "observed": {key: payload.get(key) for key in expected},
        "inputs": inputs,
        "outputs": outputs,
    }


def _patch74_imitation_progress(root: Path) -> dict[str, Any]:
    path = root / "paper_notes/cf2x_tracker_imitation_patch74_progress/cf2x_tracker_imitation_progress_summary.json"
    train_path = root / "results/cf2x_tracker_imitation_patch74_early_dense_balanced_split/cf2x_tracker_imitation_summary.json"
    if not path.exists() or not train_path.exists():
        return {"ok": False, "path": str(path), "train_path": str(train_path), "reason": "missing"}
    payload = read_json(path)
    train = read_json(train_path)
    rows = payload.get("rows") or []
    best = payload.get("best_by_wrench_fz_mae") or {}
    best_ok = (
        "Patch74" in str(best.get("name", ""))
        and str(train.get("split_mode")) == "balanced_mod"
        and int(train.get("rows", 0)) == 1314
        and int(train.get("train_rows", 0)) > int(train.get("val_rows", 0))
        and float(best.get("wrench_fz_mae", 999.0)) <= 0.002
        and float(best.get("worst_abs_error", 999.0)) <= 0.02
    )
    return {
        "ok": bool(len(rows) >= 3 and best_ok),
        "path": str(path),
        "train_path": str(train_path),
        "best_by_wrench_fz_mae": best,
        "train_split_mode": train.get("split_mode"),
        "train_rows": train.get("train_rows"),
        "val_rows": train.get("val_rows"),
        "val_per_label_mae": train.get("val_per_label_mae"),
        "worst_val_label_error": train.get("worst_val_label_error"),
        "rows": rows,
    }


def _patch75_tracker_shadow(root: Path) -> dict[str, Any]:
    path = root / "paper_notes/cf2x_tracker_shadow_patch75/cf2x_tracker_shadow_patch75_summary.json"
    report_paths = [
        root
        / "results/isaaclab_multirotor_cf2x_hover_pd_patch75_rescue_tracker_shadow_inference/cf2x_multirotor_smoke_report.json",
        root
        / "results/isaaclab_multirotor_cf2x_hover_pd_patch75_formation_tracker_shadow_inference/cf2x_multirotor_smoke_report.json",
    ]
    if not path.exists() or not all(item.exists() for item in report_paths):
        return {
            "ok": False,
            "path": str(path),
            "report_paths": [str(item) for item in report_paths],
            "reason": "missing",
        }
    payload = read_json(path)
    rows = payload.get("rows") or []
    combined = payload.get("combined") or {}
    row_ok = (
        len(rows) == 2
        and all(bool(row.get("ok")) for row in rows)
        and all(str(row.get("control_mode")) == "hover_pd" for row in rows)
        and all(not bool(row.get("learned_controller", True)) for row in rows)
        and all(bool(row.get("learned_tracker_shadow_inference")) for row in rows)
        and all(int(row.get("shadow_sample_count", 0)) >= 16000 for row in rows)
        and all(float(row.get("overall_mae", 999.0)) <= 0.001 for row in rows)
        and all(float(row.get("wrench_fz_mae", 999.0)) <= 0.003 for row in rows)
        and all(float(row.get("worst_abs_error", 999.0)) <= 0.11 for row in rows)
    )
    combined_ok = (
        int(combined.get("shadow_sample_count", 0)) >= 35000
        and float(combined.get("weighted_overall_mae", 999.0)) <= 0.001
        and str(combined.get("worst_label")) == "wrench_fz_n"
    )
    return {
        "ok": bool(row_ok and combined_ok),
        "path": str(path),
        "report_paths": [str(item) for item in report_paths],
        "combined": combined,
        "rows": rows,
    }


def _patch76_guarded_tracker(root: Path) -> dict[str, Any]:
    path = root / "paper_notes/cf2x_guarded_tracker_patch76/cf2x_guarded_tracker_patch76_summary.json"
    report_paths = [
        root
        / "results/isaaclab_multirotor_cf2x_patch76_rescue_guarded_blend_state_g00075_a005_xy010/cf2x_multirotor_smoke_report.json",
        root
        / "results/isaaclab_multirotor_cf2x_patch76_formation_guarded_blend_state_g00075_a005_xy010/cf2x_multirotor_smoke_report.json",
    ]
    if not path.exists() or not all(item.exists() for item in report_paths):
        return {
            "ok": False,
            "path": str(path),
            "report_paths": [str(item) for item in report_paths],
            "reason": "missing",
        }
    payload = read_json(path)
    rows = payload.get("rows") or []
    selected = payload.get("selected_conservative") or []
    decision = payload.get("decision") or {}
    selected_ok = (
        len(selected) == 2
        and {row.get("mission") for row in selected} == {"rescue", "formation"}
        and all(str(row.get("control_mode")) == "learned_tracker_guarded" for row in selected)
        and all(bool(row.get("ok")) for row in selected)
        and all(float(row.get("model_commanded_fraction", 0.0)) > 0.5 for row in selected)
        and all(float(row.get("max_sampled_abs_z_error_m", 999.0)) <= 0.13 for row in selected)
        and all(float(row.get("max_sampled_xy_target_error_m", 999.0)) <= 0.12 for row in selected)
        and all(float(row.get("shadow_overall_mae", 999.0)) <= 0.001 for row in selected)
    )
    honesty_ok = (
        str(decision.get("claim")) == "guarded residual-style low-level tracker assistance"
        and str(decision.get("rejected_claim")) == "full learned low-level cf2x controller"
    )
    rejected_direct = [
        row
        for row in rows
        if row.get("role") == "rejected_direct_takeover"
        and float(row.get("delta_vs_hover_max_sampled_xy_target_error_m", 0.0)) > 0.0
    ]
    return {
        "ok": bool(selected_ok and honesty_ok and len(rejected_direct) >= 1),
        "path": str(path),
        "report_paths": [str(item) for item in report_paths],
        "decision": decision,
        "selected_conservative": selected,
        "rejected_direct_takeover_count": len(rejected_direct),
    }


def _patch77_guarded_tracker_robustness(root: Path) -> dict[str, Any]:
    path = (
        root
        / "paper_notes/cf2x_guarded_tracker_patch77_robustness/cf2x_guarded_tracker_patch77_robustness.json"
    )
    if not path.exists():
        return {"ok": False, "path": str(path), "reason": "missing"}
    payload = read_json(path)
    rows = payload.get("rows") or []
    aggregate = payload.get("aggregate") or {}
    metrics = aggregate.get("metrics") or {}
    decision = payload.get("decision") or {}
    max_z = metrics.get("max_sampled_abs_z_error_m") or {}
    selected_ok = (
        len(rows) == 4
        and all(bool(row.get("ok")) for row in rows)
        and all(float(row.get("model_commanded_fraction") or 0.0) > 0.5 for row in rows)
    )
    honesty_ok = (
        str(decision.get("keep_as")) == "robustness_diagnostic"
        and str(decision.get("rejected_claim"))
        == "robust learned low-level cf2x controller improvement over hover_pd"
    )
    limitation_ok = int(max_z.get("guarded_win_count", -1)) == 0 and int(max_z.get("pair_count", 0)) == 4
    return {
        "ok": bool(selected_ok and honesty_ok and limitation_ok),
        "path": str(path),
        "decision": decision,
        "aggregate": aggregate,
        "rows": rows,
    }


def _patch78_guarded_tracker_collective(root: Path) -> dict[str, Any]:
    path = root / "paper_notes/cf2x_guarded_tracker_patch78_collective/cf2x_guarded_tracker_patch78_collective.json"
    if not path.exists():
        return {"ok": False, "path": str(path), "reason": "missing"}
    payload = read_json(path)
    rows = payload.get("rows") or []
    aggregate_vs_hover = payload.get("aggregate_vs_hover") or {}
    aggregate_vs_patch77 = payload.get("aggregate_vs_patch77") or {}
    decision = payload.get("decision") or {}
    hover_metrics = aggregate_vs_hover.get("metrics") or {}
    patch77_metrics = aggregate_vs_patch77.get("metrics") or {}
    max_xy_hover = hover_metrics.get("max_sampled_xy_target_error_m") or {}
    max_z_hover = hover_metrics.get("max_sampled_abs_z_error_m") or {}
    max_z_patch77 = patch77_metrics.get("max_sampled_abs_z_error_m") or {}
    selected_ok = (
        len(rows) == 4
        and all(bool(row.get("ok")) for row in rows)
        and all(bool((row.get("patch78_guarded") or {}).get("preserve_collective")) for row in rows)
    )
    improvement_ok = (
        int(max_xy_hover.get("win_count", 0)) == 4
        and int(max_z_hover.get("win_count", 0)) >= 3
        and int(max_z_patch77.get("win_count", 0)) == 4
    )
    honesty_ok = (
        str(decision.get("keep_as")) == "collective_preserving_guarded_residual_improvement"
        and str(decision.get("rejected_claim")) == "independent learned low-level cf2x controller"
    )
    return {
        "ok": bool(selected_ok and improvement_ok and honesty_ok),
        "path": str(path),
        "decision": decision,
        "aggregate_vs_hover": aggregate_vs_hover,
        "aggregate_vs_patch77": aggregate_vs_patch77,
        "rows": rows,
    }


def _patch116_guarded_tracker_robustness(root: Path) -> dict[str, Any]:
    path = (
        root
        / "paper_notes/cf2x_guarded_tracker_patch116_robustness/cf2x_guarded_tracker_patch116_robustness.json"
    )
    decision_path = root / "paper_notes/cf2x_guarded_tracker_patch116_robustness/patch116_decision.json"
    if not path.exists() or not decision_path.exists():
        return {
            "ok": False,
            "path": str(path),
            "decision_path": str(decision_path),
            "reason": "missing",
        }
    payload = read_json(path)
    decision = read_json(decision_path)
    rows = payload.get("rows") or []
    aggregate = payload.get("aggregate") or {}
    mission_aggregates = payload.get("mission_aggregates") or {}
    run_checks = []
    for row in rows:
        mission = str(row.get("mission"))
        expected_steps = 2700 if mission == "rescue" else 3200 if mission == "formation" else -1
        hover_path = root / str((row.get("hover") or {}).get("path", ""))
        guarded_path = root / str((row.get("guarded_collective") or {}).get("path", ""))
        hover = read_json(hover_path) if hover_path.exists() else {}
        guarded = read_json(guarded_path) if guarded_path.exists() else {}
        run_checks.append(
            {
                "mission": mission,
                "seed": row.get("seed"),
                "hover_path": str(hover_path),
                "guarded_path": str(guarded_path),
                "ok": bool(
                    row.get("ok")
                    and hover.get("ok")
                    and guarded.get("ok")
                    and hover.get("sim_steps") == expected_steps
                    and guarded.get("sim_steps") == expected_steps
                    and hover.get("num_instances") == 6
                    and guarded.get("num_instances") == 6
                    and hover.get("control_mode") == "hover_pd"
                    and guarded.get("control_mode") == "learned_tracker_guarded"
                    and bool((guarded.get("tracker_guarded_control") or {}).get("preserve_collective"))
                ),
            }
        )
    metrics = aggregate.get("metrics") or {}
    max_z = metrics.get("max_sampled_abs_z_error_m") or {}
    min_sep = metrics.get("min_sampled_root_pairwise_xy_m") or {}
    rescue = (mission_aggregates.get("rescue") or {}).get("metrics", {})
    formation = (mission_aggregates.get("formation") or {}).get("metrics", {})
    rescue_z = rescue.get("max_sampled_abs_z_error_m") or {}
    formation_z = formation.get("max_sampled_abs_z_error_m") or {}
    schema_ok = payload.get("schema") == "md_qd_swarm_cf2x_guarded_tracker_patch116_robustness_v1"
    decision_ok = (
        decision.get("schema") == "md_qd_swarm_patch116_cf2x_guarded_tracker_decision_v1"
        and decision.get("status") == "kept_as_mixed_robustness_diagnostic_not_default_controller"
        and "Do not claim the learned tracker is uniformly better than hover_pd."
        in (decision.get("decision") or {}).get("do_not_claim", [])
        and "Do not claim independent learned rotor-level control."
        in (decision.get("decision") or {}).get("do_not_claim", [])
    )
    paired_ok = (
        bool(payload.get("ok"))
        and len(rows) == 8
        and int(payload.get("new_pair_count", 0)) == 4
        and bool(aggregate.get("all_ok"))
        and all(item["ok"] for item in run_checks)
    )
    mixed_result_honesty_ok = (
        int(max_z.get("pair_count", 0)) == 8
        and int(max_z.get("win_count", -1)) == 4
        and float(max_z.get("mean_delta", 0.0)) > 0.0
        and int(min_sep.get("win_count", -1)) == 5
        and int(rescue_z.get("win_count", -1)) == 3
        and int(formation_z.get("win_count", -1)) == 1
        and float(formation_z.get("mean_delta", 0.0)) > 0.0
    )
    return {
        "ok": bool(schema_ok and decision_ok and paired_ok and mixed_result_honesty_ok),
        "path": str(path),
        "decision_path": str(decision_path),
        "schema_ok": schema_ok,
        "decision_ok": decision_ok,
        "paired_ok": paired_ok,
        "mixed_result_honesty_ok": mixed_result_honesty_ok,
        "aggregate": aggregate,
        "mission_aggregates": mission_aggregates,
        "run_checks": run_checks,
        "decision": decision,
    }


def _patch79_theory_hardening(root: Path) -> dict[str, Any]:
    path = root / "paper_notes/patch79_descriptor_conditioned_theory/patch79_theory_hardening_summary.json"
    if not path.exists():
        return {"ok": False, "path": str(path), "reason": "missing"}
    payload = read_json(path)
    required_terms = payload.get("required_terms") or []
    required_ok = bool(
        payload.get("ok")
        and payload.get("section_5_0_ok")
        and payload.get("theory_note_ok")
        and payload.get("evidence_mapping_ok")
        and not payload.get("missing_terms")
    )
    theory_terms_ok = all(
        term in required_terms
        for term in [
            "Assumption 1",
            "Proposition 1",
            "promotion-regret bound",
            "descriptor-conditioned estimator error",
            "archive-aware acquisition",
            "coverage-gated feedback",
        ]
    )
    return {
        "ok": bool(required_ok and theory_terms_ok),
        "path": str(path),
        "schema": payload.get("schema"),
        "required_terms": required_terms,
        "missing_terms": payload.get("missing_terms"),
        "claim_boundary": payload.get("claim_boundary"),
    }


def _patch117_theory_closure(root: Path) -> dict[str, Any]:
    audit_path = root / "paper_notes/patch117_theory_closure/patch117_theory_closure_audit.json"
    decision_path = root / "paper_notes/patch117_theory_closure/patch117_decision.json"
    note_path = root / "paper_notes/patch117_theory_closure/patch117_theory_closure.md"
    if not audit_path.exists() or not decision_path.exists() or not note_path.exists():
        return {
            "ok": False,
            "audit_path": str(audit_path),
            "decision_path": str(decision_path),
            "note_path": str(note_path),
            "reason": "missing",
        }
    audit = read_json(audit_path)
    decision = read_json(decision_path)
    checks = audit.get("checks") or {}
    expected = {
        "prior_boundary",
        "fidelity_gap_estimator",
        "archive_regret",
        "pvoi",
        "sar_detection",
        "descriptor_validity",
        "operator_credit",
        "experiment_matrix",
    }
    checks_ok = expected.issubset(set(checks)) and all(bool(checks[name].get("ok")) for name in expected)
    schema_ok = audit.get("schema") == "md_qd_swarm_patch117_theory_closure_audit_v1"
    decision_ok = (
        decision.get("schema") == "md_qd_swarm_patch117_theory_closure_decision_v1"
        and decision.get("status") == "kept_as_theory_hardening_and_reviewer_checklist"
    )
    return {
        "ok": bool(audit.get("ok") and schema_ok and checks_ok and decision_ok),
        "audit_path": str(audit_path),
        "decision_path": str(decision_path),
        "note_path": str(note_path),
        "schema": audit.get("schema"),
        "checks_ok": checks_ok,
        "decision_ok": decision_ok,
        "checks": checks,
        "decision": decision,
    }


def _patch118_descriptor_validity(root: Path) -> dict[str, Any]:
    report_path = root / "paper_notes/patch118_descriptor_validity/descriptor_validity_patch118.json"
    decision_path = root / "paper_notes/patch118_descriptor_validity/patch118_decision.json"
    relationships_path = root / "paper_notes/patch118_descriptor_validity/descriptor_validity_relationships.csv"
    ablation_path = root / "paper_notes/patch118_descriptor_validity/descriptor_validity_ablation.csv"
    required = [report_path, decision_path, relationships_path, ablation_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    report = read_json(report_path)
    decision = read_json(decision_path)
    assessment = report.get("assessment") or {}
    archive = report.get("archive") or {}
    dataset = report.get("dataset") or {}
    gap = report.get("fidelity_gap_summary") or {}
    dimension_signal = assessment.get("dimension_signal") or []
    guards = assessment.get("guards") or {}
    expected_descriptors = {
        "formation_compactness",
        "search_dispersion",
        "communication_load",
        "path_aggressiveness",
    }
    descriptor_set = {str(row.get("descriptor")) for row in dimension_signal}
    schema_ok = report.get("schema") == "md_qd_swarm_patch118_descriptor_validity_v1"
    decision_ok = (
        decision.get("schema") == "md_qd_swarm_patch118_descriptor_validity_decision_v1"
        and decision.get("status")
        in {
            "keep_as_partial_descriptor_validity_evidence_with_ablation_caveats",
            "keep_as_mixed_descriptor_validity_evidence_requires_learned_descriptor_followup",
            "keep_as_negative_descriptor_validity_audit_replace_or_learn_descriptors",
        }
    )
    audit_complete = bool(assessment.get("audit_complete")) and all(bool(value) for value in guards.values())
    data_ok = (
        int(dataset.get("kept_record_count", 0)) >= 300
        and int(dataset.get("run_count", 0)) >= 5
        and int(archive.get("unique_cell_count", 0)) >= 20
        and expected_descriptors == descriptor_set
    )
    gap_ok = (
        "quality_official_spearman" in gap
        and "quality_official_pairwise_reversal_rate" in gap
        and "std_cell_mean_delta" in gap
    )
    return {
        "ok": bool(schema_ok and decision_ok and audit_complete and data_ok and gap_ok),
        "report_path": str(report_path),
        "decision_path": str(decision_path),
        "schema": report.get("schema"),
        "decision": decision.get("status"),
        "audit_complete": assessment.get("audit_complete"),
        "active_descriptor_count": assessment.get("active_descriptor_count"),
        "top_journal_readiness": assessment.get("top_journal_readiness"),
        "records": dataset.get("kept_record_count"),
        "run_count": dataset.get("run_count"),
        "unique_cell_count": archive.get("unique_cell_count"),
        "archive_entropy_capacity_fraction": archive.get("archive_entropy_capacity_fraction"),
        "quality_official_spearman": gap.get("quality_official_spearman"),
        "quality_official_pairwise_reversal_rate": gap.get("quality_official_pairwise_reversal_rate"),
        "dimension_signal": dimension_signal,
    }


def _patch119_pvoi_term_ablation(root: Path) -> dict[str, Any]:
    report_path = root / "paper_notes/patch119_pvoi_term_ablation/pvoi_term_ablation_patch119.json"
    decision_path = root / "paper_notes/patch119_pvoi_term_ablation/patch119_decision.json"
    selected_summary_path = (
        root / "paper_notes/patch119_pvoi_term_ablation/pvoi_term_ablation_selected_policy_summary.csv"
    )
    comparison_summary_path = (
        root / "paper_notes/patch119_pvoi_term_ablation/pvoi_term_ablation_comparison_summary.csv"
    )
    required = [report_path, decision_path, selected_summary_path, comparison_summary_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    report = read_json(report_path)
    decision = read_json(decision_path)
    report_decision = report.get("decision") or {}
    dataset = report.get("dataset") or {}
    term_diagnostics = report.get("term_diagnostics") or []
    expected_terms = {
        "archive_gain",
        "uncertainty_reduction",
        "descriptor_novelty",
        "ranking_regret",
        "point_quality",
        "official_response",
    }
    observed_terms = {str(row.get("term")) for row in term_diagnostics}
    schema_ok = report.get("schema") == "md_qd_swarm_patch119_pvoi_term_ablation_v1"
    decision_ok = (
        decision.get("schema") == "md_qd_swarm_patch119_pvoi_term_ablation_decision_v1"
        and decision.get("status")
        in {
            "keep_as_bank_level_pvoi_mechanism_evidence_requires_online_ablation",
            "keep_as_mixed_pvoi_mechanism_evidence_requires_score_redesign",
            "keep_as_negative_pvoi_term_audit_replace_hand_weighting",
        }
    )
    audit_complete = bool(report_decision.get("audit_complete"))
    data_ok = (
        int(dataset.get("pvoi_bank_count", 0)) >= 12
        and int(dataset.get("variant_count", 0)) >= 288
        and len(dataset.get("seeds") or []) >= 3
        and expected_terms == observed_terms
    )
    boundary_ok = any(
        "not a high-fidelity performance ablation" in str(item)
        for item in decision.get("claim_boundary", [])
    )
    negative_honesty_ok = (
        decision.get("status") != "keep_as_bank_level_pvoi_mechanism_evidence_requires_online_ablation"
        or int(decision.get("active_supported_terms", 0)) >= 4
    )
    return {
        "ok": bool(schema_ok and decision_ok and audit_complete and data_ok and boundary_ok and negative_honesty_ok),
        "report_path": str(report_path),
        "decision_path": str(decision_path),
        "schema": report.get("schema"),
        "decision": decision.get("status"),
        "audit_complete": audit_complete,
        "pvoi_bank_count": dataset.get("pvoi_bank_count"),
        "variant_count": dataset.get("variant_count"),
        "seeds": dataset.get("seeds"),
        "active_supported_terms": decision.get("active_supported_terms"),
        "active_terms": decision.get("active_terms"),
        "term_diagnostics": term_diagnostics,
        "boundary_ok": boundary_ok,
        "negative_honesty_ok": negative_honesty_ok,
    }


def _patch120_active_pvoi_response(root: Path) -> dict[str, Any]:
    summary_path = root / "paper_notes/patch120_active_pvoi_response_b36/patch42_summary.json"
    regret_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch120_active_pvoi_core_b36/high_fidelity_archive_regret.json"
    )
    steering_path = (
        root
        / "paper_notes/patch120_active_pvoi_response_descriptor_steering_b36/descriptor_steering_error_audit.json"
    )
    decision_path = root / "paper_notes/patch120_active_pvoi_response_b36/patch120_decision.json"
    required = [summary_path, regret_path, steering_path, decision_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    summary = read_json(summary_path)
    regret = read_json(regret_path)
    steering = read_json(steering_path)
    decision = read_json(decision_path)
    summary_rows = summary.get("summary") or []
    active_summary = next(
        (
            row
            for row in summary_rows
            if str(row.get("algorithm")) == "mdqd_age2_adaptive_portfolio_active_pvoi_response"
        ),
        {},
    )
    regret_rows = regret.get("aggregate") or []
    active_regret = next(
        (
            row
            for row in regret_rows
            if str(row.get("algorithm")) == "mdqd_age2_adaptive_portfolio_active_pvoi_response"
        ),
        {},
    )
    steering_rows = steering.get("aggregate") or []
    active_steering = next(
        (
            row
            for row in steering_rows
            if str(row.get("algorithm")) == "mdqd_age2_adaptive_portfolio_active_pvoi_response"
        ),
        {},
    )
    best_regret = min(
        (float(row.get("regret_qd_observable_mean", 999.0)) for row in regret_rows),
        default=999.0,
    )
    status_ok = decision.get("status") == "keep_as_active_term_online_archive_regret_evidence_not_default"
    boundary_text = " ".join(str(item) for item in decision.get("claim_boundary", []))
    boundary_ok = (
        "not a full term-by-term official counterfactual ablation" in boundary_text
        and "Do not promote Patch120 as the default method" in boundary_text
    )
    data_ok = (
        summary.get("budget") == 36
        and sorted(summary.get("seeds") or []) == [7, 11, 19]
        and int(active_summary.get("run_count", 0)) == 3
        and float(active_summary.get("official_driver_fraction_mean", 0.0)) == 1.0
        and abs(float(active_regret.get("regret_qd_observable_mean", 999.0)) - best_regret) < 1e-12
        and float(active_steering.get("pooled_archive_update_rate", 0.0)) >= 0.90
        and float(active_steering.get("pooled_target_cell_hit_rate", 1.0)) <= 0.10
    )
    return {
        "ok": bool(status_ok and boundary_ok and data_ok),
        "summary_path": str(summary_path),
        "regret_path": str(regret_path),
        "steering_path": str(steering_path),
        "decision_path": str(decision_path),
        "decision": decision.get("status"),
        "budget": summary.get("budget"),
        "seeds": summary.get("seeds"),
        "archive_cells_mean": active_summary.get("archive_cells_mean"),
        "qd_score_mean": active_summary.get("qd_score_mean"),
        "quality_selected_official_likelihood_mean": active_summary.get(
            "quality_selected_official_likelihood_mean"
        ),
        "regret_qd_observable_mean": active_regret.get("regret_qd_observable_mean"),
        "coverage_regret_mean": active_regret.get("coverage_regret_mean"),
        "cell_quality_regret_mean": active_regret.get("cell_quality_regret_mean"),
        "pooled_target_cell_hit_rate": active_steering.get("pooled_target_cell_hit_rate"),
        "pooled_archive_update_rate": active_steering.get("pooled_archive_update_rate"),
        "boundary_ok": boundary_ok,
        "data_ok": data_ok,
    }


def _patch121_active_pvoi_quality_guard(root: Path) -> dict[str, Any]:
    summary_path = root / "paper_notes/patch121_active_pvoi_quality_guard_response_b36/patch42_summary.json"
    regret_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch121_active_pvoi_quality_guard_b36/high_fidelity_archive_regret.json"
    )
    steering_path = (
        root
        / "paper_notes/patch121_active_pvoi_quality_guard_response_descriptor_steering_b36/descriptor_steering_error_audit.json"
    )
    decision_path = root / "paper_notes/patch121_active_pvoi_quality_guard_response_b36/patch121_decision.json"
    required = [summary_path, regret_path, steering_path, decision_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    summary = read_json(summary_path)
    regret = read_json(regret_path)
    steering = read_json(steering_path)
    decision = read_json(decision_path)
    summary_rows = summary.get("summary") or []
    guarded_summary = next(
        (
            row
            for row in summary_rows
            if str(row.get("algorithm"))
            == "mdqd_age2_adaptive_portfolio_active_pvoi_quality_guard_response"
        ),
        {},
    )
    regret_rows = regret.get("aggregate") or []
    guarded_regret = next(
        (
            row
            for row in regret_rows
            if str(row.get("algorithm"))
            == "mdqd_age2_adaptive_portfolio_active_pvoi_quality_guard_response"
        ),
        {},
    )
    active_regret = next(
        (
            row
            for row in regret_rows
            if str(row.get("algorithm")) == "mdqd_age2_adaptive_portfolio_active_pvoi_response"
        ),
        {},
    )
    steering_rows = steering.get("aggregate") or []
    guarded_steering = next(
        (
            row
            for row in steering_rows
            if str(row.get("algorithm"))
            == "mdqd_age2_adaptive_portfolio_active_pvoi_quality_guard_response"
        ),
        {},
    )
    status_ok = decision.get("status") == "keep_as_quality_guard_tradeoff_diagnostic_not_default"
    boundary_text = " ".join(str(item) for item in decision.get("claim_boundary", []))
    boundary_ok = "Do not replace Patch120" in boundary_text and "Descriptor targeting remains weak" in boundary_text
    data_ok = (
        summary.get("budget") == 36
        and sorted(summary.get("seeds") or []) == [7, 11, 19]
        and int(guarded_summary.get("run_count", 0)) == 3
        and float(guarded_summary.get("official_driver_fraction_mean", 0.0)) == 1.0
        and float(guarded_summary.get("quality_selected_official_likelihood_mean", 0.0)) >= 0.0190
        and float(guarded_regret.get("regret_qd_observable_mean", 0.0))
        > float(active_regret.get("regret_qd_observable_mean", 999.0))
        and float(guarded_steering.get("pooled_target_cell_hit_rate", 1.0)) <= 0.10
    )
    return {
        "ok": bool(status_ok and boundary_ok and data_ok),
        "summary_path": str(summary_path),
        "regret_path": str(regret_path),
        "steering_path": str(steering_path),
        "decision_path": str(decision_path),
        "decision": decision.get("status"),
        "quality_selected_official_likelihood_mean": guarded_summary.get(
            "quality_selected_official_likelihood_mean"
        ),
        "regret_qd_observable_mean": guarded_regret.get("regret_qd_observable_mean"),
        "patch120_regret_qd_observable_mean": active_regret.get("regret_qd_observable_mean"),
        "target_hit_rate": guarded_steering.get("pooled_target_cell_hit_rate"),
        "status_ok": status_ok,
        "boundary_ok": boundary_ok,
        "data_ok": data_ok,
    }


def _patch122_posterior_gap_active_pvoi(root: Path) -> dict[str, Any]:
    summary_path = root / "paper_notes/patch122_posterior_gap_active_pvoi_response_b36/patch42_summary.json"
    regret_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch122_posterior_gap_active_pvoi_b36/high_fidelity_archive_regret.json"
    )
    steering_path = (
        root
        / "paper_notes/patch122_posterior_gap_active_pvoi_response_descriptor_steering_b36/descriptor_steering_error_audit.json"
    )
    decision_path = root / "paper_notes/patch122_posterior_gap_active_pvoi_response_b36/patch122_decision.json"
    required = [summary_path, regret_path, steering_path, decision_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    summary = read_json(summary_path)
    regret = read_json(regret_path)
    steering = read_json(steering_path)
    decision = read_json(decision_path)
    summary_rows = summary.get("summary") or []
    posterior_summary = next(
        (
            row
            for row in summary_rows
            if str(row.get("algorithm"))
            == "mdqd_age2_adaptive_portfolio_posterior_gap_active_pvoi_response"
        ),
        {},
    )
    regret_rows = regret.get("aggregate") or []
    posterior_regret = next(
        (
            row
            for row in regret_rows
            if str(row.get("algorithm"))
            == "mdqd_age2_adaptive_portfolio_posterior_gap_active_pvoi_response"
        ),
        {},
    )
    active_regret = next(
        (
            row
            for row in regret_rows
            if str(row.get("algorithm")) == "mdqd_age2_adaptive_portfolio_active_pvoi_response"
        ),
        {},
    )
    steering_rows = steering.get("aggregate") or []
    posterior_steering = next(
        (
            row
            for row in steering_rows
            if str(row.get("algorithm"))
            == "mdqd_age2_adaptive_portfolio_posterior_gap_active_pvoi_response"
        ),
        {},
    )
    status_ok = decision.get("status") == "keep_as_posterior_gap_steering_diagnostic_not_default"
    boundary_text = " ".join(str(item) for item in decision.get("claim_boundary", []))
    boundary_ok = "Do not replace Patch120" in boundary_text and "quality-selected official likelihood" in boundary_text
    data_ok = (
        summary.get("budget") == 36
        and sorted(summary.get("seeds") or []) == [7, 11, 19]
        and int(posterior_summary.get("run_count", 0)) == 3
        and float(posterior_summary.get("official_driver_fraction_mean", 0.0)) == 1.0
        and float(posterior_regret.get("regret_qd_observable_mean", 0.0))
        > float(active_regret.get("regret_qd_observable_mean", 999.0))
        and float(posterior_regret.get("coverage_regret_mean", 999.0))
        < float(active_regret.get("coverage_regret_mean", 0.0))
        and float(posterior_steering.get("pooled_target_cell_hit_rate", 0.0)) >= 0.20
        and float(posterior_steering.get("pooled_archive_update_rate", 0.0)) >= 0.80
    )
    return {
        "ok": bool(status_ok and boundary_ok and data_ok),
        "summary_path": str(summary_path),
        "regret_path": str(regret_path),
        "steering_path": str(steering_path),
        "decision_path": str(decision_path),
        "decision": decision.get("status"),
        "quality_selected_official_likelihood_mean": posterior_summary.get(
            "quality_selected_official_likelihood_mean"
        ),
        "regret_qd_observable_mean": posterior_regret.get("regret_qd_observable_mean"),
        "patch120_regret_qd_observable_mean": active_regret.get("regret_qd_observable_mean"),
        "coverage_regret_mean": posterior_regret.get("coverage_regret_mean"),
        "patch120_coverage_regret_mean": active_regret.get("coverage_regret_mean"),
        "target_hit_rate": posterior_steering.get("pooled_target_cell_hit_rate"),
        "archive_update_rate": posterior_steering.get("pooled_archive_update_rate"),
        "status_ok": status_ok,
        "boundary_ok": boundary_ok,
        "data_ok": data_ok,
    }


def _patch123_feasible_posterior_gap(root: Path) -> dict[str, Any]:
    summary_path = root / "paper_notes/patch123_feasible_posterior_gap_response_b36/patch42_summary.json"
    regret_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch123_feasible_posterior_gap_b36/high_fidelity_archive_regret.json"
    )
    steering_path = (
        root
        / "paper_notes/patch123_feasible_posterior_gap_response_descriptor_steering_b36/descriptor_steering_error_audit.json"
    )
    decision_path = root / "paper_notes/patch123_feasible_posterior_gap_response_b36/patch123_decision.json"
    required = [summary_path, regret_path, steering_path, decision_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    summary = read_json(summary_path)
    regret = read_json(regret_path)
    steering = read_json(steering_path)
    decision = read_json(decision_path)
    summary_rows = summary.get("summary") or []
    feasible_summary = next(
        (
            row
            for row in summary_rows
            if str(row.get("algorithm"))
            == "mdqd_age2_adaptive_portfolio_feasible_posterior_gap_response"
        ),
        {},
    )
    regret_rows = regret.get("aggregate") or []
    feasible_regret = next(
        (
            row
            for row in regret_rows
            if str(row.get("algorithm"))
            == "mdqd_age2_adaptive_portfolio_feasible_posterior_gap_response"
        ),
        {},
    )
    active_regret = next(
        (
            row
            for row in regret_rows
            if str(row.get("algorithm")) == "mdqd_age2_adaptive_portfolio_active_pvoi_response"
        ),
        {},
    )
    posterior_regret = next(
        (
            row
            for row in regret_rows
            if str(row.get("algorithm"))
            == "mdqd_age2_adaptive_portfolio_posterior_gap_active_pvoi_response"
        ),
        {},
    )
    steering_rows = steering.get("aggregate") or []
    feasible_steering = next(
        (
            row
            for row in steering_rows
            if str(row.get("algorithm"))
            == "mdqd_age2_adaptive_portfolio_feasible_posterior_gap_response"
        ),
        {},
    )
    status_ok = decision.get("status") == "reject_as_default_keep_feasible_landing_failure_diagnostic"
    boundary_text = " ".join(str(item) for item in decision.get("claim_boundary", []))
    boundary_ok = "Do not promote Patch123" in boundary_text and "proposal distribution" in boundary_text
    data_ok = (
        summary.get("budget") == 36
        and sorted(summary.get("seeds") or []) == [7, 11, 19]
        and int(feasible_summary.get("run_count", 0)) == 3
        and float(feasible_summary.get("official_driver_fraction_mean", 0.0)) == 1.0
        and float(feasible_regret.get("regret_qd_observable_mean", 0.0))
        > float(active_regret.get("regret_qd_observable_mean", 999.0))
        and float(feasible_regret.get("regret_qd_observable_mean", 0.0))
        > float(posterior_regret.get("regret_qd_observable_mean", 999.0))
        and float(feasible_summary.get("quality_selected_official_likelihood_mean", 0.0)) > 0.018
        and float(feasible_steering.get("pooled_target_cell_hit_rate", 0.0)) <= 0.10
        and float(feasible_steering.get("pooled_archive_update_rate", 0.0)) >= 0.90
    )
    return {
        "ok": bool(status_ok and boundary_ok and data_ok),
        "summary_path": str(summary_path),
        "regret_path": str(regret_path),
        "steering_path": str(steering_path),
        "decision_path": str(decision_path),
        "decision": decision.get("status"),
        "quality_selected_official_likelihood_mean": feasible_summary.get(
            "quality_selected_official_likelihood_mean"
        ),
        "regret_qd_observable_mean": feasible_regret.get("regret_qd_observable_mean"),
        "patch120_regret_qd_observable_mean": active_regret.get("regret_qd_observable_mean"),
        "patch122_regret_qd_observable_mean": posterior_regret.get("regret_qd_observable_mean"),
        "coverage_regret_mean": feasible_regret.get("coverage_regret_mean"),
        "cell_quality_regret_mean": feasible_regret.get("cell_quality_regret_mean"),
        "target_hit_rate": feasible_steering.get("pooled_target_cell_hit_rate"),
        "archive_update_rate": feasible_steering.get("pooled_archive_update_rate"),
        "status_ok": status_ok,
        "boundary_ok": boundary_ok,
        "data_ok": data_ok,
    }


def _patch124_inverse_feasible_posterior_gap(root: Path) -> dict[str, Any]:
    summary_path = root / "paper_notes/patch124_inverse_feasible_posterior_gap_response_b36/patch42_summary.json"
    regret_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch124_inverse_feasible_posterior_gap_b36/high_fidelity_archive_regret.json"
    )
    steering_path = (
        root
        / "paper_notes/patch124_inverse_feasible_posterior_gap_response_descriptor_steering_b36/descriptor_steering_error_audit.json"
    )
    decision_path = root / "paper_notes/patch124_inverse_feasible_posterior_gap_response_b36/patch124_decision.json"
    required = [summary_path, regret_path, steering_path, decision_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    summary = read_json(summary_path)
    regret = read_json(regret_path)
    steering = read_json(steering_path)
    decision = read_json(decision_path)
    summary_rows = summary.get("summary") or []
    inverse_summary = next(
        (
            row
            for row in summary_rows
            if str(row.get("algorithm"))
            == "mdqd_age2_adaptive_portfolio_inverse_feasible_posterior_gap_response"
        ),
        {},
    )
    regret_rows = regret.get("aggregate") or []
    inverse_regret = next(
        (
            row
            for row in regret_rows
            if str(row.get("algorithm"))
            == "mdqd_age2_adaptive_portfolio_inverse_feasible_posterior_gap_response"
        ),
        {},
    )
    active_regret = next(
        (
            row
            for row in regret_rows
            if str(row.get("algorithm")) == "mdqd_age2_adaptive_portfolio_active_pvoi_response"
        ),
        {},
    )
    posterior_regret = next(
        (
            row
            for row in regret_rows
            if str(row.get("algorithm"))
            == "mdqd_age2_adaptive_portfolio_posterior_gap_active_pvoi_response"
        ),
        {},
    )
    feasible_regret = next(
        (
            row
            for row in regret_rows
            if str(row.get("algorithm"))
            == "mdqd_age2_adaptive_portfolio_feasible_posterior_gap_response"
        ),
        {},
    )
    random_regret = next(
        (row for row in regret_rows if str(row.get("algorithm")) == "random"),
        {},
    )
    steering_rows = steering.get("aggregate") or []
    inverse_steering = next(
        (
            row
            for row in steering_rows
            if str(row.get("algorithm"))
            == "mdqd_age2_adaptive_portfolio_inverse_feasible_posterior_gap_response"
        ),
        {},
    )
    status_ok = decision.get("status") == "keep_as_inverse_prototype_proposal_diagnostic_not_default"
    boundary_text = " ".join(str(item) for item in decision.get("claim_boundary", []))
    next_action_text = str(decision.get("next_action", ""))
    boundary_ok = (
        "Do not promote Patch124" in boundary_text
        and "fallback" in next_action_text
        and "Patch120 active-PVOI" in next_action_text
    )
    inverse_regret_value = float(inverse_regret.get("regret_qd_observable_mean", 999.0))
    active_regret_value = float(active_regret.get("regret_qd_observable_mean", 999.0))
    posterior_regret_value = float(posterior_regret.get("regret_qd_observable_mean", 999.0))
    feasible_regret_value = float(feasible_regret.get("regret_qd_observable_mean", 999.0))
    random_regret_value = float(random_regret.get("regret_qd_observable_mean", 999.0))
    data_ok = (
        summary.get("budget") == 36
        and sorted(summary.get("seeds") or []) == [7, 11, 19]
        and int(inverse_summary.get("run_count", 0)) == 3
        and float(inverse_summary.get("official_driver_fraction_mean", 0.0)) == 1.0
        and inverse_regret_value < feasible_regret_value
        and inverse_regret_value < random_regret_value
        and inverse_regret_value > active_regret_value
        and inverse_regret_value > posterior_regret_value
        and float(inverse_regret.get("cell_quality_regret_mean", 999.0))
        < float(active_regret.get("cell_quality_regret_mean", 0.0))
        and float(inverse_steering.get("pooled_prescreen_selected_predicted_hit_rate", 0.0)) >= 0.20
        and float(inverse_steering.get("pooled_target_cell_hit_rate", 0.0)) <= 0.10
    )
    return {
        "ok": bool(status_ok and boundary_ok and data_ok),
        "summary_path": str(summary_path),
        "regret_path": str(regret_path),
        "steering_path": str(steering_path),
        "decision_path": str(decision_path),
        "decision": decision.get("status"),
        "regret_qd_observable_mean": inverse_regret.get("regret_qd_observable_mean"),
        "patch120_regret_qd_observable_mean": active_regret.get("regret_qd_observable_mean"),
        "patch122_regret_qd_observable_mean": posterior_regret.get("regret_qd_observable_mean"),
        "patch123_regret_qd_observable_mean": feasible_regret.get("regret_qd_observable_mean"),
        "random_regret_qd_observable_mean": random_regret.get("regret_qd_observable_mean"),
        "coverage_regret_mean": inverse_regret.get("coverage_regret_mean"),
        "cell_quality_regret_mean": inverse_regret.get("cell_quality_regret_mean"),
        "target_hit_rate": inverse_steering.get("pooled_target_cell_hit_rate"),
        "prescreen_predicted_hit_rate": inverse_steering.get(
            "pooled_prescreen_selected_predicted_hit_rate"
        ),
        "archive_update_rate": inverse_steering.get("pooled_archive_update_rate"),
        "status_ok": status_ok,
        "boundary_ok": boundary_ok,
        "data_ok": data_ok,
    }


def _patch125_coverage_gated_inverse_pvoi(root: Path) -> dict[str, Any]:
    summary_path = root / "paper_notes/patch125_coverage_gated_inverse_pvoi_response_b36/patch42_summary.json"
    regret_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch125_coverage_gated_inverse_pvoi_b36/high_fidelity_archive_regret.json"
    )
    steering_path = (
        root
        / "paper_notes/patch125_coverage_gated_inverse_pvoi_response_descriptor_steering_b36/descriptor_steering_error_audit.json"
    )
    decision_path = root / "paper_notes/patch125_coverage_gated_inverse_pvoi_response_b36/patch125_decision.json"
    required = [summary_path, regret_path, steering_path, decision_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    summary = read_json(summary_path)
    regret = read_json(regret_path)
    steering = read_json(steering_path)
    decision = read_json(decision_path)
    summary_rows = summary.get("summary") or []
    patch125_summary = next(
        (
            row
            for row in summary_rows
            if str(row.get("algorithm"))
            == "mdqd_age2_adaptive_portfolio_coverage_gated_inverse_pvoi_response"
        ),
        {},
    )
    regret_rows = regret.get("aggregate") or []

    def regret_row(name: str) -> dict[str, Any]:
        return next((row for row in regret_rows if str(row.get("algorithm")) == name), {})

    patch125_regret = regret_row("mdqd_age2_adaptive_portfolio_coverage_gated_inverse_pvoi_response")
    active_regret = regret_row("mdqd_age2_adaptive_portfolio_active_pvoi_response")
    posterior_regret = regret_row("mdqd_age2_adaptive_portfolio_posterior_gap_active_pvoi_response")
    inverse_regret = regret_row("mdqd_age2_adaptive_portfolio_inverse_feasible_posterior_gap_response")
    random_regret = regret_row("random")
    steering_rows = steering.get("aggregate") or []
    patch125_steering = next(
        (
            row
            for row in steering_rows
            if str(row.get("algorithm"))
            == "mdqd_age2_adaptive_portfolio_coverage_gated_inverse_pvoi_response"
        ),
        {},
    )
    metrics = decision.get("key_metrics") or {}
    status_ok = decision.get("status") == "keep_as_coverage_regret_repair_diagnostic_not_default"
    boundary_text = " ".join(str(item) for item in decision.get("claim_boundary", []))
    next_action_text = str(decision.get("next_action", ""))
    boundary_ok = (
        "Do not promote Patch125" in boundary_text
        and "target-hit" in boundary_text
        and (
            "quality no-degrade" in next_action_text
            or "quality-preserving" in next_action_text
            or "descriptor-local elite floor" in next_action_text
        )
    )
    patch125_regret_value = float(patch125_regret.get("regret_qd_observable_mean", 999.0))
    active_regret_value = float(active_regret.get("regret_qd_observable_mean", 999.0))
    posterior_regret_value = float(posterior_regret.get("regret_qd_observable_mean", 999.0))
    inverse_regret_value = float(inverse_regret.get("regret_qd_observable_mean", 999.0))
    random_regret_value = float(random_regret.get("regret_qd_observable_mean", 999.0))
    patch125_coverage_regret = float(patch125_regret.get("coverage_regret_mean", 999.0))
    active_coverage_regret = float(active_regret.get("coverage_regret_mean", 999.0))
    inverse_coverage_regret = float(inverse_regret.get("coverage_regret_mean", 999.0))
    patch125_cell_quality_regret = float(patch125_regret.get("cell_quality_regret_mean", 999.0))
    inverse_cell_quality_regret = float(inverse_regret.get("cell_quality_regret_mean", 999.0))
    quality_caveat_ok = patch125_cell_quality_regret > inverse_cell_quality_regret
    gate_entries = int(metrics.get("coverage_gate_entries", 0))
    fallback_selected = int(metrics.get("coverage_gate_active_fallback_selected", 0))
    prototype_selected = int(metrics.get("coverage_gate_inverse_prototype_selected", 0))
    gate_ok = gate_entries >= 12 and fallback_selected >= 1 and prototype_selected >= 1
    data_ok = (
        summary.get("budget") == 36
        and sorted(summary.get("seeds") or []) == [7, 11, 19]
        and int(patch125_summary.get("run_count", 0)) == 3
        and float(patch125_summary.get("official_driver_fraction_mean", 0.0)) == 1.0
        and patch125_regret_value < active_regret_value
        and patch125_regret_value < posterior_regret_value
        and patch125_regret_value < inverse_regret_value
        and patch125_regret_value < random_regret_value
        and patch125_coverage_regret < active_coverage_regret
        and patch125_coverage_regret < inverse_coverage_regret
        and quality_caveat_ok
        and float(patch125_steering.get("pooled_archive_update_rate", 0.0)) >= 0.90
        and float(patch125_steering.get("pooled_target_cell_hit_rate", 1.0)) <= 0.05
        and float(patch125_steering.get("pooled_prescreen_selected_predicted_hit_rate", 1.0)) <= 0.05
        and gate_ok
    )
    return {
        "ok": bool(status_ok and boundary_ok and data_ok),
        "summary_path": str(summary_path),
        "regret_path": str(regret_path),
        "steering_path": str(steering_path),
        "decision_path": str(decision_path),
        "decision": decision.get("status"),
        "regret_qd_observable_mean": patch125_regret.get("regret_qd_observable_mean"),
        "patch120_regret_qd_observable_mean": active_regret.get("regret_qd_observable_mean"),
        "patch122_regret_qd_observable_mean": posterior_regret.get("regret_qd_observable_mean"),
        "patch124_regret_qd_observable_mean": inverse_regret.get("regret_qd_observable_mean"),
        "random_regret_qd_observable_mean": random_regret.get("regret_qd_observable_mean"),
        "coverage_regret_mean": patch125_regret.get("coverage_regret_mean"),
        "patch120_coverage_regret_mean": active_regret.get("coverage_regret_mean"),
        "patch124_coverage_regret_mean": inverse_regret.get("coverage_regret_mean"),
        "cell_quality_regret_mean": patch125_regret.get("cell_quality_regret_mean"),
        "patch124_cell_quality_regret_mean": inverse_regret.get("cell_quality_regret_mean"),
        "quality_selected_official_likelihood_mean": patch125_summary.get(
            "quality_selected_official_likelihood_mean"
        ),
        "target_hit_rate": patch125_steering.get("pooled_target_cell_hit_rate"),
        "prescreen_predicted_hit_rate": patch125_steering.get(
            "pooled_prescreen_selected_predicted_hit_rate"
        ),
        "archive_update_rate": patch125_steering.get("pooled_archive_update_rate"),
        "coverage_gate_entries": gate_entries,
        "coverage_gate_active_fallback_selected": fallback_selected,
        "coverage_gate_inverse_prototype_selected": prototype_selected,
        "status_ok": status_ok,
        "boundary_ok": boundary_ok,
        "data_ok": data_ok,
        "quality_caveat_ok": quality_caveat_ok,
        "gate_ok": gate_ok,
    }


def _patch126_quality_preserving_coverage_gated_inverse_pvoi(root: Path) -> dict[str, Any]:
    summary_path = root / "paper_notes/patch126_quality_preserving_coverage_gated_inverse_pvoi_response_b36/patch42_summary.json"
    regret_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch126_quality_preserving_coverage_gated_inverse_pvoi_b36_s7_s11_s19/high_fidelity_archive_regret.json"
    )
    steering_path = (
        root
        / "paper_notes/patch126_quality_preserving_coverage_gated_inverse_pvoi_response_descriptor_steering_b36/descriptor_steering_error_audit.json"
    )
    decision_path = root / "paper_notes/patch126_quality_preserving_coverage_gated_inverse_pvoi_response_b36/patch126_decision.json"
    required = [summary_path, regret_path, steering_path, decision_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    summary = read_json(summary_path)
    regret = read_json(regret_path)
    steering = read_json(steering_path)
    decision = read_json(decision_path)
    summary_rows = summary.get("summary") or []
    patch126_summary = next(
        (
            row
            for row in summary_rows
            if str(row.get("algorithm"))
            == "mdqd_age2_adaptive_portfolio_qualitypreservingcoveragegatedinversepvoiresponse"
        ),
        {},
    )
    regret_rows = regret.get("aggregate") or []

    def regret_row(name: str) -> dict[str, Any]:
        return next((row for row in regret_rows if str(row.get("algorithm")) == name), {})

    patch126_regret = regret_row(
        "mdqd_age2_adaptive_portfolio_qualitypreservingcoveragegatedinversepvoiresponse"
    )
    patch125_regret = regret_row("mdqd_age2_adaptive_portfolio_coverage_gated_inverse_pvoi_response")
    patch124_regret = regret_row("mdqd_age2_adaptive_portfolio_inverse_feasible_posterior_gap_response")
    active_regret = regret_row("mdqd_age2_adaptive_portfolio_active_pvoi_response")
    random_regret = regret_row("random")
    steering_rows = steering.get("aggregate") or []
    patch126_steering = next(
        (
            row
            for row in steering_rows
            if str(row.get("algorithm"))
            == "mdqd_age2_adaptive_portfolio_qualitypreservingcoveragegatedinversepvoiresponse"
        ),
        {},
    )
    metrics = decision.get("key_metrics") or {}
    status_ok = decision.get("status") == "reject_as_default_keep_quality_floor_failure_diagnostic"
    boundary_text = " ".join(str(item) for item in decision.get("claim_boundary", []))
    next_action_text = str(decision.get("next_action", ""))
    boundary_ok = (
        "should not replace" in boundary_text
        and "local floors" in boundary_text
        and "not guarantee high-fidelity cell-quality preservation" in boundary_text
        and "cell-level Pareto/no-degrade" in next_action_text
    )
    patch126_regret_value = float(patch126_regret.get("regret_qd_observable_mean", 0.0))
    patch125_regret_value = float(patch125_regret.get("regret_qd_observable_mean", 999.0))
    active_regret_value = float(active_regret.get("regret_qd_observable_mean", 999.0))
    random_regret_value = float(random_regret.get("regret_qd_observable_mean", 999.0))
    patch126_cell_quality_regret = float(patch126_regret.get("cell_quality_regret_mean", 0.0))
    patch125_cell_quality_regret = float(patch125_regret.get("cell_quality_regret_mean", 999.0))
    patch124_cell_quality_regret = float(patch124_regret.get("cell_quality_regret_mean", 999.0))
    entries = int(metrics.get("quality_preserving_entries", 0))
    enabled = int(metrics.get("quality_preserving_enabled", 0))
    active_selected = int(metrics.get("coverage_gate_active_fallback_selected", 0))
    inverse_selected = int(metrics.get("coverage_gate_inverse_prototype_selected", 0))
    gate_ok = entries >= 12 and enabled == entries and active_selected >= 1 and inverse_selected >= 1
    diagnostic_negative_ok = (
        patch126_regret_value > patch125_regret_value
        and patch126_regret_value > active_regret_value
        and patch126_regret_value < random_regret_value
        and patch126_cell_quality_regret > patch125_cell_quality_regret
        and patch126_cell_quality_regret > patch124_cell_quality_regret
    )
    data_ok = (
        summary.get("budget") == 36
        and sorted(summary.get("seeds") or []) == [7, 11, 19]
        and int(patch126_summary.get("run_count", 0)) == 3
        and float(patch126_summary.get("official_driver_fraction_mean", 0.0)) == 1.0
        and diagnostic_negative_ok
        and float(patch126_steering.get("pooled_archive_update_rate", 0.0)) >= 0.90
        and float(patch126_steering.get("pooled_target_cell_hit_rate", 1.0)) <= 0.10
        and gate_ok
    )
    return {
        "ok": bool(status_ok and boundary_ok and data_ok),
        "summary_path": str(summary_path),
        "regret_path": str(regret_path),
        "steering_path": str(steering_path),
        "decision_path": str(decision_path),
        "decision": decision.get("status"),
        "regret_qd_observable_mean": patch126_regret.get("regret_qd_observable_mean"),
        "patch125_regret_qd_observable_mean": patch125_regret.get("regret_qd_observable_mean"),
        "patch120_regret_qd_observable_mean": active_regret.get("regret_qd_observable_mean"),
        "random_regret_qd_observable_mean": random_regret.get("regret_qd_observable_mean"),
        "coverage_regret_mean": patch126_regret.get("coverage_regret_mean"),
        "cell_quality_regret_mean": patch126_regret.get("cell_quality_regret_mean"),
        "patch125_cell_quality_regret_mean": patch125_regret.get("cell_quality_regret_mean"),
        "patch124_cell_quality_regret_mean": patch124_regret.get("cell_quality_regret_mean"),
        "quality_selected_official_likelihood_mean": patch126_summary.get(
            "quality_selected_official_likelihood_mean"
        ),
        "target_hit_rate": patch126_steering.get("pooled_target_cell_hit_rate"),
        "prescreen_predicted_hit_rate": patch126_steering.get(
            "pooled_prescreen_selected_predicted_hit_rate"
        ),
        "prescreen_any_candidate_hit_rate": patch126_steering.get(
            "pooled_prescreen_any_candidate_hit_rate"
        ),
        "archive_update_rate": patch126_steering.get("pooled_archive_update_rate"),
        "quality_preserving_entries": entries,
        "quality_preserving_enabled": enabled,
        "coverage_gate_active_fallback_selected": active_selected,
        "coverage_gate_inverse_prototype_selected": inverse_selected,
        "status_ok": status_ok,
        "boundary_ok": boundary_ok,
        "data_ok": data_ok,
        "gate_ok": gate_ok,
        "diagnostic_negative_ok": diagnostic_negative_ok,
    }


def _patch127_cell_pareto_nodegrade(root: Path) -> dict[str, Any]:
    summary_path = root / "paper_notes/patch127_cell_pareto_nodegrade_response_b36/patch42_summary.json"
    regret_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch127_cell_pareto_nodegrade_b36_s7_s11_s19/high_fidelity_archive_regret.json"
    )
    steering_path = (
        root
        / "paper_notes/patch127_cell_pareto_nodegrade_response_descriptor_steering_b36/descriptor_steering_error_audit.json"
    )
    decision_path = root / "paper_notes/patch127_cell_pareto_nodegrade_response_b36/patch127_decision.json"
    required = [summary_path, regret_path, steering_path, decision_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    summary = read_json(summary_path)
    regret = read_json(regret_path)
    steering = read_json(steering_path)
    decision = read_json(decision_path)
    patch127_summary = next(
        (
            row
            for row in summary.get("summary") or []
            if str(row.get("algorithm"))
            == "mdqd_age2_adaptive_portfolio_cell_pareto_nodegrade_response"
        ),
        {},
    )

    def regret_row(name: str) -> dict[str, Any]:
        return next(
            (row for row in regret.get("aggregate") or [] if str(row.get("algorithm")) == name),
            {},
        )

    patch127_regret = regret_row(
        "mdqd_age2_adaptive_portfolio_cell_pareto_nodegrade_response"
    )
    patch125_regret = regret_row("mdqd_age2_adaptive_portfolio_coverage_gated_inverse_pvoi_response")
    patch120_regret = regret_row("mdqd_age2_adaptive_portfolio_active_pvoi_response")
    random_regret = regret_row("random")
    patch127_steering = next(
        (
            row
            for row in steering.get("aggregate") or []
            if str(row.get("algorithm"))
            == "mdqd_age2_adaptive_portfolio_cell_pareto_nodegrade_response"
        ),
        {},
    )
    metrics = decision.get("key_metrics") or {}
    status_ok = decision.get("status") == "reject_as_default_keep_pareto_nodegrade_failure_diagnostic"
    boundary_text = " ".join(str(item) for item in decision.get("claim_boundary", []))
    next_action_text = str(decision.get("next_action", ""))
    boundary_ok = (
        "should not replace" in boundary_text
        and "local no-degrade feasibility" in boundary_text
        and "slightly worse than same-seed random" in boundary_text
        and "Safe Feedback Principle" in boundary_text
        and "Do not tune Pareto weights" in next_action_text
    )
    patch127_regret_value = float(patch127_regret.get("regret_qd_observable_mean", 0.0))
    patch125_regret_value = float(patch125_regret.get("regret_qd_observable_mean", 999.0))
    patch120_regret_value = float(patch120_regret.get("regret_qd_observable_mean", 999.0))
    random_regret_value = float(random_regret.get("regret_qd_observable_mean", 999.0))
    entries = int(metrics.get("cell_pareto_entries", 0))
    no_degrade_ok = int(metrics.get("cell_pareto_no_degrade_ok", 0))
    frontier_selected = int(metrics.get("cell_pareto_frontier_selected", 0))
    inverse_selected = int(metrics.get("cell_pareto_inverse_prototype_selected", 0))
    active_selected = int(metrics.get("cell_pareto_active_fallback_selected", 0))
    pareto_mechanics_ok = (
        entries >= 12
        and no_degrade_ok == entries
        and frontier_selected == entries
        and inverse_selected >= 1
        and active_selected >= 1
    )
    diagnostic_negative_ok = (
        patch127_regret_value > patch125_regret_value
        and patch127_regret_value > patch120_regret_value
        and patch127_regret_value > random_regret_value
        and float(patch127_steering.get("pooled_archive_update_rate", 1.0)) <= 0.55
        and float(patch127_steering.get("pooled_target_cell_hit_rate", 1.0)) == 0.0
        and float(patch127_steering.get("pooled_prescreen_selected_predicted_hit_rate", 1.0))
        == 0.0
    )
    data_ok = (
        summary.get("budget") == 36
        and sorted(summary.get("seeds") or []) == [7, 11, 19]
        and int(patch127_summary.get("run_count", 0)) == 3
        and float(patch127_summary.get("official_driver_fraction_mean", 0.0)) == 1.0
        and pareto_mechanics_ok
        and diagnostic_negative_ok
    )
    return {
        "ok": bool(status_ok and boundary_ok and data_ok),
        "summary_path": str(summary_path),
        "regret_path": str(regret_path),
        "steering_path": str(steering_path),
        "decision_path": str(decision_path),
        "decision": decision.get("status"),
        "regret_qd_observable_mean": patch127_regret.get("regret_qd_observable_mean"),
        "patch125_regret_qd_observable_mean": patch125_regret.get("regret_qd_observable_mean"),
        "patch120_regret_qd_observable_mean": patch120_regret.get("regret_qd_observable_mean"),
        "random_regret_qd_observable_mean": random_regret.get("regret_qd_observable_mean"),
        "coverage_regret_mean": patch127_regret.get("coverage_regret_mean"),
        "cell_quality_regret_mean": patch127_regret.get("cell_quality_regret_mean"),
        "quality_selected_official_likelihood_mean": patch127_summary.get(
            "quality_selected_official_likelihood_mean"
        ),
        "target_hit_rate": patch127_steering.get("pooled_target_cell_hit_rate"),
        "prescreen_predicted_hit_rate": patch127_steering.get(
            "pooled_prescreen_selected_predicted_hit_rate"
        ),
        "prescreen_any_candidate_hit_rate": patch127_steering.get(
            "pooled_prescreen_any_candidate_hit_rate"
        ),
        "archive_update_rate": patch127_steering.get("pooled_archive_update_rate"),
        "cell_pareto_entries": entries,
        "cell_pareto_no_degrade_ok": no_degrade_ok,
        "cell_pareto_frontier_selected": frontier_selected,
        "cell_pareto_inverse_prototype_selected": inverse_selected,
        "cell_pareto_active_fallback_selected": active_selected,
        "status_ok": status_ok,
        "boundary_ok": boundary_ok,
        "data_ok": data_ok,
        "pareto_mechanics_ok": pareto_mechanics_ok,
        "diagnostic_negative_ok": diagnostic_negative_ok,
    }


def _patch128_learned_descriptor_pivot(root: Path) -> dict[str, Any]:
    plan_path = root / "paper_notes/patch128_learned_descriptor_pivot/patch128_2027_method_pivot_plan.json"
    dataset_path = root / "paper_notes/patch128_learned_descriptor_pivot/dataset_summary.json"
    audit_path = root / "paper_notes/patch128_learned_descriptor_pivot/learned_descriptor_audit.json"
    smoke_dataset_path = root / "paper_notes/patch128_trajectory_contract_smoke_dataset/dataset_summary.json"
    smoke_eval_path = root / "results/patch128_trajectory_contract_smoke_s128/evaluations.jsonl"
    smoke_trajectory_dir = root / "results/patch128_trajectory_contract_smoke_s128/trajectories"
    required = [plan_path, dataset_path, audit_path, smoke_dataset_path, smoke_eval_path]
    missing = [str(path) for path in required if not path.exists()]
    trajectory_paths = sorted(smoke_trajectory_dir.glob("*.json")) if smoke_trajectory_dir.exists() else []
    if missing or not trajectory_paths:
        return {
            "ok": False,
            "missing": missing,
            "trajectory_artifact_count": len(trajectory_paths),
        }

    plan = read_json(plan_path)
    dataset = read_json(dataset_path)
    audit = read_json(audit_path)
    smoke_dataset = read_json(smoke_dataset_path)
    decision = audit.get("decision") or {}
    plan_decision = plan.get("decision") or {}
    learned_plan = plan_decision.get("learned_descriptors") or {}
    branches_plan = plan_decision.get("structure_conditioned_policy_branches") or {}
    marl_plan = plan_decision.get("value_decomposition_marl") or {}

    old_mae = float(
        ((audit.get("old_descriptor") or {}).get("official_regression") or {}).get("mae", 999.0)
    )
    learned_mae = float(
        ((audit.get("learned_descriptor_proxy") or {}).get("official_regression") or {}).get(
            "mae", 999.0
        )
    )
    old_reversal = float(
        ((audit.get("old_descriptor") or {}).get("official_ranking_reversal") or {}).get(
            "ranking_reversal_rate", 0.0
        )
    )
    learned_reversal = float(
        ((audit.get("learned_descriptor_proxy") or {}).get("official_ranking_reversal") or {}).get(
            "ranking_reversal_rate", 999.0
        )
    )
    landing_ratio = float((decision.get("observed") or {}).get("landing_accuracy_ratio", 0.0))

    plan_ok = (
        plan.get("schema") == "md_qd_swarm_patch128_2027_method_pivot_plan_v1"
        and learned_plan.get("status") == "adopt_phase_a"
        and learned_plan.get("replace_online_archive_now") is False
        and branches_plan.get("status") == "phase_b_after_descriptor_gate"
        and marl_plan.get("status") == "phase_c_modified"
        and marl_plan.get("direct_qmix") is False
    )
    dataset_ok = (
        dataset.get("schema") == "md_qd_swarm_learned_descriptor_dataset_summary_v1"
        and int(dataset.get("record_count", 0)) >= 200000
        and float(dataset.get("official_score_coverage_rate", 0.0)) >= 0.30
        and float(dataset.get("trajectory_coverage_rate", 1.0)) == 0.0
        and bool((dataset.get("decision_gate") or {}).get("final_trajectory_encoder_ready"))
        is False
    )
    audit_ok = (
        audit.get("schema") == "md_qd_swarm_patch128_learned_descriptor_audit_v1"
        and decision.get("adopt_now") is False
        and decision.get("passes_offline_gate") is False
        and decision.get("replace_online_archive_now") is False
        and learned_mae < old_mae
        and landing_ratio >= 0.90
        and learned_reversal > old_reversal
    )
    smoke_ok = (
        smoke_dataset.get("schema") == "md_qd_swarm_learned_descriptor_dataset_summary_v1"
        and int(smoke_dataset.get("record_count", 0)) == 4
        and float(smoke_dataset.get("official_score_coverage_rate", 0.0)) == 1.0
        and float(smoke_dataset.get("trajectory_coverage_rate", 0.0)) == 1.0
        and bool((smoke_dataset.get("decision_gate") or {}).get("final_trajectory_encoder_ready"))
        is True
        and len(trajectory_paths) >= 8
    )
    return {
        "ok": bool(plan_ok and dataset_ok and audit_ok and smoke_ok),
        "plan_path": str(plan_path),
        "dataset_path": str(dataset_path),
        "audit_path": str(audit_path),
        "smoke_dataset_path": str(smoke_dataset_path),
        "smoke_eval_path": str(smoke_eval_path),
        "trajectory_artifact_count": len(trajectory_paths),
        "plan_ok": plan_ok,
        "dataset_ok": dataset_ok,
        "audit_ok": audit_ok,
        "smoke_ok": smoke_ok,
        "record_count": dataset.get("record_count"),
        "official_score_coverage_rate": dataset.get("official_score_coverage_rate"),
        "legacy_trajectory_coverage_rate": dataset.get("trajectory_coverage_rate"),
        "smoke_trajectory_coverage_rate": smoke_dataset.get("trajectory_coverage_rate"),
        "old_descriptor_official_mae": old_mae,
        "learned_descriptor_official_mae": learned_mae,
        "official_mae_gain": (decision.get("observed") or {}).get("official_mae_gain"),
        "landing_accuracy_ratio": landing_ratio,
        "old_ranking_reversal_rate": old_reversal,
        "learned_ranking_reversal_rate": learned_reversal,
        "replace_online_archive_now": decision.get("replace_online_archive_now"),
        "passes_offline_gate": decision.get("passes_offline_gate"),
        "next_actions": plan.get("next_actions", []),
    }


def _patch129_learned_descriptor_encoder_smoke(root: Path) -> dict[str, Any]:
    dataset_path = root / "paper_notes/patch128_trajectory_collect_b24_s129_dataset/dataset_summary.json"
    audit_path = root / "paper_notes/patch128_trajectory_collect_b24_s129_audit/learned_descriptor_audit.json"
    encoder_path = root / "paper_notes/patch129_learned_descriptor_encoder_smoke/learned_descriptor_encoder_smoke.json"
    model_path = root / "paper_notes/patch129_learned_descriptor_encoder_smoke/learned_descriptor_encoder_smoke.pt"
    sarenv_traj_dir = root / "results/patch128_trajectory_collect_sarenv_b24_s129/trajectories"
    marvel_traj_dir = root / "results/patch128_trajectory_collect_marvel_b24_s129/trajectories"
    required = [dataset_path, audit_path, encoder_path, model_path]
    missing = [str(path) for path in required if not path.exists()]
    sarenv_traj_count = len(list(sarenv_traj_dir.glob("*.json"))) if sarenv_traj_dir.exists() else 0
    marvel_traj_count = len(list(marvel_traj_dir.glob("*.json"))) if marvel_traj_dir.exists() else 0
    if missing:
        return {
            "ok": False,
            "missing": missing,
            "sarenv_trajectory_artifact_count": sarenv_traj_count,
            "marvel_trajectory_artifact_count": marvel_traj_count,
        }

    dataset = read_json(dataset_path)
    audit = read_json(audit_path)
    encoder = read_json(encoder_path)
    decision = audit.get("decision") or {}
    encoder_decision = encoder.get("decision") or {}
    old_mae = float(
        ((audit.get("old_descriptor") or {}).get("official_regression") or {}).get("mae", 999.0)
    )
    learned_mae = float(
        ((audit.get("learned_descriptor_proxy") or {}).get("official_regression") or {}).get(
            "mae", 999.0
        )
    )
    metrics = encoder.get("metrics") or {}
    dataset_ok = (
        dataset.get("schema") == "md_qd_swarm_learned_descriptor_dataset_summary_v1"
        and int(dataset.get("record_count", 0)) == 48
        and int(dataset.get("input_path_count", 0)) == 2
        and float(dataset.get("trajectory_coverage_rate", 0.0)) == 1.0
        and float(dataset.get("official_score_coverage_rate", 0.0)) == 1.0
        and bool((dataset.get("decision_gate") or {}).get("final_trajectory_encoder_ready"))
        is True
    )
    audit_ok = (
        audit.get("schema") == "md_qd_swarm_patch128_learned_descriptor_audit_v1"
        and decision.get("replace_online_archive_now") is False
        and decision.get("passes_offline_gate") is False
        and float(audit.get("trajectory_coverage", 0.0)) == 1.0
        and learned_mae < old_mae
    )
    encoder_ok = (
        encoder.get("schema") == "md_qd_swarm_patch129_learned_descriptor_encoder_smoke_v1"
        and int(encoder.get("record_count", 0)) == 48
        and int(encoder.get("feature_count", 0)) >= 100
        and float(encoder.get("trajectory_coverage", 0.0)) == 1.0
        and encoder.get("device") == "cuda"
        and bool(encoder.get("cuda_available")) is True
        and float(metrics.get("validation_official_mae", 999.0)) < old_mae
        and int(metrics.get("latent_archive_occupied", 0)) == int(metrics.get("latent_archive_capacity", -1))
        and encoder_decision.get("replace_online_archive_now") is False
        and encoder_decision.get("passes_encoder_gate") is False
    )
    trajectory_ok = sarenv_traj_count >= 48 and marvel_traj_count >= 48
    return {
        "ok": bool(dataset_ok and audit_ok and encoder_ok and trajectory_ok),
        "dataset_path": str(dataset_path),
        "audit_path": str(audit_path),
        "encoder_path": str(encoder_path),
        "model_path": str(model_path),
        "dataset_ok": dataset_ok,
        "audit_ok": audit_ok,
        "encoder_ok": encoder_ok,
        "trajectory_ok": trajectory_ok,
        "sarenv_trajectory_artifact_count": sarenv_traj_count,
        "marvel_trajectory_artifact_count": marvel_traj_count,
        "record_count": dataset.get("record_count"),
        "trajectory_coverage_rate": dataset.get("trajectory_coverage_rate"),
        "old_descriptor_official_mae": old_mae,
        "learned_descriptor_proxy_official_mae": learned_mae,
        "encoder_validation_official_mae": metrics.get("validation_official_mae"),
        "encoder_validation_descriptor_mae": metrics.get("validation_descriptor_mae"),
        "encoder_official_spearman": metrics.get("all_official_spearman"),
        "encoder_latent_ranking_reversal_rate": metrics.get("latent_ranking_reversal_rate"),
        "encoder_latent_archive_occupied": metrics.get("latent_archive_occupied"),
        "encoder_latent_archive_capacity": metrics.get("latent_archive_capacity"),
        "replace_online_archive_now": encoder_decision.get("replace_online_archive_now"),
        "passes_encoder_gate": encoder_decision.get("passes_encoder_gate"),
    }


def _patch130_larger_learned_descriptor_audit(root: Path) -> dict[str, Any]:
    decision_path = root / "paper_notes/patch130_three_upgrade_trend_decision.json"
    dataset_path = root / "paper_notes/patch130_trajectory_collect_b72_s130_dataset/dataset_summary.json"
    audit_path = root / "paper_notes/patch130_trajectory_collect_b72_s130_audit/learned_descriptor_audit.json"
    encoder_path = root / "paper_notes/patch130_learned_descriptor_encoder_b72_s130/learned_descriptor_encoder_smoke.json"
    model_path = root / "paper_notes/patch130_learned_descriptor_encoder_b72_s130/learned_descriptor_encoder_smoke.pt"
    sarenv_traj_dir = root / "results/patch130_trajectory_collect_sarenv_b72_s130/trajectories"
    marvel_traj_dir = root / "results/patch130_trajectory_collect_marvel_b72_s130/trajectories"
    required = [decision_path, dataset_path, audit_path, encoder_path, model_path]
    missing = [str(path) for path in required if not path.exists()]
    sarenv_traj_count = len(list(sarenv_traj_dir.glob("*.json"))) if sarenv_traj_dir.exists() else 0
    marvel_traj_count = len(list(marvel_traj_dir.glob("*.json"))) if marvel_traj_dir.exists() else 0
    if missing:
        return {
            "ok": False,
            "missing": missing,
            "sarenv_trajectory_artifact_count": sarenv_traj_count,
            "marvel_trajectory_artifact_count": marvel_traj_count,
        }

    decision_doc = read_json(decision_path)
    dataset = read_json(dataset_path)
    audit = read_json(audit_path)
    encoder = read_json(encoder_path)
    decision = audit.get("decision") or {}
    encoder_decision = encoder.get("decision") or {}
    patch130_metrics = decision_doc.get("patch130_metrics") or {}
    old_mae = float(
        ((audit.get("old_descriptor") or {}).get("official_regression") or {}).get("mae", 999.0)
    )
    learned_mae = float(
        ((audit.get("learned_descriptor_proxy") or {}).get("official_regression") or {}).get(
            "mae", 999.0
        )
    )
    old_landing = float(
        ((audit.get("old_descriptor") or {}).get("landing_predictability") or {}).get(
            "exact_accuracy", 0.0
        )
    )
    learned_landing = float(
        ((audit.get("learned_descriptor_proxy") or {}).get("landing_predictability") or {}).get(
            "exact_accuracy", 0.0
        )
    )
    metrics = encoder.get("metrics") or {}
    dataset_ok = (
        dataset.get("schema") == "md_qd_swarm_learned_descriptor_dataset_summary_v1"
        and int(dataset.get("record_count", 0)) == 144
        and int(dataset.get("input_path_count", 0)) == 2
        and float(dataset.get("trajectory_coverage_rate", 0.0)) == 1.0
        and float(dataset.get("official_score_coverage_rate", 0.0)) == 1.0
        and bool((dataset.get("decision_gate") or {}).get("final_trajectory_encoder_ready"))
        is True
    )
    audit_ok = (
        audit.get("schema") == "md_qd_swarm_patch128_learned_descriptor_audit_v1"
        and decision.get("replace_online_archive_now") is False
        and decision.get("passes_offline_gate") is False
        and float(audit.get("trajectory_coverage", 0.0)) == 1.0
        and learned_mae < old_mae
        and learned_landing < old_landing
    )
    encoder_ok = (
        encoder.get("schema") == "md_qd_swarm_patch129_learned_descriptor_encoder_smoke_v1"
        and int(encoder.get("record_count", 0)) == 144
        and int(encoder.get("feature_count", 0)) >= 100
        and float(encoder.get("trajectory_coverage", 0.0)) == 1.0
        and encoder.get("device") == "cuda"
        and bool(encoder.get("cuda_available")) is True
        and float(metrics.get("validation_official_mae", 999.0)) < old_mae
        and int(metrics.get("latent_archive_occupied", 0)) == int(metrics.get("latent_archive_capacity", -1))
        and encoder_decision.get("replace_online_archive_now") is False
        and encoder_decision.get("passes_encoder_gate") is False
    )
    decision_ok = (
        decision_doc.get("schema") == "md_qd_swarm_patch130_three_upgrade_trend_decision_v1"
        and (decision_doc.get("decision") or {})
        .get("learned_descriptors", {})
        .get("replace_online_archive_now")
        is False
        and (decision_doc.get("decision") or {})
        .get("value_decomposition_marl", {})
        .get("direct_qmix")
        is False
        and float(patch130_metrics.get("official_mae_gain", 0.0)) > 0.05
    )
    trajectory_ok = sarenv_traj_count >= 144 and marvel_traj_count >= 144
    return {
        "ok": bool(dataset_ok and audit_ok and encoder_ok and decision_ok and trajectory_ok),
        "decision_path": str(decision_path),
        "dataset_path": str(dataset_path),
        "audit_path": str(audit_path),
        "encoder_path": str(encoder_path),
        "model_path": str(model_path),
        "dataset_ok": dataset_ok,
        "audit_ok": audit_ok,
        "encoder_ok": encoder_ok,
        "decision_ok": decision_ok,
        "trajectory_ok": trajectory_ok,
        "sarenv_trajectory_artifact_count": sarenv_traj_count,
        "marvel_trajectory_artifact_count": marvel_traj_count,
        "record_count": dataset.get("record_count"),
        "trajectory_coverage_rate": dataset.get("trajectory_coverage_rate"),
        "old_descriptor_official_mae": old_mae,
        "learned_descriptor_proxy_official_mae": learned_mae,
        "old_gene_to_cell_accuracy": old_landing,
        "learned_gene_to_cell_accuracy": learned_landing,
        "landing_accuracy_ratio": (learned_landing / old_landing) if old_landing > 0 else None,
        "encoder_validation_official_mae": metrics.get("validation_official_mae"),
        "encoder_validation_descriptor_mae": metrics.get("validation_descriptor_mae"),
        "encoder_official_spearman": metrics.get("all_official_spearman"),
        "encoder_latent_ranking_reversal_rate": metrics.get("latent_ranking_reversal_rate"),
        "encoder_latent_archive_occupied": metrics.get("latent_archive_occupied"),
        "encoder_latent_archive_capacity": metrics.get("latent_archive_capacity"),
        "replace_online_archive_now": encoder_decision.get("replace_online_archive_now"),
        "passes_encoder_gate": encoder_decision.get("passes_encoder_gate"),
        "next_actions": decision_doc.get("next_actions", []),
    }


def _patch131_landing_aware_learned_descriptor(root: Path) -> dict[str, Any]:
    base_dir = root / "paper_notes/patch131_landing_aware_learned_descriptor"
    main_path = base_dir / "landing_aware_learned_descriptor.json"
    model_path = base_dir / "landing_aware_learned_descriptor.pt"
    decision_path = base_dir / "patch131_decision.json"
    decision_md_path = base_dir / "patch131_decision.md"
    variant_paths = sorted(
        root.glob("paper_notes/patch131_landing_aware_learned_descriptor*/landing_aware_learned_descriptor.json")
    )
    required = [main_path, model_path, decision_path, decision_md_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return {
            "ok": False,
            "missing": missing,
            "variant_count": len(variant_paths),
        }

    main = read_json(main_path)
    decision = read_json(decision_path)
    metrics = main.get("metrics") or {}
    learned = main.get("landing_aware_learned_descriptor") or {}
    archive = learned.get("archive") or {}
    reversal = learned.get("predicted_score_vs_official_ranking_reversal") or {}
    decision_variants = decision.get("variants") or []
    any_variant_passed = any(bool(row.get("passes_shadow_gate")) for row in decision_variants)
    status = str(decision.get("status", ""))
    next_patch = decision.get("next_patch") or {}
    main_ok = (
        main.get("schema") == "md_qd_swarm_patch131_landing_aware_learned_descriptor_v1"
        and int(main.get("record_count", 0)) == 144
        and main.get("device") == "cuda"
        and bool(main.get("cuda_available")) is True
        and int(main.get("behavior_feature_count", 0)) >= 100
        and int(main.get("gene_feature_count", 0)) >= 20
        and (main.get("decision") or {}).get("replace_online_archive_now") is False
    )
    metrics_ok = (
        float(metrics.get("validation_official_mae", 999.0)) < 0.05
        and float(metrics.get("all_official_spearman", 0.0)) > 0.95
        and float(archive.get("entropy_norm", 0.0)) > 0.80
        and reversal.get("ranking_reversal_rate") is not None
    )
    decision_ok = (
        decision.get("schema") == "md_qd_swarm_patch131_landing_aware_decision_v1"
        and int(decision.get("variant_count", 0)) >= 4
        and decision.get("passes_any_shadow_gate") is False
        and "reject_online_replacement" in status
        and "hierarchical" in status
        and str(next_patch.get("name", "")).startswith("Patch132")
        and not any_variant_passed
    )
    return {
        "ok": bool(main_ok and metrics_ok and decision_ok),
        "main_path": str(main_path),
        "model_path": str(model_path),
        "decision_path": str(decision_path),
        "decision_md_path": str(decision_md_path),
        "main_ok": main_ok,
        "metrics_ok": metrics_ok,
        "decision_ok": decision_ok,
        "variant_count": len(variant_paths),
        "decision_variant_count": decision.get("variant_count"),
        "validation_official_mae": metrics.get("validation_official_mae"),
        "all_official_spearman": metrics.get("all_official_spearman"),
        "old_gene_to_cell_validation_accuracy": metrics.get("old_gene_to_cell_validation_accuracy"),
        "landing_aware_gene_to_latent_validation_accuracy": metrics.get(
            "landing_aware_gene_to_latent_validation_accuracy"
        ),
        "landing_accuracy_ratio_vs_old": metrics.get("landing_accuracy_ratio_vs_old"),
        "latent_entropy_norm": archive.get("entropy_norm"),
        "latent_ranking_reversal_rate": reversal.get("ranking_reversal_rate"),
        "passes_any_shadow_gate": decision.get("passes_any_shadow_gate"),
        "status": decision.get("status"),
        "best_calibration_variant": decision.get("best_calibration_variant"),
        "best_landing_variant": decision.get("best_landing_variant"),
        "best_ranking_variant": decision.get("best_ranking_variant"),
        "next_patch": next_patch,
    }


def _patch132_hierarchical_learned_descriptor(root: Path) -> dict[str, Any]:
    base_dir = root / "paper_notes/patch132_hierarchical_learned_descriptor"
    main_path = base_dir / "hierarchical_learned_descriptor.json"
    model_path = base_dir / "hierarchical_learned_descriptor.pt"
    decision_path = base_dir / "patch132_decision.json"
    decision_md_path = base_dir / "patch132_decision.md"
    variant_paths = sorted(
        root.glob("paper_notes/patch132_hierarchical_learned_descriptor*/hierarchical_learned_descriptor.json")
    )
    required = [main_path, model_path, decision_path, decision_md_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return {
            "ok": False,
            "missing": missing,
            "variant_count": len(variant_paths),
        }

    main = read_json(main_path)
    decision = read_json(decision_path)
    metrics = main.get("metrics") or {}
    fine = main.get("fine_promotion_layer") or {}
    fine_archive = fine.get("archive") or {}
    fine_reversal = fine.get("predicted_score_vs_official_ranking_reversal") or {}
    communication = main.get("communication_descriptor_audit") or {}
    decision_variants = decision.get("variants") or []
    best_landing_label = str(decision.get("best_coarse_landing_variant", ""))
    best_representation_label = str(decision.get("best_representation_proxy_variant", ""))
    c6_rows = [row for row in decision_variants if row.get("label") == "c6_control"]
    c6_row = c6_rows[0] if c6_rows else {}
    any_variant_passed = any(bool(row.get("passes_shadow_gate")) for row in decision_variants)
    status = str(decision.get("status", ""))
    next_patch = decision.get("next_patch") or {}
    main_ok = (
        main.get("schema") == "md_qd_swarm_patch132_hierarchical_learned_descriptor_v1"
        and int(main.get("record_count", 0)) == 144
        and main.get("device") == "cuda"
        and bool(main.get("cuda_available")) is True
        and int(main.get("behavior_feature_count", 0)) >= 100
        and int(main.get("gene_feature_count", 0)) >= 20
        and (main.get("decision") or {}).get("replace_online_archive_now") is False
    )
    metrics_ok = (
        float(metrics.get("validation_official_mae", 999.0)) < 0.05
        and float(metrics.get("all_official_spearman", 0.0)) > 0.95
        and float(fine_archive.get("entropy_norm", 0.0)) > 0.80
        and fine_reversal.get("ranking_reversal_rate") is not None
    )
    decision_ok = (
        decision.get("schema") == "md_qd_swarm_patch132_hierarchical_decision_v1"
        and int(decision.get("variant_count", 0)) >= 4
        and decision.get("passes_any_shadow_gate") is False
        and not any_variant_passed
        and "reject_online_replacement" in status
        and best_landing_label == "c6_control"
        and best_representation_label == "c6_control"
        and float(c6_row.get("coarse_landing_ratio_vs_old", 0.0)) >= 1.0
        and float(c6_row.get("fine_ranking_reversal_rate", 0.0)) > 0.06
        and decision.get("measured_runtime_communication_telemetry_present") is False
        and str(next_patch.get("name", "")).startswith("Patch133")
    )
    communication_ok = (
        communication.get("has_measured_packet_or_neighbor_telemetry") is False
        and communication.get("runtime_proxy_abs_pearson_official") is not None
        and communication.get("static_communication_load_abs_pearson_official") is not None
    )
    return {
        "ok": bool(main_ok and metrics_ok and decision_ok and communication_ok),
        "main_path": str(main_path),
        "model_path": str(model_path),
        "decision_path": str(decision_path),
        "decision_md_path": str(decision_md_path),
        "main_ok": main_ok,
        "metrics_ok": metrics_ok,
        "decision_ok": decision_ok,
        "communication_ok": communication_ok,
        "variant_count": len(variant_paths),
        "decision_variant_count": decision.get("variant_count"),
        "validation_official_mae": metrics.get("validation_official_mae"),
        "all_official_spearman": metrics.get("all_official_spearman"),
        "coarse_gene_to_realized_validation_accuracy": metrics.get(
            "coarse_gene_to_realized_validation_accuracy"
        ),
        "coarse_landing_ratio_vs_old": metrics.get("coarse_landing_ratio_vs_old"),
        "fine_ranking_reversal_rate": fine_reversal.get("ranking_reversal_rate"),
        "fine_entropy_norm": fine_archive.get("entropy_norm"),
        "representation_regret_proxy": metrics.get("representation_regret_proxy"),
        "passes_any_shadow_gate": decision.get("passes_any_shadow_gate"),
        "status": decision.get("status"),
        "best_calibration_variant": decision.get("best_calibration_variant"),
        "best_coarse_landing_variant": decision.get("best_coarse_landing_variant"),
        "best_representation_proxy_variant": decision.get("best_representation_proxy_variant"),
        "best_pvoi_shadow_variant": decision.get("best_pvoi_shadow_variant"),
        "measured_runtime_communication_telemetry_present": decision.get(
            "measured_runtime_communication_telemetry_present"
        ),
        "next_patch": next_patch,
    }


def _patch133_runtime_communication_telemetry(root: Path) -> dict[str, Any]:
    report_path = root / "paper_notes/patch133_runtime_communication_telemetry/runtime_communication_telemetry.json"
    report_md_path = root / "paper_notes/patch133_runtime_communication_telemetry/runtime_communication_telemetry.md"
    eval_path = root / "results/patch133_runtime_communication_telemetry_smoke/evaluations.jsonl"
    dataset_path = root / "paper_notes/patch133_runtime_communication_telemetry_dataset/dataset_summary.json"
    dataset_rows_path = root / "paper_notes/patch133_runtime_communication_telemetry_dataset/learned_descriptor_dataset.jsonl"
    required_paths = [report_path, report_md_path, eval_path, dataset_path, dataset_rows_path]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    report = read_json(report_path)
    dataset = read_json(dataset_path)
    sensitivity = report.get("sensitivity_checks") or {}
    sensitivity_ok = bool(sensitivity) and all(bool(row.get("passes")) for row in sensitivity.values())
    detected_fields = report.get("detected_measured_fields") or []
    report_ok = (
        report.get("schema") == "md_qd_swarm_patch133_runtime_communication_telemetry_v1"
        and bool(report.get("ok"))
        and int(report.get("record_count", 0)) >= 12
        and bool(report.get("required_fields_present"))
        and bool(report.get("measured_marker_present"))
        and bool(report.get("patch132_style_detection_ok"))
        and len(detected_fields) >= 5
        and sensitivity_ok
    )
    dataset_ok = (
        dataset.get("schema") == "md_qd_swarm_learned_descriptor_dataset_summary_v1"
        and int(dataset.get("record_count", 0)) >= 12
        and float(dataset.get("trajectory_coverage_rate", 0.0)) == 1.0
        and bool((dataset.get("decision_gate") or {}).get("final_trajectory_encoder_ready"))
    )
    behavior_fields: set[str] = set()
    row_count = 0
    for line in dataset_rows_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row_count += 1
        payload = json.loads(line)
        for field in (payload.get("behavior_features") or {}):
            lowered = str(field).lower()
            if any(
                pattern in lowered
                for pattern in [
                    "message_count",
                    "delivered_message",
                    "dropped_message",
                    "runtime_neighbor",
                    "neighbor_count_runtime",
                ]
            ):
                behavior_fields.add(str(field))
    behavior_feature_detection_ok = len(behavior_fields) >= 5
    return {
        "ok": bool(report_ok and dataset_ok and behavior_feature_detection_ok),
        "report_path": str(report_path),
        "report_md_path": str(report_md_path),
        "evaluation_record_path": str(eval_path),
        "dataset_path": str(dataset_path),
        "dataset_rows_path": str(dataset_rows_path),
        "report_ok": report_ok,
        "dataset_ok": dataset_ok,
        "behavior_feature_detection_ok": behavior_feature_detection_ok,
        "schema": report.get("schema"),
        "record_count": report.get("record_count"),
        "dataset_record_count": dataset.get("record_count"),
        "dataset_row_count": row_count,
        "trajectory_coverage_rate": dataset.get("trajectory_coverage_rate"),
        "required_fields_present": report.get("required_fields_present"),
        "measured_marker_present": report.get("measured_marker_present"),
        "patch132_style_detection_ok": report.get("patch132_style_detection_ok"),
        "detected_measured_fields": detected_fields,
        "behavior_feature_detected_fields": sorted(behavior_fields)[:20],
        "sensitivity_checks": sensitivity,
        "boundary": report.get("boundary"),
    }


def _patch134_telemetry_learned_descriptor(root: Path) -> dict[str, Any]:
    report_path = root / "paper_notes/patch134_telemetry_learned_descriptor/telemetry_learned_descriptor.json"
    report_md_path = root / "paper_notes/patch134_telemetry_learned_descriptor/telemetry_learned_descriptor.md"
    model_path = root / "paper_notes/patch134_telemetry_learned_descriptor/telemetry_learned_descriptor.pt"
    dataset_path = root / "paper_notes/patch134_telemetry_collect_b72_s134_dataset/dataset_summary.json"
    dataset_rows_path = root / "paper_notes/patch134_telemetry_collect_b72_s134_dataset/learned_descriptor_dataset.jsonl"
    required_paths = [report_path, report_md_path, model_path, dataset_path, dataset_rows_path]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    report = read_json(report_path)
    dataset = read_json(dataset_path)
    metrics = report.get("metrics") or {}
    fine = report.get("fine_promotion_layer") or {}
    fine_reversal = fine.get("predicted_score_vs_official_ranking_reversal") or {}
    communication = report.get("communication_descriptor_audit") or {}
    decision = report.get("decision") or {}
    pvoi = report.get("pvoi_shadow_acquisition") or {}
    dataset_ok = (
        dataset.get("schema") == "md_qd_swarm_learned_descriptor_dataset_summary_v1"
        and int(dataset.get("record_count", 0)) == 144
        and float(dataset.get("trajectory_coverage_rate", 0.0)) == 1.0
        and bool((dataset.get("decision_gate") or {}).get("final_trajectory_encoder_ready"))
    )
    training_ok = (
        report.get("schema") == "md_qd_swarm_patch134_telemetry_learned_descriptor_v1"
        and report.get("device") == "cuda"
        and bool(report.get("cuda_available"))
        and int(report.get("record_count", 0)) == 144
        and float(report.get("trajectory_coverage", 0.0)) == 1.0
        and int(report.get("behavior_feature_count", 0)) >= 150
        and int(report.get("gene_feature_count", 0)) >= 20
        and float(metrics.get("validation_official_mae", 999.0)) < 0.05
        and float(metrics.get("all_official_spearman", 0.0)) > 0.95
        and float(metrics.get("coarse_gene_to_realized_validation_accuracy", 0.0))
        > float(metrics.get("old_gene_to_cell_validation_accuracy", 0.0))
    )
    guard_failure_ok = (
        decision.get("replace_online_archive_now") is False
        and decision.get("passes_shadow_gate") is False
        and "needs_landing" in str(decision.get("status", ""))
        and float(metrics.get("fine_gene_to_realized_validation_accuracy", 1.0)) == 0.0
        and float(fine_reversal.get("ranking_reversal_rate", 0.0)) > 0.06
        and float(metrics.get("representation_regret_proxy", 0.0))
        > float(metrics.get("old_representation_proxy", 999.0))
    )
    telemetry_ok = (
        communication.get("has_measured_packet_or_neighbor_telemetry") is True
        and int(communication.get("measured_field_count", 0)) >= 5
        and float(communication.get("measured_runtime_telemetry_rate", 0.0)) >= 0.95
    )
    shadow_ok = float(pvoi.get("pvoi_gain_vs_random", 0.0)) > 0.0
    return {
        "ok": bool(dataset_ok and training_ok and guard_failure_ok and telemetry_ok and shadow_ok),
        "report_path": str(report_path),
        "report_md_path": str(report_md_path),
        "model_path": str(model_path),
        "dataset_path": str(dataset_path),
        "dataset_rows_path": str(dataset_rows_path),
        "dataset_ok": dataset_ok,
        "training_ok": training_ok,
        "guard_failure_ok": guard_failure_ok,
        "telemetry_ok": telemetry_ok,
        "shadow_ok": shadow_ok,
        "schema": report.get("schema"),
        "record_count": report.get("record_count"),
        "validation_official_mae": metrics.get("validation_official_mae"),
        "all_official_spearman": metrics.get("all_official_spearman"),
        "old_gene_to_cell_validation_accuracy": metrics.get("old_gene_to_cell_validation_accuracy"),
        "coarse_gene_to_realized_validation_accuracy": metrics.get(
            "coarse_gene_to_realized_validation_accuracy"
        ),
        "fine_gene_to_realized_validation_accuracy": metrics.get(
            "fine_gene_to_realized_validation_accuracy"
        ),
        "fine_ranking_reversal_rate": fine_reversal.get("ranking_reversal_rate"),
        "pvoi_gain_vs_random": pvoi.get("pvoi_gain_vs_random"),
        "replace_online_archive_now": decision.get("replace_online_archive_now"),
        "passes_shadow_gate": decision.get("passes_shadow_gate"),
        "adopt_phase": decision.get("adopt_phase"),
    }


def _patch135_guarded_learned_descriptor_shadow(root: Path) -> dict[str, Any]:
    report_path = root / (
        "paper_notes/patch135_guarded_learned_descriptor_shadow_b36/"
        "patch135_guarded_learned_descriptor_shadow.json"
    )
    report_md_path = root / (
        "paper_notes/patch135_guarded_learned_descriptor_shadow_b36/"
        "patch135_guarded_learned_descriptor_shadow.md"
    )
    aggregate_csv_path = root / "paper_notes/patch135_guarded_learned_descriptor_shadow_b36/patch135_shadow_aggregate.csv"
    rows_csv_path = root / "paper_notes/patch135_guarded_learned_descriptor_shadow_b36/patch135_shadow_rows.csv"
    required_paths = [report_path, report_md_path, aggregate_csv_path, rows_csv_path]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    report = read_json(report_path)
    aggregate = {str(row.get("policy")): row for row in report.get("aggregate", [])}
    decision = report.get("decision") or {}
    guarded = aggregate.get("shadow_patch134_guarded") or {}
    shadow_random = aggregate.get("shadow_random") or {}
    actual_random = aggregate.get("actual_random") or {}
    official_prior = aggregate.get("shadow_official_prior") or {}
    no_coarse = aggregate.get("shadow_patch134_no_coarse") or {}
    no_quality = aggregate.get("shadow_patch134_no_quality_guard") or {}
    no_archive_gain = aggregate.get("shadow_patch134_no_archive_gain") or {}

    guarded_regret = float(guarded.get("regret_qd_observable_mean", 999.0))
    shadow_random_regret = float(shadow_random.get("regret_qd_observable_mean", -999.0))
    actual_random_regret = float(actual_random.get("regret_qd_observable_mean", -999.0))
    ablation_regrets = [
        float(row.get("regret_qd_observable_mean", -999.0))
        for row in [official_prior, no_coarse, no_quality, no_archive_gain]
        if row
    ]
    schema_ok = report.get("schema") == "md_qd_swarm_patch135_guarded_learned_descriptor_shadow_v1"
    data_ok = (
        int(report.get("record_count", 0)) >= 700
        and int(report.get("input_path_count", 0)) >= 40
        and int(report.get("selection_budget", 0)) == 36
        and set(report.get("seeds") or []) == {7, 11, 19, 23, 29}
    )
    guard_result_ok = (
        decision.get("passes_guard") is False
        and "shadow_random" in (decision.get("losses_or_ties_against") or [])
        and "shadow_official_prior" in (decision.get("wins_against") or [])
        and "do not replace archive or generation" in str(decision.get("recommended_next_step", ""))
    )
    negative_result_ok = (
        guarded_regret > shadow_random_regret
        and guarded_regret > actual_random_regret
        and bool(ablation_regrets)
        and all(guarded_regret < regret for regret in ablation_regrets)
        and float(guarded.get("learned_coarse_entropy_norm_mean", 0.0)) >= 0.95
    )
    return {
        "ok": bool(schema_ok and data_ok and guard_result_ok and negative_result_ok),
        "report_path": str(report_path),
        "report_md_path": str(report_md_path),
        "aggregate_csv_path": str(aggregate_csv_path),
        "rows_csv_path": str(rows_csv_path),
        "schema": report.get("schema"),
        "schema_ok": schema_ok,
        "data_ok": data_ok,
        "guard_result_ok": guard_result_ok,
        "negative_result_ok": negative_result_ok,
        "record_count": report.get("record_count"),
        "input_path_count": report.get("input_path_count"),
        "seeds": report.get("seeds"),
        "selection_budget": report.get("selection_budget"),
        "passes_guard": decision.get("passes_guard"),
        "wins_against": decision.get("wins_against"),
        "losses_or_ties_against": decision.get("losses_or_ties_against"),
        "recommended_next_step": decision.get("recommended_next_step"),
        "shadow_patch134_guarded": guarded,
        "shadow_random": shadow_random,
        "actual_random": actual_random,
    }


def _patch136_soft_archive_shadow(root: Path) -> dict[str, Any]:
    report_path = root / "paper_notes/patch136_soft_archive_shadow_b36/patch136_soft_archive_shadow.json"
    report_md_path = root / "paper_notes/patch136_soft_archive_shadow_b36/patch136_soft_archive_shadow.md"
    aggregate_csv_path = root / "paper_notes/patch136_soft_archive_shadow_b36/patch136_shadow_aggregate.csv"
    rows_csv_path = root / "paper_notes/patch136_soft_archive_shadow_b36/patch136_shadow_rows.csv"
    required_paths = [report_path, report_md_path, aggregate_csv_path, rows_csv_path]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    report = read_json(report_path)
    aggregate = {str(row.get("policy")): row for row in report.get("aggregate", [])}
    decision = report.get("decision") or {}
    realized = aggregate.get("shadow_patch136_realized_soft_coverage_only") or {}
    predicted = aggregate.get("shadow_patch136_predicted_soft_coverage_only") or {}
    shadow_random = aggregate.get("shadow_random") or {}
    actual_random = aggregate.get("actual_random") or {}
    patch135 = aggregate.get("shadow_patch134_guarded") or {}

    realized_regret = float(realized.get("regret_qd_observable_mean", 999.0))
    predicted_regret = float(predicted.get("regret_qd_observable_mean", -999.0))
    shadow_random_regret = float(shadow_random.get("regret_qd_observable_mean", -999.0))
    actual_random_regret = float(actual_random.get("regret_qd_observable_mean", -999.0))
    patch135_regret = float(patch135.get("regret_qd_observable_mean", -999.0))
    predicted_entropy = float(predicted.get("descriptor_entropy_norm_mean", 0.0))
    random_entropy = float(shadow_random.get("descriptor_entropy_norm_mean", 0.0))

    schema_ok = report.get("schema") == "md_qd_swarm_patch136_soft_archive_shadow_v1"
    data_ok = (
        int(report.get("record_count", 0)) >= 700
        and int(report.get("input_path_count", 0)) >= 20
        and int(report.get("selection_budget", 0)) == 36
        and set(report.get("seeds") or []) == {7, 11, 19, 23, 29}
    )
    diagnostic_ok = (
        realized_regret < shadow_random_regret
        and realized_regret < actual_random_regret
        and predicted_regret > shadow_random_regret
        and predicted_regret > patch135_regret
        and predicted_entropy < random_entropy
    )
    decision_ok = (
        decision.get("passes_guard") is False
        and decision.get("best_deployable_soft_policy") == "shadow_patch136_predicted_soft_coverage_only"
        and "repair deployable descriptor prediction" in str(decision.get("recommended_next_step", ""))
        and "shadow_random" in (decision.get("losses_or_ties_against") or [])
        and "actual_random" in (decision.get("losses_or_ties_against") or [])
    )
    return {
        "ok": bool(schema_ok and data_ok and diagnostic_ok and decision_ok),
        "report_path": str(report_path),
        "report_md_path": str(report_md_path),
        "aggregate_csv_path": str(aggregate_csv_path),
        "rows_csv_path": str(rows_csv_path),
        "schema": report.get("schema"),
        "schema_ok": schema_ok,
        "data_ok": data_ok,
        "diagnostic_ok": diagnostic_ok,
        "decision_ok": decision_ok,
        "record_count": report.get("record_count"),
        "input_path_count": report.get("input_path_count"),
        "seeds": report.get("seeds"),
        "selection_budget": report.get("selection_budget"),
        "passes_guard": decision.get("passes_guard"),
        "best_deployable_soft_policy": decision.get("best_deployable_soft_policy"),
        "realized_soft_regret_qd_observable_mean": realized_regret,
        "predicted_soft_regret_qd_observable_mean": predicted_regret,
        "shadow_random_regret_qd_observable_mean": shadow_random_regret,
        "actual_random_regret_qd_observable_mean": actual_random_regret,
        "patch135_guarded_regret_qd_observable_mean": patch135_regret,
        "predicted_soft_descriptor_entropy_norm_mean": predicted_entropy,
        "shadow_random_descriptor_entropy_norm_mean": random_entropy,
        "recommended_next_step": decision.get("recommended_next_step"),
    }


def _patch137_descriptor_prediction_repair_shadow(root: Path) -> dict[str, Any]:
    report_path = (
        root
        / "paper_notes/patch137_descriptor_prediction_repair_shadow_b36/"
        "patch137_descriptor_prediction_repair_shadow.json"
    )
    report_md_path = (
        root
        / "paper_notes/patch137_descriptor_prediction_repair_shadow_b36/"
        "patch137_descriptor_prediction_repair_shadow.md"
    )
    aggregate_csv_path = (
        root / "paper_notes/patch137_descriptor_prediction_repair_shadow_b36/patch137_shadow_aggregate.csv"
    )
    rows_csv_path = (
        root / "paper_notes/patch137_descriptor_prediction_repair_shadow_b36/patch137_shadow_rows.csv"
    )
    prediction_summary_csv_path = (
        root
        / "paper_notes/patch137_descriptor_prediction_repair_shadow_b36/"
        "patch137_prediction_summary.csv"
    )
    prediction_rows_csv_path = (
        root
        / "paper_notes/patch137_descriptor_prediction_repair_shadow_b36/"
        "patch137_prediction_rows.csv"
    )
    required_paths = [
        report_path,
        report_md_path,
        aggregate_csv_path,
        rows_csv_path,
        prediction_summary_csv_path,
        prediction_rows_csv_path,
    ]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    report = read_json(report_path)
    aggregate = {str(row.get("policy")): row for row in report.get("aggregate", [])}
    prediction = {str(row.get("model")): row for row in report.get("prediction_summary", [])}
    decision = report.get("decision") or {}

    regressor = prediction.get("extra_trees_regressor") or {}
    old_cell = prediction.get("patch134_old_cell") or {}
    best_policy_name = str(decision.get("best_policy", ""))
    best_policy = aggregate.get(best_policy_name) or {}
    shadow_random = aggregate.get("shadow_random") or {}
    actual_random = aggregate.get("actual_random") or {}
    patch135 = aggregate.get("shadow_patch134_guarded") or {}
    patch136_predicted = aggregate.get("shadow_patch136_predicted_soft_coverage_only") or {}

    regressor_l1_le_1 = float(regressor.get("neighbor_l1_le_1_accuracy_mean", 0.0))
    old_l1_le_1 = float(old_cell.get("neighbor_l1_le_1_accuracy_mean", 1.0))
    regressor_mean_l1 = float(regressor.get("mean_l1_cell_distance_mean", 999.0))
    old_mean_l1 = float(old_cell.get("mean_l1_cell_distance_mean", 0.0))
    best_regret = float(best_policy.get("regret_qd_observable_mean", 999.0))
    shadow_random_regret = float(shadow_random.get("regret_qd_observable_mean", -999.0))
    actual_random_regret = float(actual_random.get("regret_qd_observable_mean", 999.0))
    patch135_regret = float(patch135.get("regret_qd_observable_mean", -999.0))
    patch136_predicted_regret = float(
        patch136_predicted.get("regret_qd_observable_mean", -999.0)
    )
    best_entropy = float(best_policy.get("descriptor_entropy_norm_mean", 0.0))
    random_entropy = float(shadow_random.get("descriptor_entropy_norm_mean", 0.0))

    schema_ok = report.get("schema") == "md_qd_swarm_patch137_descriptor_prediction_repair_shadow_v1"
    data_ok = (
        int(report.get("record_count", 0)) >= 700
        and int(report.get("input_path_count", 0)) >= 20
        and int(report.get("selection_budget", 0)) == 36
        and set(report.get("seeds") or []) == {7, 11, 19, 23, 29}
    )
    prediction_ok = (
        decision.get("prediction_ok") is True
        and decision.get("best_prediction_model") == "extra_trees_regressor"
        and regressor_l1_le_1 >= 0.90
        and regressor_mean_l1 <= 0.60
        and old_l1_le_1 <= 0.05
        and old_mean_l1 >= 5.0
    )
    regret_boundary_ok = (
        best_policy_name == "shadow_patch137_hybrid_soft_coverage"
        and best_regret < shadow_random_regret
        and best_regret < patch135_regret
        and best_regret < patch136_predicted_regret
        and best_regret > actual_random_regret
        and best_entropy < random_entropy
    )
    decision_ok = (
        decision.get("passes_guard") is False
        and "shadow_random" in (decision.get("wins_against") or [])
        and "shadow_patch134_guarded" in (decision.get("wins_against") or [])
        and "shadow_patch136_predicted_soft_coverage_only"
        in (decision.get("wins_against") or [])
        and "actual_random" in (decision.get("losses_or_ties_against") or [])
        and "inverse proposal" in str(decision.get("recommended_next_step", ""))
    )

    return {
        "ok": bool(schema_ok and data_ok and prediction_ok and regret_boundary_ok and decision_ok),
        "report_path": str(report_path),
        "report_md_path": str(report_md_path),
        "aggregate_csv_path": str(aggregate_csv_path),
        "rows_csv_path": str(rows_csv_path),
        "prediction_summary_csv_path": str(prediction_summary_csv_path),
        "prediction_rows_csv_path": str(prediction_rows_csv_path),
        "schema": report.get("schema"),
        "schema_ok": schema_ok,
        "data_ok": data_ok,
        "prediction_ok": prediction_ok,
        "regret_boundary_ok": regret_boundary_ok,
        "decision_ok": decision_ok,
        "record_count": report.get("record_count"),
        "input_path_count": report.get("input_path_count"),
        "seeds": report.get("seeds"),
        "selection_budget": report.get("selection_budget"),
        "passes_guard": decision.get("passes_guard"),
        "best_policy": best_policy_name,
        "best_regret_qd_observable_mean": best_regret,
        "shadow_random_regret_qd_observable_mean": shadow_random_regret,
        "actual_random_regret_qd_observable_mean": actual_random_regret,
        "patch135_guarded_regret_qd_observable_mean": patch135_regret,
        "patch136_predicted_soft_regret_qd_observable_mean": patch136_predicted_regret,
        "best_descriptor_entropy_norm_mean": best_entropy,
        "shadow_random_descriptor_entropy_norm_mean": random_entropy,
        "regressor_neighbor_l1_le_1_accuracy_mean": regressor_l1_le_1,
        "regressor_mean_l1_cell_distance_mean": regressor_mean_l1,
        "old_cell_neighbor_l1_le_1_accuracy_mean": old_l1_le_1,
        "old_cell_mean_l1_cell_distance_mean": old_mean_l1,
        "wins_against": decision.get("wins_against"),
        "losses_or_ties_against": decision.get("losses_or_ties_against"),
        "recommended_next_step": decision.get("recommended_next_step"),
    }


def _patch138_inverse_proposal_support_shadow(root: Path) -> dict[str, Any]:
    report_path = (
        root
        / "paper_notes/patch138_inverse_proposal_support_shadow_b36/"
        "patch138_inverse_proposal_support_shadow.json"
    )
    report_md_path = (
        root
        / "paper_notes/patch138_inverse_proposal_support_shadow_b36/"
        "patch138_inverse_proposal_support_shadow.md"
    )
    aggregate_csv_path = (
        root / "paper_notes/patch138_inverse_proposal_support_shadow_b36/patch138_shadow_aggregate.csv"
    )
    rows_csv_path = (
        root / "paper_notes/patch138_inverse_proposal_support_shadow_b36/patch138_shadow_rows.csv"
    )
    prediction_summary_csv_path = (
        root
        / "paper_notes/patch138_inverse_proposal_support_shadow_b36/"
        "patch138_prediction_summary.csv"
    )
    support_summary_csv_path = (
        root
        / "paper_notes/patch138_inverse_proposal_support_shadow_b36/"
        "patch138_support_summary.csv"
    )
    required_paths = [
        report_path,
        report_md_path,
        aggregate_csv_path,
        rows_csv_path,
        prediction_summary_csv_path,
        support_summary_csv_path,
    ]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    report = read_json(report_path)
    aggregate = {str(row.get("policy")): row for row in report.get("aggregate", [])}
    decision = report.get("decision") or {}
    support = report.get("support_summary") or {}
    best_name = str(decision.get("best_deployable_policy", ""))
    best = aggregate.get(best_name) or {}
    shadow_random = aggregate.get("shadow_random") or {}
    actual_random = aggregate.get("actual_random") or {}
    patch137 = aggregate.get("shadow_patch137_hybrid_soft_coverage") or {}
    oracle = aggregate.get("shadow_patch138_realized_inverse_support_oracle") or {}

    best_regret = float(best.get("regret_qd_observable_mean", 999.0))
    shadow_random_regret = float(shadow_random.get("regret_qd_observable_mean", -999.0))
    actual_random_regret = float(actual_random.get("regret_qd_observable_mean", 999.0))
    patch137_regret = float(patch137.get("regret_qd_observable_mean", -999.0))
    oracle_regret = float(oracle.get("regret_qd_observable_mean", 999.0))
    best_entropy = float(best.get("descriptor_entropy_norm_mean", 0.0))
    shadow_random_entropy = float(shadow_random.get("descriptor_entropy_norm_mean", 0.0))

    schema_ok = report.get("schema") == "md_qd_swarm_patch138_inverse_proposal_support_shadow_v1"
    data_ok = (
        int(report.get("record_count", 0)) >= 700
        and int(report.get("input_path_count", 0)) >= 20
        and int(report.get("selection_budget", 0)) == 36
        and set(report.get("seeds") or []) == {7, 11, 19, 23, 29}
    )
    support_ok = (
        float(support.get("ideal_radius2_support_rate_mean", 0.0)) >= 0.99
        and float(support.get("candidate_realized_support_rate_mean", 0.0)) >= 0.99
        and float(support.get("candidate_predicted_support_rate_mean", 0.0)) >= 0.99
    )
    oracle_ok = oracle_regret < actual_random_regret and oracle_regret < 0.001
    deployable_boundary_ok = (
        best_name == "shadow_patch138_prototype_coverage_ranker"
        and best_regret < shadow_random_regret
        and best_regret < patch137_regret
        and best_regret > actual_random_regret
        and best_entropy >= shadow_random_entropy
    )
    decision_ok = (
        decision.get("passes_guard") is False
        and decision.get("support_ok") is True
        and decision.get("oracle_promising") is True
        and "actual_random" in (decision.get("losses_or_ties_against") or [])
        and "actual proposal generation" in str(decision.get("recommended_next_step", ""))
    )

    return {
        "ok": bool(schema_ok and data_ok and support_ok and oracle_ok and deployable_boundary_ok and decision_ok),
        "report_path": str(report_path),
        "report_md_path": str(report_md_path),
        "aggregate_csv_path": str(aggregate_csv_path),
        "rows_csv_path": str(rows_csv_path),
        "prediction_summary_csv_path": str(prediction_summary_csv_path),
        "support_summary_csv_path": str(support_summary_csv_path),
        "schema": report.get("schema"),
        "schema_ok": schema_ok,
        "data_ok": data_ok,
        "support_ok": support_ok,
        "oracle_ok": oracle_ok,
        "deployable_boundary_ok": deployable_boundary_ok,
        "decision_ok": decision_ok,
        "record_count": report.get("record_count"),
        "input_path_count": report.get("input_path_count"),
        "seeds": report.get("seeds"),
        "selection_budget": report.get("selection_budget"),
        "passes_guard": decision.get("passes_guard"),
        "best_deployable_policy": best_name,
        "best_deployable_regret_qd_observable_mean": best_regret,
        "shadow_random_regret_qd_observable_mean": shadow_random_regret,
        "actual_random_regret_qd_observable_mean": actual_random_regret,
        "patch137_hybrid_regret_qd_observable_mean": patch137_regret,
        "oracle_regret_qd_observable_mean": oracle_regret,
        "best_deployable_descriptor_entropy_norm_mean": best_entropy,
        "shadow_random_descriptor_entropy_norm_mean": shadow_random_entropy,
        "ideal_radius2_support_rate_mean": support.get("ideal_radius2_support_rate_mean"),
        "candidate_predicted_support_rate_mean": support.get("candidate_predicted_support_rate_mean"),
        "recommended_next_step": decision.get("recommended_next_step"),
    }


def _patch139_inverse_landing_official_b36(root: Path) -> dict[str, Any]:
    summary_path = root / "paper_notes/patch139_inverse_landing_official_b36/patch42_summary.json"
    summary_md_path = root / "paper_notes/patch139_inverse_landing_official_b36/patch42_summary.md"
    vs_random_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch139_inverse_landing_vs_random_b36/"
        "high_fidelity_archive_regret.json"
    )
    vs_random_md_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch139_inverse_landing_vs_random_b36/"
        "high_fidelity_archive_regret.md"
    )
    core_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch139_inverse_landing_core_b36/"
        "high_fidelity_archive_regret.json"
    )
    core_md_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch139_inverse_landing_core_b36/"
        "high_fidelity_archive_regret.md"
    )
    required_paths = [
        summary_path,
        summary_md_path,
        vs_random_path,
        vs_random_md_path,
        core_path,
        core_md_path,
    ]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    summary = read_json(summary_path)
    vs_random = read_json(vs_random_path)
    core = read_json(core_path)

    def aggregate_row(payload: dict[str, Any], algorithm: str) -> dict[str, Any]:
        for key in ("aggregate", "summary"):
            for row in payload.get(key, []):
                if str(row.get("algorithm")) == algorithm:
                    return row
        return {}

    algorithm = "mdqd_age2_adaptive_portfolio_patch139_inverse_landing"
    patch120_algorithm = "mdqd_age2_adaptive_portfolio_active_pvoi_response"
    patch139_summary = aggregate_row(summary, algorithm)
    patch139_vs_random = aggregate_row(vs_random, algorithm)
    random_vs_random = aggregate_row(vs_random, "random")
    patch139_core = aggregate_row(core, algorithm)
    patch120_core = aggregate_row(core, patch120_algorithm)
    random_core = aggregate_row(core, "random")

    schema_ok = summary.get("schema") == "md_qd_swarm_official_outer_matrix_v1"
    matrix_ok = (
        summary.get("budget") == 36
        and set(summary.get("seeds") or []) == {7, 11, 19, 23, 29}
        and not summary.get("failed_jobs")
        and int(patch139_summary.get("run_count", 0)) == 5
        and float(patch139_summary.get("official_driver_fraction_mean", 0.0)) == 1.0
    )
    vs_random_ok = (
        float(patch139_vs_random.get("regret_qd_observable_mean", 999.0))
        < float(random_vs_random.get("regret_qd_observable_mean", 999.0))
        and float(patch139_vs_random.get("coverage_regret_mean", 999.0))
        < float(random_vs_random.get("coverage_regret_mean", 999.0))
    )
    core_boundary_ok = (
        float(patch139_core.get("regret_qd_observable_mean", 999.0))
        < float(random_core.get("regret_qd_observable_mean", 999.0))
        and float(patch139_core.get("regret_qd_observable_mean", 0.0))
        > float(patch120_core.get("regret_qd_observable_mean", 999.0))
        and float(patch139_core.get("coverage_regret_mean", 999.0))
        < float(patch120_core.get("coverage_regret_mean", 999.0))
        and float(patch139_core.get("cell_quality_regret_mean", 0.0))
        > float(patch120_core.get("cell_quality_regret_mean", 999.0))
    )

    return {
        "ok": bool(schema_ok and matrix_ok and vs_random_ok and core_boundary_ok),
        "summary_path": str(summary_path),
        "summary_md_path": str(summary_md_path),
        "vs_random_regret_path": str(vs_random_path),
        "vs_random_regret_md_path": str(vs_random_md_path),
        "core_regret_path": str(core_path),
        "core_regret_md_path": str(core_md_path),
        "schema": summary.get("schema"),
        "schema_ok": schema_ok,
        "matrix_ok": matrix_ok,
        "vs_random_ok": vs_random_ok,
        "core_boundary_ok": core_boundary_ok,
        "run_count": patch139_summary.get("run_count"),
        "seeds": summary.get("seeds"),
        "archive_cells_mean": patch139_summary.get("archive_cells_mean"),
        "qd_score_mean": patch139_summary.get("qd_score_mean"),
        "best_official_likelihood_mean": patch139_summary.get("best_official_likelihood_mean"),
        "quality_selected_official_likelihood_mean": patch139_summary.get(
            "quality_selected_official_likelihood_mean"
        ),
        "patch139_vs_random_regret_qd_observable_mean": patch139_vs_random.get(
            "regret_qd_observable_mean"
        ),
        "random_vs_random_regret_qd_observable_mean": random_vs_random.get(
            "regret_qd_observable_mean"
        ),
        "patch139_vs_random_coverage_regret_mean": patch139_vs_random.get("coverage_regret_mean"),
        "random_vs_random_coverage_regret_mean": random_vs_random.get("coverage_regret_mean"),
        "patch139_core_regret_qd_observable_mean": patch139_core.get(
            "regret_qd_observable_mean"
        ),
        "patch120_core_regret_qd_observable_mean": patch120_core.get(
            "regret_qd_observable_mean"
        ),
        "random_core_regret_qd_observable_mean": random_core.get("regret_qd_observable_mean"),
        "patch139_core_coverage_regret_mean": patch139_core.get("coverage_regret_mean"),
        "patch120_core_coverage_regret_mean": patch120_core.get("coverage_regret_mean"),
        "patch139_core_cell_quality_regret_mean": patch139_core.get("cell_quality_regret_mean"),
        "patch120_core_cell_quality_regret_mean": patch120_core.get("cell_quality_regret_mean"),
        "decision": (
            "keep as coverage-repair evidence; next patch must combine inverse landing coverage "
            "with Patch120-style cell-quality preservation"
        ),
    }


def _patch140_quality_split_official_b36(root: Path) -> dict[str, Any]:
    summary_path = root / "paper_notes/patch140_quality_split_official_b36/patch42_summary.json"
    summary_md_path = root / "paper_notes/patch140_quality_split_official_b36/patch42_summary.md"
    vs_random_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch140_quality_split_vs_random_b36/"
        "high_fidelity_archive_regret.json"
    )
    vs_random_md_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch140_quality_split_vs_random_b36/"
        "high_fidelity_archive_regret.md"
    )
    core_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch140_quality_split_core_b36/"
        "high_fidelity_archive_regret.json"
    )
    core_md_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch140_quality_split_core_b36/"
        "high_fidelity_archive_regret.md"
    )
    required_paths = [
        summary_path,
        summary_md_path,
        vs_random_path,
        vs_random_md_path,
        core_path,
        core_md_path,
    ]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    summary = read_json(summary_path)
    vs_random = read_json(vs_random_path)
    core = read_json(core_path)

    def aggregate_row(payload: dict[str, Any], algorithm: str) -> dict[str, Any]:
        for key in ("aggregate", "summary"):
            for row in payload.get(key, []):
                if str(row.get("algorithm")) == algorithm:
                    return row
        return {}

    algorithm = "mdqd_age2_adaptive_portfolio_patch140_quality_split"
    patch139_algorithm = "mdqd_age2_adaptive_portfolio_patch139_inverse_landing"
    patch120_algorithm = "mdqd_age2_adaptive_portfolio_active_pvoi_response"
    patch140_summary = aggregate_row(summary, algorithm)
    patch140_vs_random = aggregate_row(vs_random, algorithm)
    random_vs_random = aggregate_row(vs_random, "random")
    patch140_core = aggregate_row(core, algorithm)
    patch139_core = aggregate_row(core, patch139_algorithm)
    patch120_core = aggregate_row(core, patch120_algorithm)
    random_core = aggregate_row(core, "random")

    schema_ok = summary.get("schema") == "md_qd_swarm_official_outer_matrix_v1"
    matrix_ok = (
        summary.get("budget") == 36
        and set(summary.get("seeds") or []) == {7, 11, 19, 23, 29}
        and not summary.get("failed_jobs")
        and int(patch140_summary.get("run_count", 0)) == 5
        and float(patch140_summary.get("official_driver_fraction_mean", 0.0)) == 1.0
    )
    vs_random_negative_ok = (
        float(patch140_vs_random.get("regret_qd_observable_mean", -999.0))
        > float(random_vs_random.get("regret_qd_observable_mean", 999.0))
        and float(patch140_vs_random.get("coverage_regret_mean", -999.0))
        > float(random_vs_random.get("coverage_regret_mean", 999.0))
        and float(patch140_vs_random.get("cell_quality_regret_mean", -999.0))
        > float(random_vs_random.get("cell_quality_regret_mean", 999.0))
    )
    core_negative_ok = (
        float(patch140_core.get("regret_qd_observable_mean", -999.0))
        > float(patch120_core.get("regret_qd_observable_mean", 999.0))
        and float(patch140_core.get("regret_qd_observable_mean", -999.0))
        > float(patch139_core.get("regret_qd_observable_mean", 999.0))
        and float(patch140_core.get("regret_qd_observable_mean", -999.0))
        > float(random_core.get("regret_qd_observable_mean", 999.0))
        and float(patch140_core.get("coverage_regret_mean", -999.0))
        > float(patch120_core.get("coverage_regret_mean", 999.0))
        and float(patch140_core.get("coverage_regret_mean", -999.0))
        > float(patch139_core.get("coverage_regret_mean", 999.0))
        and float(patch140_core.get("coverage_regret_mean", -999.0))
        > float(random_core.get("coverage_regret_mean", 999.0))
    )

    return {
        "ok": bool(schema_ok and matrix_ok and vs_random_negative_ok and core_negative_ok),
        "summary_path": str(summary_path),
        "summary_md_path": str(summary_md_path),
        "vs_random_regret_path": str(vs_random_path),
        "vs_random_regret_md_path": str(vs_random_md_path),
        "core_regret_path": str(core_path),
        "core_regret_md_path": str(core_md_path),
        "schema": summary.get("schema"),
        "schema_ok": schema_ok,
        "matrix_ok": matrix_ok,
        "vs_random_negative_ok": vs_random_negative_ok,
        "core_negative_ok": core_negative_ok,
        "run_count": patch140_summary.get("run_count"),
        "seeds": summary.get("seeds"),
        "archive_cells_mean": patch140_summary.get("archive_cells_mean"),
        "qd_score_mean": patch140_summary.get("qd_score_mean"),
        "best_official_likelihood_mean": patch140_summary.get("best_official_likelihood_mean"),
        "quality_selected_official_likelihood_mean": patch140_summary.get(
            "quality_selected_official_likelihood_mean"
        ),
        "patch140_vs_random_regret_qd_observable_mean": patch140_vs_random.get(
            "regret_qd_observable_mean"
        ),
        "random_vs_random_regret_qd_observable_mean": random_vs_random.get(
            "regret_qd_observable_mean"
        ),
        "patch140_vs_random_coverage_regret_mean": patch140_vs_random.get(
            "coverage_regret_mean"
        ),
        "random_vs_random_coverage_regret_mean": random_vs_random.get("coverage_regret_mean"),
        "patch140_vs_random_cell_quality_regret_mean": patch140_vs_random.get(
            "cell_quality_regret_mean"
        ),
        "random_vs_random_cell_quality_regret_mean": random_vs_random.get(
            "cell_quality_regret_mean"
        ),
        "patch140_core_regret_qd_observable_mean": patch140_core.get(
            "regret_qd_observable_mean"
        ),
        "patch139_core_regret_qd_observable_mean": patch139_core.get(
            "regret_qd_observable_mean"
        ),
        "patch120_core_regret_qd_observable_mean": patch120_core.get(
            "regret_qd_observable_mean"
        ),
        "random_core_regret_qd_observable_mean": random_core.get("regret_qd_observable_mean"),
        "patch140_core_coverage_regret_mean": patch140_core.get("coverage_regret_mean"),
        "patch139_core_coverage_regret_mean": patch139_core.get("coverage_regret_mean"),
        "patch120_core_coverage_regret_mean": patch120_core.get("coverage_regret_mean"),
        "random_core_coverage_regret_mean": random_core.get("coverage_regret_mean"),
        "patch140_core_cell_quality_regret_mean": patch140_core.get("cell_quality_regret_mean"),
        "patch139_core_cell_quality_regret_mean": patch139_core.get("cell_quality_regret_mean"),
        "patch120_core_cell_quality_regret_mean": patch120_core.get("cell_quality_regret_mean"),
        "random_core_cell_quality_regret_mean": random_core.get("cell_quality_regret_mean"),
        "decision": (
            "reject simple coverage/quality branch splitting; future proposal mechanisms need "
            "descriptor-local quality vetoes or better learned proposal models rather than scalar "
            "gate tuning"
        ),
    }


def _patch141_quality_veto_official_b36(root: Path) -> dict[str, Any]:
    summary_path = root / "paper_notes/patch141_quality_veto_official_b36/patch42_summary.json"
    summary_md_path = root / "paper_notes/patch141_quality_veto_official_b36/patch42_summary.md"
    core_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch141_quality_veto_core_b36/"
        "high_fidelity_archive_regret.json"
    )
    core_md_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch141_quality_veto_core_b36/"
        "high_fidelity_archive_regret.md"
    )
    required_paths = [summary_path, summary_md_path, core_path, core_md_path]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    summary = read_json(summary_path)
    core = read_json(core_path)

    def aggregate_row(payload: dict[str, Any], algorithm: str) -> dict[str, Any]:
        for key in ("aggregate", "summary"):
            for row in payload.get(key, []):
                if str(row.get("algorithm")) == algorithm:
                    return row
        return {}

    algorithm = "mdqd_age2_adaptive_portfolio_patch141_quality_veto"
    patch140_algorithm = "mdqd_age2_adaptive_portfolio_patch140_quality_split"
    patch139_algorithm = "mdqd_age2_adaptive_portfolio_patch139_inverse_landing"
    patch120_algorithm = "mdqd_age2_adaptive_portfolio_active_pvoi_response"
    patch141_summary = aggregate_row(summary, algorithm)
    patch141_core = aggregate_row(core, algorithm)
    patch140_core = aggregate_row(core, patch140_algorithm)
    patch139_core = aggregate_row(core, patch139_algorithm)
    patch120_core = aggregate_row(core, patch120_algorithm)
    random_core = aggregate_row(core, "random")

    schema_ok = summary.get("schema") == "md_qd_swarm_official_outer_matrix_v1"
    matrix_ok = (
        summary.get("budget") == 36
        and set(summary.get("seeds") or []) == {7, 11, 19}
        and not summary.get("failed_jobs")
        and int(patch141_summary.get("run_count", 0)) == 3
        and float(patch141_summary.get("official_driver_fraction_mean", 0.0)) == 1.0
    )
    partial_repair_ok = (
        float(patch141_core.get("regret_qd_observable_mean", 999.0))
        < float(patch140_core.get("regret_qd_observable_mean", 999.0))
        and float(patch141_core.get("regret_qd_observable_mean", 999.0))
        < float(random_core.get("regret_qd_observable_mean", 999.0))
        and float(patch141_core.get("coverage_regret_mean", 999.0))
        < float(patch140_core.get("coverage_regret_mean", 999.0))
        and float(patch141_core.get("coverage_regret_mean", 999.0))
        < float(random_core.get("coverage_regret_mean", 999.0))
    )
    boundary_ok = (
        float(patch141_core.get("regret_qd_observable_mean", -999.0))
        > float(patch120_core.get("regret_qd_observable_mean", 999.0))
        and float(patch141_core.get("cell_quality_regret_mean", -999.0))
        > float(patch120_core.get("cell_quality_regret_mean", 999.0))
        and float(patch141_core.get("cell_quality_regret_mean", -999.0))
        > float(random_core.get("cell_quality_regret_mean", 999.0))
    )

    return {
        "ok": bool(schema_ok and matrix_ok and partial_repair_ok and boundary_ok),
        "summary_path": str(summary_path),
        "summary_md_path": str(summary_md_path),
        "core_regret_path": str(core_path),
        "core_regret_md_path": str(core_md_path),
        "schema": summary.get("schema"),
        "schema_ok": schema_ok,
        "matrix_ok": matrix_ok,
        "partial_repair_ok": partial_repair_ok,
        "boundary_ok": boundary_ok,
        "run_count": patch141_summary.get("run_count"),
        "seeds": summary.get("seeds"),
        "archive_cells_mean": patch141_summary.get("archive_cells_mean"),
        "qd_score_mean": patch141_summary.get("qd_score_mean"),
        "best_official_likelihood_mean": patch141_summary.get("best_official_likelihood_mean"),
        "quality_selected_official_likelihood_mean": patch141_summary.get(
            "quality_selected_official_likelihood_mean"
        ),
        "patch141_core_regret_qd_observable_mean": patch141_core.get(
            "regret_qd_observable_mean"
        ),
        "patch140_core_regret_qd_observable_mean": patch140_core.get(
            "regret_qd_observable_mean"
        ),
        "patch139_core_regret_qd_observable_mean": patch139_core.get(
            "regret_qd_observable_mean"
        ),
        "patch120_core_regret_qd_observable_mean": patch120_core.get(
            "regret_qd_observable_mean"
        ),
        "random_core_regret_qd_observable_mean": random_core.get("regret_qd_observable_mean"),
        "patch141_core_coverage_regret_mean": patch141_core.get("coverage_regret_mean"),
        "patch140_core_coverage_regret_mean": patch140_core.get("coverage_regret_mean"),
        "patch139_core_coverage_regret_mean": patch139_core.get("coverage_regret_mean"),
        "patch120_core_coverage_regret_mean": patch120_core.get("coverage_regret_mean"),
        "random_core_coverage_regret_mean": random_core.get("coverage_regret_mean"),
        "patch141_core_cell_quality_regret_mean": patch141_core.get("cell_quality_regret_mean"),
        "patch140_core_cell_quality_regret_mean": patch140_core.get("cell_quality_regret_mean"),
        "patch139_core_cell_quality_regret_mean": patch139_core.get("cell_quality_regret_mean"),
        "patch120_core_cell_quality_regret_mean": patch120_core.get("cell_quality_regret_mean"),
        "random_core_cell_quality_regret_mean": random_core.get("cell_quality_regret_mean"),
        "decision": (
            "keep as descriptor-local quality-veto partial repair evidence only; it improves over "
            "Patch140 and random in the shared three-seed core union, but still trails Patch120 "
            "because cell-quality regret remains high"
        ),
    }


def _patch142_elite_replay_official_b36(root: Path) -> dict[str, Any]:
    summary_path = root / "paper_notes/patch142_elite_replay_official_b36/patch42_summary.json"
    summary_md_path = root / "paper_notes/patch142_elite_replay_official_b36/patch42_summary.md"
    core_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch142_elite_replay_core_b36/"
        "high_fidelity_archive_regret.json"
    )
    core_md_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch142_elite_replay_core_b36/"
        "high_fidelity_archive_regret.md"
    )
    required_paths = [summary_path, summary_md_path, core_path, core_md_path]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    summary = read_json(summary_path)
    core = read_json(core_path)

    def aggregate_row(payload: dict[str, Any], algorithm: str) -> dict[str, Any]:
        for key in ("aggregate", "summary"):
            for row in payload.get(key, []):
                if str(row.get("algorithm")) == algorithm:
                    return row
        return {}

    algorithm = "mdqd_age2_adaptive_portfolio_patch142_elite_replay"
    patch141_algorithm = "mdqd_age2_adaptive_portfolio_patch141_quality_veto"
    patch139_algorithm = "mdqd_age2_adaptive_portfolio_patch139_inverse_landing"
    patch120_algorithm = "mdqd_age2_adaptive_portfolio_active_pvoi_response"
    patch142_summary = aggregate_row(summary, algorithm)
    patch142_core = aggregate_row(core, algorithm)
    patch141_core = aggregate_row(core, patch141_algorithm)
    patch139_core = aggregate_row(core, patch139_algorithm)
    patch120_core = aggregate_row(core, patch120_algorithm)
    random_core = aggregate_row(core, "random")

    schema_ok = summary.get("schema") == "md_qd_swarm_official_outer_matrix_v1"
    matrix_ok = (
        summary.get("budget") == 36
        and set(summary.get("seeds") or []) == {7, 11, 19}
        and not summary.get("failed_jobs")
        and int(patch142_summary.get("run_count", 0)) == 3
        and float(patch142_summary.get("official_driver_fraction_mean", 0.0)) == 1.0
    )
    negative_result_captured = (
        float(patch142_core.get("regret_qd_observable_mean", -999.0))
        > float(patch141_core.get("regret_qd_observable_mean", 999.0))
        and float(patch142_core.get("regret_qd_observable_mean", -999.0))
        > float(patch139_core.get("regret_qd_observable_mean", 999.0))
        and float(patch142_core.get("regret_qd_observable_mean", -999.0))
        > float(patch120_core.get("regret_qd_observable_mean", 999.0))
        and float(patch142_core.get("regret_qd_observable_mean", -999.0))
        > float(random_core.get("regret_qd_observable_mean", 999.0))
    )
    mechanism_failure_ok = (
        float(patch142_core.get("coverage_regret_mean", -999.0))
        > float(patch141_core.get("coverage_regret_mean", 999.0))
        and float(patch142_core.get("cell_quality_regret_mean", -999.0))
        > float(patch141_core.get("cell_quality_regret_mean", 999.0))
        and float(patch142_core.get("cell_quality_regret_mean", -999.0))
        > float(patch120_core.get("cell_quality_regret_mean", 999.0))
        and float(patch142_core.get("cell_quality_regret_mean", -999.0))
        > float(random_core.get("cell_quality_regret_mean", 999.0))
    )

    return {
        "ok": bool(schema_ok and matrix_ok and negative_result_captured and mechanism_failure_ok),
        "summary_path": str(summary_path),
        "summary_md_path": str(summary_md_path),
        "core_regret_path": str(core_path),
        "core_regret_md_path": str(core_md_path),
        "schema": summary.get("schema"),
        "schema_ok": schema_ok,
        "matrix_ok": matrix_ok,
        "negative_result_captured": negative_result_captured,
        "mechanism_failure_ok": mechanism_failure_ok,
        "run_count": patch142_summary.get("run_count"),
        "seeds": summary.get("seeds"),
        "archive_cells_mean": patch142_summary.get("archive_cells_mean"),
        "qd_score_mean": patch142_summary.get("qd_score_mean"),
        "best_official_likelihood_mean": patch142_summary.get("best_official_likelihood_mean"),
        "quality_selected_official_likelihood_mean": patch142_summary.get(
            "quality_selected_official_likelihood_mean"
        ),
        "patch142_core_regret_qd_observable_mean": patch142_core.get(
            "regret_qd_observable_mean"
        ),
        "patch141_core_regret_qd_observable_mean": patch141_core.get(
            "regret_qd_observable_mean"
        ),
        "patch139_core_regret_qd_observable_mean": patch139_core.get(
            "regret_qd_observable_mean"
        ),
        "patch120_core_regret_qd_observable_mean": patch120_core.get(
            "regret_qd_observable_mean"
        ),
        "random_core_regret_qd_observable_mean": random_core.get("regret_qd_observable_mean"),
        "patch142_core_coverage_regret_mean": patch142_core.get("coverage_regret_mean"),
        "patch141_core_coverage_regret_mean": patch141_core.get("coverage_regret_mean"),
        "patch139_core_coverage_regret_mean": patch139_core.get("coverage_regret_mean"),
        "patch120_core_coverage_regret_mean": patch120_core.get("coverage_regret_mean"),
        "random_core_coverage_regret_mean": random_core.get("coverage_regret_mean"),
        "patch142_core_cell_quality_regret_mean": patch142_core.get("cell_quality_regret_mean"),
        "patch141_core_cell_quality_regret_mean": patch141_core.get("cell_quality_regret_mean"),
        "patch139_core_cell_quality_regret_mean": patch139_core.get("cell_quality_regret_mean"),
        "patch120_core_cell_quality_regret_mean": patch120_core.get("cell_quality_regret_mean"),
        "random_core_cell_quality_regret_mean": random_core.get("cell_quality_regret_mean"),
        "decision": (
            "reject as default; elite replay conservative acquisition did not preserve per-cell "
            "high-fidelity elite quality and worsened observable Regret_QD versus Patch141, "
            "Patch139, Patch120, and random in the shared three-seed union"
        ),
    }


def _patch143_isaaclab_aerial_scene_assets(root: Path) -> dict[str, Any]:
    note_path = root / "paper_notes/MD-QD-Swarm_FINAL_PLAN_critical_review_isaaclab_scene_search_2026-06-21.md"
    audit_path = (
        root
        / "paper_notes/patch143_isaaclab_aerial_scene_search/"
        "patch143_isaaclab_aerial_scene_asset_audit.json"
    )
    audit_md_path = (
        root
        / "paper_notes/patch143_isaaclab_aerial_scene_search/"
        "patch143_isaaclab_aerial_scene_asset_audit.md"
    )
    required_paths = [note_path, audit_path, audit_md_path]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    audit = read_json(audit_path)
    names = {str(item.get("name")) for item in audit.get("local_assets", []) if item.get("exists")}
    required_names = {
        "IsaacLab direct Crazyflie task",
        "IsaacLab direct Crazyflie Gym registration",
        "IsaacLab Crazyflie asset config",
        "IsaacLab contrib multirotor docs",
        "IsaacLab contrib multirotor asset",
        "IsaacLab contrib thrust action",
        "IsaacLab manager-based drone ARL task",
        "User-provided cf2x USD",
        "Current MD-QD-Swarm cf2x bridge scripts",
    }
    decision = str(audit.get("decision", ""))
    scene_pivot_ok = (
        "IsaacLab-native Crazyflie/multirotor task family" in decision
        and "SAREnv should remain a low-diversity boundary evaluator" in decision
    )
    return {
        "ok": bool(
            audit.get("schema") == "md_qd_swarm_patch143_isaaclab_aerial_scene_asset_audit_v1"
            and int(audit.get("local_assets_present", 0)) >= 8
            and required_names.issubset(names)
            and scene_pivot_ok
        ),
        "note_path": str(note_path),
        "audit_path": str(audit_path),
        "audit_md_path": str(audit_md_path),
        "local_assets_present": audit.get("local_assets_present"),
        "required_names_missing": sorted(required_names - names),
        "external_reference_count": len(audit.get("external_references", [])),
        "scene_pivot_ok": scene_pivot_ok,
        "decision": decision,
    }


def _patch113_marvel_policy_injection(root: Path) -> dict[str, Any]:
    summary_path = root / "paper_notes/patch113_marvel_policy_injection_audit/marvel_policy_injection_summary.json"
    decision_path = root / "paper_notes/patch113_marvel_policy_injection_audit/patch113_decision.json"
    if not summary_path.exists() or not decision_path.exists():
        return {
            "ok": False,
            "summary_path": str(summary_path),
            "decision_path": str(decision_path),
            "reason": "missing",
        }
    summary = read_json(summary_path)
    decision = read_json(decision_path)
    aggregates = summary.get("aggregates") or []
    by_source_policy = {
        (str(row.get("source")), str(row.get("policy"))): row
        for row in aggregates
    }
    sources = {"MD-QD-Swarm", "random", "pymoo AGE2"}
    sources_ok = all(
        (source, "candidate_heuristic") in by_source_policy
        and (source, "official_checkpoint") in by_source_policy
        for source in sources
    )
    weaker_than_official = all(
        float(by_source_policy[(source, "candidate_heuristic")].get("mean_injected_policy_score_mean", 0.0))
        < float(by_source_policy[(source, "official_checkpoint")].get("mean_injected_policy_score_mean", 0.0))
        for source in sources
        if (source, "candidate_heuristic") in by_source_policy
        and (source, "official_checkpoint") in by_source_policy
    )
    boundary = " ".join(str(item) for item in summary.get("claim_boundary", []))
    boundary_ok = (
        "candidate policy object injection" in boundary
        and "not trained official MARVEL PolicyNet" in boundary
        and "direct local MD-QD/MAPPO checkpoint injection remains unsupported" in boundary
    )
    return {
        "ok": bool(
            summary.get("ok")
            and summary.get("schema") == "md_qd_swarm_marvel_policy_injection_summary_v1"
            and decision.get("decision") == "keep_interface_evidence_not_optimizer_default"
            and sources_ok
            and weaker_than_official
            and boundary_ok
        ),
        "summary_path": str(summary_path),
        "decision_path": str(decision_path),
        "schema": summary.get("schema"),
        "sources_ok": sources_ok,
        "weaker_than_official": weaker_than_official,
        "claim_boundary": summary.get("claim_boundary"),
    }


def _patch114_marvel_policy_distillation(root: Path) -> dict[str, Any]:
    smoke_path = (
        root
        / "results/public_benchmarks/marvel_policy_distillation_patch114_mdqd_s7_top1/marvel_policy_distillation_smoke.json"
    )
    decision_path = root / "paper_notes/patch114_marvel_policy_distillation/patch114_decision.json"
    checkpoint_path = (
        root
        / "results/public_benchmarks/marvel_policy_distillation_patch114_mdqd_s7_top1/candidate_distilled_policy_checkpoint.pth"
    )
    if not smoke_path.exists() or not decision_path.exists() or not checkpoint_path.exists():
        return {
            "ok": False,
            "smoke_path": str(smoke_path),
            "decision_path": str(decision_path),
            "checkpoint_path": str(checkpoint_path),
            "reason": "missing",
        }
    smoke = read_json(smoke_path)
    decision = read_json(decision_path)
    aggregates = smoke.get("policy_aggregates") or {}
    official = aggregates.get("official_checkpoint") or {}
    heuristic = aggregates.get("candidate_heuristic") or {}
    distilled = aggregates.get("distilled_policynet") or {}
    official_score = float(official.get("mean_policy_score", 0.0))
    heuristic_score = float(heuristic.get("mean_policy_score", 0.0))
    distilled_score = float(distilled.get("mean_policy_score", 0.0))
    score_order_ok = heuristic_score < distilled_score < official_score
    devices = smoke.get("effective_devices") or {}
    device_ok = bool(devices.get("cuda_available")) and str(devices.get("train_device")) == "cuda"
    return {
        "ok": bool(
            smoke.get("ok")
            and smoke.get("schema") == "md_qd_swarm_marvel_policy_distillation_smoke_v1"
            and decision.get("decision") == "keep_policy_checkpoint_feasibility_not_optimizer_default"
            and int((smoke.get("distillation") or {}).get("sample_count", 0)) > 0
            and score_order_ok
            and device_ok
            and checkpoint_path.stat().st_size > 0
        ),
        "smoke_path": str(smoke_path),
        "decision_path": str(decision_path),
        "checkpoint_path": str(checkpoint_path),
        "schema": smoke.get("schema"),
        "score_order_ok": score_order_ok,
        "device_ok": device_ok,
        "official_score": official_score,
        "heuristic_score": heuristic_score,
        "distilled_score": distilled_score,
        "distillation": smoke.get("distillation"),
        "effective_devices": devices,
    }


def _patch115_marvel_guarded_distillation(root: Path) -> dict[str, Any]:
    matrix_path = (
        root
        / "results/public_benchmarks/marvel_guarded_distillation_patch115_mdqd_s7_top1/marvel_guarded_distillation_matrix.json"
    )
    decision_path = root / "paper_notes/patch115_marvel_guarded_distillation/patch115_decision.json"
    checkpoint_dir = (
        root / "results/public_benchmarks/marvel_guarded_distillation_patch115_mdqd_s7_top1/checkpoints"
    )
    checkpoint_paths = sorted(checkpoint_dir.glob("*_candidate_distilled_policy.pth")) if checkpoint_dir.exists() else []
    if not matrix_path.exists() or not decision_path.exists() or not checkpoint_paths:
        return {
            "ok": False,
            "matrix_path": str(matrix_path),
            "decision_path": str(decision_path),
            "checkpoint_dir": str(checkpoint_dir),
            "reason": "missing",
        }
    matrix = read_json(matrix_path)
    decision = read_json(decision_path)
    guard = matrix.get("guard") or {}
    variants = matrix.get("variant_results") or []
    official_score = float(guard.get("official_score", 0.0))
    candidate_score = float(guard.get("candidate_heuristic_score", 0.0))
    best_score = float(guard.get("best_distilled_score", 0.0))
    guard_failed_as_expected = (
        candidate_score < best_score < official_score
        and guard.get("no_degrade_pass") is False
        and guard.get("selected_policy") == "official_checkpoint"
    )
    all_variants_below_official = all(
        float((row.get("aggregate") or {}).get("mean_policy_score", 0.0)) < official_score
        and row.get("no_degrade_pass") is False
        for row in variants
    )
    devices = matrix.get("effective_devices") or {}
    device_ok = bool(devices.get("cuda_available")) and str(devices.get("train_device")) == "cuda"
    return {
        "ok": bool(
            matrix.get("ok")
            and matrix.get("schema") == "md_qd_swarm_marvel_guarded_distillation_matrix_v1"
            and decision.get("decision") == "keep_guarded_negative_evidence_not_optimizer_default"
            and int(matrix.get("sample_count", 0)) > 0
            and len(variants) >= 6
            and guard_failed_as_expected
            and all_variants_below_official
            and device_ok
            and all(path.stat().st_size > 0 for path in checkpoint_paths)
        ),
        "matrix_path": str(matrix_path),
        "decision_path": str(decision_path),
        "checkpoint_count": len(checkpoint_paths),
        "schema": matrix.get("schema"),
        "guard_failed_as_expected": guard_failed_as_expected,
        "all_variants_below_official": all_variants_below_official,
        "device_ok": device_ok,
        "official_score": official_score,
        "candidate_heuristic_score": candidate_score,
        "best_distilled_score": best_score,
        "guard": guard,
        "effective_devices": devices,
    }


def _patch80_pvoi_gated(root: Path) -> dict[str, Any]:
    decision_path = root / "paper_notes/patch80_pvoi_gated_official_outer_b36/patch80_decision.json"
    regret_path = root / "paper_notes/high_fidelity_archive_regret_patch80_pvoi_gated_b36/high_fidelity_archive_regret.json"
    summary_path = root / "paper_notes/patch80_pvoi_gated_official_outer_b36/patch42_summary.json"
    if not decision_path.exists() or not regret_path.exists() or not summary_path.exists():
        return {
            "ok": False,
            "decision_path": str(decision_path),
            "regret_path": str(regret_path),
            "summary_path": str(summary_path),
            "reason": "missing",
        }
    decision = read_json(decision_path)
    regret = read_json(regret_path)
    summary = read_json(summary_path)
    aggregates = {str(row.get("algorithm")): row for row in regret.get("aggregate", [])}
    gated = aggregates.get("md_qd_swarm:scout_refine_pvoi_gated", {})
    random = aggregates.get("random", {})
    rejected_ok = str(decision.get("decision")) == "reject_as_default_keep_as_diagnostic"
    regret_honesty_ok = float(gated.get("regret_qd_observable_mean", 0.0)) > float(
        random.get("regret_qd_observable_mean", 0.0)
    )
    return {
        "ok": bool(rejected_ok and regret_honesty_ok and not summary.get("failed_jobs")),
        "decision_path": str(decision_path),
        "regret_path": str(regret_path),
        "summary_path": str(summary_path),
        "decision": decision.get("decision"),
        "gated_regret_qd_observable_mean": gated.get("regret_qd_observable_mean"),
        "random_regret_qd_observable_mean": random.get("regret_qd_observable_mean"),
    }


def _patch81_coverage_portfolio(root: Path) -> dict[str, Any]:
    decision_path = root / "paper_notes/patch81_coverage_portfolio_b72/patch81_decision.json"
    regret_path = root / "paper_notes/high_fidelity_archive_regret_patch81_coverage_portfolio_vs_patch50_b72/high_fidelity_archive_regret.json"
    summary_path = root / "paper_notes/patch81_coverage_portfolio_b72/patch42_summary.json"
    if not decision_path.exists() or not regret_path.exists() or not summary_path.exists():
        return {
            "ok": False,
            "decision_path": str(decision_path),
            "regret_path": str(regret_path),
            "summary_path": str(summary_path),
            "reason": "missing",
        }
    decision = read_json(decision_path)
    regret = read_json(regret_path)
    summary = read_json(summary_path)
    aggregates = {str(row.get("algorithm")): row for row in regret.get("aggregate", [])}
    patch81 = aggregates.get("mdqd_age2_coverage_portfolio", {})
    patch50 = aggregates.get("mdqd_age2_portfolio", {})
    rejected_ok = str(decision.get("decision")) == "reject_as_default_keep_as_point_quality_diagnostic"
    regret_honesty_ok = float(patch81.get("regret_qd_observable_mean", 0.0)) > float(
        patch50.get("regret_qd_observable_mean", 0.0)
    )
    summary_ok = bool(summary.get("summary")) and not summary.get("failed_jobs")
    return {
        "ok": bool(rejected_ok and regret_honesty_ok and summary_ok),
        "decision_path": str(decision_path),
        "regret_path": str(regret_path),
        "summary_path": str(summary_path),
        "decision": decision.get("decision"),
        "patch81_regret_qd_observable_mean": patch81.get("regret_qd_observable_mean"),
        "patch50_regret_qd_observable_mean": patch50.get("regret_qd_observable_mean"),
        "patch81_best_official_likelihood_mean": (decision.get("metrics") or {}).get("patch81", {}).get("best_official_likelihood_mean"),
        "patch50_best_official_likelihood_mean": (decision.get("metrics") or {}).get("patch50", {}).get("best_official_likelihood_mean"),
    }


def _patch82_portfolio_component_attribution(root: Path) -> dict[str, Any]:
    path = root / "paper_notes/patch82_portfolio_component_attribution/portfolio_component_attribution.json"
    if not path.exists():
        return {"ok": False, "path": str(path), "reason": "missing"}
    payload = read_json(path)
    aggregate = {str(row.get("algorithm")): row for row in payload.get("aggregate", [])}
    patch50 = aggregate.get("mdqd_age2_portfolio", {})
    patch81 = aggregate.get("mdqd_age2_coverage_portfolio", {})
    schema_ok = payload.get("schema") == "md_qd_swarm_portfolio_component_attribution_v1"
    both_present = bool(patch50 and patch81)
    budget_shift_ok = float(patch81.get("intensifier_budget_mean", 0.0)) < float(
        patch50.get("intensifier_budget_mean", 0.0)
    )
    unique_cell_drop_ok = float(patch81.get("intensifier_unique_cells_mean", 0.0)) < float(
        patch50.get("intensifier_unique_cells_mean", 0.0)
    )
    elite_drop_ok = float(patch81.get("intensifier_elite_cells_mean", 0.0)) < float(
        patch50.get("intensifier_elite_cells_mean", 0.0)
    )
    replacement_drop_ok = float(patch81.get("intensifier_replacement_cells_mean", 0.0)) < float(
        patch50.get("intensifier_replacement_cells_mean", 0.0)
    )
    qd_honesty_ok = float(patch81.get("merged_qd_score_mean", 0.0)) < float(
        patch50.get("merged_qd_score_mean", 0.0)
    )
    return {
        "ok": bool(
            schema_ok
            and both_present
            and budget_shift_ok
            and unique_cell_drop_ok
            and elite_drop_ok
            and replacement_drop_ok
            and qd_honesty_ok
        ),
        "path": str(path),
        "schema": payload.get("schema"),
        "run_count": len(payload.get("rows", [])),
        "patch50_intensifier_budget_mean": patch50.get("intensifier_budget_mean"),
        "patch81_intensifier_budget_mean": patch81.get("intensifier_budget_mean"),
        "patch50_intensifier_unique_cells_mean": patch50.get("intensifier_unique_cells_mean"),
        "patch81_intensifier_unique_cells_mean": patch81.get("intensifier_unique_cells_mean"),
        "patch50_intensifier_elite_cells_mean": patch50.get("intensifier_elite_cells_mean"),
        "patch81_intensifier_elite_cells_mean": patch81.get("intensifier_elite_cells_mean"),
        "patch50_intensifier_replacement_cells_mean": patch50.get("intensifier_replacement_cells_mean"),
        "patch81_intensifier_replacement_cells_mean": patch81.get("intensifier_replacement_cells_mean"),
        "patch50_merged_qd_score_mean": patch50.get("merged_qd_score_mean"),
        "patch81_merged_qd_score_mean": patch81.get("merged_qd_score_mean"),
        "limits": payload.get("limits", []),
    }


def _patch83_adaptive_portfolio(root: Path) -> dict[str, Any]:
    decision_path = root / "paper_notes/patch83_adaptive_portfolio_b72/patch83_decision.json"
    regret_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch83_adaptive_portfolio_vs_patch50_patch81_b72/high_fidelity_archive_regret.json"
    )
    summary_path = root / "paper_notes/patch83_adaptive_portfolio_b72/patch42_summary.json"
    if not decision_path.exists() or not regret_path.exists() or not summary_path.exists():
        return {
            "ok": False,
            "decision_path": str(decision_path),
            "regret_path": str(regret_path),
            "summary_path": str(summary_path),
            "reason": "missing",
        }
    decision = read_json(decision_path)
    regret = read_json(regret_path)
    summary = read_json(summary_path)
    aggregates = {str(row.get("algorithm")): row for row in regret.get("aggregate", [])}
    patch83 = aggregates.get("mdqd_age2_adaptive_portfolio", {})
    patch50 = aggregates.get("mdqd_age2_portfolio", {})
    decision_ok = str(decision.get("decision")) == "keep_as_archive_objective_default_portfolio"
    regret_ok = float(patch83.get("regret_qd_observable_mean", 999.0)) < float(
        patch50.get("regret_qd_observable_mean", 0.0)
    )
    summary_rows = {str(row.get("algorithm")): row for row in summary.get("summary", [])}
    patch83_summary = summary_rows.get("mdqd_age2_adaptive_portfolio", {})
    cells_ok = float(patch83_summary.get("archive_cells_mean", 0.0)) >= 24.0
    qd_ok = float(patch83_summary.get("qd_score_mean", 0.0)) > float(
        (decision.get("metrics") or {}).get("patch50", {}).get("qd_score_mean", 0.0)
    )
    boundary_ok = any("mean official likelihood" in str(item) for item in decision.get("claim_boundary", []))
    return {
        "ok": bool(decision_ok and regret_ok and cells_ok and qd_ok and boundary_ok),
        "decision_path": str(decision_path),
        "regret_path": str(regret_path),
        "summary_path": str(summary_path),
        "decision": decision.get("decision"),
        "patch83_regret_qd_observable_mean": patch83.get("regret_qd_observable_mean"),
        "patch50_regret_qd_observable_mean": patch50.get("regret_qd_observable_mean"),
        "patch83_archive_cells_mean": patch83_summary.get("archive_cells_mean"),
        "patch83_qd_score_mean": patch83_summary.get("qd_score_mean"),
        "observed_decisions": (decision.get("mechanism") or {}).get("observed_decisions"),
    }


def _patch84_strict_adaptive_portfolio(root: Path) -> dict[str, Any]:
    decision_path = root / "paper_notes/patch84_strict_adaptive_portfolio_b72/patch84_decision.json"
    regret_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch84_strict_adaptive_vs_patch50_patch81_patch83_b72/high_fidelity_archive_regret.json"
    )
    summary_path = root / "paper_notes/patch84_strict_adaptive_portfolio_b72/patch42_summary.json"
    if not decision_path.exists() or not regret_path.exists() or not summary_path.exists():
        return {
            "ok": False,
            "decision_path": str(decision_path),
            "regret_path": str(regret_path),
            "summary_path": str(summary_path),
            "reason": "missing",
        }
    decision = read_json(decision_path)
    regret = read_json(regret_path)
    summary = read_json(summary_path)
    aggregates = {str(row.get("algorithm")): row for row in regret.get("aggregate", [])}
    patch84 = aggregates.get("mdqd_age2_adaptive_portfolio_strict", {})
    patch83 = aggregates.get("mdqd_age2_adaptive_portfolio", {})
    summary_rows = {str(row.get("algorithm")): row for row in summary.get("summary", [])}
    patch84_summary = summary_rows.get("mdqd_age2_adaptive_portfolio_strict", {})
    observed = (decision.get("mechanism") or {}).get("observed_decisions") or {}
    decision_ok = str(decision.get("decision")) == "reject_as_default_keep_as_stop_branch_diagnostic"
    stop_branch_ok = int(observed.get("mdqd_scout_refine", 0)) > 0 and int(observed.get("pymoo_age2", 0)) > 0
    regret_guard_ok = float(patch84.get("regret_qd_observable_mean", 0.0)) > float(
        patch83.get("regret_qd_observable_mean", 999.0)
    )
    point_quality_ok = float(patch84_summary.get("best_official_likelihood_mean", 0.0)) > float(
        (decision.get("metrics") or {}).get("patch83", {}).get("best_official_likelihood_mean", 999.0)
    )
    boundary_ok = any("descriptor-region-specific" in str(item) for item in decision.get("claim_boundary", []))
    return {
        "ok": bool(decision_ok and stop_branch_ok and regret_guard_ok and point_quality_ok and boundary_ok),
        "decision_path": str(decision_path),
        "regret_path": str(regret_path),
        "summary_path": str(summary_path),
        "decision": decision.get("decision"),
        "patch84_regret_qd_observable_mean": patch84.get("regret_qd_observable_mean"),
        "patch83_regret_qd_observable_mean": patch83.get("regret_qd_observable_mean"),
        "patch84_archive_cells_mean": patch84_summary.get("archive_cells_mean"),
        "patch84_qd_score_mean": patch84_summary.get("qd_score_mean"),
        "patch84_best_official_likelihood_mean": patch84_summary.get("best_official_likelihood_mean"),
        "observed_decisions": observed,
    }


def _patch85_soft_split_adaptive_portfolio(root: Path) -> dict[str, Any]:
    decision_path = root / "paper_notes/patch85_soft_split_adaptive_portfolio_b72/patch85_decision.json"
    regret_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch85_soft_split_vs_patch50_patch81_patch83_patch84_b72/high_fidelity_archive_regret.json"
    )
    summary_path = root / "paper_notes/patch85_soft_split_adaptive_portfolio_b72/patch42_summary.json"
    if not decision_path.exists() or not regret_path.exists() or not summary_path.exists():
        return {
            "ok": False,
            "decision_path": str(decision_path),
            "regret_path": str(regret_path),
            "summary_path": str(summary_path),
            "reason": "missing",
        }
    decision = read_json(decision_path)
    regret = read_json(regret_path)
    summary = read_json(summary_path)
    aggregates = {str(row.get("algorithm")): row for row in regret.get("aggregate", [])}
    patch85 = aggregates.get("mdqd_age2_adaptive_portfolio_soft_split", {})
    patch83 = aggregates.get("mdqd_age2_adaptive_portfolio", {})
    patch84 = aggregates.get("mdqd_age2_adaptive_portfolio_strict", {})
    summary_rows = {str(row.get("algorithm")): row for row in summary.get("summary", [])}
    patch85_summary = summary_rows.get("mdqd_age2_adaptive_portfolio_soft_split", {})
    observed = (decision.get("mechanism") or {}).get("observed_decisions") or {}
    decision_ok = str(decision.get("decision")) == "reject_as_default_keep_as_soft_gate_diagnostic"
    split_ok = int(observed.get("soft_split", 0)) > 0 and int(observed.get("pymoo_age2", 0)) > 0
    improves_strict_ok = float(patch85.get("regret_qd_observable_mean", 999.0)) < float(
        patch84.get("regret_qd_observable_mean", 0.0)
    )
    worse_than_default_ok = float(patch85.get("regret_qd_observable_mean", 0.0)) > float(
        patch83.get("regret_qd_observable_mean", 999.0)
    )
    boundary_ok = any("descriptor-region" in str(item) for item in decision.get("claim_boundary", []))
    return {
        "ok": bool(decision_ok and split_ok and improves_strict_ok and worse_than_default_ok and boundary_ok),
        "decision_path": str(decision_path),
        "regret_path": str(regret_path),
        "summary_path": str(summary_path),
        "decision": decision.get("decision"),
        "patch85_regret_qd_observable_mean": patch85.get("regret_qd_observable_mean"),
        "patch84_regret_qd_observable_mean": patch84.get("regret_qd_observable_mean"),
        "patch83_regret_qd_observable_mean": patch83.get("regret_qd_observable_mean"),
        "patch85_archive_cells_mean": patch85_summary.get("archive_cells_mean"),
        "patch85_qd_score_mean": patch85_summary.get("qd_score_mean"),
        "patch85_mean_official_likelihood_mean": patch85_summary.get("mean_official_likelihood_mean"),
        "observed_decisions": observed,
    }


def _patch86_region_gain_adaptive_portfolio(root: Path) -> dict[str, Any]:
    decision_path = root / "paper_notes/patch86_region_gain_adaptive_portfolio_b72/patch86_decision.json"
    regret_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch86_region_gain_vs_patch50_patch81_patch83_patch84_patch85_b72/high_fidelity_archive_regret.json"
    )
    summary_path = root / "paper_notes/patch86_region_gain_adaptive_portfolio_b72/patch42_summary.json"
    if not decision_path.exists() or not regret_path.exists() or not summary_path.exists():
        return {
            "ok": False,
            "decision_path": str(decision_path),
            "regret_path": str(regret_path),
            "summary_path": str(summary_path),
            "reason": "missing",
        }
    decision = read_json(decision_path)
    regret = read_json(regret_path)
    summary = read_json(summary_path)
    aggregates = {str(row.get("algorithm")): row for row in regret.get("aggregate", [])}
    patch86 = aggregates.get("mdqd_age2_adaptive_portfolio_region_gain", {})
    patch83 = aggregates.get("mdqd_age2_adaptive_portfolio", {})
    patch50 = aggregates.get("mdqd_age2_portfolio", {})
    summary_rows = {str(row.get("algorithm")): row for row in summary.get("summary", [])}
    patch86_summary = summary_rows.get("mdqd_age2_adaptive_portfolio_region_gain", {})
    mechanism = decision.get("mechanism") or {}
    observed = mechanism.get("observed_decisions") or {}
    diagnostics = mechanism.get("continuation_diagnostics") or {}
    decision_ok = str(decision.get("decision")) == "reject_as_default_keep_as_region_gain_diagnostic"
    continuation_ok = int(observed.get("region_gain_continuation", 0)) == 5
    worse_than_default_ok = float(patch86.get("regret_qd_observable_mean", 0.0)) > float(
        patch83.get("regret_qd_observable_mean", 999.0)
    )
    worse_than_patch50_ok = float(patch86.get("regret_qd_observable_mean", 0.0)) > float(
        patch50.get("regret_qd_observable_mean", 999.0)
    )
    diagnostic_ok = (
        float(diagnostics.get("target_cell_hit_rate", 0.0)) > 0.0
        and float(diagnostics.get("archive_update_rate", 0.0)) > 0.0
    )
    boundary_ok = any("descriptor steering" in str(item) for item in decision.get("claim_boundary", []))
    return {
        "ok": bool(
            decision_ok
            and continuation_ok
            and worse_than_default_ok
            and worse_than_patch50_ok
            and diagnostic_ok
            and boundary_ok
        ),
        "decision_path": str(decision_path),
        "regret_path": str(regret_path),
        "summary_path": str(summary_path),
        "decision": decision.get("decision"),
        "patch86_regret_qd_observable_mean": patch86.get("regret_qd_observable_mean"),
        "patch83_regret_qd_observable_mean": patch83.get("regret_qd_observable_mean"),
        "patch50_regret_qd_observable_mean": patch50.get("regret_qd_observable_mean"),
        "patch86_archive_cells_mean": patch86_summary.get("archive_cells_mean"),
        "patch86_qd_score_mean": patch86_summary.get("qd_score_mean"),
        "patch86_mean_official_likelihood_mean": patch86_summary.get("mean_official_likelihood_mean"),
        "observed_decisions": observed,
        "continuation_diagnostics": diagnostics,
    }


def _patch87_region_frontier_adaptive_portfolio(root: Path) -> dict[str, Any]:
    decision_path = root / "paper_notes/patch87_region_frontier_adaptive_portfolio_b72/patch87_decision.json"
    regret_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch87_region_frontier_vs_patch50_patch81_patch83_patch84_patch85_patch86_b72/high_fidelity_archive_regret.json"
    )
    summary_path = root / "paper_notes/patch87_region_frontier_adaptive_portfolio_b72/patch42_summary.json"
    if not decision_path.exists() or not regret_path.exists() or not summary_path.exists():
        return {
            "ok": False,
            "decision_path": str(decision_path),
            "regret_path": str(regret_path),
            "summary_path": str(summary_path),
            "reason": "missing",
        }
    decision = read_json(decision_path)
    regret = read_json(regret_path)
    summary = read_json(summary_path)
    aggregates = {str(row.get("algorithm")): row for row in regret.get("aggregate", [])}
    patch87 = aggregates.get("mdqd_age2_adaptive_portfolio_region_frontier", {})
    patch86 = aggregates.get("mdqd_age2_adaptive_portfolio_region_gain", {})
    patch83 = aggregates.get("mdqd_age2_adaptive_portfolio", {})
    patch50 = aggregates.get("mdqd_age2_portfolio", {})
    summary_rows = {str(row.get("algorithm")): row for row in summary.get("summary", [])}
    patch87_summary = summary_rows.get("mdqd_age2_adaptive_portfolio_region_frontier", {})
    mechanism = decision.get("mechanism") or {}
    observed = mechanism.get("observed_decisions") or {}
    diagnostics = mechanism.get("continuation_diagnostics") or {}
    decision_ok = str(decision.get("decision")) == "reject_as_default_keep_as_region_frontier_diagnostic"
    continuation_ok = int(observed.get("region_frontier_continuation", 0)) == 5
    worse_than_default_ok = float(patch87.get("regret_qd_observable_mean", 0.0)) > float(
        patch83.get("regret_qd_observable_mean", 999.0)
    )
    worse_than_patch50_ok = float(patch87.get("regret_qd_observable_mean", 0.0)) > float(
        patch50.get("regret_qd_observable_mean", 999.0)
    )
    not_repairing_patch86_ok = float(patch87.get("regret_qd_observable_mean", 0.0)) >= float(
        patch86.get("regret_qd_observable_mean", 999.0)
    )
    frontier_diagnostic_ok = (
        int(diagnostics.get("frontier_records", 0)) > 0
        and float(diagnostics.get("frontier_selected_hit_rate", 1.0)) == 0.0
    )
    boundary_ok = any("target-hit" in str(item) for item in decision.get("claim_boundary", []))
    return {
        "ok": bool(
            decision_ok
            and continuation_ok
            and worse_than_default_ok
            and worse_than_patch50_ok
            and not_repairing_patch86_ok
            and frontier_diagnostic_ok
            and boundary_ok
        ),
        "decision_path": str(decision_path),
        "regret_path": str(regret_path),
        "summary_path": str(summary_path),
        "decision": decision.get("decision"),
        "patch87_regret_qd_observable_mean": patch87.get("regret_qd_observable_mean"),
        "patch86_regret_qd_observable_mean": patch86.get("regret_qd_observable_mean"),
        "patch83_regret_qd_observable_mean": patch83.get("regret_qd_observable_mean"),
        "patch50_regret_qd_observable_mean": patch50.get("regret_qd_observable_mean"),
        "patch87_archive_cells_mean": patch87_summary.get("archive_cells_mean"),
        "patch87_qd_score_mean": patch87_summary.get("qd_score_mean"),
        "patch87_mean_official_likelihood_mean": patch87_summary.get("mean_official_likelihood_mean"),
        "observed_decisions": observed,
        "continuation_diagnostics": diagnostics,
    }


def _patch88_descriptor_steering_error(root: Path) -> dict[str, Any]:
    audit_path = root / "paper_notes/patch88_descriptor_steering_error/descriptor_steering_error_audit.json"
    md_path = root / "paper_notes/patch88_descriptor_steering_error/descriptor_steering_error_audit.md"
    aggregate_csv_path = root / "paper_notes/patch88_descriptor_steering_error/descriptor_steering_error_aggregate.csv"
    if not audit_path.exists() or not md_path.exists() or not aggregate_csv_path.exists():
        return {
            "ok": False,
            "audit_path": str(audit_path),
            "md_path": str(md_path),
            "aggregate_csv_path": str(aggregate_csv_path),
            "reason": "missing",
        }
    payload = read_json(audit_path)
    aggregate = {str(row.get("algorithm")): row for row in payload.get("aggregate", [])}
    patch86 = aggregate.get("mdqd_age2_adaptive_portfolio_region_gain", {})
    patch87 = aggregate.get("mdqd_age2_adaptive_portfolio_region_frontier", {})
    schema_ok = payload.get("schema") == "md_qd_swarm_descriptor_steering_error_audit_v1"
    files_ok = len(payload.get("metadata_paths", [])) == 10 and len(payload.get("entry_rows", [])) == 80
    patch86_ok = (
        float(patch86.get("pooled_target_cell_hit_rate", 0.0)) == 0.625
        and float(patch86.get("pooled_archive_update_rate", 0.0)) == 0.25
    )
    patch87_ok = (
        float(patch87.get("pooled_frontier_selected_hit_rate", 1.0)) == 0.0
        and float(patch87.get("pooled_archive_update_rate", 0.0)) == 0.25
    )
    interpretation_ok = "inverse descriptor" in md_path.read_text(encoding="utf-8", errors="replace")
    return {
        "ok": bool(schema_ok and files_ok and patch86_ok and patch87_ok and interpretation_ok),
        "audit_path": str(audit_path),
        "md_path": str(md_path),
        "aggregate_csv_path": str(aggregate_csv_path),
        "metadata_file_count": len(payload.get("metadata_paths", [])),
        "entry_row_count": len(payload.get("entry_rows", [])),
        "patch86_target_hit_rate": patch86.get("pooled_target_cell_hit_rate"),
        "patch86_archive_update_rate": patch86.get("pooled_archive_update_rate"),
        "patch87_frontier_selected_hit_rate": patch87.get("pooled_frontier_selected_hit_rate"),
        "patch87_archive_update_rate": patch87.get("pooled_archive_update_rate"),
    }


def _patch89_prescreen_adaptive_portfolio(root: Path) -> dict[str, Any]:
    decision_path = root / "paper_notes/patch89_prescreen_adaptive_portfolio_b72/patch89_decision.json"
    gain_summary_path = root / "paper_notes/patch89_region_gain_prescreen_official_outer_b72/patch42_summary.json"
    frontier_summary_path = root / "paper_notes/patch89_region_frontier_prescreen_official_outer_b72/patch42_summary.json"
    steering_path = root / "paper_notes/patch89_prescreen_descriptor_steering_b72/descriptor_steering_error_audit.json"
    regret_path = (
        root
        / "paper_notes/high_fidelity_archive_regret_patch89_prescreen_vs_patch50_patch81_patch83_patch84_patch85_patch86_patch87_b72/high_fidelity_archive_regret.json"
    )
    required = [decision_path, gain_summary_path, frontier_summary_path, steering_path, regret_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    decision = read_json(decision_path)
    gain_summary = read_json(gain_summary_path)
    frontier_summary = read_json(frontier_summary_path)
    steering = read_json(steering_path)
    regret = read_json(regret_path)
    regret_by_algorithm = {str(row.get("algorithm")): row for row in regret.get("aggregate", [])}
    patch83 = regret_by_algorithm.get("mdqd_age2_adaptive_portfolio", {})
    gain = regret_by_algorithm.get("mdqd_age2_adaptive_portfolio_region_gain_prescreen", {})
    frontier = regret_by_algorithm.get("mdqd_age2_adaptive_portfolio_region_frontier_prescreen", {})
    steering_by_algorithm = {str(row.get("algorithm")): row for row in steering.get("aggregate", [])}
    gain_steering = steering_by_algorithm.get("mdqd_age2_adaptive_portfolio_region_gain_prescreen", {})
    frontier_steering = steering_by_algorithm.get("mdqd_age2_adaptive_portfolio_region_frontier_prescreen", {})

    gain_outer = (gain_summary.get("summary") or [{}])[0]
    frontier_outer = (frontier_summary.get("summary") or [{}])[0]
    decision_ok = decision.get("decision") == "reject_as_default_keep_mechanism_diagnostic"
    regret_guard_ok = float(patch83.get("regret_qd_observable_mean", 999.0)) < float(
        gain.get("regret_qd_observable_mean", 0.0)
    ) and float(patch83.get("regret_qd_observable_mean", 999.0)) < float(
        frontier.get("regret_qd_observable_mean", 0.0)
    )
    mechanism_ok = (
        float(gain_steering.get("pooled_archive_update_rate", 0.0)) >= 0.40
        and float(frontier_steering.get("pooled_frontier_selected_hit_rate", 1.0)) == 0.0
    )
    summary_ok = (
        int(gain_summary.get("budget", 0)) == 72
        and int(frontier_summary.get("budget", 0)) == 72
        and int(gain_outer.get("run_count", 0)) == 5
        and int(frontier_outer.get("run_count", 0)) == 5
    )
    return {
        "ok": bool(decision_ok and regret_guard_ok and mechanism_ok and summary_ok),
        "decision_path": str(decision_path),
        "gain_summary_path": str(gain_summary_path),
        "frontier_summary_path": str(frontier_summary_path),
        "steering_path": str(steering_path),
        "regret_path": str(regret_path),
        "decision": decision.get("decision"),
        "patch83_regret_qd_observable_mean": patch83.get("regret_qd_observable_mean"),
        "gain_prescreen_regret_qd_observable_mean": gain.get("regret_qd_observable_mean"),
        "frontier_prescreen_regret_qd_observable_mean": frontier.get("regret_qd_observable_mean"),
        "gain_prescreen_archive_update_rate": gain_steering.get("pooled_archive_update_rate"),
        "frontier_prescreen_selected_hit_rate": frontier_steering.get("pooled_frontier_selected_hit_rate"),
    }


def _patch90_target_acquisition(root: Path) -> dict[str, Any]:
    decision_path = root / "paper_notes/patch90_target_acquisition_prescreen_b36/patch90_decision.json"
    summary_path = root / "paper_notes/patch90_target_acquisition_prescreen_official_outer_b36/patch42_summary.json"
    steering_path = root / "paper_notes/patch90_target_acquisition_descriptor_steering_b36/descriptor_steering_error_audit.json"
    regret_path = root / "paper_notes/high_fidelity_archive_regret_patch90_target_acquisition_b36/high_fidelity_archive_regret.json"
    required = [decision_path, summary_path, steering_path, regret_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    decision = read_json(decision_path)
    summary = read_json(summary_path)
    steering = read_json(steering_path)
    regret = read_json(regret_path)
    outer = (summary.get("summary") or [{}])[0]
    regret_by_algorithm = {str(row.get("algorithm")): row for row in regret.get("aggregate", [])}
    patch90 = regret_by_algorithm.get("mdqd_age2_adaptive_portfolio_target_acquisition", {})
    random_row = regret_by_algorithm.get("random", {})
    steering_by_algorithm = {str(row.get("algorithm")): row for row in steering.get("aggregate", [])}
    steering_row = steering_by_algorithm.get("mdqd_age2_adaptive_portfolio_target_acquisition", {})

    decision_ok = decision.get("decision") == "reject_as_default_keep_acquisition_diagnostic"
    summary_ok = int(summary.get("budget", 0)) == 36 and int(outer.get("run_count", 0)) == 3
    regret_guard_ok = float(patch90.get("regret_qd_observable_mean", 0.0)) > float(
        random_row.get("regret_qd_observable_mean", 999.0)
    )
    steering_ok = (
        float(steering_row.get("pooled_target_cell_hit_rate", 1.0)) == 0.0
        and float(steering_row.get("pooled_prescreen_selected_predicted_hit_rate", 1.0)) == 0.0
    )
    return {
        "ok": bool(decision_ok and summary_ok and regret_guard_ok and steering_ok),
        "decision_path": str(decision_path),
        "summary_path": str(summary_path),
        "steering_path": str(steering_path),
        "regret_path": str(regret_path),
        "decision": decision.get("decision"),
        "patch90_regret_qd_observable_mean": patch90.get("regret_qd_observable_mean"),
        "random_regret_qd_observable_mean": random_row.get("regret_qd_observable_mean"),
        "patch90_target_hit_rate": steering_row.get("pooled_target_cell_hit_rate"),
        "patch90_prescreen_predicted_hit_rate": steering_row.get(
            "pooled_prescreen_selected_predicted_hit_rate"
        ),
        "patch90_archive_update_rate": steering_row.get("pooled_archive_update_rate"),
    }


def _patch91_inverse_target_acquisition(root: Path) -> dict[str, Any]:
    decision_path = root / "paper_notes/patch91_inverse_target_acquisition_b36/patch91_decision.json"
    summary_path = root / "paper_notes/patch91_inverse_target_acquisition_official_outer_b36/patch42_summary.json"
    steering_path = root / "paper_notes/patch91_inverse_target_acquisition_descriptor_steering_b36/descriptor_steering_error_audit.json"
    regret_path = root / "paper_notes/high_fidelity_archive_regret_patch91_inverse_target_acquisition_b36/high_fidelity_archive_regret.json"
    required = [decision_path, summary_path, steering_path, regret_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    decision = read_json(decision_path)
    summary = read_json(summary_path)
    steering = read_json(steering_path)
    regret = read_json(regret_path)
    outer = (summary.get("summary") or [{}])[0]
    regret_by_algorithm = {str(row.get("algorithm")): row for row in regret.get("aggregate", [])}
    patch91 = regret_by_algorithm.get("mdqd_age2_adaptive_portfolio_inverse_target_acquisition", {})
    patch90 = regret_by_algorithm.get("mdqd_age2_adaptive_portfolio_target_acquisition", {})
    random_row = regret_by_algorithm.get("random", {})
    steering_by_algorithm = {str(row.get("algorithm")): row for row in steering.get("aggregate", [])}
    steering_row = steering_by_algorithm.get(
        "mdqd_age2_adaptive_portfolio_inverse_target_acquisition", {}
    )

    decision_ok = decision.get("decision") == "reject_as_default_keep_inverse_proposal_diagnostic"
    summary_ok = int(summary.get("budget", 0)) == 36 and int(outer.get("run_count", 0)) == 3
    regret_guard_ok = float(patch91.get("regret_qd_observable_mean", 0.0)) > float(
        random_row.get("regret_qd_observable_mean", 999.0)
    ) and float(patch91.get("regret_qd_observable_mean", 0.0)) > float(
        patch90.get("regret_qd_observable_mean", 999.0)
    )
    steering_ok = (
        float(steering_row.get("pooled_target_cell_hit_rate", 1.0)) == 0.0
        and float(steering_row.get("pooled_frontier_selected_hit_rate", 1.0)) == 0.0
        and float(steering_row.get("pooled_archive_update_rate", 1.0)) <= 0.25
    )
    return {
        "ok": bool(decision_ok and summary_ok and regret_guard_ok and steering_ok),
        "decision_path": str(decision_path),
        "summary_path": str(summary_path),
        "steering_path": str(steering_path),
        "regret_path": str(regret_path),
        "decision": decision.get("decision"),
        "patch91_regret_qd_observable_mean": patch91.get("regret_qd_observable_mean"),
        "patch90_regret_qd_observable_mean": patch90.get("regret_qd_observable_mean"),
        "random_regret_qd_observable_mean": random_row.get("regret_qd_observable_mean"),
        "patch91_target_hit_rate": steering_row.get("pooled_target_cell_hit_rate"),
        "patch91_frontier_hit_rate": steering_row.get("pooled_frontier_selected_hit_rate"),
        "patch91_prescreen_predicted_hit_rate": steering_row.get(
            "pooled_prescreen_selected_predicted_hit_rate"
        ),
        "patch91_archive_update_rate": steering_row.get("pooled_archive_update_rate"),
    }


def _patch92_descriptor_landing_learnability(root: Path) -> dict[str, Any]:
    landing_path = root / "paper_notes/patch92_descriptor_landing_learnability/descriptor_landing_learnability.json"
    decision_path = root / "paper_notes/patch92_descriptor_landing_learnability/patch92_decision.json"
    required = [landing_path, decision_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    landing = read_json(landing_path)
    decision = read_json(decision_path)
    group_rows = {str(row.get("model")): row for row in landing.get("group_family_models", [])}
    best_group = max(
        landing.get("group_family_models", []),
        key=lambda row: float(row.get("exact_cell_accuracy_mean", 0.0)),
        default={},
    )
    knn = group_rows.get("knn7_gene_features", {})
    majority = group_rows.get("majority_cell", {})
    schema_ok = landing.get("schema") == "md_qd_swarm_descriptor_landing_learnability_v1"
    decision_ok = decision.get("decision") == "keep_as_learnability_evidence_prepare_guarded_ranker"
    dataset_ok = int((landing.get("dataset") or {}).get("kept_record_count", 0)) >= 1000
    model_ok = (
        str(best_group.get("model")) == "extra_trees_descriptor_regressor"
        and float(best_group.get("exact_cell_accuracy_mean", 0.0)) > 0.60
        and float(best_group.get("neighbor_l1_le_1_accuracy_mean", 0.0)) > 0.90
        and float(best_group.get("exact_cell_accuracy_mean", 0.0))
        > float(knn.get("exact_cell_accuracy_mean", 0.0)) + 0.30
        and float(best_group.get("exact_cell_accuracy_mean", 0.0))
        > float(majority.get("exact_cell_accuracy_mean", 0.0)) + 0.50
    )
    return {
        "ok": bool(schema_ok and decision_ok and dataset_ok and model_ok),
        "landing_path": str(landing_path),
        "decision_path": str(decision_path),
        "decision": decision.get("decision"),
        "records": (landing.get("dataset") or {}).get("kept_record_count"),
        "input_path_count": (landing.get("dataset") or {}).get("input_path_count"),
        "unique_cell_count": (landing.get("cell_summary") or {}).get("unique_cell_count"),
        "best_group_model": best_group.get("model"),
        "best_group_exact_cell_accuracy": best_group.get("exact_cell_accuracy_mean"),
        "best_group_neighbor_l1_le_1_accuracy": best_group.get("neighbor_l1_le_1_accuracy_mean"),
        "knn_group_exact_cell_accuracy": knn.get("exact_cell_accuracy_mean"),
        "majority_group_exact_cell_accuracy": majority.get("exact_cell_accuracy_mean"),
    }


def _patch93_learned_target_acquisition(root: Path) -> dict[str, Any]:
    decision_path = root / "paper_notes/patch93_learned_target_acquisition_b36/patch93_decision.json"
    summary_path = root / "paper_notes/patch93_learned_target_acquisition_official_outer_b36/patch42_summary.json"
    steering_path = root / "paper_notes/patch93_learned_target_acquisition_descriptor_steering_b36/descriptor_steering_error_audit.json"
    regret_path = root / "paper_notes/high_fidelity_archive_regret_patch93_learned_target_acquisition_b36/high_fidelity_archive_regret.json"
    required = [decision_path, summary_path, steering_path, regret_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    decision = read_json(decision_path)
    summary = read_json(summary_path)
    steering = read_json(steering_path)
    regret = read_json(regret_path)
    outer = (summary.get("summary") or [{}])[0]
    regret_by_algorithm = {str(row.get("algorithm")): row for row in regret.get("aggregate", [])}
    patch93 = regret_by_algorithm.get("mdqd_age2_adaptive_portfolio_learned_target_acquisition", {})
    patch90 = regret_by_algorithm.get("mdqd_age2_adaptive_portfolio_target_acquisition", {})
    patch91 = regret_by_algorithm.get("mdqd_age2_adaptive_portfolio_inverse_target_acquisition", {})
    random_row = regret_by_algorithm.get("random", {})
    pvoi_row = regret_by_algorithm.get("md_qd_swarm:scout_refine_pvoi_gated", {})
    steering_by_algorithm = {str(row.get("algorithm")): row for row in steering.get("aggregate", [])}
    steering_row = steering_by_algorithm.get(
        "mdqd_age2_adaptive_portfolio_learned_target_acquisition", {}
    )

    decision_ok = decision.get("decision") == "reject_as_default_keep_learned_ranker_diagnostic"
    summary_ok = int(summary.get("budget", 0)) == 36 and int(outer.get("run_count", 0)) == 3
    regret_guard_ok = (
        float(patch93.get("regret_qd_observable_mean", 999.0))
        < float(patch90.get("regret_qd_observable_mean", 0.0))
        and float(patch93.get("regret_qd_observable_mean", 999.0))
        < float(patch91.get("regret_qd_observable_mean", 0.0))
        and float(patch93.get("regret_qd_observable_mean", 0.0))
        > float(random_row.get("regret_qd_observable_mean", 999.0))
        and float(patch93.get("regret_qd_observable_mean", 0.0))
        > float(pvoi_row.get("regret_qd_observable_mean", 999.0))
    )
    steering_ok = (
        float(steering_row.get("pooled_target_cell_hit_rate", 1.0)) == 0.0
        and float(steering_row.get("pooled_frontier_selected_hit_rate", 1.0)) == 0.0
        and float(steering_row.get("pooled_archive_update_rate", 0.0)) >= 0.50
    )
    return {
        "ok": bool(decision_ok and summary_ok and regret_guard_ok and steering_ok),
        "decision_path": str(decision_path),
        "summary_path": str(summary_path),
        "steering_path": str(steering_path),
        "regret_path": str(regret_path),
        "decision": decision.get("decision"),
        "patch93_regret_qd_observable_mean": patch93.get("regret_qd_observable_mean"),
        "patch90_regret_qd_observable_mean": patch90.get("regret_qd_observable_mean"),
        "patch91_regret_qd_observable_mean": patch91.get("regret_qd_observable_mean"),
        "random_regret_qd_observable_mean": random_row.get("regret_qd_observable_mean"),
        "pvoi_regret_qd_observable_mean": pvoi_row.get("regret_qd_observable_mean"),
        "patch93_target_hit_rate": steering_row.get("pooled_target_cell_hit_rate"),
        "patch93_frontier_hit_rate": steering_row.get("pooled_frontier_selected_hit_rate"),
        "patch93_archive_update_rate": steering_row.get("pooled_archive_update_rate"),
        "patch93_prescreen_predicted_hit_rate": steering_row.get(
            "pooled_prescreen_selected_predicted_hit_rate"
        ),
    }


def _patch94_learned_archive_gain(root: Path) -> dict[str, Any]:
    decision_path = root / "paper_notes/patch94_learned_archive_gain_b36/patch94_decision.json"
    summary_path = root / "paper_notes/patch94_learned_archive_gain_official_outer_b36/patch42_summary.json"
    steering_path = root / "paper_notes/patch94_learned_archive_gain_descriptor_steering_b36/descriptor_steering_error_audit.json"
    regret_path = root / "paper_notes/high_fidelity_archive_regret_patch94_learned_archive_gain_b36/high_fidelity_archive_regret.json"
    required = [decision_path, summary_path, steering_path, regret_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    decision = read_json(decision_path)
    summary = read_json(summary_path)
    steering = read_json(steering_path)
    regret = read_json(regret_path)
    outer = (summary.get("summary") or [{}])[0]
    regret_by_algorithm = {str(row.get("algorithm")): row for row in regret.get("aggregate", [])}
    patch94 = regret_by_algorithm.get(
        "mdqd_age2_adaptive_portfolio_learned_archive_gain_acquisition", {}
    )
    patch93 = regret_by_algorithm.get("mdqd_age2_adaptive_portfolio_learned_target_acquisition", {})
    random_row = regret_by_algorithm.get("random", {})
    pvoi_row = regret_by_algorithm.get("md_qd_swarm:scout_refine_pvoi_gated", {})
    steering_by_algorithm = {str(row.get("algorithm")): row for row in steering.get("aggregate", [])}
    steering_row = steering_by_algorithm.get(
        "mdqd_age2_adaptive_portfolio_learned_archive_gain_acquisition", {}
    )

    decision_ok = (
        decision.get("decision")
        == "keep_as_b36_archive_gain_diagnostic_do_not_replace_patch83_until_b72"
    )
    summary_ok = (
        int(summary.get("budget", 0)) == 36
        and int(outer.get("run_count", 0)) == 3
        and outer.get("algorithm")
        == "mdqd_age2_adaptive_portfolio_learned_archive_gain_acquisition"
    )
    regret_guard_ok = (
        float(patch94.get("regret_qd_observable_mean", 999.0))
        < float(random_row.get("regret_qd_observable_mean", 0.0))
        and float(patch94.get("regret_qd_observable_mean", 999.0))
        < float(pvoi_row.get("regret_qd_observable_mean", 0.0))
        and float(patch94.get("regret_qd_observable_mean", 999.0))
        < float(patch93.get("regret_qd_observable_mean", 0.0))
        and float(patch94.get("qd_h_observable_mean", 0.0))
        > float(random_row.get("qd_h_observable_mean", 999.0))
    )
    steering_ok = (
        float(steering_row.get("pooled_target_cell_hit_rate", 1.0)) == 0.0
        and float(steering_row.get("pooled_frontier_selected_hit_rate", 1.0)) == 0.0
        and float(steering_row.get("pooled_archive_update_rate", 0.0)) >= 0.50
    )
    return {
        "ok": bool(decision_ok and summary_ok and regret_guard_ok and steering_ok),
        "decision_path": str(decision_path),
        "summary_path": str(summary_path),
        "steering_path": str(steering_path),
        "regret_path": str(regret_path),
        "decision": decision.get("decision"),
        "patch94_regret_qd_observable_mean": patch94.get("regret_qd_observable_mean"),
        "patch94_qd_h_observable_mean": patch94.get("qd_h_observable_mean"),
        "random_regret_qd_observable_mean": random_row.get("regret_qd_observable_mean"),
        "random_qd_h_observable_mean": random_row.get("qd_h_observable_mean"),
        "pvoi_regret_qd_observable_mean": pvoi_row.get("regret_qd_observable_mean"),
        "patch93_regret_qd_observable_mean": patch93.get("regret_qd_observable_mean"),
        "patch94_target_hit_rate": steering_row.get("pooled_target_cell_hit_rate"),
        "patch94_frontier_hit_rate": steering_row.get("pooled_frontier_selected_hit_rate"),
        "patch94_archive_update_rate": steering_row.get("pooled_archive_update_rate"),
        "patch94_prescreen_predicted_hit_rate": steering_row.get(
            "pooled_prescreen_selected_predicted_hit_rate"
        ),
    }


def _patch94_learned_archive_gain_b72(root: Path) -> dict[str, Any]:
    decision_path = root / "paper_notes/patch94_learned_archive_gain_b72/patch94_decision.json"
    summary_path = root / "paper_notes/patch94_learned_archive_gain_official_outer_b72/patch42_summary.json"
    steering_path = root / "paper_notes/patch94_learned_archive_gain_descriptor_steering_b72/descriptor_steering_error_audit.json"
    regret_path = root / "paper_notes/high_fidelity_archive_regret_patch94_learned_archive_gain_b72/high_fidelity_archive_regret.json"
    required = [decision_path, summary_path, steering_path, regret_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    decision = read_json(decision_path)
    summary = read_json(summary_path)
    steering = read_json(steering_path)
    regret = read_json(regret_path)
    outer = (summary.get("summary") or [{}])[0]
    regret_by_algorithm = {str(row.get("algorithm")): row for row in regret.get("aggregate", [])}
    patch94 = regret_by_algorithm.get(
        "mdqd_age2_adaptive_portfolio_learned_archive_gain_acquisition", {}
    )
    patch83 = regret_by_algorithm.get("mdqd_age2_adaptive_portfolio", {})
    patch50 = regret_by_algorithm.get("mdqd_age2_portfolio", {})
    random_row = regret_by_algorithm.get("random", {})
    steering_by_algorithm = {str(row.get("algorithm")): row for row in steering.get("aggregate", [])}
    steering_row = steering_by_algorithm.get(
        "mdqd_age2_adaptive_portfolio_learned_archive_gain_acquisition", {}
    )

    decision_ok = (
        decision.get("decision")
        == "promote_as_archive_objective_default_with_point_quality_caveat"
    )
    summary_ok = (
        int(summary.get("budget", 0)) == 72
        and int(outer.get("run_count", 0)) == 5
        and outer.get("algorithm")
        == "mdqd_age2_adaptive_portfolio_learned_archive_gain_acquisition"
    )
    regret_guard_ok = (
        float(patch94.get("regret_qd_observable_mean", 999.0))
        < float(patch83.get("regret_qd_observable_mean", 0.0))
        and float(patch94.get("regret_qd_observable_mean", 999.0))
        < float(patch50.get("regret_qd_observable_mean", 0.0))
        and float(patch94.get("regret_qd_observable_mean", 999.0))
        < float(random_row.get("regret_qd_observable_mean", 0.0))
        and float(patch94.get("qd_h_observable_mean", 0.0))
        > float(patch83.get("qd_h_observable_mean", 999.0))
    )
    steering_ok = (
        float(steering_row.get("pooled_target_cell_hit_rate", 1.0)) == 0.0
        and float(steering_row.get("pooled_frontier_selected_hit_rate", 1.0)) == 0.0
        and float(steering_row.get("pooled_archive_update_rate", 0.0)) >= 0.60
    )
    point_quality_caveat_ok = float(
        outer.get("quality_selected_official_likelihood_mean", 0.0)
    ) < float((decision.get("results") or {}).get("key_comparators_full_b72_union", {}).get(
        "patch83_adaptive_portfolio", {}
    ).get("quality_selected_official_likelihood_mean", 1.0))
    # Older decision JSONs may not duplicate the Patch83 quality-selected value;
    # in that case the explicit textual decision still carries the caveat.
    if "quality_selected_official_likelihood_mean" not in (
        (decision.get("results") or {}).get("key_comparators_full_b72_union", {}).get(
            "patch83_adaptive_portfolio", {}
        )
    ):
        point_quality_caveat_ok = "point_quality_caveat" in str(decision.get("decision"))

    return {
        "ok": bool(decision_ok and summary_ok and regret_guard_ok and steering_ok and point_quality_caveat_ok),
        "decision_path": str(decision_path),
        "summary_path": str(summary_path),
        "steering_path": str(steering_path),
        "regret_path": str(regret_path),
        "decision": decision.get("decision"),
        "patch94_regret_qd_observable_mean": patch94.get("regret_qd_observable_mean"),
        "patch94_qd_h_observable_mean": patch94.get("qd_h_observable_mean"),
        "patch83_regret_qd_observable_mean": patch83.get("regret_qd_observable_mean"),
        "patch83_qd_h_observable_mean": patch83.get("qd_h_observable_mean"),
        "patch50_regret_qd_observable_mean": patch50.get("regret_qd_observable_mean"),
        "random_regret_qd_observable_mean": random_row.get("regret_qd_observable_mean"),
        "patch94_target_hit_rate": steering_row.get("pooled_target_cell_hit_rate"),
        "patch94_frontier_hit_rate": steering_row.get("pooled_frontier_selected_hit_rate"),
        "patch94_archive_update_rate": steering_row.get("pooled_archive_update_rate"),
        "patch94_prescreen_any_hit_rate": steering_row.get("pooled_prescreen_any_candidate_hit_rate"),
    }


def _patch100_official_response_surrogate_b72(root: Path) -> dict[str, Any]:
    response_path = root / "paper_notes/patch99_official_response_learnability_b36_recent/official_response_learnability.json"
    decision_path = root / "paper_notes/patch100_official_response_surrogate_b72/patch100_decision.json"
    summary_path = root / "paper_notes/patch100_official_response_surrogate_b72/patch42_summary.json"
    steering_path = root / "paper_notes/patch100_official_response_descriptor_steering_b72/descriptor_steering_error_audit.json"
    regret_path = root / "paper_notes/high_fidelity_archive_regret_patch100_official_response_b72/high_fidelity_archive_regret.json"
    required = [response_path, decision_path, summary_path, steering_path, regret_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return {"ok": False, "missing": missing}

    response = read_json(response_path)
    decision = read_json(decision_path)
    summary = read_json(summary_path)
    steering = read_json(steering_path)
    regret = read_json(regret_path)
    outer = (summary.get("summary") or [{}])[0]
    algorithm = "mdqd_age2_adaptive_portfolio_learned_official_response_acquisition"
    regret_by_algorithm = {str(row.get("algorithm")): row for row in regret.get("aggregate", [])}
    patch100 = regret_by_algorithm.get(algorithm, {})
    patch94 = regret_by_algorithm.get(
        "mdqd_age2_adaptive_portfolio_learned_archive_gain_acquisition", {}
    )
    patch83 = regret_by_algorithm.get("mdqd_age2_adaptive_portfolio", {})
    patch50 = regret_by_algorithm.get("mdqd_age2_portfolio", {})
    random_row = regret_by_algorithm.get("random", {})
    steering_by_algorithm = {str(row.get("algorithm")): row for row in steering.get("aggregate", [])}
    steering_row = steering_by_algorithm.get(algorithm, {})
    primary = decision.get("primary_comparison") or {}
    primary_patch100 = primary.get("patch100") or {}
    primary_patch94 = primary.get("patch94") or {}
    primary_patch83 = primary.get("patch83") or {}

    grouped_metrics = {
        (str(row.get("model")), str(row.get("target"))): row
        for row in response.get("metrics", [])
        if row.get("cv_mode") == "group_family"
    }
    likelihood_model = grouped_metrics.get(("extra_trees_response", "official_likelihood"), {})
    likelihood_mean = grouped_metrics.get(("train_mean", "official_likelihood"), {})
    quality_model = grouped_metrics.get(("extra_trees_response", "quality"), {})

    response_ok = (
        response.get("schema") == "md_qd_swarm_official_response_learnability_v1"
        and response.get("recommendation") == "test_guarded_official_response_surrogate"
        and float(likelihood_model.get("mae_mean", 999.0))
        < float(likelihood_mean.get("mae_mean", 0.0))
        and float(likelihood_model.get("pearson_mean", 0.0)) >= 0.95
        and float(quality_model.get("pearson_mean", 0.0)) >= 0.85
    )
    decision_ok = (
        decision.get("decision")
        == "promote_as_sarenv_official_driver_archive_quality_default_with_best_likelihood_caveat"
    )
    summary_ok = (
        int(summary.get("budget", 0)) == 72
        and int(outer.get("run_count", 0)) == 5
        and outer.get("algorithm") == algorithm
    )
    regret_guard_ok = (
        float(patch100.get("regret_qd_observable_mean", 999.0))
        < float(patch94.get("regret_qd_observable_mean", 0.0))
        and float(patch100.get("regret_qd_observable_mean", 999.0))
        < float(patch83.get("regret_qd_observable_mean", 0.0))
        and float(patch100.get("regret_qd_observable_mean", 999.0))
        < float(patch50.get("regret_qd_observable_mean", 0.0))
        and float(patch100.get("regret_qd_observable_mean", 999.0))
        < float(random_row.get("regret_qd_observable_mean", 0.0))
        and float(patch100.get("qd_h_observable_mean", 0.0))
        > float(patch94.get("qd_h_observable_mean", 999.0))
    )
    quality_selected_ok = (
        float(primary_patch100.get("quality_selected_official_likelihood_mean", 0.0))
        > float(primary_patch94.get("quality_selected_official_likelihood_mean", 999.0))
        and float(primary_patch100.get("quality_selected_official_likelihood_mean", 0.0))
        > float(primary_patch83.get("quality_selected_official_likelihood_mean", 999.0))
    )
    steering_ok = (
        float(steering_row.get("pooled_target_cell_hit_rate", 1.0)) == 0.0
        and float(steering_row.get("pooled_frontier_selected_hit_rate", 1.0)) == 0.0
        and float(steering_row.get("pooled_archive_update_rate", 0.0)) >= 0.70
    )

    return {
        "ok": bool(
            response_ok
            and decision_ok
            and summary_ok
            and regret_guard_ok
            and quality_selected_ok
            and steering_ok
        ),
        "response_path": str(response_path),
        "decision_path": str(decision_path),
        "summary_path": str(summary_path),
        "steering_path": str(steering_path),
        "regret_path": str(regret_path),
        "decision": decision.get("decision"),
        "response_recommendation": response.get("recommendation"),
        "grouped_likelihood_mae": likelihood_model.get("mae_mean"),
        "grouped_train_mean_likelihood_mae": likelihood_mean.get("mae_mean"),
        "grouped_likelihood_pearson": likelihood_model.get("pearson_mean"),
        "grouped_quality_pearson": quality_model.get("pearson_mean"),
        "patch100_regret_qd_observable_mean": patch100.get("regret_qd_observable_mean"),
        "patch94_regret_qd_observable_mean": patch94.get("regret_qd_observable_mean"),
        "patch83_regret_qd_observable_mean": patch83.get("regret_qd_observable_mean"),
        "patch50_regret_qd_observable_mean": patch50.get("regret_qd_observable_mean"),
        "random_regret_qd_observable_mean": random_row.get("regret_qd_observable_mean"),
        "patch100_qd_h_observable_mean": patch100.get("qd_h_observable_mean"),
        "patch94_qd_h_observable_mean": patch94.get("qd_h_observable_mean"),
        "patch100_quality_selected_likelihood": primary_patch100.get(
            "quality_selected_official_likelihood_mean"
        ),
        "patch94_quality_selected_likelihood": primary_patch94.get(
            "quality_selected_official_likelihood_mean"
        ),
        "patch83_quality_selected_likelihood": primary_patch83.get(
            "quality_selected_official_likelihood_mean"
        ),
        "patch100_target_hit_rate": steering_row.get("pooled_target_cell_hit_rate"),
        "patch100_frontier_hit_rate": steering_row.get("pooled_frontier_selected_hit_rate"),
        "patch100_archive_update_rate": steering_row.get("pooled_archive_update_rate"),
        "claim_boundaries": decision.get("claim_boundaries", []),
    }


def _text_contains(path: Path, required: list[str], forbidden: list[str]) -> dict[str, Any]:
    if not path.exists():
        return {"ok": False, "missing": required, "forbidden_found": []}
    text = path.read_text(encoding="utf-8", errors="replace")
    missing = [item for item in required if item not in text]
    forbidden_found = [item for item in forbidden if item in text]
    return {"ok": not missing and not forbidden_found, "missing": missing, "forbidden_found": forbidden_found}


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    file_checks = {name: _exists(root, rel) for name, rel in CHECKS}
    artifact_checks: dict[str, Any] = {}
    for name, pattern in ARTIFACT_GLOBS:
        matches = _glob_exists(root, pattern)
        artifact_checks[name] = {"ok": bool(matches), "matches": matches[:20]}

    notes_md = (root / f"../gt_hsfp_stage1/notes/{PLAN_BASENAME}.md").resolve()
    notes_html = (root / f"../gt_hsfp_stage1/notes/{PLAN_BASENAME}.html").resolve()
    required_plan_terms = [
        "\u4ece\u96f6\u5230\u5b8c\u6210\u5b9e\u65bd\u8ba1\u5212",
        "Descriptor-Calibrated Evidence QD",
        "Patch18",
        "Patch19",
        "Patch20",
        "Patch25",
        "Patch26",
        "Patch27",
        "Patch28",
        "Patch29",
        "Patch30",
        "Patch31",
        "Patch32",
        "Patch39",
        "Patch40",
        "Patch41",
        "Patch42",
        "Patch45",
        "Patch46",
        "Patch47",
        "Patch48",
        "Patch49",
        "Patch50",
        "Patch51",
        "Patch52",
        "Patch53",
        "Patch54",
        "Patch55",
        "Patch56",
        "Patch57",
        "Patch58",
        "Patch59",
        "Patch60",
        "Patch61",
        "Patch62",
        "Patch63",
        "Patch64",
        "Patch65",
        "Patch66",
        "Patch67",
        "Patch68",
        "Patch69",
        "Patch70",
        "Patch71",
        "Patch72",
        "Patch73",
        "Patch74",
        "Patch75",
        "Patch76",
        "Patch77",
        "Patch78",
        "Patch79",
        "Patch80",
        "Patch81",
        "Patch82",
        "Patch83",
        "Patch84",
        "Patch85",
        "Patch86",
        "Patch87",
        "Patch88",
        "mdqd_age2_portfolio",
        "mdqd_age2_coverage_portfolio",
        "mdqd_age2_adaptive_portfolio",
        "mdqd_age2_adaptive_portfolio_strict",
        "mdqd_age2_adaptive_portfolio_soft_split",
        "mdqd_age2_adaptive_portfolio_region_gain",
        "mdqd_age2_adaptive_portfolio_region_frontier",
        "descriptor steering",
        "inverse descriptor",
        "AGE2 intensifier",
        "coverage portfolio",
        "point-quality diagnostic",
        "portfolio component attribution",
        "AGE2 unique cells",
        "descriptor-cell archive gain",
        "adaptive portfolio",
        "stop-intensification",
        "soft split",
        "cf2x Multirotor",
        "thrust envelope",
        "hover_pd",
        "attitude/lateral feedback",
        "0.075 N/rotor",
        "0.070 N/rotor",
        "lateral position/velocity feedback",
        "max horizontal drift",
        "waypoint bridge",
        "final xy target error",
        "policy inference bridge",
        "policy trajectory bridge",
        "policy replay trajectory",
        "multiagent policy trajectory bridge",
        "six cf2x",
        "multi-UAV rotor-level command bridge",
        "dense multiagent",
        "pairwise separation",
        "min pairwise separation",
        "0.65 m",
        "formation dense",
        "cross-mission",
        "formation_passage_3d_lite",
        "online policy",
        "online_checkpoint_rollout",
        "online formation",
        "formation checkpoint",
        "slow timing",
        "mid timing",
        "50 steps/frame",
        "42 steps/frame",
        "peak tracking error",
        "timing sweep",
        "tracker telemetry",
        "low-level tracker telemetry",
        "cf2x_tracking_telemetry",
        "tracker telemetry summary",
        "cf2x_tracker_telemetry_timeseries",
        "action-labeled tracker telemetry",
        "thrust_target_by_env_n",
        "applied_thrust_by_env_n",
        "wrench_target_body_frame",
        "cf2x_tracker_dataset",
        "supervised low-level tracker dataset",
        "feature_dim",
        "label_dim",
        "observed_applied_thrust",
        "cf2x_tracker_imitation",
        "GPU training/data-pipeline smoke",
        "best_val_physical_mse",
        "thrust_mae_n",
        "val_per_label_mae",
        "worst_val_label_error",
        "wrench_fz_n",
        "early dense",
        "telemetry_early_steps",
        "balanced_mod",
        "cf2x_tracker_imitation_progress",
        "tracker shadow inference",
        "online shadow",
        "learned_tracker_shadow_inference",
        "cf2x_tracker_shadow_patch75",
        "startup vertical-wrench",
        "guarded tracker control",
        "guarded residual assistance",
        "cf2x_guarded_tracker_patch76",
        "blend_a005_delta00075_xy010",
        "full learned low-level cf2x controller",
        "guarded tracker robustness",
        "cf2x_guarded_tracker_patch77_robustness",
        "selected guard is executable but seed-dependent",
        "not robust learned low-level cf2x controller",
        "collective-preserving guarded residual",
        "tracker_guard_preserve_collective",
        "zero collective residual",
        "z-axis robustness",
        "cf2x_guarded_tracker_patch78_collective",
        "not independent learned low-level cf2x control",
        "cf2x_online_policy_trajectory",
        "learned high-level policy",
        "trajectory_scale",
        "0.06935 N/rotor",
        "rotor-level articulation smoke",
        "m1_prop",
        "budget 72",
        "vetted baselines",
        "pymoo_age2",
        "pyribs_cma_me",
        "CROC",
        "pyribs",
        "sarenv_official",
        "calibrated_evidence",
        "active_calibrated",
        "Descriptor-Conditioned Multi-Fidelity QD",
        "Regret_QD",
        "PVOI",
        "High-Fidelity Archive-Regret Proxy",
        "Official-Driver Outer-Loop Matrix",
        "scout-refine pop16",
        "Safe Feedback Principle",
        "H(A)",
        "Assumption 1",
        "Proposition 1",
        "promotion-regret bound",
        "descriptor-conditioned estimator error",
        "archive-aware acquisition",
        "coverage-gated feedback",
        "Patch79 descriptor-conditioned theory hardening",
        "Patch90 target-acquisition pre-screen diagnostic",
        "Patch91 inverse target-acquisition diagnostic",
        "Patch92 descriptor landing learnability audit",
        "Patch93 learned target-acquisition diagnostic",
        "Patch94 learned archive-gain acquisition diagnostic",
        "Patch94 learned archive-gain acquisition budget-72 confirmation",
        "Patch99 official-response learnability audit",
        "Patch100 official-response surrogate",
        "Patch113: MARVEL policy injection audit",
        "candidate-specific policy object",
        "MARVEL-compatible retraining",
        "Patch114 MARVEL-compatible PolicyNet distillation",
        "distilled_policynet",
        "learned official-response surrogate",
        "quality-selected likelihood caveat",
        "best-likelihood caveat",
        "scout_refine_pvoi_gated",
        "coverage-gated PVOI",
        "reject as default",
        "cf2x.usd",
    ]
    forbidden_markers = ["\u6d60", "\u951b", "\u9225", "\u6d93", "\u9407", "\u00e6"]
    text_checks = {
        "plan_md_utf8_theory": _text_contains(notes_md, required_plan_terms, forbidden_markers),
        "plan_html_utf8_theory": _text_contains(notes_html, required_plan_terms, forbidden_markers),
    }
    semantic_checks = {
        "gpu_cuda_ready": _gpu_ok(root),
        "all_required_files_present": all(file_checks.values()),
        "all_smoke_artifacts_present": all(item["ok"] for item in artifact_checks.values()),
        "plan_text_clean": all(item["ok"] for item in text_checks.values()),
    }
    patch69_action_labels = _patch69_action_labels(root)
    patch70_dataset = _patch70_dataset(root)
    patch71_imitation = _patch71_imitation(root)
    patch72_imitation_error_audit = _patch72_imitation_error_audit(root)
    patch73_early_dense_dataset = _patch73_early_dense_dataset(root)
    patch74_imitation_progress = _patch74_imitation_progress(root)
    patch75_tracker_shadow = _patch75_tracker_shadow(root)
    patch76_guarded_tracker = _patch76_guarded_tracker(root)
    patch77_guarded_tracker_robustness = _patch77_guarded_tracker_robustness(root)
    patch78_guarded_tracker_collective = _patch78_guarded_tracker_collective(root)
    patch116_guarded_tracker_robustness = _patch116_guarded_tracker_robustness(root)
    patch79_theory_hardening = _patch79_theory_hardening(root)
    patch117_theory_closure = _patch117_theory_closure(root)
    patch118_descriptor_validity = _patch118_descriptor_validity(root)
    patch119_pvoi_term_ablation = _patch119_pvoi_term_ablation(root)
    patch120_active_pvoi_response = _patch120_active_pvoi_response(root)
    patch121_active_pvoi_quality_guard = _patch121_active_pvoi_quality_guard(root)
    patch122_posterior_gap_active_pvoi = _patch122_posterior_gap_active_pvoi(root)
    patch123_feasible_posterior_gap = _patch123_feasible_posterior_gap(root)
    patch124_inverse_feasible_posterior_gap = _patch124_inverse_feasible_posterior_gap(root)
    patch125_coverage_gated_inverse_pvoi = _patch125_coverage_gated_inverse_pvoi(root)
    patch126_quality_preserving_coverage_gated_inverse_pvoi = (
        _patch126_quality_preserving_coverage_gated_inverse_pvoi(root)
    )
    patch127_cell_pareto_nodegrade = _patch127_cell_pareto_nodegrade(root)
    patch128_learned_descriptor_pivot = _patch128_learned_descriptor_pivot(root)
    patch129_learned_descriptor_encoder_smoke = _patch129_learned_descriptor_encoder_smoke(root)
    patch130_larger_learned_descriptor_audit = _patch130_larger_learned_descriptor_audit(root)
    patch131_landing_aware_learned_descriptor = _patch131_landing_aware_learned_descriptor(root)
    patch132_hierarchical_learned_descriptor = _patch132_hierarchical_learned_descriptor(root)
    patch133_runtime_communication_telemetry = _patch133_runtime_communication_telemetry(root)
    patch134_telemetry_learned_descriptor = _patch134_telemetry_learned_descriptor(root)
    patch135_guarded_learned_descriptor_shadow = _patch135_guarded_learned_descriptor_shadow(root)
    patch136_soft_archive_shadow = _patch136_soft_archive_shadow(root)
    patch137_descriptor_prediction_repair_shadow = _patch137_descriptor_prediction_repair_shadow(root)
    patch138_inverse_proposal_support_shadow = _patch138_inverse_proposal_support_shadow(root)
    patch139_inverse_landing_official_b36 = _patch139_inverse_landing_official_b36(root)
    patch140_quality_split_official_b36 = _patch140_quality_split_official_b36(root)
    patch141_quality_veto_official_b36 = _patch141_quality_veto_official_b36(root)
    patch142_elite_replay_official_b36 = _patch142_elite_replay_official_b36(root)
    patch143_isaaclab_aerial_scene_assets = _patch143_isaaclab_aerial_scene_assets(root)
    patch81_coverage_portfolio = _patch81_coverage_portfolio(root)
    patch82_portfolio_component_attribution = _patch82_portfolio_component_attribution(root)
    patch83_adaptive_portfolio = _patch83_adaptive_portfolio(root)
    patch84_strict_adaptive_portfolio = _patch84_strict_adaptive_portfolio(root)
    patch85_soft_split_adaptive_portfolio = _patch85_soft_split_adaptive_portfolio(root)
    patch86_region_gain_adaptive_portfolio = _patch86_region_gain_adaptive_portfolio(root)
    patch87_region_frontier_adaptive_portfolio = _patch87_region_frontier_adaptive_portfolio(root)
    patch88_descriptor_steering_error = _patch88_descriptor_steering_error(root)
    patch89_prescreen_adaptive_portfolio = _patch89_prescreen_adaptive_portfolio(root)
    patch90_target_acquisition = _patch90_target_acquisition(root)
    patch91_inverse_target_acquisition = _patch91_inverse_target_acquisition(root)
    patch92_descriptor_landing_learnability = _patch92_descriptor_landing_learnability(root)
    patch93_learned_target_acquisition = _patch93_learned_target_acquisition(root)
    patch94_learned_archive_gain = _patch94_learned_archive_gain(root)
    patch94_learned_archive_gain_b72 = _patch94_learned_archive_gain_b72(root)
    patch100_official_response_surrogate_b72 = _patch100_official_response_surrogate_b72(root)
    patch80_pvoi_gated = _patch80_pvoi_gated(root)
    patch113_marvel_policy_injection = _patch113_marvel_policy_injection(root)
    patch114_marvel_policy_distillation = _patch114_marvel_policy_distillation(root)
    patch115_marvel_guarded_distillation = _patch115_marvel_guarded_distillation(root)
    semantic_checks["patch69_action_labeled_telemetry_ok"] = bool(patch69_action_labels["ok"])
    semantic_checks["patch70_tracker_dataset_ok"] = bool(patch70_dataset["ok"])
    semantic_checks["patch71_tracker_imitation_ok"] = bool(patch71_imitation["ok"])
    semantic_checks["patch72_tracker_imitation_error_audit_ok"] = bool(patch72_imitation_error_audit["ok"])
    semantic_checks["patch73_early_dense_tracker_dataset_ok"] = bool(patch73_early_dense_dataset["ok"])
    semantic_checks["patch74_tracker_imitation_progress_ok"] = bool(patch74_imitation_progress["ok"])
    semantic_checks["patch75_tracker_shadow_inference_ok"] = bool(patch75_tracker_shadow["ok"])
    semantic_checks["patch76_guarded_tracker_control_ok"] = bool(patch76_guarded_tracker["ok"])
    semantic_checks["patch77_guarded_tracker_robustness_ok"] = bool(
        patch77_guarded_tracker_robustness["ok"]
    )
    semantic_checks["patch78_guarded_tracker_collective_ok"] = bool(
        patch78_guarded_tracker_collective["ok"]
    )
    semantic_checks["patch116_guarded_tracker_robustness_ok"] = bool(
        patch116_guarded_tracker_robustness["ok"]
    )
    semantic_checks["patch79_theory_hardening_ok"] = bool(patch79_theory_hardening["ok"])
    semantic_checks["patch117_theory_closure_ok"] = bool(patch117_theory_closure["ok"])
    semantic_checks["patch118_descriptor_validity_ok"] = bool(patch118_descriptor_validity["ok"])
    semantic_checks["patch119_pvoi_term_ablation_ok"] = bool(patch119_pvoi_term_ablation["ok"])
    semantic_checks["patch120_active_pvoi_response_ok"] = bool(patch120_active_pvoi_response["ok"])
    semantic_checks["patch121_active_pvoi_quality_guard_ok"] = bool(
        patch121_active_pvoi_quality_guard["ok"]
    )
    semantic_checks["patch122_posterior_gap_active_pvoi_ok"] = bool(
        patch122_posterior_gap_active_pvoi["ok"]
    )
    semantic_checks["patch123_feasible_posterior_gap_ok"] = bool(
        patch123_feasible_posterior_gap["ok"]
    )
    semantic_checks["patch124_inverse_feasible_posterior_gap_ok"] = bool(
        patch124_inverse_feasible_posterior_gap["ok"]
    )
    semantic_checks["patch125_coverage_gated_inverse_pvoi_ok"] = bool(
        patch125_coverage_gated_inverse_pvoi["ok"]
    )
    semantic_checks["patch126_quality_preserving_coverage_gated_inverse_pvoi_ok"] = bool(
        patch126_quality_preserving_coverage_gated_inverse_pvoi["ok"]
    )
    semantic_checks["patch127_cell_pareto_nodegrade_ok"] = bool(
        patch127_cell_pareto_nodegrade["ok"]
    )
    semantic_checks["patch128_learned_descriptor_pivot_ok"] = bool(
        patch128_learned_descriptor_pivot["ok"]
    )
    semantic_checks["patch129_learned_descriptor_encoder_smoke_ok"] = bool(
        patch129_learned_descriptor_encoder_smoke["ok"]
    )
    semantic_checks["patch130_larger_learned_descriptor_audit_ok"] = bool(
        patch130_larger_learned_descriptor_audit["ok"]
    )
    semantic_checks["patch131_landing_aware_learned_descriptor_ok"] = bool(
        patch131_landing_aware_learned_descriptor["ok"]
    )
    semantic_checks["patch132_hierarchical_learned_descriptor_ok"] = bool(
        patch132_hierarchical_learned_descriptor["ok"]
    )
    semantic_checks["patch133_runtime_communication_telemetry_ok"] = bool(
        patch133_runtime_communication_telemetry["ok"]
    )
    semantic_checks["patch134_telemetry_learned_descriptor_ok"] = bool(
        patch134_telemetry_learned_descriptor["ok"]
    )
    semantic_checks["patch135_guarded_learned_descriptor_shadow_ok"] = bool(
        patch135_guarded_learned_descriptor_shadow["ok"]
    )
    semantic_checks["patch136_soft_archive_shadow_ok"] = bool(
        patch136_soft_archive_shadow["ok"]
    )
    semantic_checks["patch137_descriptor_prediction_repair_shadow_ok"] = bool(
        patch137_descriptor_prediction_repair_shadow["ok"]
    )
    semantic_checks["patch138_inverse_proposal_support_shadow_ok"] = bool(
        patch138_inverse_proposal_support_shadow["ok"]
    )
    semantic_checks["patch139_inverse_landing_official_b36_ok"] = bool(
        patch139_inverse_landing_official_b36["ok"]
    )
    semantic_checks["patch140_quality_split_official_b36_ok"] = bool(
        patch140_quality_split_official_b36["ok"]
    )
    semantic_checks["patch141_quality_veto_official_b36_ok"] = bool(
        patch141_quality_veto_official_b36["ok"]
    )
    semantic_checks["patch142_elite_replay_official_b36_ok"] = bool(
        patch142_elite_replay_official_b36["ok"]
    )
    semantic_checks["patch143_isaaclab_aerial_scene_assets_ok"] = bool(
        patch143_isaaclab_aerial_scene_assets["ok"]
    )
    semantic_checks["patch81_coverage_portfolio_ok"] = bool(patch81_coverage_portfolio["ok"])
    semantic_checks["patch82_portfolio_component_attribution_ok"] = bool(
        patch82_portfolio_component_attribution["ok"]
    )
    semantic_checks["patch83_adaptive_portfolio_ok"] = bool(patch83_adaptive_portfolio["ok"])
    semantic_checks["patch84_strict_adaptive_portfolio_ok"] = bool(
        patch84_strict_adaptive_portfolio["ok"]
    )
    semantic_checks["patch85_soft_split_adaptive_portfolio_ok"] = bool(
        patch85_soft_split_adaptive_portfolio["ok"]
    )
    semantic_checks["patch86_region_gain_adaptive_portfolio_ok"] = bool(
        patch86_region_gain_adaptive_portfolio["ok"]
    )
    semantic_checks["patch87_region_frontier_adaptive_portfolio_ok"] = bool(
        patch87_region_frontier_adaptive_portfolio["ok"]
    )
    semantic_checks["patch88_descriptor_steering_error_ok"] = bool(
        patch88_descriptor_steering_error["ok"]
    )
    semantic_checks["patch89_prescreen_adaptive_portfolio_ok"] = bool(
        patch89_prescreen_adaptive_portfolio["ok"]
    )
    semantic_checks["patch90_target_acquisition_ok"] = bool(patch90_target_acquisition["ok"])
    semantic_checks["patch91_inverse_target_acquisition_ok"] = bool(
        patch91_inverse_target_acquisition["ok"]
    )
    semantic_checks["patch92_descriptor_landing_learnability_ok"] = bool(
        patch92_descriptor_landing_learnability["ok"]
    )
    semantic_checks["patch93_learned_target_acquisition_ok"] = bool(
        patch93_learned_target_acquisition["ok"]
    )
    semantic_checks["patch94_learned_archive_gain_ok"] = bool(
        patch94_learned_archive_gain["ok"]
    )
    semantic_checks["patch94_learned_archive_gain_b72_ok"] = bool(
        patch94_learned_archive_gain_b72["ok"]
    )
    semantic_checks["patch100_official_response_surrogate_b72_ok"] = bool(
        patch100_official_response_surrogate_b72["ok"]
    )
    semantic_checks["patch80_pvoi_gated_ok"] = bool(patch80_pvoi_gated["ok"])
    semantic_checks["patch113_marvel_policy_injection_ok"] = bool(
        patch113_marvel_policy_injection["ok"]
    )
    semantic_checks["patch114_marvel_policy_distillation_ok"] = bool(
        patch114_marvel_policy_distillation["ok"]
    )
    semantic_checks["patch115_marvel_guarded_distillation_ok"] = bool(
        patch115_marvel_guarded_distillation["ok"]
    )
    report = {
        "schema": "md_qd_swarm_plan_audit_v87",
        "root": str(root),
        "file_checks": file_checks,
        "artifact_checks": artifact_checks,
        "text_checks": text_checks,
        "semantic_checks": semantic_checks,
        "patch69_action_labels": patch69_action_labels,
        "patch70_tracker_dataset": patch70_dataset,
        "patch71_tracker_imitation": patch71_imitation,
        "patch72_tracker_imitation_error_audit": patch72_imitation_error_audit,
        "patch73_early_dense_tracker_dataset": patch73_early_dense_dataset,
        "patch74_tracker_imitation_progress": patch74_imitation_progress,
        "patch75_tracker_shadow_inference": patch75_tracker_shadow,
        "patch76_guarded_tracker_control": patch76_guarded_tracker,
        "patch77_guarded_tracker_robustness": patch77_guarded_tracker_robustness,
        "patch78_guarded_tracker_collective": patch78_guarded_tracker_collective,
        "patch116_guarded_tracker_robustness": patch116_guarded_tracker_robustness,
        "patch79_theory_hardening": patch79_theory_hardening,
        "patch117_theory_closure": patch117_theory_closure,
        "patch118_descriptor_validity": patch118_descriptor_validity,
        "patch119_pvoi_term_ablation": patch119_pvoi_term_ablation,
        "patch120_active_pvoi_response": patch120_active_pvoi_response,
        "patch121_active_pvoi_quality_guard": patch121_active_pvoi_quality_guard,
        "patch122_posterior_gap_active_pvoi": patch122_posterior_gap_active_pvoi,
        "patch123_feasible_posterior_gap": patch123_feasible_posterior_gap,
        "patch124_inverse_feasible_posterior_gap": patch124_inverse_feasible_posterior_gap,
        "patch125_coverage_gated_inverse_pvoi": patch125_coverage_gated_inverse_pvoi,
        "patch126_quality_preserving_coverage_gated_inverse_pvoi": patch126_quality_preserving_coverage_gated_inverse_pvoi,
        "patch127_cell_pareto_nodegrade": patch127_cell_pareto_nodegrade,
        "patch128_learned_descriptor_pivot": patch128_learned_descriptor_pivot,
        "patch129_learned_descriptor_encoder_smoke": patch129_learned_descriptor_encoder_smoke,
        "patch130_larger_learned_descriptor_audit": patch130_larger_learned_descriptor_audit,
        "patch131_landing_aware_learned_descriptor": patch131_landing_aware_learned_descriptor,
        "patch132_hierarchical_learned_descriptor": patch132_hierarchical_learned_descriptor,
        "patch133_runtime_communication_telemetry": patch133_runtime_communication_telemetry,
        "patch134_telemetry_learned_descriptor": patch134_telemetry_learned_descriptor,
        "patch135_guarded_learned_descriptor_shadow": patch135_guarded_learned_descriptor_shadow,
        "patch136_soft_archive_shadow": patch136_soft_archive_shadow,
        "patch137_descriptor_prediction_repair_shadow": patch137_descriptor_prediction_repair_shadow,
        "patch138_inverse_proposal_support_shadow": patch138_inverse_proposal_support_shadow,
        "patch139_inverse_landing_official_b36": patch139_inverse_landing_official_b36,
        "patch140_quality_split_official_b36": patch140_quality_split_official_b36,
        "patch141_quality_veto_official_b36": patch141_quality_veto_official_b36,
        "patch142_elite_replay_official_b36": patch142_elite_replay_official_b36,
        "patch143_isaaclab_aerial_scene_assets": patch143_isaaclab_aerial_scene_assets,
        "patch81_coverage_portfolio": patch81_coverage_portfolio,
        "patch82_portfolio_component_attribution": patch82_portfolio_component_attribution,
        "patch83_adaptive_portfolio": patch83_adaptive_portfolio,
        "patch84_strict_adaptive_portfolio": patch84_strict_adaptive_portfolio,
        "patch85_soft_split_adaptive_portfolio": patch85_soft_split_adaptive_portfolio,
        "patch86_region_gain_adaptive_portfolio": patch86_region_gain_adaptive_portfolio,
        "patch87_region_frontier_adaptive_portfolio": patch87_region_frontier_adaptive_portfolio,
        "patch88_descriptor_steering_error": patch88_descriptor_steering_error,
        "patch89_prescreen_adaptive_portfolio": patch89_prescreen_adaptive_portfolio,
        "patch90_target_acquisition": patch90_target_acquisition,
        "patch91_inverse_target_acquisition": patch91_inverse_target_acquisition,
        "patch92_descriptor_landing_learnability": patch92_descriptor_landing_learnability,
        "patch93_learned_target_acquisition": patch93_learned_target_acquisition,
        "patch94_learned_archive_gain": patch94_learned_archive_gain,
        "patch94_learned_archive_gain_b72": patch94_learned_archive_gain_b72,
        "patch100_official_response_surrogate_b72": patch100_official_response_surrogate_b72,
        "patch80_pvoi_gated": patch80_pvoi_gated,
        "patch113_marvel_policy_injection": patch113_marvel_policy_injection,
        "patch114_marvel_policy_distillation": patch114_marvel_policy_distillation,
        "patch115_marvel_guarded_distillation": patch115_marvel_guarded_distillation,
        "overall_smoke_complete": bool(
            semantic_checks["all_required_files_present"]
            and semantic_checks["gpu_cuda_ready"]
            and semantic_checks["all_smoke_artifacts_present"]
            and semantic_checks["plan_text_clean"]
            and semantic_checks["patch69_action_labeled_telemetry_ok"]
            and semantic_checks["patch70_tracker_dataset_ok"]
            and semantic_checks["patch71_tracker_imitation_ok"]
            and semantic_checks["patch72_tracker_imitation_error_audit_ok"]
            and semantic_checks["patch73_early_dense_tracker_dataset_ok"]
            and semantic_checks["patch74_tracker_imitation_progress_ok"]
            and semantic_checks["patch75_tracker_shadow_inference_ok"]
            and semantic_checks["patch76_guarded_tracker_control_ok"]
            and semantic_checks["patch77_guarded_tracker_robustness_ok"]
            and semantic_checks["patch78_guarded_tracker_collective_ok"]
            and semantic_checks["patch116_guarded_tracker_robustness_ok"]
            and semantic_checks["patch79_theory_hardening_ok"]
            and semantic_checks["patch117_theory_closure_ok"]
            and semantic_checks["patch118_descriptor_validity_ok"]
            and semantic_checks["patch119_pvoi_term_ablation_ok"]
            and semantic_checks["patch120_active_pvoi_response_ok"]
            and semantic_checks["patch121_active_pvoi_quality_guard_ok"]
            and semantic_checks["patch122_posterior_gap_active_pvoi_ok"]
            and semantic_checks["patch123_feasible_posterior_gap_ok"]
            and semantic_checks["patch124_inverse_feasible_posterior_gap_ok"]
            and semantic_checks["patch125_coverage_gated_inverse_pvoi_ok"]
            and semantic_checks["patch126_quality_preserving_coverage_gated_inverse_pvoi_ok"]
            and semantic_checks["patch127_cell_pareto_nodegrade_ok"]
            and semantic_checks["patch128_learned_descriptor_pivot_ok"]
            and semantic_checks["patch129_learned_descriptor_encoder_smoke_ok"]
            and semantic_checks["patch130_larger_learned_descriptor_audit_ok"]
            and semantic_checks["patch131_landing_aware_learned_descriptor_ok"]
            and semantic_checks["patch132_hierarchical_learned_descriptor_ok"]
            and semantic_checks["patch133_runtime_communication_telemetry_ok"]
            and semantic_checks["patch134_telemetry_learned_descriptor_ok"]
            and semantic_checks["patch135_guarded_learned_descriptor_shadow_ok"]
            and semantic_checks["patch136_soft_archive_shadow_ok"]
            and semantic_checks["patch137_descriptor_prediction_repair_shadow_ok"]
            and semantic_checks["patch138_inverse_proposal_support_shadow_ok"]
            and semantic_checks["patch139_inverse_landing_official_b36_ok"]
            and semantic_checks["patch140_quality_split_official_b36_ok"]
            and semantic_checks["patch141_quality_veto_official_b36_ok"]
            and semantic_checks["patch142_elite_replay_official_b36_ok"]
            and semantic_checks["patch143_isaaclab_aerial_scene_assets_ok"]
            and semantic_checks["patch81_coverage_portfolio_ok"]
            and semantic_checks["patch82_portfolio_component_attribution_ok"]
            and semantic_checks["patch83_adaptive_portfolio_ok"]
            and semantic_checks["patch84_strict_adaptive_portfolio_ok"]
            and semantic_checks["patch85_soft_split_adaptive_portfolio_ok"]
            and semantic_checks["patch86_region_gain_adaptive_portfolio_ok"]
            and semantic_checks["patch87_region_frontier_adaptive_portfolio_ok"]
            and semantic_checks["patch88_descriptor_steering_error_ok"]
            and semantic_checks["patch89_prescreen_adaptive_portfolio_ok"]
            and semantic_checks["patch90_target_acquisition_ok"]
            and semantic_checks["patch91_inverse_target_acquisition_ok"]
            and semantic_checks["patch92_descriptor_landing_learnability_ok"]
            and semantic_checks["patch93_learned_target_acquisition_ok"]
            and semantic_checks["patch94_learned_archive_gain_ok"]
            and semantic_checks["patch94_learned_archive_gain_b72_ok"]
            and semantic_checks["patch100_official_response_surrogate_b72_ok"]
            and semantic_checks["patch80_pvoi_gated_ok"]
            and semantic_checks["patch113_marvel_policy_injection_ok"]
            and semantic_checks["patch114_marvel_policy_distillation_ok"]
            and semantic_checks["patch115_marvel_guarded_distillation_ok"]
        ),
        "limits": [
            "Formal-scale executable experiments are present, including multi-seed outer search and CUDA inner training.",
            "MARVEL official TestWorker smoke, MARVEL selected-candidate official parameter bridge, Patch113 candidate-specific policy-object injection smoke, Patch114 MARVEL-compatible PolicyNet distillation smoke, Patch115 guarded MARVEL distillation matrix, SAREnv official DatasetLoader/PathEvaluator smoke, SAREnv selected-candidate official bridge, and a small per-candidate official SAREnv outer-loop probe are verified.",
            "Most formal MD-QD outer-loop matrices still use local deterministic/rollout adapters; the SAREnv official outer-loop route is now staged to budget 72 for scout-refine pop16, random, pymoo, and pyribs baselines, but it is still not the full formal matrix.",
            "IsaacSim headless USD stage export, policy replay, dynamic rigid-body proxy replay, Patch51 cf2x Multirotor actuator smoke, Patch52 thrust envelope, Patch53 hand-coded hover-like feedback smoke, Patch54 lateral-feedback hover-like smoke, Patch55 waypoint bridge smoke, Patch56 two-agent policy trajectory bridge smoke, Patch57 six-cf2x multiagent policy trajectory bridge smoke, Patch58 dense rescue pairwise-separation smoke, Patch59 dense formation cross-mission trajectory bridge smoke, Patch60 online rescue high-level policy command bridge smoke, Patch61 online formation high-level policy command bridge smoke, Patch62 slow-timing online rescue command bridge smoke, Patch63 slow-timing online formation command bridge smoke, Patch64 mid-timing online formation command bridge smoke, Patch65 mid-timing online rescue command bridge smoke, Patch66 cf2x timing-sweep summary, Patch67 low-level tracker telemetry, Patch68 telemetry summary/figure, Patch69 action-labeled tracker telemetry, Patch70 supervised tracker dataset export, Patch71 GPU tracker-imitation smoke, Patch72 imitation-error audit, Patch73 early-dense telemetry dataset expansion, Patch74 balanced-split imitation progress, Patch75 online tracker shadow inference, Patch76 guarded residual tracker assistance, Patch77 guarded robustness diagnostics, Patch78 collective-preserving guarded residuals, and Patch116 long-horizon four-seed-per-mission guarded robustness audit are verified; learned hover control and rotor-level task training remain simulator extension points.",
            "Local scaffold baselines must be separated from vetted backends such as pymoo and pyribs.",
            "Patch27 upgrades the local Torch learner to a centralized-critic MAPPO bridge and wires policy genes into training. Patch28 stabilizes that bridge on the local rescue/formation probe with conservative critic settings and best-checkpoint selection, but it is still not a final rotor-level MAPPO/FPO/ReinFlow result.",
            "Patch29 verifies selected Patch28 checkpoints in high-level IsaacSim replay and cf2x video rendering, while dynamic rigid-body proxy replay still exposes a sim-to-dynamics gap with collisions.",
            "Patch30 rejects blunt dynamics penalties and smoothing as the default fix. Patch31 adds auditable dynamic checkpoint selection, improves rescue collisions, and still leaves formation dynamics unresolved.",
            "Patch32 shows that simply strengthening the high-level velocity-controller proxy is not enough to repair formation; policy-level dynamic safety or articulated quadrotor control remains necessary.",
            "Patch33-Patch39 add collision-source diagnosis, robust dynamic checkpoint selection, predictive safety filtering, and initial-spacing repair. Patch39 verifies zero-collision rigid-body proxy formation replays on tested seeds, but progress remains low and the result is not rotor-level quadrotor simulation.",
            "Patch20 shows naive official-feedback offspring generation collapses diversity; official feedback should remain constrained to promotion/calibration or region-local operator credit.",
            "Patch40 upgrades the paper theory to Descriptor-Conditioned Multi-Fidelity QD with high-fidelity archive regret, PVOI-style active promotion, archive entropy diagnostics, and the Safe Feedback Principle.",
            "Patch79 hardens that theory with explicit assumptions, a guiding promotion-regret bound, descriptor-conditioned estimator error, archive-aware acquisition, and coverage-gated feedback checks in the manuscript and paper notes.",
            "Patch117 sharpens the theory into a reviewer-facing algorithmic contract: novelty boundaries versus QED/SAIL/BOP-Elites/PGA-MAP-Elites, sparse descriptor-cell fidelity-gap estimation, regret-derived PVOI, weakened SAR detection assumptions, descriptor validity checks, operator-credit closure, and a minimum experiment matrix.",
            "Patch118 makes the descriptor-validity part of that contract executable on Patch100 official-driver records. It reports occupancy, mutual information/rank correlations, descriptor ablations, cell consistency, and descriptor-conditioned fidelity-gap/ranking reversal diagnostics. The result is partial evidence with ablation caveats, not proof that the four hand-designed descriptors are optimal.",
            "Patch128 adopts learned descriptors only as a gated research direction: the offline latent proxy substantially improves official-score calibration, but legacy trajectory coverage is zero and ranking reversal worsens, so it must not replace the online archive until trajectory-backed encoders pass calibration, landing, entropy, and Regret_QD gates.",
            "Patch129 trains the first CUDA learned-descriptor encoder smoke on new trajectory-backed SAREnv/MARVEL records. It validates the training path and keeps the latent archive non-collapsed, but the sample is too small and ranking reversal remains nonzero, so the encoder is not an online archive replacement.",
            "Patch130 scales learned-descriptor evidence to a SAREnv+MARVEL b72 trajectory-backed collection. It strengthens official-score calibration and non-collapsed latent coverage, but learned-cell landing remains weaker than the old 4D descriptor cells, so archive replacement is still blocked pending landing/control-aware representation or inverse proposal support.",
            "Patch131 tests landing-aware learned descriptors with CUDA two-view behavior/gene encoders over four latent-cell variants. It improves the evidence contract but no variant passes all shadow gates; fine cells help calibration/ranking while coarse cells help controllability, so the next method should be hierarchical rather than another scalar-weight tune.",
            "Patch132 tests that hierarchical design directly. A very coarse c6 proposal layer recovers old-descriptor-level landing, but fine-layer ranking reversal remains above the gate and no measured packet/message telemetry exists, so learned descriptors still cannot replace the online archive without inverse proposal support and outer-loop Regret_QD evidence.",
            "Patch133 replaces local SAREnv/MARVEL fallback communication_load with measured runtime communication telemetry and keeps the old topology-gene formula as communication_gene_profile_load. This closes the local descriptor-measurement gap, but external official evaluators still need their own packet-level instrumentation before official packet claims.",
            "Patch134 trains a CUDA telemetry-backed learned descriptor with trajectory and measured local communication fields. It improves coarse learned-cell controllability and official-score calibration, but fine learned-cell landing is zero and ranking reversal is above the gate, so it remains Phase-A shadow evidence rather than an online archive replacement.",
            "Patch135 tests Patch134 coarse learned cells as a guarded official-driver budget-allocation shadow. The guard fails because the selector beats internal ablations but does not beat shadow random or actual random on observable high-fidelity Regret_QD, so learned descriptors must stay out of generation/archive replacement until a soft or continuous archive shadow passes a no-degrade gate.",
            "Patch136 tests that soft/continuous archive idea retrospectively. Realized-behavior soft coverage lowers observable Regret_QD as an upper-bound diagnostic, but the deployable gene-predicted soft selector is worse than shadow random, actual random, and Patch135 guarded selection while reducing entropy; soft archives remain shadow diagnostics until descriptor landing prediction is repaired.",
            "Patch137 repairs seed-held-out gene-to-realized descriptor prediction and improves over shadow random, Patch135, and Patch136 predicted-soft selection, but it still loses to actual random and reduces archive entropy. It is evidence for inverse proposal generation or larger landing-data collection, not for online soft-archive adoption.",
            "Patch138 shows that descriptor-local inverse prototype support exists in the held-out official-driver pools and the realized-support oracle reaches the archive upper bound, but the deployable prototype ranker still loses to actual random. The next step is actual inverse/landing-aware proposal generation or larger landing-data collection, not scalar ranker tuning.",
            "Patch139 turns inverse/landing-aware support into actual online proposal generation and beats random on the five-seed observable high-fidelity archive-regret audit, mostly through lower coverage regret. It is still not a standalone default because the stricter core comparison shows worse cell-quality regret than Patch120 active-PVOI.",
            "Patch140 tests a simple coverage/quality branch split and rejects it: it loses to random in the five-seed regret audit and loses to Patch120, Patch139, and random in the core three-seed comparison. Future work should not tune this scalar gate; it needs descriptor-local quality vetoes, stronger proposal models, or more trajectory-backed landing data.",
            "Patch119 makes the PVOI-term critique executable as a saved-bank mechanism audit. It finds archive gain, uncertainty reduction, and ranking regret active in Patch103 banks, while descriptor novelty, point quality, and official response are redundant under the current weighting; this is negative evidence against overclaiming hand-weighted PVOI.",
            "Patch41 makes high-fidelity archive regret auditable with an observable-union proxy over official-driver candidate pools; current small-budget evidence still favors random.",
            "Patch42 expands the SAREnv official-driver outer-loop probe to 5 seeds x 36 evaluations; random still leads on official-driver QD-score, official likelihood, and observable archive regret, while MD-QD leads best victim rate only.",
            "Patch45 scout-refine pop16 is the best current official-driver MD-QD variant and narrows the archive-regret gap, but random still has lower observable regret; Patch46 balanced scout-refine is rejected as a default.",
            "Patch47 scales scout-refine pop16 to budget 72 and produces the first staged official-driver result where MD-QD has lower observable archive regret than random, while best official likelihood and cell-quality regret still favor random.",
            "Patch48 adds vetted pymoo and pyribs rows to the same budget-72 official-driver setting. MD-QD has the lowest observable archive regret, cells, and QD-score, while pymoo baselines are stronger on official likelihood/victim/area metrics.",
            "Patch49 rejects descriptor-local PVOI generation feedback as a default because it worsens archive behavior in budget-36 official-driver probes.",
            "Patch50 adds a fixed-budget MD-QD plus AGE2 portfolio. It reduces the seven-way observable archive regret and improves official point-quality at budget 72, with a small average coverage cost versus pure MD-QD scout-refine.",
            "Patch81 tests a higher-MD-QD-fraction coverage portfolio. It improves best official likelihood but worsens QD-score, mean/quality-selected likelihood, and observable archive regret versus Patch50, so it is rejected as a default and kept only as a point-quality diagnostic.",
            "Patch82 attributes Patch50/Patch81 fixed-portfolio elites to MD-QD and AGE2 components. It confirms that the higher-MD-QD Patch81 split weakens AGE2 unique-cell and elite-replacement contributions, so the next portfolio should adapt to descriptor-cell archive gain rather than use a fixed ratio.",
            "Patch83 implements a descriptor-cell archive-gain adaptive portfolio. It improves budget-72 cells, QD-score, quality-selected likelihood, and observable archive regret versus Patch50/Patch81, but it does not improve mean likelihood or mean area versus Patch50.",
            "Patch84 stress-tests a stricter adaptive portfolio stop branch. It triggers both MD-QD stop and AGE2 continue decisions, but worsens archive objective metrics versus Patch83, so it is rejected as the default and kept as a diagnostic.",
            "Patch85 softens the strict stop branch by splitting weak-positive continuation budget between MD-QD and AGE2. It slightly improves Patch84 archive behavior but still trails Patch83/Patch50 on archive regret, so it remains diagnostic.",
            "Patch86 tests descriptor-region-gain continuation. It is executable and improves some mean point metrics, but it hurts archive cells, QD-score, quality-selected likelihood, and observable archive regret versus Patch83, so it is rejected as a default.",
            "Patch87 tests frontier-guarded region continuation. It improves some point metrics relative to Patch86, but selected-frontier target hit rate is zero in recorded metadata and archive regret remains worse than Patch83/Patch50, so the next step is descriptor steering-error diagnosis rather than threshold tuning.",
            "Patch88 audits that descriptor steering-error diagnosis over Patch86/Patch87 metadata. It finds Patch86 target-hit/update rates of 0.625/0.25 and Patch87 selected-frontier hit/update rates of 0.0/0.25, motivating cheap pre-screening or inverse-descriptor proposals before official evaluation.",
            "Patch89 tests cheap descriptor pre-screening before official region-continuation evaluation. It improves some steering/update diagnostics, especially region-gain archive-update rate, but worsens cells, QD-score, and observable Regret_QD versus Patch83, so Patch83 remains the default.",
            "Patch90 tests missing-frontier-cell acquisition before pre-screening. It slightly improves best official likelihood at budget 36 but worsens cells, QD-score, and observable Regret_QD, with zero target-hit and pre-screen predicted-hit rates, so it is rejected as a default and not scaled to budget 72.",
            "Patch91 tests a kNN inverse descriptor-to-gene proposal before the same target-acquisition pre-screen. It does not solve target landing: target-hit remains zero, archive-update rate drops, and observable Regret_QD worsens versus Patch90/random, so it is rejected as a default and not scaled to budget 72.",
            "Patch92 audits descriptor-cell landing learnability offline. ExtraTrees descriptor regression strongly beats kNN and majority baselines under patch-family grouped holdout, so it is kept as learnability evidence for a guarded learned ranker, not as an optimizer result.",
            "Patch93 tests that guarded learned target-acquisition ranker online at budget 36. It improves archive regret versus Patch90/Patch91 but still trails random and Patch80 gated-PVOI, with zero target/frontier hits, so it is rejected as a default and not scaled to budget 72.",
            "Patch80 tests a coverage-gated PVOI generation repair and rejects it as a default at budget 36 because random remains better on archive cells, QD-score, best official likelihood, best victim rate, and observable archive regret.",
            "Patch99 audits official-response learnability on recent official-driver records. Grouped-holdout ExtraTrees prediction strongly beats a train-mean baseline for official likelihood and quality, which justifies a guarded online response-surrogate acquisition test but not replacing the official evaluator.",
            "Patch100 tests that learned official-response surrogate online at budget 36 and budget 72. At budget 72 it supersedes Patch94 on observable SAREnv official-driver archive regret and repairs the quality-selected likelihood caveat, but it still does not dominate Patch94 on best likelihood, mean likelihood, or mean area, and target/frontier descriptor hit rates remain zero.",
            "Patch51 loads the local cf2x.usd as an IsaacLab Multirotor, matches m1_prop/m2_prop/m3_prop/m4_prop as thrust actuators, and exports a smoke USD. It is rotor-level actuator wiring evidence, not hover, learned control, or task training.",
            "Patch52 runs a vectorized cf2x Multirotor constant-thrust envelope. It brackets near-hover collective thrust but still shows horizontal drift, so it is dynamics calibration evidence rather than hover control.",
            "Patch53 adds a hand-coded hover_pd altitude plus attitude/lateral feedback smoke. The low-sweep best case is 0.075 N/rotor with low horizontal drift and small roll/pitch, but residual z error and vertical velocity mean it is not learned control, final hover, policy inference, or rotor-level task training.",
            "Patch54 adds lateral position/velocity feedback to the hand-coded hover_pd controller. The tuned 640-step 0.070 N/rotor smoke has low vertical error, low horizontal drift, and low final z velocity, but it is still a hand-coded single-asset controller smoke rather than learned hover or task training.",
            "Patch55 turns the controller into a minimal waypoint bridge for future policy inference by tracking a +0.30 m x/y target shift with two cf2x instances. It is command tracking evidence, not learned policy inference or a mission task.",
            "Patch56 consumes a saved high-level policy replay trajectory, scales two agent xy tracks into cf2x waypoint commands, and tracks them with centimeter-level final xy target error and near-zero final vertical drift. It is a policy trajectory bridge, not a learned rotor-level policy.",
            "Patch57 extends the same policy replay trajectory bridge to all six saved agents and six cf2x Multirotor instances. It is multi-UAV rotor-level command bridge evidence with centimeter-level final target tracking and millimeter-scale vertical drift, but it is still hand-coded rotor tracking rather than learned rotor-level policy inference or task training.",
            "Patch58 adds spawn-spacing control plus root/target pairwise separation summaries, then reruns the six-cf2x bridge at 0.65 m spacing. It shows dense multiagent command tracking with about 0.599 m minimum root xy separation, but it is still not learned interaction-aware swarm control.",
            "Patch59 reruns the dense six-cf2x bridge on the Patch28 formation_passage_3d_lite replay over the full 87-frame trajectory. It adds cross-mission formation command-tracking evidence with about 0.638 m minimum root xy separation, but it is still a hand-coded command bridge rather than learned rotor-level task control.",
            "Patch60 generates high-level rescue commands online from a Patch28 checkpoint inside the cf2x bridge command, then tracks them with six dense cf2x Multirotor instances. It is learned high-level command evidence, but the low-level rotor tracker remains hand-coded.",
            "Patch61 generates high-level formation commands online from a Patch28 checkpoint inside the cf2x bridge command, then tracks the 81-frame trajectory with six dense cf2x Multirotor instances. The online rollout succeeds with about 0.980 coverage and the final xy tracking error is about 0.0038-0.0042 m, but the low-level rotor tracker remains hand-coded.",
            "Patch62 keeps the Patch60 rescue online rollout fixed but slows command timing to 50 steps/frame. The final xy tracking error improves to about 0.0081-0.0135 m with root xy separation at least about 0.5985 m, showing the bridge is sensitive to command bandwidth while still relying on a hand-coded low-level rotor tracker.",
            "Patch63 applies the same 50 steps/frame timing to the Patch61 formation online rollout. It reduces peak xy target error from about 0.122 m to about 0.108 m, but worsens final xy error from about 0.0038-0.0042 m to about 0.0052-0.0072 m, so it is kept as timing-sweep diagnosis rather than the default formation bridge.",
            "Patch64 tests an intermediate 42 steps/frame timing on the same Patch61 formation online rollout. It further reduces peak xy target error to about 0.1045 m and improves minimum root separation to about 0.6229 m, but worsens final xy error to about 0.0116-0.0138 m, so it is kept as a peak-error diagnostic rather than the default formation bridge.",
            "Patch65 tests the same intermediate 42 steps/frame timing on the Patch60/Patch62 rescue online rollout. Final xy error improves over the 35 steps/frame Patch60 setting but remains worse than the 50 steps/frame Patch62 setting, while minimum root separation improves to about 0.6262 m; it is kept as a rescue timing-sweep diagnostic rather than a new default.",
            "Patch66 summarizes the rescue and formation 35/42/50 steps-per-frame cf2x timing sweeps into JSON/CSV/Markdown. Rescue final and peak tracking favor 50 steps/frame, formation final tracking favors 35 steps/frame, and formation peak tracking plus separation favor 42 steps/frame.",
            "Patch67 adds sampled low-level tracker telemetry for the best rescue timing setting and the best final-convergence formation timing setting. The JSON time series report target xy error, z error, root velocity, and sampled pairwise separation, making future learned low-level tracker work auditable without changing the current claim that the low-level tracker is hand-coded.",
            "Patch68 converts Patch67 telemetry into a paper-facing summary, figure-ready CSV, and SVG time-series figure. It improves interpretability of the hand-coded tracker without changing the low-level-control claim.",
            "Patch69 reruns the rescue and formation tracker-telemetry bridge with action labels: per-env thrust target, applied thrust, and body-frame wrench target are now recorded in each telemetry sample. This creates a supervised low-level-tracker dataset source but remains hand-coded control evidence, not learned low-level control.",
            "Patch70 converts Patch69 action-labeled telemetry into JSONL/CSV/NPZ supervised dataset artifacts with 366 rows, 17 feature columns, 10 target-label columns, and 4 observed applied-thrust columns. It is dataset preparation only, not training.",
            "Patch71 trains a small CUDA MLP imitation smoke on the Patch70 dataset and saves a model plus validation predictions. It validates the data/training path but exposes holdout extrapolation risk, so it is not a deployed low-level controller.",
            "Patch72 expands the imitation report into a per-label error audit. The dominant validation error is wrench_fz_n, with the worst held-out sample at step 0/env 5, so the next data-collection step should target early transient thrust/wrench coverage.",
            "Patch73 collects early-dense rescue and formation tracker telemetry and exports a 1314-row dataset. The legacy step split performs worse because startup samples are mostly held out, so it is a useful split-diagnostic failure rather than an improvement.",
            "Patch74 adds a balanced deterministic split for dense telemetry and reduces held-out wrench_fz_n MAE to about 0.00137 with worst absolute error about 0.01476. It remains supervised imitation of hand-coded tracker labels, not closed-loop learned control.",
            "Patch75 runs the Patch74 tracker imitation model online as a shadow predictor in rescue and formation cf2x IsaacLab bridge runs. It verifies low online prediction error while preserving the critical caveat that hover_pd remains the controller and startup vertical-wrench transients remain the dominant residual.",
            "Patch76 rejects direct learned low-level takeover with loose guards and keeps only conservative residual-style blending over hover_pd. The selected guard is useful closed-loop assistance evidence, not a full learned low-level cf2x controller or rotor-level task-training result.",
            "Patch77 shows the selected Patch76 guard is executable on additional rollout seeds but seed-dependent; it worsens max z on all four added paired runs, so it must not be claimed as a robust learned low-level cf2x controller improvement over hover_pd.",
            "Patch78 projects learned thrust residuals to zero collective before blending, improving Patch77's max-z failure mode while retaining the limitation that the result is guarded residual assistance over hover_pd rather than independent learned low-level control.",
        ],
    }
    write_json(root / args.output, report)
    print(report)
    return 0 if report["overall_smoke_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
