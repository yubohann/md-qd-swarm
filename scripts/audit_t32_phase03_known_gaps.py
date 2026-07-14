"""Audit known Phase03 QD+RL gaps without running Isaac.

This script is intentionally conservative.  It prevents plan drift by reporting
whether the current repo still has the known pitfalls:
  - proxy teacher labels still drive candidate Actor training,
  - closed-loop return labels are framework-only,
  - candidate oracle upper-bound checks are not yet live forced rollouts,
  - heuristic-prior actor-critic is not yet implemented,
  - RoutePlanner and QD archive are not wired into the live runner,
  - dynamic decision traces are not yet mandatory live artifacts.

By default it exits 0 and writes a report.  Use --fail-on-open in CI/gates when
all listed gaps are expected to be closed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
METHOD = ROOT / "method" / "t32_qd_rl"
PLAN_DIR = ROOT / "T32_SPLIT_PLANS_2026-07-07"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


def _has(text: str, pattern: str) -> bool:
    return re.search(pattern, text, flags=re.MULTILINE) is not None


def _gap(name: str, *, open_: bool, evidence: list[str], required_fix: str) -> dict[str, Any]:
    return {
        "name": name,
        "status": "open" if open_ else "closed_or_not_detected",
        "open": bool(open_),
        "evidence": evidence,
        "required_fix": required_fix,
    }


def run_audit() -> dict[str, Any]:
    train = _read(SCRIPTS / "train_t32_descriptor_candidate_actor.py")
    builder = _read(SCRIPTS / "build_t32_candidate_action_dataset.py")
    live = _read(SCRIPTS / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py")
    contract = _read(SCRIPTS / "run_t32_phase03_candidate_actor_contract.ps1")
    forced_rollout = _read(SCRIPTS / "run_t32_phase03_forced_candidate_rollouts.ps1")
    label_builder = _read(SCRIPTS / "build_t32_closed_loop_return_labels_from_rows.py")
    merge = _read(SCRIPTS / "merge_t32_live_closed_loop_training_data.py")
    labels = _read(METHOD / "closed_loop_labels.py")
    oracle = _read(METHOD / "candidate_oracle.py")
    oracle_cli = _read(SCRIPTS / "evaluate_t32_candidate_oracle_upper_bound.py")
    archive = _read(METHOD / "qd_archive.py")
    theory = _read(METHOD / "theory_contracts.py")
    contracts = _read(METHOD / "contracts.py")
    framework_check = _read(SCRIPTS / "check_t32_qd_rl_framework_contract.py")
    integrity_audit = _read(SCRIPTS / "audit_t32_experiment_integrity.py")
    reuse_audit = _read(SCRIPTS / "audit_t32_reuse_equivalence.py")
    plan_audit = _read(SCRIPTS / "audit_t32_plan_full_consistency.py")
    plan03 = _read(PLAN_DIR / "03_RL_RECOVERY_AND_AUTHORITY_PLAN_2026-07-07.md")
    plan00 = _read(PLAN_DIR / "00_INDEX_AND_GLOBAL_RULES_2026-07-07.md")
    plan02 = _read(PLAN_DIR / "02_TARGET_MANIFEST_AND_AUDIT_PLAN_2026-07-07.md")
    plan05 = _read(PLAN_DIR / "05_MULTI_SEED_BENCHMARK_PLAN_2026-07-07.md")
    plan06 = _read(PLAN_DIR / "06_EXTERNAL_BASELINES_AND_FAMILY_BREAKDOWN_PLAN_2026-07-07.md")
    plan08 = _read(PLAN_DIR / "08_PITFALLS_STOP_RULES_AND_DEBUG_PROTOCOL_2026-07-07.md")
    plan09 = _read(PLAN_DIR / "09_QD_RL_CLOSURE_AND_CAUSALITY_PLAN_2026-07-09.md")
    plan11 = _read(PLAN_DIR / "11_TOPCONF_LABELS_RL_EFFECT_AND_EXECUTION_FLOW_2026-07-10.md")
    machine_contract = _read(PLAN_DIR / "T32_MACHINE_CONTRACT_2026-07-11.json")

    gaps = [
        _gap(
            "june_theory_contracts_not_in_code",
            open_=not all(
                token in theory + framework_check
                for token in (
                    "JUNE_THEORY_ASSET_SCHEMA",
                    "validate_june_theory_adoption",
                    "patch347_abstraction_layer_contract",
                    "extract_qd_corrected_archive",
                    "dico_style_descriptor_authority_scaling",
                    "def_marl_style_safety_budget",
                )
            ),
            evidence=["June theory assets must be represented as code-level contracts, not only plan prose"],
            required_fix="Keep theory_contracts.py and framework check wired; do not claim June theory adoption without live evidence fields.",
        ),
        _gap(
            "closed_loop_return_ranking_not_live_training",
            open_=not all(
                token in train
                for token in (
                    "closed_loop_return_labels_jsonl",
                    "closed_loop_return_score",
                    "L2_closed_loop_return_supervised_ranking",
                )
            ),
            evidence=["train_t32_descriptor_candidate_actor.py must expose an L2 closed-loop return ranking path"],
            required_fix="Add a training path that reads closed_loop_candidate_return_dataset_v1.jsonl and trains on return labels.",
        ),
        _gap(
            "legacy_proxy_teacher_training_still_present",
            open_=_has(train, r"label_action_index") and _has(train, r"\bteacher_scores\b"),
            evidence=["train_t32_descriptor_candidate_actor.py still reads label_action_index / teacher_scores"],
            required_fix="Rename/report legacy teacher_score as proxy_teacher_score and restrict it to L1 warm start.",
        ),
        _gap(
            "warm_start_claim_boundary_missing_or_weak",
            open_=not all(
                token in train
                for token in (
                    "C1_heuristic_warm_start",
                    "is_true_rl_actor_critic",
                    "allowed_claim",
                    "blocked_claims",
                )
            ),
            evidence=["warm-start training script must explicitly block RL/QD success claims"],
            required_fix="Training reports and checkpoints must say this is C1 warm-start unless closed-loop actor-critic is used.",
        ),
        _gap(
            "candidate_oracle_upper_bound_not_live",
            open_=(
                "evaluate_candidate_oracle_upper_bound" not in oracle
                or "evaluate_candidate_oracle_upper_bound" not in framework_check
                or "closed_loop_forced_candidate_labels_only" not in oracle_cli
                or (
                    "candidate_oracle_upper_bound" not in contract
                    and "candidate_oracle_gate.json" not in forced_rollout
                )
                or (
                    "forced" not in contract
                    and "--t32-candidate-action-selector\", \"forced\"" not in forced_rollout
                    and "--t32-candidate-action-selector forced" not in forced_rollout
                    and "-Selector \"forced\"" not in forced_rollout
                    and "$Selector -eq \"forced\"" not in forced_rollout
                    and "--t32-forced-candidate-action-index" not in forced_rollout
                )
            ),
            evidence=[
                "candidate oracle needs both method-layer check and live forced-candidate rollout artifact",
            ],
            required_fix="Run C2 forced top-K candidate oracle before actor-critic training; block retraining if oracle does not beat heuristic default.",
        ),
        _gap(
            "heuristic_prior_actor_critic_not_implemented",
            open_=(
                "true_rl_actor_critic\": True" not in train
                and "is_true_rl_actor_critic\": True" not in train
                and not (
                    _has(train, r"class\s+\w*Critic")
                    and (_has(train, r"\badvantage\b") or _has(train, r"\bq_target\b") or _has(train, r"\bQ\(s")
                )
            )),
            evidence=["train_t32_descriptor_candidate_actor.py is still a supervised selector unless critic/advantage targets appear"],
            required_fix="Implement heuristic-prior discrete actor-critic or keep the method name as warm-start / return-supervised selector.",
        ),
        _gap(
            "curriculum_gates_not_mechanical",
            open_=not all(token in (contract + framework_check) for token in ("C0", "C1", "C2", "C3", "C4", "C5", "C6")),
            evidence=["Phase03 C0-C6 curriculum is in plans but not fully enforced by runner/framework gates"],
            required_fix="Make C0 contract, C1 warm-start, C2 oracle, C3/C4 actor-critic, C5 QD closure, C6 validation gates mechanical.",
        ),
        _gap(
            "candidate_builder_uses_proxy_teacher_score",
            open_=_has(builder, r"\bteacher_score\s*=") and _has(builder, r"label_action_index"),
            evidence=["build_t32_candidate_action_dataset.py still builds label_action_index from teacher_score"],
            required_fix="Write proxy_teacher_score in artifacts and keep closed-loop return labels separate.",
        ),
        _gap(
            "candidate_pool_v2_default_prior_regression",
            open_=not all(
                token in (builder + live + train + labels + contracts)
                for token in (
                    "fixed_strong_default",
                    "heuristic_default_score",
                    "rl_opportunity_candidate",
                    "myopic_confusable_candidate",
                    "hard_negative_candidate",
                    "heuristic_prior_logit_source",
                    "min_opportunity_candidates",
                    "min_hard_negative_candidates",
                )
            ),
            evidence=[
                "Candidate pool v2 must not let actor-off or the Actor prior silently revert to full-pool heuristic_score max.",
                "Opportunity and myopic-confusable hard-negative candidates must be preserved for top-K forced labels and live/training exports.",
            ],
            required_fix=(
                "Keep actor-off on heuristic_default_score/fixed_strong_default, keep heuristic_score only as a candidate "
                "feature/proxy, and force top-K labels to include several rl_opportunity_candidate and hard-negative sources."
            ),
        ),
        _gap(
            "routeplanner_not_live_runner_backend",
            open_="RoutePlanner" not in live or "route_planner_name" not in live,
            evidence=["live runner does not visibly depend on RoutePlanner / route_planner_name"],
            required_fix="Wire RoutePlanner into live runner and emit route_planner_name/version/route_hash/executed_route_hash per decision.",
        ),
        _gap(
            "dijkstra_hash_legacy_gate_still_present",
            open_=_has(contract, r"dijkstra_path_hash")
            and not ("route_execution_ok" in contract and "route_hash" in contract and "executed_route_hash" in contract),
            evidence=["run_t32_phase03_candidate_actor_contract.ps1 still gates on dijkstra_path_hash"],
            required_fix="Gate on planner-agnostic route_hash/executed_route_hash, keep dijkstra_path_hash only as legacy alias.",
        ),
        _gap(
            "qd_archive_not_live_loop",
            open_="MinimalQDArchive" not in live and "QDEmitterConfig" not in live,
            evidence=["live runner does not import MinimalQDArchive / QDEmitterConfig"],
            required_fix="Wire desc_prime sampling and realized_descriptor archive update into the T32 rollout loop.",
        ),
        _gap(
            "extract_qd_corrected_archive_not_live",
            open_=(
                "container_depth" not in archive
                or "corrected_archive_summary" not in archive
                or "repeat_evaluation_count" not in archive
                or "search_archive_diagnostic_qd_score" not in archive
                or "corrected_qd_score" not in archive
                or "formal_quality_eligible" not in archive
                or "corrected_archive_summary" not in live
                or "corrected_archive_ready" not in live
                or "corrected_qd_score_formal_ready" not in live
            ),
            evidence=["Search QD-score must remain diagnostic; paper QD-score needs formal-quality, repeated-eval corrected elites in every occupied cell."],
            required_fix="Keep search_archive_diagnostic_qd_score separate and emit corrected_qd_score only from a complete formal-quality repeated-eval corrected archive.",
        ),
        _gap(
            "qd_primary_archive_budget_or_axis_gate_not_guarded",
            open_=not all(
                token in archive + machine_contract
                for token in (
                    "t32_qd_primary_archive_2d8_v1",
                    "axis_selection_unresolved_fail_closed",
                    "current_machine_contract_blocks_formal_archive_admission",
                    "train_side_sensitivity_diagnostic",
                    "archive_dense_cell_count_theoretical",
                )
            ),
            evidence=["The paper-primary target is 2D x 8 bins (64 cells), but its two axes must remain unresolved and formal admission blocked until causality, dynamic-range and quality-leakage audits pass. The existing 4D x 4-bin projection is sensitivity-only."],
            required_fix="Keep desc_prime 8D for policy conditioning; freeze two non-leaking realized-behavior axes only after the preregistered train-side audits, then bind the 2D x 8-bin archive and QD ask/repeat budget to the machine contract.",
        ),
        _gap(
            "patch347_abstraction_gate_not_live",
            open_=not all(
                token in live
                for token in (
                    "desc_prime_in_actor_conditioning",
                    "desc_prime_in_critic_or_q_function",
                    "actor_selected_high_level_candidate",
                    "route_executed_from_actor_selected_candidate",
                )
            ),
            evidence=["Patch347 requires desc_prime to control the policy/executor path, not only logs or route residuals"],
            required_fix="Emit live evidence that desc_prime conditions Actor selection and the selected candidate reaches RoutePlanner/execution.",
        ),
        _gap(
            "dico_descriptor_authority_scaling_not_live",
            open_="descriptor_authority_alpha" not in live and "candidate_logit_blend" not in live,
            evidence=["DiCo-style scaling exists only if descriptor authority alpha/logit blend is logged in live candidate selection"],
            required_fix="Apply descriptor authority scaling to high-level candidate logits, not low-level velocity residuals, and log alpha per decision.",
        ),
        _gap(
            "def_marl_safety_budget_not_live",
            open_="safety_budget" not in live and "risk_budget" not in live,
            evidence=["Def-MARL-style safety budget is optional, but cannot be claimed if absent from state/logs"],
            required_fix="If using this theory module, include safety/risk budget in state and logs while keeping hard trajectory guard.",
        ),
        _gap(
            "marvel_dare_candidate_sources_not_implemented",
            open_=not (_has(builder, r"graph_attention") or _has(builder, r"diffusion")),
            evidence=["candidate builder has no graph_attention or diffusion route source marker"],
            required_fix="Implement these as candidate sources before claiming they are used; otherwise keep them as planned baselines only.",
        ),
        _gap(
            "dynamic_decision_trace_not_live_artifact",
            open_="DecisionTraceStep" not in live and "decision_trace" not in live,
            evidence=["live runner does not visibly emit DecisionTraceStep / decision_trace artifacts"],
            required_fix="Emit candidate_set_hash, selected_action_id, route_hash, executed_route_hash for every high-level decision.",
        ),
        _gap(
            "heuristic_bypass_actor_guard_not_live_strict",
            open_="heuristic_direct_override_count" not in live or "candidate_action_decision_reports" not in live,
            evidence=["live runner must expose heuristic_direct_override_count and candidate_action_decision_reports"],
            required_fix="Reject proposed_RL_on rows where heuristic modules directly choose public cell/retask/post-confirm action outside Actor selection, except explicit safety fallback.",
        ),
        _gap(
            "actor_critic_small_label_training_not_guarded",
            open_=not all(
                token in train
                for token in (
                    "min_actor_critic_labels_total",
                    "min_actor_critic_candidate_sets",
                    "min_actor_critic_runtime_update_indices",
                    "distribution_shift_coverage",
                )
            ),
            evidence=["Actor-critic path exists, but tiny closed-loop label sets must not be used to claim true RL."],
            required_fix="Block actor-critic startup unless closed-loop label count, candidate-set count, and runtime update coverage pass minimum gates.",
        ),
        _gap(
            "validation_blind_split_training_not_guarded",
            open_=not all(
                token in train
                for token in (
                    "allow_validation_split_input",
                    "allow_blind_split_input",
                    "Refusing to train on validation split inputs",
                    "Refusing to train on blind split inputs",
                )
            ),
            evidence=["train256 / validation64 / blind128 roles must be mechanically separated."],
            required_fix="Training script must reject validation64/blind64/blind128 inputs by default.",
        ),
        _gap(
            "diagnostic_closed_loop_labels_not_blocked",
            open_=not all(
                token in (label_builder + train + merge)
                for token in (
                    "closed_loop_label_training_eligible",
                    "diagnostic_hash_gate_disabled",
                    "allow_diagnostic_closed_loop_labels",
                    "dropped_diagnostic_closed_loop_label_rows",
                )
            ),
            evidence=[
                "Forced labels built with disabled candidate-set hash gates must not silently enter C3/C4 training.",
            ],
            required_fix=(
                "Mark hash-gate-disabled labels as diagnostic-only and make training reject them by default; "
                "only explicit debug flags may load them."
            ),
        ),
        _gap(
            "routeplanner_paper_metrics_missing",
            open_=not all(
                token in contracts
                for token in (
                    "planning_time_ms",
                    "path_length_cells",
                    "fallback_used",
                    "failure_reason",
                )
            ),
            evidence=["MDOC-style planner evaluation needs more than route_hash / executed_route_hash."],
            required_fix="Route evidence must include planning time, path length, fallback usage, and no-path/failure reason fields.",
        ),
        _gap(
            "c3_c4_curriculum_definition_mismatch_in_plans",
            open_=(
                "C3 return-supervised" not in plan00 + plan03
                or "C4 actor-critic" not in plan00 + plan03
            ),
            evidence=["Plan text must match curriculum_gates.py: C3 is return-supervised; C4 is true actor-critic."],
            required_fix="Rewrite C3/C4 plan wording so C3 is not described as actor-critic and C4 is not skipped.",
        ),
        _gap(
            "validation64_training_role_ambiguous_in_plans",
            open_=(
                "train256 = training only" not in plan02 + plan03
                or "validation64 = gate only" not in plan02 + plan03
                or "blind128 = final frozen test only" not in plan02 + plan03
            ),
            evidence=["Plan02/03 previously mixed validation64 into Phase03 allowed data."],
            required_fix="State the split roles explicitly: train256 trains, validation64 gates, blind128 is final frozen test.",
        ),
        _gap(
            "marvel_dare_claim_boundary_ambiguous_in_plans",
            open_=(
                "inspired candidate source" not in plan06 + plan03
                or "not a MARVEL/DARE implementation" not in plan06 + plan03
            ),
            evidence=["Source markers or handcrafted candidate sources are not equivalent to MARVEL graph attention or DARE diffusion policy."],
            required_fix="Plans must say MARVEL/DARE-style means inspired candidate source unless the actual graph-attention/diffusion model is implemented and validated.",
        ),
        _gap(
            "known_gaps_not_in_plans",
            open_=not all(
                token in (plan03 + plan09 + plan11)
                for token in (
                    "top-K",
                    "censored",
                    "proxy_teacher_score",
                    "Patch347",
                    "Extract-QD",
                    "DiCo",
                    "Def-MARL",
                )
            ),
            evidence=["plans must mention top-K risk, censored labels, proxy_teacher_score, and June theory adoption boundaries"],
            required_fix="Update Phase03/09/11/13 plans with the explicit closure checklist and theory-module claim boundaries.",
        ),
        _gap(
            "scenario_candidate_codesign_not_guarded",
            open_=not all(
                token in (plan00 + plan02 + plan03 + plan05 + plan06 + plan08)
                for token in (
                    "versioned co-design",
                    "formal448_v3_qdrl_friendly",
                    "minimal required rerun",
                    "reuse_equivalence_audit",
                    "same manifest / same budget / same sensor / same safety",
                    "cannot mix old/new versions in one formal table",
                    "blind remains final frozen test",
                )
            ),
            evidence=[
                "If v2b gives no QD+RL headroom, plans may redesign the scenario/candidate pool, but only as a versioned same-contract study.",
                "Minimal rerun is allowed, but reuse must pass equivalence audit; otherwise QD+RL-friendly design can become target picking or proposed-only tuning.",
            ],
            required_fix=(
                "Write the bounded scenario/candidate co-design protocol into Phase03/05/06/08: "
                "trigger evidence, allowed knobs, forbidden hidden-target/blind tuning, version bump, re-freeze splits, and minimal required rerun/reuse equivalence."
            ),
        ),
        _gap(
            "experiment_integrity_audit_missing",
            open_=not all(
                token in integrity_audit
                for token in (
                    "md_qd_swarm_t32_experiment_integrity_audit_v1",
                    "OLD_CANDIDATE_FEATURE_DIMS",
                    "train_only_split_ok",
                    "require_candidate_pool_v2",
                    "require_single_manifest_version",
                )
            ),
            evidence=[
                "Formal retrain/table assembly needs a code-level preflight for feature-dim drift, split contamination, diagnostic labels, and mixed manifest versions.",
            ],
            required_fix=(
                "Keep scripts/audit_t32_experiment_integrity.py available and run it before C3/C4 retraining "
                "or any Phase05/06 formal table assembly."
            ),
        ),
        _gap(
            "reuse_equivalence_audit_missing",
            open_=not all(
                token in reuse_audit
                for token in (
                    "md_qd_swarm_t32_reuse_equivalence_audit_v1",
                    "target_manifest_changed",
                    "public_manifest_sha256",
                    "hidden_manifest_sha256",
                    "formal reuse requested from diagnostic",
                )
            ),
            evidence=[
                "Minimal rerun requires a code-level gate that decides whether old artifacts are equivalent enough to reuse.",
            ],
            required_fix=(
                "Keep scripts/audit_t32_reuse_equivalence.py and require it whenever old rows are reused in a new version/table."
            ),
        ),
        _gap(
            "full_plan_consistency_audit_missing",
            open_=not all(
                token in plan_audit
                for token in (
                    "md_qd_swarm_t32_full_plan_consistency_audit_v1",
                    "unconditional_all_baseline_rerun",
                    "minimal_required_rerun",
                    "reuse_equivalence_audit",
                    "historical_pitfall_token_coverage",
                )
            ),
            evidence=[
                "Plans need a full-text audit so old wording does not silently reintroduce all-rerun or obsolete-version claims.",
            ],
            required_fix="Keep scripts/audit_t32_plan_full_consistency.py and run it after plan rewrites.",
        ),
    ]
    open_gaps = [gap for gap in gaps if gap["open"]]
    return {
        "schema": "md_qd_swarm_t32_phase03_known_gaps_audit_v1",
        "passed": len(open_gaps) == 0,
        "open_gap_count": len(open_gaps),
        "gap_count": len(gaps),
        "gaps": gaps,
        "note": "Open gaps mean the plan/framework is not yet live paper-grade QD+RL evidence.",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--fail-on-open", action="store_true")
    args = parser.parse_args()
    report = run_audit()
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    if args.fail_on_open and report["open_gap_count"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
