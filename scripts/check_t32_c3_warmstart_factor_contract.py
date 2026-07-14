"""Audit the mandatory warm start and F1-F9 role boundaries for C3."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import tempfile
from typing import Any

from build_t32_candidate_action_dataset import _annotate_f9_public_state_ambiguity_pairs, _feature_names
import build_t32_c3_development_job_manifest as development
from method.t32_qd_rl.closed_loop_labels import (
    C3_RETURN_WEIGHTS,
    TopKSelectionConfig,
    choose_topk_for_closed_loop_labeling,
    score_closed_loop_return,
)
from method.t32_qd_rl.contracts import CandidateAction
from train_t32_descriptor_candidate_actor import (
    CandidateActorConfig,
    T32DescriptorCandidateActor,
    _assert_training_entry_authorized,
    _load_init_checkpoint,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = (
    ROOT / "paper_notes" / "t32_plan19_c3_development_collection_20260712" / "c3_development_job_manifest_v5.json"
)
DEFAULT_OUTPUT = ROOT / "paper_notes" / "t32_c3_contract_audit_20260712" / "gate_decision.json"
EXPECTED_CHECKPOINT_SHA256 = "baae42e5e825315d40ca730a959bfdaa99f86c790dc344e8389acc6ef2e05389"
FORBIDDEN_FEATURE_TOKENS = ("f2_", "f6_", "f7_", "f8_", "f9_", "duplicate_coverage", "ambiguity")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run(manifest_path: Path, output_path: Path) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    checkpoint = development.WARM_START_CHECKPOINT
    checks["checkpoint_sha256_frozen"] = checkpoint.is_file() and _sha256(checkpoint) == EXPECTED_CHECKPOINT_SHA256
    model = T32DescriptorCandidateActor(
        CandidateActorConfig(candidate_feature_dim=106, hidden_dim=384, use_pool_context=True)
    )
    try:
        details["strict_checkpoint_load"] = _load_init_checkpoint(model=model, checkpoint_path=checkpoint)
        checks["strict_checkpoint_load"] = True
    except Exception as exc:
        checks["strict_checkpoint_load"] = False
        details["strict_checkpoint_load_error"] = str(exc)
    try:
        wrong_model = T32DescriptorCandidateActor(
            CandidateActorConfig(candidate_feature_dim=106, hidden_dim=512, use_pool_context=True)
        )
        _load_init_checkpoint(model=wrong_model, checkpoint_path=checkpoint)
        checks["wrong_hidden_dim_rejected"] = False
    except ValueError:
        checks["wrong_hidden_dim_rejected"] = True
    try:
        _assert_training_entry_authorized(
            effective_training_mode="return_supervised",
            closed_loop_return_labels_requested=True,
            training_evidence_manifest="evidence.json",
            init_checkpoint="",
        )
        checks["empty_checkpoint_rejected"] = False
    except ValueError as exc:
        checks["empty_checkpoint_rejected"] = "may not start from random initialization" in str(exc)
        details["empty_checkpoint_error"] = str(exc)

    names = [name.lower() for name in _feature_names()]
    checks["feature_dim_106"] = len(names) == 106
    checks["diagnostic_telemetry_feature_tokens_absent"] = not any(
        token in name for token in FORBIDDEN_FEATURE_TOKENS for name in names
    )
    details["feature_names_sha256"] = hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()

    candidates = [
        {
            "action_id": "candidate_a",
            "agent_id": 0,
            "heuristic_default_score": 0.60,
            "hard_negative_pressure": 0.80,
            "candidate_feature": [1.0, 2.0],
        },
        {
            "action_id": "candidate_b",
            "agent_id": 0,
            "heuristic_default_score": 0.61,
            "hard_negative_pressure": 0.10,
            "candidate_feature": [3.0, 4.0],
        },
    ]
    before = [(row["action_id"], tuple(row["candidate_feature"])) for row in candidates]
    f9_summary = _annotate_f9_public_state_ambiguity_pairs(candidates)
    after = [(row["action_id"], tuple(row["candidate_feature"])) for row in candidates]
    checks["f9_preserves_candidate_membership_and_features"] = before == after and all(
        not bool(row.get("f9_actor_feature_included")) for row in candidates
    )
    details["f9_summary"] = f9_summary

    factor_only_score = score_closed_loop_return(
        delta_confirmed_by_budget={"U120": 0.0, "U220": 0.0, "U440": 0.0},
        delta_aurc_confirmed=0.0,
        delta_qd_score=999.0,
        duplicate_coverage_delta=999.0,
        missed_target_delta=0.0,
        route_executed=True,
        safety_fail=False,
        hidden_leakage=False,
        weights=C3_RETURN_WEIGHTS,
    )
    checks["formal_qd_score_has_zero_c3_weight"] = C3_RETURN_WEIGHTS.qd_score == 0.0 and factor_only_score == 0.0
    checks["f6_duplicate_telemetry_has_zero_c3_weight"] = (
        C3_RETURN_WEIGHTS.duplicate_coverage == 0.0 and factor_only_score == 0.0
    )

    def action(
        action_id: str,
        heuristic_score: float,
        teacher_score: float,
        *,
        opportunity: bool = False,
        hard_negative: bool = False,
    ) -> CandidateAction:
        return CandidateAction(
            action_id=action_id,
            action_type="continue" if action_id == "default" else "retask",
            agent_id=0,
            public_cell_index=0,
            public_cell_xyz=(0.0, 0.0, 1.0),
            altitude_m=1.0,
            candidate_sources=(
                "post_confirm_debt" if opportunity else "myopic_confusable_candidate" if hard_negative else "frontier_utility",
            ),
            heuristic_score=heuristic_score,
            rl_opportunity_candidate=opportunity,
            hard_negative_candidate=hard_negative,
            teacher_score=teacher_score,
        )

    sampled = choose_topk_for_closed_loop_labeling(
        [
            action("default", 0.50, 0.10),
            action("opportunity_1", 0.90, 0.00, opportunity=True),
            action("opportunity_2", 0.80, 0.00, opportunity=True),
            action("hard_negative", 0.70, 0.00, hard_negative=True),
            action("teacher_decoy", 0.10, 1000.0),
        ],
        heuristic_default_action_id="default",
        config=TopKSelectionConfig(
            k=4,
            min_opportunity_candidates=2,
            min_hard_negative_candidates=1,
            exploration_count=0,
            allow_teacher_score_sampling=False,
        ),
    )
    sampled_ids = [item.action_id for item in sampled]
    checks["teacher_score_excluded_from_candidate_sampling"] = sampled_ids == [
        "default",
        "opportunity_1",
        "opportunity_2",
        "hard_negative",
    ]
    details["sampled_action_ids"] = sampled_ids

    try:
        manifest = development.validate(manifest_path, require_phase1_pass=False)
        checks["development_manifest_contract_valid"] = True
    except Exception as exc:
        manifest = {}
        checks["development_manifest_contract_valid"] = False
        details["development_manifest_error"] = str(exc)
    blocks = list(manifest.get("collection_blocks") or [])
    checks["train_and_map_disjoint_inner_dev_counts"] = (
        len(blocks) == 40
        and sum(str(row.get("layout_split_role")) == "train" for row in blocks) == 32
        and sum(str(row.get("layout_split_role")) == "inner_dev" for row in blocks) == 8
    )
    checks["only_g0t1_g1t1_cells"] = {str(row.get("scenario_cell_id")) for row in blocks} == {"G0T1", "G1T1"}
    factor_contract = dict(manifest.get("scenario_factor_contract") or {})
    checks["factor_roles_frozen"] = (
        "F1+F3" in str(factor_contract.get("G1T1"))
        and "F4+F5" in str(factor_contract.get("G0T1"))
        and "telemetry_only" in str(factor_contract.get("F6"))
        and "detector" in str(factor_contract.get("F9"))
        and "diagnostic_only" in str(factor_contract.get("F2_F7_F8"))
    )
    sampling_contract = dict(manifest.get("closed_loop_candidate_sampling_contract") or {})
    checks["closed_loop_sampling_contract_frozen"] = (
        int(sampling_contract.get("k", -1)) == 4
        and sampling_contract.get("include_heuristic_default") is True
        and int(sampling_contract.get("minimum_runtime_opportunity_candidates", -1)) == 2
        and int(sampling_contract.get("minimum_hard_negative_candidates", -1)) == 1
        and sampling_contract.get("teacher_score_sampling_allowed") is False
    )
    try:
        development.validate(manifest_path, require_phase1_pass=True)
        checks["all_development_layout_guards_admitted"] = True
    except development.ContractError as exc:
        checks["all_development_layout_guards_admitted"] = False
        details["development_layout_guard_error"] = str(exc)

    with tempfile.TemporaryDirectory(prefix="t32_c3_contract_") as temp_dir:
        tampered_path = Path(temp_dir) / "tampered.json"
        tampered = dict(manifest)
        tampered["collection_blocks"] = blocks[:-1]
        tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
        try:
            development.validate(tampered_path, require_phase1_pass=False)
            checks["tampered_manifest_rejected"] = False
        except development.ContractError:
            checks["tampered_manifest_rejected"] = True

    passed = all(checks.values())
    payload = {
        "schema": "md_qd_swarm_t32_c3_warmstart_factor_contract_gate_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass_c3_warmstart_factor_contract" if passed else "fail_c3_warmstart_factor_contract",
        "passed": passed,
        "checks": checks,
        "details": details,
        "development_manifest": {"path": str(manifest_path), "sha256": _sha256(manifest_path)},
        "warm_start_checkpoint": {"path": str(checkpoint), "sha256": _sha256(checkpoint)},
        "collection_contract_permission": bool(
            checks.get("development_manifest_contract_valid")
            and checks.get("all_development_layout_guards_admitted")
        ),
        "long_rollout_execution_permission": False,
        "long_rollout_blocker": "this factor gate alone never authorizes rollout; require a source-bound dispatch, current executor smoke, per-run field audit, preflight, and explicit bounded-pilot authority",
        "blocked_by": list(manifest.get("unguarded_required_layout_ids") or []),
        "claim_boundary": "Contract readiness only; no C3 collection/training or RL/QD result is claimed.",
    }
    _write(output_path, payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    manifest = args.manifest if args.manifest.is_absolute() else ROOT / args.manifest
    output = args.output if args.output.is_absolute() else ROOT / args.output
    result = run(manifest.resolve(), output.resolve())
    print(json.dumps({"gate_status": result["gate_status"], "checks": result["checks"]}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
