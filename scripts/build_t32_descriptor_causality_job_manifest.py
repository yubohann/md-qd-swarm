"""Build the immutable train-side G1T0 descriptor-causality smoke manifest.

The smoke changes only a fixed descriptor-token index at the initial route
decision. It is deliberately not an adaptive descriptor pool sweep, not a
whole-episode hash-diversity test, and not a training or validation artifact.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import subprocess
from typing import Any

from build_t32_candidate_action_dataset import _feature_names as current_candidate_feature_names
from build_t32_descriptor_static_binding_job_manifest_v2 import directory_tree_record
from t32_descriptor_causality_smoke_contract_v2 import (
    FORMAL_CAUSALITY_REQUIRED_CONTROLS,
    SMOKE_TOKENS,
    current_smoke_v2_runtime_code_hashes,
)
from t32_descriptor_causality_contract import (
    G1_PROFILE_ID,
    NON_QUALITY_REALIZED_DESCRIPTOR_INDICES,
    REPO_ROOT,
    SMOKE_SCHEMA,
    SMOKE_SEED_BLOCK,
    ContractError,
    current_runtime_code_hashes,
    file_sha256,
    load_json,
    parse_int_values,
    relative_to_repo,
    require_file,
    resolve_repo_path,
    validate_g1t0_inputs,
    validate_smoke_seeds,
    write_json,
)


DEFAULT_TARGET_MANIFEST_ROOT = ""
DEFAULT_STATIC_ELIGIBILITY = (
    "paper_notes/t32_plan02_v3_profile_static_sanity_behavior_pressure_v4_"
    "holdout_static_control_20260711/profile_static_sanity_summary.json"
)
DEFAULT_FRESH_STATIC_BINDING = (
    "paper_notes/t32_descriptor_static_binding_train_innerdev9256_9259_20260711_r4/"
    "fresh_static_binding_gate_v2.json"
)
DEFAULT_CANDIDATE_CHECKPOINT = (
    "paper_notes/t32_descriptor_candidate_actor_warmstart_v2_myopic_smoke3merge_"
    "20260710/t32_descriptor_candidate_actor.pt"
)
DEFAULT_RANKER_CHECKPOINT = (
    "paper_notes/t32_descriptor_cell_ranker_density_sar_u120_soft12_pool128_"
    "formal448_v2b_train256_h512_e20_b128_20260708/t32_descriptor_cell_ranker.pt"
)
DEFAULT_E8G_GATE = (
    "paper_notes/s4_s5_e8g_online_rollout_qdac_mappo_smoke3_20260701/"
    "live_retest_checkpoint_gate.json"
)
DEFAULT_ISAAC_PYTHON = r"C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe"


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _artifact_record(path: Path) -> dict[str, str]:
    return {
        "path": str(path),
        "relative_path": relative_to_repo(path),
        "sha256": file_sha256(path),
    }


def _verified_isaac_python(path: Path) -> Path:
    path = require_file(path, "Isaac Python interpreter")
    if path.name.lower() != "python.exe":
        raise ContractError(f"Isaac interpreter must name python.exe: {path}")
    probe = subprocess.run(
        [
            str(path),
            "-c",
            "import isaacsim, torch; assert torch.cuda.is_available(); print('isaac_python_ready')",
        ],
        text=True,
        capture_output=True,
        timeout=90,
    )
    if probe.returncode != 0 or "isaac_python_ready" not in probe.stdout:
        detail = (probe.stderr or probe.stdout).strip().replace("\n", " ")[:400]
        raise ContractError(f"Isaac interpreter import/CUDA probe failed: {detail}")
    return path


def _candidate_actor_contract(path: Path) -> dict[str, Any]:
    """Load and validate the checkpoint feature ABI before launching Isaac.

    The live CandidateSet schema has evolved from 94 to 106 features.  A hash-
    valid but ABI-stale Actor otherwise fails only after the expensive USD stage
    has loaded, which is an execution-bridge failure rather than a descriptor
    result.
    """

    try:
        import torch

        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ContractError(f"Cannot read candidate Actor checkpoint contract: {exc}") from exc
    if not isinstance(payload, dict):
        raise ContractError("Candidate Actor checkpoint must contain a dictionary payload")
    contract = payload.get("contract")
    if not isinstance(contract, dict):
        raise ContractError("Candidate Actor checkpoint lacks its embedded contract")
    config = contract.get("config")
    if not isinstance(config, dict):
        raise ContractError("Candidate Actor checkpoint lacks contract.config")
    checkpoint_names = list(contract.get("candidate_feature_names") or [])
    current_names = list(current_candidate_feature_names())
    checkpoint_dim = int(config.get("candidate_feature_dim", -1))
    if checkpoint_dim != len(current_names):
        raise ContractError(
            "Candidate Actor feature ABI mismatch: "
            f"checkpoint_dim={checkpoint_dim} current_dim={len(current_names)}"
        )
    if checkpoint_names != current_names:
        raise ContractError("Candidate Actor feature-name ABI differs from the current CandidateSet schema")
    if int(config.get("desc_dim", -1)) != 8:
        raise ContractError("Candidate Actor descriptor dimension must be 8")
    if contract.get("desc_prime_enters_policy") is not True:
        raise ContractError("Candidate Actor contract does not prove descriptor input enters policy")
    if contract.get("hidden_target_coordinates_at_inference") is not False:
        raise ContractError("Candidate Actor checkpoint is not hidden-coordinate safe")
    return {
        "schema": str(contract.get("schema") or ""),
        "candidate_feature_dim": checkpoint_dim,
        "candidate_feature_names": checkpoint_names,
        "candidate_feature_schema_sha256": hashlib.sha256(
            ("\n".join(checkpoint_names) + "\n").encode("utf-8")
        ).hexdigest(),
        "desc_dim": int(config.get("desc_dim", -1)),
        "hidden_dim": int(config.get("hidden_dim", -1)),
        "use_pool_context": bool(config.get("use_pool_context")),
        "training_stage": str(contract.get("training_stage") or ""),
        "allowed_claim": str(contract.get("allowed_claim") or ""),
        "closed_loop_return_dataset_used": bool(contract.get("closed_loop_return_dataset_used")),
        "true_rl_actor_critic": bool(contract.get("true_rl_actor_critic")),
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-id", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seeds", nargs="+", required=True)
    parser.add_argument(
        "--target-manifest-root",
        default=DEFAULT_TARGET_MANIFEST_ROOT,
        help="Optional explicit G1 target root. Omit to resolve the immutable promoted G1 root from --fresh-static-binding-artifact.",
    )
    parser.add_argument("--static-eligibility-artifact", default=DEFAULT_STATIC_ELIGIBILITY)
    parser.add_argument("--fresh-static-binding-artifact", default=DEFAULT_FRESH_STATIC_BINDING)
    parser.add_argument("--candidate-actor-checkpoint", default=DEFAULT_CANDIDATE_CHECKPOINT)
    parser.add_argument("--descriptor-cell-ranker-checkpoint", default=DEFAULT_RANKER_CHECKPOINT)
    parser.add_argument("--e8g-gate", default=DEFAULT_E8G_GATE)
    parser.add_argument("--isaac-python", default=DEFAULT_ISAAC_PYTHON)
    parser.add_argument("--policy-updates", type=int, default=120)
    parser.add_argument("--steps-per-update", type=int, default=80)
    parser.add_argument("--row-timeout-sec", type=int, default=2400)
    parser.add_argument("--live-descriptor-pool-size", type=int, default=128)
    parser.add_argument("--live-descriptor-pool-seed", type=int, default=20260708)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def build_manifest(args: argparse.Namespace) -> Path:
    seeds = validate_smoke_seeds(parse_int_values(args.seeds))
    if int(args.policy_updates) <= 0 or int(args.steps_per_update) <= 0:
        raise ContractError("policy-updates and steps-per-update must be positive")
    if int(args.row_timeout_sec) <= 0:
        raise ContractError("row-timeout-sec must be positive")
    if int(args.live_descriptor_pool_size) <= max(SMOKE_TOKENS):
        raise ContractError(
            f"live-descriptor-pool-size must exceed the highest fixed smoke token {max(SMOKE_TOKENS)}"
        )

    output_dir = resolve_repo_path(args.output_dir)
    output_path = output_dir / "descriptor_causality_smoke_job_manifest.json"
    if output_path.exists() and not bool(args.overwrite):
        raise ContractError(f"Refusing to overwrite frozen descriptor smoke manifest: {output_path}")

    fresh_static_path = resolve_repo_path(args.fresh_static_binding_artifact)
    if str(args.target_manifest_root).strip():
        target_root = resolve_repo_path(args.target_manifest_root)
    else:
        fresh_gate = load_json(fresh_static_path)
        promoted_index = (fresh_gate.get("g1_descriptor_target_manifest") or {}).get("path")
        if not promoted_index:
            raise ContractError(
                "Fresh static-binding gate lacks a promoted G1 target manifest; do not guess a target root."
            )
        target_root = Path(str(promoted_index)).resolve().parent
    target_index_path, _, _, profile_alias, _ = validate_g1t0_inputs(
        target_manifest_root=target_root,
        static_eligibility_artifact=resolve_repo_path(args.static_eligibility_artifact),
        fresh_static_binding_artifact=fresh_static_path,
        seeds=seeds,
    )
    static_path = resolve_repo_path(args.static_eligibility_artifact)
    fresh_binding = load_json(fresh_static_path)
    bound_tree = (fresh_binding.get("g1_descriptor_target_manifest") or {}).get("target_manifest_tree")
    current_tree = directory_tree_record(target_root)
    if not isinstance(bound_tree, dict) or bound_tree != current_tree:
        raise ContractError(
            "Fresh static-binding G1 target-tree provenance is absent or stale; rebuild static binding before descriptor smoke."
        )
    actor_checkpoint = require_file(
        resolve_repo_path(args.candidate_actor_checkpoint), "candidate Actor checkpoint"
    )
    actor_contract = _candidate_actor_contract(actor_checkpoint)
    ranker_checkpoint = require_file(
        resolve_repo_path(args.descriptor_cell_ranker_checkpoint), "descriptor cell-ranker checkpoint"
    )
    e8g_gate = require_file(resolve_repo_path(args.e8g_gate), "E8g live readiness gate")
    isaac_python = _verified_isaac_python(resolve_repo_path(args.isaac_python))

    jobs: list[dict[str, Any]] = []
    for seed in seeds:
        block_id = f"g1t0_seed_{seed}"
        for token_index in SMOKE_TOKENS:
            job_id = f"g1t0_seed_{seed}_token_{token_index:02d}"
            jobs.append(
                {
                    "job_id": job_id,
                    "same_public_state_block_id": block_id,
                    "scenario_cell": "G1T0",
                    "seed": int(seed),
                    "descriptor_token_index": int(token_index),
                    "selector": "actor_on",
                    "anchor_decision_update_index": -1,
                    "anchor_decision_context": "initial_route_start",
                    "output_dir": str(output_dir / "jobs" / job_id),
                }
            )

    manifest: dict[str, Any] = {
        "schema": SMOKE_SCHEMA,
        "created_at_utc": _timestamp(),
        "study_id": str(args.study_id),
        "evidence_scope": "train_innerdev_g1t0_descriptor_causality_smoke_only",
        "scenario_cell": "G1T0",
        "geometry_profile_id": G1_PROFILE_ID,
        "static_eligibility_profile_alias": profile_alias,
        "seeds": [int(seed) for seed in seeds],
        "seed_block_role": "fresh_train_innerdev_descriptor_smoke_reserved_block",
        "seed_block_preregistered": list(SMOKE_SEED_BLOCK),
        "excluded_seed_blocks": {
            "legacy_or_prior_g1_descriptor": "2026079237-2026079251",
            "active_c2b_slate_micro": "2026079252-2026079255",
        },
        "descriptor_intervention": {
            "mode": "token_index",
            "token_indices": list(SMOKE_TOKENS),
            "fixed_across_seeds": True,
            "live_descriptor_pool_size": int(args.live_descriptor_pool_size),
            "live_descriptor_pool_seed": int(args.live_descriptor_pool_seed),
            "anchor_decision_update_index": -1,
            "anchor_decision_context": "initial_route_start",
            "same_initial_public_state_required": True,
            "same_public_candidate_slate_required": True,
            "candidate_set_hash_expected_to_change_with_descriptor": True,
            "exact_simulator_snapshot_clone": False,
            "later_trajectory_divergence_allowed": True,
            "runtime_retask_enabled": False,
            "post_confirm_actor_enabled": False,
        },
        "outcome_contract": {
            "smoke_activation_only": True,
            "learned_checkpoint_activation_probe_only": True,
            "policy_independent_descriptor_controllability_established": False,
            "formal_causality_required_controls": list(FORMAL_CAUSALITY_REQUIRED_CONTROLS),
            "quality_is_not_a_pass_criterion": True,
            "non_quality_realized_descriptor_indices": list(NON_QUALITY_REALIZED_DESCRIPTOR_INDICES),
            "minimum_non_quality_response_l2": 1.0e-6,
            "minimum_seed_response_fraction": 0.75,
            "response_definition": "selected_action_or_route_changes_or_non_quality_realized_descriptor_changes",
            "formal_qd_archive_claim_unlocked": False,
            "validation64_promotion_unlocked": False,
            "method_q1_formal_permission": False,
        },
        "execution": {
            "output_dir": str(output_dir),
            "execution_backend": "direct_manifest_bound_e8g_row_adapter_v1",
            "legacy_e9_matrix_runner_used": False,
            "policy_updates": int(args.policy_updates),
            "steps_per_update": int(args.steps_per_update),
            "settle_steps": 80,
            "telemetry_stride_updates": 1,
            "row_timeout_sec": int(args.row_timeout_sec),
            "max_parallel_isaac_processes": 4,
            "target_count": 32,
            "selector": "actor_on",
            "candidate_top_k_per_source": 8,
            "candidate_max_candidates": 128,
            "candidate_ranker_top_k_per_agent": 16,
            "runtime_retask_period_updates": 24,
            "runtime_retask_min_age_updates": 0,
            "runtime_retask_age_source": "route_chain",
        },
        "input_artifacts": {
            "target_manifest_index": _artifact_record(target_index_path),
            "target_manifest_tree": current_tree,
            "static_eligibility": _artifact_record(static_path),
            "fresh_static_binding": _artifact_record(fresh_static_path),
            "candidate_actor_checkpoint": {
                **_artifact_record(actor_checkpoint),
                "embedded_contract": actor_contract,
                "current_candidate_feature_dim": len(current_candidate_feature_names()),
                "feature_abi_compatible": True,
            },
            "descriptor_cell_ranker_checkpoint": _artifact_record(ranker_checkpoint),
            "e8g_gate": _artifact_record(e8g_gate),
            "isaac_python": _artifact_record(isaac_python),
        },
        "runtime_code_sha256": current_smoke_v2_runtime_code_hashes(),
        "jobs": jobs,
        "claim_boundary": [
            "This is a train-side G1T0 initial-public-state descriptor intervention.",
            "The only permitted smoke seed block is fresh train-innerdev 2026079256-2026079259; it is disjoint from active C2b and prior descriptor diagnostics.",
            "The fresh G0/G1 static-binding gate fixes the exact G1T0 target index and verifies G1T0/G1T1 static target identity before this manifest is emitted.",
            "The frozen train-side warm-start Actor is an execution/descriptor-sensitivity probe only; this smoke cannot establish policy-independent environmental descriptor controllability.",
            "A formal causality claim additionally requires the registered deterministic/reference descriptor intervention and same-Actor zero/shuffled descriptor controls.",
            "It is not an adaptive-pool experiment, exact simulator snapshot clone, training result, validation64 result, or formal QD archive result.",
            "Quality, confirmation, and return may be reported but are excluded from the smoke pass rule.",
        ],
    }
    write_json(output_path, manifest)
    return output_path


def main(argv: list[str] | None = None) -> int:
    try:
        path = build_manifest(_parse_args(argv))
    except ContractError as exc:
        print(f"descriptor causality JobManifest blocked: {exc}")
        return 2
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
