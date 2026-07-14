"""Synthetic contract smoke for the fail-closed G1T0 descriptor intervention."""

from __future__ import annotations

import tempfile
from pathlib import Path
import torch

from audit_t32_descriptor_causality_smoke import REQUIRED_GATE_CHECKS, audit_manifest
from build_t32_candidate_action_dataset import _feature_names as current_candidate_feature_names
from build_t32_descriptor_static_binding_job_manifest_v2 import directory_tree_record
from build_t32_descriptor_causality_job_manifest import build_manifest, _parse_args
from run_t32_descriptor_causality_smoke import main as runner_main
from t32_descriptor_causality_contract import G1_PROFILE_ID, SMOKE_SEED_BLOCK, file_sha256, load_json, write_json


SEEDS = SMOKE_SEED_BLOCK


def _candidate(action_id: str, agent_id: int, cell: int) -> dict[str, object]:
    return {
        "action_id": action_id,
        "action_type": "search",
        "agent_id": agent_id,
        "public_cell_index": cell,
        "public_cell_xyz": [float(cell), 0.0, 10.0],
        "altitude_m": 10.0,
        "candidate_sources": ["synthetic_public_source"],
        "heuristic_score": 1.0,
        "heuristic_default_score": 1.0,
        "heuristic_default_score_gap": 0.0,
        "heuristic_default_policy": "synthetic",
        "rl_opportunity_candidate": False,
        "hard_negative_candidate": False,
        "teacher_score": None,
        "features": [0.0, 1.0],
        "metadata": {"f9_target_coordinates_used": False},
    }


def _write_completed_job(manifest_path: Path, manifest: dict[str, object], job: dict[str, object]) -> Path:
    job_dir = Path(str(job["output_dir"]))
    job_dir.mkdir(parents=True, exist_ok=False)
    token = int(job["descriptor_token_index"])
    seed = int(job["seed"])
    descriptor = [float(token) / 10.0 + float(index) / 100.0 for index in range(8)]
    action_a = _candidate("synthetic_action_a", 0, 11)
    action_b = _candidate("synthetic_action_b", 1, 12)
    selected = action_a if token % 2 == 0 else action_b
    candidate_set_hash = f"candidate-set-{seed}-{token}"
    state_hash = f"public-state-{seed}"
    contract = {
        "schema": "md_qd_swarm_t32_candidate_set_contract_v1",
        "desc_prime": descriptor,
        "public_state_hash": state_hash,
        "decision_context": "initial_route_start",
        "heuristic_default_action_id": "synthetic_action_a",
        "candidate_set_hash": candidate_set_hash,
        "candidate_actions": [action_a, action_b],
    }
    gate = {
        "gate_status": "matrix_row_complete",
        "matrix_row_execution_ok": True,
        "live_descriptor_mode_effective": "token_index",
        "live_descriptor_selected_pool_index": token,
        "live_descriptor_selected_hash": f"descriptor-{token}",
        "desc_prime_hash": f"desc-prime-{token}",
        "decision_context": "initial_route_start",
        "retask_actor_decision_count": 0,
        "post_confirm_actor_decision_count": 0,
        "policy_receives_hidden_target_coordinates": False,
        "policy_receives_pre_detection_hidden_target_coordinates": False,
        "live_descriptor_target_coordinates_used": False,
        "f9_target_coordinates_used": False,
        "candidate_action_policy_may_load_teacher_scores": False,
        "gate_checks": {key: True for key in REQUIRED_GATE_CHECKS},
        "candidate_set_contract": contract,
        "actor_input_descriptor": descriptor,
        "desired_descriptor": descriptor,
        "desc_prime": descriptor,
        "public_state_hash": state_hash,
        "decision_trace": [
            {
                "decision_update_index": -1,
                "selector": "actor_on",
                "candidate_set_hash": candidate_set_hash,
                "selected_action_id": selected["action_id"],
                "route_hash": f"route-{seed}-{token}",
                "executed_route_hash": f"executed-{seed}-{token}",
                "public_state_hash": state_hash,
            }
        ],
        "actor_decision_count": 1,
        "actor_selected_agent_id": int(selected["agent_id"]),
        "actor_selected_public_cell_index": int(selected["public_cell_index"]),
        "candidate_action_selected_route_cells_count": 1,
        "heuristic_direct_override_count": 0,
        "route_executed_from_actor_selected_candidate": True,
        "physical_control_handoff_applied": True,
        "physical_control_response_observed": True,
        "realized_descriptor": [0.1, 0.1, 0.2 + token / 100.0, 0.4, 0.5, 0.6, 0.7, 0.1],
        "quality": 0.25,
        "targets_confirmed": 2,
    }
    write_json(job_dir / "candidate_actor_contract_manifest.json", {
        "schema": "md_qd_swarm_t32_descriptor_activation_row_contract_v1",
        "execution_backend": "direct_manifest_bound_e8g_row_adapter_v1",
        "legacy_e9_matrix_runner_used": False,
        "current_train_side_activation_contract_compatible": True,
        "paper_main_table_permission": False,
        "formal_descriptor_causality_established": False,
        "selectors": ["actor_on"],
        "seeds": [seed],
        "target_manifest_root": str(Path(manifest["input_artifacts"]["target_manifest_index"]["path"]).parent),
    })
    write_json(job_dir / "gate_decision.json", gate)
    write_json(job_dir / "job_execution_record.json", {
        "job_manifest_path": str(manifest_path),
        "job_manifest_sha256": file_sha256(manifest_path),
        "runtime_code_sha256": manifest["runtime_code_sha256"],
        "job_id": job["job_id"],
        "status": "completed",
        "returncode": 0,
        "runtime_retask_enabled": False,
    })
    return job_dir / "gate_decision.json"


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="t32_descriptor_causality_smoke_") as temporary:
        root = Path(temporary)
        target_root = root / "target"
        target_root.mkdir()
        write_json(target_root / "manifest_index.json", {
            "constraints": {"selected_composite_profile": G1_PROFILE_ID},
            "seeds": list(SEEDS),
        })
        static_path = root / "static_eligibility.json"
        write_json(static_path, {
            "schema": "md_qd_swarm_t32_plan02_profile_static_control_v3",
            "gate_status": "pass_static_profile_eligibility",
            "profile_reports": [{
                "profile": G1_PROFILE_ID,
                "alias": "qd_hypothesis",
                "descriptor_causality_probe_allowed": True,
                "eligible_for_descriptor_causality_smoke": True,
            }],
        })
        fresh_static_path = root / "fresh_static_binding_gate.json"
        write_json(fresh_static_path, {
            "schema": "md_qd_swarm_t32_descriptor_static_binding_gate_v1",
            "gate_status": "pass_fresh_train_innerdev_gxt_static_binding",
            "seeds": list(SEEDS),
            "fresh_binding_eligible_for_descriptor_smoke": True,
            "g1_descriptor_target_manifest": {
                "path": str(target_root / "manifest_index.json"),
                "sha256": file_sha256(target_root / "manifest_index.json"),
                "target_manifest_tree": directory_tree_record(target_root),
            },
            "logical_scenario_cells": {"G1": {"same_exact_target_index": True}},
        })
        actor_checkpoint = root / "actor.pt"
        ranker_checkpoint = root / "ranker.pt"
        e8g_gate = root / "e8g_gate.json"
        feature_names = list(current_candidate_feature_names())
        torch.save(
            {
                "schema": "synthetic_candidate_actor_checkpoint",
                "model_state_dict": {},
                "contract": {
                    "schema": "md_qd_swarm_t32_descriptor_candidate_actor_v1",
                    "config": {
                        "desc_dim": 8,
                        "candidate_feature_dim": len(feature_names),
                        "hidden_dim": 16,
                        "use_pool_context": True,
                    },
                    "candidate_feature_names": feature_names,
                    "desc_prime_enters_policy": True,
                    "hidden_target_coordinates_at_inference": False,
                    "training_stage": "synthetic_contract_smoke",
                    "allowed_claim": "contract_smoke_only",
                    "closed_loop_return_dataset_used": False,
                    "true_rl_actor_critic": False,
                },
            },
            actor_checkpoint,
        )
        ranker_checkpoint.write_bytes(b"ranker")
        write_json(e8g_gate, {"gate_status": "synthetic"})
        output_dir = root / "output"
        manifest_path = build_manifest(_parse_args([
            "--study-id", "synthetic_descriptor_causality",
            "--output-dir", str(output_dir),
            "--seeds", *(str(seed) for seed in SEEDS),
            "--target-manifest-root", str(target_root),
            "--static-eligibility-artifact", str(static_path),
            "--fresh-static-binding-artifact", str(fresh_static_path),
            "--candidate-actor-checkpoint", str(actor_checkpoint),
            "--descriptor-cell-ranker-checkpoint", str(ranker_checkpoint),
            "--e8g-gate", str(e8g_gate),
        ]))
        assert runner_main(["--job-manifest", str(manifest_path), "--command-only"]) == 0
        manifest = load_json(manifest_path)
        gate_paths = [_write_completed_job(manifest_path, manifest, job) for job in manifest["jobs"]]
        success_gate = audit_manifest(manifest_path)
        assert success_gate["passed"], success_gate["failure_reasons"]

        broken = load_json(gate_paths[0])
        broken["public_state_hash"] = "wrong-public-state"
        broken["candidate_set_contract"]["public_state_hash"] = "wrong-public-state"
        broken["decision_trace"][0]["public_state_hash"] = "wrong-public-state"
        write_json(gate_paths[0], broken)
        failure_gate = audit_manifest(manifest_path)
        assert not failure_gate["passed"]
        assert any("same_initial_public_state_failure" in item for item in failure_gate["failure_reasons"])
    print("t32 descriptor causality contract smoke: pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
