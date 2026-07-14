"""CPU-only positive and fail-closed smoke for the C3 collection executor."""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_t32_c3_collection_dispatch_manifest as dispatch
from method.t32_qd_rl.closed_loop_labels import C3_RETURN_WEIGHT_CONTRACT, C3_RETURN_WEIGHTS
from method.t32_qd_rl.contracts import CandidateAction, CandidateSet
import run_t32_c3_candidate_discovery as discovery
import run_t32_c3_forced_return_label as forced

DEFAULT_OUTPUT = (
    ROOT / "paper_notes" / "t32_plan19_c3_development_collection_20260712"
    / "c3_collection_executor_contract_smoke_v1.json"
)
SCHEMA = "md_qd_swarm_t32_c3_collection_executor_contract_smoke_v1"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _expect(action: Callable[[], Any], text: str) -> str:
    try:
        action()
    except (dispatch.ContractError, discovery.DiscoveryError, forced.ForcedReturnError) as exc:
        message = str(exc)
        if text not in message:
            raise AssertionError(f"expected {text!r}, got {message!r}") from exc
        return message
    raise AssertionError(f"expected fail-closed error containing {text!r}")


def _rehash(payload: dict[str, Any]) -> dict[str, Any]:
    payload = copy.deepcopy(payload)
    payload.pop("payload_sha256", None)
    payload["payload_sha256"] = dispatch._payload_sha256(payload)
    return payload


def _candidate(
    action_id: str,
    *,
    opportunity: bool = False,
    hard_negative: bool = False,
) -> CandidateAction:
    return CandidateAction(
        action_id=action_id,
        action_type="continue" if action_id == "default" else "retask",
        agent_id=0,
        public_cell_index={"default": 0, "opp1": 1, "opp2": 2, "hard": 3}[action_id],
        public_cell_xyz=(float({"default": 0, "opp1": 1, "opp2": 2, "hard": 3}[action_id]), 0.0, 9.0),
        altitude_m=9.0,
        candidate_sources=(
            ("post_confirm_debt",) if opportunity
            else ("myopic_confusable_candidate",) if hard_negative
            else ("continue_current_route",)
        ),
        heuristic_score={"default": 1.0, "opp1": 0.9, "opp2": 0.8, "hard": 0.7}[action_id],
        heuristic_default_score=1.0,
        rl_opportunity_candidate=opportunity,
        hard_negative_candidate=hard_negative,
        teacher_score=None,
        features=tuple(0.0 for _ in range(106)),
        metadata={"f9_actor_feature_included": False},
    )


def _candidate_set() -> CandidateSet:
    return CandidateSet(
        desc_prime=tuple(0.0 for _ in range(8)),
        public_state_hash="public-state-smoke",
        decision_context="runtime_retask",
        candidates=(
            _candidate("default"),
            _candidate("opp1", opportunity=True),
            _candidate("opp2", opportunity=True),
            _candidate("hard", hard_negative=True),
        ),
        heuristic_default_action_id="default",
    )


def _report(candidate_set: CandidateSet) -> dict[str, Any]:
    row = candidate_set.to_dict()
    row.update({
        "t32_candidate_action_decision_context": "runtime_retask",
        "t32_candidate_action_decision_policy_update_index": 24,
        "candidate_set_hash": candidate_set.candidate_set_hash,
        "public_state_hash": candidate_set.public_state_hash,
    })
    return row


def run(output: Path) -> dict[str, Any]:
    positive: dict[str, bool] = {}
    negative: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="t32_c3_executor_smoke_") as temporary:
        temp = Path(temporary)
        manifest_path = temp / "dispatch.json"
        run_root = temp / "runs"
        manifest = dispatch.build(
            manifest_path,
            target_index=dispatch.DEFAULT_TARGET_INDEX,
            layout_id="L0",
            base_seed=2026079400,
            run_root=run_root,
        )
        dispatch.validate(manifest_path)
        dispatch._reject_protected_text("run root", str(temp / "random_l7_suffix"))
        positive["unrelated_l7_substring_does_not_trigger_split_rejection"] = True
        positive["new_seed_2026079400_dispatch_valid"] = True
        positive["paired_g0t1_g1t1_jobs"] = {
            row["scenario_cell_id"] for row in manifest["jobs"]
        } == {"G0T1", "G1T1"}
        positive["protected_splits_forbidden"] = all(
            value is False
            for value in (
                manifest["execution_boundary"]["validation64_allowed"],
                manifest["execution_boundary"]["blind128_allowed"],
            )
        )

        job = dict(manifest["jobs"][0])
        discovery_output = Path(job["output_dir"])
        discovery_command = [
            sys.executable,
            str(dispatch.DISCOVERY_RUNNER),
            "--job-manifest", str(manifest_path),
            "--job-id", str(job["job_id"]),
            "--output-dir", str(discovery_output),
            "--command-only",
        ]
        discovery_run = subprocess.run(discovery_command, cwd=ROOT, text=True, capture_output=True)
        if discovery_run.returncode != 0:
            raise AssertionError(discovery_run.stderr or discovery_run.stdout)
        discovery_plan_path = discovery_output / "c3_candidate_discovery_plan.json"
        discovery_plan = json.loads(discovery_plan_path.read_text(encoding="utf-8"))
        positive["candidate_discovery_command_only"] = (
            discovery_plan.get("command_only") is True
            and discovery_plan.get("isaac_started") is False
            and discovery_plan.get("gate_status") == "pass_c3_candidate_discovery_command_only"
            and len(list(discovery_plan.get("e8g_command") or [])) > 10
        )
        e8g_command = list(discovery_plan.get("e8g_command") or [])
        recovery_manifest = manifest.get("schema") == dispatch.RECOVERY_SCHEMA
        expected_controller = "legacy_hover_pd" if recovery_manifest else "phase0_velocity_limited_position_pd_v2"
        positive["runtime_control_contract_frozen"] = dict(
            manifest.get("runtime_control_contract") or {}
        ) == {
            "low_level_controller": expected_controller,
            "reset_public_start_pose_after_sim_reset": True,
            "disable_static_presentation_drone_collisions": True,
            "presentation_drone_count": 8,
            "presentation_collision_path_count": 8,
            "layout_collision_proxy_paths_modified": 0,
            "source_usd_modified": False,
            "phase0_parameters": {
                "base_thrust_per_rotor_n": 0.06935,
                "horizontal_max_speed_m_s": 4.5,
                "horizontal_position_to_velocity_gain": 0.35,
                "horizontal_velocity_gain": 1.8,
                "max_tilt_rad": 0.23,
            },
        }
        positive["discovery_binds_confirmed_control_fix"] = (
            "--low-level-controller" in e8g_command
            and e8g_command[e8g_command.index("--low-level-controller") + 1]
            == expected_controller
            and "--reset-public-start-pose-after-sim-reset" in e8g_command
            and "--disable-static-presentation-drone-collisions" in e8g_command
        )
        discovery_source = Path(discovery.__file__).read_text(encoding="utf-8-sig")
        positive["command_only_and_execution_plans_are_separate"] = (
            "c3_candidate_discovery_execution_plan.json" in discovery_source
            and "actual discovery requires the immutable command-only plan" in discovery_source
        )
        negative["command_only_plan_overwrite_rejected"] = _expect(
            lambda: discovery._write(discovery_plan_path, {}),
            "refusing to overwrite immutable discovery artifact",
        )

        candidate_set = _candidate_set()
        report = _report(candidate_set)
        f9_audit_false = copy.deepcopy(report)
        f9_audit_false["candidate_actions"][0]["metadata"]["f9_target_coordinates_used"] = False
        f9_audit_candidate_set = CandidateSet.from_decision_row(f9_audit_false)
        f9_audit_false["candidate_set_hash"] = f9_audit_candidate_set.candidate_set_hash
        _, f9_audit_selected_set, f9_audit_selected = discovery.select_candidate_decision(
            [f9_audit_false], dict(manifest["candidate_sampling"])
        )
        positive["f9_no_target_coordinate_audit_false_allowed"] = (
            f9_audit_selected_set.candidate_set_hash == f9_audit_false["candidate_set_hash"]
            and len(f9_audit_selected) == 4
        )
        positive["leakage_guard_failure_is_execution_not_coverage"] = (
            discovery._selection_failure_class(
                discovery.DiscoveryError("hidden evaluator field leaked into CandidateSet")
            ) == "execution_failure"
            and discovery._selection_failure_class(
                discovery.DiscoveryError("required default/opportunity/hard-negative slate absent")
            ) == "candidate_set_coverage_failure"
        )
        normalized, selected_set, selected = discovery.select_candidate_decision(
            [report], dict(manifest["candidate_sampling"])
        )
        synthetic_discovery = {
            "schema": discovery.SCHEMA,
            "status": "pass_c3_candidate_discovery",
            "dispatch_manifest": {"path": str(manifest_path), "sha256": _sha(manifest_path)},
            "source_plan": {"path": str(discovery_plan_path), "sha256": _sha(discovery_plan_path)},
            "source_gate": {"path": str(temp / "synthetic_gate.json"), "sha256": "synthetic"},
            "job_id": job["job_id"],
            "layout_id": job["layout_id"],
            "base_seed": job["base_seed"],
            "scenario_cell_id": job["scenario_cell_id"],
            "decision": {
                "context": "runtime_retask",
                "update_index": 24,
                "public_state_hash": selected_set.public_state_hash,
                "candidate_set_hash": selected_set.candidate_set_hash,
                "candidate_set": selected_set.to_dict(),
            },
            "selected_actions": selected,
            "hidden_leakage": False,
            "route_lineage_required": True,
            "snapshot_clone": False,
            "replay_mode": "replay_from_episode_start",
            "formal_claim_allowed": False,
        }
        discovery_result_path = discovery_output / "c3_candidate_discovery_result.json"
        _write(discovery_result_path, synthetic_discovery)
        discovery.validate_discovery_result(synthetic_discovery)
        positive["default_two_opportunities_one_hard_negative"] = [
            row["role"] for row in selected
        ] == ["heuristic_default", "runtime_opportunity", "runtime_opportunity", "f9_hard_negative"]

        forced_output = discovery_output / "forced_returns" / "action_00"
        forced_command = [
            sys.executable,
            str(dispatch.FORCED_RUNNER),
            "--job-manifest", str(manifest_path),
            "--discovery-result", str(discovery_result_path),
            "--action-index", "0",
            "--output-dir", str(forced_output),
            "--command-only",
        ]
        forced_run = subprocess.run(forced_command, cwd=ROOT, text=True, capture_output=True)
        if forced_run.returncode != 0:
            raise AssertionError(forced_run.stderr or forced_run.stdout)
        forced_plan_path = forced_output / "c3_forced_return_command_plan.json"
        forced_plan = json.loads(forced_plan_path.read_text(encoding="utf-8"))
        positive["forced_return_command_only"] = (
            forced_plan.get("command_only") is True
            and forced_plan.get("plan_role") == "command_only_preflight"
            and forced_plan.get("isaac_started") is False
            and forced_plan.get("gate_status") == "pass_c3_forced_return_command_only"
            and forced_plan.get("snapshot_clone") is False
            and forced_plan.get("formal_oracle_claim") is False
        )
        forced_source = Path(forced.__file__).read_text(encoding="utf-8-sig")
        positive["forced_command_execution_plans_and_runtime_log_are_separate"] = (
            "c3_forced_return_command_plan.json" in forced_source
            and "c3_forced_return_execution_plan.json" in forced_source
            and "c3_forced_return_runtime_stdout_stderr.log" in forced_source
            and "actual forced execution requires the immutable command-only plan" in forced_source
        )
        negative["forced_command_plan_overwrite_rejected"] = _expect(
            lambda: forced._write_new(forced_plan_path, {}),
            "refusing to overwrite immutable forced artifact",
        )

        negative["e8g_gate_execution_failure_not_coverage"] = _expect(
            lambda: discovery._assert_e8g_gate_allows_discovery(
                {"gate_status": "fail", "error": "missing active dependency"}
            ),
            "E8g execution gate failed",
        )
        negative["missing_presentation_isolation_gate_rejected"] = _expect(
            lambda: discovery._assert_e8g_gate_allows_discovery(
                {
                    "gate_status": "matrix_row_complete",
                    "low_level_controller_requested": expected_controller,
                    "low_level_controller_applied": expected_controller,
                    "low_level_controller_request_applied_match": True,
                },
                dict(manifest["runtime_control_contract"]),
            ),
            "presentation collision isolation contract was not applied",
        )

        tampered = copy.deepcopy(manifest)
        tampered["jobs"][0]["base_seed"] += 1
        tampered_path = temp / "tampered_payload.json"
        _write(tampered_path, tampered)
        negative["tampered_payload_hash_rejected"] = _expect(
            lambda: dispatch.validate(tampered_path), "payload hash is stale"
        )

        stale_source = copy.deepcopy(manifest)
        stale_source["runtime"]["e8g_runner"]["sha256"] = "0" * 64
        stale_source = _rehash(stale_source)
        stale_source_path = temp / "stale_source.json"
        _write(stale_source_path, stale_source)
        negative["stale_source_hash_rejected"] = _expect(
            lambda: dispatch.validate(stale_source_path), "binding is missing or stale"
        )

        stale_control = copy.deepcopy(manifest)
        stale_control["runtime_control_contract"]["low_level_controller"] = (
            "phase0_velocity_limited_position_pd_v2"
            if expected_controller == "legacy_hover_pd"
            else "legacy_hover_pd"
        )
        stale_control = _rehash(stale_control)
        stale_control_path = temp / "stale_control.json"
        _write(stale_control_path, stale_control)
        expected_control_error = (
            "runtime control contract disagrees with authorization"
            if recovery_manifest
            else "runtime control contract is stale"
        )
        negative["unauthorized_runtime_control_rejected"] = _expect(
            lambda: dispatch.validate(stale_control_path), expected_control_error
        )

        protected = copy.deepcopy(manifest)
        protected["jobs"][0]["layout_id"] = "L8"
        protected = _rehash(protected)
        protected_path = temp / "protected_layout.json"
        _write(protected_path, protected)
        negative["validation_blind_layout_rejected"] = _expect(
            lambda: dispatch.validate(protected_path), "protected layout"
        )

        negative["sealed_layout_path_segment_rejected"] = _expect(
            lambda: dispatch._reject_protected_text("run root", str(temp / "L7" / "runs")),
            "protected or unresolved",
        )

        duplicate_output = copy.deepcopy(manifest)
        duplicate_output["jobs"][1]["output_dir"] = duplicate_output["jobs"][0]["output_dir"]
        duplicate_output = _rehash(duplicate_output)
        duplicate_path = temp / "duplicate_output.json"
        _write(duplicate_path, duplicate_output)
        negative["duplicate_output_rejected"] = _expect(
            lambda: dispatch.validate(duplicate_path), "outputs are missing or conflicting"
        )

        unresolved = copy.deepcopy(manifest)
        unresolved["jobs"][0]["output_dir"] = str(temp / "unresolved" / "run")
        unresolved = _rehash(unresolved)
        unresolved_path = temp / "unresolved_output.json"
        _write(unresolved_path, unresolved)
        negative["unresolved_output_rejected"] = _expect(
            lambda: dispatch.validate(unresolved_path), "protected or unresolved"
        )

        old_schema = copy.deepcopy(manifest)
        old_schema["schema"] = "md_qd_swarm_t32_actoroff_micro_job_v1"
        old_schema = _rehash(old_schema)
        old_schema_path = temp / "old_actoroff.json"
        _write(old_schema_path, old_schema)
        negative["old_actoroff_c2_manifest_rejected"] = _expect(
            lambda: dispatch.validate(old_schema_path), "wrong C3 dispatch schema"
        )

        missing_hard = _report(CandidateSet(
            desc_prime=candidate_set.desc_prime,
            public_state_hash=candidate_set.public_state_hash,
            decision_context=candidate_set.decision_context,
            candidates=candidate_set.candidates[:3],
            heuristic_default_action_id="default",
        ))
        negative["missing_required_candidate_role_rejected"] = _expect(
            lambda: discovery.select_candidate_decision([missing_hard], dict(manifest["candidate_sampling"])),
            "no strict C3 runtime CandidateSet",
        )

        hidden = _report(candidate_set)
        hidden["candidate_actions"][0]["hidden_target_coordinates"] = [[1.0, 2.0, 3.0]]
        negative["hidden_candidate_field_rejected"] = _expect(
            lambda: discovery.select_candidate_decision([hidden], dict(manifest["candidate_sampling"])),
            "no strict C3 runtime CandidateSet",
        )

        f9_audit_true = _report(candidate_set)
        f9_audit_true["candidate_actions"][0]["metadata"]["f9_target_coordinates_used"] = True
        negative["f9_target_coordinate_audit_true_rejected"] = _expect(
            lambda: discovery.select_candidate_decision([f9_audit_true], dict(manifest["candidate_sampling"])),
            "no strict C3 runtime CandidateSet",
        )

        valid_label = {
            "schema": forced.LABEL_SCHEMA,
            "closed_loop_label_training_eligible": True,
            "closed_loop_label_join_contract_status": "strict_same_candidate_set_replay_from_episode_start_v1",
            "route_executed": True,
            "route_hash": "route-hash",
            "executed_route_hash": "executed-route-hash",
            "hidden_leakage": False,
            "candidate_set_hash": candidate_set.candidate_set_hash,
            "candidate_action_id": "default",
            "return_weight_contract": C3_RETURN_WEIGHT_CONTRACT,
            "return_weights": asdict(C3_RETURN_WEIGHTS),
            "snapshot_clone": False,
            "formal_oracle_claim": False,
        }
        forced.validate_label_payload(valid_label)
        positive["strict_label_contract_positive"] = True
        no_route = copy.deepcopy(valid_label)
        no_route["executed_route_hash"] = ""
        negative["missing_executed_route_hash_rejected"] = _expect(
            lambda: forced.validate_label_payload(no_route), "lacks route/executed-route"
        )
        unfinished = copy.deepcopy(valid_label)
        unfinished["closed_loop_label_training_eligible"] = False
        negative["unfinished_route_rejected"] = _expect(
            lambda: forced.validate_label_payload(unfinished), "not training eligible"
        )
        wrong_weight = copy.deepcopy(valid_label)
        wrong_weight["return_weights"]["qd_score"] = 1.0
        negative["nonzero_qd_or_f6_weight_rejected"] = _expect(
            lambda: forced.validate_label_payload(wrong_weight), "nonzero return weight"
        )

    passed = all(positive.values()) and len(negative) == 17
    artifact = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass_c3_collection_executor_contract_smoke" if passed else "fail_c3_collection_executor_contract_smoke",
        "passed": passed,
        "isaac_started": False,
        "long_rollout_started": False,
        "positive_checks": positive,
        "negative_checks": negative,
        "source_hashes": {
            "dispatch_builder": _sha(Path(__file__).resolve().parent / "build_t32_c3_collection_dispatch_manifest.py"),
            "candidate_discovery_runner": _sha(Path(discovery.__file__).resolve()),
            "forced_return_runner": _sha(Path(forced.__file__).resolve()),
            "research_manifest": _sha(dispatch.RESEARCH_MANIFEST),
            "machine_contract": _sha(dispatch.MACHINE_CONTRACT),
            "experiment_registry": _sha(dispatch.REGISTRY),
            "e8g_runner": _sha(dispatch.E8G_RUNNER),
            "e8g_controller_bridge": _sha(dispatch.E8G_CONTROLLER_BRIDGE),
        },
        "claim_boundary": (
            "CPU-only command and fail-closed contract smoke. No Isaac process, rollout, label, "
            "training, validation, blind, RL, QD, or performance claim was produced."
        ),
    }
    _write(output.resolve(), artifact)
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    artifact = run(args.output)
    print(json.dumps({
        "gate_status": artifact["gate_status"],
        "positive_check_count": len(artifact["positive_checks"]),
        "negative_check_count": len(artifact["negative_checks"]),
        "output": str(args.output.resolve()),
    }, indent=2))
    return 0 if artifact["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
