"""Non-executing contract smoke for the C2b slate-oracle toolchain."""
from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUILDER_PATH = ROOT / "scripts" / "build_t32_c2b_slate_job_manifest.py"
LIVE_PATH = ROOT / "scripts" / "run_t32_c2b_slate_oracle_live.py"
AUDITOR_PATH = ROOT / "scripts" / "audit_t32_c2b_slate_oracle.py"
PARALLEL_PATH = ROOT / "scripts" / "run_t32_c2b_slate_oracle_parallel.py"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    builder = load_module("t32_c2b_builder_smoke", BUILDER_PATH)
    live = load_module("t32_c2b_live_smoke", LIVE_PATH)
    auditor = load_module("t32_c2b_auditor_smoke", AUDITOR_PATH)
    parallel = load_module("t32_c2b_parallel_smoke", PARALLEL_PATH)
    study = builder.registered_micro_study()
    assert study["study_id"] == "t32_c2b_slate_micro_train_innerdev9252_9255_20260711"
    assert study["decision_context"] == "runtime_retask"
    assert study["decision_update_index"] == 24
    assert study["execution_contract"]["outcome_horizon_updates"] == 440
    binding = {
        "decision_context": "runtime_retask",
        "decision_update_index": 24,
        "candidate_set_hash": "candidate-set",
        "public_state_hash": "public-state",
    }
    report = {
        "actor_selected_action_id": "default",
        "route_hash": "route",
        "executed_route_hash": "executed",
        "executed_route_hash_source": "per_decision_control_response_v1",
        "route_execution_ok": True,
        "physical_control_handoff_applied": True,
        "physical_control_route_head_matches_command": True,
        "physical_control_response_observed": True,
        "physical_control_trajectory_guard_intervened": False,
        "heuristic_direct_override_count": 0,
    }
    trace = {
        "context": "runtime_retask",
        "decision_update_index": 24,
        "candidate_set_hash": "candidate-set",
        "public_state_hash": "public-state",
        "selected_action_id": "default",
        "route_hash": "route",
        "executed_route_hash": "executed",
        "executed_route_hash_source": "per_decision_control_response_v1",
        "route_execution_ok": True,
        "physical_control_handoff_applied": True,
        "physical_control_route_head_matches_command": True,
        "physical_control_response_observed": True,
        "physical_control_trajectory_guard_intervened": False,
        "heuristic_direct_override_count": 0,
    }
    source_result = {
        "trace_schema_version": "per_decision_full_replay_binding_v2",
        "decision_trace": [trace],
    }
    assert builder.trace_for(source_result, binding, report)["selected_action_id"] == "default"
    mismatch = copy.deepcopy(source_result)
    mismatch["decision_trace"][0]["route_hash"] = "other-route"
    try:
        builder.trace_for(mismatch, binding, report)
    except builder.ContractError:
        pass
    else:
        raise AssertionError("trace/report route lineage mismatch must fail closed")
    try:
        builder.require_current_actoroff_runner({"runner_sha256": "stale"})
    except builder.ContractError:
        pass
    else:
        raise AssertionError("stale actor-off runner hash must fail closed")
    f9 = {
        "f9_ambiguity_pair_candidate": True,
        "f9_ambiguity_pair_id": "pair",
        "f9_ambiguity_pair_peer_action_id": "hard",
        "f9_ambiguity_pair_role": "useful_lower_risk_alternative",
        "hard_negative_candidate": False,
        "candidate_rank": 2,
    }
    report_with_slate = {
        "candidate_set_contract": {
            "heuristic_default_action_id": "default",
            "candidate_actions": [
                {"action_id": "default", "candidate_rank": 0},
                {
                    "action_id": "hard",
                    "candidate_rank": 1,
                    "hard_negative_candidate": True,
                    "f9_ambiguity_pair_candidate": True,
                    "f9_ambiguity_pair_id": "pair",
                    "f9_ambiguity_pair_peer_action_id": "peer",
                    "f9_ambiguity_pair_role": "tempting_myopic_hard_negative",
                },
                {"action_id": "peer", "metadata": f9},
                {
                    "action_id": "mixed",
                    "candidate_rank": 3,
                    "rl_opportunity_candidate": True,
                    "candidate_mixed_opportunity_conservative": True,
                    "hard_negative_candidate": False,
                },
            ],
        }
    }
    roles = [row["role"] for row in builder.slate_from(report_with_slate, binding)]
    assert roles == list(builder.ROLE_ORDER)
    job = {
        "scenario_cell_id": "G1T1",
        "seed": 2026079252,
        "replay_binding": {
            **binding,
            "configuration_sha256": "source-config",
            "decision_timing": {
                "decision_context": "runtime_retask",
                "decision_update_index": 24,
                "decision_time_s": 9.6,
                "source_policy_updates": 120,
                "outcome_horizon_updates": 440,
                "post_decision_horizon_updates": 416,
                "control_response_max_updates": 5,
                "early_stop_disabled": True,
            },
        },
        "oracle_evaluation": {"policy_updates": 440, "row_timeout_sec": 2400},
    }
    action = {"role": "forced_default_anchor", "action_id": "default", "estimand_role": "anchor"}
    configuration = live.execution_configuration(
        manifest={"payload_sha256": "manifest-payload"},
        job=job,
        action=action,
        process_command=["python", "runner.py", "--output-dir", "per-action", "--disable-early-stop-on-all-confirmed"],
    )
    assert configuration["early_stop_disabled"] is True
    assert configuration["row_timeout_sec"] == 2400
    assert "--output-dir" not in configuration["command_without_output_dir"]
    assert parallel.row_timeout_sec_for(job) == 2400
    try:
        parallel.row_timeout_sec_for({"oracle_evaluation": {"row_timeout_sec": 0}})
    except ValueError:
        pass
    else:
        raise AssertionError("nonpositive C2b timeout must fail closed")
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    termination_method = parallel.terminate_process_tree(sleeper)
    sleeper.wait(timeout=15)
    assert sleeper.poll() is not None
    assert auditor.strict_bool(None) is None
    assert auditor.strict_bool(False) is False
    print(
        json.dumps(
            {
                "status": "pass",
                "frozen_u24": True,
                "trace_report_crosscheck": True,
                "stale_actoroff_runner_blocked": True,
                "unique_c2b_slate": True,
                "no_early_stop_execution_config": True,
                "missing_safety_not_accepted": True,
                "source_timeout_bound": True,
                "nonpositive_timeout_blocked": True,
                "timeout_process_terminated": termination_method,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
