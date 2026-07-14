"""Execute exactly one manifest-bound action from a C2b slate oracle."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "scripts" / "build_t32_c2b_slate_job_manifest.py"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def replace_or_append(command: list[Any], flag: str, value: str) -> list[str]:
    result: list[str] = []
    index = 0
    values = [str(item) for item in command]
    while index < len(values):
        if values[index] == flag:
            if index + 1 >= len(values):
                raise ValueError(f"dangling command flag: {flag}")
            index += 2
            continue
        result.append(values[index])
        index += 1
    return [*result, flag, str(value)]


def ensure_flag(command: list[Any], flag: str) -> list[str]:
    return [str(item) for item in command if str(item) != flag] + [flag]


def command_without_output_dir(command: list[str]) -> list[str]:
    result: list[str] = []
    index = 0
    while index < len(command):
        if command[index] == "--output-dir":
            if index + 1 >= len(command):
                raise ValueError("dangling --output-dir")
            index += 2
            continue
        result.append(command[index])
        index += 1
    return result


def as_int(value: Any, default: int = -1) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def as_float(value: Any, default: float = float("nan")) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def execution_configuration(
    *,
    manifest: dict[str, Any],
    job: dict[str, Any],
    action: dict[str, Any],
    process_command: list[str],
) -> dict[str, Any]:
    binding = dict(job["replay_binding"])
    outcome = dict(job["oracle_evaluation"])
    return {
        "source_configuration_sha256": str(binding["configuration_sha256"]),
        "job_manifest_payload_sha256": str(manifest["payload_sha256"]),
        "scenario_cell_id": str(job["scenario_cell_id"]),
        "seed": int(job["seed"]),
        "decision_context": str(binding["decision_context"]),
        "decision_update_index": int(binding["decision_update_index"]),
        "public_state_hash": str(binding["public_state_hash"]),
        "candidate_set_hash": str(binding["candidate_set_hash"]),
        "decision_timing": dict(binding["decision_timing"]),
        "forced_action": {
            "role": str(action["role"]),
            "action_id": str(action["action_id"]),
            "estimand_role": str(action["estimand_role"]),
        },
        "outcome_horizon_updates": int(outcome["policy_updates"]),
        "row_timeout_sec": int(outcome["row_timeout_sec"]),
        "early_stop_disabled": "--disable-early-stop-on-all-confirmed" in process_command,
        "command_without_output_dir": command_without_output_dir(process_command),
    }


def report_for(gate: dict[str, Any], job: dict[str, Any]) -> dict[str, Any] | None:
    binding = dict(job["replay_binding"])
    matches = [
        dict(row)
        for row in list(gate.get("candidate_action_decision_reports") or [])
        if str(row.get("t32_candidate_action_decision_context", row.get("decision_context", "")))
        == str(binding["decision_context"])
        and as_int(row.get("t32_candidate_action_decision_policy_update_index", row.get("decision_update_index")))
        == as_int(binding["decision_update_index"])
        and str(row.get("candidate_set_hash", "")) == str(binding["candidate_set_hash"])
        and str(row.get("public_state_hash", "")) == str(binding["public_state_hash"])
    ]
    return matches[0] if len(matches) == 1 else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    parser.add_argument("--job-index", type=int, required=True)
    parser.add_argument("--action-role", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--command-only", action="store_true")
    args = parser.parse_args()
    manifest_path, output = Path(args.job_manifest).resolve(), Path(args.output_dir).resolve()
    validation = subprocess.run(
        [sys.executable, str(BUILDER), "validate", "--job-manifest", str(manifest_path)],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if validation.returncode:
        raise SystemExit("C2b JobManifest validation failed: " + validation.stderr.strip())
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if not 0 <= args.job_index < len(manifest.get("jobs") or []):
        raise SystemExit("job-index out of range")
    job = dict(manifest["jobs"][args.job_index])
    action = next((dict(value) for value in list(job.get("forced_actions") or []) if value.get("role") == args.action_role), None)
    if action is None:
        raise SystemExit("requested C2b slate action role is absent")
    command = list(dict(job["episode_input"])["e8g_command"])
    runtime = dict(dict(job["episode_input"])["runtime_interpreter"])
    runtime_path = Path(str(runtime["path"])).resolve()
    if not runtime_path.is_file() or sha(runtime_path) != str(runtime["sha256"]):
        raise SystemExit("bound C2b Isaac interpreter is absent or stale")
    e8g_runner = dict(dict(job["episode_input"])["e8g_runner"])
    runner_path = Path(str(e8g_runner["path"])).resolve()
    if not runner_path.is_file() or sha(runner_path) != str(e8g_runner["sha256"]):
        raise SystemExit("bound C2b E8g runner is absent or stale")
    if len(command) < 2 or Path(str(command[0])).resolve() != runtime_path or Path(str(command[1])).resolve() != runner_path:
        raise SystemExit("C2b source command is not bound to manifest runtime/runner")
    arguments = list(command[2:])
    arguments = replace_or_append(arguments, "--output-dir", str(output))
    arguments = replace_or_append(arguments, "--public-manifest", str(job["episode_input"]["public_manifest"]))
    arguments = replace_or_append(arguments, "--hidden-manifest", str(job["episode_input"]["hidden_manifest"]))
    arguments = replace_or_append(arguments, "--smoke-seed", str(job["seed"]))
    arguments = replace_or_append(arguments, "--t32-forced-oracle-evaluation-updates", str(dict(job["oracle_evaluation"])["policy_updates"]))
    for flag, value in (
        ("--t32-candidate-action-selector", "forced"),
        ("--t32-candidate-action-runtime-selector", "forced"),
        ("--t32-candidate-action-post-confirm-selector", "forced"),
        ("--t32-forced-candidate-action-id", str(action["action_id"])),
        ("--t32-forced-candidate-set-hash", str(dict(job["replay_binding"])["candidate_set_hash"])),
        ("--t32-forced-decision-update-index", str(job["decision_update_index"])),
    ):
        arguments = replace_or_append(arguments, flag, value)
    arguments = ensure_flag(arguments, "--disable-early-stop-on-all-confirmed")
    process_command = [str(runtime_path), str(runner_path), *arguments]
    execution_configuration_payload = execution_configuration(
        manifest=manifest,
        job=job,
        action=action,
        process_command=process_command,
    )
    execution_configuration_sha256 = canonical_sha(execution_configuration_payload)
    plan = {
        "schema": "md_qd_swarm_t32_c2b_slate_live_plan_v2",
        "job_manifest": str(manifest_path),
        "job_manifest_sha256": sha(manifest_path),
        "job_manifest_payload_sha256": manifest["payload_sha256"],
        "job_id": job["job_id"],
        "scenario_cell_id": job["scenario_cell_id"],
        "job_index": args.job_index,
        "action_role": args.action_role,
        "forced_action_id": action["action_id"],
        "action_estimand_role": action["estimand_role"],
        "runtime_interpreter": {"path": str(runtime_path), "sha256": sha(runtime_path)},
        "launcher_mode": "direct_manifest_bound_isaac_python_argv",
        "e8g_python_command": process_command,
        "execution_configuration": execution_configuration_payload,
        "execution_configuration_sha256": execution_configuration_sha256,
        "command_only": args.command_only,
        "snapshot_clone": False,
        "formal_qd_score_allowed": False,
        "paper_main_table_permission": False,
    }
    dump(output / "c2b_slate_live_plan.json", plan)
    if args.command_only:
        print(json.dumps(plan, sort_keys=True))
        return 0
    output.mkdir(parents=True, exist_ok=True)
    process = subprocess.run(process_command, cwd=ROOT)
    gate_path = output / "gate_decision.json"
    gate = json.loads(gate_path.read_text(encoding="utf-8")) if gate_path.is_file() else {}
    row = report_for(gate, job)
    binding = dict(job["replay_binding"])
    timing = dict(binding["decision_timing"])
    checks: dict[str, bool] = {
        "gate_exists": gate_path.is_file(),
        "target_decision_exists": row is not None,
        "gate_seed_match": as_int(gate.get("smoke_seed")) == as_int(job["seed"]),
        "gate_public_manifest_hash_match": str(gate.get("public_manifest_hash_sha256", "")) == str(job["episode_input"]["public_manifest_sha256"]),
        "gate_hidden_manifest_hash_match": str(gate.get("hidden_manifest_hash_sha256", "")) == str(job["episode_input"]["hidden_manifest_sha256"]),
    }
    if row:
        checks.update(
            {
                "candidate_set_hash_match": str(row.get("candidate_set_hash", "")) == str(binding["candidate_set_hash"]),
                "public_state_hash_match": str(row.get("public_state_hash", "")) == str(binding["public_state_hash"]),
                "forced_selector_requested": bool(row.get("forced_candidate_selector_requested")),
                "forced_selector_applied": bool(row.get("forced_candidate_selector_applied")),
                "forced_hash_match": bool(row.get("forced_candidate_selector_hash_match")),
                "forced_update_match": bool(row.get("forced_candidate_selector_update_match")),
                "forced_update_index_bound": as_int(row.get("t32_forced_decision_update_index")) == as_int(binding["decision_update_index"]),
                "selected_action_match": str(row.get("actor_selected_action_id", "")) == str(action["action_id"]),
                "route_execution_ok": bool(row.get("route_execution_ok")),
                "per_decision_control_handoff": bool(row.get("physical_control_handoff_applied")) and bool(row.get("physical_control_route_head_matches_command")),
                "per_decision_physical_response": bool(row.get("physical_control_response_observed")) and not bool(row.get("physical_control_trajectory_guard_intervened")),
                "per_decision_execution_hash": str(row.get("executed_route_hash_source", "")) == "per_decision_control_response_v1" and bool(row.get("executed_route_hash")),
                "no_direct_heuristic_override": as_int(row.get("heuristic_direct_override_count"), 0) == 0,
                "decision_time_match": abs(
                    as_float(row.get("t32_candidate_action_decision_time_s"))
                    - as_float(timing["decision_time_s"])
                ) <= 1e-9,
                "response_window_match": as_int(row.get("physical_control_response_max_updates"))
                == as_int(timing["control_response_max_updates"]),
            }
        )
    outcome = dict(job["oracle_evaluation"])
    outcome_horizon_updates = as_int(outcome.get("policy_updates"), 0)
    observed_decision_update = as_int(
        row.get("t32_candidate_action_decision_policy_update_index") if row else None
    )
    observed_post_decision_horizon = (
        None
        if observed_decision_update < 0
        else as_int(gate.get("policy_update_count"), 0) - observed_decision_update
    )
    horizon_ok = (
        as_int(gate.get("policy_update_count"), 0) == outcome_horizon_updates
        and gate.get("early_success_stop") is False
        and observed_post_decision_horizon == as_int(timing["post_decision_horizon_updates"])
        and observed_post_decision_horizon is not None
        and observed_post_decision_horizon > as_int(timing["control_response_max_updates"])
    )
    checks["exact_u440_horizon"] = bool(horizon_ok)
    activation_ok = bool(checks) and all(checks.values())
    telemetry = {
        key: gate.get(key)
        for key in (
            "quality",
            "quality_components",
            "targets_found",
            "targets_confirmed",
            "confirmed_by_budget",
            "aurc_confirmed",
            "persistent_public_coverage",
            "quality_safety_rejected",
            "quality_formal_ready",
            "policy_update_count",
            "planned_policy_update_count",
            "early_success_stop",
        )
    }
    artifact = {
        "schema": "md_qd_swarm_t32_c2b_slate_live_result_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "runner_sha256": sha(Path(__file__).resolve()),
        "job_manifest": str(manifest_path),
        "job_manifest_sha256": sha(manifest_path),
        "job_manifest_payload_sha256": manifest["payload_sha256"],
        "execution_returncode": process.returncode,
        "job_id": job["job_id"],
        "scenario_cell_id": job["scenario_cell_id"],
        "seed": job["seed"],
        "action_role": args.action_role,
        "forced_action_id": action["action_id"],
        "action_estimand_role": action["estimand_role"],
        "replay_binding": binding,
        "execution_configuration": execution_configuration_payload,
        "execution_configuration_sha256": execution_configuration_sha256,
        "oracle_evaluation": outcome,
        "activation_checks": checks,
        "outcome_horizon_completed": horizon_ok,
        "activation_gate_status": "pass_c2b_slate_activation" if activation_ok and process.returncode == 0 else "fail_c2b_slate_activation",
        "decision_lineage": {
            key: row.get(key) if row else None
            for key in (
                "candidate_set_hash",
                "public_state_hash",
                "t32_candidate_action_decision_context",
                "t32_candidate_action_decision_policy_update_index",
                "t32_candidate_action_decision_time_s",
                "actor_selected_action_id",
                "route_hash",
                "executed_route_hash",
                "route_execution_ok",
            )
        },
        "post_decision_horizon_updates": observed_post_decision_horizon,
        "quality_telemetry": telemetry,
        "snapshot_clone": False,
        "formal_qd_score_allowed": False,
        "paper_main_table_permission": False,
        "execution_ok": process.returncode == 0 and activation_ok and horizon_ok,
    }
    dump(output / "c2b_slate_live_result.json", artifact)
    return 0 if artifact["execution_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
