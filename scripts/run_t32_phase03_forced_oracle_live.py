"""Execute exactly one non-legacy C2 forced action from JobManifest v2."""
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
ISAACLAB = ROOT.parents[2] / "isaaclab.bat"
BUILDER = ROOT / "scripts" / "build_t32_forced_oracle_job_manifest_v2.py"


def dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_or_append(command: list[Any], flag: str, value: str) -> list[str]:
    out = [str(item) for item in command]; positions = [index for index, item in enumerate(out[:-1]) if item == flag]
    if positions: out[positions[-1] + 1] = str(value)
    else: out += [flag, str(value)]
    return out


def report_for(gate: dict[str, Any], job: dict[str, Any]) -> dict[str, Any] | None:
    for row in list(gate.get("candidate_action_decision_reports") or []):
        context = str(row.get("t32_candidate_action_decision_context", row.get("decision_context", "")))
        update = int(row.get("t32_candidate_action_decision_policy_update_index", -999))
        if context == str(job["decision_context"]) and update == int(job["decision_update_index"]): return dict(row)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True); parser.add_argument("--job-index", type=int, required=True)
    parser.add_argument("--action-role", choices=["forced_default_anchor", "forced_nondefault_candidate"], required=True)
    parser.add_argument("--output-dir", required=True); parser.add_argument("--command-only", action="store_true")
    args = parser.parse_args(); manifest_path = Path(args.job_manifest).resolve(); output = Path(args.output_dir).resolve()
    validation = subprocess.run([sys.executable, str(BUILDER), "validate", "--job-manifest", str(manifest_path)], cwd=ROOT, text=True, capture_output=True)
    if validation.returncode: raise SystemExit("C2 JobManifest v2 validation failed: " + validation.stderr.strip())
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")); job = dict(manifest["jobs"][args.job_index])
    action = next((dict(value) for value in job["forced_actions"] if value.get("role") == args.action_role), None)
    if action is None: raise SystemExit("requested forced action role is absent")
    command = list(job["episode_input"]["e8g_command"])
    runtime = dict(dict(job.get("episode_input") or {}).get("runtime_interpreter") or {})
    runtime_python = Path(str(runtime.get("path", ""))).resolve()
    if not runtime_python.is_file() or sha(runtime_python) != str(runtime.get("sha256", "")):
        raise SystemExit("bound C2 Isaac interpreter is absent or stale")
    # The source actor-off plan must already use a direct, manifest-bound
    # interpreter.  Never substitute the runner's sys.executable: command
    # generation may itself be invoked from an unrelated utility Python.
    if len(command) < 2 or Path(str(command[0])).resolve() != runtime_python:
        raise SystemExit("source E8g command does not use the bound Isaac interpreter")
    script = Path(command[1])
    if not script.is_absolute(): script = ROOT / script
    runner = dict(dict(job.get("episode_input") or {}).get("e8g_runner") or {})
    if script != Path(str(runner.get("path", ""))).resolve() or not script.is_file() or sha(script) != str(runner.get("sha256", "")):
        raise SystemExit("source E8g command does not use the bound runner version")
    command = list(command[2:])
    command = replace_or_append(command, "--output-dir", str(output))
    # Never rewrite --policy-updates here: it is inside the source
    # CandidateSet/public-state configuration.  E8g owns a separate C2-only
    # termination extension so the forced activation is first matched under
    # the original micro configuration and only then collected through U440.
    command = replace_or_append(command, "--t32-forced-oracle-evaluation-updates", str(job["oracle_evaluation"]["policy_updates"]))
    for flag, value in (("--t32-candidate-action-selector", "forced"), ("--t32-candidate-action-runtime-selector", "forced"), ("--t32-candidate-action-post-confirm-selector", "forced"), ("--t32-forced-candidate-action-id", str(action["action_id"])), ("--t32-forced-candidate-set-hash", str(job["replay_binding"]["candidate_set_hash"])), ("--t32-forced-decision-update-index", str(job["decision_update_index"]))): command = replace_or_append(command, flag, value)
    # Direct argv preserves literal action IDs containing ``|`` without
    # relying on the shell, but the interpreter comes from the manifest.
    python_command = [str(runtime_python), str(script), *command]
    plan = {"schema": "md_qd_swarm_t32_forced_oracle_live_plan_v2", "job_manifest": str(manifest_path), "job_manifest_sha256": sha(manifest_path), "job_id": job["job_id"], "job_index": args.job_index, "action_role": args.action_role, "forced_action_id": action["action_id"], "runtime_interpreter": {"path": str(runtime_python), "sha256": sha(runtime_python)}, "launcher_mode": "direct_manifest_bound_isaac_python_argv", "e8g_python_command": python_command, "command_only": args.command_only, "snapshot_clone": False, "formal_qd_score_allowed": False, "paper_main_table_permission": False}
    dump(output / "forced_oracle_live_plan.json", plan)
    if args.command_only: print(json.dumps(plan, sort_keys=True)); return 0
    output.mkdir(parents=True, exist_ok=True); result = subprocess.run(python_command, cwd=ROOT)
    gate_path = output / "gate_decision.json"; gate = json.loads(gate_path.read_text(encoding="utf-8")) if gate_path.is_file() else {}; row = report_for(gate, job)
    expected = dict(job["replay_binding"])
    checks = {"gate_exists": gate_path.is_file(), "target_decision_exists": row is not None}
    if row:
        checks.update({"candidate_set_hash_match": str(row.get("candidate_set_hash", "")) == str(expected["candidate_set_hash"]), "public_state_hash_match": str(row.get("public_state_hash", "")) == str(expected["public_state_hash"]), "forced_selector_requested": bool(row.get("forced_candidate_selector_requested")), "forced_selector_applied": bool(row.get("forced_candidate_selector_applied")), "forced_hash_match": bool(row.get("forced_candidate_selector_hash_match")), "forced_update_match": bool(row.get("forced_candidate_selector_update_match")), "selected_action_match": str(row.get("actor_selected_action_id", "")) == str(action["action_id"]), "route_execution_ok": bool(row.get("route_execution_ok")), "route_hash_present": bool(row.get("route_hash")), "per_decision_control_handoff": bool(row.get("physical_control_handoff_applied")) and bool(row.get("physical_control_route_head_matches_command")), "per_decision_physical_response": bool(row.get("physical_control_response_observed")) and not bool(row.get("physical_control_trajectory_guard_intervened")), "per_decision_execution_hash": str(row.get("executed_route_hash_source", "")) == "per_decision_control_response_v1" and bool(row.get("executed_route_hash")), "no_direct_heuristic_override": int(row.get("heuristic_direct_override_count", 0) or 0) == 0})
    activation_ok = bool(checks) and all(bool(value) for value in checks.values())
    telemetry = {key: gate.get(key) for key in ("quality", "quality_components", "targets_found", "targets_confirmed", "confirmed_by_budget", "aurc_confirmed", "persistent_public_coverage", "quality_safety_rejected", "quality_formal_ready", "corrected_qd_score_formal_ready", "policy_update_count", "planned_policy_update_count")}
    horizon_ok = int(gate.get("policy_update_count", 0) or 0) >= int(job["oracle_evaluation"]["policy_updates"])
    artifact = {"schema": "md_qd_swarm_t32_forced_oracle_live_result_v2", "created_utc": datetime.now(timezone.utc).isoformat(), "runner_sha256": sha(Path(__file__).resolve()), "execution_returncode": result.returncode, "job_id": job["job_id"], "seed": job["seed"], "action_role": args.action_role, "forced_action_id": action["action_id"], "oracle_evaluation": dict(job["oracle_evaluation"]), "activation_checks": checks, "outcome_horizon_completed": horizon_ok, "activation_gate_status": "pass_forced_oracle_activation" if activation_ok and result.returncode == 0 else "fail_forced_oracle_activation", "decision_lineage": {key: row.get(key) if row else None for key in ("candidate_set_hash", "public_state_hash", "actor_selected_action_id", "route_hash", "executed_route_hash", "route_execution_ok")}, "quality_telemetry": telemetry, "snapshot_clone": False, "formal_qd_score_allowed": False, "paper_main_table_permission": False, "execution_ok": result.returncode == 0 and activation_ok and horizon_ok}
    dump(output / "forced_oracle_live_result.json", artifact); return 0 if artifact["execution_ok"] else 1


if __name__ == "__main__": raise SystemExit(main())
