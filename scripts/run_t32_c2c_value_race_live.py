"""Execute one manifest-bound C2c development-race action through U220."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
VALIDATOR = ROOT / "scripts" / "build_t32_c2c_development_race_manifest.py"


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def _replace(command: list[Any], flag: str, value: str) -> list[str]:
    result: list[str] = []; values = [str(v) for v in command]; index = 0
    while index < len(values):
        if values[index] == flag:
            if index + 1 >= len(values): raise ValueError(f"dangling flag: {flag}")
            index += 2; continue
        result.append(values[index]); index += 1
    return [*result, flag, str(value)]


def _ensure(command: list[Any], flag: str) -> list[str]:
    return [str(v) for v in command if str(v) != flag] + [flag]


def _as_int(value: Any, default: int = -1) -> int:
    try: return int(value)
    except (TypeError, ValueError): return default


def _as_float(value: Any, default: float = float("nan")) -> float:
    try: return float(value)
    except (TypeError, ValueError): return default


def _report(gate: dict[str, Any], job: dict[str, Any]) -> dict[str, Any] | None:
    binding = dict(job["replay_binding"]); matches = []
    for value in list(gate.get("candidate_action_decision_reports") or []):
        row = dict(value)
        context = str(row.get("t32_candidate_action_decision_context", row.get("decision_context", "")))
        update = _as_int(row.get("t32_candidate_action_decision_policy_update_index", row.get("decision_update_index")))
        if context == job["decision_context"] and update == int(job["decision_update_index"]) and str(row.get("candidate_set_hash")) == binding["candidate_set_hash"] and str(row.get("public_state_hash")) == binding["public_state_hash"]:
            matches.append(row)
    return matches[0] if len(matches) == 1 else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--job-manifest", required=True); parser.add_argument("--job-index", type=int, required=True); parser.add_argument("--action-role", required=True); parser.add_argument("--output-dir", required=True); parser.add_argument("--command-only", action="store_true"); args = parser.parse_args()
    manifest_path = Path(args.job_manifest).resolve(); output = Path(args.output_dir).resolve()
    validation = subprocess.run([sys.executable, str(VALIDATOR), "validate", "--job-manifest", str(manifest_path)], cwd=ROOT, text=True, capture_output=True, timeout=180)
    if validation.returncode: raise SystemExit("C2c development-race manifest validation failed: " + validation.stderr.strip() + validation.stdout.strip())
    manifest = _read(manifest_path)
    if not 0 <= args.job_index < len(manifest["jobs"]): raise SystemExit("job-index out of range")
    job = dict(manifest["jobs"][args.job_index]); action = next((dict(v) for v in job["actions"] if v.get("role") == args.action_role), None)
    if action is None: raise SystemExit("requested action role is absent")
    command = list(dict(job["episode_input"])["command"])
    if len(command) < 2 or not Path(command[0]).is_file() or not Path(command[1]).is_file(): raise SystemExit("bound runtime command is missing")
    arguments = list(command[2:])
    for flag, value in (
        ("--output-dir", str(output)), ("--public-manifest", job["episode_input"]["public_manifest"]), ("--hidden-manifest", job["episode_input"]["hidden_manifest"]), ("--smoke-seed", str(job["seed"])),
        ("--t32-forced-oracle-evaluation-updates", str(job["evaluation"]["policy_updates"])), ("--t32-candidate-action-selector", "forced"), ("--t32-candidate-action-runtime-selector", "forced"), ("--t32-candidate-action-post-confirm-selector", "forced"),
        ("--t32-forced-candidate-action-id", action["action_id"]), ("--t32-forced-candidate-set-hash", job["replay_binding"]["candidate_set_hash"]), ("--t32-forced-decision-update-index", str(job["decision_update_index"])),
    ): arguments = _replace(arguments, flag, str(value))
    arguments = _ensure(arguments, "--disable-early-stop-on-all-confirmed")
    process_command = [str(command[0]), str(command[1]), *arguments]
    config = {"manifest_payload_sha256": manifest["payload_sha256"], "job_id": job["job_id"], "seed": job["seed"], "action_role": args.action_role, "action_id": action["action_id"], "candidate_set_hash": job["replay_binding"]["candidate_set_hash"], "public_state_hash": job["replay_binding"]["public_state_hash"], "decision_update_index": job["decision_update_index"], "outcome_horizon_updates": job["evaluation"]["policy_updates"], "command": process_command}
    plan = {"schema": "md_qd_swarm_t32_c2c_value_race_live_plan_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "job_manifest": str(manifest_path), "job_manifest_sha256": _sha(manifest_path), "job_index": args.job_index, "job_id": job["job_id"], "seed": job["seed"], "action_role": args.action_role, "forced_action_id": action["action_id"], "execution_configuration": config, "execution_configuration_sha256": _canonical_sha(config), "command_only": bool(args.command_only), "training_permission": False, "confirmation_permission": False}
    _write(output / "c2c_value_race_live_plan.json", plan)
    if args.command_only: print(json.dumps(plan, sort_keys=True)); return 0
    process = subprocess.run(process_command, cwd=ROOT)
    gate_path = output / "gate_decision.json"; visual_path = output / "visual_integrity_gate.json"; provenance_path = output / "external_contact_provenance_v2.json"
    gate = _read(gate_path) if gate_path.is_file() else {}; visual = _read(visual_path) if visual_path.is_file() else {}; provenance = _read(provenance_path) if provenance_path.is_file() else {}; row = _report(gate, job)
    horizon = int(job["evaluation"]["policy_updates"]); observed_update = _as_int(row.get("t32_candidate_action_decision_policy_update_index") if row else None); post_horizon = _as_int(gate.get("policy_update_count"), 0) - observed_update if observed_update >= 0 else None
    checks = {
        "gate_exists": gate_path.is_file(), "target_decision_exists": row is not None, "seed_match": _as_int(gate.get("smoke_seed")) == int(job["seed"]),
        "candidate_set_hash_match": bool(row) and str(row.get("candidate_set_hash")) == job["replay_binding"]["candidate_set_hash"], "public_state_hash_match": bool(row) and str(row.get("public_state_hash")) == job["replay_binding"]["public_state_hash"],
        "forced_selector_applied": bool(row) and bool(row.get("forced_candidate_selector_applied")), "selected_action_match": bool(row) and str(row.get("actor_selected_action_id")) == action["action_id"], "route_execution_ok": bool(row) and bool(row.get("route_execution_ok")),
        "executed_route_hash_present": bool(row) and bool(row.get("executed_route_hash")), "exact_outcome_horizon": _as_int(gate.get("policy_update_count"), 0) == horizon and gate.get("early_success_stop") is False and post_horizon is not None and post_horizon == horizon - int(job["decision_update_index"]),
        "visual_integrity": bool(visual.get("video_export_allowed")), "external_contact": bool(provenance.get("external_contact_gate_pass")),
    }
    telemetry = {key: gate.get(key) for key in ("quality", "quality_components", "targets_found", "targets_confirmed", "confirmed_by_budget", "aurc_confirmed", "persistent_public_coverage", "quality_safety_rejected", "policy_update_count", "early_success_stop")}
    execution_ok = process.returncode == 0 and all(checks.values())
    artifact = {"schema": "md_qd_swarm_t32_c2c_value_race_live_result_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "job_manifest": str(manifest_path), "job_manifest_sha256": _sha(manifest_path), "job_manifest_payload_sha256": manifest["payload_sha256"], "job_id": job["job_id"], "seed": job["seed"], "scenario_cell_id": job["scenario_cell_id"], "action_role": args.action_role, "forced_action_id": action["action_id"], "candidate_sources": action["candidate_sources"], "public_candidate_features": action["public_candidate_features"], "candidate_rank_ignored": action.get("candidate_rank_ignored"), "f9_proxy_role_ignored": action.get("f9_proxy_role_ignored"), "execution_returncode": process.returncode, "activation_checks": checks, "quality_telemetry": telemetry, "post_decision_horizon_updates": post_horizon, "visual_integrity_gate_status": visual.get("gate_status"), "external_collider_max_force_n": provenance.get("authoritative_external_collider_max_force_n"), "execution_ok": execution_ok, "training_permission": False, "confirmation_permission": False}
    _write(output / "c2c_value_race_live_result.json", artifact)
    return 0 if execution_ok else 1


if __name__ == "__main__": raise SystemExit(main())
