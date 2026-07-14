"""Run one descriptor-selected action from a C1b fixed-slate smoke manifest."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_t32_c1b_live_fixed_slate_smoke_manifest import validate  # noqa: E402
from scripts.run_t32_c2b_slate_oracle_live import ensure_flag, replace_or_append  # noqa: E402


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def as_int(value: Any, default: int = -1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def report_for(gate: dict[str, Any], job: dict[str, Any]) -> dict[str, Any] | None:
    matches = [
        dict(row)
        for row in list(gate.get("candidate_action_decision_reports") or [])
        if str(row.get("t32_candidate_action_decision_context", row.get("decision_context", "")))
        == str(job["decision_context"])
        and as_int(row.get("t32_candidate_action_decision_policy_update_index", row.get("decision_update_index")))
        == as_int(job["decision_update_index"])
        and str(row.get("candidate_set_hash") or "") == str(job["source_live_candidate_set_hash"])
        and str(row.get("public_state_hash") or "") == str(job["source_public_state_hash"])
    ]
    return matches[0] if len(matches) == 1 else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    parser.add_argument("--job-index", type=int, required=True)
    parser.add_argument("--arm", choices=("descriptor_a", "descriptor_b"), required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--command-only", action="store_true")
    args = parser.parse_args()
    manifest_path = Path(args.job_manifest).resolve()
    output = Path(args.output_dir).resolve()
    manifest = validate(manifest_path)
    jobs = list(manifest["jobs"])
    if not 0 <= args.job_index < len(jobs):
        raise SystemExit("job-index out of range")
    job = dict(jobs[args.job_index])
    arm = next((dict(value) for value in list(job["arms"]) if value.get("arm") == args.arm), None)
    if arm is None:
        raise SystemExit("requested descriptor arm is absent")
    runtime = Path(str(job["runtime_interpreter"]["path"])).resolve()
    runner = Path(str(job["visual_safe_runner"]["path"])).resolve()
    if sha(runtime) != str(job["runtime_interpreter"]["sha256"]) or sha(runner) != str(job["visual_safe_runner"]["sha256"]):
        raise SystemExit("bound runtime or visual-safe runner is stale")
    source = [str(value) for value in list(job["source_command"])]
    if len(source) < 2 or Path(source[0]).resolve() != runtime or Path(source[1]).resolve() != runner:
        raise SystemExit("source command does not match bound runtime/runner")
    arguments = source[2:]
    for flag, value in (
        ("--output-dir", str(output)),
        ("--public-manifest", str(job["public_manifest"])),
        ("--hidden-manifest", str(job["hidden_manifest"])),
        ("--smoke-seed", str(job["seed"])),
        ("--t32-forced-oracle-evaluation-updates", str(job["outcome_horizon_updates"])),
        ("--t32-candidate-action-selector", "forced"),
        ("--t32-candidate-action-runtime-selector", "forced"),
        ("--t32-candidate-action-post-confirm-selector", "forced"),
        ("--t32-forced-candidate-action-id", str(arm["live_forced_action_id"])),
        ("--t32-forced-candidate-set-hash", str(job["source_live_candidate_set_hash"])),
        ("--t32-forced-decision-update-index", str(job["decision_update_index"])),
    ):
        arguments = replace_or_append(arguments, flag, value)
    arguments = ensure_flag(arguments, "--disable-early-stop-on-all-confirmed")
    command = [str(runtime), str(runner), *arguments]
    manifest_v2 = str(manifest.get("schema")) == "md_qd_swarm_t32_c1b_live_fixed_slate_smoke_manifest_v2"
    plan = {
        "schema": "md_qd_swarm_t32_c1b_live_fixed_slate_row_plan_v2" if manifest_v2 else "md_qd_swarm_t32_c1b_live_fixed_slate_row_plan_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "job_manifest": str(manifest_path),
        "job_manifest_sha256": sha(manifest_path),
        "job_manifest_payload_sha256": manifest["payload_sha256"],
        "job_id": job["job_id"],
        "job_index": args.job_index,
        "arm": args.arm,
        "offline_actor_descriptor_token": arm["descriptor_token"],
        "offline_actor_descriptor_hash": arm["descriptor_hash"],
        "forced_action_id": arm["live_forced_action_id"],
        "source_candidate_set_hash": job["source_live_candidate_set_hash"],
        "source_public_state_hash": job["source_public_state_hash"],
        "command": command,
        "command_only": args.command_only,
        "claim_boundary": "Offline descriptor-conditioned selection followed by matched live forced execution; C1b construction smoke only.",
    }
    dump(output / "c1b_fixed_slate_row_plan.json", plan)
    if args.command_only:
        print(json.dumps(plan, sort_keys=True))
        return 0

    process = subprocess.run(command, cwd=ROOT)
    gate_path = output / "gate_decision.json"
    gate = read(gate_path) if gate_path.is_file() else {}
    row = report_for(gate, job)
    visual_path = output / "visual_integrity_gate.json"
    visual = read(visual_path) if visual_path.is_file() else {}
    provenance_path = output / "external_contact_provenance_v2.json"
    provenance = read(provenance_path) if provenance_path.is_file() else {}
    checks: dict[str, bool] = {
        "process_returncode_zero": process.returncode == 0,
        "gate_exists": gate_path.is_file(),
        "target_decision_exists": row is not None,
        "seed_match": as_int(gate.get("smoke_seed")) == as_int(job["seed"]),
        "public_manifest_hash_match": str(gate.get("public_manifest_hash_sha256") or "") == str(job["public_manifest_sha256"]),
        "hidden_manifest_hash_match": str(gate.get("hidden_manifest_hash_sha256") or "") == str(job["hidden_manifest_sha256"]),
        "exact_smoke_horizon": as_int(gate.get("policy_update_count")) == as_int(job["outcome_horizon_updates"]),
        "early_stop_disabled": gate.get("early_success_stop") is False,
        "external_contact_gate_pass": bool(provenance.get("external_contact_gate_pass")),
        "external_contact_threshold_unchanged": float(provenance.get("hard_contact_threshold_n", -1.0)) == 0.20
        and provenance.get("threshold_changed") is False,
        "visual_integrity_gate_pass": bool(visual.get("video_export_allowed")),
        "visual_min_separation_gate_unchanged": float(gate.get("visual_agent_clearance_m", -1.0)) == 0.75,
    }
    if manifest_v2:
        checks.update(
            {
                "visual_guard_buffer_exact": float(gate.get("visual_guard_buffer_m", -1.0)) == 0.02,
                "visual_guard_effective_clearance_exact": float(
                    gate.get("visual_guard_effective_clearance_m", -1.0)
                ) == 0.77,
                "visual_guard_buffer_gate_pass": gate.get("visual_guard_buffer_gate_pass") is True,
                "scientific_parameters_unchanged": dict(job.get("execution_amendment") or {}).get(
                    "scientific_parameters_changed"
                ) is False,
            }
        )
    if row is not None:
        checks.update(
            {
                "candidate_set_hash_match": str(row.get("candidate_set_hash") or "") == str(job["source_live_candidate_set_hash"]),
                "public_state_hash_match": str(row.get("public_state_hash") or "") == str(job["source_public_state_hash"]),
                "forced_selector_applied": bool(row.get("forced_candidate_selector_requested"))
                and bool(row.get("forced_candidate_selector_applied"))
                and bool(row.get("forced_candidate_selector_hash_match"))
                and bool(row.get("forced_candidate_selector_update_match")),
                "selected_action_match": str(row.get("actor_selected_action_id") or "") == str(arm["live_forced_action_id"]),
                "route_execution_ok": bool(row.get("route_execution_ok")),
                "physical_handoff": bool(row.get("physical_control_handoff_applied"))
                and bool(row.get("physical_control_route_head_matches_command")),
                "physical_response": bool(row.get("physical_control_response_observed"))
                and not bool(row.get("physical_control_trajectory_guard_intervened")),
                "executed_route_lineage": str(row.get("executed_route_hash_source") or "") == "per_decision_control_response_v1"
                and bool(row.get("executed_route_hash")),
                "no_heuristic_override": as_int(row.get("heuristic_direct_override_count"), 0) == 0,
            }
        )
    execution_ok = bool(checks) and all(checks.values())
    result = {
        "schema": "md_qd_swarm_t32_c1b_live_fixed_slate_row_result_v2" if manifest_v2 else "md_qd_swarm_t32_c1b_live_fixed_slate_row_result_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "job_manifest": str(manifest_path),
        "job_manifest_sha256": sha(manifest_path),
        "job_manifest_payload_sha256": manifest["payload_sha256"],
        "job_manifest_schema": manifest["schema"],
        "job_id": job["job_id"],
        "job_index": args.job_index,
        "seed": job["seed"],
        "arm": args.arm,
        "descriptor_token": arm["descriptor_token"],
        "descriptor_hash": arm["descriptor_hash"],
        "semantic_action_id": arm["semantic_action_id"],
        "forced_action_id": arm["live_forced_action_id"],
        "decision_context": job["decision_context"],
        "decision_update_index": job["decision_update_index"],
        "source_candidate_set_hash": job["source_live_candidate_set_hash"],
        "source_public_state_hash": job["source_public_state_hash"],
        "execution_returncode": process.returncode,
        "checks": checks,
        "execution_ok": execution_ok,
        "gate_status": "pass_c1b_live_fixed_slate_row_execution" if execution_ok else "fail_c1b_live_fixed_slate_row_execution",
        "decision_lineage": {
            key: row.get(key) if row else None
            for key in (
                "candidate_set_hash",
                "public_state_hash",
                "actor_selected_action_id",
                "actor_selected_agent_id",
                "actor_selected_public_cell_index",
                "actor_selected_public_cell_xyz",
                "route_hash",
                "executed_route_hash",
                "executed_route_hash_source",
                "physical_control_command_target_xyz",
                "physical_control_root_before_xyz",
                "physical_control_root_after_xyz",
                "physical_control_distance_reduction_m",
            )
        },
        "formal_descriptor_causality_established": False,
        "c3_permission": False,
        "c4_permission": False,
    }
    dump(output / "c1b_fixed_slate_row_result.json", result)
    return 0 if execution_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
