"""Build and validate the non-legacy C2 forced-oracle JobManifest v2.

The v1 candidate list is only an input diagnostic.  This program binds each
C2 row to a validated actor-off trace, its exact E8g command, contracts and
recorded public-state activation.  A row contains a forced-default anchor and
one pre-existing non-default candidate; it never creates a candidate.
"""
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
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
MACHINE = PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"
BEHAVIOR = PLAN / "T32_BEHAVIOR_PRESSURE_CONTRACT_2026-07-11.json"
ACTOROFF_VALIDATOR = ROOT / "scripts" / "build_t32_actoroff_micro_job_manifest.py"
SCHEMA = "md_qd_swarm_t32_forced_oracle_job_manifest_v2"
PROTOCOL = "matched_public_state_replay_forced_candidate_oracle"


class ContractError(ValueError):
    pass


def read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ContractError(f"JSON root must be an object: {path}")
    return value


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def resolve(text: str, *, base: Path = ROOT, exists: bool = True) -> Path:
    value = str(text or "").strip()
    if not value:
        raise ContractError("required path is empty")
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    path = path.resolve()
    if exists and not path.exists():
        raise ContractError(f"required path missing: {path}")
    return path


def command_value(command: list[Any], flag: str) -> str:
    for index, value in enumerate(command[:-1]):
        if str(value) == flag:
            return str(command[index + 1])
    return ""


def validate_actoroff(path: Path) -> dict[str, Any]:
    result = subprocess.run([sys.executable, str(ACTOROFF_VALIDATOR), "validate", "--job-manifest", str(path)], cwd=ROOT, text=True, capture_output=True)
    if result.returncode:
        raise ContractError("source actor-off JobManifest no longer validates: " + result.stderr.strip())
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise ContractError("source actor-off validator emitted invalid JSON") from exc


def source_from_v1(row: dict[str, Any]) -> dict[str, Any]:
    baseline = resolve(str(row.get("baseline_gate_decision", "")))
    plan_path = baseline.parent / "actoroff_micro_live_plan.json"
    result_path = baseline.parent / "actoroff_micro_live_result.json"
    plan = read(plan_path)
    actoroff_result = read(result_path)
    job_path = resolve(str(plan.get("job_manifest", "")))
    actoroff = validate_actoroff(job_path)
    command = list(plan.get("e8g_command") or [])
    if not command:
        raise ContractError(f"source plan has no e8g command: {plan_path}")
    runtime_interpreter = dict(plan.get("runtime_interpreter") or {})
    runtime_path = resolve(str(runtime_interpreter.get("path", "")))
    if sha(runtime_path) != str(runtime_interpreter.get("sha256", "")):
        raise ContractError("source plan Isaac interpreter hash is stale")
    if not command or Path(str(command[0])).resolve() != runtime_path:
        raise ContractError("source E8g command is not bound to its manifest Isaac interpreter")
    e8g_runner = dict(plan.get("runtime_e8g_runner") or {})
    e8g_runner_path = resolve(str(e8g_runner.get("path", "")))
    if sha(e8g_runner_path) != str(e8g_runner.get("sha256", "")):
        raise ContractError("source plan E8g runner hash is stale")
    if len(command) < 2 or Path(str(command[1])).resolve() != e8g_runner_path:
        raise ContractError("source E8g command is not bound to its manifest runner")
    binding = dict(row.get("matched_public_state_replay_binding") or {})
    required_binding = ("seed", "candidate_set_hash", "public_state_hash", "decision_update_index", "configuration_sha256")
    missing = [key for key in required_binding if binding.get(key) in (None, "")]
    if missing:
        raise ContractError(f"v1 candidate row lacks matched-replay fields {missing}")
    if not bool(actoroff_result.get("execution_ok", False)):
        raise ContractError("source actor-off result is not execution_ok")
    if str(actoroff_result.get("lineage_gate_status", "")) != "pass_actoroff_execution_lineage":
        raise ContractError("source actor-off result did not pass strengthened lineage")
    matching_trace = [
        dict(item)
        for item in list(actoroff_result.get("decision_trace") or [])
        if str(item.get("context", "")) == str(row.get("decision_context", ""))
        and str(item.get("candidate_set_hash", "")) == str(binding.get("candidate_set_hash", ""))
    ]
    if not matching_trace:
        raise ContractError("source actor-off result has no matching execution trace for the replay binding")
    if not all(
        bool(item.get("route_execution_ok", False))
        and bool(item.get("physical_control_handoff_applied", False))
        and bool(item.get("physical_control_route_head_matches_command", False))
        and bool(item.get("physical_control_response_observed", False))
        and not bool(item.get("physical_control_trajectory_guard_intervened", False))
        and str(item.get("executed_route_hash", ""))
        and str(item.get("executed_route_hash_source", ""))
        == "per_decision_control_response_v1"
        for item in matching_trace
    ):
        raise ContractError("source actor-off matching execution trace violates strengthened lineage")
    seed = int(row.get("seed", -1))
    if seed not in list(actoroff.get("train_side", {}).get("seeds") or []):
        raise ContractError(f"seed {seed} is not bound by actor-off JobManifest")
    if int(binding["seed"]) != seed:
        raise ContractError("v1 row seed and matched replay seed differ")
    if int(command_value(command, "--smoke-seed") or -1) != seed:
        raise ContractError("source E8g command seed differs from source trace")
    public = resolve(command_value(command, "--public-manifest"))
    hidden = resolve(command_value(command, "--hidden-manifest"))
    default = str(row.get("heuristic_default_action_id", ""))
    alternatives = [str(value) for value in list(row.get("forced_candidate_action_ids") or []) if str(value) and str(value) != default]
    if not default or not alternatives:
        raise ContractError("each C2 seed requires an anchor default and a non-default candidate")
    chosen = alternatives[0]
    return {
        "seed": seed,
        "decision_context": str(row.get("decision_context", "")),
        "decision_update_index": int(row.get("decision_update_index", -999)),
        "replay_binding": binding,
        "source_actoroff": {
            "gate_decision_path": str(baseline), "gate_decision_sha256": sha(baseline),
            "plan_path": str(plan_path), "plan_sha256": sha(plan_path),
            "result_path": str(result_path), "result_sha256": sha(result_path),
            "result_lineage_gate_status": str(actoroff_result.get("lineage_gate_status", "")),
            "job_manifest_path": str(job_path), "job_manifest_sha256": sha(job_path),
            "job_payload_sha256": str(actoroff.get("payload_sha256", "")),
            "runner_path": str(ROOT / "scripts" / "run_t32_phase03_actoroff_micro_live.py"),
            "runner_sha256": sha(ROOT / "scripts" / "run_t32_phase03_actoroff_micro_live.py"),
        },
        "episode_input": {
            "e8g_command": command,
            "runtime_interpreter": {"path": str(runtime_path), "sha256": sha(runtime_path)},
            "e8g_runner": {"path": str(e8g_runner_path), "sha256": sha(e8g_runner_path)},
            "public_manifest": str(public), "public_manifest_sha256": sha(public),
            "hidden_manifest": str(hidden), "hidden_manifest_sha256": sha(hidden),
            "target_geometry_owner_profile_id": str(actoroff.get("target_manifest", {}).get("required_static_geometry_owner_profile_id", "")),
            "profile_id": str(actoroff.get("combination", {}).get("profile_id", "")),
            "target_manifest_index": dict(actoroff.get("target_manifest") or {}),
            "budget": dict(actoroff.get("budget") or {}),
            "checkpoints": dict(actoroff.get("checkpoints") or {}),
        },
        "forced_actions": [
            {"role": "forced_default_anchor", "action_id": default},
            {"role": "forced_nondefault_candidate", "action_id": chosen},
        ],
        "oracle_evaluation": {
            # C2's registered estimand is confirmed@U440.  The actor-off
            # micro only establishes an activation point (often U120); it
            # cannot silently truncate the counterfactual outcome horizon.
            "policy_updates": 440,
            "primary_outcome": "confirmed_by_budget.U440",
            "source_micro_policy_updates": int(actoroff.get("budget", {}).get("policy_updates", 0)),
        },
        "f9_oracle_sampling_stratum": dict(row.get("f9_oracle_sampling_stratum") or {}),
        "formal_qd_score_allowed": False,
        "paper_main_table_permission": False,
        "snapshot_clone": False,
    }


def validate(payload: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if payload.get("schema") != SCHEMA: errors.append("wrong schema")
    if payload.get("oracle_protocol") != PROTOCOL: errors.append("wrong oracle protocol")
    if payload.get("snapshot_clone") is not False: errors.append("snapshot_clone must be false")
    unhashed = dict(payload); stored = str(unhashed.pop("payload_sha256", ""))
    if stored != canonical(unhashed): errors.append("payload_sha256 mismatch")
    contracts = dict(payload.get("contracts") or {})
    for key, path in (("machine", MACHINE), ("behavior_pressure", BEHAVIOR)):
        bound = dict(contracts.get(key) or {})
        if str(bound.get("sha256", "")) != sha(path): errors.append(f"stale {key} hash")
        if resolve(str(bound.get("path", ""))) != path.resolve(): errors.append(f"wrong {key} path")
    jobs = list(payload.get("jobs") or [])
    if not jobs: errors.append("manifest has zero jobs")
    seen: set[str] = set(); seen_seeds: set[int] = set()
    for job in jobs:
        try:
            job_id = str(job["job_id"])
            if job_id in seen: errors.append(f"duplicate job_id {job_id}")
            seen.add(job_id)
            seed_value = int(job["seed"])
            if seed_value in seen_seeds: errors.append(f"duplicate base seed {seed_value}")
            seen_seeds.add(seed_value)
            binding = dict(job["replay_binding"])
            if int(binding["seed"]) != int(job["seed"]): errors.append(f"{job_id}: seed mismatch")
            if str(binding["candidate_set_hash"]) == "" or str(binding["public_state_hash"]) == "": errors.append(f"{job_id}: missing activation hash")
            if int(binding["decision_update_index"]) != int(job["decision_update_index"]): errors.append(f"{job_id}: update mismatch")
            if str(job.get("decision_context", "")) not in {"runtime_retask", "post_confirm", "initial_route_start"}: errors.append(f"{job_id}: unsupported context")
            source = dict(job["source_actoroff"])
            for name in ("gate_decision", "plan", "result", "job_manifest", "runner"):
                path = resolve(str(source[f"{name}_path"]))
                if sha(path) != str(source[f"{name}_sha256"]): errors.append(f"{job_id}: stale source {name}")
            source_result = read(resolve(str(source["result_path"])))
            if (
                not bool(source_result.get("execution_ok", False))
                or str(source_result.get("lineage_gate_status", ""))
                != "pass_actoroff_execution_lineage"
                or str(source.get("result_lineage_gate_status", ""))
                != "pass_actoroff_execution_lineage"
            ):
                errors.append(f"{job_id}: source actor-off result lacks strengthened lineage pass")
            validate_actoroff(resolve(str(source["job_manifest_path"])))
            episode = dict(job["episode_input"])
            runtime = dict(episode.get("runtime_interpreter") or {})
            runtime_path = resolve(str(runtime.get("path", "")))
            if sha(runtime_path) != str(runtime.get("sha256", "")): errors.append(f"{job_id}: stale runtime interpreter")
            command = list(episode.get("e8g_command") or [])
            if not command or Path(str(command[0])).resolve() != runtime_path: errors.append(f"{job_id}: E8g command interpreter mismatch")
            e8g_runner = dict(episode.get("e8g_runner") or {})
            e8g_runner_path = resolve(str(e8g_runner.get("path", "")))
            if sha(e8g_runner_path) != str(e8g_runner.get("sha256", "")): errors.append(f"{job_id}: stale E8g runner")
            if len(command) < 2 or Path(str(command[1])).resolve() != e8g_runner_path: errors.append(f"{job_id}: E8g command runner mismatch")
            for name in ("public_manifest", "hidden_manifest"):
                path = resolve(str(episode[name]))
                if sha(path) != str(episode[f"{name}_sha256"]): errors.append(f"{job_id}: stale {name}")
            actions = list(job.get("forced_actions") or [])
            if len(actions) != 2 or actions[0].get("role") != "forced_default_anchor" or actions[1].get("role") != "forced_nondefault_candidate": errors.append(f"{job_id}: invalid two-action design")
            if len({str(action.get("action_id", "")) for action in actions}) != 2: errors.append(f"{job_id}: actions must be distinct")
            oracle_evaluation = dict(job.get("oracle_evaluation") or {})
            if int(oracle_evaluation.get("policy_updates", 0)) < 440 or str(oracle_evaluation.get("primary_outcome", "")) != "confirmed_by_budget.U440": errors.append(f"{job_id}: C2 must retain outcome through U440")
            if job.get("formal_qd_score_allowed") is not False or job.get("paper_main_table_permission") is not False: errors.append(f"{job_id}: formal permission forbidden")
        except (KeyError, ContractError, OSError, ValueError) as exc:
            errors.append(f"invalid job: {exc}")
    if errors: raise ContractError("; ".join(errors))
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--candidate-manifest-v1", required=True)
    build.add_argument("--output", required=True)
    build.add_argument("--max-jobs", type=int, default=4)
    check = sub.add_parser("validate"); check.add_argument("--job-manifest", required=True)
    args = parser.parse_args()
    if args.command == "validate":
        value = validate(read(resolve(args.job_manifest)))
        print(json.dumps({"status": "pass", "schema": value["schema"], "job_count": len(value["jobs"]), "payload_sha256": value["payload_sha256"]}, sort_keys=True)); return 0
    source = read(resolve(args.candidate_manifest_v1))
    if source.get("schema") != "md_qd_swarm_t32_forced_candidate_rollout_job_manifest_v1": raise SystemExit("candidate input must be v1 diagnostic manifest")
    jobs = []
    selected_seeds: set[int] = set()
    for raw in list(source.get("jobs") or []):
        row = source_from_v1(dict(raw))
        if int(row["seed"]) in selected_seeds:
            continue
        jobs.append(row); selected_seeds.add(int(row["seed"]))
        if len(jobs) >= max(1, int(args.max_jobs)):
            break
    for index, job in enumerate(jobs): job["job_id"] = f"c2_{index:02d}_seed{job['seed']}_u{job['decision_update_index']}"
    payload = {"schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(), "study_id": "t32_c2_train_side_matched_replay_pilot_v2", "oracle_protocol": PROTOCOL, "snapshot_clone": False, "contracts": {"machine": {"path": str(MACHINE), "sha256": sha(MACHINE)}, "behavior_pressure": {"path": str(BEHAVIOR), "sha256": sha(BEHAVIOR)}}, "source_candidate_manifest_v1": {"path": str(resolve(args.candidate_manifest_v1)), "sha256": sha(resolve(args.candidate_manifest_v1))}, "jobs": jobs, "formal_qd_score_allowed": False, "paper_main_table_permission": False, "claim_boundary": ["Matched public-state replay starts at episode start and is not a simulator snapshot clone.", "C2 measures forced candidate action headroom only; it does not authorize C3/C4, formal QD score, or paper main-table claims." ]}
    payload["payload_sha256"] = canonical(payload)
    validate(payload)
    output = resolve(args.output, exists=False); output.parent.mkdir(parents=True, exist_ok=True); output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "written", "output": str(output), "job_count": len(jobs), "execution_row_count": len(jobs) * 2, "payload_sha256": payload["payload_sha256"]}, sort_keys=True)); return 0


if __name__ == "__main__": raise SystemExit(main())
