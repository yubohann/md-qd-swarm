#!/usr/bin/env python3
"""Run one source-bound City-only C3 non-default forced replay lifecycle.

The lifecycle intentionally remains one action at a time:
``preflight`` constructs immutable CPU-only evidence and a single-action
authorization, ``execute`` invokes the existing forced-return runner once,
and ``finalize`` produces the strict audit and consumes that authorization.
It never selects or reorders candidates and it never starts discovery,
collection expansion, training, C4, C5, validation, or blind work.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
ACTIVE = PLAN / "ACTIVE_PLAN_SET_2026-07-12"
AUTHORITY = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
STATUS_MD = PLAN / "CURRENT_STATUS.md"
MACHINE_CONTRACT = PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"
RUNNER = ROOT / "scripts" / "run_t32_c3_forced_return_label.py"
REPLAY_BINDING_BUILDER = ROOT / "scripts" / "build_t32_city_only_c3_forced_replay_binding.py"
CPU_SMOKE = ROOT / "scripts" / "smoke_t32_city_only_c3_forced_return_v2.py"
SOURCE_AUDIT = ROOT / "scripts" / "audit_t32_city_only_c3_forced_return_v2_source_binding.py"
SCENARIO_OWNERS = {"G0T1": "G0", "G1T1": "G1"}

SCHEMA = "md_qd_swarm_t32_city_only_c3_collection_followup_forced_action_v1"
AUTH_SCHEMA = "md_qd_swarm_t32_city_only_c3_collection_followup_authorization_v1"
EXPECTED_ROLES = {1: "runtime_opportunity", 2: "runtime_opportunity", 3: "f9_hard_negative"}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"required artifact is missing: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _same(row: dict[str, Any], path: Path) -> bool:
    return (
        path.is_file()
        and Path(str(row.get("path") or "")).resolve() == path.resolve()
        and str(row.get("sha256") or "") == _sha(path)
    )


def _project_path(path: Path) -> bool:
    return path.resolve().drive.upper() != "F:" and path.resolve().is_relative_to(ROOT.resolve())


def _atomic_json(path: Path, payload: dict[str, Any], *, must_not_exist: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
    if must_not_exist:
        try:
            with path.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(rendered)
                handle.flush()
                os.fsync(handle.fileno())
            return
        except FileExistsError as exc:
            raise ValueError(f"refusing to overwrite immutable artifact: {path}") from exc
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_text(path: Path, value: str) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=ROOT, text=True, capture_output=True, encoding="utf-8", errors="replace")


def _payload_sha256(manifest: dict[str, Any]) -> str:
    body = {key: value for key, value in manifest.items() if key not in {"payload_sha256", "prelaunch_review"}}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()


def _paths(args: argparse.Namespace) -> dict[str, Path]:
    values = {
        name: Path(getattr(args, name)).resolve()
        for name in ("dispatch", "discovery_result", "discovery_strict_audit", "discovery_completion", "baseline_result", "audit_root", "authorization")
        if hasattr(args, name) and getattr(args, name) is not None
    }
    if any(not _project_path(path) for path in values.values()):
        raise ValueError("all inputs and outputs must be project-local and outside F:")
    return values


def _context(args: argparse.Namespace, paths: dict[str, Path]) -> dict[str, Any]:
    index = int(args.action_index)
    if index not in EXPECTED_ROLES:
        raise ValueError("only non-default action indexes 1, 2, and 3 are accepted")
    dispatch = _read(paths["dispatch"])
    discovery = _read(paths["discovery_result"])
    strict = _read(paths["discovery_strict_audit"])
    completion = _read(paths["discovery_completion"])
    selected = [dict(row) for row in discovery.get("selected_actions") or []]
    if len(selected) != 4 or not 0 <= index < len(selected):
        raise ValueError("completed discovery does not have the fixed four-action slate")
    selected_row = selected[index]
    action = dict(selected_row.get("action") or {})
    decision = dict(discovery.get("decision") or {})
    job_id = str(args.job_id)
    jobs = [dict(row) for row in dispatch.get("jobs") or [] if str(row.get("job_id") or "") == job_id]
    if len(jobs) != 1:
        raise ValueError("requested collection job is missing or ambiguous")
    job = jobs[0]
    output_dir = paths["discovery_result"].parent / "forced_returns" / f"action_{index:02d}"
    if not _project_path(output_dir):
        raise ValueError("forced output would not be project-local")
    expected_role = EXPECTED_ROLES[index]
    scenario_cell = str(args.scenario_cell)
    geometry_owner = SCENARIO_OWNERS[scenario_cell]
    baseline = _read(paths["baseline_result"])
    registry, status = _read(REGISTRY), _read(STATUS)
    first_block = dict(registry.get(f"city_only_c3_collection_first_block_{scenario_cell.lower()}") or {})
    prior_followup = dict(registry.get("city_only_c3_collection_followup_active_action") or {})
    predecessor_completed = (
        (
            index == 1
            and first_block.get("status") == "action00_default_forced_completed_authorization_consumed"
            and (
                dict(first_block.get("permissions") or {}).get("action00_default_forced") is False
                if scenario_cell == "G0T1"
                else all(value is False for value in dict(first_block.get("permissions") or {}).values())
            )
        )
        or (
            index in (2, 3)
            and prior_followup.get("status") == "completed_followup_forced_authorization_consumed"
            and int(prior_followup.get("action_index", -1)) == index - 1
            and all(value is False for value in dict(prior_followup.get("permissions") or {}).values())
            and dict(status.get("current_permission") or {}).get("city_only_collection_followup_forced_allowed_after_preflight") is False
        )
    )
    checks = {
        "city_only_expected_scenario_job": (
            dispatch.get("schema") == "md_qd_swarm_t32_city_only_c3_collection_dispatch_v1"
            and str(dispatch.get("payload_sha256") or "") == _payload_sha256(dispatch)
            and job_id == f"city_only_c3_seed{int(job.get('base_seed', -1))}_{scenario_cell.lower()}"
            and job.get("layout_id") == "RIVERMARK_CITY"
            and job.get("scenario_cell_id") == scenario_cell
            and job.get("geometry_owner") == geometry_owner
            and job.get("runtime_overlay") == "T1_F4_F5"
            and job.get("within_city_only") is True
            and job.get("map_disjoint") is False
        ),
        "completed_discovery_strict_lineage": (
            discovery.get("status") == "pass_c3_candidate_discovery"
            and _same(dict(discovery.get("dispatch_manifest") or {}), paths["dispatch"])
            and strict.get("gate_status") == "pass_city_only_c3_collection_discovery_strict_lineage_and_runtime_opportunity"
            and _same(dict(strict.get("discovery_result") or {}), paths["discovery_result"])
            and completion.get("gate_status") in {
                "pass_city_only_c3_first_fresh_discovery_completion_reconciled",
                "pass_city_only_c3_r8_g1t1_discovery_completion_reconciled",
            }
            and _same(dict(completion.get("discovery_result") or {}), paths["discovery_result"])
            and _same(
                dict(completion.get("strict_discovery_audit") or completion.get("strict_audit") or {}),
                paths["discovery_strict_audit"],
            )
        ),
        "fixed_action_identity": (
            selected_row.get("action_index") == index
            and selected_row.get("role") == expected_role
            and bool(action.get("action_id"))
            and str(decision.get("candidate_set_hash") or "")
            and str(decision.get("public_state_hash") or "")
            and str(decision.get("context") or "") == "runtime_retask"
            and int(decision.get("update_index", -1)) == 24
        ),
        "same_state_default_baseline": (
            baseline.get("status") == "pass_c3_forced_return"
            and baseline.get("action_role") == "heuristic_default"
            and baseline.get("candidate_set_hash") == decision.get("candidate_set_hash")
            and baseline.get("public_state_hash") == decision.get("public_state_hash")
            and bool(dict(baseline.get("rollout_metrics") or {}).get("route_executed"))
            and baseline.get("hidden_leakage") is False
        ),
        "predecessor_authority_completed": predecessor_completed,
        "clean_isolated_action_output": (
            output_dir.parent == paths["discovery_result"].parent / "forced_returns"
            and output_dir.name == f"action_{index:02d}"
            and (
                not output_dir.exists()
                or {path.name for path in output_dir.iterdir()} == {"c3_forced_return_command_plan.json"}
            )
        ),
        "machine_contract_and_source_present": MACHINE_CONTRACT.is_file() and RUNNER.is_file()
            and REPLAY_BINDING_BUILDER.is_file() and CPU_SMOKE.is_file() and SOURCE_AUDIT.is_file(),
    }
    if not all(checks.values()):
        raise ValueError(f"follow-up preflight contract failed: {[name for name, passed in checks.items() if not passed]}")
    return {
        "dispatch": dispatch,
        "discovery": discovery,
        "strict": strict,
        "completion": completion,
        "baseline": baseline,
        "job": job,
        "action": action,
        "decision": decision,
        "action_index": index,
        "action_role": expected_role,
        "scenario_cell": scenario_cell,
        "geometry_owner": geometry_owner,
        "job_id": job_id,
        "output_dir": output_dir.resolve(),
        "checks": checks,
    }


def _artifact_paths(paths: dict[str, Path], context: dict[str, Any]) -> dict[str, Path]:
    tag = f"city_only_c3_{context['job_id']}_{context['action_index']:02d}"
    audit_root = paths["audit_root"]
    return {
        "replay_binding": audit_root / f"{tag}_forced_replay_binding_v1.json",
        # v1 is a retained CPU-only bootstrap fixture. The authoritative
        # sequence verifies an already immutable command plan, hence v2.
        "cpu_smoke": audit_root / f"{tag}_forced_cpu_smoke_v2.json",
        "source_binding": audit_root / f"{tag}_forced_source_binding_v2.json",
        "preflight": audit_root / f"{tag}_forced_long_budget_preflight_v2.json",
        "strict_audit": audit_root / f"{tag}_strict_forced_audit_v1.json",
        "completion": audit_root / f"{tag}_forced_completion_reconciliation_v1.json",
    }


def _authorization_payload(paths: dict[str, Path], context: dict[str, Any], artifacts: dict[str, Path]) -> dict[str, Any]:
    command_plan = context["output_dir"] / "c3_forced_return_command_plan.json"
    evidence_paths = {
        "dispatch": paths["dispatch"], "discovery_result": paths["discovery_result"],
        "discovery_strict_audit": paths["discovery_strict_audit"], "discovery_completion": paths["discovery_completion"],
        "baseline_result": paths["baseline_result"], "replay_binding": artifacts["replay_binding"],
        "cpu_smoke": artifacts["cpu_smoke"], "source_binding": artifacts["source_binding"],
        "long_budget_preflight": artifacts["preflight"], "command_plan": command_plan,
    }
    return {
        "schema": AUTH_SCHEMA,
        "authorization_id": f"{context['job_id']}_action{context['action_index']:02d}_{context['action_role']}_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "authorized_exactly_one_city_only_collection_followup_forced_replay",
        "decision": "authorize_exactly_one_completed_city_collection_followup_forced_replay",
        "evidence_inputs": {name: _binding(path) for name, path in evidence_paths.items()},
        "effective_execution": {
            "layout_id": "RIVERMARK_CITY", "base_seed": int(context["job"]["base_seed"]),
            "scenario_cell_id": context["scenario_cell"], "action_index": context["action_index"],
            "action_role": context["action_role"], "action_id": context["action"]["action_id"],
            "candidate_set_hash": context["decision"]["candidate_set_hash"],
            "public_state_hash": context["decision"]["public_state_hash"],
            "decision_context": context["decision"]["context"],
            "decision_update_index": context["decision"]["update_index"],
            "forced_action_count": 1, "policy_updates": 120, "steps_per_update": 80,
            "parallelism": 1, "maximum_retries": 0, "replay_mode": "replay_from_episode_start",
            "snapshot_clone": False, "output_dir": str(context["output_dir"]),
        },
        "permissions": {
            "this_action_forced_replay": True, "discovery": False, "action00": False,
            "action01": False, "action02": False, "action03": False, "g0t1": False, "g1t1": False,
            "second_seed": False, "collection": False, "c3_training": False, "c4": False,
            "c5": False, "validation64": False, "blind128": False,
        },
        "stop_rule": "Exactly one invocation. Any execution, route, return-label, safety, physics, source-binding, or output-isolation failure consumes this authorization; no retry is permitted.",
        "isaac_started": False, "long_rollout_started": False,
        "claim_boundary": "One City-only replay-from-episode-start non-default candidate comparison. It is not discovery, collection scale-up, C3 training, true RL, QD, map-disjoint, validation, blind, or generalization authorization.",
    }


def _update_authorized_state(paths: dict[str, Path], context: dict[str, Any], artifacts: dict[str, Path]) -> None:
    authorization = _read(paths["authorization"])
    entry = {
        "schema": SCHEMA,
        "status": "preflight_passed_one_followup_forced_authorized",
        "within_city_only": True, "map_disjoint": False,
        "job_id": context["job_id"], "action_index": context["action_index"], "action_role": context["action_role"],
        "authorization": _binding(paths["authorization"]),
        "bindings": {name: _binding(path) for name, path in {
            "dispatch": paths["dispatch"], "discovery_result": paths["discovery_result"],
            "discovery_strict_audit": paths["discovery_strict_audit"], "discovery_completion": paths["discovery_completion"],
            "baseline_result": paths["baseline_result"], "replay_binding": artifacts["replay_binding"],
            "cpu_smoke": artifacts["cpu_smoke"], "source_binding": artifacts["source_binding"],
            "long_budget_preflight": artifacts["preflight"], "command_plan": context["output_dir"] / "c3_forced_return_command_plan.json",
        }.items()},
        "permissions": copy.deepcopy(authorization["permissions"]), "claim_boundary": authorization["claim_boundary"],
    }
    registry, status = _read(REGISTRY), _read(STATUS)
    registry["city_only_c3_collection_followup_active_action"] = entry
    permission = dict(registry.get("current_permission") or {})
    permission.update({
        "city_only_collection_followup_forced_allowed_after_preflight": True,
        "c3_collection_allowed": False, "formal_training_allowed": False,
        "validation64_allowed": False, "blind128_allowed": False,
        "c3_reason": f"One source-bound {context['job_id']}/action_{context['action_index']:02d} replay is authorized. No retry, other action, expansion, or training is authorized.",
    })
    registry["current_permission"] = permission
    authority = dict(registry.get("authority") or {})
    authority.update({"active_document_authority": _binding(AUTHORITY), "active_execution_authority": _binding(ACTIVE / "00_INDEX_AND_AUTHORITY.md"), "city_only_c3_collection_followup_authorization": _binding(paths["authorization"])})
    registry["authority"] = authority
    source = dict(registry.get("c3_source_binding") or {})
    current_code = dict(source.get("current_code") or {})
    refreshed_code = {
        "city_only_collection_followup_executor": _binding(Path(__file__)),
        "c3_city_forced_replay_binding_builder": _binding(REPLAY_BINDING_BUILDER),
        "c3_city_forced_return_v2_cpu_smoke": _binding(CPU_SMOKE),
    }
    current_code.update(refreshed_code)
    source["current_code"] = current_code
    registry["c3_source_binding"] = source
    for section in ("frozen_code", "active_train_side_code"):
        code = dict(registry.get(section) or {})
        code.update({name: value for name, value in refreshed_code.items() if name != "city_only_collection_followup_executor"})
        registry[section] = code
    _atomic_json(REGISTRY, registry)

    sources = dict(status.get("sources") or {})
    sources.update({"experiment_registry": _binding(REGISTRY), "city_only_c3_collection_followup_authorization": _binding(paths["authorization"]), "city_only_c3_collection_followup_long_budget_preflight": _binding(artifacts["preflight"]), "city_only_c3_collection_followup_source_binding": _binding(artifacts["source_binding"]), "active_document_authority": _binding(AUTHORITY), "active_execution_authority": _binding(ACTIVE / "00_INDEX_AND_AUTHORITY.md")})
    status["sources"] = sources
    status["current_permission"] = copy.deepcopy(permission)
    source = dict(status.get("c3_source_binding") or {})
    current_code = dict(source.get("current_code") or {})
    current_code.update(refreshed_code)
    source.update({"registry_sha256": _sha(REGISTRY), "current_code": current_code})
    status["c3_source_binding"] = source
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {"status": "city_only_collection_followup_action_authorized", "reason": f"Exactly one City-only {context['job_id']}/action_{context['action_index']:02d} {context['action_role']} forced replay is authorized at U120; all other actions and downstream phases remain closed."}
    status["stage_status"] = stages
    status["one_sentence_status"] = f"City-only {context['job_id']} action_{context['action_index']:02d} is authorized for one forced replay."
    status["next_actions"] = ["Run the one authorized forced replay, then finalize its strict closed-loop label before any later action."]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, f"# T32 Current Status\n\nOne City-only `{context['job_id']}`/`action_{context['action_index']:02d}` `{context['action_role']}` forced replay-from-episode-start is authorized at U120 with one Isaac process and zero retries. The candidate, CandidateSet, public state, default baseline and source chain are immutable. No other action, seed, collection expansion, training, C4/C5, validation or blind run is authorized.\n")


def preflight(args: argparse.Namespace) -> int:
    paths = _paths(args)
    context = _context(args, paths)
    artifacts = _artifact_paths(paths, context)
    if paths["authorization"].exists() or any(artifacts[name].exists() for name in ("preflight", "strict_audit", "completion")):
        raise ValueError("follow-up authorization or preflight artifacts already exist; refusing to retry or overwrite")
    if artifacts["replay_binding"].exists():
        if _read(artifacts["replay_binding"]).get("gate_status") != "pass_city_only_c3_forced_replay_binding":
            raise ValueError("existing immutable replay binding is not passing")
    else:
        binding_command = [sys.executable, str(REPLAY_BINDING_BUILDER), "--dispatch", str(paths["dispatch"]), "--discovery-result", str(paths["discovery_result"]), "--strict-discovery-audit", str(paths["discovery_strict_audit"]), "--job-id", context["job_id"], "--scenario-cell", context["scenario_cell"], "--output", str(artifacts["replay_binding"])]
        result = _run(binding_command)
        if result.returncode:
            raise RuntimeError(result.stderr or result.stdout)
    command_plan = context["output_dir"] / "c3_forced_return_command_plan.json"
    if not command_plan.exists():
        command_only = [sys.executable, str(RUNNER), "--job-manifest", str(paths["dispatch"]), "--discovery-result", str(paths["discovery_result"]), "--replay-binding", str(artifacts["replay_binding"]), "--baseline-result", str(paths["baseline_result"]), "--action-index", str(context["action_index"]), "--output-dir", str(context["output_dir"]), "--command-only"]
        result = _run(command_only)
        if result.returncode:
            raise RuntimeError(result.stderr or result.stdout)
    if artifacts["cpu_smoke"].exists():
        if _read(artifacts["cpu_smoke"]).get("gate_status") != "pass_city_only_c3_forced_return_v2_cpu_smoke":
            raise ValueError("existing CPU smoke is not passing")
    else:
        smoke_command = [sys.executable, str(CPU_SMOKE), "--dispatch", str(paths["dispatch"]), "--discovery-result", str(paths["discovery_result"]), "--replay-binding", str(artifacts["replay_binding"]), "--baseline-result", str(paths["baseline_result"]), "--action-index", str(context["action_index"]), "--output-dir", str(context["output_dir"]), "--output", str(artifacts["cpu_smoke"]), "--verify-existing-command-plan"]
        result = _run(smoke_command)
        if result.returncode:
            raise RuntimeError(result.stderr or result.stdout)
    if artifacts["source_binding"].exists():
        if _read(artifacts["source_binding"]).get("gate_status") != "pass_city_only_c3_forced_return_v2_current_source_binding":
            raise ValueError("existing source binding is not passing")
    else:
        source_command = [sys.executable, str(SOURCE_AUDIT), "--replay-binding", str(artifacts["replay_binding"]), "--cpu-smoke", str(artifacts["cpu_smoke"]), "--output", str(artifacts["source_binding"])]
        result = _run(source_command)
        if result.returncode:
            raise RuntimeError(result.stderr or result.stdout)
    plan = _read(command_plan)
    cpu_smoke, source = _read(artifacts["cpu_smoke"]), _read(artifacts["source_binding"])
    checks = {
        **context["checks"],
        "replay_binding_passed": _read(artifacts["replay_binding"]).get("gate_status") == "pass_city_only_c3_forced_replay_binding",
        "command_plan_exact": plan.get("gate_status") == "pass_c3_forced_return_command_only" and plan.get("action_index") == context["action_index"] and plan.get("action_id") == context["action"]["action_id"] and plan.get("candidate_set_hash") == context["decision"]["candidate_set_hash"] and plan.get("public_state_hash") == context["decision"]["public_state_hash"],
        "cpu_smoke_passed": cpu_smoke.get("gate_status") == "pass_city_only_c3_forced_return_v2_cpu_smoke",
        "source_binding_passed": source.get("gate_status") == "pass_city_only_c3_forced_return_v2_current_source_binding",
        "u120_one_process_zero_retry": int(context["dispatch"]["budget"]["forced_return_policy_updates"]) == 120 and int(context["dispatch"]["budget"]["steps_per_update"]) == 80 and int(args.parallelism) == 1 and int(args.retries) == 0,
        "operator_notice_recorded": bool(args.operator_time_notice_given),
        "no_isaac_started": all(_read(path).get("isaac_started") is False for path in (artifacts["replay_binding"], artifacts["cpu_smoke"], artifacts["source_binding"])),
    }
    preflight_payload = {
        "schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "cpu_only_long_budget_preflight", "inputs": {"dispatch": _binding(paths["dispatch"]), "discovery_result": _binding(paths["discovery_result"]), "baseline_result": _binding(paths["baseline_result"]), "command_plan": _binding(command_plan), "replay_binding": _binding(artifacts["replay_binding"]), "cpu_smoke": _binding(artifacts["cpu_smoke"]), "source_binding": _binding(artifacts["source_binding"]), "machine_contract": _binding(MACHINE_CONTRACT)},
        "execution": {"layout_id": "RIVERMARK_CITY", "base_seed": int(context["job"]["base_seed"]), "scenario_cell_id": context["scenario_cell"], "action_index": context["action_index"], "action_role": context["action_role"], "forced_actions": 1, "policy_updates": 120, "steps_per_update": 80, "parallelism": int(args.parallelism), "retries": int(args.retries), "estimated_wall_clock_minutes": float(args.estimated_wall_clock_minutes), "vram_strategy": "record GPU baseline; one Isaac process"},
        "checks": checks, "failures": [name for name, passed in checks.items() if not passed],
        "gate_status": "pass_city_only_c3_collection_followup_forced_long_budget_preflight" if all(checks.values()) else "fail_city_only_c3_collection_followup_forced_long_budget_preflight",
        "isaac_started": False, "long_rollout_started": False,
        "claim_boundary": "CPU-only one-action preflight. It does not execute a forced replay or establish training, RL, QD, validation, blind, or generalization evidence.",
    }
    _atomic_json(artifacts["preflight"], preflight_payload, must_not_exist=True)
    if not all(checks.values()):
        raise ValueError(f"long-budget preflight failed: {preflight_payload['failures']}")
    authorization = _authorization_payload(paths, context, artifacts)
    _atomic_json(paths["authorization"], authorization, must_not_exist=True)
    _update_authorized_state(paths, context, artifacts)
    print(json.dumps({"authorization": _binding(paths["authorization"]), "preflight": _binding(artifacts["preflight"]), "command_plan": _binding(command_plan), "gate_status": preflight_payload["gate_status"]}, indent=2))
    return 0


def _authorized_context(args: argparse.Namespace) -> tuple[dict[str, Path], dict[str, Any], dict[str, Any], dict[str, Path]]:
    paths = _paths(args)
    authorization = _read(paths["authorization"])
    if authorization.get("schema") != AUTH_SCHEMA or authorization.get("status") != "authorized_exactly_one_city_only_collection_followup_forced_replay" or dict(authorization.get("permissions") or {}).get("this_action_forced_replay") is not True:
        raise ValueError("follow-up authorization is absent, stale, or already consumed")
    execution = dict(authorization.get("effective_execution") or {})
    index = int(execution.get("action_index", -1))
    evidence = dict(authorization.get("evidence_inputs") or {})
    required = {"dispatch", "discovery_result", "discovery_strict_audit", "discovery_completion", "baseline_result", "replay_binding", "cpu_smoke", "source_binding", "long_budget_preflight", "command_plan"}
    if set(evidence) != required:
        raise ValueError("authorization has incomplete evidence inputs")
    evidence_paths = {name: Path(str(row.get("path") or "")).resolve() for name, row in evidence.items()}
    if any(not _same(dict(evidence[name]), evidence_paths[name]) for name in evidence):
        raise ValueError("authorization evidence has drifted")
    output_dir = Path(str(execution.get("output_dir") or "")).resolve()
    if not _project_path(output_dir) or output_dir != evidence_paths["command_plan"].parent:
        raise ValueError("authorization output isolation is invalid")
    registry, status = _read(REGISTRY), _read(STATUS)
    active = dict(registry.get("city_only_c3_collection_followup_active_action") or {})
    if active.get("status") != "preflight_passed_one_followup_forced_authorized" or dict(active.get("authorization") or {}) != _binding(paths["authorization"]):
        raise ValueError("registry is not in the authorized follow-up state")
    if dict(status.get("current_permission") or {}).get("city_only_collection_followup_forced_allowed_after_preflight") is not True:
        raise ValueError("status does not permit the one authorized forced replay")
    return paths, authorization, execution, evidence_paths


def execute(args: argparse.Namespace) -> int:
    paths, authorization, execution, evidence = _authorized_context(args)
    output_dir = Path(str(execution["output_dir"])).resolve()
    launch_log = output_dir / "c3_followup_executor_launch_stdout_stderr.log"
    command = [sys.executable, str(RUNNER), "--job-manifest", str(evidence["dispatch"]), "--discovery-result", str(evidence["discovery_result"]), "--replay-binding", str(evidence["replay_binding"]), "--baseline-result", str(evidence["baseline_result"]), "--action-index", str(execution["action_index"]), "--output-dir", str(output_dir)]
    completed = _run(command)
    _atomic_text(launch_log, (completed.stdout or "") + "\n--- STDERR ---\n" + (completed.stderr or ""))
    print(json.dumps({"authorization": _binding(paths["authorization"]), "launcher_log": _binding(launch_log), "returncode": completed.returncode, "output_dir": str(output_dir)}, indent=2))
    if completed.returncode:
        raise SystemExit(completed.returncode)
    return 0


def finalize(args: argparse.Namespace) -> int:
    paths, authorization, execution, evidence = _authorized_context(args)
    output_dir = Path(str(execution["output_dir"])).resolve()
    strict_path = Path(args.strict_audit).resolve()
    completion_path = Path(args.completion).resolve()
    if not _project_path(strict_path) or not _project_path(completion_path):
        raise ValueError("strict audit/completion must be project-local immutable files")
    if strict_path.exists() and _read(strict_path).get("gate_status") != "pass_city_only_c3_collection_followup_forced_return":
        raise ValueError("existing strict audit is not a passing immutable audit")
    if completion_path.exists() and _read(completion_path).get("gate_status") != "pass_city_only_c3_collection_followup_forced_completion_reconciled":
        raise ValueError("existing completion is not a passing immutable reconciliation")
    result_path, label_path = output_dir / "c3_forced_return_result.json", output_dir / "c3_closed_loop_label.json"
    execution_plan_path, runtime_log_path, gate_path = output_dir / "c3_forced_return_execution_plan.json", output_dir / "c3_forced_return_runtime_stdout_stderr.log", output_dir / "gate_decision.json"
    required_paths = (result_path, label_path, execution_plan_path, runtime_log_path, gate_path)
    if any(not path.is_file() for path in required_paths):
        raise ValueError("forced runner did not produce the complete execution chain")
    result, label, plan, gate = _read(result_path), _read(label_path), _read(execution_plan_path), _read(gate_path)
    log_text = runtime_log_path.read_text(encoding="utf-8", errors="replace")
    fatal_tokens = ("Traceback (most recent call last)", "CUDA out of memory", "std::bad_alloc", "Segmentation fault", "PhysX error")
    action = dict(execution)
    weights = dict(label.get("return_weights") or {})
    checks = {
        "immutable_authorization_and_command_plan": authorization.get("status") == "authorized_exactly_one_city_only_collection_followup_forced_replay" and _same(dict(plan.get("command_plan") or {}), evidence["command_plan"]),
        "candidate_public_state_action_identity": result.get("candidate_set_hash") == action.get("candidate_set_hash") and result.get("public_state_hash") == action.get("public_state_hash") and result.get("candidate_action_id") == action.get("action_id") and result.get("action_index") == action.get("action_index") and result.get("action_role") == action.get("action_role"),
        "strict_route_label_and_leakage": result.get("status") == "pass_c3_forced_return" and plan.get("isaac_started") is True and label.get("closed_loop_label_training_eligible") is True and label.get("route_executed") is True and bool(label.get("executed_route_hash")) and label.get("hidden_leakage") is False,
        "return_weights_and_f9_boundary": float(weights.get("qd_score", -1)) == 0.0 and float(weights.get("duplicate_coverage", -1)) == 0.0 and float(dict(result.get("f6_telemetry") or {}).get("weight_in_return", -1)) == 0.0 and float(dict(result.get("f9_stratum") or {}).get("weight_in_actor_features", -1)) == 0.0,
        "safety_and_runtime_log": not bool(gate.get("quality_safety_rejected")) and not bool(gate.get("safety_terminated")) and all(token not in log_text for token in fatal_tokens),
        # The runner binds the non-default baseline in the immutable execution
        # plan; the compact result artifact deliberately does not duplicate it.
        "baseline_same_state": plan.get("baseline_result") == {"path": str(evidence["baseline_result"]), "sha256": _sha(evidence["baseline_result"])},
    }
    score = float(label.get("score"))
    baseline = _read(evidence["baseline_result"])
    baseline_score = float(baseline.get("realized_return", 0.0))
    classification = "valid_runtime_opportunity_comparison" if all(checks.values()) and score != baseline_score else "scientific_negative_no_default_return_difference" if all(checks.values()) else "execution_or_label_failure"
    strict = {"schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(), "phase": "strict_forced_return_audit", "authorization": _binding(paths["authorization"]), "command_plan": _binding(evidence["command_plan"]), "execution_plan": _binding(execution_plan_path), "runtime_stdout_stderr_log": _binding(runtime_log_path), "gate_decision": _binding(gate_path), "forced_result": _binding(result_path), "strict_closed_loop_label": _binding(label_path), "default_baseline_result": _binding(evidence["baseline_result"]), "checks": checks, "failure_classification": classification, "realized_return": score, "default_realized_return": baseline_score, "return_delta_vs_default": score, "route_lineage": {"route_hash": result.get("route_hash"), "executed_route_hash": result.get("executed_route_hash"), "route_executed": dict(result.get("rollout_metrics") or {}).get("route_executed")}, "safety": {"contact_force_max_n": gate.get("contact_force_max_n"), "trajectory_segment_clearance_m": gate.get("trajectory_segment_clearance_m")}, "gate_status": "pass_city_only_c3_collection_followup_forced_return" if all(checks.values()) else "fail_city_only_c3_collection_followup_forced_return", "next_gate": "next_action_cpu_preflight_only" if all(checks.values()) else "blocked_failure_diagnosis_only", "claim_boundary": "One City-only non-default replay compared with the fixed default from episode start. It is not C3 training, true RL, QD, map-disjoint, validation, blind, or generalization evidence."}
    if strict_path.exists():
        strict = _read(strict_path)
    else:
        _atomic_json(strict_path, strict, must_not_exist=True)
    if not all(checks.values()):
        raise ValueError(f"strict follow-up audit failed: {[name for name, passed in checks.items() if not passed]}")
    consumed = {key: False for key in authorization["permissions"]}
    completion = {"schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(), "phase": "completion_reconciliation", "authorization": _binding(paths["authorization"]), "prelaunch_bindings": {name: _binding(path) for name, path in evidence.items()}, "execution_bindings": {"execution_plan": _binding(execution_plan_path), "runtime_log": _binding(runtime_log_path), "forced_result": _binding(result_path), "closed_loop_label": _binding(label_path), "strict_audit": _binding(strict_path)}, "checks": checks, "consumed_permissions": consumed, "realized_return": score, "gate_status": "pass_city_only_c3_collection_followup_forced_completion_reconciled", "next_gate": "next_action_cpu_preflight_only_no_automatic_launch", "claim_boundary": strict["claim_boundary"]}
    if completion_path.exists():
        completion = _read(completion_path)
        if dict(completion.get("authorization") or {}) != _binding(paths["authorization"]):
            raise ValueError("existing completion names a different authorization")
    else:
        _atomic_json(completion_path, completion, must_not_exist=True)
    registry, status = _read(REGISTRY), _read(STATUS)
    active = dict(registry.get("city_only_c3_collection_followup_active_action") or {})
    active.update({"status": "completed_followup_forced_authorization_consumed", "completion": _binding(completion_path), "execution_bindings": completion["execution_bindings"], "permissions": consumed, "claim_boundary": completion["claim_boundary"]})
    registry["city_only_c3_collection_followup_active_action"] = active
    job_id = str(active.get("job_id") or str(authorization.get("authorization_id") or "").split("_action", 1)[0])
    permission = dict(registry.get("current_permission") or {})
    permission.update({"city_only_collection_followup_forced_allowed_after_preflight": False, "c3_collection_allowed": False, "formal_training_allowed": False, "validation64_allowed": False, "blind128_allowed": False, "c3_reason": f"{job_id}/action_{execution['action_index']:02d} completed with a strict City-only label; its one-action authority is consumed. Only the next action CPU preflight may proceed."})
    registry["current_permission"] = permission
    registry_source = dict(registry.get("c3_source_binding") or {})
    registry_code = dict(registry_source.get("current_code") or {})
    registry_code["city_only_collection_followup_executor"] = _binding(Path(__file__))
    registry_source["current_code"] = registry_code
    registry["c3_source_binding"] = registry_source
    _atomic_json(REGISTRY, registry)
    sources = dict(status.get("sources") or {})
    sources.update({"experiment_registry": _binding(REGISTRY), "city_only_c3_collection_followup_completion": _binding(completion_path), "city_only_c3_collection_followup_strict_audit": _binding(strict_path)})
    status["sources"] = sources
    status["current_permission"] = copy.deepcopy(permission)
    source = dict(status.get("c3_source_binding") or {})
    source_code = dict(source.get("current_code") or {})
    source_code["city_only_collection_followup_executor"] = _binding(Path(__file__))
    source.update({"registry_sha256": _sha(REGISTRY), "current_code": source_code})
    status["c3_source_binding"] = source
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {"status": "city_only_collection_followup_action_completed_next_action_preflight_required", "reason": f"One City-only {job_id}/action_{execution['action_index']:02d} {execution['action_role']} replay completed with a strict label. Its authority is consumed; only a separate next-action CPU preflight may proceed."}
    status["stage_status"] = stages
    status["one_sentence_status"] = f"City-only {job_id} action_{execution['action_index']:02d} strict forced replay is complete; next action requires a new CPU preflight."
    status["next_actions"] = ["Build the next action's source-bound CPU preflight; do not retry the completed action."]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, f"# T32 Current Status\n\nCity-only `{job_id}`/`action_{execution['action_index']:02d}` `{execution['action_role']}` has completed one strict replay-from-episode-start forced return label. Its one-action authorization is consumed. This is within-City forced-return evidence only, not C3 training, true RL, QD, map-disjoint, validation, blind, or generalization evidence.\n")
    print(json.dumps({"strict_audit": _binding(strict_path), "completion": _binding(completion_path), "gate_status": strict["gate_status"], "classification": classification, "return_delta_vs_default": score}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pre = sub.add_parser("preflight")
    for name in ("dispatch", "discovery_result", "discovery_strict_audit", "discovery_completion", "baseline_result", "audit_root", "authorization"):
        pre.add_argument("--" + name.replace("_", "-"), required=True)
    pre.add_argument("--job-id", required=True)
    pre.add_argument("--scenario-cell", choices=tuple(SCENARIO_OWNERS), default="G0T1")
    pre.add_argument("--action-index", required=True, type=int)
    pre.add_argument("--parallelism", required=True, type=int)
    pre.add_argument("--retries", required=True, type=int)
    pre.add_argument("--estimated-wall-clock-minutes", required=True, type=float)
    pre.add_argument("--operator-time-notice-given", action="store_true")
    run = sub.add_parser("execute")
    run.add_argument("--authorization", required=True)
    fin = sub.add_parser("finalize")
    fin.add_argument("--authorization", required=True)
    fin.add_argument("--strict-audit", required=True)
    fin.add_argument("--completion", required=True)
    args = parser.parse_args()
    return {"preflight": preflight, "execute": execute, "finalize": finalize}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
