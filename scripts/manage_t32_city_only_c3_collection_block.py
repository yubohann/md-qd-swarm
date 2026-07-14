"""Execute one source-bound fresh City-only C3 collection block.

The block owns one discovery followed by its four frozen forced actions. It is
zero-retry: a partial or failed block is evidence, not a reason to overwrite an
action or silently continue with another seed. With an explicit two-process
authorization, only two non-default actions may run concurrently after the
strict default label is available; discovery, default, and F9 remain ordered.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
DISCOVERY = ROOT / "scripts" / "run_t32_c3_candidate_discovery.py"
FORCED = ROOT / "scripts" / "run_t32_c3_forced_return_label.py"
REPLAY_BINDING = ROOT / "scripts" / "build_t32_city_only_c3_forced_replay_binding.py"
DISCOVERY_AUDITOR = ROOT / "scripts" / "audit_t32_city_only_c3_collection_discovery.py"
LEDGER = ROOT / "scripts" / "render_t32_c3_run_ledger.py"
DISPATCH_LOADER = ROOT / "scripts" / "t32_c3_dispatch_loader.py"
ROLES = ("heuristic_default", "runtime_opportunity", "runtime_opportunity", "f9_hard_negative")
SCENARIO_OWNERS = {"G0T1": "G0", "G1T1": "G1"}
R13_TRANSFER_SCHEMA = "md_qd_swarm_t32_city_u500_r13_c2_to_c3_transfer_dispatch_v1"
R13_TRANSFER_ROLE = "fresh_city_transfer_gate_not_gradient_or_development"
R14_TRANSFER_SCHEMA = "md_qd_swarm_t32_city_u500_r14_v14_transfer_dispatch_v2"
R14_TRANSFER_ROLE = "fresh_city_v14_transfer_gate_not_gradient_or_development"
R14_V14_CANDIDATE_POLICY = {
    "selection_policy": "city_u500_c2d_public_cost_diverse_v14",
    "k": 4,
    "include_heuristic_default": True,
    "minimum_runtime_opportunity_candidates": 2,
    "minimum_hard_negative_candidates": 1,
    "exploration_count": 0,
    "teacher_score_sampling_allowed": False,
    "require_distinct_opportunity_public_cells": True,
    "require_distinct_opportunity_source_signatures": True,
    "minimum_opportunity_endpoint_distance_m": 12.0,
    "require_role_exclusive_candidates": True,
    "opportunity_source_groups": [["diffusion_route_proposal"], ["descriptor_cell_ranker_candidate"]],
    "require_opportunity_source_group_coverage": True,
    "opportunity_excluded_sources": ["myopic_confusable_candidate"],
    "opportunity_candidate_start_cost_weight": 0.45,
    "opportunity_base_to_candidate_cost_weight": 0.75,
    "maximum_opportunity_candidate_start_distance_norm": 0.80,
    "maximum_opportunity_base_to_candidate_xy_norm": 0.50,
    "minimum_opportunity_heuristic_default_score_gap": 0.05,
}


class BlockError(ValueError):
    """A fail-closed collection-block contract error."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise BlockError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise BlockError(f"missing artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _project_path(path: Path) -> bool:
    try:
        return path.resolve().is_relative_to(ROOT.resolve()) and path.resolve().drive.upper() != "F:"
    except (OSError, ValueError):
        return False


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False, dir=path.parent) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=True, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise BlockError(f"refusing to overwrite immutable artifact: {path}")
    _atomic_json(path, payload)


def _payload_sha256(manifest: dict[str, Any]) -> str:
    body = {key: value for key, value in manifest.items() if key not in {"payload_sha256", "prelaunch_review"}}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()


def _job(manifest: dict[str, Any], job_id: str) -> dict[str, Any]:
    rows = [dict(row) for row in manifest.get("jobs") or [] if str(row.get("job_id") or "") == job_id]
    if len(rows) != 1:
        raise BlockError("collection job is missing or ambiguous")
    return rows[0]


def _dispatch_python(manifest: dict[str, Any]) -> Path:
    binding = dict(dict(manifest.get("runtime") or {}).get("isaac_python") or {})
    path = Path(str(binding.get("path") or "")).resolve()
    if (
        not path.is_file()
        or str(binding.get("sha256") or "") != _sha(path)
        or int(binding.get("size_bytes", -1)) != path.stat().st_size
    ):
        raise BlockError("dispatch Isaac Python binding is missing or stale")
    return path


def _run(command: list[str], log: Path) -> int:
    with log.open("w", encoding="utf-8", newline="\n") as stream:
        completed = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, text=True)
    return int(completed.returncode)


def _render_ledger(*, interpreter: Path, dispatch_path: Path) -> None:
    """Refresh the Markdown view after immutable discovery/action artifacts land."""

    completed = subprocess.run(
        [str(interpreter), str(LEDGER), "--dispatch", str(dispatch_path)],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if completed.returncode != 0:
        raise BlockError(f"C3 run-ledger refresh failed: {completed.stderr[-800:]}")


def _stop_request(path: Path | None) -> dict[str, Any] | None:
    """Return one explicit, project-local block-boundary stop request.

    A manager cannot safely interrupt the currently owned Isaac child without
    classifying an incomplete rollout.  It can, however, stop *between* action
    shards.  This gives integrity monitoring a deterministic alternative to
    killing the manager after a strict action lands.
    """
    if path is None:
        return None
    candidate = path.resolve()
    if not _project_path(candidate):
        raise BlockError("stop sentinel must be project-local and outside F:")
    if not candidate.is_file():
        return None
    payload = _read(candidate)
    if (
        payload.get("schema") != "md_qd_swarm_t32_city_only_c3_block_stop_request_v1"
        or payload.get("stop_requested") is not True
        or not str(payload.get("reason") or "").strip()
    ):
        raise BlockError("stop sentinel is malformed")
    return {"binding": _binding(candidate), "reason": str(payload["reason"])}


def _halt_at_boundary(
    *, stop_sentinel: Path | None, audit_root: Path, output: Path, status: dict[str, Any], job: dict[str, Any], completed_indices: list[int]
) -> bool:
    request = _stop_request(stop_sentinel)
    if request is None:
        return False
    halt_path = audit_root / f"city_only_c3_{job['job_id']}_boundary_halt_v1.json"
    halt = {
        "schema": "md_qd_swarm_t32_city_only_c3_collection_block_boundary_halt_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "job_id": job["job_id"],
        "scenario_cell_id": job["scenario_cell_id"],
        "completed_action_indices": completed_indices,
        "stop_request": request,
        "isaac_started": False,
        "long_rollout_started": False,
        "gate_status": "halted_city_only_c3_collection_block_at_safe_boundary",
        "claim_boundary": "Operational halt at an action boundary. No unstarted action is authorized, failed, or labelled.",
    }
    _write_new(halt_path, halt)
    status.update(
        {
            "state": "halted_at_safe_action_boundary",
            "completed_action_indices": completed_indices,
            "boundary_halt": _binding(halt_path),
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    _live_status(output, status)
    print(json.dumps({"boundary_halt": _binding(halt_path), "gate_status": halt["gate_status"]}, indent=2))
    return True


def _validate_preflight(preflight: dict[str, Any], authorization: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], Path]:
    dispatch_path = Path(str(dict(preflight.get("dispatch") or {}).get("path") or "")).resolve()
    manifest = _read(dispatch_path)
    job_id = str(preflight.get("job_id") or "")
    job = _job(manifest, job_id)
    output = Path(str(preflight.get("output_dir") or "")).resolve()
    checks = dict(preflight.get("checks") or {})
    if not all(value is True for value in checks.values()):
        raise BlockError("collection-block preflight has failed checks")
    if authorization.get("status") != "authorized_exactly_one_city_only_c3_collection_block":
        raise BlockError("collection-block authorization is not active")
    effective = dict(authorization.get("effective_execution") or {})
    permissions = dict(authorization.get("permissions") or {})
    max_parallel = int(effective.get("max_parallel_isaac_processes", effective.get("parallelism", -1)))
    if (
        effective.get("job_id") != job_id
        or Path(str(effective.get("output_dir") or "")).resolve() != output
        or max_parallel not in {1, 2}
        or int(effective.get("retries", -1)) != 0
        or int(effective.get("forced_actions", -1)) != 4
        or permissions.get("this_collection_block") is not True
        or bool(permissions.get("parallel_forced_actions", False)) != (max_parallel == 2)
        or bool(permissions.get("development_collection_block", False))
        != (job.get("layout_split_role") == "fresh_city_development_no_gradient")
        or bool(permissions.get("transfer_gate_block", False))
        != (job.get("layout_split_role") in {R13_TRANSFER_ROLE, R14_TRANSFER_ROLE})
        or bool(permissions.get("v14_transfer_gate_block", False))
        != (job.get("layout_split_role") == R14_TRANSFER_ROLE)
        or any(value is True for key, value in permissions.items() if key not in {"this_collection_block", "parallel_forced_actions", "development_collection_block", "transfer_gate_block", "v14_transfer_gate_block"})
    ):
        raise BlockError("authorization does not bind one exact collection block")
    if str(dict(preflight.get("dispatch") or {}).get("sha256") or "") != _sha(dispatch_path):
        raise BlockError("dispatch source drifted after preflight")
    for name, path in {
        "discovery": DISCOVERY,
        "forced": FORCED,
        "replay_binding": REPLAY_BINDING,
        "discovery_auditor": DISCOVERY_AUDITOR,
        "ledger": LEDGER,
        "dispatch_loader": DISPATCH_LOADER,
        "manager": Path(__file__).resolve(),
    }.items():
        recorded = dict(dict(preflight.get("current_code") or {}).get(name) or {})
        if str(recorded.get("sha256") or "") != _sha(path):
            raise BlockError(f"source drift after preflight: {name}")
    return manifest, job, output


def _strict_action_audit(
    *, manifest: dict[str, Any], discovery: dict[str, Any], index: int, action_dir: Path, authorization: Path, output: Path
) -> dict[str, Any]:
    result_path = action_dir / "c3_forced_return_result.json"
    label_path = action_dir / "c3_closed_loop_label.json"
    execution_path = action_dir / "c3_forced_return_execution_plan.json"
    command_path = action_dir / "c3_forced_return_command_plan.json"
    log_path = action_dir / "c3_forced_return_runtime_stdout_stderr.log"
    live_path = action_dir / "live_run_status.json"
    result, label, live = _read(result_path), _read(label_path), _read(live_path)
    action_authorization = _read(authorization)
    selected = list(discovery.get("selected_actions") or [])
    expected = dict(selected[index]) if len(selected) == 4 else {}
    expected_action = dict(expected.get("action") or {})
    metrics = dict(result.get("rollout_metrics") or {})
    activation = dict(result.get("activation_checks") or {})
    weights = dict(label.get("return_weights") or {})
    f6, f9 = dict(result.get("f6_telemetry") or {}), dict(result.get("f9_stratum") or {})
    checks = {
        "result_pass": result.get("status") == "pass_c3_forced_return",
        "action_identity": int(result.get("action_index", -1)) == index
        and result.get("action_role") == ROLES[index]
        and result.get("candidate_action_id") == expected_action.get("action_id"),
        "decision_identity": result.get("candidate_set_hash") == dict(discovery.get("decision") or {}).get("candidate_set_hash")
        and result.get("public_state_hash") == dict(discovery.get("decision") or {}).get("public_state_hash"),
        "strict_label": label.get("closed_loop_label_training_eligible") is True
        and str(label.get("closed_loop_label_join_contract_status") or "").startswith("strict")
        and label.get("route_executed") is True,
        "route_lineage": bool(str(result.get("route_hash") or ""))
        and bool(str(result.get("executed_route_hash") or ""))
        and metrics.get("route_executed") is True,
        "hidden_leakage": result.get("hidden_leakage") is False and label.get("hidden_leakage") is False,
        "return_boundaries": float(weights.get("qd_score", -1.0)) == 0.0
        and float(f6.get("weight_in_return", -1.0)) == 0.0
        and float(f9.get("weight_in_actor_features", -1.0)) == 0.0,
        "replay_claim": result.get("replay_mode") == "replay_from_episode_start"
        and result.get("snapshot_clone") is False
        and result.get("formal_oracle_claim") is False,
        "safety": metrics.get("safety_fail") is False,
        "activation": bool(activation) and all(value is True for value in activation.values()),
        "horizon_complete": int(live.get("policy_update_count", -1)) == int(dict(manifest.get("budget") or {}).get("forced_return_policy_updates", -1))
        and live.get("matrix_row_execution_ok") is True,
        "return_contract": label.get("return_weight_contract") == str(dict(manifest.get("return_contract") or {}).get("name") or "")
        and (int(dict(manifest.get("budget") or {}).get("forced_return_policy_updates", -1)) != 500 or "U500" in dict(label.get("confirmed_by_budget") or {})),
        "execution_artifacts": all(path.is_file() for path in (command_path, execution_path, log_path)),
        "action_authorization": action_authorization.get("schema") == "md_qd_swarm_t32_city_only_c3_collection_block_action_authorization_v1"
        and int(action_authorization.get("action_index", -1)) == index
        and action_authorization.get("action_role") == ROLES[index]
        and action_authorization.get("candidate_action_id") == expected_action.get("action_id")
        and dict(action_authorization.get("permissions") or {}).get("this_action") is True
        and all(dict(action_authorization.get("permissions") or {}).get(name) is False for name in ("retry", "other_action", "second_seed", "parallel_block", "c3_training", "c4", "c5", "validation64", "blind128")),
    }
    report = {
        "schema": "md_qd_swarm_t32_city_only_c3_collection_block_action_strict_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": _binding(authorization),
        "action_index": index,
        "role": ROLES[index],
        "candidate_action_id": expected_action.get("action_id"),
        "result": _binding(result_path),
        "label": _binding(label_path),
        "command_plan": _binding(command_path),
        "execution_plan": _binding(execution_path),
        "runtime_log": _binding(log_path),
        "live_status": _binding(live_path),
        "checks": checks,
        "gate_status": "pass_city_only_c3_collection_block_action_strict_audit" if all(checks.values()) else "fail_city_only_c3_collection_block_action_strict_audit",
        "claim_boundary": "One City-only replay-from-episode-start forced-return label; not a cloned-state oracle, C3 training, RL, QD, validation, blind, or generalization result.",
    }
    _write_new(output, report)
    if not all(checks.values()):
        raise BlockError(f"action {index:02d} strict audit failed: {[name for name, passed in checks.items() if not passed]}")
    return report


def _live_status(output: Path, payload: dict[str, Any]) -> None:
    _atomic_json(output / "live_collection_block_status.json", payload)


def preflight(args: argparse.Namespace) -> int:
    if bool(args.resume_discovery) != (args.strict_discovery_audit is not None):
        raise BlockError("resume discovery requires exactly one strict discovery audit")
    mode_count = sum(bool(value) for value in (args.allow_development, args.allow_transfer_gate, args.allow_v14_transfer_gate))
    if mode_count > 1:
        raise BlockError("a block cannot combine City development, R13 transfer, and R14 V14 transfer modes")
    if args.allow_v14_transfer_gate != (args.v14_candidate_contract_audit is not None):
        raise BlockError("R14 V14 transfer mode requires exactly one V14 candidate-contract audit")
    dispatch_path, paired_path = args.dispatch.resolve(), args.paired_audit.resolve()
    v14_audit_path = args.v14_candidate_contract_audit.resolve() if args.v14_candidate_contract_audit else None
    output, audit_root, preflight_path, authorization_path = (
        args.output_dir.resolve(), args.audit_root.resolve(), args.preflight.resolve(), args.authorization.resolve()
    )
    project_paths = (dispatch_path, paired_path, output, audit_root, preflight_path, authorization_path)
    if not all(_project_path(path) for path in project_paths) or (v14_audit_path is not None and not _project_path(v14_audit_path)):
        raise BlockError("all paths must be project-local and outside F:")
    resume_audit: dict[str, Any] | None = None
    resume_audit_path: Path | None = None
    reuse_command_only_plan = False
    if output.exists():
        # Recovery is permitted only for a completed discovery with no forced shard.
        if args.resume_discovery:
            resume_audit_path = args.strict_discovery_audit.resolve()
            required = (
                output / "c3_candidate_discovery_result.json",
                output / "gate_decision.json",
                output / "live_cf2x_city_policy_telemetry.json",
                output / "live_run_status.json",
                output / "c3_candidate_discovery_plan.json",
            )
            forced_root = output / "forced_returns"
            if not all(path.is_file() for path in required) or (forced_root.exists() and any(forced_root.iterdir())):
                raise BlockError("recovery output is missing discovery artifacts or already has forced-return shards")
            resume_audit = _read(resume_audit_path)
            if resume_audit.get("gate_status") != "pass_city_only_c3_collection_discovery_strict_lineage_and_runtime_opportunity":
                raise BlockError("recovery requires a passing immutable strict discovery audit")
        else:
            children = list(output.iterdir())
            plan_path = output / "c3_candidate_discovery_plan.json"
            # A previous CPU-only preflight can leave exactly its immutable command
            # plan. Reusing that plan prevents an unsafe overwrite without treating
            # it as a live discovery or a historical rollout.
            if len(children) == 1 and plan_path.is_file():
                reuse_command_only_plan = True
            elif children:
                raise BlockError("fresh collection output directory already contains non-plan artifacts")
    else:
        output.mkdir(parents=True, exist_ok=False)
    manifest, paired = _read(dispatch_path), _read(paired_path)
    budget = dict(manifest.get("budget") or {})
    max_parallel = int(args.max_parallel_isaac_processes)
    manifest_limit = int(budget.get("maximum_parallel_isaac_processes", 1))
    if max_parallel not in {1, 2} or max_parallel > manifest_limit:
        raise BlockError("requested parallelism is outside the dispatch hard limit")
    job = _job(manifest, args.job_id)
    interpreter = _dispatch_python(manifest)
    command = [str(interpreter), str(DISCOVERY), "--job-manifest", str(dispatch_path), "--job-id", args.job_id, "--output-dir", str(output), "--command-only"]
    dispatch_tag = _sha(dispatch_path)[:12]
    mode_tag = "recovery_" if args.resume_discovery else ("reused_plan_" if reuse_command_only_plan else "")
    command_log = audit_root / (
        f"city_only_c3_{args.job_id}_{dispatch_tag}_{mode_tag}collection_block_command_only_stdout_stderr_v1.log"
    )
    audit_root.mkdir(parents=True, exist_ok=True)
    if command_log.exists():
        raise BlockError(f"refusing to overwrite command-only log: {command_log}")
    if args.resume_discovery:
        command_log.write_text(
            json.dumps({"mode": "resume_discovery", "isaac_started": False, "strict_discovery_audit": _binding(resume_audit_path)}, indent=2) + "\n",
            encoding="utf-8",
        )
        completed = subprocess.CompletedProcess(command, 0)
    elif reuse_command_only_plan:
        command_log.write_text(
            json.dumps({"mode": "reuse_command_only_plan", "isaac_started": False, "command_plan": _binding(output / "c3_candidate_discovery_plan.json")}, indent=2) + "\n",
            encoding="utf-8",
        )
        completed = subprocess.CompletedProcess(command, 0)
    else:
        with command_log.open("x", encoding="utf-8", newline="\n") as stream:
            completed = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, text=True)
    plan_path = output / "c3_candidate_discovery_plan.json"
    plan = _read(plan_path) if completed.returncode == 0 and plan_path.is_file() else {}
    partition = dict(manifest.get("seed_partition") or {})
    train_seeds = {int(seed) for seed in partition.get("train_city_seeds") or []}
    development_seeds = {int(seed) for seed in partition.get("development_city_seeds") or []}
    transfer_seeds = {int(seed) for seed in partition.get("transfer_city_seeds") or []}
    if args.allow_v14_transfer_gate:
        expected_split_role, expected_seeds = R14_TRANSFER_ROLE, transfer_seeds
    elif args.allow_transfer_gate:
        expected_split_role, expected_seeds = R13_TRANSFER_ROLE, transfer_seeds
    elif args.allow_development:
        expected_split_role, expected_seeds = "fresh_city_development_no_gradient", development_seeds
    else:
        expected_split_role, expected_seeds = "fresh_city_train", train_seeds
    paired_g0_path = str(dict(paired.get("cells") or {}).get("G0T1", {}).get("path") or "")
    paired_match = re.search(r"seed(\d+)", paired_g0_path)
    paired_seed = int(paired_match.group(1)) if paired_match else -1
    v14_audit = _read(v14_audit_path) if v14_audit_path is not None else {}
    authority_path = Path(str(dict(manifest.get("transfer_authority") or {}).get("path") or "")).resolve()
    authority = _read(authority_path) if authority_path.is_file() else {}
    expected_v14_binding = dict(dict(authority.get("live_bindings") or {}).get("v14_candidate_contract_cpu_audit") or {})
    is_v14_transfer = bool(args.allow_v14_transfer_gate)
    is_any_transfer = bool(args.allow_transfer_gate or args.allow_v14_transfer_gate)
    expected_transfer_policy = R14_V14_CANDIDATE_POLICY if is_v14_transfer else None
    checks = {
        "paired_pilot_gate": (
            v14_audit.get("schema") == "md_qd_swarm_t32_city_u500_v14_candidate_contract_cpu_audit_v1"
            and v14_audit.get("gate_status") == "pass_city_u500_v14_candidate_contract_cpu_only"
            and all(dict(v14_audit.get("checks") or {}).get(name) is True for name in ("all_public_contract_checks_pass", "f9_role_precedence_under_source_overlap", "four_r13_discoveries_bound"))
            and all(dict(v14_audit.get("checks") or {}).get(name) is False for name in ("isaac_started", "long_rollout_started", "runtime_permission", "formal_collection_permission", "c3_training_permission", "validation64_permission", "blind128_permission"))
            and str(expected_v14_binding.get("sha256") or "") == _sha(v14_audit_path)
            and Path(str(expected_v14_binding.get("path") or "")).resolve() == v14_audit_path
        ) if is_v14_transfer else (
            paired.get("schema") == "md_qd_swarm_t32_city_only_c3_r8_paired_pilot_audit_v1"
            and paired.get("gate_status") == "pass_city_only_c3_r8_paired_pilot_collection_block_preflight_only"
        ),
        "dispatch": manifest.get("schema") in {"md_qd_swarm_t32_city_only_c3_collection_dispatch_v1", R13_TRANSFER_SCHEMA, R14_TRANSFER_SCHEMA}
        and str(manifest.get("payload_sha256") or "") == _payload_sha256(manifest),
        "fresh_city_collection_job": job.get("layout_id") == "RIVERMARK_CITY"
        and job.get("scenario_cell_id") in SCENARIO_OWNERS
        and job.get("geometry_owner") == SCENARIO_OWNERS.get(job.get("scenario_cell_id"))
        and job.get("layout_split_role") == expected_split_role
        and int(job.get("base_seed", -1)) in expected_seeds
        and int(job.get("base_seed", -1)) != paired_seed
        and job.get("within_city_only") is True
        and job.get("map_disjoint") is False,
        "budget": int(budget.get("candidate_discovery_policy_updates", -1)) in {120, 500}
        and int(budget.get("forced_return_policy_updates", -1))
        == int(budget.get("candidate_discovery_policy_updates", -2))
        and int(budget.get("steps_per_update", -1)) == 80
        and int(budget.get("maximum_forced_actions_per_decision", -1)) == 4,
        "parallelism": max_parallel <= manifest_limit,
        "transfer_parallelism": (
            not is_any_transfer
            or (max_parallel == 1 and int(budget.get("maximum_parallel_per_block", -1)) == 1 and manifest_limit == 4)
        ),
        "transfer_candidate_contract": (
            not is_any_transfer
            or (
                (dict(manifest.get("candidate_sampling") or {}) == expected_transfer_policy if is_v14_transfer else dict(manifest.get("candidate_sampling") or {}).get("selection_policy") == "city_u500_c2_transfer_diverse_v1")
                and dict(manifest.get("candidate_sampling") or {}).get("require_distinct_opportunity_public_cells") is True
                and dict(manifest.get("candidate_sampling") or {}).get("require_distinct_opportunity_source_signatures") is True
                and dict(manifest.get("candidate_sampling") or {}).get("require_role_exclusive_candidates") is True
                and float(dict(manifest.get("candidate_sampling") or {}).get("minimum_opportunity_endpoint_distance_m", 0.0)) >= 12.0
            )
        ),
        "command_only": (
            resume_audit is not None
            and str(dict(resume_audit.get("discovery_result") or {}).get("sha256") or "")
            == _sha(output / "c3_candidate_discovery_result.json")
            and str(dict(resume_audit.get("dispatch") or {}).get("sha256") or "") == _sha(dispatch_path)
        )
        if args.resume_discovery
        else (
            completed.returncode == 0
            and plan.get("gate_status") == "pass_c3_candidate_discovery_command_only"
            and plan.get("isaac_started") is False
            and plan.get("job_id") == args.job_id
            and str(dict(plan.get("dispatch_manifest") or {}).get("sha256") or "") == _sha(dispatch_path)
        ),
        "output_isolation": output == Path(str(job.get("output_dir") or "")).resolve(),
        "source_paths": all(path.is_file() for path in (DISCOVERY, FORCED, REPLAY_BINDING, DISCOVERY_AUDITOR, LEDGER, DISPATCH_LOADER)),
    }
    code = {name: _binding(path) for name, path in {"discovery": DISCOVERY, "forced": FORCED, "replay_binding": REPLAY_BINDING, "discovery_auditor": DISCOVERY_AUDITOR, "ledger": LEDGER, "dispatch_loader": DISPATCH_LOADER, "manager": Path(__file__).resolve()}.items()}
    report = {
        "schema": "md_qd_swarm_t32_city_only_c3_collection_block_preflight_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dispatch": {**_binding(dispatch_path), "payload_sha256": manifest.get("payload_sha256")},
        "paired_pilot_audit": _binding(paired_path),
        "v14_candidate_contract_audit": _binding(v14_audit_path) if v14_audit_path is not None else None,
        "job_id": args.job_id,
        "job": job,
        "output_dir": str(output),
        "recovery_of_completed_discovery": bool(args.resume_discovery),
        "reused_prior_command_only_plan": reuse_command_only_plan,
        "strict_discovery_audit": _binding(resume_audit_path) if resume_audit_path is not None else None,
        "command_plan": _binding(plan_path) if plan_path.is_file() else {"path": str(plan_path), "exists": False},
        "command_only_stdout_stderr": _binding(command_log),
        "interpreter": _binding(interpreter),
        "current_code": code,
        "checks": checks,
        "isaac_started": False,
        "long_rollout_started": False,
        "gate_status": "pass_city_only_c3_collection_block_preflight" if all(checks.values()) else "fail_city_only_c3_collection_block_preflight",
        "claim_boundary": "CPU-only authorization for exactly one fresh City-only collection block. At most two isolated forced-action processes may coexist only after this block's strict default label passes. Transfer blocks are selection-only and never gradient or development input. It does not authorize a second seed, C3 training, C4, C5, validation, blind, map-disjoint, or generalization claim.",
    }
    _write_new(preflight_path, report)
    authorization = {
        "schema": "md_qd_swarm_t32_city_only_c3_collection_block_authorization_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "authorized_exactly_one_city_only_c3_collection_block" if all(checks.values()) else "blocked_city_only_c3_collection_block",
        "preflight": _binding(preflight_path),
        "effective_execution": {"job_id": args.job_id, "output_dir": str(output), "base_seed": int(job.get("base_seed", -1)), "scenario_cell_id": job.get("scenario_cell_id"), "layout_split_role": job.get("layout_split_role"), "parallelism": max_parallel, "max_parallel_isaac_processes": max_parallel, "retries": 0, "forced_actions": 4, "policy_updates": int(budget.get("forced_return_policy_updates", -1)), "steps_per_update": int(budget.get("steps_per_update", -1))},
        "permissions": {"this_collection_block": bool(all(checks.values())), "parallel_forced_actions": bool(all(checks.values()) and max_parallel == 2), "development_collection_block": bool(all(checks.values()) and args.allow_development), "transfer_gate_block": bool(all(checks.values()) and is_any_transfer), "v14_transfer_gate_block": bool(all(checks.values()) and is_v14_transfer), "second_seed": False, "parallel_block": False, "c3_training": False, "c4": False, "c5": False, "validation64": False, "blind128": False},
        "stop_rule": "One discovery and four forced actions only. Any failure stops the block with no retry and no automatic expansion.",
    }
    _write_new(authorization_path, authorization)
    print(json.dumps({"preflight": _binding(preflight_path), "authorization": _binding(authorization_path), "gate_status": report["gate_status"]}, indent=2))
    return 0 if all(checks.values()) else 2


def execute(args: argparse.Namespace) -> int:
    if bool(args.resume_discovery) != (args.strict_discovery_audit is not None):
        raise BlockError("resume discovery requires exactly one strict discovery audit")
    preflight_path, authorization_path, audit_root = args.preflight.resolve(), args.authorization.resolve(), args.audit_root.resolve()
    preflight, authorization = _read(preflight_path), _read(authorization_path)
    authorization_preflight = dict(authorization.get("preflight") or {})
    if (
        Path(str(authorization_preflight.get("path") or "")).resolve() != preflight_path
        or str(authorization_preflight.get("sha256") or "") != _sha(preflight_path)
    ):
        raise BlockError("authorization does not bind the supplied immutable preflight")
    manifest, job, output = _validate_preflight(preflight, authorization)
    interpreter = _dispatch_python(manifest)
    if not _project_path(audit_root):
        raise BlockError("audit output must be project-local and outside F:")
    audit_root.mkdir(parents=True, exist_ok=True)
    discovery_log = output / "c3_candidate_discovery_runtime_stdout_stderr.log"
    discovery_path, gate_path, telemetry_path, live_path = output / "c3_candidate_discovery_result.json", output / "gate_decision.json", output / "live_cf2x_city_policy_telemetry.json", output / "live_run_status.json"
    status = {"schema": "md_qd_swarm_t32_city_only_c3_collection_block_live_status_v1", "job_id": job["job_id"], "base_seed": job["base_seed"], "scenario_cell_id": job["scenario_cell_id"], "updated_utc": datetime.now(timezone.utc).isoformat()}
    if args.resume_discovery:
        strict_discovery = args.strict_discovery_audit.resolve()
        recovered_audit = _read(strict_discovery)
        result_binding = dict(recovered_audit.get("discovery_result") or {})
        dispatch_binding = dict(recovered_audit.get("dispatch") or {})
        if (
            recovered_audit.get("gate_status") != "pass_city_only_c3_collection_discovery_strict_lineage_and_runtime_opportunity"
            or Path(str(result_binding.get("path") or "")).resolve() != discovery_path.resolve()
            or str(result_binding.get("sha256") or "") != _sha(discovery_path)
            or str(dispatch_binding.get("sha256") or "") != _sha(Path(str(dict(preflight["dispatch"])["path"])))
            or not discovery_log.is_file()
        ):
            raise BlockError("recovery strict discovery audit does not bind the completed discovery")
        status.update({"state": "recovered_discovery_audit_passed_forced_returns_running", "recovered_strict_discovery_audit": _binding(strict_discovery)})
        _live_status(output, status)
    else:
        status.update({"state": "discovery_running"})
        _live_status(output, status)
        command = [str(interpreter), str(DISCOVERY), "--job-manifest", str(dict(preflight["dispatch"])["path"]), "--job-id", str(job["job_id"]), "--output-dir", str(output)]
        if _run(command, discovery_log) != 0:
            status.update({"state": "failed_discovery_execution", "updated_utc": datetime.now(timezone.utc).isoformat()}); _live_status(output, status); raise BlockError("discovery execution failed")
        strict_discovery = audit_root / f"city_only_c3_{job['job_id']}_discovery_strict_audit_v1.json"
        audit_command = [str(interpreter), str(DISCOVERY_AUDITOR), "--dispatch", str(dict(preflight["dispatch"])["path"]), "--job-id", str(job["job_id"]), "--expected-scenario-cell", str(job["scenario_cell_id"]), "--expected-geometry-owner", str(job["geometry_owner"]), "--expected-base-seed", str(job["base_seed"]), "--expected-layout-split-role", str(job["layout_split_role"]), "--discovery-result", str(discovery_path), "--gate", str(gate_path), "--telemetry", str(telemetry_path), "--live-status", str(live_path), "--runtime-warning-log", str(discovery_log), "--output", str(strict_discovery)]
        if subprocess.run(audit_command, cwd=ROOT).returncode != 0:
            status.update({"state": "failed_discovery_strict_audit", "updated_utc": datetime.now(timezone.utc).isoformat()}); _live_status(output, status); raise BlockError("discovery strict audit failed")
        _render_ledger(interpreter=interpreter, dispatch_path=Path(str(dict(preflight["dispatch"])["path"])))
    replay_binding = audit_root / f"city_only_c3_{job['job_id']}_forced_replay_binding_v1.json"
    bind_command = [str(interpreter), str(REPLAY_BINDING), "--dispatch", str(dict(preflight["dispatch"])["path"]), "--discovery-result", str(discovery_path), "--strict-discovery-audit", str(strict_discovery), "--job-id", str(job["job_id"]), "--scenario-cell", str(job["scenario_cell_id"]), "--output", str(replay_binding)]
    if subprocess.run(bind_command, cwd=ROOT).returncode != 0:
        status.update({"state": "failed_replay_binding", "updated_utc": datetime.now(timezone.utc).isoformat()}); _live_status(output, status); raise BlockError("forced replay binding failed")
    discovery = _read(discovery_path)
    selected = list(discovery.get("selected_actions") or [])
    if len(selected) != 4 or [row.get("role") for row in selected] != list(ROLES):
        raise BlockError("discovery did not produce the fixed four-role slate")
    max_parallel = int(
        dict(authorization.get("effective_execution") or {}).get("max_parallel_isaac_processes", 1)
    )
    strict_rows_by_index: dict[int, dict[str, Any]] = {}

    def run_forced_action(index: int, baseline: Path | None, *, concurrent_nondefault: bool = False) -> dict[str, Any]:
        """Execute one immutable action shard; all writable paths are action-local."""
        action_dir = output / "forced_returns" / f"action_{index:02d}"
        action_auth = action_dir / "c3_collection_action_authorization.json"
        action_auth.parent.mkdir(parents=True, exist_ok=True)
        action_authorization = {"schema": "md_qd_swarm_t32_city_only_c3_collection_block_action_authorization_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "block_authorization": _binding(authorization_path), "action_index": index, "action_role": ROLES[index], "candidate_action_id": dict(selected[index].get("action") or {}).get("action_id"), "permissions": {"this_action": True, "retry": False, "other_action": False, "second_seed": False, "parallel_block": False, "parallel_forced_actions": concurrent_nondefault, "c3_training": False, "c4": False, "c5": False, "validation64": False, "blind128": False}}
        _write_new(action_auth, action_authorization)
        command = [str(interpreter), str(FORCED), "--job-manifest", str(dict(preflight["dispatch"])["path"]), "--discovery-result", str(discovery_path), "--action-index", str(index), "--output-dir", str(action_dir), "--replay-binding", str(replay_binding), "--command-only"]
        if baseline is not None:
            command.extend(["--baseline-result", str(baseline)])
        if subprocess.run(command, cwd=ROOT).returncode != 0:
            raise BlockError(f"action {index:02d} command-only failed")
        command.remove("--command-only")
        action_launcher_log = action_dir / "c3_collection_action_launcher_stdout_stderr.log"
        if _run(command, action_launcher_log) != 0:
            raise BlockError(f"action {index:02d} execution failed")
        strict = _strict_action_audit(manifest=manifest, discovery=discovery, index=index, action_dir=action_dir, authorization=action_auth, output=audit_root / f"city_only_c3_{job['job_id']}_action{index:02d}_strict_audit_v1.json")
        return {"action_index": index, "strict_audit": _binding(audit_root / f"city_only_c3_{job['job_id']}_action{index:02d}_strict_audit_v1.json"), "return_score": float(_read(action_dir / "c3_closed_loop_label.json").get("score", 0.0))}

    if _halt_at_boundary(stop_sentinel=args.stop_sentinel, audit_root=audit_root, output=output, status=status, job=job, completed_indices=[]):
        return 0
    status.update({"state": "forced_action_running", "action_index": 0, "action_role": ROLES[0], "updated_utc": datetime.now(timezone.utc).isoformat()})
    _live_status(output, status)
    strict_rows_by_index[0] = run_forced_action(0, None)
    _render_ledger(interpreter=interpreter, dispatch_path=Path(str(dict(preflight["dispatch"])["path"])))
    baseline = output / "forced_returns" / "action_00" / "c3_forced_return_result.json"

    if _halt_at_boundary(stop_sentinel=args.stop_sentinel, audit_root=audit_root, output=output, status=status, job=job, completed_indices=[0]):
        return 0
    if max_parallel == 2:
        status.update({"state": "forced_actions_running", "action_indices": [1, 2], "action_roles": [ROLES[1], ROLES[2]], "max_parallel_isaac_processes": 2, "updated_utc": datetime.now(timezone.utc).isoformat()})
        _live_status(output, status)
        failures: list[str] = []
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="t32-c3-forced") as pool:
            futures = {pool.submit(run_forced_action, index, baseline, concurrent_nondefault=True): index for index in (1, 2)}
            for future in as_completed(futures):
                index = futures[future]
                try:
                    strict_rows_by_index[index] = future.result()
                except (BlockError, OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
                    failures.append(f"action {index:02d}: {exc}")
        if failures:
            status.update({"state": "failed_forced_execution", "action_indices": [1, 2], "failures": failures, "updated_utc": datetime.now(timezone.utc).isoformat()})
            _live_status(output, status)
            raise BlockError("parallel forced-action wave failed: " + "; ".join(failures))
        _render_ledger(interpreter=interpreter, dispatch_path=Path(str(dict(preflight["dispatch"])["path"])))
    else:
        for index in (1, 2):
            if _halt_at_boundary(stop_sentinel=args.stop_sentinel, audit_root=audit_root, output=output, status=status, job=job, completed_indices=sorted(strict_rows_by_index)):
                return 0
            status.update({"state": "forced_action_running", "action_index": index, "action_role": ROLES[index], "updated_utc": datetime.now(timezone.utc).isoformat()})
            _live_status(output, status)
            strict_rows_by_index[index] = run_forced_action(index, baseline)
            _render_ledger(interpreter=interpreter, dispatch_path=Path(str(dict(preflight["dispatch"])["path"])))

    if _halt_at_boundary(stop_sentinel=args.stop_sentinel, audit_root=audit_root, output=output, status=status, job=job, completed_indices=sorted(strict_rows_by_index)):
        return 0
    status.update({"state": "forced_action_running", "action_index": 3, "action_role": ROLES[3], "updated_utc": datetime.now(timezone.utc).isoformat()})
    _live_status(output, status)
    strict_rows_by_index[3] = run_forced_action(3, baseline)
    _render_ledger(interpreter=interpreter, dispatch_path=Path(str(dict(preflight["dispatch"])["path"])))
    strict_rows = [strict_rows_by_index[index] for index in range(4)]
    completion_path = audit_root / f"city_only_c3_{job['job_id']}_collection_block_completion_v1.json"
    completion = {"schema": "md_qd_swarm_t32_city_only_c3_collection_block_completion_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "block_authorization": _binding(authorization_path), "preflight": _binding(preflight_path), "discovery": _binding(discovery_path), "strict_discovery_audit": _binding(strict_discovery), "replay_binding": _binding(replay_binding), "actions": strict_rows, "gate_status": "pass_city_only_c3_collection_block", "within_city_only": True, "map_disjoint": False, "claim_boundary": "One fresh City-only collection block with four strict labels. It is collection evidence, not C3 training, true RL, QD, validation, blind, map-disjoint, or generalization evidence."}
    _write_new(completion_path, completion)
    status.update({"state": "completed", "completion": _binding(completion_path), "updated_utc": datetime.now(timezone.utc).isoformat()}); _live_status(output, status)
    print(json.dumps({"completion": _binding(completion_path), "gate_status": completion["gate_status"]}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    pre = subparsers.add_parser("preflight")
    pre.add_argument("--dispatch", type=Path, required=True)
    pre.add_argument("--paired-audit", type=Path, required=True)
    pre.add_argument("--job-id", required=True)
    pre.add_argument("--output-dir", type=Path, required=True)
    pre.add_argument("--audit-root", type=Path, required=True)
    pre.add_argument("--preflight", type=Path, required=True)
    pre.add_argument("--authorization", type=Path, required=True)
    pre.add_argument("--max-parallel-isaac-processes", type=int, choices=(1, 2), default=1)
    pre.add_argument("--allow-development", action="store_true")
    pre.add_argument("--allow-transfer-gate", action="store_true")
    pre.add_argument("--allow-v14-transfer-gate", action="store_true")
    pre.add_argument("--v14-candidate-contract-audit", type=Path)
    pre.add_argument("--resume-discovery", action="store_true")
    pre.add_argument("--strict-discovery-audit", type=Path)
    exe = subparsers.add_parser("execute")
    exe.add_argument("--preflight", type=Path, required=True)
    exe.add_argument("--authorization", type=Path, required=True)
    exe.add_argument("--audit-root", type=Path, required=True)
    exe.add_argument("--resume-discovery", action="store_true")
    exe.add_argument("--strict-discovery-audit", type=Path)
    exe.add_argument(
        "--stop-sentinel",
        type=Path,
        default=None,
        help="project-local JSON stop request checked only between immutable action shards",
    )
    args = parser.parse_args()
    try:
        return preflight(args) if args.command == "preflight" else execute(args)
    except (BlockError, OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        print(json.dumps({"error": str(exc), "command": args.command}, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
