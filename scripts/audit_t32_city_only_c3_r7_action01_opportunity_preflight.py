#!/usr/bin/env python3
"""Build fail-closed CPU-only gates for r7/G0T1/action_01 replay."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
ACTION_INDEX = 1
ACTION_ROLE = "runtime_opportunity"
ACTION_ID = (
    "RIVERMARK_CITY|d0|a1|p15|descriptor_cell_ranker_candidate+far_tail_sparse+"
    "myopic_confusable_candidate+route_continuity"
)
CANDIDATE_SET_HASH = "5145ae677c4517b8"
PUBLIC_STATE_HASH = "af5607026245d4ef"
DISPATCH_SHA256 = "89557bb6b6840d19160e054028c84d8c4d3a0617ba90a1f93863429d0ed1e72c"
DISPATCH_PAYLOAD_SHA256 = "c258abd780d38501c41eddf0c4cc889cb471a6be9155d5e56c9ff6eb2b55c1f3"
FORCED_RUNNER_SHA256 = "07d01ae400056ba7008cd0d570ca6eefee9d3d1a2e91c8c16e316b3ee76b00c1"
SMOKE_SCHEMA = "md_qd_swarm_t32_city_only_c3_r7_action01_opportunity_smoke_field_audit_v1"
PREFLIGHT_SCHEMA = "md_qd_swarm_t32_city_only_c3_r7_action01_opportunity_long_budget_preflight_v1"


class PreflightError(ValueError):
    """Raised when action_01 cannot receive a one-action authorization."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise PreflightError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise PreflightError(f"missing required artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path = path.resolve()
    if path.exists():
        raise PreflightError(f"refusing to overwrite immutable artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", delete=False, dir=path.parent
        ) as stream:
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


def _arg(command: list[Any], flag: str) -> str | None:
    positions = [index for index, item in enumerate(command[:-1]) if str(item) == flag]
    return str(command[positions[0] + 1]) if len(positions) == 1 else None


def _matches(binding: dict[str, Any], path: Path) -> bool:
    """Match path/hash references that may omit the advisory size field."""
    return (
        Path(str(binding.get("path") or "")).resolve() == path.resolve()
        and str(binding.get("sha256") or "") == _sha(path)
    )


def _bound_artifact(binding: dict[str, Any]) -> bool:
    path = Path(str(binding.get("path") or "")).resolve()
    return path.is_file() and _matches(binding, path) and _inside_repo(path)


def _gpu_baseline() -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return {"available": False, "reason": "nvidia-smi unavailable"}
    result = subprocess.run(
        [executable, "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
    )
    return {
        "available": result.returncode == 0,
        "returncode": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
    }


def _isaac_processes() -> dict[str, Any]:
    query = (
        "Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $PID -and "
        "$_.CommandLine -match 'run_t32_c3_forced_return_label|isaac-sim|kit\\.exe' } | "
        "Select-Object ProcessId,Name,CommandLine | ConvertTo-Json -Compress"
    )
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command", query],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
    )
    rows: list[Any] = []
    if result.returncode == 0 and result.stdout.strip():
        parsed = json.loads(result.stdout)
        rows = parsed if isinstance(parsed, list) else [parsed]
    return {"query_returncode": result.returncode, "rows": rows, "stderr": result.stderr.strip()}


def _inside_repo(path: Path) -> bool:
    return path.resolve().drive.upper() != "F:" and path.resolve().is_relative_to(ROOT.resolve())


def _validate(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, bool], dict[str, Any]]:
    paths = {
        name: getattr(args, name).resolve()
        for name in (
            "dispatch", "discovery_result", "discovery_strict_audit", "completion_audit",
            "action00_completion", "replay_binding", "cpu_smoke", "source_binding",
            "machine_contract", "registry", "status", "command_plan", "baseline_result",
        )
    }
    if not all(_inside_repo(path) for path in paths.values()):
        raise PreflightError("all action_01 preflight inputs must be project-local and outside F:")
    dispatch = _read(paths["dispatch"])
    discovery = _read(paths["discovery_result"])
    strict = _read(paths["discovery_strict_audit"])
    completion = _read(paths["completion_audit"])
    action00_completion = _read(paths["action00_completion"])
    replay = _read(paths["replay_binding"])
    cpu_smoke = _read(paths["cpu_smoke"])
    source_binding = _read(paths["source_binding"])
    machine = _read(paths["machine_contract"])
    registry = _read(paths["registry"])
    status = _read(paths["status"])
    command_plan = _read(paths["command_plan"])
    baseline = _read(paths["baseline_result"])
    selected = [dict(row) for row in list(discovery.get("selected_actions") or [])]
    command = list(command_plan.get("e8g_command") or [])
    action_dir = paths["command_plan"].parent
    expected_shard = paths["discovery_result"].parent / "forced_returns" / "action_01"
    job = next(
        (dict(row) for row in list(dispatch.get("jobs") or []) if row.get("job_id") == "city_only_c3_seed2026079701_g0t1"),
        {},
    )
    current_permission = dict(registry.get("current_permission") or {})
    status_permission = dict(status.get("current_permission") or {})
    runner = ROOT / "scripts" / "run_t32_c3_forced_return_label.py"
    source_runner = dict(dict(source_binding.get("current_code") or {}).get("c3_forced_return_runner") or {})
    checkpoints = dict(dispatch.get("checkpoints") or {})
    action00_execution = dict(action00_completion.get("execution_bindings") or {})
    action00_label_path = Path(str(dict(action00_execution.get("closed_loop_label") or {}).get("path") or "")).resolve()
    action00_strict_path = Path(str(dict(action00_execution.get("strict_forced_audit") or {}).get("path") or "")).resolve()
    action00_label = _read(action00_label_path) if action00_label_path.is_file() else {}
    action00_strict = _read(action00_strict_path) if action00_strict_path.is_file() else {}
    existing_runtime = [
        action_dir / name
        for name in (
            "c3_forced_return_execution_plan.json", "c3_forced_return_runtime_stdout_stderr.log",
            "c3_forced_return_result.json", "c3_closed_loop_label.json", "gate_decision.json",
        )
    ]
    checks = {
        "r7_dispatch_payload_identity": (
            _sha(paths["dispatch"]) == DISPATCH_SHA256
            and dispatch.get("payload_sha256") == DISPATCH_PAYLOAD_SHA256
            and dispatch.get("schema") == "md_qd_swarm_t32_city_only_c3_collection_dispatch_v1"
            and dispatch.get("status") == "city_only_collection_dispatch_constructed_cpu_gates_pending"
        ),
        "exact_city_job_identity": (
            job.get("layout_id") == "RIVERMARK_CITY"
            and int(job.get("base_seed", -1)) == 2026079701
            and job.get("scenario_cell_id") == "G0T1"
            and job.get("geometry_owner") == "G0"
            and job.get("runtime_overlay") == "T1_F4_F5"
            and job.get("within_city_only") is True
            and job.get("map_disjoint") is False
        ),
        "discovery_completed_once_and_bound": (
            completion.get("gate_status") == "pass_city_only_c3_first_fresh_discovery_completion_reconciled"
            and strict.get("gate_status") == "pass_city_only_c3_collection_discovery_strict_lineage_and_runtime_opportunity"
            and str(dict(discovery.get("dispatch_manifest") or {}).get("sha256") or "") == _sha(paths["dispatch"])
            and str(dict(strict.get("discovery_result") or {}).get("sha256") or "") == _sha(paths["discovery_result"])
        ),
        "action00_completed_and_consumed": (
            action00_completion.get("gate_status") == "pass_city_only_c3_r7_action00_default_forced_completion_reconciled"
            and action00_completion.get("next_gate") == "no_automatic_nondefault_authorization"
            and all(value is False for value in dict(action00_completion.get("consumed_permissions") or {}).values())
            and _matches(dict(action00_execution.get("forced_result") or {}), paths["baseline_result"])
            and _bound_artifact(dict(action00_execution.get("closed_loop_label") or {}))
            and _bound_artifact(dict(action00_execution.get("strict_forced_audit") or {}))
            and action00_label.get("closed_loop_label_training_eligible") is True
            and action00_label.get("route_executed") is True
            and action00_label.get("hidden_leakage") is False
            and action00_strict.get("gate_status") == "pass_city_only_c3_r7_action00_default_forced_return"
        ),
        "fixed_action01_identity": (
            len(selected) == 4
            and str(dict(selected[ACTION_INDEX].get("action") or {}).get("action_id") or "") == ACTION_ID
            and selected[ACTION_INDEX].get("role") == ACTION_ROLE
            and selected[0].get("role") == "heuristic_default"
            and command_plan.get("action_index") == ACTION_INDEX
            and command_plan.get("action_id") == ACTION_ID
            and command_plan.get("candidate_set_hash") == CANDIDATE_SET_HASH
            and command_plan.get("public_state_hash") == PUBLIC_STATE_HASH
            and command_plan.get("decision_context") == "runtime_retask"
            and command_plan.get("decision_update_index") == 24
        ),
        "immutable_command_plan_and_clean_shard": (
            action_dir == expected_shard
            and command_plan.get("schema") == "md_qd_swarm_t32_c3_forced_return_plan_v2"
            and command_plan.get("command_only") is True
            and command_plan.get("plan_role") == "command_only_preflight"
            and command_plan.get("isaac_started") is False
            and not any(path.exists() for path in existing_runtime)
            and not (action_dir / "c3_forced_return_plan.json").exists()
        ),
        "u120_c1b_legacy_controller_and_one_lane": (
            _arg(command, "--policy-updates") == "120"
            and _arg(command, "--steps-per-update") == "80"
            and _arg(command, "--t32-forced-oracle-evaluation-updates") == "120"
            and _arg(command, "--t32-forced-candidate-action-id") == ACTION_ID
            and _arg(command, "--t32-forced-candidate-set-hash") == CANDIDATE_SET_HASH
            and _arg(command, "--t32-forced-decision-update-index") == "24"
            and _arg(command, "--t32-candidate-action-selector") == "forced"
            and _arg(command, "--t32-candidate-action-runtime-selector") == "forced"
            and _arg(command, "--t32-candidate-action-post-confirm-selector") == "forced"
            and _arg(command, "--low-level-controller") == "legacy_hover_pd"
            and _arg(command, "--t32-descriptor-cell-ranker-checkpoint")
            == str(dict(checkpoints.get("descriptor_cell_ranker") or {}).get("path") or "")
            and int(dict(dispatch.get("execution") or {}).get("initial_parallel_isaac_processes", -1)) == 1
            and int(dict(dispatch.get("budget") or {}).get("maximum_parallel_isaac_processes", -1)) >= 1
            and int(dict(dispatch.get("budget") or {}).get("maximum_retries_per_row", -1)) >= 0
        ),
        "c1b_base_policy_ranker_and_e8g_gate_bound": (
            all(_bound_artifact(dict(checkpoints.get(name) or {})) for name in (
                "c1b_warm_start", "base_policy", "descriptor_cell_ranker", "e8g_gate"
            ))
            and dict(dispatch.get("runtime_control_contract") or {}).get("low_level_controller") == "legacy_hover_pd"
        ),
        "replay_binding_and_current_runner": (
            replay.get("gate_status") == "pass_city_only_c3_forced_replay_binding"
            and dict(replay.get("historical_dispatch") or {}) == _binding(paths["dispatch"])
            and dict(replay.get("discovery_result") or {}) == _binding(paths["discovery_result"])
            and dict(replay.get("current_forced_return_runner") or {}) == _binding(runner)
            and _sha(runner) == FORCED_RUNNER_SHA256
            and dict(source_binding.get("replay_binding") or {}) == _binding(paths["replay_binding"])
            and source_runner == _binding(runner)
        ),
        "cpu_smoke_and_source_binding_current": (
            cpu_smoke.get("gate_status") == "pass_city_only_c3_forced_return_v2_cpu_smoke"
            and source_binding.get("gate_status") == "pass_city_only_c3_r7_action01_opportunity_current_source_binding"
            and dict(cpu_smoke.get("command_plan") or {}) == _binding(paths["command_plan"])
            and dict(source_binding.get("command_plan") or {}) == _binding(paths["command_plan"])
            and source_binding.get("isaac_started") is False
            and source_binding.get("long_rollout_started") is False
        ),
        "machine_safety_return_and_split_contract": (
            str(dict(dispatch.get("machine_contract") or {}).get("sha256") or "") == _sha(paths["machine_contract"])
            and machine.get("schema") == "md_qd_swarm_t32_machine_contract_v2"
            and float(dict(dispatch.get("return_contract") or {}).get("weights", {}).get("qd_score", -1)) == 0.0
            and float(dict(dispatch.get("return_contract") or {}).get("weights", {}).get("duplicate_coverage", -1)) == 0.0
            and str(job.get("layout_split_role") or "") == "fresh_city_train"
        ),
        "same_state_default_baseline": (
            baseline.get("status") == "pass_c3_forced_return"
            and baseline.get("action_role") == "heuristic_default"
            and baseline.get("candidate_set_hash") == CANDIDATE_SET_HASH
            and baseline.get("public_state_hash") == PUBLIC_STATE_HASH
            and baseline.get("hidden_leakage") is False
            and bool(baseline.get("route_hash"))
            and bool(baseline.get("executed_route_hash"))
            and dict(baseline.get("rollout_metrics") or {}).get("route_executed") is True
        ),
        "downstream_permissions_remain_closed_preauthorization": (
            current_permission.get("city_only_c3_r7_seed2026079701_g0t1_action00_default_forced_allowed_after_v2_preflight") is False
            and current_permission.get("city_only_c3_r7_seed2026079701_g0t1_nondefault_forced_allowed") is False
            and current_permission.get("city_only_c3_r7_seed2026079701_g0t1_action01_forced_allowed_after_preflight", False) is False
            and current_permission.get("city_only_c3_r7_seed2026079701_g1t1_allowed") is False
            and current_permission.get("city_only_c3_r7_second_seed_allowed") is False
            and current_permission.get("c3_collection_allowed") is False
            and current_permission.get("formal_training_allowed") is False
            and current_permission.get("c4_allowed") is False
            and current_permission.get("c5_allowed") is False
            and current_permission.get("validation64_allowed") is False
            and current_permission.get("blind128_allowed") is False
            and status_permission == current_permission
        ),
    }
    metadata = {
        "inputs": {name: _binding(path) for name, path in paths.items()},
        "gpu_baseline": _gpu_baseline(),
        "existing_isaac_processes": _isaac_processes(),
        "effective_execution": {
            "layout_id": "RIVERMARK_CITY", "base_seed": 2026079701, "scenario_cell_id": "G0T1",
            "action_index": ACTION_INDEX, "action_role": ACTION_ROLE, "action_id": ACTION_ID,
            "candidate_set_hash": CANDIDATE_SET_HASH, "public_state_hash": PUBLIC_STATE_HASH,
            "policy_updates": 120, "steps_per_update": 80, "horizon_updates": 120,
            "parallelism": 1, "maximum_retries": 0, "replay_mode": "replay_from_episode_start",
            "snapshot_clone": False, "formal_matched_state_oracle_claim": False,
            "expected_output_dir": str(expected_shard),
        },
    }
    checks["gpu_baseline_available"] = bool(metadata["gpu_baseline"].get("available"))
    checks["no_preexisting_isaac_process"] = not metadata["existing_isaac_processes"].get("rows")
    checks["all_paths_project_local_and_no_f_drive"] = all(_inside_repo(path) for path in [*paths.values(), expected_shard])
    return metadata, checks, {"dispatch": dispatch, "registry": registry, "status": status}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "dispatch", "discovery_result", "discovery_strict_audit", "completion_audit", "action00_completion",
        "replay_binding", "cpu_smoke", "source_binding", "machine_contract", "registry", "status",
        "command_plan", "baseline_result",
    ):
        parser.add_argument("--" + name.replace("_", "-"), dest=name, required=True, type=Path)
    parser.add_argument("--smoke-field-output", required=True, type=Path)
    parser.add_argument("--long-preflight-output", required=True, type=Path)
    args = parser.parse_args()
    metadata, checks, _ = _validate(args)
    common = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": metadata["inputs"],
        "effective_execution": metadata["effective_execution"],
        "checks": checks,
        "gpu_baseline": metadata["gpu_baseline"],
        "existing_isaac_processes": metadata["existing_isaac_processes"],
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": (
            "CPU-only action_01 preflight. It authorizes neither execution nor a selector, C3 training, RL, QD, "
            "map-disjoint, validation, blind, or generalization claim."
        ),
    }
    smoke = {
        **common,
        "schema": SMOKE_SCHEMA,
        "gate_status": (
            "pass_city_only_c3_r7_action01_opportunity_smoke_field_audit" if all(checks.values())
            else "fail_city_only_c3_r7_action01_opportunity_smoke_field_audit"
        ),
    }
    smoke_path = args.smoke_field_output.resolve()
    _write_new(smoke_path, smoke)
    long = {
        **common,
        "schema": PREFLIGHT_SCHEMA,
        "smoke_field_audit": _binding(smoke_path),
        "gate_status": (
            "pass_city_only_c3_r7_action01_opportunity_long_budget_preflight" if all(checks.values())
            else "fail_city_only_c3_r7_action01_opportunity_long_budget_preflight"
        ),
    }
    _write_new(args.long_preflight_output.resolve(), long)
    print(json.dumps({
        "smoke_field_output": str(smoke_path), "smoke_gate": smoke["gate_status"],
        "long_preflight_output": str(args.long_preflight_output.resolve()), "long_gate": long["gate_status"],
        "failed_checks": [name for name, passed in checks.items() if not passed],
    }, indent=2))
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
