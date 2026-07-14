"""Fail closed for the one r7 City-only action_00 forced replay launch."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
SMOKE_SCHEMA = "md_qd_swarm_t32_city_only_c3_r7_action00_default_forced_smoke_field_audit_v2"
PREFLIGHT_SCHEMA = "md_qd_swarm_t32_city_only_c3_r7_action00_default_forced_long_budget_preflight_v2"
EXPECTED_ACTION_ID = "RIVERMARK_CITY|d0|a3|p4|descriptor_cell_ranker_candidate+route_continuity"
EXPECTED_CANDIDATE_SET_HASH = "5145ae677c4517b8"
EXPECTED_PUBLIC_STATE_HASH = "af5607026245d4ef"


class PreflightError(ValueError):
    """Raised when the narrowly authorized default replay is not launch-safe."""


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
        raise PreflightError(f"missing bound artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _bound(row: dict[str, Any]) -> bool:
    path = Path(str(row.get("path") or ""))
    path = path if path.is_absolute() else ROOT / path
    return path.is_file() and str(row.get("sha256") or "") == _sha(path)


def _matches_ref(row: dict[str, Any], path: Path) -> bool:
    """Compare a path/hash reference whether or not it carries a size field."""
    return (
        Path(str(row.get("path") or "")).resolve() == path.resolve()
        and str(row.get("sha256") or "") == _sha(path)
    )


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path = path.resolve()
    if path.exists():
        raise PreflightError(f"refusing to overwrite immutable preflight artifact: {path}")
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


def _arg(command: list[Any], flag: str) -> str | None:
    values = [str(command[index + 1]) for index, item in enumerate(command[:-1]) if str(item) == flag]
    return values[0] if len(values) == 1 else None


def _all_under_repo(paths: list[Path]) -> bool:
    root = ROOT.resolve()
    return all(path.resolve().drive.upper() != "F:" and path.resolve().is_relative_to(root) for path in paths)


def _gpu_snapshot() -> dict[str, Any]:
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
    command = (
        "Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine -match "
        "'run_t32_c3_forced_return_label|isaac-sim|kit\\.exe' } | "
        "Select-Object ProcessId,Name,CommandLine | ConvertTo-Json -Compress"
    )
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command", command],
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


def _check_binding_set(rows: dict[str, Any]) -> bool:
    return all(isinstance(row, dict) and _bound(dict(row)) for row in rows.values())


def _validate(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, bool], list[str]]:
    dispatch_path = args.dispatch.resolve()
    discovery_path = args.discovery_result.resolve()
    strict_path = args.discovery_strict_audit.resolve()
    completion_path = args.completion_audit.resolve()
    replay_path = args.replay_binding.resolve()
    cpu_smoke_path = args.cpu_smoke.resolve()
    source_binding_path = args.source_binding.resolve()
    machine_path = args.machine_contract.resolve()
    registry_path = args.registry.resolve()
    status_path = args.status.resolve()
    command_plan_path = args.command_plan.resolve()
    action_dir = command_plan_path.parent
    runner_path = ROOT / "scripts" / "run_t32_c3_forced_return_label.py"

    dispatch = _read(dispatch_path)
    discovery = _read(discovery_path)
    strict = _read(strict_path)
    completion = _read(completion_path)
    replay = _read(replay_path)
    cpu_smoke = _read(cpu_smoke_path)
    source_binding = _read(source_binding_path)
    machine = _read(machine_path)
    registry = _read(registry_path)
    status = _read(status_path)
    command_plan = _read(command_plan_path)
    command = list(command_plan.get("e8g_command") or [])
    selected = [dict(item) for item in list(discovery.get("selected_actions") or [])]
    job_rows = [dict(item) for item in list(dispatch.get("jobs") or [])]
    job = next((item for item in job_rows if item.get("job_id") == "city_only_c3_seed2026079701_g0t1"), {})
    checkpoints = dict(dispatch.get("checkpoints") or {})
    expected_execution = action_dir / "c3_forced_return_execution_plan.json"
    expected_log = action_dir / "c3_forced_return_runtime_stdout_stderr.log"
    expected_result = action_dir / "c3_forced_return_result.json"
    expected_label = action_dir / "c3_closed_loop_label.json"
    old_plan = action_dir / "c3_forced_return_plan.json"
    entries = {item.name for item in action_dir.iterdir()} if action_dir.is_dir() else set()
    permissions = dict(registry.get("current_permission") or {})
    status_permissions = dict(status.get("current_permission") or {})
    source_current = dict(source_binding.get("current_code") or {})
    source_runner = dict(source_current.get("c3_forced_return_runner") or {})
    dispatch_machine = dict(dispatch.get("machine_contract") or {})

    checks = {
        "r7_dispatch_identity": (
            dispatch.get("schema") == "md_qd_swarm_t32_city_only_c3_collection_dispatch_v1"
            and _sha(dispatch_path) == "89557bb6b6840d19160e054028c84d8c4d3a0617ba90a1f93863429d0ed1e72c"
            and dispatch.get("payload_sha256") == "c258abd780d38501c41eddf0c4cc889cb471a6be9155d5e56c9ff6eb2b55c1f3"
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
            and str(dict(discovery.get("dispatch_manifest") or {}).get("sha256") or "") == _sha(dispatch_path)
            and str(dict(strict.get("discovery_result") or {}).get("sha256") or "") == _sha(discovery_path)
            and str(dict(completion.get("discovery_result") or {}).get("sha256") or "") == _sha(discovery_path)
        ),
        "fixed_default_identity": (
            len(selected) == 4
            and selected[0].get("role") == "heuristic_default"
            and str(dict(selected[0].get("action") or {}).get("action_id") or "") == EXPECTED_ACTION_ID
            and command_plan.get("action_index") == 0
            and command_plan.get("action_id") == EXPECTED_ACTION_ID
            and command_plan.get("candidate_set_hash") == EXPECTED_CANDIDATE_SET_HASH
            and command_plan.get("public_state_hash") == EXPECTED_PUBLIC_STATE_HASH
            and command_plan.get("decision_context") == "runtime_retask"
            and command_plan.get("decision_update_index") == 24
        ),
        "immutable_v2_command_plan": (
            command_plan.get("schema") == "md_qd_swarm_t32_c3_forced_return_plan_v2"
            and command_plan.get("plan_role") == "command_only_preflight"
            and command_plan.get("command_only") is True
            and command_plan.get("gate_status") == "pass_c3_forced_return_command_only"
            and command_plan.get("isaac_started") is False
            and command_plan.get("snapshot_clone") is False
            and command_plan.get("formal_oracle_claim") is False
            and command_plan_path.name == "c3_forced_return_command_plan.json"
        ),
        "v2_replay_binding_current_runner": (
            replay.get("gate_status") == "pass_city_only_c3_forced_replay_binding"
            and dict(replay.get("current_forced_return_runner") or {}) == _binding(runner_path)
            and _matches_ref(dict(command_plan.get("replay_binding") or {}), replay_path)
            and _matches_ref(dict(command_plan.get("entrypoint") or {}), runner_path)
            and source_runner == _binding(runner_path)
        ),
        "cpu_smoke_and_source_binding_current": (
            cpu_smoke.get("gate_status") == "pass_city_only_c3_forced_return_v2_cpu_smoke"
            and source_binding.get("gate_status") == "pass_city_only_c3_forced_return_v2_current_source_binding"
            and dict(cpu_smoke.get("runner") or {}) == _binding(runner_path)
            and dict(source_binding.get("command_plan") or {}) == _binding(command_plan_path)
            and source_binding.get("isaac_started") is False
            and source_binding.get("long_rollout_started") is False
        ),
        "u120_and_forced_parameter_bridge": (
            _arg(command, "--policy-updates") == "120"
            and _arg(command, "--steps-per-update") == "80"
            and _arg(command, "--t32-forced-oracle-evaluation-updates") == "120"
            and _arg(command, "--t32-forced-candidate-action-id") == EXPECTED_ACTION_ID
            and _arg(command, "--t32-forced-candidate-set-hash") == EXPECTED_CANDIDATE_SET_HASH
            and _arg(command, "--t32-forced-decision-update-index") == "24"
            and _arg(command, "--t32-candidate-action-selector") == "forced"
            and _arg(command, "--t32-candidate-action-runtime-selector") == "forced"
            and _arg(command, "--t32-candidate-action-post-confirm-selector") == "forced"
        ),
        "c1b_base_policy_ranker_and_legacy_controller_bound": (
            all(name in checkpoints and _bound(dict(checkpoints[name])) for name in ("c1b_warm_start", "base_policy", "descriptor_cell_ranker", "e8g_gate"))
            and _arg(command, "--low-level-controller") == "legacy_hover_pd"
            and _arg(command, "--t32-descriptor-cell-ranker-checkpoint") == str(checkpoints["descriptor_cell_ranker"]["path"])
        ),
        "machine_safety_and_return_contract": (
            _sha(machine_path) == str(dispatch_machine.get("sha256") or "")
            and machine.get("schema") == "md_qd_swarm_t32_machine_contract_v2"
            and dict(dispatch.get("runtime_control_contract") or {}).get("low_level_controller") == "legacy_hover_pd"
            and float(dict(dispatch.get("return_contract") or {}).get("weights", {}).get("qd_score", -1)) == 0.0
            and float(dict(dispatch.get("return_contract") or {}).get("weights", {}).get("duplicate_coverage", -1)) == 0.0
            and dict(dispatch.get("return_contract") or {}).get("qd_score_weight_must_be_zero") is True
            and dict(dispatch.get("return_contract") or {}).get("duplicate_coverage_weight_must_be_zero") is True
        ),
        "effective_one_lane_no_retry": (
            int(dict(dispatch.get("execution") or {}).get("initial_parallel_isaac_processes", -1)) == 1
            and int(args.parallelism) == 1
            and int(args.retries) == 0
            and int(dict(dispatch.get("budget") or {}).get("maximum_parallel_isaac_processes", -1)) >= 1
            and int(dict(dispatch.get("budget") or {}).get("maximum_retries_per_row", -1)) >= 0
        ),
        "action_shard_clean_and_isolated": (
            action_dir.parent.name == "forced_returns"
            and _arg(command, "--output-dir") == str(action_dir)
            and command_plan_path.is_file()
            and old_plan.is_file()
            and not any(path.exists() for path in (expected_execution, expected_log, expected_result, expected_label))
            and entries == {"c3_forced_return_command_plan.json", "c3_forced_return_plan.json"}
        ),
        "replay_from_episode_start_and_no_f_drive": (
            command_plan.get("replay_mode") == "replay_from_episode_start"
            and command_plan.get("snapshot_clone") is False
            and command_plan.get("formal_oracle_claim") is False
            and _all_under_repo([dispatch_path, discovery_path, strict_path, completion_path, replay_path, cpu_smoke_path, source_binding_path, machine_path, registry_path, status_path, command_plan_path, action_dir])
        ),
        "discovery_closed_and_downstream_closed": (
            permissions.get("city_only_first_fresh_g0t1_discovery_allowed_after_preflight") is False
            and status_permissions.get("city_only_first_fresh_g0t1_discovery_allowed_after_preflight") is False
            and permissions.get("c3_collection_allowed") is False
            and permissions.get("formal_training_allowed") is False
            and permissions.get("validation64_allowed") is False
            and permissions.get("blind128_allowed") is False
        ),
    }
    inputs = {
        "dispatch": _binding(dispatch_path),
        "discovery_result": _binding(discovery_path),
        "discovery_strict_audit": _binding(strict_path),
        "completion_audit": _binding(completion_path),
        "replay_binding": _binding(replay_path),
        "cpu_smoke": _binding(cpu_smoke_path),
        "source_binding": _binding(source_binding_path),
        "machine_contract": _binding(machine_path),
        "registry": _binding(registry_path),
        "status": _binding(status_path),
        "command_plan": _binding(command_plan_path),
        "runner": _binding(runner_path),
    }
    return inputs, checks, [check_id for check_id, passed in checks.items() if not passed]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("smoke-fields", "long-budget"):
        child = subparsers.add_parser(name)
        child.add_argument("--dispatch", required=True, type=Path)
        child.add_argument("--discovery-result", required=True, type=Path)
        child.add_argument("--discovery-strict-audit", required=True, type=Path)
        child.add_argument("--completion-audit", required=True, type=Path)
        child.add_argument("--replay-binding", required=True, type=Path)
        child.add_argument("--cpu-smoke", required=True, type=Path)
        child.add_argument("--source-binding", required=True, type=Path)
        child.add_argument("--machine-contract", required=True, type=Path)
        child.add_argument("--registry", required=True, type=Path)
        child.add_argument("--status", required=True, type=Path)
        child.add_argument("--command-plan", required=True, type=Path)
        child.add_argument("--parallelism", required=True, type=int)
        child.add_argument("--retries", required=True, type=int)
        child.add_argument("--output", required=True, type=Path)
    long = subparsers.choices["long-budget"]
    long.add_argument("--smoke-field-audit", required=True, type=Path)
    long.add_argument("--estimated-wall-clock-minutes", required=True, type=float)
    long.add_argument("--operator-time-notice-given", action="store_true")
    args = parser.parse_args()
    inputs, checks, failures = _validate(args)
    payload: dict[str, Any] = {
        "schema": SMOKE_SCHEMA if args.command == "smoke-fields" else PREFLIGHT_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": inputs,
        "checks": checks,
        "effective_execution": {
            "layout_id": "RIVERMARK_CITY",
            "base_seed": 2026079701,
            "scenario_cell_id": "G0T1",
            "action_index": 0,
            "action_role": "heuristic_default",
            "forced_action_count": 1,
            "policy_updates": 120,
            "steps_per_update": 80,
            "parallelism": int(args.parallelism),
            "maximum_retries": int(args.retries),
            "output_dir": str(args.command_plan.resolve().parent),
            "replay_mode": "replay_from_episode_start",
            "snapshot_clone": False,
        },
        "failures": failures,
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "Prelaunch integrity only for one City-only default forced replay. It does not execute a rollout or establish C3 training, RL, QD, validation, blind, map-disjoint, cross-map, or generalization evidence.",
    }
    if args.command == "long-budget":
        smoke = _read(args.smoke_field_audit.resolve())
        smoke_ok = (
            smoke.get("schema") == SMOKE_SCHEMA
            and smoke.get("gate_status") == "pass_city_only_c3_r7_action00_default_forced_smoke_field_audit_v2"
            and dict(smoke.get("inputs") or {}).get("command_plan") == inputs["command_plan"]
        )
        payload["smoke_field_audit"] = _binding(args.smoke_field_audit.resolve())
        payload["estimated_wall_clock_minutes"] = float(args.estimated_wall_clock_minutes)
        payload["operator_time_notice_given"] = bool(args.operator_time_notice_given)
        payload["vram_strategy"] = "Record baseline; run exactly one Isaac process; do not launch a second lane."
        payload["gpu_baseline"] = _gpu_snapshot()
        payload["isaac_process_baseline"] = _isaac_processes()
        payload["checks"]["smoke_field_audit_current"] = smoke_ok
        payload["checks"]["operator_notice_recorded"] = bool(args.operator_time_notice_given)
        payload["checks"]["six_to_eight_minute_estimate"] = 6.0 <= float(args.estimated_wall_clock_minutes) <= 8.0
        payload["checks"]["gpu_baseline_available"] = bool(payload["gpu_baseline"].get("available"))
        payload["checks"]["no_preexisting_isaac_process"] = not list(payload["isaac_process_baseline"].get("rows") or [])
        payload["failures"] = [key for key, value in payload["checks"].items() if not value]
    payload["gate_status"] = (
        "pass_city_only_c3_r7_action00_default_forced_smoke_field_audit_v2"
        if args.command == "smoke-fields" and not payload["failures"]
        else "pass_city_only_c3_r7_action00_default_forced_long_budget_preflight_v2"
        if args.command == "long-budget" and not payload["failures"]
        else "fail_city_only_c3_r7_action00_default_forced_preflight_v2"
    )
    _write_new(args.output, payload)
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": payload["gate_status"], "failures": payload["failures"]}, indent=2))
    return 0 if not payload["failures"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
