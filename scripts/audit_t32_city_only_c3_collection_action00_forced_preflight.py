"""Fail closed for one fresh City-only G0T1 default forced-return replay."""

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
RUNNER = ROOT / "scripts" / "run_t32_c3_forced_return_label.py"
SMOKE_SCHEMA = "md_qd_swarm_t32_city_only_c3_collection_action00_forced_smoke_field_audit_v1"
PREFLIGHT_SCHEMA = "md_qd_swarm_t32_city_only_c3_collection_action00_forced_long_budget_preflight_v1"


class PreflightError(ValueError):
    """Raised when the one-action City replay is not launch-safe."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise PreflightError(f"required artifact is missing: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise PreflightError(f"expected JSON object: {path}")
    return payload


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path = path.resolve()
    if path.exists():
        raise PreflightError(f"refusing to overwrite immutable preflight artifact: {path}")
    if path.drive.upper() == "F:" or not path.is_relative_to(ROOT.resolve()):
        raise PreflightError("preflight output must be project-local and never use F drive")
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


def _same(row: dict[str, Any], path: Path) -> bool:
    try:
        bound = _binding(path)
        return (
            Path(str(row.get("path") or "")).resolve() == path.resolve()
            and str(row.get("sha256") or "") == bound["sha256"]
            and ("size_bytes" not in row or int(row["size_bytes"]) == bound["size_bytes"])
        )
    except (OSError, ValueError):
        return False


def _arg(command: list[Any], flag: str) -> str | None:
    positions = [index for index, item in enumerate(command[:-1]) if str(item) == flag]
    return str(command[positions[0] + 1]) if len(positions) == 1 else None


def _payload_sha256(manifest: dict[str, Any]) -> str:
    body = {key: value for key, value in manifest.items() if key not in {"payload_sha256", "prelaunch_review"}}
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _in_project(paths: list[Path]) -> bool:
    root = ROOT.resolve()
    return all(path.resolve().drive.upper() != "F:" and path.resolve().is_relative_to(root) for path in paths)


def _gpu_snapshot() -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return {"available": False, "reason": "nvidia-smi unavailable"}
    completed = subprocess.run(
        [executable, "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
    )
    return {
        "available": completed.returncode == 0,
        "returncode": completed.returncode,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


def _isaac_processes() -> dict[str, Any]:
    command = (
        "Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine -match "
        "'run_t32_c3_forced_return_label|isaac-sim|kit\\.exe' } | "
        "Select-Object ProcessId,Name,CommandLine | ConvertTo-Json -Compress"
    )
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-Command", command],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
    )
    rows: list[Any] = []
    if completed.returncode == 0 and completed.stdout.strip():
        decoded = json.loads(completed.stdout)
        rows = decoded if isinstance(decoded, list) else [decoded]
    return {"query_returncode": completed.returncode, "rows": rows, "stderr": completed.stderr.strip()}


def _validate(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, bool], dict[str, Any]]:
    paths = {
        "dispatch": args.dispatch.resolve(),
        "discovery_result": args.discovery_result.resolve(),
        "discovery_strict_audit": args.discovery_strict_audit.resolve(),
        "completion_audit": args.completion_audit.resolve(),
        "replay_binding": args.replay_binding.resolve(),
        "cpu_smoke": args.cpu_smoke.resolve(),
        "source_binding": args.source_binding.resolve(),
        "machine_contract": args.machine_contract.resolve(),
        "registry": args.registry.resolve(),
        "status": args.status.resolve(),
        "command_plan": args.command_plan.resolve(),
    }
    payloads = {name: _read(path) for name, path in paths.items()}
    dispatch = payloads["dispatch"]
    discovery = payloads["discovery_result"]
    strict = payloads["discovery_strict_audit"]
    completion = payloads["completion_audit"]
    replay = payloads["replay_binding"]
    cpu_smoke = payloads["cpu_smoke"]
    source_binding = payloads["source_binding"]
    machine = payloads["machine_contract"]
    registry = payloads["registry"]
    status = payloads["status"]
    command_plan = payloads["command_plan"]
    jobs = [dict(item) for item in dispatch.get("jobs") or []]
    job = next((item for item in jobs if item.get("job_id") == args.job_id), {})
    selected = [dict(item) for item in discovery.get("selected_actions") or []]
    default = dict(selected[0]) if selected else {}
    action = dict(default.get("action") or {})
    command = list(command_plan.get("e8g_command") or [])
    action_dir = paths["command_plan"].parent
    expected_action_dir = paths["discovery_result"].parent / "forced_returns" / "action_00"
    checkpoints = dict(dispatch.get("checkpoints") or {})
    permissions = dict(registry.get("current_permission") or {})
    status_permissions = dict(status.get("current_permission") or {})
    execution_paths = [
        action_dir / "c3_forced_return_execution_plan.json",
        action_dir / "c3_forced_return_runtime_stdout_stderr.log",
        action_dir / "c3_forced_return_launch_record.json",
        action_dir / "c3_forced_return_result.json",
        action_dir / "c3_closed_loop_label.json",
    ]
    entries = {path.name for path in action_dir.iterdir()} if action_dir.is_dir() else set()

    checks = {
        "dispatch_payload_and_city_job": (
            dispatch.get("schema") == "md_qd_swarm_t32_city_only_c3_collection_dispatch_v1"
            and dispatch.get("status") == "city_only_collection_dispatch_constructed_cpu_gates_pending"
            and str(dispatch.get("payload_sha256") or "") == _payload_sha256(dispatch)
            and job.get("job_id") == args.job_id
            and job.get("layout_id") == "RIVERMARK_CITY"
            and int(job.get("base_seed", -1)) == int(args.base_seed)
            and job.get("scenario_cell_id") == "G0T1"
            and job.get("geometry_owner") == "G0"
            and job.get("runtime_overlay") == "T1_F4_F5"
            and job.get("layout_split_role") == "fresh_city_train"
            and job.get("within_city_only") is True
            and job.get("map_disjoint") is False
        ),
        "completed_discovery_and_strict_lineage": (
            discovery.get("status") == "pass_c3_candidate_discovery"
            and str(dict(discovery.get("dispatch_manifest") or {}).get("sha256") or "") == _sha(paths["dispatch"])
            and strict.get("gate_status") == "pass_city_only_c3_collection_discovery_strict_lineage_and_runtime_opportunity"
            and _same(dict(strict.get("discovery_result") or {}), paths["discovery_result"])
            and completion.get("gate_status") == "pass_city_only_c3_first_fresh_discovery_completion_reconciled"
            and _same(dict(completion.get("discovery_result") or {}), paths["discovery_result"])
            and _same(dict(completion.get("strict_discovery_audit") or {}), paths["discovery_strict_audit"])
        ),
        "fixed_default_identity": (
            len(selected) == 4
            and default.get("action_index") == 0
            and default.get("role") == "heuristic_default"
            and str(action.get("action_id") or "")
            and command_plan.get("action_index") == 0
            and command_plan.get("action_id") == action.get("action_id")
            and command_plan.get("candidate_set_hash") == dict(discovery.get("decision") or {}).get("candidate_set_hash")
            and command_plan.get("public_state_hash") == dict(discovery.get("decision") or {}).get("public_state_hash")
            and command_plan.get("decision_context") == dict(discovery.get("decision") or {}).get("context")
            and command_plan.get("decision_update_index") == dict(discovery.get("decision") or {}).get("update_index")
        ),
        "immutable_command_plan_and_replay_binding": (
            command_plan.get("schema") == "md_qd_swarm_t32_c3_forced_return_plan_v2"
            and command_plan.get("plan_role") == "command_only_preflight"
            and command_plan.get("command_only") is True
            and command_plan.get("gate_status") == "pass_c3_forced_return_command_only"
            and command_plan.get("isaac_started") is False
            and command_plan.get("replay_mode") == "replay_from_episode_start"
            and command_plan.get("snapshot_clone") is False
            and command_plan.get("formal_oracle_claim") is False
            and _same(dict(command_plan.get("entrypoint") or {}), RUNNER)
            and _same(dict(command_plan.get("replay_binding") or {}), paths["replay_binding"])
            and replay.get("schema") == "md_qd_swarm_t32_city_only_c3_forced_replay_binding_v2"
            and replay.get("gate_status") == "pass_city_only_c3_forced_replay_binding"
            and replay.get("job_id") == args.job_id
            and _same(dict(replay.get("historical_dispatch") or {}), paths["dispatch"])
            and _same(dict(replay.get("discovery_result") or {}), paths["discovery_result"])
            and _same(dict(replay.get("strict_discovery_audit") or {}), paths["discovery_strict_audit"])
            and _same(dict(replay.get("current_forced_return_runner") or {}), RUNNER)
        ),
        "cpu_smoke_and_current_source_binding": (
            cpu_smoke.get("gate_status") == "pass_city_only_c3_forced_return_v2_cpu_smoke"
            and _same(dict(cpu_smoke.get("command_plan") or {}), paths["command_plan"])
            and _same(dict(cpu_smoke.get("runner") or {}), RUNNER)
            and source_binding.get("gate_status") == "pass_city_only_c3_forced_return_v2_current_source_binding"
            and _same(dict(source_binding.get("command_plan") or {}), paths["command_plan"])
            and _same(dict(source_binding.get("replay_binding") or {}), paths["replay_binding"])
            and source_binding.get("isaac_started") is False
            and source_binding.get("long_rollout_started") is False
        ),
        "u120_forced_parameter_bridge": (
            _arg(command, "--policy-updates") == "120"
            and _arg(command, "--steps-per-update") == "80"
            and _arg(command, "--t32-forced-oracle-evaluation-updates") == "120"
            and _arg(command, "--t32-forced-candidate-action-id") == str(action.get("action_id") or "")
            and _arg(command, "--t32-forced-candidate-set-hash") == str(dict(discovery.get("decision") or {}).get("candidate_set_hash") or "")
            and _arg(command, "--t32-forced-decision-update-index") == str(dict(discovery.get("decision") or {}).get("update_index") or "")
            and all(_arg(command, flag) == "forced" for flag in (
                "--t32-candidate-action-selector",
                "--t32-candidate-action-runtime-selector",
                "--t32-candidate-action-post-confirm-selector",
            ))
        ),
        "c1b_ranker_controller_and_return_contract": (
            all(name in checkpoints and _same(dict(checkpoints[name]), Path(str(checkpoints[name].get("path") or ""))) for name in (
                "c1b_warm_start", "base_policy", "descriptor_cell_ranker", "e8g_gate"
            ))
            and _arg(command, "--low-level-controller") == "legacy_hover_pd"
            and _arg(command, "--t32-descriptor-cell-ranker-checkpoint") == str(checkpoints.get("descriptor_cell_ranker", {}).get("path") or "")
            and machine.get("schema") == "md_qd_swarm_t32_machine_contract_v2"
            and _same(dict(dispatch.get("machine_contract") or {}), paths["machine_contract"])
            and float(dict(dict(dispatch.get("return_contract") or {}).get("weights") or {}).get("qd_score", -1)) == 0.0
            and float(dict(dict(dispatch.get("return_contract") or {}).get("weights") or {}).get("duplicate_coverage", -1)) == 0.0
            and dict(dispatch.get("return_contract") or {}).get("qd_score_weight_must_be_zero") is True
            and dict(dispatch.get("return_contract") or {}).get("duplicate_coverage_weight_must_be_zero") is True
        ),
        "one_lane_no_retry_and_output_isolation": (
            int(args.parallelism) == 1
            and int(args.retries) == 0
            and int(dict(dispatch.get("execution") or {}).get("initial_parallel_isaac_processes", -1)) == 1
            and action_dir.resolve() == expected_action_dir.resolve()
            and _arg(command, "--output-dir") == str(action_dir.resolve())
            and entries == {"c3_forced_return_command_plan.json"}
            and not any(path.exists() for path in execution_paths)
        ),
        "authority_is_preflight_only_and_sealed_stages_closed": (
            permissions.get("c3_collection_allowed") is False
            and permissions.get("formal_training_allowed") is False
            and permissions.get("validation64_allowed") is False
            and permissions.get("blind128_allowed") is False
            and status_permissions.get("c3_collection_allowed") is False
            and status_permissions.get("formal_training_allowed") is False
            and dict(status.get("stage_status") or {}).get("return_supervised_training", {}).get("status")
            == "city_only_collection_first_block_g0t1_discovery_completed_forced_preflight_required"
        ),
        "all_inputs_project_local_no_f_drive": _in_project([*paths.values(), action_dir, RUNNER]),
    }
    inputs = {name: _binding(path) for name, path in paths.items()}
    inputs["runner"] = _binding(RUNNER)
    return inputs, checks, {"job": job, "action": action, "action_dir": action_dir}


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
        child.add_argument("--job-id", required=True)
        child.add_argument("--base-seed", required=True, type=int)
        child.add_argument("--parallelism", required=True, type=int)
        child.add_argument("--retries", required=True, type=int)
        child.add_argument("--output", required=True, type=Path)
    long = subparsers.choices["long-budget"]
    long.add_argument("--smoke-field-audit", required=True, type=Path)
    long.add_argument("--estimated-wall-clock-minutes", required=True, type=float)
    long.add_argument("--operator-time-notice-given", action="store_true")
    args = parser.parse_args()
    inputs, checks, context = _validate(args)
    payload: dict[str, Any] = {
        "schema": SMOKE_SCHEMA if args.command == "smoke-fields" else PREFLIGHT_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": inputs,
        "checks": checks,
        "effective_execution": {
            "layout_id": "RIVERMARK_CITY",
            "base_seed": int(args.base_seed),
            "scenario_cell_id": "G0T1",
            "action_index": 0,
            "action_role": "heuristic_default",
            "forced_action_count": 1,
            "policy_updates": 120,
            "steps_per_update": 80,
            "parallelism": int(args.parallelism),
            "maximum_retries": int(args.retries),
            "output_dir": str(context["action_dir"].resolve()),
            "replay_mode": "replay_from_episode_start",
            "snapshot_clone": False,
        },
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "CPU-only preflight for exactly one City-only default forced replay. It does not execute a rollout or establish collection, C3 training, RL, QD, validation, blind, map-disjoint, cross-map, or generalization evidence.",
    }
    if args.command == "long-budget":
        smoke = _read(args.smoke_field_audit.resolve())
        checks["smoke_field_audit_current"] = (
            smoke.get("schema") == SMOKE_SCHEMA
            and smoke.get("gate_status") == "pass_city_only_c3_collection_action00_forced_smoke_field_audit"
            and dict(smoke.get("inputs") or {}).get("command_plan") == inputs["command_plan"]
        )
        checks["operator_notice_recorded"] = bool(args.operator_time_notice_given)
        checks["six_to_eight_minute_estimate"] = 6.0 <= float(args.estimated_wall_clock_minutes) <= 8.0
        payload["smoke_field_audit"] = _binding(args.smoke_field_audit.resolve())
        payload["estimated_wall_clock_minutes"] = float(args.estimated_wall_clock_minutes)
        payload["operator_time_notice_given"] = bool(args.operator_time_notice_given)
        payload["vram_strategy"] = "Record baseline; run exactly one Isaac process; do not launch a second lane."
        payload["gpu_baseline"] = _gpu_snapshot()
        payload["isaac_process_baseline"] = _isaac_processes()
        checks["gpu_baseline_available"] = bool(payload["gpu_baseline"].get("available"))
        checks["no_preexisting_isaac_process"] = not list(payload["isaac_process_baseline"].get("rows") or [])
    failures = [name for name, passed in checks.items() if not passed]
    payload["failures"] = failures
    payload["gate_status"] = (
        "pass_city_only_c3_collection_action00_forced_smoke_field_audit"
        if args.command == "smoke-fields" and not failures
        else "pass_city_only_c3_collection_action00_forced_long_budget_preflight"
        if args.command == "long-budget" and not failures
        else "fail_city_only_c3_collection_action00_forced_preflight"
    )
    _write_new(args.output, payload)
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": payload["gate_status"], "failures": failures}, indent=2))
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
