#!/usr/bin/env python3
"""Preflight and launch the one permitted Rivermark-city recovery discovery."""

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

import t32_rivermark_city_recovery_bundle as bundle_contract


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
RECOVERY = ROOT / "paper_notes" / "_recovery_root_must_be_explicit"
DISPATCH = RECOVERY / "c3_rivermark_city_recovery_dispatch_manifest.json"
SOURCE_BINDING = RECOVERY / "rivermark_city_recovery_source_binding_reconciliation_audit.json"
RUNTIME_BINDING = RECOVERY / "isaac_runtime_binding_preflight.json"
PREFLIGHT = RECOVERY / "g0t1_discovery_long_budget_preflight.json"
LAUNCH_RECORD = RECOVERY / "g0t1_discovery_launch_record.json"
V3_LAUNCH_RECORD = (
    ROOT
    / "paper_notes"
    / "t32_rivermark_city_recovery_v3_20260713"
    / "runs"
    / "g0t1"
    / "rivermark_city_recovery_discovery_launch_record.json"
)
V3_STDERR = (
    ROOT
    / "paper_notes"
    / "t32_rivermark_city_recovery_v3_20260713"
    / "launcher_logs"
    / "g0t1_discovery_stderr.log"
)
V3_FAILURE_CLASSIFICATION = RECOVERY / "historical_v3_prelaunch_parameter_bridge_failure.json"
V4_PREFLIGHT = (
    ROOT
    / "paper_notes"
    / "t32_rivermark_city_recovery_v4_20260713"
    / "g0t1_discovery_long_budget_preflight.json"
)
V4_SCHEMA_FAILURE = RECOVERY / "historical_v4_preflight_nonboolean_check_failure.json"
JOB_ID = "rivermark_city_recovery_seed2026079601_g0t1"
CANDIDATE_RUNNER = ROOT / "scripts" / "run_t32_c3_candidate_discovery.py"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _payload_sha(manifest: dict[str, Any]) -> str:
    payload = {key: value for key, value in manifest.items() if key not in {"payload_sha256", "prelaunch_review"}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()


def _binding(path: Path) -> dict[str, object]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"missing bound file: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _atomic_json(path: Path, payload: dict[str, Any], *, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise ValueError(f"refusing to overwrite immutable artifact: {path}")
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _gpu_snapshot() -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {"available": False, "reason": "nvidia-smi unavailable"}
    query = subprocess.run(
        [executable, "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    processes = subprocess.run(
        [executable, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    return {
        "available": query.returncode == 0,
        "query_returncode": query.returncode,
        "gpu": query.stdout.strip(),
        "gpu_stderr": query.stderr.strip(),
        "compute_process_returncode": processes.returncode,
        "compute_processes": processes.stdout.strip(),
        "compute_process_stderr": processes.stderr.strip(),
    }


def _job(manifest: dict[str, Any]) -> dict[str, Any]:
    rows = [dict(row) for row in manifest.get("jobs") or [] if str(row.get("job_id") or "") == JOB_ID]
    if len(rows) != 1:
        raise ValueError(f"dispatch must contain exactly one {JOB_ID} job")
    return rows[0]


def _command(dispatch: Path, output_dir: Path) -> list[str]:
    return [
        sys.executable,
        str(CANDIDATE_RUNNER),
        "--job-manifest", str(dispatch),
        "--job-id", JOB_ID,
        "--output-dir", str(output_dir),
    ]


def _command_only_command(dispatch: Path, output_dir: Path) -> list[str]:
    return _command(dispatch, output_dir) + ["--command-only"]


def build_preflight(
    output: Path,
    *,
    recovery_root: Path,
    dispatch_path: Path,
    source_binding_path: Path,
    runtime_binding_path: Path,
) -> dict[str, Any]:
    manifest = _read(dispatch_path)
    source_binding = _read(source_binding_path)
    runtime_binding = _read(runtime_binding_path)
    job = _job(manifest)
    output_dir = Path(str(job.get("output_dir") or "")).resolve()
    manifest_machine = dict(manifest.get("machine_contract") or {})
    manifest_registry = dict(manifest.get("experiment_registry") or {})
    checks: dict[str, bool] = {}
    checks["dispatch_schema"] = manifest.get("schema") == "md_qd_swarm_t32_c3_rivermark_city_recovery_dispatch_manifest_v1"
    checks["dispatch_payload_hash"] = str(manifest.get("payload_sha256") or "") == _payload_sha(manifest)
    checks["current_machine_hash"] = str(manifest_machine.get("sha256") or "") == _sha(PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json")
    checks["current_registry_hash"] = str(manifest_registry.get("sha256") or "") == _sha(PLAN / "EXPERIMENT_REGISTRY.yaml")
    checks["source_binding_pass"] = source_binding.get("gate_status") == "pass_rivermark_city_recovery_current_executor_source_binding" and source_binding.get("isaac_started") is False
    checks["runtime_binding_pass"] = runtime_binding.get("gate_status") == "pass_rivermark_city_recovery_runtime_binding_preflight" and runtime_binding.get("isaac_started") is False
    budget = dict(manifest.get("budget") or {})
    execution = dict(manifest.get("execution") or {})
    checks["single_lane_g0t1_u120"] = (
        job.get("scenario_cell_id") == "G0T1"
        and int(job.get("base_seed", -1)) == 2026079601
        and int(budget.get("candidate_discovery_policy_updates", -1)) == 120
        and int(budget.get("steps_per_update", -1)) == 80
        and int(execution.get("initial_parallel_isaac_processes", -1)) == 1
    )
    checks["protected_stages_off"] = all(
        dict(manifest.get("permissions") or {}).get(name) is False
        for name in ("full_c3_collection", "c3_training", "c4", "c5", "validation64", "blind128")
    )
    checks["output_under_recovery_root"] = output_dir.is_relative_to(recovery_root.resolve())
    existing_output_names = sorted(path.name for path in output_dir.iterdir()) if output_dir.exists() else []
    checks["output_clean_before_command_smoke"] = not existing_output_names or existing_output_names == ["c3_candidate_discovery_plan.json"]
    checks["no_f_drive_paths"] = not any("F:\\" in str(value) or "f:/" in str(value).lower() for value in (manifest, runtime_binding))
    checks["candidate_runner_current"] = _sha(CANDIDATE_RUNNER) == str(dict(dict(manifest.get("runtime") or {}).get("candidate_discovery_runner") or {}).get("sha256") or "")
    checks["runner_syntax"] = compile(CANDIDATE_RUNNER.read_text(encoding="utf-8"), str(CANDIDATE_RUNNER), "exec") is not None
    gpu = _gpu_snapshot()
    checks["gpu_snapshot_available"] = bool(gpu.get("available"))
    command_only = _command_only_command(dispatch_path.resolve(), output_dir)
    command_only_result: dict[str, Any] = {"command": command_only, "returncode": None, "reused": False}
    plan_path = output_dir / "c3_candidate_discovery_plan.json"
    if existing_output_names == [plan_path.name]:
        command_only_result.update({
            "returncode": 0,
            "reused": True,
            "stdout": "reused immutable same-payload command-only plan",
            "stderr": "",
        })
    elif checks["output_clean_before_command_smoke"]:
        completed = subprocess.run(command_only, cwd=str(ROOT), capture_output=True, text=True)
        command_only_result.update({
            "returncode": completed.returncode,
            "stdout": completed.stdout[-4000:],
            "stderr": completed.stderr[-4000:],
        })
    command_plan: dict[str, Any] = _read(plan_path) if plan_path.is_file() else {}
    try:
        bundle_contract.validate_command_plan(
            plan_path,
            manifest=manifest,
            entrypoint=CANDIDATE_RUNNER,
            job_id=JOB_ID,
        )
        plan_contract_valid = True
    except (bundle_contract.BundleError, OSError, ValueError):
        plan_contract_valid = False
    checks["same_contract_command_only_smoke"] = bool(
        command_only_result.get("returncode") == 0 and plan_contract_valid
    )
    passed = all(value is True for value in checks.values())
    return {
        "schema": "md_qd_swarm_t32_rivermark_city_recovery_long_budget_preflight_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "passed": passed,
        "gate_status": "pass_rivermark_city_recovery_g0t1_long_budget_preflight" if passed else "fail_rivermark_city_recovery_g0t1_long_budget_preflight",
        "checks": checks,
        "dispatch": _binding(dispatch_path),
        "source_binding": _binding(source_binding_path),
        "runtime_binding": _binding(runtime_binding_path),
        "entrypoint": _binding(Path(__file__)),
        "candidate_discovery_runner": _binding(CANDIDATE_RUNNER),
        "job_id": JOB_ID,
        "layout_id": job.get("layout_id"),
        "seed": job.get("base_seed"),
        "scenario_cell": job.get("scenario_cell_id"),
        "forced_action_count": 0,
        "horizon_policy_updates": budget.get("candidate_discovery_policy_updates"),
        "steps_per_update": budget.get("steps_per_update"),
        "parallel_isaac_processes": execution.get("initial_parallel_isaac_processes"),
        "vram_strategy": "one headless Isaac process; inspect snapshot before launch; no concurrency expansion",
        "estimated_wall_clock_minutes": 60,
        "estimate_basis": "conservative initial one-lane city discovery allowance; no scale-up before measured completion",
        "output_dir": str(output_dir),
        "exact_command": _command(dispatch_path.resolve(), output_dir),
        "command_only_smoke": {
            "path": str(plan_path),
            "sha256": _sha(plan_path) if plan_path.is_file() else None,
            "result": command_only_result,
        },
        "gpu_snapshot": gpu,
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "Dispatch integrity only; this does not start Isaac or establish C3/RL/QD performance.",
    }


def launch(
    preflight_path: Path,
    *,
    recovery_bundle: bundle_contract.RecoveryBundle,
    dispatch_path: Path,
    launch_record: Path,
) -> int:
    preflight = _read(preflight_path.resolve())
    if preflight.get("gate_status") != "pass_rivermark_city_recovery_g0t1_long_budget_preflight":
        raise ValueError("refusing launch: recovery preflight did not pass")
    if str(dict(preflight.get("dispatch") or {}).get("sha256") or "") != _sha(dispatch_path):
        raise ValueError("refusing launch: dispatch changed after preflight")
    if str(dict(preflight.get("candidate_discovery_runner") or {}).get("sha256") or "") != _sha(CANDIDATE_RUNNER):
        raise ValueError("refusing launch: candidate discovery source changed after preflight")
    output_dir = Path(str(preflight.get("output_dir") or "")).resolve()
    bundle_contract.validate_reviewed_bundle(recovery_bundle, entrypoint=CANDIDATE_RUNNER)
    command = [str(value) for value in list(preflight.get("exact_command") or [])]
    if command != _command(dispatch_path.resolve(), output_dir):
        raise ValueError("refusing launch: exact command mismatch")
    command_plan = output_dir / "c3_candidate_discovery_plan.json"
    if not command_plan.is_file():
        raise ValueError("refusing launch: required command-only plan is missing")
    _atomic_json(launch_record, {
        "schema": "md_qd_swarm_t32_rivermark_city_recovery_discovery_launch_record_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "preflight": _binding(preflight_path.resolve()),
        "command": command,
        "job_id": JOB_ID,
        "output_dir": str(output_dir),
        "status": "launching_single_lane_g0t1_discovery",
        "claim_boundary": "Launch record only. Result classification comes from the immutable discovery artifact.",
    }, overwrite=False)
    completed = subprocess.run(command, cwd=str(ROOT))
    return int(completed.returncode)


def classify_v3_prelaunch_failure(output: Path) -> dict[str, Any]:
    launch = _read(V3_LAUNCH_RECORD)
    stderr = V3_STDERR.read_text(encoding="utf-8", errors="replace") if V3_STDERR.is_file() else ""
    required = "actual discovery requires the immutable command-only plan"
    if required not in stderr:
        raise ValueError("V3 stderr does not establish the expected parameter-bridge failure")
    return {
        "schema": "md_qd_swarm_t32_rivermark_city_recovery_prelaunch_failure_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "classification": "execution_failure",
        "subclassification": "parameter_bridge_missing_immutable_command_only_plan",
        "isaac_started": False,
        "long_rollout_started": False,
        "simulation_app_instantiated": False,
        "e8g_started": False,
        "scientific_result": False,
        "canonical_l0_affected": False,
        "v3_launch_record": _binding(V3_LAUNCH_RECORD),
        "v3_stderr": _binding(V3_STDERR),
        "required_runner_error": required,
        "next_action": "new isolated V4 dispatch with command-only plan generated before preflight/launch",
        "claim_boundary": "This is a prelaunch execution failure only. It is not a target, scene, CandidateSet, return, RL, or QD result.",
    }


def classify_v4_preflight_schema_failure(output: Path) -> dict[str, Any]:
    preflight = _read(V4_PREFLIGHT)
    value = dict(preflight.get("checks") or {}).get("same_contract_command_only_smoke")
    if not isinstance(value, list) or not value:
        raise ValueError("V4 preflight does not contain the expected nonboolean check defect")
    return {
        "schema": "md_qd_swarm_t32_rivermark_city_recovery_preflight_schema_failure_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "classification": "execution_failure",
        "subclassification": "preflight_nonboolean_gate_check_serialization",
        "isaac_started": False,
        "long_rollout_started": False,
        "scientific_result": False,
        "v4_preflight": _binding(V4_PREFLIGHT),
        "defective_field": "checks.same_contract_command_only_smoke",
        "observed_type": type(value).__name__,
        "next_action": "V5 reruns the same command-only bridge with strict boolean check serialization before live launch.",
        "claim_boundary": "Preflight implementation failure only; no simulator, target, CandidateSet, return, RL, or QD claim.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    preflight_parser = sub.add_parser("preflight")
    preflight_parser.add_argument("--recovery-root", type=Path, required=True)
    preflight_parser.add_argument("--dispatch", type=Path)
    preflight_parser.add_argument("--source-binding", type=Path)
    preflight_parser.add_argument("--runtime-binding", type=Path)
    preflight_parser.add_argument("--output", type=Path)
    launch_parser = sub.add_parser("launch")
    launch_parser.add_argument("--recovery-root", type=Path, required=True)
    launch_parser.add_argument("--dispatch", type=Path)
    launch_parser.add_argument("--launch-record", type=Path)
    launch_parser.add_argument("--preflight", type=Path)
    classify_parser = sub.add_parser("classify-v3-prelaunch-failure")
    classify_parser.add_argument("--output", type=Path, default=V3_FAILURE_CLASSIFICATION)
    classify_v4_parser = sub.add_parser("classify-v4-preflight-schema-failure")
    classify_v4_parser.add_argument("--output", type=Path, default=V4_SCHEMA_FAILURE)
    args = parser.parse_args()
    if args.command == "preflight":
        bundle = bundle_contract.RecoveryBundle.create(args.recovery_root)
        recovery_root = bundle.root
        dispatch_path = (args.dispatch or bundle.dispatch).resolve()
        source_binding_path = (args.source_binding or bundle.source_binding).resolve()
        runtime_binding_path = (args.runtime_binding or bundle.runtime_binding).resolve()
        output = (args.output or bundle.preflight).resolve()
        report = build_preflight(
            output,
            recovery_root=recovery_root,
            dispatch_path=dispatch_path,
            source_binding_path=source_binding_path,
            runtime_binding_path=runtime_binding_path,
        )
        _atomic_json(output, report, overwrite=False)
        print(json.dumps({"output": str(output), "gate_status": report["gate_status"], "checks": report["checks"]}, indent=2))
        return 0 if report["passed"] else 1
    if args.command == "classify-v3-prelaunch-failure":
        report = classify_v3_prelaunch_failure(args.output.resolve())
        _atomic_json(args.output.resolve(), report, overwrite=False)
        print(json.dumps({"output": str(args.output.resolve()), "classification": report["classification"]}, indent=2))
        return 0
    if args.command == "classify-v4-preflight-schema-failure":
        report = classify_v4_preflight_schema_failure(args.output.resolve())
        _atomic_json(args.output.resolve(), report, overwrite=False)
        print(json.dumps({"output": str(args.output.resolve()), "classification": report["classification"]}, indent=2))
        return 0
    bundle = bundle_contract.RecoveryBundle.create(args.recovery_root)
    dispatch_path = (args.dispatch or bundle.dispatch).resolve()
    launch_record = (args.launch_record or bundle.launch_record).resolve()
    preflight = (args.preflight or bundle.preflight).resolve()
    return launch(
        preflight,
        recovery_bundle=bundle,
        dispatch_path=dispatch_path,
        launch_record=launch_record,
    )


if __name__ == "__main__":
    raise SystemExit(main())
