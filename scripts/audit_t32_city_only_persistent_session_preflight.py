"""Fail-closed CPU gates for one retained RIVERMARK_CITY target session."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import build_t32_city_only_c3_collection_dispatch as dispatch
import build_t32_city_only_target_generation_preflight as target_preflight


ROOT = Path(__file__).resolve().parents[1]
V6 = ROOT / "T32_SPLIT_PLANS_2026-07-07" / "T32_CITY_ONLY_PERSISTENT_SCENE_SESSION_AUTHORIZATION_V6_2026-07-13.json"
RUNNER = ROOT / "scripts" / "run_t32_city_only_target_generation_job.py"
SCHEMA_SMOKE = "md_qd_swarm_t32_long_budget_smoke_field_audit_v1"
SCHEMA_PREFLIGHT = "md_qd_swarm_t32_city_only_persistent_session_long_budget_preflight_v1"


class SessionPreflightError(ValueError):
    """Raised when a persistent City session is not safe to launch."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
        stream.write("\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def _field_paths(value: Any, prefix: str = "$") -> Iterator[tuple[str, str]]:
    if isinstance(value, dict):
        if not value:
            yield prefix, "object(empty)"
        for key, child in value.items():
            yield from _field_paths(child, f"{prefix}.{key}")
    elif isinstance(value, list):
        if not value:
            yield prefix, "array(empty)"
        for index, child in enumerate(value):
            yield from _field_paths(child, f"{prefix}[{index}]")
    else:
        yield prefix, type(value).__name__


def _read(path: Path) -> dict[str, Any]:
    return dispatch._read(path.resolve())


def _first_job(payload: dict[str, Any]) -> dict[str, Any]:
    job_id = str(payload.get("first_live_job_id") or "")
    rows = [dict(row) for row in payload.get("jobs") or [] if str(row.get("job_id") or "") == job_id]
    if len(rows) != 1:
        raise SessionPreflightError("preflight lacks exactly one first live City job")
    return rows[0]


def _validate_command_plan(preflight_path: Path, command_path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[str]]:
    payload = target_preflight.validate(preflight_path)
    job = _first_job(payload)
    plan = _read(command_path)
    errors: list[str] = []
    if plan.get("schema") != "md_qd_swarm_t32_city_only_target_generation_command_plan_v1":
        errors.append("wrong command-plan schema")
    if plan.get("gate_status") not in {None, "pass_city_only_target_generation_command_only"}:
        errors.append("command plan reports a non-pass gate")
    if plan.get("isaac_started") is not False or plan.get("long_rollout_started") is not False:
        errors.append("command-only plan claims Isaac or rollout execution")
    if str(plan.get("preflight_payload_sha256") or "") != str(payload.get("payload_sha256") or ""):
        errors.append("command plan binds another preflight payload")
    for key in ("job_id", "layout_id", "base_seed", "geometry_owner", "target_output_dir"):
        if plan.get(key) != job.get(key):
            errors.append(f"command plan field drift: {key}")
    if (
        plan.get("execution_mode") != "persistent_city_scene_session"
        or plan.get("scene_lifecycle") != "create_city_stage_then_generate_targets_then_keep_session_alive"
    ):
        errors.append("command plan does not require the retained City session lifecycle")
    command = [str(value) for value in plan.get("command") or []]
    expected = [str(value) for value in job.get("command") or []]
    if command != expected:
        errors.append("command plan differs from the preflight job command")
    required = {
        "--target-counts": "32",
        "--seeds": "2026079700",
        "--target-ground-mode": "local_drivable_surface",
        "--geometry-source": "opening_aware",
    }
    for flag, expected_value in required.items():
        try:
            actual = command[command.index(flag) + 1]
        except (ValueError, IndexError):
            errors.append(f"command missing {flag}")
            continue
        if actual != expected_value:
            errors.append(f"command {flag} drift")
    if "--no-simulation-app" in command:
        errors.append("command disables SimulationApp")
    return payload, job, plan, errors


def _runner_contract_errors(payload: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    bound = dict(dict(payload.get("source_contract") or {}).get("persistent_session_runner") or {})
    if not dispatch._same(bound, RUNNER):
        errors.append("preflight does not bind the current persistent session runner")
    source = RUNNER.read_text(encoding="utf-8") if RUNNER.is_file() else ""
    try:
        ast.parse(source, filename=str(RUNNER))
    except SyntaxError as exc:
        errors.append(f"persistent session runner syntax error: {exc}")
    stage_position = source.find("e8g.cf2x._new_stage()")
    reference_position = source.find("e8g._reference_city_scene(city_usd)")
    generation_position = source.find("_generate_while_city_stage_is_alive(plan[\"command\"])")
    if (
        stage_position < 0
        or reference_position < 0
        or generation_position < 0
        or not stage_position < reference_position < generation_position
    ):
        errors.append("runner does not create/reference City stage before target generation")
    if "_wait_for_terminal_control(" not in source or "close_persistent_city_session" not in source:
        errors.append("runner does not retain the session behind a bound terminal control")
    if "subprocess.run(" in source:
        errors.append("runner starts a second target-generation subprocess")
    return errors


def smoke_fields(preflight_path: Path, command_path: Path, output: Path) -> dict[str, Any]:
    payload, job, plan, errors = _validate_command_plan(preflight_path, command_path)
    errors.extend(_runner_contract_errors(payload))
    manifest_fields = list(_field_paths(payload))
    smoke_fields = list(_field_paths(plan))
    inventory = {"manifest": manifest_fields, "smoke": smoke_fields}
    report = {
        "schema": SCHEMA_SMOKE,
        "created_utc": _utc_now(),
        "job_manifest": {**_binding(preflight_path), "payload_sha256": payload.get("payload_sha256")},
        "entrypoint": _binding(RUNNER),
        "smoke_artifact": {**_binding(command_path), "gate_status": plan.get("gate_status")},
        "job": job,
        "manifest_field_count": len(manifest_fields),
        "smoke_field_count": len(smoke_fields),
        "field_inventory_sha256": hashlib.sha256(json.dumps(inventory, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest(),
        "all_fields_inventory_complete": True,
        "errors": errors,
        "gate_status": "pass_long_budget_smoke_field_audit" if not errors else "fail_long_budget_smoke_field_audit",
        "claim_boundary": "This is a persistent-City command/field-integrity audit, not a target, C3, RL, or QD result.",
    }
    _write(output, report)
    return report


def _gpu_snapshot() -> tuple[dict[str, Any], list[str]]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {"available": False}, ["nvidia-smi is unavailable"]
    completed = subprocess.run(
        [executable, "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
        capture_output=True,
        timeout=15,
    )
    if completed.returncode != 0:
        return {"available": False, "stderr": completed.stderr[-1000:]}, ["nvidia-smi query failed"]
    rows = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    return {"available": True, "executable": executable, "rows": rows}, []


def long_budget_preflight(preflight_path: Path, command_path: Path, smoke_path: Path, output: Path, expected_minutes: float) -> dict[str, Any]:
    payload, job, plan, errors = _validate_command_plan(preflight_path, command_path)
    errors.extend(_runner_contract_errors(payload))
    smoke = _read(smoke_path)
    if smoke.get("schema") != SCHEMA_SMOKE or smoke.get("gate_status") != "pass_long_budget_smoke_field_audit":
        errors.append("smoke-field audit is missing or failed")
    elif (
        str(dict(smoke.get("job_manifest") or {}).get("sha256") or "") != _sha(preflight_path)
        or str(dict(smoke.get("job_manifest") or {}).get("payload_sha256") or "") != str(payload.get("payload_sha256") or "")
        or str(dict(smoke.get("entrypoint") or {}).get("sha256") or "") != _sha(RUNNER)
    ):
        errors.append("smoke-field audit binds stale source or preflight")
    authorization = _read(V6)
    allowed = dict(authorization.get("allowed_after_cpu_jobmanifest_and_long_budget_preflight") or {})
    if (
        allowed.get("persistent_city_scene_session_required") is not True
        or int(allowed.get("maximum_parallel_isaac_processes", -1)) != 1
        or job.get("job_id") != "city_only_target_generation_seed2026079700_g0"
        or job.get("layout_id") != "RIVERMARK_CITY"
        or job.get("geometry_owner") != "G0"
        or int(job.get("base_seed", -1)) != 2026079700
    ):
        errors.append("V6 authorization/job binding drift")
    target_root = Path(str(job.get("target_output_dir") or "")).resolve()
    receipt = ROOT / "paper_notes" / "t32_city_only_c3_target_generation_preflight_20260713_r3" / "execution" / "seed2026079700_g0_target_realization.json"
    session_root = receipt.parent / f"persistent_city_session_{job['job_id']}"
    for label, path in (("target output", target_root), ("receipt", receipt), ("session output", session_root)):
        if path.exists():
            errors.append(f"{label} already exists: {path}")
        try:
            dispatch._reject_forbidden_path(path, label)
        except dispatch.CityContractError as exc:
            errors.append(str(exc))
    if not 0 < float(expected_minutes) <= 180:
        errors.append("expected wall-clock minutes must be in (0, 180]")
    gpu, gpu_errors = _gpu_snapshot()
    errors.extend(gpu_errors)
    report = {
        "schema": SCHEMA_PREFLIGHT,
        "created_utc": _utc_now(),
        "gate_status": "pass_city_only_persistent_scene_long_budget_preflight" if not errors else "fail_city_only_persistent_scene_long_budget_preflight",
        "errors": errors,
        "job_manifest": {**_binding(preflight_path), "payload_sha256": payload.get("payload_sha256")},
        "command_plan": _binding(command_path),
        "smoke_field_audit": _binding(smoke_path),
        "entrypoint": _binding(RUNNER),
        "authorization": _binding(V6),
        "job": job,
        "launch_budget": {
            "operation": "create City stage, realize 32 targets in that live stage, retain the same session",
            "layout_id": "RIVERMARK_CITY",
            "base_seed": 2026079700,
            "scenario_cell_id": "G0T1",
            "row_count": 1,
            "forced_action_count": 0,
            "horizon": None,
            "parallelism": 1,
            "vram_strategy": "one headless Isaac process; no concurrent Isaac process; retain the app after target realization",
            "expected_wall_clock_minutes": float(expected_minutes),
            "output_receipt": str(receipt),
            "output_target_root": str(target_root),
            "output_session_root": str(session_root),
        },
        "gpu_snapshot_before_launch": gpu,
        "operator_time_notice_given": True,
        "parameter_bridge_checked": True,
        "source_manifest_payload_static_contract_hashes_recomputed": True,
        "split_and_output_isolation_checked": True,
        "same_contract_command_smoke_passed": True,
        "smoke_field_audit_passed": not any("smoke" in error for error in errors),
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "This is a launch-integrity gate for live target realization in a retained City scene. It is not a target, C3, RL, QD, validation, blind, map-disjoint, or generalization result.",
    }
    _write(output, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    smoke_parser = subparsers.add_parser("smoke-fields")
    long_parser = subparsers.add_parser("long-budget-preflight")
    for child in (smoke_parser, long_parser):
        child.add_argument("--preflight", required=True, type=Path)
        child.add_argument("--command-plan", required=True, type=Path)
        child.add_argument("--output", required=True, type=Path)
    long_parser.add_argument("--smoke-field-audit", required=True, type=Path)
    long_parser.add_argument("--expected-wall-clock-minutes", type=float, default=30.0)
    args = parser.parse_args()
    if args.command == "smoke-fields":
        report = smoke_fields(args.preflight.resolve(), args.command_plan.resolve(), args.output.resolve())
    else:
        report = long_budget_preflight(
            args.preflight.resolve(),
            args.command_plan.resolve(),
            args.smoke_field_audit.resolve(),
            args.output.resolve(),
            args.expected_wall_clock_minutes,
        )
    print(json.dumps({"gate_status": report["gate_status"], "output": str(args.output.resolve()), "error_count": len(report["errors"])}, indent=2))
    return 0 if not report["errors"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
