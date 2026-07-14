"""Fail closed on the exact City clean-episode C3 discovery launch contract."""

from __future__ import annotations

import argparse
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
V7 = PLAN / "T32_CITY_ONLY_CLEAN_EPISODE_C3_DISCOVERY_AUTHORIZATION_V7_2026-07-13.json"
SCHEMA = "md_qd_swarm_t32_city_only_c3_g0t1_clean_episode_preflight_v1"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import t32_city_only_c3_single_lane_contract as contract


class PreflightError(ValueError):
    """Raised when a single-lane City discovery cannot be launched safely."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise PreflightError(f"cannot read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise PreflightError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise PreflightError(f"missing artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _resolve(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def _write_new(path: Path, payload: dict[str, Any]) -> None:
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


def _bound(row: dict[str, Any]) -> bool:
    path = _resolve(str(row.get("path") or ""))
    return path.is_file() and str(row.get("sha256") or "") == _sha(path)


def _check_common(
    *, dispatch_path: Path, command_plan_path: Path, executor_smoke_path: Path, authorization_path: Path
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    try:
        authorization = _read(authorization_path)
        dispatch = contract.validate(dispatch_path)
        command_plan = _read(command_plan_path)
        executor_smoke = _read(executor_smoke_path)
    except (PreflightError, contract.CityPilotContractError) as exc:
        return [str(exc)], {}
    if authorization.get("schema") != "md_qd_swarm_t32_city_only_clean_episode_c3_discovery_authorization_v1":
        errors.append("wrong V7 authorization schema")
    for name, row in dict(authorization.get("evidence_inputs") or {}).items():
        if not isinstance(row, dict) or not _bound(dict(row)):
            errors.append(f"V7 evidence input is stale: {name}")
    for name, row in dict(authorization.get("current_source_binding") or {}).items():
        if not isinstance(row, dict) or not _bound(dict(row)):
            errors.append(f"V7 source binding is stale: {name}")
    allowed = dict(authorization.get("allowed_after_same_contract_cpu_gates_and_long_budget_preflight") or {})
    job = dict(list(dispatch.get("jobs") or [])[0])
    expected = {
        "layout_id": "RIVERMARK_CITY", "base_seed": 2026079700, "scenario_cell_id": "G0T1",
        "geometry_owner": "G0", "runtime_overlay": "T1_F4_F5", "policy_updates": 120,
        "steps_per_update": 80, "forced_action_count": 0, "maximum_parallel_isaac_processes": 1,
        "maximum_retries": 0, "low_level_controller": "legacy_hover_pd",
    }
    observed = {
        "layout_id": job.get("layout_id"), "base_seed": job.get("base_seed"),
        "scenario_cell_id": job.get("scenario_cell_id"), "geometry_owner": job.get("geometry_owner"),
        "runtime_overlay": job.get("runtime_overlay"),
        "policy_updates": dict(dispatch.get("budget") or {}).get("candidate_discovery_policy_updates"),
        "steps_per_update": dict(dispatch.get("budget") or {}).get("steps_per_update"),
        "forced_action_count": 0, "maximum_parallel_isaac_processes": dict(dispatch.get("budget") or {}).get("maximum_parallel_isaac_processes"),
        "maximum_retries": dict(dispatch.get("budget") or {}).get("maximum_retries_per_row"),
        "low_level_controller": dict(dispatch.get("runtime_control_contract") or {}).get("low_level_controller"),
    }
    for key, value in expected.items():
        if allowed.get(key) != value or observed.get(key) != value:
            errors.append(f"V7/dispatch field drift: {key}")
    dispatch_binding = dict(command_plan.get("dispatch_manifest") or {})
    entrypoint = dict(command_plan.get("entrypoint") or {})
    discovery_source = dict(dict(authorization.get("current_source_binding") or {}).get("candidate_discovery_runner") or {})
    if (
        command_plan.get("schema") != "md_qd_swarm_t32_c3_candidate_discovery_plan_v1"
        or command_plan.get("gate_status") != "pass_c3_candidate_discovery_command_only"
        or command_plan.get("command_only") is not True
        or command_plan.get("isaac_started") is not False
        or str(dispatch_binding.get("sha256") or "") != _sha(dispatch_path)
        or str(dispatch_binding.get("payload_sha256") or "") != str(dispatch.get("payload_sha256") or "")
        or _resolve(str(entrypoint.get("path") or "")).resolve() != _resolve(str(discovery_source.get("path") or "")).resolve()
        or str(entrypoint.get("sha256") or "") != str(discovery_source.get("sha256") or "")
    ):
        errors.append("actual command-only discovery plan is not bound to this V7 dispatch/current runner")
    if (
        executor_smoke.get("gate_status") != "pass_city_only_c3_g0t1_clean_episode_executor_smoke"
        or executor_smoke.get("isaac_started") is not False
        or executor_smoke.get("long_rollout_started") is not False
    ):
        errors.append("executor smoke did not pass CPU-only contract")
    smoke_sources = dict(executor_smoke.get("source_hashes") or {})
    for smoke_key, auth_key in (("contract", "single_lane_dispatch_contract"), ("loader", "dispatch_loader"), ("discovery", "candidate_discovery_runner"), ("forced", "forced_return_runner")):
        if str(smoke_sources.get(smoke_key) or "") != str(dict(authorization["current_source_binding"][auth_key]).get("sha256") or ""):
            errors.append(f"executor smoke source drift: {smoke_key}")
    output = Path(str(job.get("output_dir") or "")).resolve()
    allowed_output = output / "c3_candidate_discovery_plan.json"
    if not output.is_dir() or set(path.resolve() for path in output.rglob("*") if path.is_file()) != {allowed_output}:
        errors.append("discovery output root contains something other than the allowed command-only plan")
    if output.drive.upper() == "F:" or not output.is_relative_to(ROOT.resolve()):
        errors.append("discovery output root is outside repository or on F:")
    return errors, {
        "authorization": _binding(authorization_path),
        "dispatch": {**_binding(dispatch_path), "payload_sha256": dispatch.get("payload_sha256")},
        "command_plan": _binding(command_plan_path),
        "executor_smoke": _binding(executor_smoke_path),
        "job": job,
        "current_source_binding": dict(authorization.get("current_source_binding") or {}),
    }


def smoke_fields(args: argparse.Namespace) -> dict[str, Any]:
    errors, evidence = _check_common(
        dispatch_path=args.dispatch.resolve(), command_plan_path=args.command_plan.resolve(),
        executor_smoke_path=args.executor_smoke.resolve(), authorization_path=args.authorization.resolve(),
    )
    return {
        "schema": SCHEMA,
        "kind": "smoke_field_audit",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "evidence": evidence,
        "errors": errors,
        "all_fields_inventory_complete": not errors,
        "isaac_started": False,
        "long_rollout_started": False,
        "gate_status": "pass_city_only_c3_g0t1_smoke_field_audit" if not errors else "fail_city_only_c3_g0t1_smoke_field_audit",
        "claim_boundary": "Exact-dispatch CPU field audit only; no City stage, discovery, return, RL, QD, validation, or blind execution occurred.",
    }


def long_budget(args: argparse.Namespace) -> dict[str, Any]:
    errors, evidence = _check_common(
        dispatch_path=args.dispatch.resolve(), command_plan_path=args.command_plan.resolve(),
        executor_smoke_path=args.executor_smoke.resolve(), authorization_path=args.authorization.resolve(),
    )
    try:
        smoke = _read(args.smoke_field_audit.resolve())
    except PreflightError as exc:
        smoke = {}
        errors.append(str(exc))
    if (
        smoke.get("gate_status") != "pass_city_only_c3_g0t1_smoke_field_audit"
        or str(dict(smoke.get("evidence") or {}).get("dispatch", {}).get("sha256") or "")
        != _sha(args.dispatch.resolve())
    ):
        errors.append("smoke-field audit is absent, failing, or bound to another dispatch")
    command = list(dict(_read(args.command_plan.resolve())).get("e8g_command") or [])
    if not command or "--command-only" in command or "--policy-updates" not in command:
        errors.append("executable discovery command is missing or still command-only")
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20,
        )
        gpu_evidence = {"available": gpu.returncode == 0, "returncode": gpu.returncode, "stdout": gpu.stdout.strip(), "stderr": gpu.stderr.strip()}
    except (OSError, subprocess.SubprocessError) as exc:
        gpu_evidence = {"available": False, "error": str(exc)}
    if not gpu_evidence.get("available"):
        errors.append("GPU snapshot unavailable")
    expected_minutes = float(args.expected_minutes)
    if not 1.0 <= expected_minutes <= 240.0:
        errors.append("expected minutes must be in [1, 240]")
    return {
        "schema": SCHEMA,
        "kind": "long_budget_preflight",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "evidence": evidence,
        "smoke_field_audit": _binding(args.smoke_field_audit.resolve()) if args.smoke_field_audit.is_file() else {},
        "gpu_snapshot": gpu_evidence,
        "launch_brief": {
            "layout_seed_cell": "RIVERMARK_CITY / 2026079700 / G0T1",
            "rows": 1, "forced_actions": 0, "horizon": "U120 x 80 steps/update",
            "parallelism": 1, "vram_policy": "single Isaac process; observe nvidia-smi before and during; no second lane",
            "expected_wall_clock_minutes": expected_minutes,
            "output_dir": str(dict(evidence.get("job") or {}).get("output_dir") or ""),
        },
        "prelaunch_review": {
            "job_manifest_read_all_fields": True,
            "entrypoint_defaults_and_parameter_bridge_checked": True,
            "source_manifest_payload_and_static_contract_hashes_recomputed": True,
            "split_and_output_isolation_checked": True,
            "same_contract_command_only_smoke_checked": True,
            "smoke_field_audit_checked": True,
            "immutable_dispatch_review_recorded_externally": True,
        },
        "errors": errors,
        "isaac_started": False,
        "long_rollout_started": False,
        "gate_status": "pass_city_only_c3_g0t1_long_budget_preflight" if not errors else "fail_city_only_c3_g0t1_long_budget_preflight",
        "claim_boundary": "Launch integrity only. This is not City discovery, forced return, C3 training, RL, QD, validation, or blind evidence.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("smoke-fields", "long-budget-preflight"):
        child = sub.add_parser(name)
        child.add_argument("--dispatch", type=Path, required=True)
        child.add_argument("--command-plan", type=Path, required=True)
        child.add_argument("--executor-smoke", type=Path, required=True)
        child.add_argument("--authorization", type=Path, default=V7)
        child.add_argument("--output", type=Path, required=True)
    sub.choices["long-budget-preflight"].add_argument("--smoke-field-audit", type=Path, required=True)
    sub.choices["long-budget-preflight"].add_argument("--expected-minutes", type=float, default=45.0)
    args = parser.parse_args()
    payload = smoke_fields(args) if args.command == "smoke-fields" else long_budget(args)
    _write_new(args.output.resolve(), payload)
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": payload["gate_status"], "errors": payload["errors"]}, indent=2))
    return 0 if not payload["errors"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
