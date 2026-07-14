"""Fail closed for the one City-only default forced-return replay after V7 discovery."""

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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_t32_c3_candidate_discovery as discovery
import run_t32_c3_forced_return_label as forced
import t32_city_only_c3_single_lane_contract as contract


SMOKE_SCHEMA = "md_qd_swarm_t32_city_only_c3_g0t1_forced_smoke_field_audit_v1"
PREFLIGHT_SCHEMA = "md_qd_swarm_t32_city_only_c3_g0t1_default_forced_long_budget_preflight_v1"
AUTH_SCHEMA = "md_qd_swarm_t32_city_only_clean_episode_c3_default_forced_authorization_v1"


class CityForcedPreflightError(ValueError):
    """Raised when the City default forced replay crosses a contract boundary."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise CityForcedPreflightError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise CityForcedPreflightError(f"missing artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _bound(row: dict[str, Any]) -> bool:
    path = Path(str(row.get("path") or ""))
    path = path if path.is_absolute() else ROOT / path
    path = path.resolve()
    return path.is_file() and str(row.get("sha256") or "") == _sha(path)


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise CityForcedPreflightError(f"refusing to overwrite immutable preflight artifact: {path}")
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
    matches = [index for index, value in enumerate(command[:-1]) if str(value) == flag]
    return str(command[matches[0] + 1]) if len(matches) == 1 else None


def _gpu_snapshot() -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {"available": False, "reason": "nvidia-smi unavailable"}
    result = subprocess.run(
        [executable, "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    return {
        "available": result.returncode == 0,
        "returncode": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
    }


def _flatten(value: Any, prefix: str = "") -> list[str]:
    if isinstance(value, dict):
        output: list[str] = []
        for key in sorted(value):
            output.extend(_flatten(value[key], f"{prefix}.{key}" if prefix else str(key)))
        return output
    if isinstance(value, list):
        return [f"{prefix}[]"] if not value else sum((_flatten(item, f"{prefix}[]") for item in value), [])
    return [prefix]


def _validate_common(
    *, authorization_path: Path, dispatch_path: Path, discovery_path: Path, discovery_audit_path: Path, forced_plan_path: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], list[str]]:
    errors: list[str] = []
    authorization = _read(authorization_path)
    dispatch = contract.validate(dispatch_path)
    result = _read(discovery_path)
    discovery.validate_discovery_result(result)
    discovery_audit = _read(discovery_audit_path)
    plan = _read(forced_plan_path)
    if authorization.get("schema") != AUTH_SCHEMA:
        errors.append("wrong default-forced authorization schema")
    evidence = dict(authorization.get("evidence_inputs") or {})
    for name, row in evidence.items():
        if not isinstance(row, dict) or not _bound(dict(row)):
            errors.append(f"authorization evidence is stale: {name}")
    sources = dict(authorization.get("current_source_binding") or {})
    for name, row in sources.items():
        if not isinstance(row, dict) or not _bound(dict(row)):
            errors.append(f"authorization source is stale: {name}")
    if str(evidence.get("dispatch", {}).get("sha256") or "") != _sha(dispatch_path):
        errors.append("authorization dispatch binding differs")
    if str(evidence.get("discovery_result", {}).get("sha256") or "") != _sha(discovery_path):
        errors.append("authorization discovery-result binding differs")
    if str(evidence.get("discovery_lineage_audit", {}).get("sha256") or "") != _sha(discovery_audit_path):
        errors.append("authorization discovery-audit binding differs")
    if discovery_audit.get("gate_status") != "pass_city_only_c3_g0t1_strict_discovery_lineage_and_runtime_opportunity":
        errors.append("strict discovery lineage/runtime-opportunity audit did not pass")
    if str(dict(discovery_audit.get("discovery_result") or {}).get("sha256") or "") != _sha(discovery_path):
        errors.append("discovery audit binds another discovery result")
    if str(dict(result.get("dispatch_manifest") or {}).get("sha256") or "") != _sha(dispatch_path):
        errors.append("discovery result binds another dispatch")
    selected = [dict(row) for row in list(result.get("selected_actions") or [])]
    command = list(plan.get("e8g_command") or [])
    expected_output = discovery_path.parent / "forced_returns" / "action_00"
    plan_ok = (
        plan.get("schema") == "md_qd_swarm_t32_c3_forced_return_plan_v1"
        and plan.get("command_only") is True
        and plan.get("isaac_started") is False
        and plan.get("gate_status") == "pass_c3_forced_return_command_only"
        and int(plan.get("action_index", -1)) == 0
        and str(plan.get("action_id") or "") == str(dict(selected[0].get("action") or {}).get("action_id") or "")
        and str(selected[0].get("role") or "") == "heuristic_default"
        and str(plan.get("candidate_set_hash") or "") == str(dict(result.get("decision") or {}).get("candidate_set_hash") or "")
        and str(plan.get("public_state_hash") or "") == str(dict(result.get("decision") or {}).get("public_state_hash") or "")
        and str(plan.get("decision_context") or "") == str(dict(result.get("decision") or {}).get("context") or "")
        and int(plan.get("decision_update_index", -1)) == int(dict(result.get("decision") or {}).get("update_index", -2))
        and forced_plan_path.parent.resolve() == expected_output.resolve()
        and str(dict(plan.get("entrypoint") or {}).get("sha256") or "") == _sha(Path(forced.__file__).resolve())
        and str(dict(plan.get("discovery_result") or {}).get("sha256") or "") == _sha(discovery_path)
        and str(dict(plan.get("dispatch_manifest") or {}).get("sha256") or "") == _sha(dispatch_path)
    )
    if not plan_ok:
        errors.append("default forced command-only plan is not bound to V7 discovery")
    action_id = str(dict(selected[0].get("action") or {}).get("action_id") or "") if selected else ""
    command_ok = (
        _arg(command, "--t32-candidate-action-selector") == "forced"
        and _arg(command, "--t32-candidate-action-runtime-selector") == "forced"
        and _arg(command, "--t32-candidate-action-post-confirm-selector") == "forced"
        and _arg(command, "--t32-forced-candidate-action-id") == action_id
        and _arg(command, "--t32-forced-candidate-set-hash") == str(dict(result.get("decision") or {}).get("candidate_set_hash") or "")
        and _arg(command, "--t32-forced-decision-update-index") == str(dict(result.get("decision") or {}).get("update_index") or "")
        and _arg(command, "--policy-updates") == "120"
        and _arg(command, "--steps-per-update") == "80"
    )
    if not command_ok:
        errors.append("default forced command is missing an exact forced/U120 bridge")
    entries = sorted(item.name for item in expected_output.iterdir()) if expected_output.is_dir() else []
    if entries != ["c3_forced_return_plan.json"]:
        errors.append("default forced action shard is not clean and isolated")
    if Path(str(dispatch["jobs"][0]["output_dir"])).resolve() != discovery_path.parent.resolve():
        errors.append("City dispatch output root differs from discovery root")
    if any(str(path).upper().startswith("F:\\") for path in (authorization_path, dispatch_path, discovery_path, discovery_audit_path, forced_plan_path, expected_output)):
        errors.append("F: must not be used for City execution or output")
    return authorization, dispatch, result, discovery_audit, plan, errors


def _smoke_payload(args: argparse.Namespace) -> dict[str, Any]:
    authorization, dispatch, result, discovery_audit, plan, errors = _validate_common(
        authorization_path=args.authorization.resolve(), dispatch_path=args.job_manifest.resolve(),
        discovery_path=args.discovery_result.resolve(), discovery_audit_path=args.discovery_audit.resolve(),
        forced_plan_path=args.forced_plan.resolve(),
    )
    return {
        "schema": SMOKE_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": _binding(args.authorization.resolve()),
        "job_manifest": {**_binding(args.job_manifest.resolve()), "payload_sha256": dispatch.get("payload_sha256")},
        "discovery_result": _binding(args.discovery_result.resolve()),
        "discovery_lineage_audit": _binding(args.discovery_audit.resolve()),
        "smoke_artifact": _binding(args.forced_plan.resolve()),
        "entrypoint": _binding(Path(forced.__file__).resolve()),
        "manifest_field_count": len(_flatten(dispatch)),
        "smoke_field_count": len(_flatten(plan)),
        "all_fields_inventory_complete": not errors,
        "errors": errors,
        "gate_status": "pass_city_only_c3_g0t1_default_forced_smoke_field_audit" if not errors else "fail_city_only_c3_g0t1_default_forced_smoke_field_audit",
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "CPU-only default forced-return command audit. It is not a return label, C3 training, RL, QD, map-disjoint, validation, or blind evidence.",
    }


def _long_payload(args: argparse.Namespace) -> dict[str, Any]:
    authorization, dispatch, result, discovery_audit, plan, errors = _validate_common(
        authorization_path=args.authorization.resolve(), dispatch_path=args.job_manifest.resolve(),
        discovery_path=args.discovery_result.resolve(), discovery_audit_path=args.discovery_audit.resolve(),
        forced_plan_path=args.forced_plan.resolve(),
    )
    smoke_path = args.smoke_field_audit.resolve()
    smoke = _read(smoke_path)
    if smoke.get("schema") != SMOKE_SCHEMA or smoke.get("gate_status") != "pass_city_only_c3_g0t1_default_forced_smoke_field_audit":
        errors.append("default forced smoke-field audit did not pass")
    elif str(dict(smoke.get("smoke_artifact") or {}).get("sha256") or "") != _sha(args.forced_plan.resolve()):
        errors.append("smoke-field audit binds another forced command plan")
    gpu = _gpu_snapshot()
    if not bool(args.operator_time_notice_given):
        errors.append("operator time notice was not recorded")
    if int(args.parallelism) != 1:
        errors.append("City forced replay must remain single lane")
    if not 0 < float(args.estimated_wall_clock_minutes) <= 60:
        errors.append("invalid forced replay wall-clock estimate")
    if not bool(gpu.get("available")):
        errors.append("GPU snapshot unavailable")
    budget = dict(dispatch.get("budget") or {})
    if int(budget.get("forced_return_policy_updates", -1)) != 120 or int(budget.get("steps_per_update", -1)) != 80:
        errors.append("forced replay budget differs from U120 x 80")
    if int(budget.get("maximum_parallel_isaac_processes", -1)) != 1 or int(budget.get("maximum_retries_per_row", -1)) != 0:
        errors.append("parallelism/retry contract differs")
    return {
        "schema": PREFLIGHT_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": _binding(args.authorization.resolve()),
        "job_manifest": {**_binding(args.job_manifest.resolve()), "payload_sha256": dispatch.get("payload_sha256")},
        "discovery_result": _binding(args.discovery_result.resolve()),
        "discovery_lineage_audit": _binding(args.discovery_audit.resolve()),
        "forced_plan": _binding(args.forced_plan.resolve()),
        "smoke_field_audit": _binding(smoke_path),
        "parallelism": int(args.parallelism),
        "maximum_retries": int(budget.get("maximum_retries_per_row", -1)),
        "forced_action_count": 1,
        "policy_updates": int(budget.get("forced_return_policy_updates", -1)),
        "steps_per_update": int(budget.get("steps_per_update", -1)),
        "estimated_wall_clock_minutes": float(args.estimated_wall_clock_minutes),
        "estimate_basis": str(args.estimate_basis),
        "operator_time_notice_given": bool(args.operator_time_notice_given),
        "vram_strategy": "single RTX 4090 Isaac process; inspect snapshot before launch; no concurrent GPU workload",
        "gpu_snapshot": gpu,
        "errors": errors,
        "gate_status": "pass_city_only_c3_g0t1_default_forced_long_budget_preflight" if not errors else "fail_city_only_c3_g0t1_default_forced_long_budget_preflight",
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "Launch integrity only for one default replay from a clean episode start. It is not a matched-state oracle, return label, C3 training, RL, QD, map-disjoint, validation, or blind result.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("smoke-fields", "long-budget"):
        child = sub.add_parser(name)
        child.add_argument("--authorization", required=True, type=Path)
        child.add_argument("--job-manifest", required=True, type=Path)
        child.add_argument("--discovery-result", required=True, type=Path)
        child.add_argument("--discovery-audit", required=True, type=Path)
        child.add_argument("--forced-plan", required=True, type=Path)
        child.add_argument("--output", required=True, type=Path)
    smoke = sub.choices["smoke-fields"]
    long = sub.choices["long-budget"]
    long.add_argument("--smoke-field-audit", required=True, type=Path)
    long.add_argument("--parallelism", required=True, type=int)
    long.add_argument("--estimated-wall-clock-minutes", required=True, type=float)
    long.add_argument("--estimate-basis", required=True)
    long.add_argument("--operator-time-notice-given", action="store_true")
    args = parser.parse_args()
    payload = _smoke_payload(args) if args.command == "smoke-fields" else _long_payload(args)
    _write_new(args.output.resolve(), payload)
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": payload["gate_status"], "errors": payload["errors"]}, indent=2))
    return 0 if not payload["errors"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
