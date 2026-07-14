"""Fail closed for one authorized City non-default forced replay."""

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


AUTH_SCHEMA = "md_qd_swarm_t32_city_only_clean_episode_c3_nondefault_forced_authorization_v1"
SMOKE_SCHEMA = "md_qd_swarm_t32_city_only_c3_g0t1_nondefault_forced_smoke_field_audit_v1"
PREFLIGHT_SCHEMA = "md_qd_swarm_t32_city_only_c3_g0t1_nondefault_forced_long_budget_preflight_v1"


class NonDefaultPreflightError(ValueError):
    """Raised when a non-default replay crosses its authorization boundary."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise NonDefaultPreflightError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise NonDefaultPreflightError(f"missing artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _bound(row: dict[str, Any]) -> bool:
    path = Path(str(row.get("path") or ""))
    path = path if path.is_absolute() else ROOT / path
    return path.is_file() and str(row.get("sha256") or "") == _sha(path)


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise NonDefaultPreflightError(f"refusing to overwrite immutable artifact: {path}")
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
    hits = [index for index, item in enumerate(command[:-1]) if str(item) == flag]
    return str(command[hits[0] + 1]) if len(hits) == 1 else None


def _gpu_snapshot() -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {"available": False, "reason": "nvidia-smi unavailable"}
    result = subprocess.run(
        [executable, "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=20,
    )
    return {"available": result.returncode == 0, "returncode": result.returncode, "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}


def _validate(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], list[str]]:
    errors: list[str] = []
    authorization = _read(args.authorization.resolve())
    dispatch = contract.validate(args.job_manifest.resolve())
    discovery_result = _read(args.discovery_result.resolve())
    discovery.validate_discovery_result(discovery_result)
    plan = _read(args.forced_plan.resolve())
    baseline = _read(args.baseline_result.resolve())
    if authorization.get("schema") != AUTH_SCHEMA:
        errors.append("wrong non-default authorization schema")
    for name, row in dict(authorization.get("evidence_inputs") or {}).items():
        if not isinstance(row, dict) or not _bound(dict(row)):
            errors.append(f"authorization evidence is stale: {name}")
    for name, row in dict(authorization.get("current_source_binding") or {}).items():
        if not isinstance(row, dict) or not _bound(dict(row)):
            errors.append(f"authorization source is stale: {name}")
    allowed = dict(authorization.get("allowed_after_all_required_prelaunch_gates") or {})
    index = int(allowed.get("action_index", -1))
    role = str(allowed.get("action_role") or "")
    selected = [dict(row) for row in list(discovery_result.get("selected_actions") or [])]
    if index not in (1, 2, 3) or index >= len(selected) or str(selected[index].get("role") or "") != role:
        errors.append("authorization action index/role is not a non-default selected action")
    action = dict(selected[index].get("action") or {}) if 0 <= index < len(selected) else {}
    expected_dir = args.discovery_result.resolve().parent / "forced_returns" / f"action_{index:02d}"
    command = list(plan.get("e8g_command") or [])
    plan_ok = (
        plan.get("schema") == "md_qd_swarm_t32_c3_forced_return_plan_v1"
        and plan.get("command_only") is True
        and plan.get("isaac_started") is False
        and plan.get("gate_status") == "pass_c3_forced_return_command_only"
        and int(plan.get("action_index", -1)) == index
        and str(plan.get("action_id") or "") == str(action.get("action_id") or "")
        and str(plan.get("candidate_set_hash") or "") == str(dict(discovery_result.get("decision") or {}).get("candidate_set_hash") or "")
        and str(plan.get("public_state_hash") or "") == str(dict(discovery_result.get("decision") or {}).get("public_state_hash") or "")
        and args.forced_plan.resolve().parent == expected_dir.resolve()
        and str(dict(plan.get("entrypoint") or {}).get("sha256") or "") == _sha(Path(forced.__file__).resolve())
        and str(dict(plan.get("discovery_result") or {}).get("sha256") or "") == _sha(args.discovery_result.resolve())
        and str(dict(plan.get("dispatch_manifest") or {}).get("sha256") or "") == _sha(args.job_manifest.resolve())
    )
    if not plan_ok:
        errors.append("non-default command-only plan is not discovery/source bound")
    command_ok = (
        _arg(command, "--t32-candidate-action-selector") == "forced"
        and _arg(command, "--t32-candidate-action-runtime-selector") == "forced"
        and _arg(command, "--t32-candidate-action-post-confirm-selector") == "forced"
        and _arg(command, "--t32-forced-candidate-action-id") == str(action.get("action_id") or "")
        and _arg(command, "--t32-forced-candidate-set-hash") == str(dict(discovery_result.get("decision") or {}).get("candidate_set_hash") or "")
        and _arg(command, "--t32-forced-decision-update-index") == str(dict(discovery_result.get("decision") or {}).get("update_index") or "")
        and _arg(command, "--policy-updates") == "120" and _arg(command, "--steps-per-update") == "80"
    )
    if not command_ok:
        errors.append("non-default forced command bridge differs")
    if sorted(item.name for item in expected_dir.iterdir()) != ["c3_forced_return_plan.json"]:
        errors.append("non-default action shard is not clean")
    baseline_ok = (
        baseline.get("schema") == "md_qd_swarm_t32_c3_forced_return_result_v1"
        and baseline.get("status") == "pass_c3_forced_return"
        and baseline.get("action_role") == "heuristic_default"
        and baseline.get("candidate_set_hash") == dict(discovery_result.get("decision") or {}).get("candidate_set_hash")
        and baseline.get("public_state_hash") == dict(discovery_result.get("decision") or {}).get("public_state_hash")
        and baseline.get("decision_context") == dict(discovery_result.get("decision") or {}).get("context")
        and int(baseline.get("decision_update_index", -1)) == int(dict(discovery_result.get("decision") or {}).get("update_index", -2))
    )
    if not baseline_ok:
        errors.append("default baseline is not same CandidateSet/public state")
    return authorization, dispatch, discovery_result, plan, errors


def _smoke(args: argparse.Namespace) -> dict[str, Any]:
    authorization, dispatch, discovery_result, plan, errors = _validate(args)
    return {
        "schema": SMOKE_SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": _binding(args.authorization.resolve()),
        "job_manifest": {**_binding(args.job_manifest.resolve()), "payload_sha256": dispatch.get("payload_sha256")},
        "discovery_result": _binding(args.discovery_result.resolve()), "baseline_result": _binding(args.baseline_result.resolve()),
        "smoke_artifact": _binding(args.forced_plan.resolve()), "entrypoint": _binding(Path(forced.__file__).resolve()),
        "all_fields_inventory_complete": not errors, "errors": errors,
        "gate_status": "pass_city_only_c3_g0t1_nondefault_forced_smoke_field_audit" if not errors else "fail_city_only_c3_g0t1_nondefault_forced_smoke_field_audit",
        "isaac_started": False, "long_rollout_started": False,
        "claim_boundary": "CPU-only non-default command audit only; no forced return, C3 training, RL, QD, validation, or blind result.",
    }


def _long(args: argparse.Namespace) -> dict[str, Any]:
    authorization, dispatch, discovery_result, plan, errors = _validate(args)
    smoke = _read(args.smoke_field_audit.resolve())
    if smoke.get("schema") != SMOKE_SCHEMA or smoke.get("gate_status") != "pass_city_only_c3_g0t1_nondefault_forced_smoke_field_audit":
        errors.append("non-default smoke-field audit is not pass")
    if str(dict(smoke.get("smoke_artifact") or {}).get("sha256") or "") != _sha(args.forced_plan.resolve()):
        errors.append("non-default smoke audit binds another plan")
    budget = dict(dispatch.get("budget") or {})
    gpu = _gpu_snapshot()
    if not bool(args.operator_time_notice_given): errors.append("operator time notice missing")
    if int(args.parallelism) != 1: errors.append("non-default City replay must be single lane")
    if not 0 < float(args.estimated_wall_clock_minutes) <= 60: errors.append("invalid wall-clock estimate")
    if not gpu.get("available"): errors.append("GPU snapshot unavailable")
    if int(budget.get("forced_return_policy_updates", -1)) != 120 or int(budget.get("steps_per_update", -1)) != 80 or int(budget.get("maximum_retries_per_row", -1)) != 0:
        errors.append("U120/retry budget drift")
    return {
        "schema": PREFLIGHT_SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": _binding(args.authorization.resolve()),
        "job_manifest": {**_binding(args.job_manifest.resolve()), "payload_sha256": dispatch.get("payload_sha256")},
        "discovery_result": _binding(args.discovery_result.resolve()), "baseline_result": _binding(args.baseline_result.resolve()),
        "forced_plan": _binding(args.forced_plan.resolve()), "smoke_field_audit": _binding(args.smoke_field_audit.resolve()),
        "parallelism": int(args.parallelism), "maximum_retries": int(budget.get("maximum_retries_per_row", -1)),
        "estimated_wall_clock_minutes": float(args.estimated_wall_clock_minutes), "estimate_basis": str(args.estimate_basis),
        "operator_time_notice_given": bool(args.operator_time_notice_given),
        "vram_strategy": "single RTX 4090 Isaac process; no concurrent GPU rollout",
        "gpu_snapshot": gpu, "errors": errors,
        "gate_status": "pass_city_only_c3_g0t1_nondefault_forced_long_budget_preflight" if not errors else "fail_city_only_c3_g0t1_nondefault_forced_long_budget_preflight",
        "isaac_started": False, "long_rollout_started": False,
        "claim_boundary": "Launch integrity only for one non-default replay from clean episode start; not a matched-state oracle, C3 training, RL, QD, validation, or blind result.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("smoke-fields", "long-budget"):
        child = sub.add_parser(name)
        child.add_argument("--authorization", required=True, type=Path)
        child.add_argument("--job-manifest", required=True, type=Path)
        child.add_argument("--discovery-result", required=True, type=Path)
        child.add_argument("--baseline-result", required=True, type=Path)
        child.add_argument("--forced-plan", required=True, type=Path)
        child.add_argument("--output", required=True, type=Path)
    long = sub.choices["long-budget"]
    long.add_argument("--smoke-field-audit", required=True, type=Path)
    long.add_argument("--parallelism", type=int, required=True)
    long.add_argument("--estimated-wall-clock-minutes", type=float, required=True)
    long.add_argument("--estimate-basis", required=True)
    long.add_argument("--operator-time-notice-given", action="store_true")
    args = parser.parse_args()
    payload = _smoke(args) if args.command == "smoke-fields" else _long(args)
    _write_new(args.output.resolve(), payload)
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": payload["gate_status"], "errors": payload["errors"]}, indent=2))
    return 0 if not payload["errors"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
