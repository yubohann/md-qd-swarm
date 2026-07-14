"""Fail-closed preflight for one bound C3 candidate-discovery job."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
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

import build_t32_c3_collection_dispatch_manifest as dispatch
import run_t32_c3_candidate_discovery as discovery


SCHEMA = "md_qd_swarm_t32_c3_candidate_discovery_preflight_v1"


class PreflightError(ValueError):
    """Raised when a preflight input cannot be trusted."""


def _reject_constant(value: str) -> None:
    raise PreflightError(f"non-finite JSON value is forbidden: {value}")


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, value in pairs:
        if key in payload:
            raise PreflightError(f"duplicate JSON key is forbidden: {key}")
        payload[key] = value
    return payload


def _read(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8-sig"),
            parse_constant=_reject_constant,
            object_pairs_hook=_reject_duplicates,
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise PreflightError(f"cannot read JSON object {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise PreflightError(f"expected JSON object: {path}")
    return payload


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    return {
        "path": str(resolved),
        "sha256": _sha(resolved) if resolved.is_file() else "",
        "size_bytes": resolved.stat().st_size if resolved.is_file() else 0,
    }


def _same_binding(binding: dict[str, Any], path: Path) -> bool:
    resolved = path.resolve()
    try:
        bound_path = Path(str(binding.get("path") or "")).resolve()
    except OSError:
        return False
    return (
        resolved.is_file()
        and bound_path == resolved
        and str(binding.get("sha256") or "") == _sha(resolved)
    )


def _argument(command: list[Any], flag: str) -> str | None:
    values = [str(value) for value in command]
    try:
        index = values.index(flag)
    except ValueError:
        return None
    return values[index + 1] if index + 1 < len(values) else None


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise PreflightError(f"refusing to overwrite immutable artifact: {path}")
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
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
    completed = subprocess.run(
        [
            executable,
            "--query-gpu=name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    return {
        "available": completed.returncode == 0,
        "returncode": completed.returncode,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True, type=Path)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--command-plan", required=True, type=Path)
    parser.add_argument("--smoke-field-audit", required=True, type=Path)
    parser.add_argument("--source-binding", required=True, type=Path)
    parser.add_argument("--runtime-binding", required=True, type=Path)
    parser.add_argument("--prior-failed-preflight", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--estimated-wall-clock-minutes", required=True, type=float)
    parser.add_argument("--estimate-basis", required=True)
    parser.add_argument("--parallelism", required=True, type=int)
    parser.add_argument("--operator-time-notice-given", action="store_true")
    args = parser.parse_args()

    manifest_path = args.job_manifest.resolve()
    plan_path = args.command_plan.resolve()
    smoke_path = args.smoke_field_audit.resolve()
    source_path = args.source_binding.resolve()
    runtime_path = args.runtime_binding.resolve()
    failed_path = args.prior_failed_preflight.resolve()
    output_path = args.output.resolve()
    checks: list[dict[str, Any]] = []

    def check(check_id: str, passed: bool, evidence: Any) -> None:
        checks.append({"id": check_id, "passed": bool(passed), "evidence": evidence})

    check("P00_OPERATOR_NOTICE", args.operator_time_notice_given, args.operator_time_notice_given)
    check(
        "P01_ESTIMATE_AND_PARALLELISM",
        math.isfinite(args.estimated_wall_clock_minutes)
        and 0 < args.estimated_wall_clock_minutes <= 1440
        and bool(args.estimate_basis.strip())
        and 1 <= args.parallelism <= 2,
        {
            "estimated_wall_clock_minutes": args.estimated_wall_clock_minutes,
            "estimate_basis": args.estimate_basis,
            "parallelism": args.parallelism,
        },
    )

    manifest: dict[str, Any] = {}
    try:
        manifest = dispatch.validate(manifest_path)
        check("P02_DISPATCH_VALID", True, _binding(manifest_path))
    except (dispatch.ContractError, OSError, ValueError) as exc:
        check("P02_DISPATCH_VALID", False, str(exc))

    jobs = [
        dict(row)
        for row in manifest.get("jobs") or []
        if str(row.get("job_id") or "") == args.job_id
    ]
    job = jobs[0] if len(jobs) == 1 else {}
    budget = dict(manifest.get("budget") or {})
    check(
        "P03_JOB_AND_BUDGET",
        len(jobs) == 1
        and str(job.get("layout_id") or "") == "RIVERMARK_CITY"
        and int(job.get("base_seed", -1)) == 2026079601
        and str(job.get("scenario_cell_id") or "") in {"G0T1", "G1T1"}
        and int(budget.get("candidate_discovery_policy_updates", -1)) == 120
        and int(budget.get("steps_per_update", -1)) == 80
        and args.parallelism <= int(budget.get("maximum_parallel_isaac_processes", 0)),
        {"job": job, "budget": budget},
    )

    plan: dict[str, Any] = {}
    try:
        plan = _read(plan_path)
        command = list(plan.get("e8g_command") or [])
        output_dir = Path(str(job.get("output_dir") or "")).resolve()
        plan_ok = (
            plan.get("schema") == "md_qd_swarm_t32_c3_candidate_discovery_plan_v1"
            and plan.get("command_only") is True
            and plan.get("isaac_started") is False
            and str(plan.get("job_id") or "") == args.job_id
            and _same_binding(dict(plan.get("entrypoint") or {}), Path(discovery.__file__))
            and str(dict(plan.get("dispatch_manifest") or {}).get("sha256") or "")
            == _sha(manifest_path)
            and str(plan.get("job_manifest_payload_sha256") or "")
            == str(manifest.get("payload_sha256") or "")
            and plan_path.parent == output_dir
            and _argument(command, "--output-dir") == str(output_dir)
            and _argument(command, "--policy-updates") == "120"
            and _argument(command, "--steps-per-update") == "80"
        )
        check("P04_COMMAND_PLAN_BOUND", plan_ok, _binding(plan_path))
    except (PreflightError, OSError, ValueError) as exc:
        check("P04_COMMAND_PLAN_BOUND", False, str(exc))

    try:
        smoke = _read(smoke_path)
        check(
            "P05_SMOKE_FIELD_AUDIT",
            smoke.get("schema") == "md_qd_swarm_t32_long_budget_smoke_field_audit_v1"
            and smoke.get("gate_status") == "pass_long_budget_smoke_field_audit"
            and smoke.get("all_fields_inventory_complete") is True
            and _same_binding(dict(smoke.get("entrypoint") or {}), Path(discovery.__file__))
            and _same_binding(dict(smoke.get("smoke_artifact") or {}), plan_path)
            and str(dict(smoke.get("job_manifest") or {}).get("payload_sha256") or "")
            == str(manifest.get("payload_sha256") or ""),
            _binding(smoke_path),
        )
    except PreflightError as exc:
        check("P05_SMOKE_FIELD_AUDIT", False, str(exc))

    runtime_sources = {
        name: dict(binding)
        for name, binding in dict(manifest.get("runtime") or {}).items()
        if isinstance(binding, dict) and binding.get("path")
    }
    runtime_evidence: dict[str, Any] = {}
    runtime_sources_ok = bool(runtime_sources)
    for name, binding in runtime_sources.items():
        path = Path(str(binding.get("path") or "")).resolve()
        matched = _same_binding(binding, path)
        runtime_sources_ok = runtime_sources_ok and matched
        runtime_evidence[name] = {"matched": matched, **_binding(path)}
    check("P06_ALL_RUNTIME_SOURCES_CURRENT", runtime_sources_ok, runtime_evidence)

    authority_evidence: dict[str, Any] = {}
    authority_ok = True
    for name in ("machine_contract", "experiment_registry"):
        binding = dict(manifest.get(name) or {})
        path = Path(str(binding.get("path") or "")).resolve()
        matched = _same_binding(binding, path)
        authority_ok = authority_ok and matched
        authority_evidence[name] = {"matched": matched, **_binding(path)}
    check("P07_CURRENT_AUTHORITY_BINDINGS", authority_ok, authority_evidence)

    try:
        source = _read(source_path)
        runtime = _read(runtime_path)
        check(
            "P08_RECOVERY_SOURCE_AND_RUNTIME_BINDINGS",
            source.get("gate_status")
            == "pass_rivermark_city_recovery_current_executor_source_binding"
            and source.get("isaac_started") is False
            and source.get("long_rollout_started") is False
            and runtime.get("gate_status")
            == "pass_rivermark_city_recovery_runtime_binding_preflight"
            and runtime.get("isaac_started") is False
            and runtime.get("long_rollout_started") is False,
            {"source": _binding(source_path), "runtime": _binding(runtime_path)},
        )
    except PreflightError as exc:
        check("P08_RECOVERY_SOURCE_AND_RUNTIME_BINDINGS", False, str(exc))

    permissions = dict(manifest.get("permissions") or {})
    check(
        "P09_PROTECTED_STAGES_CLOSED",
        permissions.get("bounded_c3_paired_pilot") is True
        and all(
            permissions.get(name) is False
            for name in ("full_c3_collection", "c3_training", "c4", "c5", "validation64", "blind128")
        ),
        permissions,
    )

    output_dir = Path(str(job.get("output_dir") or "")).resolve()
    entries = sorted(path.name for path in output_dir.iterdir()) if output_dir.is_dir() else []
    check(
        "P10_CLEAN_ISOLATED_OUTPUT",
        entries == ["c3_candidate_discovery_plan.json"]
        and output_dir.drive.lower() != "f:"
        and output_path.parent != output_dir,
        {"output_dir": str(output_dir), "entries": entries, "preflight": str(output_path)},
    )

    try:
        failed = _read(failed_path)
        failures = [row for row in failed.get("checks") or [] if not bool(row.get("passed"))]
        expected_error = any(
            row.get("id") == "P11_PRELAUNCH_CODE_REVIEW_AND_ESTIMATE"
            and "city_e8g_target_adapter" in json.dumps(row.get("evidence"), sort_keys=True)
            for row in failures
        )
        adapter_reviewed_now = bool(runtime_evidence.get("city_target_adapter_builder", {}).get("matched"))
        check(
            "P11_PRIOR_REVIEW_GAP_RECONCILED",
            failed.get("gate_status") == "fail_long_budget_dispatch_preflight"
            and len(failures) == 1
            and expected_error
            and adapter_reviewed_now,
            {"prior_failure": _binding(failed_path), "failed_checks": failures},
        )
    except PreflightError as exc:
        check("P11_PRIOR_REVIEW_GAP_RECONCILED", False, str(exc))

    gpu = _gpu_snapshot()
    check("P12_GPU_AVAILABLE", bool(gpu.get("available")), gpu)
    passed = all(row["passed"] for row in checks)
    artifact = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": (
            "pass_c3_candidate_discovery_preflight"
            if passed
            else "fail_c3_candidate_discovery_preflight"
        ),
        "checks": checks,
        "job_manifest": _binding(manifest_path),
        "job_manifest_payload_sha256": str(manifest.get("payload_sha256") or ""),
        "job_id": args.job_id,
        "job": job,
        "command_plan": _binding(plan_path),
        "smoke_field_audit": _binding(smoke_path),
        "source_binding": _binding(source_path),
        "runtime_binding": _binding(runtime_path),
        "prior_failed_preflight": _binding(failed_path),
        "entrypoint": _binding(Path(__file__)),
        "candidate_discovery_runner": _binding(Path(discovery.__file__)),
        "parallelism": args.parallelism,
        "estimated_wall_clock_minutes": args.estimated_wall_clock_minutes,
        "estimate_basis": args.estimate_basis,
        "gpu_snapshot": gpu,
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": (
            "Dispatch and source integrity only. This does not establish a target, return, "
            "C3 training, RL, QD, validation, or blind result."
        ),
    }
    _atomic_json(output_path, artifact)
    print(
        json.dumps(
            {
                "gate_status": artifact["gate_status"],
                "passed_checks": sum(row["passed"] for row in checks),
                "check_count": len(checks),
                "output": str(output_path),
            },
            indent=2,
        )
    )
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
