"""Fail-closed preflight for the first fresh City-only C3 discovery."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

from build_t32_city_only_c3_collection_dispatch import (
    ROOT,
    _historical_local_ground_cache,
    validate as validate_dispatch,
)


PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
DISCOVERY = ROOT / "scripts" / "run_t32_c3_candidate_discovery.py"
LOADER = ROOT / "scripts" / "t32_c3_dispatch_loader.py"
SCHEMA = "md_qd_swarm_t32_city_only_c3_discovery_preflight_v1"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"required path is missing: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _same(binding: dict[str, Any], path: Path) -> bool:
    try:
        return Path(str(binding.get("path") or "")).resolve() == path.resolve() and _sha(path) == str(
            binding.get("sha256") or ""
        )
    except (OSError, ValueError):
        return False


def _arg(command: list[Any], flag: str) -> str | None:
    values = [str(value) for value in command]
    try:
        index = values.index(flag)
    except ValueError:
        return None
    return values[index + 1] if index + 1 < len(values) else None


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
        "returncode": int(completed.returncode),
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path = path.resolve()
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable preflight: {path}")
    if not path.is_relative_to(ROOT.resolve()) or path.drive.lower() == "f:":
        raise ValueError("preflight output must be project-local and never use F drive")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--command-plan", type=Path, required=True)
    parser.add_argument("--smoke-field-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--estimated-wall-clock-minutes", type=float, required=True)
    parser.add_argument("--operator-time-notice-given", action="store_true")
    args = parser.parse_args()

    dispatch_path = args.dispatch.resolve()
    plan_path = args.command_plan.resolve()
    smoke_path = args.smoke_field_audit.resolve()
    manifest = validate_dispatch(dispatch_path)
    job_rows = [dict(row) for row in manifest.get("jobs") or [] if row.get("job_id") == args.job_id]
    job = job_rows[0] if len(job_rows) == 1 else {}
    train_seeds = [int(seed) for seed in list(dict(manifest.get("seed_partition") or {}).get("train_city_seeds") or [])]
    pilot_seeds = {int(seed) for seed in list(dict(manifest.get("seed_partition") or {}).get("pilot_seeds_excluded") or [])}
    first_train_seed = min(train_seeds) if train_seeds else -1
    command_plan = _read(plan_path)
    smoke = _read(smoke_path)
    registry, status = _read(REGISTRY), _read(STATUS)
    command = list(command_plan.get("e8g_command") or [])
    output_dir = Path(str(job.get("output_dir") or "")).resolve()
    runtime = dict(manifest.get("runtime") or {})
    target_audit = _read(Path(str(manifest["target_generation_adapter_audit"]["path"])))
    cache = _historical_local_ground_cache()
    gpu = _gpu_snapshot()
    checks: dict[str, bool] = {}
    checks["operator_notice"] = bool(args.operator_time_notice_given)
    checks["estimated_wall_clock"] = 0.0 < args.estimated_wall_clock_minutes <= 120.0
    checks["dispatch_validate"] = True
    checks["fresh_first_g0t1_job"] = (
        len(job_rows) == 1
        and job.get("layout_id") == "RIVERMARK_CITY"
        and job.get("scenario_cell_id") == "G0T1"
        and job.get("geometry_owner") == "G0"
        and job.get("layout_split_role") == "fresh_city_train"
        and int(job.get("base_seed", -1)) == first_train_seed
        and int(job.get("base_seed", -1)) not in pilot_seeds
    )
    checks["command_only_plan"] = (
        command_plan.get("schema") == "md_qd_swarm_t32_c3_candidate_discovery_plan_v1"
        and command_plan.get("command_only") is True
        and command_plan.get("gate_status") == "pass_c3_candidate_discovery_command_only"
        and command_plan.get("isaac_started") is False
        and str(command_plan.get("job_id") or "") == args.job_id
        and _same(dict(command_plan.get("entrypoint") or {}), DISCOVERY)
        and str(dict(command_plan.get("dispatch_manifest") or {}).get("sha256") or "") == _sha(dispatch_path)
        and str(command_plan.get("job_manifest_payload_sha256") or "")
        == str(manifest.get("payload_sha256") or "")
        and plan_path.parent == output_dir
        and _arg(command, "--output-dir") == str(output_dir)
        and _arg(command, "--smoke-seed") == str(job.get("base_seed"))
        and _arg(command, "--policy-updates") == "120"
        and _arg(command, "--steps-per-update") == "80"
        and _arg(command, "--low-level-controller") == "legacy_hover_pd"
    )
    checks["smoke_field_audit"] = (
        smoke.get("schema") == "md_qd_swarm_t32_long_budget_smoke_field_audit_v1"
        and smoke.get("gate_status") == "pass_long_budget_smoke_field_audit"
        and smoke.get("all_fields_inventory_complete") is True
        and _same(dict(smoke.get("job_manifest") or {}), dispatch_path)
        and _same(dict(smoke.get("entrypoint") or {}), DISCOVERY)
        and _same(dict(smoke.get("smoke_artifact") or {}), plan_path)
    )
    checks["runtime_sources_current"] = all(
        isinstance(binding, dict) and _same(dict(binding), Path(str(binding.get("path") or "")))
        for binding in runtime.values()
    ) and _binding(LOADER)["sha256"] == _sha(LOADER)
    checks["cache_source_bound"] = (
        dict(dict(target_audit.get("static_contract") or {}).get("historical_local_ground_cache") or {}) == cache
        and all(value is True for value in dict(target_audit.get("checks") or {}).values())
    )
    dispatch_registry = dict(registry.get("city_only_collection_dispatch_cityslate") or {})
    sources = dict(status.get("sources") or {})
    checks["current_authority_and_status"] = (
        dispatch_registry.get("status") == "cpu_dispatch_accepted_prelaunch_gates_pending"
        and _same(dict(dispatch_registry.get("dispatch") or {}), dispatch_path)
        and _same(dict(sources.get("city_only_collection_dispatch_cityslate") or {}), dispatch_path)
        and dict(status.get("stage_status") or {}).get("return_supervised_training", {}).get("status")
        == "city_only_collection_dispatch_cpu_accepted_prelaunch_gates_pending"
        and dict(registry.get("current_permission") or {}).get("c3_collection_allowed") is False
        and dict(registry.get("current_permission") or {}).get("formal_training_allowed") is False
    )
    protected = dict(manifest.get("permissions") or {})
    checks["sealed_stages_closed"] = all(
        protected.get(key) is False
        for key in ("collection_rollout", "c3_training", "c4", "c5", "validation64", "blind128")
    )
    entries = sorted(path.name for path in output_dir.iterdir()) if output_dir.is_dir() else []
    checks["output_isolation"] = entries == ["c3_candidate_discovery_plan.json"] and output_dir.drive.lower() != "f:"
    checks["gpu_snapshot"] = bool(gpu.get("available"))
    checks["no_simulation_started"] = True
    failed = [name for name, passed in checks.items() if not passed]
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dispatch": _binding(dispatch_path),
        "dispatch_payload_sha256": str(manifest.get("payload_sha256") or ""),
        "job_id": args.job_id,
        "job": job,
        "command_plan": _binding(plan_path),
        "smoke_field_audit": _binding(smoke_path),
        "discovery_entrypoint": _binding(DISCOVERY),
        "dispatch_loader": _binding(LOADER),
        "runtime": {name: dict(binding) for name, binding in runtime.items()},
        "historical_local_ground_cache": _binding(
            Path(str(cache["path"]))
        ),
        "historical_local_ground_cache_payload_sha256": cache["payload_sha256"],
        "target_generation_adapter_audit": _binding(
            Path(str(manifest["target_generation_adapter_audit"]["path"]))
        ),
        "estimated_wall_clock_minutes": args.estimated_wall_clock_minutes,
        "parallelism": 1,
        "vram_strategy": "single Isaac process; measure baseline VRAM before launch and do not add a second lane",
        "gpu_snapshot": gpu,
        "checks": checks,
        "failed_checks": failed,
        "gate_status": (
            "pass_city_only_c3_first_discovery_preflight"
            if not failed
            else "fail_city_only_c3_first_discovery_preflight"
        ),
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": (
            "Preflight for one fresh G0T1 discovery only. It is not a rollout result, forced-return label, "
            "C3 training, RL, QD, validation, blind, or generalization result."
        ),
    }
    _write_new(args.output, payload)
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": payload["gate_status"], "failed_checks": failed}, indent=2))
    return 0 if not failed else 2


if __name__ == "__main__":
    raise SystemExit(main())
