#!/usr/bin/env python3
"""Fail-closed audit of the persisted r7/action_00 forced-replay log."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_t32_city_only_c3_r7_action00_runtime_log_audit_v1"
EXPECTED_MISSING_USD_ASSET_WARNINGS = 1551
EXPECTED_PHYSX_POINT_INSTANCER_WARNINGS = 44


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"missing artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _match_ref(row: dict[str, Any], path: Path) -> bool:
    return Path(str(row.get("path") or "")).resolve() == path.resolve() and str(
        row.get("sha256") or ""
    ) == _sha(path)


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path = path.resolve()
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable runtime-log audit: {path}")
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


def _count(text: str, token: str) -> int:
    return text.count(token)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-log", required=True, type=Path)
    parser.add_argument("--forced-result", required=True, type=Path)
    parser.add_argument("--strict-audit", required=True, type=Path)
    parser.add_argument("--execution-plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    runtime_log_path = args.runtime_log.resolve()
    result_path = args.forced_result.resolve()
    strict_audit_path = args.strict_audit.resolve()
    execution_plan_path = args.execution_plan.resolve()
    result = _read(result_path)
    strict_audit = _read(strict_audit_path)
    execution_plan = _read(execution_plan_path)
    log_text = runtime_log_path.read_text(encoding="utf-8", errors="replace")

    fatal_tokens = {
        "python_traceback": "Traceback (most recent call last):",
        "python_exception": "Exception:",
        "oom": "Out of memory",
        "oom_abbreviation": "OOM",
        "physx_error": "PhysX error",
        "physx_error_upper": "PhysX ERROR",
        "segmentation_fault": "Segmentation fault",
        "fatal": "Fatal",
        "explicit_error": "[Error]",
        "nan": "NaN",
    }
    fatal_counts = {name: _count(log_text, token) for name, token in fatal_tokens.items()}
    missing_usd_asset_warning_count = _count(log_text, "Could not open asset")
    point_instancer_warning_count = _count(
        log_text, "FabricManager::initializePointInstancer mismatched prototypes"
    )
    historical_crash_reporter_notice_count = _count(log_text, "[previous crash]")
    checks = {
        "result_binds_the_persisted_log": (
            _match_ref(dict(result.get("runtime_stdout_stderr_log") or {}), runtime_log_path)
        ),
        "execution_plan_declares_the_same_log": (
            str(dict(execution_plan.get("runtime_stdout_stderr_log") or {}).get("path") or "")
            == str(runtime_log_path)
            and execution_plan.get("isaac_started") is True
        ),
        "strict_forced_return_passed": (
            strict_audit.get("gate_status")
            == "pass_city_only_c3_r7_action00_default_forced_return"
            and result.get("status") == "pass_c3_forced_return"
        ),
        "missing_usd_asset_warnings_exactly_accounted": (
            missing_usd_asset_warning_count == EXPECTED_MISSING_USD_ASSET_WARNINGS
        ),
        "physx_point_instancer_warnings_exactly_accounted": (
            point_instancer_warning_count == EXPECTED_PHYSX_POINT_INSTANCER_WARNINGS
        ),
        "no_current_runtime_failure_signature": all(count == 0 for count in fatal_counts.values()),
        "prior_crash_reporter_notice_is_not_current_crash": (
            historical_crash_reporter_notice_count == 1
            and all(count == 0 for count in fatal_counts.values())
            and int(result.get("execution_returncode", -1)) == 0
        ),
    }
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_stdout_stderr_log": _binding(runtime_log_path),
        "forced_result": _binding(result_path),
        "strict_forced_return_audit": _binding(strict_audit_path),
        "execution_plan": _binding(execution_plan_path),
        "warning_counts": {
            "missing_usd_asset_references": missing_usd_asset_warning_count,
            "physx_point_instancer_mismatched_prototypes": point_instancer_warning_count,
            "historical_crash_reporter_notice": historical_crash_reporter_notice_count,
        },
        "fatal_signal_counts": fatal_counts,
        "classification": {
            "missing_usd_asset_references": (
                "nonfatal_asset_resolution_warning_recorded_requires_future_asset_integrity_gate"
            ),
            "physx_point_instancer_mismatched_prototypes": (
                "nonfatal_physx_foliage_warning_recorded_requires_future_scene_observability_review"
            ),
            "historical_crash_reporter_notice": (
                "preexisting_crashreporter_notice_not_evidence_of_current_action00_crash"
            ),
            "current_execution": "no_traceback_oom_physx_error_native_crash_or_nan_signature",
        },
        "checks": checks,
        "gate_status": (
            "pass_city_only_c3_r7_action00_runtime_log_audit"
            if all(checks.values())
            else "fail_city_only_c3_r7_action00_runtime_log_audit"
        ),
        "claim_boundary": (
            "The persisted log is fully accounted for. Nonfatal asset and foliage warnings remain "
            "an explicit scene-observability concern; this audit does not promote the default replay "
            "to C3 selector, RL, QD, map-disjoint, validation, blind, or collection evidence."
        ),
    }
    _write_new(args.output, payload)
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "gate_status": payload["gate_status"],
                "failed_checks": [key for key, value in checks.items() if not value],
            },
            indent=2,
        )
    )
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
