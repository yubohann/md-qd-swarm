#!/usr/bin/env python3
"""Fail-closed source-binding audit for the versioned Rivermark city recovery."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import t32_rivermark_city_recovery_bundle as bundle_contract


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
RECOVERY = ROOT / "paper_notes" / "_recovery_root_must_be_explicit"
DISPATCH = RECOVERY / "c3_rivermark_city_recovery_dispatch_manifest.json"
SMOKE = RECOVERY / "c3_rivermark_city_recovery_executor_contract_smoke.json"
RUNTIME_BINDING = RECOVERY / "isaac_runtime_binding_preflight.json"
TARGET_AUDIT = RECOVERY / "rivermark_city_recovery_target_pair_static_audit.json"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
MACHINE = PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"
AUTHORIZATION = PLAN / "T32_RIVERMARK_CITY_RECOVERY_AUTHORIZATION_V4_2026-07-13.json"
CANONICAL = ROOT / "paper_notes" / "t32_c3_collection_pilot_l0_seed2026079400_20260713_r15"
OUTPUT = RECOVERY / "rivermark_city_recovery_source_binding_reconciliation_audit.json"
REGISTRY_AT_DISPATCH_SNAPSHOT = RECOVERY / "experiment_registry_at_recovery_dispatch_snapshot.json"
CODE = {
    "candidate_discovery_runner": ROOT / "scripts" / "run_t32_c3_candidate_discovery.py",
    "forced_return_runner": ROOT / "scripts" / "run_t32_c3_forced_return_label.py",
    "dispatch_builder": ROOT / "scripts" / "build_t32_c3_collection_dispatch_manifest.py",
    "city_target_adapter_builder": ROOT / "scripts" / "build_t32_rivermark_city_e8g_target_adapter.py",
    "recovery_target_auditor": ROOT / "scripts" / "audit_t32_rivermark_city_recovery_targets.py",
    "smoke_script": ROOT / "scripts" / "smoke_t32_rivermark_city_recovery_executor.py",
}
CANONICAL_HASHES = {
    CANONICAL / "c3_collection_dispatch_manifest.json": "358c48256f400b2df9dd48be5c37b6c20d775d733066acb0c62637e92c70e295",
    CANONICAL / "c3_bounded_paired_pilot_audit.json": "bd1d898b32a0311183b151d2b23b6e7757141aa3d35f5dcb147f68b62e50d3ac",
    CANONICAL / "c3_collection_executor_contract_smoke_v4.json": "a2cc5a545fe6f672f71af1d2be16da1778ba8ed202993e42481fb29252abff9e",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected object: {path}")
    return payload


def _binding(path: Path) -> dict[str, object]:
    return {"path": str(path.resolve()), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def audit(
    *,
    dispatch_path: Path,
    smoke_path: Path,
    runtime_binding: Path,
    target_audit: Path,
    registry_at_dispatch_snapshot: Path,
) -> dict[str, Any]:
    dispatch = _read(dispatch_path)
    smoke = _read(smoke_path)
    runtime = _read(runtime_binding)
    registry = _read(REGISTRY)
    checks: dict[str, bool] = {}
    checks["recovery_authorization_bound"] = _sha(AUTHORIZATION) == str(dict(dispatch.get("recovery_authorization") or {}).get("sha256") or "")
    checks["machine_contract_bound"] = _sha(MACHINE) == str(dict(dispatch.get("machine_contract") or {}).get("sha256") or "")
    dispatch_registry = dict(dispatch.get("experiment_registry") or {})
    dispatch_registry_hash = str(dispatch_registry.get("sha256") or "")
    current_registry_hash = _sha(REGISTRY)
    recovery_registry = dict(registry.get("rivermark_city_recovery") or {})
    registered_dispatch = dict(recovery_registry.get("dispatch_manifest") or {})
    registered_snapshot = dict(recovery_registry.get("dispatch_time_registry_snapshot") or {})
    snapshot_exists = registry_at_dispatch_snapshot.is_file()
    snapshot_hash = _sha(registry_at_dispatch_snapshot) if snapshot_exists else None
    # Before a pilot completes, the current registry may still be the launch
    # registry.  After completion it necessarily changes to record results.
    # In that state, require a byte-exact launch snapshot plus an explicit
    # current-registry relation to the immutable dispatch; never rewrite the
    # historical manifest to satisfy a mutable authority hash.
    launch_time_registry_bound = current_registry_hash == dispatch_registry_hash
    post_pilot_registry_bound = (
        snapshot_exists
        and snapshot_hash == dispatch_registry_hash
        and str(registered_dispatch.get("sha256") or "") == _sha(dispatch_path)
        and str(registered_snapshot.get("sha256") or "") == dispatch_registry_hash
        and str(recovery_registry.get("status") or "")
        == "v10_bounded_paired_pilot_passed_collection_scale_review_required"
    )
    checks["registry_bound"] = launch_time_registry_bound or post_pilot_registry_bound
    checks["dispatch_time_registry_snapshot"] = (
        launch_time_registry_bound
        or (
            snapshot_exists
            and snapshot_hash == dispatch_registry_hash
            and str(registered_snapshot.get("path") or "")
            == str(registry_at_dispatch_snapshot.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
        )
    )
    checks["current_registry_records_completed_dispatch"] = (
        launch_time_registry_bound
        or (
            str(registered_dispatch.get("path") or "")
            == str(dispatch_path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
            and str(registered_dispatch.get("sha256") or "") == _sha(dispatch_path)
        )
    )
    checks["target_audit_bound"] = _sha(target_audit) == str(dict(dict(dispatch.get("target_pair") or {}).get("audit") or {}).get("sha256") or "")
    checks["runtime_binding_passed_no_app"] = runtime.get("gate_status") == "pass_rivermark_city_recovery_runtime_binding_preflight" and runtime.get("isaac_started") is False
    checks["dispatch_schema_and_stage"] = dispatch.get("schema") == "md_qd_swarm_t32_c3_rivermark_city_recovery_dispatch_manifest_v1" and dispatch.get("status") == "ready_for_rivermark_city_recovery_bounded_pilot"
    checks["single_lane_u120_budget"] = int(dict(dispatch.get("execution") or {}).get("initial_parallel_isaac_processes", -1)) == 1 and int(dict(dispatch.get("budget") or {}).get("candidate_discovery_policy_updates", -1)) == 120
    checks["command_smoke_passed_no_isaac"] = smoke.get("gate_status") == "pass_rivermark_city_recovery_executor_contract_smoke" and smoke.get("isaac_started") is False and smoke.get("long_rollout_started") is False
    source_hashes = dict(smoke.get("source_hashes") or {})
    for key, path in CODE.items():
        checks[f"smoke_current_{key}"] = path.is_file() and source_hashes.get(key) == _sha(path)
    current_code = dict(dict(registry.get("c3_source_binding") or {}).get("current_code") or {})
    registry_name = {
        "candidate_discovery_runner": "c3_candidate_discovery_runner",
        "forced_return_runner": "c3_forced_return_runner",
        "dispatch_builder": "c3_collection_dispatch_builder",
        "city_target_adapter_builder": "rivermark_city_e8g_target_adapter_builder",
        "recovery_target_auditor": "rivermark_city_recovery_target_auditor",
    }
    for smoke_name, registry_name_value in registry_name.items():
        checks[f"registry_current_{smoke_name}"] = str(dict(current_code.get(registry_name_value) or {}).get("sha256") or "") == _sha(CODE[smoke_name])
    checks["historical_l0_immutable"] = all(path.is_file() and _sha(path) == expected for path, expected in CANONICAL_HASHES.items())
    failed = sorted(name for name, passed in checks.items() if not passed)
    return {
        "schema": "md_qd_swarm_t32_rivermark_city_recovery_source_binding_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "passed": not failed,
        "gate_status": "pass_rivermark_city_recovery_current_executor_source_binding" if not failed else "fail_rivermark_city_recovery_current_executor_source_binding",
        "failed_checks": failed,
        "checks": checks,
        "bindings": {
            "dispatch": _binding(dispatch_path),
            "executor_smoke": _binding(smoke_path),
            "runtime_binding": _binding(runtime_binding),
            "target_audit": _binding(target_audit),
            "registry": _binding(REGISTRY),
            "registry_at_dispatch_snapshot": _binding(registry_at_dispatch_snapshot)
            if registry_at_dispatch_snapshot.is_file()
            else {"path": str(registry_at_dispatch_snapshot.resolve()), "missing": True},
            "machine_contract": _binding(MACHINE),
            "authorization": _binding(AUTHORIZATION),
            "entrypoint": _binding(Path(__file__)),
        },
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "This binds recovery source and CPU-only artifacts only. It is not a live rollout, C3 label, RL, QD, validation, or blind result.",
    }


def main() -> int:
    global REGISTRY_AT_DISPATCH_SNAPSHOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recovery-root", type=Path, required=True)
    parser.add_argument("--dispatch", type=Path)
    parser.add_argument("--smoke", type=Path)
    parser.add_argument("--runtime-binding", type=Path)
    parser.add_argument("--target-audit", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    target_audit = args.target_audit
    if target_audit is None:
        version_root_audit = (
            args.recovery_root.resolve().parent
            / "rivermark_city_recovery_target_pair_static_audit.json"
        )
        if version_root_audit.is_file():
            target_audit = version_root_audit
    bundle = bundle_contract.RecoveryBundle.create(args.recovery_root, target_audit)
    dispatch_path = (args.dispatch or bundle.dispatch).resolve()
    smoke_path = (args.smoke or bundle.executor_smoke).resolve()
    runtime_binding = (args.runtime_binding or bundle.runtime_binding).resolve()
    target_audit = bundle.target_audit
    output = (args.output or bundle.source_binding).resolve()
    REGISTRY_AT_DISPATCH_SNAPSHOT = (
        bundle.root / "experiment_registry_at_recovery_dispatch_snapshot.json"
    )
    report = audit(
        dispatch_path=dispatch_path,
        smoke_path=smoke_path,
        runtime_binding=runtime_binding,
        target_audit=target_audit,
        registry_at_dispatch_snapshot=REGISTRY_AT_DISPATCH_SNAPSHOT,
    )
    _atomic_json(output, report)
    print(json.dumps({"output": str(output), "gate_status": report["gate_status"], "failed_checks": report["failed_checks"]}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
