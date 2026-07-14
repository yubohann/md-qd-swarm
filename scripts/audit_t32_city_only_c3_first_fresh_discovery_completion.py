"""Reconcile a completed City discovery before any next-stage authorization."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any


SCHEMA = "md_qd_swarm_t32_city_only_c3_first_fresh_discovery_completion_audit_v1"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"required artifact is missing: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise ValueError(f"refusing to overwrite immutable discovery completion audit: {path}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", type=Path, required=True)
    parser.add_argument("--discovery-result", type=Path, required=True)
    parser.add_argument("--strict-discovery-audit", type=Path, required=True)
    parser.add_argument("--live-status", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dispatch, discovery, strict, live = (
        args.dispatch.resolve(), args.discovery_result.resolve(), args.strict_discovery_audit.resolve(), args.live_status.resolve()
    )
    dispatch_payload, discovery_payload, strict_payload, live_payload = (
        _read(dispatch), _read(discovery), _read(strict), _read(live)
    )
    jobs = [dict(row) for row in list(dispatch_payload.get("jobs") or [])]
    matching_jobs = [
        row for row in jobs
        if str(row.get("job_id") or "") == str(discovery_payload.get("job_id") or "")
    ]
    job = matching_jobs[0] if len(matching_jobs) == 1 else {}
    train_seeds = {
        int(seed)
        for seed in list(dict(dispatch_payload.get("seed_partition") or {}).get("train_city_seeds") or [])
    }
    pilot_seeds = {
        int(seed)
        for seed in list(dict(dispatch_payload.get("seed_partition") or {}).get("pilot_seeds_excluded") or [])
    }
    forced_root = discovery.parent / "forced_returns"
    forced_results = sorted(str(path) for path in forced_root.glob("action_*/c3_forced_return_result.json")) if forced_root.is_dir() else []
    checks = {
        "expected_city_job": (
            len(matching_jobs) == 1
            and job.get("layout_id") == "RIVERMARK_CITY"
            and job.get("scenario_cell_id") == "G0T1"
            and job.get("geometry_owner") == "G0"
            and job.get("layout_split_role") == "fresh_city_train"
            and int(job.get("base_seed", -1)) in train_seeds
            and int(job.get("base_seed", -1)) not in pilot_seeds
            and discovery_payload.get("job_id") == job.get("job_id")
            and discovery_payload.get("layout_id") == job.get("layout_id")
            and int(discovery_payload.get("base_seed", -1)) == int(job.get("base_seed", -2))
            and discovery_payload.get("scenario_cell_id") == job.get("scenario_cell_id")
        ),
        "discovery_completed": discovery_payload.get("status") == "pass_c3_candidate_discovery",
        "discovery_bound_to_dispatch": str(dict(discovery_payload.get("dispatch_manifest") or {}).get("sha256") or "") == _sha(dispatch),
        "strict_lineage_and_runtime_opportunity_passed": strict_payload.get("gate_status") == "pass_city_only_c3_collection_discovery_strict_lineage_and_runtime_opportunity",
        "strict_audit_binds_discovery": dict(strict_payload.get("discovery_result") or {}) == _binding(discovery),
        "normal_live_completion": (
            live_payload.get("gate_status") == "matrix_row_complete"
            and live_payload.get("matrix_row_execution_ok") is True
            and int(live_payload.get("policy_update_count", -1)) == 120
            and int(live_payload.get("planned_policy_update_count", -1)) == 120
        ),
        "no_forced_return_has_run": not forced_results,
        "not_map_disjoint": bool(discovery_payload.get("map_disjoint", False)) is False,
    }
    warnings = []
    if not strict_payload.get("runtime_warning_classification", {}).get("stdout_stderr_capture_available", False):
        warnings.append("historical_discovery_stdout_stderr_not_persisted; this limits warning enumeration but not the passed strict lineage/runtime gate")
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dispatch": _binding(dispatch),
        "discovery_result": _binding(discovery),
        "strict_discovery_audit": _binding(strict),
        "live_status": _binding(live),
        "checks": checks,
        "warnings": warnings,
        "forced_return_results_present": forced_results,
        "isaac_started": False,
        "long_rollout_started": False,
        "gate_status": "pass_city_only_c3_first_fresh_discovery_completion_reconciled" if all(checks.values()) else "fail_city_only_c3_first_fresh_discovery_completion_reconciled",
        "next_gate": "current_source_bound_default_forced_preflight_only" if all(checks.values()) else "blocked_pending_discovery_completion_diagnosis",
        "claim_boundary": "This reconciles an already completed fresh City discovery. It does not replay, execute a forced action, authorize collection/training, or establish C3, RL, QD, validation, blind, or generalization evidence.",
    }
    _write_new(args.output.resolve(), payload)
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": payload["gate_status"], "checks": checks, "warnings": warnings}, indent=2))
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
