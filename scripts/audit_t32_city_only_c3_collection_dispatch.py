"""Emit an immutable acceptance audit for a City-only C3 CPU dispatch."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from build_t32_city_only_c3_collection_dispatch import (
    HISTORICAL_LOCAL_GROUND_CACHE,
    ROOT,
    _historical_local_ground_cache,
    validate,
)


SCHEMA = "md_qd_swarm_t32_city_only_c3_collection_dispatch_acceptance_audit_v1"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"required artifact is missing: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path = path.resolve()
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable acceptance audit: {path}")
    if not path.is_relative_to(ROOT.resolve()) or path.drive.lower() == "f:":
        raise ValueError("acceptance audit must be project-local and never use F drive")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")


def audit(dispatch_path: Path) -> dict[str, Any]:
    manifest = validate(dispatch_path.resolve())
    root = dispatch_path.resolve().parent
    target_audit_path = Path(str(manifest["target_generation_adapter_audit"]["path"])).resolve()
    receipt_path = root / "city_only_collection_dispatch_build_receipt.json"
    target_audit = json.loads(target_audit_path.read_text(encoding="utf-8-sig"))
    jobs = [dict(row) for row in manifest.get("jobs") or []]
    cache = _historical_local_ground_cache()
    checks = {
        "builder_validate_passed": True,
        "exact_40_jobs": len(jobs) == 40,
        "twenty_g0t1_and_twenty_g1t1": sum(job.get("scenario_cell_id") == "G0T1" for job in jobs) == 20
        and sum(job.get("scenario_cell_id") == "G1T1" for job in jobs) == 20,
        "fresh_train_development_partition": sum(job.get("layout_split_role") == "fresh_city_train" for job in jobs) == 32
        and sum(job.get("layout_split_role") == "fresh_city_development_no_gradient" for job in jobs) == 8,
        "no_staging_binding": ".staging-" not in json.dumps(manifest, sort_keys=True),
        "historical_local_ground_cache_bound": dict(
            dict(target_audit.get("static_contract") or {}).get("historical_local_ground_cache") or {}
        ) == cache,
        "no_simulation_app": target_audit.get("isaac_started") is False,
        "no_long_rollout": target_audit.get("long_rollout_started") is False,
        "rollout_training_validation_blind_closed": all(
            dict(manifest.get("permissions") or {}).get(key) is False
            for key in ("collection_rollout", "c3_training", "c4", "c5", "validation64", "blind128")
        ),
    }
    failed = [name for name, passed in checks.items() if passed is not True]
    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "entrypoint": _binding(Path(__file__).resolve()),
        "dispatch": _binding(dispatch_path),
        "target_generation_adapter_audit": _binding(target_audit_path),
        "build_receipt": _binding(receipt_path),
        "historical_local_ground_cache": _binding(HISTORICAL_LOCAL_GROUND_CACHE),
        "historical_local_ground_cache_payload_sha256": cache["payload_sha256"],
        "job_summary": {
            "job_count": len(jobs),
            "g0t1_job_count": sum(job.get("scenario_cell_id") == "G0T1" for job in jobs),
            "g1t1_job_count": sum(job.get("scenario_cell_id") == "G1T1" for job in jobs),
            "fresh_city_train_job_count": sum(job.get("layout_split_role") == "fresh_city_train" for job in jobs),
            "fresh_city_development_no_gradient_job_count": sum(
                job.get("layout_split_role") == "fresh_city_development_no_gradient" for job in jobs
            ),
        },
        "checks": checks,
        "failed_checks": failed,
        "gate_status": (
            "pass_city_only_c3_collection_dispatch_cpu_acceptance"
            if not failed
            else "fail_city_only_c3_collection_dispatch_cpu_acceptance"
        ),
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": (
            "Acceptance of CPU-only City target/adapter/dispatch construction. This is not a discovery, "
            "forced-return rollout, C3 training, RL, QD, validation, blind, or generalization result."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = audit(args.dispatch)
    _write_new(args.output, payload)
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": payload["gate_status"], "failed_checks": payload["failed_checks"]}, indent=2))
    return 0 if not payload["failed_checks"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
