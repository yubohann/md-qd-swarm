"""Fail-closed source binding for the active City-only C3 U500 collection chain."""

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
CURRENT_CODE = {
    "c3_candidate_discovery_runner": ROOT / "scripts" / "run_t32_c3_candidate_discovery.py",
    "c3_forced_return_runner": ROOT / "scripts" / "run_t32_c3_forced_return_label.py",
    "c3_city_collection_contract_builder": ROOT / "scripts" / "build_t32_city_only_c3_collection_contract.py",
    "c3_city_collection_dispatch_builder": ROOT / "scripts" / "build_t32_city_only_c3_collection_dispatch.py",
    "city_only_collection_block_executor": ROOT / "scripts" / "manage_t32_city_only_c3_collection_block.py",
    "c3_u500_return_contract_smoke": ROOT / "scripts" / "smoke_t32_c3_u500_return_contract.py",
}
EXPECTED_TRAIN = list(range(2026079703, 2026079719))
EXPECTED_DEVELOPMENT = list(range(2026079719, 2026079723))
EXPECTED_PILOTS = [2026079601, 2026079700, 2026079701, 2026079702]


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
        raise ValueError(f"required artifact missing: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _same(binding: dict[str, Any], path: Path) -> bool:
    return (
        Path(str(binding.get("path") or "")).resolve() == path.resolve()
        and path.is_file()
        and str(binding.get("sha256") or "") == _sha(path)
    )


def _payload_hash(manifest: dict[str, Any]) -> str:
    canonical = {key: value for key, value in manifest.items() if key not in {"payload_sha256", "prelaunch_review"}}
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()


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


def _project_local(path: Path, label: str) -> Path:
    path = path.resolve()
    if not path.is_file() or not path.is_relative_to(ROOT.resolve()) or path.drive.lower() == "f:":
        raise ValueError(f"{label} must be an existing project-local file outside F:")
    return path


def audit(
    *, contract_path: Path, review_path: Path, dispatch_path: Path, smoke_path: Path
) -> dict[str, Any]:
    contract_path = _project_local(contract_path, "contract")
    review_path = _project_local(review_path, "review")
    dispatch_path = _project_local(dispatch_path, "dispatch")
    smoke_path = _project_local(smoke_path, "smoke")
    contract = _read(contract_path)
    review = _read(review_path)
    dispatch = _read(dispatch_path)
    smoke = _read(smoke_path)
    partition = dict(dispatch.get("seed_partition") or {})
    weights = dict(dict(dispatch.get("return_contract") or {}).get("weights") or {})
    runtime = dict(dispatch.get("runtime") or {})
    jobs = list(dispatch.get("jobs") or [])
    checks = {
        "r11_review_passes": review.get("gate_status") == "pass_c3_city_only_collection_scale_review_dispatch_construction_allowed" and review.get("isaac_started") is False and review.get("long_rollout_started") is False,
        "r11_contract_is_u500_prelaunch_only": contract.get("status") == "city_only_collection_dispatch_construction_and_preflight_allowed_not_rollout" and int(dict(contract.get("collection_contract") or {}).get("horizon_policy_updates", -1)) == 500 and all(dict(contract.get("permissions") or {}).get(key) is False for key in ("collection_rollout", "c3_training", "c4", "c5", "validation64", "blind128")),
        "dispatch_payload_and_binding": dispatch.get("schema") == "md_qd_swarm_t32_city_only_c3_collection_dispatch_v1" and str(dispatch.get("payload_sha256") or "") == _payload_hash(dispatch) and _same(dict(dispatch.get("city_only_collection_contract") or {}), contract_path) and _same(dict(dispatch.get("city_only_scale_review") or {}), review_path),
        "fresh_split_excludes_all_executed_pilots": partition.get("train_city_seeds") == EXPECTED_TRAIN and partition.get("development_city_seeds") == EXPECTED_DEVELOPMENT and partition.get("pilot_seeds_excluded") == EXPECTED_PILOTS and not (set(EXPECTED_PILOTS) & set(partition.get("all_city_seeds") or [])),
        "city_only_job_shape": len(jobs) == 40 and {int(row.get("base_seed", -1)) for row in jobs} == set(EXPECTED_TRAIN + EXPECTED_DEVELOPMENT) and {str(row.get("scenario_cell_id") or "") for row in jobs} == {"G0T1", "G1T1"} and all(row.get("layout_id") == "RIVERMARK_CITY" and row.get("within_city_only") is True and row.get("map_disjoint") is False for row in jobs),
        "u500_primary_return_contract": dispatch.get("return_contract", {}).get("name") == "t32_c3_primary_long_horizon_u500_return_v1" and float(weights.get("confirmed_u120", -1.0)) == 0.0 and float(weights.get("confirmed_u220", -1.0)) == 0.0 and float(weights.get("confirmed_u440", -1.0)) == 0.0 and float(weights.get("confirmed_u500", -1.0)) == 2.0 and float(weights.get("qd_score", -1.0)) == 0.0 and float(weights.get("duplicate_coverage", -1.0)) == 0.0,
        "dispatch_runner_hashes_match_current_code": _same(dict(runtime.get("candidate_discovery_runner") or {}), CURRENT_CODE["c3_candidate_discovery_runner"]) and _same(dict(runtime.get("forced_return_runner") or {}), CURRENT_CODE["c3_forced_return_runner"]),
        "u500_cpu_smoke_passes": smoke.get("gate_status") == "pass_c3_u500_return_contract_smoke" and smoke.get("isaac_started") is False and smoke.get("long_rollout_started") is False and _same(dict(smoke.get("forced_runner") or {}), CURRENT_CODE["c3_forced_return_runner"]),
        "sealed_and_downstream_permissions_closed": all(dict(dispatch.get("permissions") or {}).get(key) is False for key in ("collection_rollout", "c3_training", "c4", "c5", "validation64", "blind128")) and dict(dispatch.get("execution_boundary") or {}).get("validation64_allowed") is False and dict(dispatch.get("execution_boundary") or {}).get("blind128_allowed") is False,
    }
    return {
        "schema": "md_qd_swarm_t32_city_only_c3_u500_source_binding_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "current_code": {name: _binding(path) for name, path in CURRENT_CODE.items()},
        "collection_contract": _binding(contract_path),
        "scale_review": _binding(review_path),
        "dispatch": {**_binding(dispatch_path), "payload_sha256": dispatch.get("payload_sha256")},
        "u500_return_contract_smoke": _binding(smoke_path),
        "checks": checks,
        "failed_checks": sorted(name for name, passed in checks.items() if not passed),
        "isaac_started": False,
        "long_rollout_started": False,
        "gate_status": "pass_city_only_c3_u500_source_binding" if all(checks.values()) else "fail_city_only_c3_u500_source_binding",
        "claim_boundary": "CPU-only U500 source binding. It authorizes only a separate single-block preflight after authority reconciliation; it is not a rollout, collection label, C3 training, RL, QD, validation, blind, or generalization result.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--dispatch", type=Path, required=True)
    parser.add_argument("--smoke", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT.resolve()) or output.drive.lower() == "f:":
        parser.error("--output must be project-local and outside F:")
    payload = audit(
        contract_path=args.contract,
        review_path=args.review,
        dispatch_path=args.dispatch,
        smoke_path=args.smoke,
    )
    _atomic_json(output, payload)
    print(json.dumps({"output": str(output), "gate_status": payload["gate_status"], "failed_checks": payload["failed_checks"]}, indent=2))
    return 0 if not payload["failed_checks"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
