"""Bind the active R13 City/U500 forced-only continuation into authority.

This is deliberately separate from the retired r11 reconciler.  It records
the exact four preflighted R13 transfer blocks without changing their
immutable dispatch/discovery artifacts or granting collection/training.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
STATUS_MD = PLAN / "CURRENT_STATUS.md"
AUTHORITY = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
ACTIVE_INDEX = PLAN / "ACTIVE_PLAN_SET_2026-07-12" / "00_INDEX_AND_AUTHORITY.md"
MACHINE = PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"
R13_ROOT = ROOT / "debug" / "t32_c3_candidate_contract_r13_20260714"
R13_DISPATCH_ROOT = ROOT / "paper_notes" / "t32_city_only_c3_collection_dispatch_cityslate_20260714_r13_v2_u500"
R13_DISPATCH = R13_DISPATCH_ROOT / "c3_city_u500_r13_transfer_dispatch_manifest.json"
R13_DISPATCH_AUTHORITY = R13_DISPATCH_ROOT / "c3_city_u500_r13_transfer_authority.json"
R13_DISPATCH_RECEIPT = R13_DISPATCH_ROOT / "r13_transfer_dispatch_build_receipt.json"
R13_LEDGER = R13_DISPATCH_ROOT / "C3_RUN_LEDGER.md"
R13_SOURCE_AUDIT = R13_ROOT / "r13_v7_forced_only_continuation_source_binding_audit.json"
R13_WAVE_AUTHORIZATION = R13_ROOT / "r13_v7_forced_only_continuation_wave_authorization.json"
R13_STAGE = "city_only_u500_r13_forced_only_continuation_authorized"
EXPECTED_JOBS = {
    "city_u500_r13_transfer_seed2026079723_g0t1",
    "city_u500_r13_transfer_seed2026079723_g1t1",
    "city_u500_r13_transfer_seed2026079724_g0t1",
    "city_u500_r13_transfer_seed2026079724_g1t1",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file() or path.drive.upper() == "F:":
        raise ValueError(f"required project-local artifact missing or out of scope: {path}")
    try:
        path.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"artifact is outside project root: {path}") from exc
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_text(path: Path, content: str) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _current_code() -> dict[str, dict[str, Any]]:
    # Import after the repository root has been established; this makes the
    # active-audit code list the single definition of current C3 runners.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.audit_t32_active_authority_consistency import C3_CURRENT_CODE

    return {name: _binding(path) for name, path in C3_CURRENT_CODE.items()}


def _validate_inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    dispatch = _read(R13_DISPATCH)
    source = _read(R13_SOURCE_AUDIT)
    authorization = _read(R13_WAVE_AUTHORIZATION)
    if dispatch.get("schema") != "md_qd_swarm_t32_city_u500_r13_c2_to_c3_transfer_dispatch_v1":
        raise ValueError("R13 dispatch schema mismatch")
    if source.get("schema") != "md_qd_swarm_t32_city_u500_r13_forced_only_continuation_source_binding_audit_v1" or source.get("gate_status") != "pass_city_u500_r13_forced_only_continuation_source_binding":
        raise ValueError("R13 forced-only source-binding audit is not passing")
    if source.get("isaac_started") is not False or source.get("long_rollout_started") is not False:
        raise ValueError("R13 CPU source-binding audit must not claim live execution")
    if authorization.get("schema") != "md_qd_swarm_t32_city_u500_r13_forced_only_continuation_authorization_v1":
        raise ValueError("R13 wave authorization schema mismatch")
    permissions = dict(authorization.get("permissions") or {})
    if permissions.get("this_exact_forced_only_wave") is not True or any(
        permissions.get(key) is not False
        for key in ("discovery_rerun", "replacement_seed", "formal_collection", "c3_training", "c4", "c5", "validation64", "blind128")
    ):
        raise ValueError("R13 wave authorization permissions are not exact and closed")
    if dict(authorization.get("source_binding_audit") or {}) != _binding(R13_SOURCE_AUDIT):
        raise ValueError("R13 wave authorization does not bind the source audit")
    rows = [dict(row) for row in authorization.get("blocks") or []]
    if {str(row.get("job_id") or "") for row in rows} != EXPECTED_JOBS or len(rows) != 4:
        raise ValueError("R13 wave must bind exactly four expected transfer jobs")
    for row in rows:
        for key in ("preflight", "authorization", "strict_discovery_audit"):
            bound = dict(row.get(key) or {})
            path = Path(str(bound.get("path") or ""))
            if not path.is_file() or bound != _binding(path):
                raise ValueError(f"R13 block {row.get('job_id')} has invalid {key} binding")
        preflight = _read(Path(str(dict(row["preflight"]).get("path") or "")))
        if preflight.get("gate_status") != "pass_city_only_c3_collection_block_preflight":
            raise ValueError(f"R13 preflight did not pass: {row.get('job_id')}")
    return dispatch, source, authorization, sorted(rows, key=lambda row: str(row["job_id"]))


def reconcile(output: Path) -> dict[str, Any]:
    dispatch, source, authorization, blocks = _validate_inputs()
    registry, status = _read(REGISTRY), _read(STATUS)
    code = _current_code()
    execution = dict(authorization.get("execution") or {})
    if execution != {
        "forced_actions_per_block": 4,
        "global_maximum_isaac_processes": 4,
        "horizon_policy_updates": 500,
        "per_block_maximum_isaac_processes": 1,
        "retries": 0,
        "steps_per_update": 80,
    }:
        raise ValueError("R13 execution envelope drifted")
    r13_record = {
        "schema": "md_qd_swarm_t32_city_u500_r13_active_forced_only_authority_v1",
        "status": "authorized_exact_four_block_forced_only_continuation_not_started",
        "within_city_only": True,
        "map_disjoint": False,
        "gradient_or_development_data": False,
        "dispatch": _binding(R13_DISPATCH),
        "dispatch_authority": _binding(R13_DISPATCH_AUTHORITY),
        "dispatch_receipt": _binding(R13_DISPATCH_RECEIPT),
        "source_binding_audit": _binding(R13_SOURCE_AUDIT),
        "wave_authorization": _binding(R13_WAVE_AUTHORIZATION),
        "run_ledger": _binding(R13_LEDGER),
        "blocks": blocks,
        "execution": execution,
        "permissions": dict(authorization.get("permissions") or {}),
        "stop_rule": authorization.get("stop_rule"),
        "claim_boundary": authorization.get("claim_boundary"),
    }
    authority = dict(registry.get("authority") or {})
    authority.update({
        "active_document_authority": _binding(AUTHORITY),
        "active_execution_authority": _binding(ACTIVE_INDEX),
        "machine_contract": _binding(MACHINE),
    })
    registry["authority"] = authority
    for section_name in ("frozen_code", "active_train_side_code"):
        section = dict(registry.get(section_name) or {})
        section.update(code)
        registry[section_name] = section
    c3_binding = dict(registry.get("c3_source_binding") or {})
    c3_binding["current_code"] = code
    c3_binding["city_u500_r13_forced_only_continuation"] = {
        "source_binding_audit": _binding(R13_SOURCE_AUDIT),
        "wave_authorization": _binding(R13_WAVE_AUTHORIZATION),
        "dispatch": _binding(R13_DISPATCH),
        "gate_status": source.get("gate_status"),
        "isaac_started": False,
        "long_rollout_started": False,
    }
    registry["c3_source_binding"] = c3_binding
    registry["city_only_c3_u500_r13_forced_only_continuation"] = r13_record
    registry["active_c3_execution"] = {
        "id": "city_u500_r13_forced_only_continuation",
        "record": "city_only_c3_u500_r13_forced_only_continuation",
        "status": r13_record["status"],
        "wave_authorization": r13_record["wave_authorization"],
        "source_binding_audit": r13_record["source_binding_audit"],
        "claim_boundary": r13_record["claim_boundary"],
    }
    permission = dict(registry.get("current_permission") or {})
    permission.update({
        "c3_r13_forced_only_continuation_allowed": True,
        "c3_u500_collection_block_preflight_allowed": False,
        "c3_collection_allowed": False,
        "formal_training_allowed": False,
        "c4_allowed": False,
        "c5_allowed": False,
        "validation64_allowed": False,
        "blind128_allowed": False,
        "c3_reason": "R13 has four completed discovery artifacts and current source-bound exact-four forced-only continuation authorization. It permits only the 16 prebound U500 forced returns; discovery rerun, replacement seeds, formal collection, training, C4/C5, validation and blind remain closed.",
    })
    registry["current_permission"] = permission
    _atomic_json(REGISTRY, registry)

    status_sources = dict(status.get("sources") or {})
    status_sources.update({
        "experiment_registry": _binding(REGISTRY),
        "active_document_authority": _binding(AUTHORITY),
        "active_execution_authority": _binding(ACTIVE_INDEX),
        "machine_contract": _binding(MACHINE),
        "city_u500_r13_transfer_dispatch": _binding(R13_DISPATCH),
        "city_u500_r13_transfer_dispatch_authority": _binding(R13_DISPATCH_AUTHORITY),
        "city_u500_r13_forced_only_source_binding_audit": _binding(R13_SOURCE_AUDIT),
        "city_u500_r13_forced_only_wave_authorization": _binding(R13_WAVE_AUTHORIZATION),
        "city_u500_r13_run_ledger": _binding(R13_LEDGER),
    })
    status["sources"] = status_sources
    status["machine_contract_sha256"] = _sha(MACHINE)
    status["current_permission"] = permission
    status["active_c3_execution"] = registry["active_c3_execution"]
    status_binding = dict(status.get("c3_source_binding") or {})
    status_binding.update({
        "current_code": code,
        "city_u500_r13_forced_only_continuation": c3_binding["city_u500_r13_forced_only_continuation"],
        "registry_sha256": _sha(REGISTRY),
        "gate_status": "pass_c3_current_executor_source_binding",
        "isaac_started": False,
        "long_rollout_started": False,
    })
    status["c3_source_binding"] = status_binding
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {
        "status": R13_STAGE,
        "reason": "R13 City/U500 transfer discoveries are complete. The exact four-block forced-only continuation is authorized; it is not collection-scale admission or C3 training.",
    }
    stages["city_only_clean_episode_g0t1"] = {
        "status": "r13_forced_only_continuation_authorized",
        "reason": "Historical r7/r8/r11 paths are immutable provenance. R13 may execute only its four prebound U500 forced-return slates; discovery and replacement seeds are closed.",
    }
    stages["city_u500_r13_forced_only_continuation"] = {
        "status": "authorized_not_started",
        "reason": "Four source-bound transfer blocks, one Isaac process per block, four global maximum, zero retry, 16 forced actions total.",
    }
    status["stage_status"] = stages
    status["one_sentence_status"] = "R13 City/U500 forced-only continuation is CPU-bound and authorized for exactly four completed-discovery blocks; C3 training and all downstream stages remain closed."
    status["next_actions"] = [
        "Execute only the exact R13 four-block forced-only continuation under its frozen authorization and zero-retry stop rule.",
        "After every forced replay, preserve strict labels and append real metrics to the R13 ledger; no discovery rerun, seed replacement, training, C4/C5, validation64 or blind128 is allowed.",
    ]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(
        STATUS_MD,
        "# T32 Current Status\n\n"
        "R13 `RIVERMARK_CITY` U500 forced-only continuation is source-bound and authorized for exactly four completed-discovery transfer blocks: seeds `2026079723`/`2026079724` x G0T1/G1T1. It permits only the 16 prebound forced returns, with zero retry and at most four isolated Isaac processes. Discovery rerun, replacement seeds, formal collection, C3 training, C4/C5, validation64 and blind128 remain closed.\n",
    )
    report = {
        "schema": "md_qd_swarm_t32_city_u500_r13_authority_reconciliation_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "registry": _binding(REGISTRY),
        "status": _binding(STATUS),
        "status_markdown": _binding(STATUS_MD),
        "active_document_authority": _binding(AUTHORITY),
        "active_execution_authority": _binding(ACTIVE_INDEX),
        "current_code": code,
        "r13_record": r13_record,
        "isaac_started": False,
        "long_rollout_started": False,
        "gate_status": "pass_city_u500_r13_authority_reconciliation",
        "claim_boundary": "This binds the exact R13 forced-only continuation into current authority. It does not execute Isaac, admit collection/training, or establish C3/RL/QD performance.",
    }
    _atomic_json(output, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    try:
        output.relative_to(ROOT.resolve())
    except ValueError:
        parser.error("--output must be project-local")
    if output.drive.upper() == "F:":
        parser.error("F: is read-only and cannot receive output")
    report = reconcile(output)
    print(json.dumps({"output": str(output), "gate_status": report["gate_status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
