"""Bind the active City-only C3 U500 CPU chain into registry and status."""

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
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
STATUS_MD = PLAN / "CURRENT_STATUS.md"
AUTHORITY = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
AUDIT_ROOT = ROOT / "debug" / "t32_u500_collection_20260714"
SOURCE_AUDIT = AUDIT_ROOT / "c3_u500_source_binding_audit.json"
CONTRACT_ROOT = ROOT / "paper_notes" / "t32_city_only_c3_collection_contract_cityslate_20260714_r11_u500"
DISPATCH_ROOT = ROOT / "paper_notes" / "t32_city_only_c3_collection_dispatch_cityslate_20260714_r11_u500"
CONTRACT = CONTRACT_ROOT / "c3_city_only_collection_contract.json"
REVIEW = CONTRACT_ROOT / "c3_city_only_collection_scale_review.json"
DISPATCH = DISPATCH_ROOT / "c3_city_only_collection_dispatch_manifest.json"
U500_SMOKE = AUDIT_ROOT / "c3_u500_return_contract_smoke.json"
CURRENT_CODE = {
    "c3_candidate_discovery_runner": ROOT / "scripts" / "run_t32_c3_candidate_discovery.py",
    "c3_forced_return_runner": ROOT / "scripts" / "run_t32_c3_forced_return_label.py",
    "c3_collection_dispatch_builder": ROOT / "scripts" / "build_t32_c3_collection_dispatch_manifest.py",
    "c3_bounded_paired_pilot_auditor": ROOT / "scripts" / "audit_t32_c3_bounded_paired_pilot.py",
    "c3_bounded_paired_pilot_audit_contract_smoke": ROOT / "scripts" / "smoke_t32_c3_bounded_paired_pilot_audit.py",
    "c3_collection_executor_smoke": ROOT / "scripts" / "smoke_t32_c3_collection_executor.py",
    "c3_city_forced_replay_binding_builder": ROOT / "scripts" / "build_t32_city_only_c3_forced_replay_binding.py",
    "c3_city_forced_return_v2_cpu_smoke": ROOT / "scripts" / "smoke_t32_city_only_c3_forced_return_v2.py",
    "c3_city_forced_return_v2_source_binding_auditor": ROOT / "scripts" / "audit_t32_city_only_c3_forced_return_v2_source_binding.py",
    "c3_r7_action02_continuation_eligibility_auditor": ROOT / "scripts" / "audit_t32_city_only_c3_r7_prelaunch_continuation_eligibility.py",
    "c3_r7_action00_runtime_log_auditor": ROOT / "scripts" / "audit_t32_city_only_c3_r7_action00_runtime_log.py",
    "c3_r7_action00_completion_reconciler": ROOT / "scripts" / "reconcile_t32_city_only_c3_r7_action00_default_forced_completion.py",
    "c3_r7_action01_opportunity_preflight_auditor": ROOT / "scripts" / "audit_t32_city_only_c3_r7_action01_opportunity_preflight.py",
    "c3_r7_action01_opportunity_source_binding_auditor": ROOT / "scripts" / "audit_t32_city_only_c3_r7_action01_opportunity_source_binding.py",
    "c3_r7_action01_opportunity_authorizer": ROOT / "scripts" / "authorize_t32_city_only_c3_r7_action01_opportunity.py",
    "c3_r7_action01_opportunity_strict_auditor": ROOT / "scripts" / "audit_t32_city_only_c3_r7_action01_opportunity_forced_return.py",
    "c3_r7_action01_opportunity_completion_reconciler": ROOT / "scripts" / "reconcile_t32_city_only_c3_r7_action01_opportunity_completion.py",
    "c3_r7_followup_forced_action_manager": ROOT / "scripts" / "manage_t32_city_only_c3_r7_followup_forced_action.py",
    "c3_r7_g0t1_four_action_slate_auditor": ROOT / "scripts" / "audit_t32_city_only_c3_r7_g0t1_four_action_slate.py",
    "c3_r7_g1t1_dispatch_contract": ROOT / "scripts" / "t32_city_only_c3_r7_g1t1_dispatch.py",
    "c3_dispatch_loader": ROOT / "scripts" / "t32_c3_dispatch_loader.py",
    "c3_r7_g1t1_discovery_cpu_smoke": ROOT / "scripts" / "smoke_t32_city_only_c3_r7_g1t1_discovery.py",
    "c3_r7_g1t1_discovery_manager": ROOT / "scripts" / "manage_t32_city_only_c3_r7_g1t1_discovery.py",
    "c3_r7_g1t1_action00_default_manager": ROOT / "scripts" / "manage_t32_city_only_c3_r7_g1t1_action00_default.py",
    "c3_r7_g1t1_followup_manager": ROOT / "scripts" / "manage_t32_city_only_c3_r7_g1t1_followup.py",
    "city_only_collection_block_executor": ROOT / "scripts" / "manage_t32_city_only_c3_collection_block.py",
    "c3_city_collection_contract_builder": ROOT / "scripts" / "build_t32_city_only_c3_collection_contract.py",
    "c3_city_collection_dispatch_builder": ROOT / "scripts" / "build_t32_city_only_c3_collection_dispatch.py",
    "c3_u500_return_contract_smoke": ROOT / "scripts" / "smoke_t32_c3_u500_return_contract.py",
    "c3_u500_source_binding_auditor": ROOT / "scripts" / "audit_t32_city_only_c3_u500_source_binding.py",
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
    if not path.is_file():
        raise ValueError(f"required file missing: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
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


def reconcile(output: Path) -> dict[str, Any]:
    source_audit = _read(SOURCE_AUDIT)
    if source_audit.get("gate_status") != "pass_city_only_c3_u500_source_binding":
        raise ValueError("U500 source-binding audit is not passing")
    registry, status = _read(REGISTRY), _read(STATUS)
    code = {name: _binding(path) for name, path in CURRENT_CODE.items()}
    u500 = {
        "status": "u500_dispatch_constructed_single_block_preflight_pending",
        "within_city_only": True,
        "map_disjoint": False,
        "collection_contract": _binding(CONTRACT),
        "scale_review": _binding(REVIEW),
        "dispatch": _binding(DISPATCH),
        "u500_return_contract_smoke": _binding(U500_SMOKE),
        "source_binding": _binding(SOURCE_AUDIT),
        "permissions": {
            "collection_rollout": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
            "validation64": False,
            "blind128": False,
        },
        "claim_boundary": "Current City-only U500 CPU chain. It allows only one separately preflighted fresh collection block; it is not a rollout, C3 training, RL, QD, validation, blind, map-disjoint, cross-map, or generalization result.",
    }
    for section_name in ("frozen_code", "active_train_side_code"):
        section = dict(registry.get(section_name) or {})
        section.update(code)
        registry[section_name] = section
    source_binding = dict(registry.get("c3_source_binding") or {})
    current_code = dict(source_binding.get("current_code") or {})
    current_code.update(code)
    source_binding["current_code"] = current_code
    source_binding["city_only_u500_source_binding"] = _binding(SOURCE_AUDIT)
    registry["c3_source_binding"] = source_binding
    registry["city_only_c3_u500_collection_r11"] = u500
    permission = dict(registry.get("current_permission") or {})
    permission.update({
        "c3_u500_collection_block_preflight_allowed": True,
        "c3_collection_allowed": False,
        "formal_training_allowed": False,
        "c4_allowed": False,
        "c5_allowed": False,
        "validation64_allowed": False,
        "blind128_allowed": False,
        "c3_reason": "r11 U500 City-only dispatch and source binding passed CPU gates. Only one fresh seed2026079703/G0T1 collection-block preflight is next; rollout and training remain closed until it passes.",
    })
    registry["current_permission"] = permission
    authority = dict(registry.get("authority") or {})
    authority.update({
        "active_document_authority": _binding(AUTHORITY),
        "active_execution_authority": _binding(PLAN / "ACTIVE_PLAN_SET_2026-07-12" / "00_INDEX_AND_AUTHORITY.md"),
        "machine_contract": _binding(PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"),
    })
    registry["authority"] = authority
    _atomic_json(REGISTRY, registry)

    status_sources = dict(status.get("sources") or {})
    status_sources.update({
        "experiment_registry": _binding(REGISTRY),
        "active_document_authority": _binding(AUTHORITY),
        "active_execution_authority": _binding(PLAN / "ACTIVE_PLAN_SET_2026-07-12" / "00_INDEX_AND_AUTHORITY.md"),
        "city_only_c3_u500_collection_contract": _binding(CONTRACT),
        "city_only_c3_u500_collection_scale_review": _binding(REVIEW),
        "city_only_c3_u500_collection_dispatch": _binding(DISPATCH),
        "city_only_c3_u500_return_contract_smoke": _binding(U500_SMOKE),
        "city_only_c3_u500_source_binding_audit": _binding(SOURCE_AUDIT),
    })
    status["sources"] = status_sources
    status["current_permission"] = permission
    status_binding = dict(status.get("c3_source_binding") or {})
    status_code = dict(status_binding.get("current_code") or {})
    status_code.update(code)
    status_binding.update({
        "current_code": status_code,
        "city_only_u500_source_binding": _binding(SOURCE_AUDIT),
        "registry_sha256": _sha(REGISTRY),
        "gate_status": "pass_c3_current_executor_source_binding",
    })
    status["c3_source_binding"] = status_binding
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {
        "status": "city_only_u500_dispatch_constructed_single_block_preflight_pending",
        "reason": "r11 U500 source binding passed. The only next unit is CPU preflight for fresh seed2026079703/G0T1; no rollout or training is active.",
    }
    stages["city_only_clean_episode_g0t1"] = {
        "status": "u500_dispatch_constructed_single_block_preflight_pending",
        "reason": "r8 is immutable pilot evidence and 9702 is excluded. r11 requires a fresh U500 G0T1 block preflight before any new Isaac process.",
    }
    status["stage_status"] = stages
    status["one_sentence_status"] = "r11 City-only U500 dispatch is source-bound and CPU-verified; prepare only fresh seed2026079703/G0T1 single-block preflight before any Isaac rollout."
    status["next_actions"] = [
        "Create and verify the r11 U500 seed2026079703/G0T1 command-only preflight, smoke-field audit and long-budget preflight.",
        "Do not start a rollout, second seed, training, C4/C5, validation64 or blind128 before the preflight gate passes.",
    ]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(
        STATUS_MD,
        "# T32 Current Status\n\nr11 `RIVERMARK_CITY` U500 collection dispatch is source-bound and CPU-verified. "
        "The next legal unit is one fresh `seed2026079703/G0T1` collection-block preflight; no new Isaac rollout or C3 training has started.\n",
    )
    report = {
        "schema": "md_qd_swarm_t32_city_only_c3_u500_authority_reconciliation_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "registry": _binding(REGISTRY),
        "status": _binding(STATUS),
        "status_markdown": _binding(STATUS_MD),
        "active_document_authority": _binding(AUTHORITY),
        "u500_record": u500,
        "current_code": code,
        "source_binding": _binding(SOURCE_AUDIT),
        "isaac_started": False,
        "long_rollout_started": False,
        "gate_status": "pass_city_only_c3_u500_authority_reconciliation",
        "claim_boundary": "Authority reconciliation for the CPU-verified r11 U500 chain. It does not authorize rollout, C3 training, RL, QD, validation, blind, or a generalization claim.",
    }
    _atomic_json(output, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT.resolve()) or output.drive.lower() == "f:":
        parser.error("--output must be project-local and outside F:")
    report = reconcile(output)
    print(json.dumps({"output": str(output), "gate_status": report["gate_status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
