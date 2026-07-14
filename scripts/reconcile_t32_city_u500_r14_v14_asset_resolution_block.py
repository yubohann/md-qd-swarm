"""Fail close active authority after the R14 City USD asset-resolution fault.

This reconciler preserves the strict action-00 artifact and the interrupted
action-01 provenance while revoking all further rollout permission.  It never
alters dispatch, discovery, target, action, or historical output artifacts.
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
ACTIVE = PLAN / "ACTIVE_PLAN_SET_2026-07-12"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
STATUS_MD = PLAN / "CURRENT_STATUS.md"
AUTHORITY = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
ACTIVE_INDEX = ACTIVE / "00_INDEX_AND_AUTHORITY.md"
MACHINE = PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"
R14_ROOT = ROOT / "debug" / "t32_c3_candidate_contract_r14_v14_20260714"
SYSTEMIC = ROOT / "debug" / "t32_c3_systemic_root_cause_20260714"
DISPATCH_ROOT = ROOT / "paper_notes" / "t32_city_only_c3_collection_dispatch_cityslate_20260714_r14_v14_u500_r3"
DISPATCH = DISPATCH_ROOT / "c3_city_u500_r14_v14_transfer_dispatch_manifest.json"
DISCOVERY = DISPATCH_ROOT / "runs" / "seed2026079725" / "g0t1" / "c3_candidate_discovery_result.json"
STRICT_DISCOVERY = R14_ROOT / "first_block_execution_v3" / "city_only_c3_city_u500_r14_v14_transfer_seed2026079725_g0t1_discovery_strict_audit_v1.json"
REPLAY_BINDING = R14_ROOT / "first_block_resume_execution_v4" / "city_only_c3_city_u500_r14_v14_transfer_seed2026079725_g0t1_forced_replay_binding_v1.json"
ACTION00 = DISPATCH_ROOT / "runs" / "seed2026079725" / "g0t1" / "forced_returns" / "action_00" / "c3_forced_return_result.json"
ACTION00_STRICT = R14_ROOT / "first_block_resume_execution_v4" / "city_only_c3_city_u500_r14_v14_transfer_seed2026079725_g0t1_action00_strict_audit_v1.json"
ASSET_AUDIT = SYSTEMIC / "r14_v14_action00_city_usd_asset_resolution_audit.json"
ASSET_RECOVERY_INVENTORY = SYSTEMIC / "r14_v14_city_asset_recovery_inventory_v4.json"
OFFICIAL_SOURCE_AVAILABILITY = SYSTEMIC / "r14_v14_city_usd_official_source_availability_v1.json"
PACKAGE_COMPLETENESS = SYSTEMIC / "r14_v14_city_usd_package_completeness_v3.json"
PACKAGE_COMPLETENESS_SMOKE = SYSTEMIC / "r14_v14_city_usd_package_completeness_cpu_smoke_v2.json"
SYSTEMIC_INVESTIGATION = SYSTEMIC / "r14_v14_systemic_investigation_completion_v2.json"
CANCELLATION = SYSTEMIC / "r14_v14_action01_operator_cancellation.json"
BLOCK_CONTROL_SMOKE = SYSTEMIC / "city_only_c3_collection_block_control_smoke_v3.json"
INTERRUPTED_ACTION_QUARANTINE = SYSTEMIC / "r14_v14_action01_interrupted_action_quarantine_audit_v3.json"
ACTION01_DIR = DISPATCH_ROOT / "runs" / "seed2026079725" / "g0t1" / "forced_returns" / "action_01"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file() or path.drive.upper() == "F:" or not path.is_relative_to(ROOT.resolve()):
        raise ValueError(f"required project-local artifact missing or invalid: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(rendered)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_text(path: Path, text: str) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _current_code() -> dict[str, dict[str, Any]]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.audit_t32_active_authority_consistency import C3_CURRENT_CODE

    return {name: _binding(path) for name, path in C3_CURRENT_CODE.items()}


def _validate() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    action00, strict, asset, inventory, official, package, package_smoke, investigation, cancellation, control_smoke, quarantine = _read(ACTION00), _read(ACTION00_STRICT), _read(ASSET_AUDIT), _read(ASSET_RECOVERY_INVENTORY), _read(OFFICIAL_SOURCE_AVAILABILITY), _read(PACKAGE_COMPLETENESS), _read(PACKAGE_COMPLETENESS_SMOKE), _read(SYSTEMIC_INVESTIGATION), _read(CANCELLATION), _read(BLOCK_CONTROL_SMOKE), _read(INTERRUPTED_ACTION_QUARANTINE)
    if action00.get("status") != "pass_c3_forced_return" or strict.get("gate_status") != "pass_city_only_c3_collection_block_action_strict_audit":
        raise ValueError("action-00 strict label is absent or invalid")
    if asset.get("gate_status") != "fail_city_usd_asset_resolution" or int(asset.get("distinct_unresolved_reference_count", 0)) <= 0:
        raise ValueError("asset-resolution failure is not established")
    inventory_checks = dict(inventory.get("checks") or {})
    if (
        inventory.get("gate_status") != "fail_city_asset_recovery_inventory_no_complete_local_source"
        or inventory_checks.get("all_missing_assets_absent_at_expected_active_and_mirror_paths") is not True
        or inventory_checks.get("no_local_candidate_source_in_authorized_c_or_e_search_roots") is not True
        or inventory_checks.get("f_drive_not_used") is not True
    ):
        raise ValueError("asset-recovery inventory is absent, stale, or not fail-closed")
    official_checks = dict(official.get("checks") or {})
    if (
        official.get("gate_status") != "fail_city_usd_official_source_incomplete"
        or int(official.get("asset_count", 0)) != 39
        or int(official.get("available_count", -1)) != 0
        or dict(official.get("http_status_counts") or {}) != {"404": 39}
        or official_checks.get("no_download_or_isaac_started") is not True
        or official_checks.get("f_drive_not_used") is not True
    ):
        raise ValueError("official-source availability evidence is absent or inconsistent")
    package_checks = dict(package.get("admission_checks") or {})
    if (
        package.get("gate_status") != "fail_city_usd_package_completeness"
        or int(dict(package.get("manifest") or {}).get("missing_path_count", -1)) != 27
        or int(dict(package.get("prior_runtime_resolution") or {}).get("missing_path_count", -1)) != 39
        or package_checks.get("all_manifest_entries_exist") is not False
        or package_checks.get("all_previously_unresolved_runtime_leaves_exist") is not False
        or package.get("isaac_started") is not False
        or package.get("long_rollout_started") is not False
    ):
        raise ValueError("package-completeness admission evidence is absent or inconsistent")
    if (
        package_smoke.get("gate_status") != "pass_city_usd_package_completeness_smoke"
        or any(value is not True for value in dict(package_smoke.get("checks") or {}).values())
        or package_smoke.get("isaac_started") is not False
        or package_smoke.get("long_rollout_started") is not False
    ):
        raise ValueError("package-completeness CPU smoke is absent or failed")
    if (
        investigation.get("investigation_complete") is not True
        or investigation.get("remaining_gate") != "fail_city_usd_asset_recovery_no_runtime_authorized"
        or any(value is not True for value in dict(investigation.get("checks") or {}).values())
        or any(value is not False for value in dict(investigation.get("permissions") or {}).values())
    ):
        raise ValueError("systemic investigation is incomplete or reauthorizes runtime")
    if cancellation.get("label_eligibility") is not False or (ACTION01_DIR / "c3_forced_return_result.json").exists() or (ACTION01_DIR / "c3_closed_loop_label.json").exists():
        raise ValueError("partial action-01 is not safely classified as unlabelled")
    if (
        control_smoke.get("gate_status") != "pass_city_only_c3_collection_block_control_smoke"
        or control_smoke.get("isaac_started") is not False
        or control_smoke.get("long_rollout_started") is not False
    ):
        raise ValueError("block-boundary control smoke is absent or failed")
    if (
        quarantine.get("gate_status") != "pass_city_only_c3_interrupted_action_quarantined_no_successor_authorized"
        or dict(quarantine.get("permissions") or {}).get("resume_partial_action") is not False
        or dict(quarantine.get("permissions") or {}).get("new_runtime_successor_authorized") is not False
    ):
        raise ValueError("interrupted action is not safely quarantined")
    return action00, asset, inventory, official, package, package_smoke, investigation, cancellation, control_smoke


def reconcile(output: Path) -> dict[str, Any]:
    if output.exists():
        raise ValueError(f"refusing to overwrite reconciliation artifact: {output}")
    action00, asset, inventory, official, package, package_smoke, investigation, cancellation, control_smoke = _validate()
    registry, status = _read(REGISTRY), _read(STATUS)
    code = _current_code()
    record = {
        "schema": "md_qd_swarm_t32_city_u500_r14_v14_first_block_authority_v1",
        "status": "blocked_city_usd_asset_resolution_after_action00",
        "within_city_only": True,
        "map_disjoint": False,
        "gradient_or_development_data": False,
        "dispatch": _binding(DISPATCH),
        "discovery": _binding(DISCOVERY),
        "strict_discovery_audit": _binding(STRICT_DISCOVERY),
        "replay_binding": _binding(REPLAY_BINDING),
        "action00_result": _binding(ACTION00),
        "action00_strict_audit": _binding(ACTION00_STRICT),
        "asset_resolution_audit": _binding(ASSET_AUDIT),
        "asset_recovery_inventory": _binding(ASSET_RECOVERY_INVENTORY),
        "official_source_availability": _binding(OFFICIAL_SOURCE_AVAILABILITY),
        "package_completeness": _binding(PACKAGE_COMPLETENESS),
        "package_completeness_smoke": _binding(PACKAGE_COMPLETENESS_SMOKE),
        "systemic_investigation": _binding(SYSTEMIC_INVESTIGATION),
        "action01_cancellation": _binding(CANCELLATION),
        "block_control_smoke": _binding(BLOCK_CONTROL_SMOKE),
        "action01_quarantine_audit": _binding(INTERRUPTED_ACTION_QUARANTINE),
        "permissions": {"isaac_rollout": False, "discovery_rerun": False, "action01_relaunch": False, "action02": False, "action03": False, "second_seed": False, "parallel_block": False, "formal_collection": False, "c3_training": False, "c4": False, "c5": False, "validation64": False, "blind128": False},
        "claim_boundary": "R14 action-00 is preserved strict forced-return evidence under the bound base-flight policy. City scene completeness failed: 39 reached USD references and 27 City manifest entries are absent, while neither local C/E recovery roots nor all 39 queried official 5.1 source endpoints contain the reached leaves. No R14 label is admitted to formal C3 data and no further rollout is authorized.",
    }
    active_execution = {"id": "city_u500_r14_v14_asset_resolution_blocked", "record": "city_only_c3_u500_r14_v14_first_block", "status": record["status"], "asset_resolution_audit": record["asset_resolution_audit"], "claim_boundary": record["claim_boundary"]}
    permission = dict(registry.get("current_permission") or {})
    permission.update({"c3_r14_v14_first_block_allowed": False, "c3_r14_v14_forced_actions_resume_allowed": False, "c3_collection_allowed": False, "formal_training_allowed": False, "c4_allowed": False, "c5_allowed": False, "validation64_allowed": False, "blind128_allowed": False, "c3_reason": "R14 action-00 completed strictly, but the persisted City runtime log fails the new USD asset-resolution gate. Action-01 was intentionally cancelled at U24 without a label. Restore and audit a complete City asset package before a new versioned fresh-seed intervention."})
    registry_authority = dict(registry.get("authority") or {})
    registry_authority.update({"active_document_authority": _binding(AUTHORITY), "active_execution_authority": _binding(ACTIVE_INDEX), "machine_contract": _binding(MACHINE)})
    registry["authority"] = registry_authority
    for section in ("frozen_code", "active_train_side_code"):
        updated = dict(registry.get(section) or {})
        updated.update(code)
        registry[section] = updated
    source_binding = dict(registry.get("c3_source_binding") or {})
    source_binding["current_code"] = code
    source_binding["city_u500_r14_v14_asset_resolution_block"] = {"asset_resolution_audit": _binding(ASSET_AUDIT), "asset_recovery_inventory": _binding(ASSET_RECOVERY_INVENTORY), "official_source_availability": _binding(OFFICIAL_SOURCE_AVAILABILITY), "package_completeness": _binding(PACKAGE_COMPLETENESS), "package_completeness_smoke": _binding(PACKAGE_COMPLETENESS_SMOKE), "systemic_investigation": _binding(SYSTEMIC_INVESTIGATION), "action01_cancellation": _binding(CANCELLATION), "block_control_smoke": _binding(BLOCK_CONTROL_SMOKE), "action01_quarantine_audit": _binding(INTERRUPTED_ACTION_QUARANTINE), "gate_status": "fail_city_usd_asset_resolution", "isaac_started": False, "long_rollout_started": False}
    registry["c3_source_binding"] = source_binding
    registry["city_only_c3_u500_r14_v14_first_block"] = record
    registry["active_c3_execution"] = active_execution
    registry["current_permission"] = permission
    _atomic_json(REGISTRY, registry)

    sources = dict(status.get("sources") or {})
    sources.update({"experiment_registry": _binding(REGISTRY), "active_document_authority": _binding(AUTHORITY), "active_execution_authority": _binding(ACTIVE_INDEX), "machine_contract": _binding(MACHINE), "city_u500_r14_v14_transfer_dispatch": _binding(DISPATCH), "city_u500_r14_v14_discovery": _binding(DISCOVERY), "city_u500_r14_v14_strict_discovery_audit": _binding(STRICT_DISCOVERY), "city_u500_r14_v14_replay_binding": _binding(REPLAY_BINDING), "city_u500_r14_v14_action00_result": _binding(ACTION00), "city_u500_r14_v14_action00_strict_audit": _binding(ACTION00_STRICT), "city_u500_r14_v14_asset_resolution_audit": _binding(ASSET_AUDIT), "city_u500_r14_v14_asset_recovery_inventory": _binding(ASSET_RECOVERY_INVENTORY), "city_u500_r14_v14_official_source_availability": _binding(OFFICIAL_SOURCE_AVAILABILITY), "city_u500_r14_v14_package_completeness": _binding(PACKAGE_COMPLETENESS), "city_u500_r14_v14_package_completeness_smoke": _binding(PACKAGE_COMPLETENESS_SMOKE), "city_u500_r14_v14_systemic_investigation": _binding(SYSTEMIC_INVESTIGATION), "city_u500_r14_v14_action01_cancellation": _binding(CANCELLATION), "city_u500_r14_v14_block_control_smoke": _binding(BLOCK_CONTROL_SMOKE), "city_u500_r14_v14_action01_quarantine_audit": _binding(INTERRUPTED_ACTION_QUARANTINE)})
    status["sources"] = sources
    status["machine_contract_sha256"] = _sha(MACHINE)
    status["current_permission"] = permission
    status["active_c3_execution"] = active_execution
    status_binding = dict(status.get("c3_source_binding") or {})
    status_binding.update({"current_code": code, "city_u500_r14_v14_asset_resolution_block": source_binding["city_u500_r14_v14_asset_resolution_block"], "registry_sha256": _sha(REGISTRY), "gate_status": "pass_c3_current_executor_source_binding", "isaac_started": False, "long_rollout_started": False})
    status["c3_source_binding"] = status_binding
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {"status": "city_u500_r14_v14_blocked_city_usd_asset_resolution", "evidence": "R14 action-00 passed strict forced-return audit, but City USD asset resolution failed: 39 reached USD leaves and 27 package-manifest paths are absent. Local C/E recovery roots and all 39 queried official 5.1 endpoints lack the reached leaves; action-01 is an unlabelled operator cancellation.", "next_gate": "obtain_complete_version_matched_official_city_package_then_static_geometry_impact_audit"}
    stages["city_u500_r14_v14_first_block"] = {"status": "blocked_city_usd_asset_resolution_after_action00", "job_id": "city_u500_r14_v14_transfer_seed2026079725_g0t1", "next_gate": "new_versioned_fresh_seed_intervention_after_asset_recovery"}
    status["stage_status"] = stages
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, "# T32 Current Status\n\nR14/V14 City U500 discovery and the G0T1 default forced action completed with strict action lineage. The CPU-only City USD asset-resolution audit found 39 unresolved referenced USD assets (1,551 runtime-log events), including foliage and props. The package-completeness admission then found 27 missing runtime-manifest entries, independently confirming that the distributed City package is not complete. The recovery inventory confirmed all 39 reached leaves are absent from the active package, supplied E: mirror, and authorised local C/E search roots. The official public Isaac 5.1 source also returned HTTP 404 for every one of the 39 version-matched leaf endpoints. The first non-default action was intentionally stopped at U24/500 and produced no label. All further Isaac rollout, collection, C3 training, C4/C5, validation and blind execution are blocked pending a complete version-matched official City package and a static geometry/collision/sensor/target impact audit. R14 action-00 remains preserved limited evidence only; it is not admitted to formal collection or training.\n")
    report = {"schema": "md_qd_swarm_t32_city_u500_r14_v14_asset_resolution_reconciliation_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "registry": _binding(REGISTRY), "status": _binding(STATUS), "status_markdown": _binding(STATUS_MD), "record": record, "asset_recovery_inventory": _binding(ASSET_RECOVERY_INVENTORY), "official_source_availability": _binding(OFFICIAL_SOURCE_AVAILABILITY), "package_completeness": _binding(PACKAGE_COMPLETENESS), "package_completeness_smoke": _binding(PACKAGE_COMPLETENESS_SMOKE), "systemic_investigation": _binding(SYSTEMIC_INVESTIGATION), "block_control_smoke": _binding(BLOCK_CONTROL_SMOKE), "action01_quarantine_audit": _binding(INTERRUPTED_ACTION_QUARANTINE), "current_code": code, "gate_status": "blocked_city_usd_asset_resolution", "isaac_started": False, "long_rollout_started": False, "claim_boundary": record["claim_boundary"]}
    _atomic_json(output.resolve(), report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = reconcile(args.output.resolve())
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": report["gate_status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
