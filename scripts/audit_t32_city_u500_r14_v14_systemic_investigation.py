"""Close the CPU-only R14/V14 systemic investigation without authorising Isaac.

The audit distinguishes a confirmed scene-package defect from unrelated
candidate, route, authority, and cancellation defects.  A successful audit
means the diagnosis is internally bound; its gate deliberately remains blocked
until a complete official City package and static impact audit exist.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEBUG = ROOT / "debug" / "t32_c3_systemic_root_cause_20260714"
R14_DEBUG = ROOT / "debug" / "t32_c3_candidate_contract_r14_v14_20260714"
R13_DEBUG = ROOT / "debug" / "t32_c3_candidate_contract_r13_20260714"
DISPATCH_ROOT = ROOT / "paper_notes" / "t32_city_only_c3_collection_dispatch_cityslate_20260714_r14_v14_u500_r3"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"required artifact missing: {path}")
    return {"path": str(path.resolve()), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable audit artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False, dir=path.parent) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.drive.upper() == "F:" or not output.is_relative_to(ROOT.resolve()):
        parser.error("output must be project-local and never on F:")

    files = {
        "asset_resolution": DEBUG / "r14_v14_action00_city_usd_asset_resolution_audit.json",
        "asset_recovery_inventory": DEBUG / "r14_v14_city_asset_recovery_inventory_v3.json",
        "action00_strict": R14_DEBUG / "first_block_resume_execution_v4" / "city_only_c3_city_u500_r14_v14_transfer_seed2026079725_g0t1_action00_strict_audit_v1.json",
        "candidate_contract": R13_DEBUG / "v14_candidate_contract_cpu_audit.json",
        "boundary_stop_smoke": DEBUG / "city_only_c3_collection_block_control_smoke_v3.json",
        "action01_quarantine": DEBUG / "r14_v14_action01_interrupted_action_quarantine_audit_v3.json",
        "authority": DEBUG / "active_authority_consistency_after_systemic_closure_v10.json",
        "plan_contract": DEBUG / "active_plan_contract_after_systemic_closure_v10.json",
        "reconciliation": DEBUG / "r14_v14_asset_resolution_authority_reconciliation_v8.json",
        "action01_cancellation": DEBUG / "r14_v14_action01_operator_cancellation.json",
    }
    payloads = {name: _read(path) for name, path in files.items()}
    inventory_checks = dict(payloads["asset_recovery_inventory"].get("checks") or {})
    action01_dir = DISPATCH_ROOT / "runs" / "seed2026079725" / "g0t1" / "forced_returns" / "action_01"
    checks = {
        "asset_failure_observed": payloads["asset_resolution"].get("gate_status") == "fail_city_usd_asset_resolution"
        and int(payloads["asset_resolution"].get("missing_asset_event_count", 0)) == 1551
        and int(payloads["asset_resolution"].get("distinct_unresolved_reference_count", 0)) == 517,
        "no_complete_local_recovery_source": payloads["asset_recovery_inventory"].get("gate_status")
        == "fail_city_asset_recovery_inventory_no_complete_local_source"
        and inventory_checks.get("all_missing_assets_absent_at_expected_active_and_mirror_paths") is True
        and inventory_checks.get("no_local_candidate_source_in_authorized_c_or_e_search_roots") is True
        and inventory_checks.get("f_drive_not_used") is True,
        "route_and_action_bridge_passed": payloads["action00_strict"].get("gate_status")
        == "pass_city_only_c3_collection_block_action_strict_audit",
        "v14_candidate_contract_passed_cpu_only": payloads["candidate_contract"].get("gate_status")
        == "pass_city_u500_v14_candidate_contract_cpu_only",
        "cancellation_boundary_remediation_passed": payloads["boundary_stop_smoke"].get("gate_status")
        == "pass_city_only_c3_collection_block_control_smoke",
        "partial_action_quarantined": payloads["action01_quarantine"].get("gate_status")
        == "pass_city_only_c3_interrupted_action_quarantined_no_successor_authorized"
        and not (action01_dir / "c3_forced_return_result.json").exists()
        and not (action01_dir / "c3_closed_loop_label.json").exists(),
        "current_authority_passed": payloads["authority"].get("gate_status") == "pass_active_authority_consistency"
        and payloads["authority"].get("check_count") == 54,
        "current_plan_contract_passed": payloads["plan_contract"].get("gate_status") == "pass_active_authority_consistency"
        and payloads["plan_contract"].get("check_count") == 54,
        "reconciliation_preserves_block": payloads["reconciliation"].get("gate_status") == "blocked_city_usd_asset_resolution",
    }
    report = {
        "schema": "md_qd_swarm_t32_city_u500_r14_v14_systemic_investigation_v1",
        "entrypoint": _binding(Path(__file__)),
        "artifacts": {name: _binding(path) for name, path in files.items()},
        "checks": checks,
        "investigation_complete": all(checks.values()),
        "confirmed_root_cause": (
            "The active and supplied mirror Rivermark City asset packages are incomplete. "
            "No authorised local C/E source can recover the 39 missing leaves; a complete official package "
            "and static impact audit are required before a new versioned fresh-seed block."
        ),
        "eliminated_as_current_root_cause": [
            "forced action/route override",
            "V14 opportunity endpoint/source collapse",
            "C1b scope ambiguity",
            "unsafe cancellation handling",
            "active authority or plan drift",
        ],
        "remaining_gate": "fail_city_usd_asset_recovery_no_runtime_authorized",
        "permissions": {
            "isaac_rollout": False,
            "resume_r14_action01": False,
            "r14_new_action": False,
            "collection": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
            "validation64": False,
            "blind128": False,
        },
        "required_next_step": (
            "Acquire a complete, version-matched official package outside F:, bind a new versioned asset root, "
            "run static geometry/collision/sensor/target/route impact audits, and only then consider a fresh-seed "
            "scoped authorization."
        ),
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "CPU-only diagnosis closure; not an Isaac rollout, collection, training, RL, QD, validation or blind result.",
    }
    _write_new(output, report)
    print(json.dumps({"output": str(output), "investigation_complete": report["investigation_complete"], "gate_status": report["remaining_gate"]}, indent=2))
    return 0 if report["investigation_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
