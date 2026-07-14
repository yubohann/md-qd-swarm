#!/usr/bin/env python3
"""CPU-only executor smoke for the completed, immutable V10 recovery pilot."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_t32_c3_forced_return_label as forced


DEFAULT_ROOT = (
    ROOT
    / "paper_notes"
    / "t32_rivermark_city_recovery_v10_20260713"
    / "execution_bundle_r4"
)
SCHEMA = "md_qd_swarm_t32_c3_recovery_post_pilot_executor_smoke_v1"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _binding(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
        "sha256": _sha(path),
        "size_bytes": path.stat().st_size,
    }


def _expect_label_failure(payload: dict[str, Any], expected: str) -> bool:
    try:
        forced.validate_label_payload(payload)
    except forced.ForcedReturnError as exc:
        if expected not in str(exc):
            raise AssertionError(f"expected {expected!r}, got {exc!r}") from exc
        return True
    raise AssertionError(f"expected fail-closed label error containing {expected!r}")


def run(recovery_root: Path, output: Path) -> dict[str, Any]:
    root = recovery_root.resolve()
    if not root.is_relative_to(ROOT.resolve()) or root.drive.lower() == "f:":
        raise ValueError("recovery root must be a writable-project artifact root, never F drive")
    dispatch_path = root / "c3_rivermark_city_recovery_dispatch_manifest.json"
    snapshot_path = root / "experiment_registry_at_recovery_dispatch_snapshot.json"
    source_audit_path = root / "rivermark_city_recovery_source_binding_reconciliation_audit.json"
    prior_smoke_path = root / "c3_rivermark_city_recovery_executor_contract_smoke.json"
    pilot_path = root / "c3_bounded_paired_pilot_audit.json"
    dispatch = _read(dispatch_path)
    snapshot = _read(snapshot_path)
    source_audit = _read(source_audit_path)
    prior_smoke = _read(prior_smoke_path)
    pilot = _read(pilot_path)
    checks: dict[str, bool] = {
        "immutable_dispatch_payload": bool(dispatch.get("payload_sha256")),
        "dispatch_launch_registry_snapshot": _sha(snapshot_path)
        == str(dict(dispatch.get("experiment_registry") or {}).get("sha256") or ""),
        "prior_command_smoke_cpu_only": prior_smoke.get("gate_status")
        == "pass_rivermark_city_recovery_executor_contract_smoke"
        and prior_smoke.get("isaac_started") is False
        and prior_smoke.get("long_rollout_started") is False,
        "current_source_binding": source_audit.get("gate_status")
        == "pass_rivermark_city_recovery_current_executor_source_binding"
        and source_audit.get("isaac_started") is False
        and source_audit.get("long_rollout_started") is False,
        "paired_pilot_gate": pilot.get("gate_status") == "pass_bounded_c3_paired_pilot"
        and pilot.get("strict_execution_and_label_chain_pass") is True
        and pilot.get("nondefault_return_difference_observed") is True
        and pilot.get("next_gate")
        == "eligible_for_c3_collection_scale_review_not_training_ready",
        "paired_pilot_dispatch": str(dict(pilot.get("dispatch_manifest") or {}).get("sha256") or "")
        == _sha(dispatch_path),
    }
    expected_roles = [
        "heuristic_default",
        "runtime_opportunity",
        "runtime_opportunity",
        "f9_hard_negative",
    ]
    label_rows: list[dict[str, Any]] = []
    cells = [dict(row) for row in list(pilot.get("cells") or [])]
    checks["paired_cells_complete"] = {
        str(row.get("scenario_cell_id") or "") for row in cells
    } == {"G0T1", "G1T1"}
    checks["all_eight_labels_strict"] = True
    checks["all_eight_results_executed"] = True
    checks["all_eight_zero_qd_f6_weights"] = True
    for cell in cells:
        actions = [dict(row) for row in list(cell.get("actions") or [])]
        if [str(row.get("role") or "") for row in actions] != expected_roles:
            checks["all_eight_labels_strict"] = False
            continue
        for action in actions:
            label_path = Path(str(dict(action.get("label") or {}).get("path") or ""))
            result_path = Path(str(dict(action.get("result") or {}).get("path") or ""))
            if not label_path.is_file() or not result_path.is_file():
                checks["all_eight_labels_strict"] = False
                checks["all_eight_results_executed"] = False
                continue
            label = _read(label_path)
            result = _read(result_path)
            try:
                forced.validate_label_payload(label)
            except forced.ForcedReturnError:
                checks["all_eight_labels_strict"] = False
            label_rows.append(label)
            metrics = dict(result.get("rollout_metrics") or {})
            checks["all_eight_results_executed"] &= (
                result.get("status") == "pass_c3_forced_return"
                and metrics.get("route_executed") is True
                and result.get("hidden_leakage") is False
                and bool(result.get("route_hash"))
                and bool(result.get("executed_route_hash"))
                and all(bool(value) for value in dict(result.get("activation_checks") or {}).values())
            )
            weights = dict(label.get("return_weights") or {})
            checks["all_eight_zero_qd_f6_weights"] &= (
                float(weights.get("qd_score", -1.0)) == 0.0
                and float(weights.get("duplicate_coverage", -1.0)) == 0.0
            )
    checks["all_eight_labels_strict"] &= len(label_rows) == 8
    if label_rows:
        missing_route = copy.deepcopy(label_rows[0])
        missing_route["executed_route_hash"] = ""
        qd_leak = copy.deepcopy(label_rows[0])
        qd_leak["return_weights"]["qd_score"] = 1.0
        checks["missing_route_rejected"] = _expect_label_failure(
            missing_route, "lacks route/executed-route"
        )
        checks["nonzero_qd_weight_rejected"] = _expect_label_failure(
            qd_leak, "nonzero return weight"
        )
    else:
        checks["missing_route_rejected"] = False
        checks["nonzero_qd_weight_rejected"] = False
    failed = sorted(name for name, passed in checks.items() if passed is not True)
    artifact = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "passed": not failed,
        "gate_status": (
            "pass_c3_recovery_post_pilot_executor_contract_smoke"
            if not failed
            else "fail_c3_recovery_post_pilot_executor_contract_smoke"
        ),
        "failed_checks": failed,
        "checks": checks,
        "bindings": {
            "dispatch": _binding(dispatch_path),
            "dispatch_time_registry_snapshot": _binding(snapshot_path),
            "prior_executor_smoke": _binding(prior_smoke_path),
            "source_binding_audit": _binding(source_audit_path),
            "paired_pilot_audit": _binding(pilot_path),
            "forced_return_runner": _binding(Path(forced.__file__).resolve()),
            "entrypoint": _binding(Path(__file__).resolve()),
        },
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": (
            "CPU-only verification of the completed V10 executor/label chain. It does not rerun a "
            "pilot, launch Isaac, create collection rows, train C3, establish RL/QD performance, or "
            "open validation/blind data."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recovery-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.recovery_root / "c3_recovery_post_pilot_executor_contract_smoke.json"
    artifact = run(args.recovery_root, output.resolve())
    print(json.dumps({
        "output": str(output.resolve()),
        "gate_status": artifact["gate_status"],
        "failed_checks": artifact["failed_checks"],
    }, indent=2))
    return 0 if artifact["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
