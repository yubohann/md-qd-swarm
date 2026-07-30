"""Audit the local fail-closed C2 overlay action-schema witness."""

# ruff: noqa: E402, I001

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.adapters.c2_overlay import (
    AppliedRouteReceipt,
    C2_OVERLAY_SCHEMA_VERSION,
    DecisionSnapshot,
    issue_overlay_action,
    validate_route_receipt,
)
from aerocity_method.contracts.io import read_json_object, write_json_atomic


CONFIG_SCHEMA_VERSION = "c2-overlay-schema-audit-config-v1"
REPORT_SCHEMA_VERSION = "c2-overlay-schema-audit-v1"


def audit_c2_overlay_schema(config_path: Path) -> dict[str, Any]:
    config = read_json_object(config_path)
    errors: list[str] = []
    expected = {"schema_version", "snapshot", "selection", "applied_receipt", "claim_limit"}
    if set(config) != expected:
        errors.append("CONFIG_FIELDS_MISMATCH")
    if config.get("schema_version") != CONFIG_SCHEMA_VERSION:
        errors.append("CONFIG_SCHEMA_VERSION_MISMATCH")
    snapshot: DecisionSnapshot | None = None
    action = None
    receipt: AppliedRouteReceipt | None = None
    try:
        raw_snapshot = config.get("snapshot")
        if not isinstance(raw_snapshot, dict):
            raise ValueError("snapshot must be an object")
        snapshot = DecisionSnapshot.from_dict(raw_snapshot)
        raw_selection = config.get("selection")
        if not isinstance(raw_selection, dict) or set(raw_selection) != {
            "action_id", "candidate_id", "token_id", "requested_at"
        }:
            raise ValueError("selection fields mismatch")
        action = issue_overlay_action(snapshot, **raw_selection)
        raw_receipt = config.get("applied_receipt")
        if not isinstance(raw_receipt, dict):
            raise ValueError("applied_receipt must be an object")
        receipt = AppliedRouteReceipt.from_dict(
            {
                "schema_version": C2_OVERLAY_SCHEMA_VERSION,
                "snapshot_id": snapshot.snapshot_id,
                "action_id": action.action_id,
                "token_id": action.token_id,
                "candidate_id": action.candidate_id,
                "candidate_manifest_hash": snapshot.candidate_manifest_hash,
                "trajectory_owner": snapshot.trajectory_owner,
                **raw_receipt,
            }
        )
        validate_route_receipt(snapshot, action, receipt)
    except (TypeError, ValueError) as exc:
        errors.append(f"SCHEMA_WITNESS_INVALID:{type(exc).__name__}")
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "status": "PASS" if not errors else "NOT_READY",
        "admission_status": "SCHEMA_ONLY",
        "errors": sorted(set(errors)),
        "snapshot_id": None if snapshot is None else snapshot.snapshot_id,
        "action_id": None if action is None else action.action_id,
        "receipt_id": None if receipt is None else receipt.receipt_id,
        "enforced_properties": [
            "DecisionSnapshot contains existing candidate IDs and a boolean legal mask",
            "method action selects exactly one existing legal candidate ID",
            "raw B-spline fields are rejected by exact action parsing",
            "candidate manifest and legal-mask hashes bind snapshot to action",
            "one c2-overlay trajectory owner binds action to applied-route receipt",
        ],
        "claim_limit": config.get("claim_limit"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit C2 overlay action schema")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "external" / "c2_overlay_schema.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            ROOT
            / "reports"
            / "benchmark-qualification"
            / "c2"
            / "overlay-schema-audit-v1.json"
        ),
    )
    args = parser.parse_args()
    report = audit_c2_overlay_schema(args.config)
    output = args.output if args.output.is_absolute() else ROOT / args.output
    write_json_atomic(output, report)
    print(json.dumps({"status": report["status"], "admission": report["admission_status"]}))
    return 0 if report["status"] == "PASS" else 8


if __name__ == "__main__":
    raise SystemExit(main())
