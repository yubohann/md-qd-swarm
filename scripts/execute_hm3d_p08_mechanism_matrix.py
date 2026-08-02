"""Audit execution coverage of the HM3D P08 mechanism matrix.

The P08 pilot is real camera-free Isaac evidence, but it is intentionally
small.  This script makes the distinction explicit: it records which matrix
branches have executable evidence and refuses to call missing branches a
formal mechanism result.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from aerocity_method.contracts.io import canonical_sha256, read_json_object, write_json_atomic

_EXPECTED_EVIDENCE = {
    "masked_discrete_sac": ("selector", "vanilla_masked_sac"),
    "masked_discrete_sac_plus_duration": ("selector", "vanilla_masked_sac"),
    "masked_discrete_sac_plus_recurrent_history": None,
    "rb_sf_sac_public_features": ("selector", "rb_sf_sac"),
    "rb_sf_sac_plus_realised_qd": ("qd", "realised_descriptor_archive"),
    "rb_sf_sac_plus_realised_qd_plus_receipt_gated_rfg": ("rfg", "context_gate"),
}


def _pilot_is_valid(pilot: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    if pilot.get("status") != "P08_MECHANISM_PILOT_COMPLETE_NOT_FORMAL_RESULT":
        reasons.append("P08_PILOT_STATUS_INVALID")
    if pilot.get("formal_result") is not False:
        reasons.append("P08_PILOT_MUST_NOT_BE_FORMAL_RESULT")
    if pilot.get("sensor_profile") != "sparse_range_3d_camera_free":
        reasons.append("P08_PILOT_SENSOR_PROFILE_INVALID")
    if int(pilot.get("episode_count", 0)) < 3:
        reasons.append("P08_PILOT_NEEDS_AT_LEAST_THREE_REAL_RECEIPTS")
    return reasons


def _evidence_at(payload: dict[str, Any], path: tuple[str, ...]) -> Any:
    current: Any = payload
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def audit_p08_execution(
    pilot: dict[str, Any], mechanism_matrix: dict[str, Any]
) -> dict[str, Any]:
    reasons = _pilot_is_valid(pilot)
    if mechanism_matrix.get("status") != "NOT_FORMAL_RESULT":
        reasons.append("MECHANISM_MATRIX_MUST_REMAIN_NOT_FORMAL_RESULT")
    chain = mechanism_matrix.get("adjacent_ablation_chain")
    if not isinstance(chain, list) or not chain:
        reasons.append("ADJACENT_ABLATION_CHAIN_MISSING")
        chain = []

    rows: list[dict[str, Any]] = []
    for branch in chain:
        if not isinstance(branch, str):
            reasons.append("ADJACENT_ABLATION_BRANCH_INVALID")
            continue
        path = _EXPECTED_EVIDENCE.get(branch)
        evidence = None if path is None else _evidence_at(pilot, path)
        if path is None:
            status = "NOT_IMPLEMENTED"
            reason = "NO_RECURRENT_HISTORY_SELECTOR_IMPLEMENTATION"
        elif evidence is None:
            status = "MISSING_EVIDENCE"
            reason = "PILOT_OUTPUT_DOES_NOT_CONTAIN_REQUIRED_BRANCH"
        elif branch.endswith("receipt_gated_rfg"):
            # A gate decision is useful contract evidence, but exploration
            # receipts must never be relabeled as FragmentReceipt records.
            status = "GATE_ONLY_NO_FRAGMENT_RECEIPT"
            reason = "REAL_FRAGMENT_RECEIPTS_REQUIRED_FOR_RFG_CREDIT"
        elif branch == "masked_discrete_sac_plus_duration":
            status = "SHARED_DURATION_DIAGNOSTIC"
            reason = "DURATION_IS_SHARED_BY_CURRENT_SELECTOR_KERNEL_NOT_ISOLATED"
        else:
            status = "PILOT_EVIDENCE_AVAILABLE"
            reason = None
        row: dict[str, Any] = {
            "branch": branch,
            "status": status,
            "reason": reason,
            "evidence_hash": None if evidence is None else canonical_sha256(evidence),
        }
        rows.append(row)
        if status in {"NOT_IMPLEMENTED", "MISSING_EVIDENCE", "GATE_ONLY_NO_FRAGMENT_RECEIPT"}:
            reasons.append(f"{branch.upper()}_{status}")

    complete = not reasons
    execution_status = (
        "P08_MECHANISM_MATRIX_COMPLETE_NOT_FORMAL_RESULT"
        if complete
        else "P08_MECHANISM_MATRIX_NOT_COMPLETE"
    )
    return {
        "schema_version": "hm3d-p08-mechanism-matrix-execution-v1",
        "status": execution_status,
        "execution_status": execution_status,
        "formal_result": False,
        "pilot_scope": "one HM3D development scene, three real camera-free P07 ledgers",
        "pilot_hash": canonical_sha256(pilot),
        "mechanism_matrix_hash": canonical_sha256(mechanism_matrix),
        "branches": rows,
        "reasons": reasons,
        "claim_limit": (
            "No formal mechanism ranking, generalisation claim, or P09 freeze is allowed "
            "from this audit."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", required=True, type=Path)
    parser.add_argument("--mechanism-matrix", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    payload = audit_p08_execution(
        read_json_object(args.pilot), read_json_object(args.mechanism_matrix)
    )
    write_json_atomic(args.output, payload)
    print(payload["status"])
    return 0 if payload["status"] == "P08_MECHANISM_MATRIX_COMPLETE_NOT_FORMAL_RESULT" else 2


if __name__ == "__main__":
    raise SystemExit(main())

