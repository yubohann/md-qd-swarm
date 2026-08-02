"""Run/admit the HM3D P07 exploration smoke matrix from real runtime evidence.

This script intentionally does not synthesize a result when Isaac/HM3D evidence
is missing.  It writes a small machine-readable refusal so automation can keep
moving without confusing protocol readiness with formal results.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from aerocity_method.contracts.io import canonical_sha256, read_json_object, write_json_atomic

REQUIRED_EVIDENCE = (
    "hm3d_license_record",
    "asset_manifest_with_scene_hashes",
    "isaac_runtime_identity",
    "glb_to_usd_conversion_manifest",
    "aba_reset_audit",
    "flight_space_esdf_audit",
    "h15_sensor_pilot",
    "communication_contract",
    "scene_level_split",
)
FORBIDDEN_PATH_TOKENS = ("aerocity-bench",)


def _contains_forbidden_path(payload: Any) -> bool:
    if isinstance(payload, str):
        normalized = payload.replace("\\", "/").casefold()
        return any(token in normalized for token in FORBIDDEN_PATH_TOKENS)
    if isinstance(payload, dict):
        return any(_contains_forbidden_path(value) for value in payload.values())
    if isinstance(payload, list | tuple):
        return any(_contains_forbidden_path(value) for value in payload)
    return False


def audit_runtime_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    missing = [key for key in REQUIRED_EVIDENCE if key not in evidence]
    reasons: list[str] = []
    if missing:
        reasons.append("MISSING_REQUIRED_RUNTIME_EVIDENCE")
    runtime = evidence.get("isaac_runtime_identity", {})
    if not isinstance(runtime, dict) or runtime.get("runtime_type") != "isaac_hm3d_real":
        reasons.append("RUNTIME_IDENTITY_NOT_REAL_ISAAC_HM3D")
    if evidence.get("synthetic") is True or evidence.get("mock") is True:
        reasons.append("SYNTHETIC_OR_MOCK_EVIDENCE_FORBIDDEN")
    if _contains_forbidden_path(evidence):
        reasons.append("AEROCITYBENCH_PATH_FORBIDDEN")
    denominators = evidence.get("failure_denominators", {})
    if not isinstance(denominators, dict) or denominators.get("complete") is not True:
        reasons.append("INCOMPLETE_FAILURE_DENOMINATORS")
    return {
        "schema_version": "hm3d-p07-exploration-smoke-admission-v1",
        "status": "READY_TO_RUN_P07_EXPLORATION_SMOKE" if not reasons else "RUNTIME_NOT_READY",
        "missing": missing,
        "reasons": reasons,
        "evidence_hash": canonical_sha256(evidence),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--runtime-evidence", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    protocol = read_json_object(args.protocol)
    evidence = read_json_object(args.runtime_evidence)
    audit = audit_runtime_evidence(evidence)
    payload = {
        "protocol_hash": canonical_sha256(protocol),
        "runtime_evidence_audit": audit,
        "formal_result": False,
        "next_action": (
            "run_common_protocol_p07_matrix"
            if audit["status"] == "READY_TO_RUN_P07_EXPLORATION_SMOKE"
            else "collect_missing_runtime_evidence"
        ),
    }
    write_json_atomic(args.output, payload)
    return 0 if audit["status"] == "READY_TO_RUN_P07_EXPLORATION_SMOKE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
