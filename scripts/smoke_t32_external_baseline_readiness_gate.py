"""Fail-closed smoke tests for the external-adapter readiness gate.

This script never launches Isaac, Brax, a native external environment, or
training. It tests the schema boundary that separates a real public-only T32
adapter action from model/import/public-input preflights.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
AUDIT_SCRIPT = ROOT / "scripts" / "audit_t32_external_baseline_readiness.py"
DEFAULT_ARTIFACT = (
    ROOT
    / "paper_notes"
    / "t32_external_baseline_readiness_20260711e"
    / "external_baseline_readiness.json"
)


def _load_audit_module() -> Any:
    spec = importlib.util.spec_from_file_location("t32_external_readiness_audit", AUDIT_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import audit script: {AUDIT_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact",
        type=Path,
        default=DEFAULT_ARTIFACT,
        help="A readiness artifact produced by audit_t32_external_baseline_readiness.py.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    module = _load_audit_module()
    checks: dict[str, bool] = {}

    try:
        module._parse_adapter_execution_specs(["SAREnv=forbidden.json"])
    except ValueError:
        checks["sarenv_policy_adapter_rejected"] = True
    else:
        checks["sarenv_policy_adapter_rejected"] = False

    malformed_passed, malformed_errors = module._validate_adapter_execution_smoke(
        {},
        method="MARVEL",
        machine_contract_sha256="not-a-contract-hash",
        expected_preflight_sha256="not-a-preflight-hash",
        source_authenticity_ready=False,
    )
    checks["malformed_adapter_execution_artifact_rejected"] = (
        not malformed_passed and bool(malformed_errors)
    )

    malformed_provenance_passed, malformed_provenance_errors = (
        module._validate_marvel_source_provenance({})
    )
    checks["malformed_marvel_source_provenance_rejected"] = (
        not malformed_provenance_passed and bool(malformed_provenance_errors)
    )

    artifact_path = args.artifact if args.artifact.is_absolute() else ROOT / args.artifact
    artifact = _read_json(artifact_path)
    rows = {
        str(row.get("method")): row
        for row in (artifact.get("methods") or [])
        if isinstance(row, dict)
    }
    checks["artifact_has_no_consistency_errors"] = artifact.get("consistency_errors") == []
    checks["adapter_gate_is_blocked_without_implementation"] = (
        (artifact.get("executable_t32_adapter_smoke_gate") or {}).get("status")
        == "blocked_no_executable_external_t32_adapter_smoke"
    )
    checks["no_external_adapter_smoke_claimed"] = (
        int(artifact.get("executable_t32_adapter_smoke_ready_method_count", -1)) == 0
    )
    checks["no_formal_external_row_claimed"] = int(artifact.get("formal_ready_method_count", -1)) == 0
    checks["sarenv_only_neutral_interface_ready"] = (
        rows.get("SAREnv", {}).get("neutral_control_interface_smoke_ready") is True
        and rows.get("SAREnv", {}).get("formal_rows_ready") is False
        and rows.get("SAREnv", {}).get("permitted_current_use")
        == "neutral realism/metric control, not a policy baseline"
    )
    checks["marvel_cpu_preflight_not_adapter_execution"] = (
        rows.get("MARVEL", {}).get("model_cpu_preflight_ready") is True
        and rows.get("MARVEL", {}).get("executable_t32_adapter_smoke_ready") is False
    )
    marvel_provenance = artifact.get("marvel_source_provenance_artifact") or {}
    if marvel_provenance.get("path") is not None:
        checks["marvel_local_source_divergence_not_promoted"] = (
            marvel_provenance.get("valid") is True
            and marvel_provenance.get("source_authenticity_ready") is False
            and rows.get("MARVEL", {}).get("source_authenticity_ready") is False
            and rows.get("MARVEL", {}).get("formal_rows_ready") is False
        )
    else:
        checks["marvel_provenance_absence_not_promoted"] = (
            rows.get("MARVEL", {}).get("source_authenticity_ready") is False
            and rows.get("MARVEL", {}).get("formal_rows_ready") is False
        )
    checks["dare_prerequisite_not_algorithm_failure"] = (
        rows.get("DARE", {}).get("model_preflight_failure_class")
        == "execution_prerequisite_missing"
    )
    checks["qdac_reference_not_direct_baseline"] = (
        rows.get("QDAC", {}).get("fidelity_class") == "reference"
        and rows.get("QDAC", {}).get("formal_rows_ready") is False
    )

    passed = all(checks.values())
    print(
        json.dumps(
            {
                "artifact": str(artifact_path),
                "checks": checks,
                "passed": passed,
                "scope": "CPU-only contract smoke; no external model, environment, T32 rollout or formal row executed.",
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
