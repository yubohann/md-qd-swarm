"""Audit whether a C3 discovery failure was classified from execution evidence."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any


SCHEMA = "md_qd_swarm_t32_c3_discovery_failure_classification_audit_v1"


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        temporary = Path(handle.name)
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _expected_failure_class(result: dict[str, Any], gate: dict[str, Any]) -> str:
    status = str(gate.get("gate_status") or "").strip().lower()
    if (
        int(result.get("execution_returncode", 0)) != 0
        or status in {"", "fail", "error", "not_started"}
        or str(gate.get("error") or "").strip()
        or str(gate.get("traceback") or "").strip()
    ):
        return "execution_failure"
    return "candidate_set_coverage_failure"


def run(result_path: Path, gate_path: Path, output: Path) -> dict[str, Any]:
    result, gate = _read(result_path), _read(gate_path)
    expected = _expected_failure_class(result, gate)
    recorded = str(result.get("failure_class") or "")
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass_c3_discovery_failure_classification_audit",
        "discovery_result": {"path": str(result_path.resolve()), "sha256": _sha(result_path)},
        "e8g_gate": {"path": str(gate_path.resolve()), "sha256": _sha(gate_path)},
        "recorded_failure_class": recorded,
        "expected_failure_class": expected,
        "classification_matches": recorded == expected,
        "reclassification_required": recorded != expected,
        "e8g_gate_status": str(gate.get("gate_status") or ""),
        "e8g_error": str(gate.get("error") or ""),
        "claim_boundary": "This corrects failure taxonomy only. It does not modify the source artifact or produce CandidateSet, return-label, RL, QD, or performance evidence.",
    }
    _write(output.resolve(), payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discovery-result", type=Path, required=True)
    parser.add_argument("--e8g-gate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.discovery_result.resolve(), args.e8g_gate.resolve(), args.output)
    print(json.dumps({"gate_status": result["gate_status"], "expected_failure_class": result["expected_failure_class"], "reclassification_required": result["reclassification_required"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
