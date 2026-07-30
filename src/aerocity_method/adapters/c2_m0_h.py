"""Machine gate for C2-specific historical pitfall controls."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aerocity_method.contracts.io import read_json_object, require_identifier

M0_H_SCHEMA_VERSION = "c2-m0-h-history-gate-v1"
STATUSES = frozenset({"PASS", "NOT_APPLICABLE", "OPEN", "FAIL"})


@dataclass(frozen=True, slots=True)
class HistoryGateCheck:
    pitfall_id: str
    status: str
    control: str
    falsifier: str
    evidence: tuple[str, ...]

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> HistoryGateCheck:
        expected = {"pitfall_id", "status", "control", "falsifier", "evidence"}
        if set(payload) != expected:
            raise ValueError("C2 M0-H check fields mismatch")
        return cls(
            pitfall_id=str(payload["pitfall_id"]),
            status=str(payload["status"]),
            control=str(payload["control"]),
            falsifier=str(payload["falsifier"]),
            evidence=tuple(str(path) for path in payload["evidence"]),
        )

    def validate(self) -> list[str]:
        errors: list[str] = []
        require_identifier(self.pitfall_id, "C2 M0-H pitfall_id")
        if self.status not in STATUSES:
            errors.append("INVALID_STATUS")
        if not self.control.strip():
            errors.append("CONTROL_MISSING")
        if not self.falsifier.strip():
            errors.append("FALSIFIER_MISSING")
        if not self.evidence or any(not path.strip() for path in self.evidence):
            errors.append("EVIDENCE_MISSING")
        return errors


def audit_c2_m0_h(root: Path, config_path: Path) -> dict[str, object]:
    root = root.resolve()
    config = read_json_object(config_path)
    errors: list[str] = []
    if config.get("schema_version") != M0_H_SCHEMA_VERSION:
        errors.append("SCHEMA_VERSION_MISMATCH")
    source_registry = str(config.get("source_registry", ""))
    registry_path = root / source_registry
    if not registry_path.is_file():
        errors.append("SOURCE_REGISTRY_MISSING")
    else:
        registry = read_json_object(registry_path)
        if not registry.get("root_cause_classes"):
            errors.append("SOURCE_REGISTRY_EMPTY")
    checks = tuple(HistoryGateCheck.from_dict(row) for row in config.get("checks", ()))
    if not checks:
        errors.append("CHECKS_EMPTY")
    identifiers = [check.pitfall_id for check in checks]
    if len(identifiers) != len(set(identifiers)):
        errors.append("DUPLICATE_PITFALL_ID")
    rows: list[dict[str, object]] = []
    for check in checks:
        check_errors = check.validate()
        missing_evidence = [path for path in check.evidence if not (root / path).is_file()]
        if missing_evidence:
            check_errors.append("EVIDENCE_PATH_MISSING")
        row_status = "PASS" if not check_errors else "FAIL"
        rows.append(
            {
                "pitfall_id": check.pitfall_id,
                "declared_status": check.status,
                "status": row_status,
                "errors": sorted(set(check_errors)),
                "evidence": list(check.evidence),
            }
        )
        errors.extend(f"{check.pitfall_id}:{error}" for error in check_errors)
        if check.status in {"OPEN", "FAIL"}:
            errors.append(f"{check.pitfall_id}:DECLARED_{check.status}")
    source_hash = (
        hashlib.sha256(registry_path.read_bytes()).hexdigest()
        if registry_path.is_file()
        else None
    )
    return {
        "schema_version": M0_H_SCHEMA_VERSION,
        "status": "PASS" if not errors else "NOT_READY",
        "source_registry": source_registry,
        "source_registry_sha256": source_hash,
        "check_count": len(rows),
        "checks": rows,
        "errors": sorted(set(errors)),
        "claim_limit": (
            "Historical-control gate only; it does not establish C2 task validity, "
            "method performance, QD/RL benefit or overlay safety."
        ),
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Audit C2 historical pitfall controls")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_c2_m0_h(args.root, args.config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": report["status"], "check_count": report["check_count"]}))
    return 0 if report["status"] == "PASS" else 8


if __name__ == "__main__":
    raise SystemExit(main())
