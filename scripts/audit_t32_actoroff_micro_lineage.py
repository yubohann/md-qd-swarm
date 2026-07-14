"""Fail-closed lineage audit for non-legacy train-side actor-off micro rows.

This is deliberately an execution-contract audit.  A failing route lineage is
an implementation/candidate-set failure, never negative evidence about RL.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from t32_actoroff_lineage_contract import (
    REQUIRED_CONTEXTS,
    REQUIRED_LINEAGE_FIELDS,
    normalize_trace_item,
    physical_lineage_complete,
    valid_decision_update_index,
)


REQUIRED_FIELDS = (
    *REQUIRED_LINEAGE_FIELDS,
    "physical_control_handoff_applied",
    "physical_control_response_observed",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _audit_row(row_dir: Path) -> dict[str, Any]:
    gate_path = row_dir / "gate_decision.json"
    if not gate_path.is_file():
        return {
            "row_dir": str(row_dir),
            "gate_path": str(gate_path),
            "execution_ready": False,
            "failure_kind": "execution_failure_missing_gate",
            "trace": [],
        }
    payload = _read_json(gate_path)
    reports = list(payload.get("candidate_action_decision_reports") or [])
    trace: list[dict[str, Any]] = []
    for report in reports:
        if not isinstance(report, dict):
            continue
        item = normalize_trace_item(report)
        item["route_failure_reason"] = str(
            (report.get("route_execution_evidence") or {}).get("failure_reason", "")
        )
        item["missing_fields"] = [key for key in REQUIRED_FIELDS if not item.get(key)]
        item["lineage_valid"] = bool(
            not item["missing_fields"]
            and valid_decision_update_index(item.get("context"), item.get("decision_update_index"))
            and physical_lineage_complete(item)
        )
        trace.append(item)
    contexts = {item["context"] for item in trace if item["context"]}
    invalid_contexts = sorted(
        {item["context"] for item in trace if not item["lineage_valid"]}
    )
    completed = str(payload.get("gate_status", "")) == "matrix_row_complete"
    exception_text = str(payload.get("error", "") or "")
    execution_ready = bool(
        completed and REQUIRED_CONTEXTS.issubset(contexts) and trace and all(item["lineage_valid"] for item in trace)
    )
    if exception_text:
        failure_kind = "execution_failure_e8g_exception"
    elif execution_ready:
        failure_kind = ""
    else:
        failure_kind = "execution_contract_route_lineage_failure"
    return {
        "row_dir": str(row_dir),
        "gate_path": str(gate_path),
        "gate_sha256": _sha256(gate_path),
        "e8g_gate_status": str(payload.get("gate_status", "")),
        "decision_count": len(trace),
        "observed_contexts": sorted(contexts),
        "required_contexts": sorted(REQUIRED_CONTEXTS),
        "missing_required_contexts": sorted(REQUIRED_CONTEXTS - contexts),
        "invalid_decision_count": sum(not bool(item["lineage_valid"]) for item in trace),
        "invalid_contexts": invalid_contexts,
        "e8g_error": exception_text,
        "execution_ready": execution_ready,
        "failure_kind": failure_kind,
        "trace": trace,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row-dir", action="append", required=True, help="Repeat for each micro row directory")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = [_audit_row(Path(value).resolve()) for value in args.row_dir]
    passed = bool(rows) and all(bool(row["execution_ready"]) for row in rows)
    artifact = {
        "schema": "md_qd_swarm_t32_actoroff_micro_lineage_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "evidence_scope": "train_side_actoroff_micro_execution_contract_only",
        "formal_qd_score_allowed": False,
        "paper_main_table_permission": False,
        "lineage_gate_status": "pass_actoroff_execution_lineage" if passed else "fail_actoroff_execution_lineage",
        "execution_ready_row_count": sum(bool(row["execution_ready"]) for row in rows),
        "row_count": len(rows),
        "failure_interpretation": (
            "A failed row is an execution/candidate-set contract failure, not RL, QD, or oracle-negative evidence."
        ),
        "rows": rows,
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(artifact, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
