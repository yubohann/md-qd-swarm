"""Reconcile a narrow historical actor-off validator defect without rerunning Isaac.

This tool never overwrites ``actoroff_micro_live_result.json``.  It accepts a
row only when the raw simulator gate is complete, the raw per-decision trace
is byte-bound to that gate, all physical-lineage fields pass, and the *only*
recorded wrapper defect is the documented ``initial_route_start@-1`` sentinel.
The resulting sidecar can be consumed by the C2b builder as execution
evidence, while the original failed wrapper artifact remains immutable.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from t32_actoroff_lineage_contract import (
    INITIAL_ROUTE_START,
    REQUIRED_CONTEXTS,
    normalize_trace_item,
    replay_binding_complete,
    trace_lineage_complete,
)


ROOT = Path(__file__).resolve().parents[1]
ACTOROFF_VALIDATOR = ROOT / "scripts" / "build_t32_actoroff_micro_job_manifest.py"
ACTOROFF_LIVE_RUNNER = ROOT / "scripts" / "run_t32_phase03_actoroff_micro_live.py"
RECONCILIATION_FILENAME = "actoroff_micro_execution_reconciliation.json"
SCHEMA = "md_qd_swarm_t32_actoroff_micro_execution_reconciliation_v1"
RULE_ID = "initial_route_start_sentinel_validator_reconciliation_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def validate_source_job(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [sys.executable, str(ACTOROFF_VALIDATOR), "validate", "--job-manifest", str(path)],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if result.returncode:
        raise ValueError("source JobManifest no longer validates: " + result.stderr.strip())
    value = json.loads(result.stdout)
    if not isinstance(value, dict):
        raise ValueError("source JobManifest validator did not return an object")
    return value


def reconcile_row(row_dir: Path) -> tuple[dict[str, Any] | None, list[str]]:
    row_dir = row_dir.resolve()
    gate_path = row_dir / "gate_decision.json"
    plan_path = row_dir / "actoroff_micro_live_plan.json"
    result_path = row_dir / "actoroff_micro_live_result.json"
    errors: list[str] = []
    for path in (gate_path, plan_path, result_path):
        if not path.is_file():
            errors.append(f"missing_source:{path.name}")
    if errors:
        return None, errors
    try:
        gate, plan, source_result = read_json(gate_path), read_json(plan_path), read_json(result_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return None, [f"source_parse_error:{exc}"]

    reports = list(gate.get("candidate_action_decision_reports") or [])
    if not all(isinstance(report, dict) for report in reports):
        errors.append("source_gate_contains_nonobject_report")
    trace = [normalize_trace_item(report) for report in reports if isinstance(report, dict)]
    source_trace = list(source_result.get("decision_trace") or [])
    if canonical_sha256(trace) != canonical_sha256(source_trace):
        errors.append("source_result_trace_does_not_match_raw_gate")
    if str(gate.get("gate_status", "")) != "matrix_row_complete":
        errors.append("source_gate_not_matrix_row_complete")
    if int(source_result.get("execution_returncode", -1)) != 0:
        errors.append("source_wrapper_did_not_observe_zero_isaac_returncode")
    if source_result.get("e8g_gate_exists") is not True:
        errors.append("source_wrapper_did_not_record_gate")
    if str(source_result.get("e8g_gate_status", "")) != "matrix_row_complete":
        errors.append("source_wrapper_gate_status_mismatch")
    if source_result.get("execution_ok") is not False:
        errors.append("source_result_is_not_the_expected_validator_false_failure")
    if str(source_result.get("lineage_gate_status", "")) != "fail_actoroff_execution_lineage":
        errors.append("source_result_failure_is_not_lineage_validator_failure")
    if source_result.get("full_replay_binding_complete") is not False:
        errors.append("source_result_does_not_exhibit_expected_binding_failure")
    if str(source_result.get("trace_schema_version", "")) != "per_decision_full_replay_binding_v2":
        errors.append("unsupported_source_trace_schema")
    if str(plan.get("runner_sha256", "")) != str(source_result.get("runner_sha256", "")):
        errors.append("source_plan_result_runner_hash_mismatch")
    initial_indices = [
        int(item["decision_update_index"])
        for item in trace
        if str(item.get("context", "")) == INITIAL_ROUTE_START
    ]
    old_nonnegative_predicate_fails = bool(trace) and not all(
        int(item.get("decision_update_index", -1)) >= 0 for item in trace
    )
    if initial_indices != [-1]:
        errors.append("source_initial_route_sentinel_is_not_exactly_one_minus_one")
    if not old_nonnegative_predicate_fails:
        errors.append("source_does_not_reproduce_old_nonnegative_predicate_failure")
    if not replay_binding_complete(trace):
        errors.append("source_trace_fails_explicit_replay_binding_contract")
    if not trace_lineage_complete(trace):
        errors.append("source_trace_fails_physical_lineage_contract")
    contexts = {str(item.get("context", "")) for item in trace if item.get("context")}
    if not REQUIRED_CONTEXTS.issubset(contexts):
        errors.append("source_trace_missing_required_context")
    job_path = Path(str(plan.get("job_manifest", ""))).resolve()
    if not job_path.is_file():
        errors.append("source_job_manifest_missing")
        validated_job: dict[str, Any] = {}
    else:
        try:
            validated_job = validate_source_job(job_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"source_job_manifest_invalid:{exc}")
            validated_job = {}
    if errors:
        return None, errors

    runtime_indices = [
        int(item["decision_update_index"])
        for item in trace
        if str(item.get("context", "")) == "runtime_retask"
    ]
    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "reconciliation_rule_id": RULE_ID,
        "reconciler": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256(Path(__file__).resolve()),
            "shared_lineage_contract_path": str((ROOT / "scripts" / "t32_actoroff_lineage_contract.py").resolve()),
            "shared_lineage_contract_sha256": sha256(ROOT / "scripts" / "t32_actoroff_lineage_contract.py"),
        },
        "row_dir": str(row_dir),
        "source": {
            "gate_decision_path": str(gate_path),
            "gate_decision_sha256": sha256(gate_path),
            "actoroff_plan_path": str(plan_path),
            "actoroff_plan_sha256": sha256(plan_path),
            "actoroff_result_path": str(result_path),
            "actoroff_result_sha256": sha256(result_path),
            "actoroff_job_manifest_path": str(job_path),
            "actoroff_job_manifest_sha256": sha256(job_path),
            "actoroff_job_payload_sha256": str(validated_job.get("payload_sha256", "")),
            "source_actoroff_runner_path": str(ACTOROFF_LIVE_RUNNER),
            "source_actoroff_runner_sha256": str(source_result.get("runner_sha256", "")),
            "current_actoroff_runner_sha256": sha256(ACTOROFF_LIVE_RUNNER),
            "source_runner_changed_since_execution": str(source_result.get("runner_sha256", ""))
            != sha256(ACTOROFF_LIVE_RUNNER),
        },
        "source_wrapper_record": {
            "execution_returncode": int(source_result.get("execution_returncode", -1)),
            "recorded_execution_ok": bool(source_result.get("execution_ok")),
            "recorded_lineage_gate_status": str(source_result.get("lineage_gate_status", "")),
            "recorded_full_replay_binding_complete": bool(source_result.get("full_replay_binding_complete")),
        },
        "raw_rollout_reused_no_physics_rerun": True,
        "validator_defect_fingerprint": {
            "initial_route_start_indices": initial_indices,
            "old_universal_nonnegative_predicate_failed": old_nonnegative_predicate_fails,
            "explicit_sentinel_contract_passed": True,
        },
        "trace_schema_version": "per_decision_full_replay_binding_v2",
        "decision_trace": trace,
        "decision_trace_sha256": canonical_sha256(trace),
        "observed_contexts": sorted(contexts),
        "runtime_retask_indices": runtime_indices,
        "execution_ok": True,
        "full_replay_binding_complete": True,
        "c2b_replay_binding_ready": "runtime_retask" in contexts,
        "lineage_gate_status": "pass_actoroff_execution_lineage_reconciled",
        "evidence_scope": "train_side_actoroff_execution_contract_reconciliation_only",
        "formal_qd_score_allowed": False,
        "paper_main_table_permission": False,
        "claim_boundary": [
            "This sidecar corrects a deterministic wrapper predicate only; it does not overwrite the original source result.",
            "The raw Isaac rollout is reused only after its raw gate, trace/report binding, and physical lineage pass.",
            "It supplies execution eligibility for a pre-registered C2b slate, not oracle headroom, RL benefit, QD benefit, or a paper-table claim.",
        ],
    }, []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row-dir", action="append", required=True, help="Repeat for every source row")
    parser.add_argument("--output", required=True, help="Aggregate reconciliation summary path")
    parser.add_argument("--write-sidecars", action="store_true", help="Write a sidecar only after every requested row validates")
    args = parser.parse_args()
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for raw in args.row_dir:
        artifact, errors = reconcile_row(Path(raw))
        if artifact is None:
            failures.append({"row_dir": str(Path(raw).resolve()), "errors": errors})
        else:
            rows.append(artifact)
    passed = bool(rows) and not failures and len(rows) == len(args.row_dir)
    if passed and args.write_sidecars:
        for artifact in rows:
            path = Path(str(artifact["row_dir"])) / RECONCILIATION_FILENAME
            path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {
        "schema": "md_qd_swarm_t32_actoroff_micro_execution_reconciliation_summary_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "reconciliation_rule_id": RULE_ID,
        "reconciler_sha256": sha256(Path(__file__).resolve()),
        "row_count": len(args.row_dir),
        "reconciled_row_count": len(rows) if passed else 0,
        "failed_row_count": len(failures),
        "sidecars_written": bool(passed and args.write_sidecars),
        "gate_status": "pass_actoroff_execution_reconciliation" if passed else "fail_actoroff_execution_reconciliation",
        "raw_rollout_reused_no_physics_rerun": True,
        "formal_qd_score_allowed": False,
        "paper_main_table_permission": False,
        "rows": rows if passed else [],
        "failures": failures,
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"gate_status": summary["gate_status"], "reconciled_row_count": summary["reconciled_row_count"]}, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
