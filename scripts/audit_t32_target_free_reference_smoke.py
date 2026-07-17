"""Audit one completed target-free reference physical smoke without targets.

The audit accepts a parent-supervised U50 or U500 trace and verifies the
durable completion, fixed-default execution, curve, trace, source bindings,
and evaluator/policy separation.  It never opens a target manifest with
coordinates and never starts Isaac.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any


SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in os.sys.path:
    os.sys.path.insert(0, str(SCRIPTS))

import supervise_t32_target_free_reference as supervision


ROOT = Path(__file__).resolve().parents[1]
CURVE_INTERVAL_UPDATES = 10
CURVE_HORIZON_UPDATES = 500


class AuditError(ValueError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise AuditError(f"missing {label}: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AuditError(f"invalid {label}: {path}") from exc
    if not isinstance(value, dict):
        raise AuditError(f"{label} must be an object: {path}")
    return value


def _same_binding(binding: object, path: Path) -> bool:
    value = dict(binding or {})
    return (
        path.is_file()
        and Path(str(value.get("path") or "")).resolve() == path.resolve()
        and str(value.get("sha256") or "").lower() == _sha(path).lower()
        and int(value.get("size_bytes", -1)) == path.stat().st_size
    )


def _atomic_write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise AuditError(f"refusing to overwrite immutable audit output: {path}")
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def audit(*, bundle_path: Path, reference_seed: int | None = None) -> dict[str, Any]:
    bundle_path = bundle_path.resolve()
    bundle = _read(bundle_path, label="U50/U500 target-free smoke bundle")
    schema = str(bundle.get("schema") or "")
    if schema == "md_qd_swarm_t32_target_free_reference_u50_smoke_bundle_v1":
        expected_seed = int(bundle.get("seed", -1))
        gate_path = Path(str(bundle.get("expected_gate_decision") or "")).resolve()
        status_path = Path(str(bundle.get("expected_status") or "")).resolve()
    elif schema == "md_qd_swarm_t32_city_lite_target_free_reference_bundle_v1":
        if reference_seed is None:
            raise AuditError("a formal target-free bundle requires --reference-seed")
        expected_seed = int(reference_seed)
        references = [dict(row) for row in bundle.get("references") or []]
        matching = [row for row in references if int(row.get("base_seed", -1)) == expected_seed]
        if len(matching) != 1:
            raise AuditError("formal target-free bundle lacks the requested unique reference seed")
        reference = matching[0]
        gate_path = Path(str(reference.get("expected_gate_decision") or "")).resolve()
        status_path = Path(str(reference.get("expected_status") or "")).resolve()
    else:
        raise AuditError("unsupported target-free smoke bundle schema")
    expected_updates = int(dict(bundle.get("execution") or {}).get("policy_updates", -1))
    if expected_updates < 10 or expected_updates > 500 or expected_updates % 10 != 0:
        raise AuditError("target-free smoke has an invalid U10-aligned horizon")
    gate = _read(gate_path, label="target-free smoke gate")
    status = _read(status_path, label="target-free smoke status")
    trace = dict(gate.get("target_free_default_reference_trace") or {})
    fixed = dict(gate.get("fixed_default_route_execution") or {})
    parent = dict(gate.get("target_free_reference_supervision") or {})
    parent_checks = dict(parent.get("checks") or {})
    curve = dict(gate.get("confirmed_return_curve") or {})
    curve_contract = dict(gate.get("confirmed_return_curve_contract") or {})
    route_rows = list(trace.get("root_pose_routes") or [])
    matrix_checks = dict(gate.get("matrix_execution_checks") or {})
    runner_path = Path(str(dict(bundle.get("runner") or {}).get("path") or "")).resolve()
    supervisor_path = Path(str(dict(bundle.get("supervisor") or {}).get("path") or "")).resolve()
    route_lengths_valid = len(route_rows) == 8 and all(
        int(dict(row).get("agent_id", -1)) == agent_id
        and list(dict(row).get("policy_update_indices") or []) == list(range(expected_updates))
        and len(list(dict(row).get("root_xyz_m") or [])) == expected_updates
        for agent_id, row in enumerate(route_rows)
    )
    checks = {
        "durable_parent_completion": gate.get("live_run_state") == "process_exit_ready"
        and status.get("live_run_state") == "process_exit_ready"
        and parent.get("result") == "pass"
        and parent.get("finalization_owner") == "parent_observed_child_exit"
        and int(parent.get("child_returncode", -1)) == 0
        and all(value is True for value in parent_checks.values()),
        "bound_sources_current": _same_binding(bundle.get("runner"), runner_path)
        and _same_binding(bundle.get("supervisor"), supervisor_path)
        and _same_binding(parent.get("runner"), runner_path)
        and _same_binding(parent.get("supervisor"), supervisor_path),
        "short_horizon_complete": gate.get("gate_status") == "matrix_row_complete"
        and gate.get("matrix_row_execution_ok") is True
        and int(gate.get("policy_update_count", -1)) == expected_updates
        and int(gate.get("planned_policy_update_count", -1)) == expected_updates
        and int(parent.get("expected_policy_updates", -1)) == expected_updates,
        "matrix_safety_and_route_contract": bool(matrix_checks)
        and all(value is True for value in matrix_checks.values())
        and fixed.get("execution_complete") is True
        and fixed.get("route_planner_enabled") is True
        and fixed.get("city_lite_flight_envelope_respected") is True
        and int(gate.get("trajectory_segment_collision_count", -1)) == 0
        and gate.get("quality_safety_rejected") is False,
        "fixed_default_only": fixed.get("authority") == "fixed_public_default_bound_before_discovery"
        and int(fixed.get("candidate_action_decision_count", -1)) == 0
        and fixed.get("target_coordinates_used_before_detection") is False,
        "complete_target_free_trace": trace.get("target_free_reference") is True
        and trace.get("trace_complete") is True
        and int(trace.get("base_seed", -1)) == expected_seed
        and int(trace.get("policy_update_count", -1)) == expected_updates
        and route_lengths_valid,
        "policy_evaluator_separation": gate.get("hidden_manifest_loaded_by_policy") is False
        and int(trace.get("hidden_target_count", -1)) == 0
        and trace.get("target_coordinates_emitted") is False
        and curve_contract.get("hidden_coordinates_consumed") is False,
        "no_target_activity": int(gate.get("targets_found", -1)) == 0
        and int(gate.get("targets_confirmed", -1)) == 0
        and int(trace.get("discovery_event_count", -1)) == 0
        and int(trace.get("target_state_event_count", -1)) == 0,
        "honest_common_return_curve": supervision.target_free_curve_is_honest_prefix(
            curve=curve,
            expected_policy_updates=expected_updates,
        )
        and int(curve_contract.get("curve_interval_updates", -1)) == CURVE_INTERVAL_UPDATES
        and int(curve_contract.get("curve_horizon_updates", -1)) == CURVE_HORIZON_UPDATES
        and int(curve_contract.get("completed_policy_updates", -1)) == expected_updates
        and curve_contract.get("complete_through_curve_horizon") is (expected_updates == 500),
    }
    return {
        "schema": "md_qd_swarm_t32_target_free_reference_smoke_audit_v1",
        "audited_utc": datetime.now(timezone.utc).isoformat(),
        "result": "pass" if all(checks.values()) else "fail",
        "seed": expected_seed,
        "policy_updates": expected_updates,
        "bundle_schema": schema,
        "checks": checks,
        "bundle": {"path": str(bundle_path), "sha256": _sha(bundle_path), "size_bytes": bundle_path.stat().st_size},
        "gate": {"path": str(gate_path), "sha256": _sha(gate_path), "size_bytes": gate_path.stat().st_size},
        "status": {"path": str(status_path), "sha256": _sha(status_path), "size_bytes": status_path.stat().st_size},
        "route_trace_sha256": trace.get("root_pose_route_sha256"),
        "trajectory_guard_intervention_count": int(gate.get("trajectory_guard_intervention_count", 0) or 0),
        "claim_boundary": "Target-free physical smoke audit only. No target, label, paired C3 comparison, training, RL, QD, validation, sealed-final, or full-City claim is released.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reference-seed", type=int)
    args = parser.parse_args()
    result = audit(bundle_path=args.bundle, reference_seed=args.reference_seed)
    _atomic_write(args.output.resolve(), result)
    print(json.dumps({"result": result["result"], "seed": result["seed"]}, sort_keys=True))
    return 0 if result["result"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
