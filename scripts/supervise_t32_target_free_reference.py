"""Durably supervise one target-free City-Lite reference child process.

Isaac's ``SimulationApp.close(..., skip_cleanup=True)`` can terminate the
child immediately.  The child is therefore allowed to write only
``payload_written_close_pending``.  This small parent observes the actual child
exit, validates the target-free fixed-default payload, and only then promotes
both result files to ``process_exit_ready``.

It is deliberately a transport/finalization owner: it never reads target
coordinates, modifies route execution, or manufactures a result after an
unsuccessful child exit.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any


SCHEMA = "md_qd_swarm_t32_target_free_reference_supervision_v1"
CURVE_INTERVAL_UPDATES = 10
CURVE_REPORTING_HORIZON_UPDATES = 500


class SupervisionError(RuntimeError):
    """Raised when a child cannot become a durable target-free reference."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise SupervisionError(f"missing bound file: {path}")
    return {"path": str(path), "sha256": _sha256(path), "size_bytes": path.stat().st_size}


def _read_json(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise SupervisionError(f"missing {label}: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SupervisionError(f"invalid {label}: {path}") from exc
    if not isinstance(value, dict):
        raise SupervisionError(f"{label} must be a JSON object: {path}")
    return value


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def _validate_child_command(
    *,
    child_command: list[str],
    runner_path: Path,
    expected_runner_sha256: str,
    expected_seed: int,
) -> None:
    if len(child_command) < 2:
        raise SupervisionError("target-free child command is incomplete")
    if Path(child_command[1]).resolve() != runner_path.resolve():
        raise SupervisionError("target-free child runner path drifted")
    if _sha256(runner_path) != str(expected_runner_sha256):
        raise SupervisionError("target-free child runner hash drifted")
    if "--city-lite-target-free-default-reference-mode" not in child_command:
        raise SupervisionError("child command is not target-free reference mode")
    if "--smoke-seed" not in child_command:
        raise SupervisionError("child command lacks bound seed")
    seed_index = child_command.index("--smoke-seed") + 1
    if seed_index >= len(child_command) or int(child_command[seed_index]) != int(expected_seed):
        raise SupervisionError("child command seed drifted")


def target_free_curve_is_honest_prefix(
    *,
    curve: dict[str, Any],
    expected_policy_updates: int,
) -> bool:
    """Validate the common U10...U500 prefix-curve contract.

    A target-free reference has no confirmations, so every *observed* point is
    exactly zero.  A deliberately short U50/U150 reference must nevertheless
    retain the common U10...U500 schema, where horizons beyond the actual run
    are ``null`` rather than fabricated zeros.  Keeping this rule in the
    parent finalizer prevents an incomplete prefix from being promoted under a
    stale all-zero U500 assumption.
    """

    if (
        int(expected_policy_updates) < CURVE_INTERVAL_UPDATES
        or int(expected_policy_updates) > CURVE_REPORTING_HORIZON_UPDATES
        or int(expected_policy_updates) % CURVE_INTERVAL_UPDATES != 0
    ):
        return False
    expected_curve = {
        f"U{index}"
        for index in range(
            CURVE_INTERVAL_UPDATES,
            CURVE_REPORTING_HORIZON_UPDATES + 1,
            CURVE_INTERVAL_UPDATES,
        )
    }
    if set(curve) != expected_curve:
        return False
    for horizon in range(
        CURVE_INTERVAL_UPDATES,
        CURVE_REPORTING_HORIZON_UPDATES + 1,
        CURVE_INTERVAL_UPDATES,
    ):
        value = curve[f"U{horizon}"]
        if horizon <= int(expected_policy_updates):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) != 0.0:
                return False
        elif value is not None:
            return False
    return True


def completed_reference_checks(
    *,
    gate: dict[str, Any],
    status: dict[str, Any],
    expected_seed: int,
    expected_policy_updates: int,
    runner_path: Path,
) -> dict[str, bool]:
    """Return the fail-closed completion checks for a promoted reference.

    Consumers must use this target-free contract instead of looking for a
    generic ``hidden_leakage`` field.  A zero-target reference has no target
    outcome to leak; its meaningful evidence is policy isolation, zero target
    activity, the evaluator curve provenance, and the parent-observed exit.
    """

    if (
        int(expected_policy_updates) < CURVE_INTERVAL_UPDATES
        or int(expected_policy_updates) > CURVE_REPORTING_HORIZON_UPDATES
        or int(expected_policy_updates) % CURVE_INTERVAL_UPDATES != 0
    ):
        return {"valid_expected_horizon": False}
    trace = dict(gate.get("target_free_default_reference_trace") or {})
    fixed_default = dict(gate.get("fixed_default_route_execution") or {})
    parent = dict(gate.get("target_free_reference_supervision") or {})
    parent_checks = dict(parent.get("checks") or {})
    curve = dict(gate.get("confirmed_return_curve") or {})
    curve_contract = dict(gate.get("confirmed_return_curve_contract") or {})
    routes = list(trace.get("root_pose_routes") or [])
    route_lengths_valid = len(routes) == 8 and all(
        int(dict(route).get("agent_id", -1)) == index
        and list(dict(route).get("policy_update_indices") or [])
        == list(range(int(expected_policy_updates)))
        and len(list(dict(route).get("root_xyz_m") or [])) == int(expected_policy_updates)
        for index, route in enumerate(routes)
    )
    try:
        parent_sources_current = (
            parent.get("schema") == SCHEMA
            and parent.get("result") == "pass"
            and parent.get("finalization_owner") == "parent_observed_child_exit"
            and int(parent.get("expected_seed", -1)) == int(expected_seed)
            and int(parent.get("expected_policy_updates", -1)) == int(expected_policy_updates)
            and int(parent.get("child_returncode", -1)) == 0
            and all(value is True for value in parent_checks.values())
            and dict(parent.get("supervisor") or {}) == _binding(Path(__file__))
            and dict(parent.get("runner") or {}) == _binding(runner_path)
        )
    except (OSError, SupervisionError):
        parent_sources_current = False
    return {
        "durable_parent_completion": gate.get("live_run_state") == "process_exit_ready"
        and status.get("live_run_state") == "process_exit_ready",
        "parent_supervision_current": parent_sources_current,
        "target_free_mode": gate.get("city_lite_execution_mode") == "target_free_default_reference"
        and gate.get("target_free_default_reference_mode") is True,
        "matrix_payload_complete": gate.get("gate_status") == "matrix_row_complete"
        and gate.get("matrix_row_execution_ok") is True
        and int(gate.get("policy_update_count", -1)) == int(expected_policy_updates),
        "fixed_default_complete": fixed_default.get("execution_complete") is True
        and int(fixed_default.get("candidate_action_decision_count", -1)) == 0
        and fixed_default.get("authority") == "fixed_public_default_bound_before_discovery",
        "target_free_evaluator_separation": gate.get("hidden_manifest_loaded_by_policy") is False
        and int(trace.get("hidden_target_count", -1)) == 0
        and int(trace.get("discovery_event_count", -1)) == 0
        and int(trace.get("target_state_event_count", -1)) == 0
        and trace.get("target_coordinates_emitted") is False
        and int(gate.get("targets_found", -1)) == 0
        and int(gate.get("targets_confirmed", -1)) == 0
        and curve_contract.get("hidden_coordinates_consumed") is False,
        "trace_complete": trace.get("target_free_reference") is True
        and trace.get("trace_complete") is True
        and int(trace.get("base_seed", -1)) == int(expected_seed)
        and int(trace.get("policy_update_count", -1)) == int(expected_policy_updates)
        and route_lengths_valid,
        "target_free_curve_complete": target_free_curve_is_honest_prefix(
            curve=curve,
            expected_policy_updates=int(expected_policy_updates),
        )
        and curve_contract.get("curve_interval_updates") == CURVE_INTERVAL_UPDATES
        and curve_contract.get("curve_horizon_updates") == CURVE_REPORTING_HORIZON_UPDATES
        and int(curve_contract.get("completed_policy_updates", -1)) == int(expected_policy_updates)
        and curve_contract.get("complete_through_curve_horizon")
        is (int(expected_policy_updates) == CURVE_REPORTING_HORIZON_UPDATES),
    }


def _promote_after_child_exit(
    *,
    output_dir: Path,
    expected_seed: int,
    runner_path: Path,
    child_returncode: int,
    expected_policy_updates: int,
) -> dict[str, Any]:
    if (
        int(expected_policy_updates) < CURVE_INTERVAL_UPDATES
        or int(expected_policy_updates) > CURVE_REPORTING_HORIZON_UPDATES
        or int(expected_policy_updates) % CURVE_INTERVAL_UPDATES != 0
    ):
        raise SupervisionError(
            "expected policy updates must be a U10-aligned value within U10...U500"
        )
    gate_path, status_path = output_dir / "gate_decision.json", output_dir / "live_run_status.json"
    gate = _read_json(gate_path, label="target-free gate decision")
    status = _read_json(status_path, label="target-free live status")
    trace = dict(gate.get("target_free_default_reference_trace") or {})
    fixed_default = dict(gate.get("fixed_default_route_execution") or {})
    # Every C3--C6 payload reports a fixed U10...U500 curve, including a
    # deliberately short physical smoke.  A U50 smoke is *not* allowed to
    # pretend it completed U500, but it must retain the common, target-free
    # evaluator event source and report an honest incomplete-horizon marker.
    curve = dict(gate.get("confirmed_return_curve") or {})
    routes = list(trace.get("root_pose_routes") or [])
    route_lengths_valid = len(routes) == 8 and all(
        int(dict(route).get("agent_id", -1)) == index
        and list(dict(route).get("policy_update_indices") or []) == list(range(int(expected_policy_updates)))
        and len(list(dict(route).get("root_xyz_m") or [])) == int(expected_policy_updates)
        for index, route in enumerate(routes)
    )
    checks = {
        "child_returncode_zero": int(child_returncode) == 0,
        "target_free_mode": gate.get("city_lite_execution_mode") == "target_free_default_reference"
        and gate.get("target_free_default_reference_mode") is True,
        "matrix_payload_complete": gate.get("gate_status") == "matrix_row_complete"
        and gate.get("matrix_row_execution_ok") is True
        and int(gate.get("policy_update_count", -1)) == int(expected_policy_updates),
        "hidden_policy_false": gate.get("hidden_manifest_loaded_by_policy") is False,
        "target_free_event_isolation": int(trace.get("hidden_target_count", -1)) == 0
        and int(trace.get("discovery_event_count", -1)) == 0
        and int(trace.get("target_state_event_count", -1)) == 0
        and trace.get("target_coordinates_emitted") is False
        and int(gate.get("targets_found", -1)) == 0
        and int(gate.get("targets_confirmed", -1)) == 0,
        "fixed_default_complete": fixed_default.get("execution_complete") is True
        and int(fixed_default.get("candidate_action_decision_count", -1)) == 0
        and fixed_default.get("authority") == "fixed_public_default_bound_before_discovery",
        "trace_complete": trace.get("target_free_reference") is True
        and trace.get("trace_complete") is True
        and int(trace.get("base_seed", -1)) == int(expected_seed)
        and int(trace.get("policy_update_count", -1)) == int(expected_policy_updates)
        and route_lengths_valid,
        "target_free_curve_complete": target_free_curve_is_honest_prefix(
            curve=curve,
            expected_policy_updates=int(expected_policy_updates),
        )
        and dict(gate.get("confirmed_return_curve_contract") or {}).get(
            "curve_interval_updates"
        ) == CURVE_INTERVAL_UPDATES
        and dict(gate.get("confirmed_return_curve_contract") or {}).get(
            "curve_horizon_updates"
        ) == CURVE_REPORTING_HORIZON_UPDATES
        and int(
            dict(gate.get("confirmed_return_curve_contract") or {}).get(
                "completed_policy_updates", -1
            )
        ) == int(expected_policy_updates)
        and dict(gate.get("confirmed_return_curve_contract") or {}).get(
            "complete_through_curve_horizon"
        ) is (int(expected_policy_updates) == CURVE_REPORTING_HORIZON_UPDATES)
        and dict(gate.get("confirmed_return_curve_contract") or {}).get(
            "hidden_coordinates_consumed"
        ) is False,
        "child_payload_was_pending": gate.get("live_run_state") == "payload_written_close_pending"
        and status.get("live_run_state") == "payload_written_close_pending",
    }
    supervision = {
        "schema": SCHEMA,
        "supervisor": _binding(Path(__file__)),
        "runner": _binding(runner_path),
        "expected_seed": int(expected_seed),
        "expected_policy_updates": int(expected_policy_updates),
        "child_returncode": int(child_returncode),
        "child_exit_observed_at_utc": _utc_now(),
        "checks": checks,
        "finalization_owner": "parent_observed_child_exit",
        "target_coordinates_or_outcomes_consumed": False,
    }
    if not all(checks.values()):
        gate["target_free_reference_supervision"] = {**supervision, "result": "fail"}
        _atomic_write_json(gate_path, gate)
        raise SupervisionError("target-free child exited without a complete promotable payload")
    close_completed_at_utc = _utc_now()
    supervision["result"] = "pass"
    supervision["process_exit_ready_at_utc"] = close_completed_at_utc
    gate["target_free_reference_supervision"] = supervision
    gate["live_run_state"] = "process_exit_ready"
    gate["simulation_app_close_completed_at_utc"] = close_completed_at_utc
    _atomic_write_json(gate_path, gate)
    _atomic_write_json(
        status_path,
        {
            "schema": "s4_s5_e8g_live_run_status_v1",
            "live_run_state": "process_exit_ready",
            "progress_phase": "parent_observed_child_exit",
            "status_updated_at_utc": _utc_now(),
            "run_started_at_utc": gate.get("run_started_at_utc"),
            "run_completed_at_utc": gate.get("run_completed_at_utc"),
            "simulation_app_close_completed_at_utc": close_completed_at_utc,
            "run_wall_time_sec": gate.get("run_wall_time_sec"),
            "gate_status": gate.get("gate_status"),
            "matrix_row_execution_ok": bool(gate.get("matrix_row_execution_ok")),
            "live_method": gate.get("live_method"),
            "smoke_seed": int(expected_seed),
            "output_dir": str(output_dir),
            "policy_update_count": int(gate.get("policy_update_count", 0) or 0),
            "planned_policy_update_count": int(gate.get("planned_policy_update_count", 0) or 0),
            "discovered_target_indices_so_far": [
                int(value) for value in (gate.get("discovered_target_indices") or [])
            ],
            "confirmed_target_indices_so_far": [
                int(value) for value in (gate.get("confirmed_target_indices") or [])
            ],
            "target_free_reference_supervision": supervision,
        },
    )
    return supervision


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--runner-sha256", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--expected-policy-updates", type=int, default=500)
    parser.add_argument("child_command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    child_command = [str(value) for value in args.child_command]
    if child_command[:1] == ["--"]:
        child_command = child_command[1:]
    output_dir, runner_path = args.output_dir.resolve(), args.runner.resolve()
    try:
        _validate_child_command(
            child_command=child_command,
            runner_path=runner_path,
            expected_runner_sha256=str(args.runner_sha256),
            expected_seed=int(args.seed),
        )
        completed = subprocess.run(child_command, check=False)
        supervision = _promote_after_child_exit(
            output_dir=output_dir,
            expected_seed=int(args.seed),
            runner_path=runner_path,
            child_returncode=int(completed.returncode),
            expected_policy_updates=int(args.expected_policy_updates),
        )
    except (OSError, ValueError, SupervisionError) as exc:
        print(json.dumps({"result": "fail", "error": f"{type(exc).__name__}: {exc}"}, sort_keys=True))
        return 1
    print(json.dumps({"result": "pass", "seed": int(args.seed), "supervision": supervision}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
