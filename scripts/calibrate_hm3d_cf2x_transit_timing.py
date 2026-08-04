"""Freeze a conservative CF2X transit-time contract from immutable P07 receipts.

The script accepts only real Isaac/PhysX smoke evidence and creates a new
calibration artifact without copying evaluator truth or observation truth
truth, private geometry, or complete execution traces.  It is a calibration
artifact, not a P07 baseline result.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.adapters.hm3d_baselines import ConservativeTransitTimingModel
from aerocity_method.contracts.io import canonical_sha256


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_new_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite calibration evidence: {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _path_length_m(path: Any) -> float:
    if not isinstance(path, list) or len(path) < 2:
        raise ValueError("execution path must contain at least two points")
    points: list[tuple[float, float, float]] = []
    for point in path:
        if not isinstance(point, list) or len(point) != 3:
            raise ValueError("execution path contains an invalid point")
        row = tuple(float(value) for value in point)
        if not all(math.isfinite(value) for value in row):
            raise ValueError("execution path contains a non-finite point")
        points.append(row)
    return sum(math.dist(left, right) for left, right in zip(points[:-1], points[1:], strict=True))


def _controller_tracking_profile(payload: dict[str, Any], source: Path) -> dict[str, object]:
    """Extract the control settings that determine receipt transit timing.

    This is deliberately a small, explicit contract rather than a hash of the
    whole smoke artifact: candidate pools, routes and task receipts must vary
    across calibration samples, whereas an altered near-waypoint controller
    invalidates their common speed envelope.  Rejecting a missing profile also
    prevents historical, pre-change evidence from silently entering a new
    calibration.
    """

    engineering = payload.get("engineering_debug")
    execution = engineering.get("execution") if isinstance(engineering, dict) else None
    tracking = execution.get("controller_tracking") if isinstance(execution, dict) else None
    if not isinstance(tracking, dict):
        raise ValueError(f"input has no controller-tracking profile: {source}")
    attitude_control = tracking.get("attitude_control")
    if attitude_control != "force-rate-limited-yaw-so3-v2":
        raise ValueError(
            "timing calibration requires the frozen rate-limited yaw controller: "
            f"{source}"
        )
    required = (
        "maximum_yaw_rate_deg_s",
        "horizontal_approach_speed_gain_mps_per_m",
        "waypoint_settle_speed_mps",
        "tracking_clearance_margin_m",
    )
    profile: dict[str, object] = {"attitude_control": attitude_control}
    for key in required:
        value = tracking.get(key)
        if isinstance(value, bool):
            raise ValueError(f"controller profile {key} must be numeric: {source}")
        try:
            number = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"controller profile {key} must be numeric: {source}") from error
        if not math.isfinite(number) or number <= 0.0:
            raise ValueError(f"controller profile {key} must be finite and positive: {source}")
        profile[key] = number
    return profile


def _positive_source_number(payload: dict[str, Any], key: str, source: Path) -> float:
    value = payload.get(key)
    if isinstance(value, bool):
        raise ValueError(f"input {key} must be numeric: {source}")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"input {key} must be numeric: {source}") from error
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"input {key} must be finite and positive: {source}")
    return number


def _finite_source_number(value: object, label: str, source: Path) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be numeric: {source}")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be numeric: {source}") from error
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{label} must be finite and non-negative: {source}")
    return number


def _validate_source_safety(
    payload: dict[str, Any], source: Path, minimum_static_clearance_m: float
) -> dict[str, object]:
    """Reject every calibration input lacking a successful trace-safety receipt.

    A completed maneuver is not speed evidence when it collided, left the
    admitted component, triggered an execution guard, or crossed the physical
    0.30 m static-mesh contract.  This deliberately rejects historical schema
    variants which did not write per-agent trace-clearance evidence.
    """

    engineering = payload.get("engineering_debug")
    execution = engineering.get("execution") if isinstance(engineering, dict) else None
    if not isinstance(execution, dict):
        raise ValueError(f"input has no execution safety diagnostics: {source}")
    trace = execution.get("static_trace_clearance")
    if not isinstance(trace, dict):
        raise ValueError(f"input has no static trace-clearance diagnostics: {source}")
    if trace.get("static_clearance_contract_passed") is not True:
        raise ValueError(f"input failed static clearance contract: {source}")
    recorded_required = _finite_source_number(
        trace.get("static_clearance_contract_required_m"),
        "static_trace_clearance.static_clearance_contract_required_m",
        source,
    )
    if not math.isclose(recorded_required, minimum_static_clearance_m, abs_tol=1.0e-12):
        raise ValueError(f"input uses a different static clearance contract: {source}")
    agents = execution.get("agents")
    if not isinstance(agents, list) or not agents:
        raise ValueError(f"input has no P07 execution-agent diagnostics: {source}")
    for agent in agents:
        if not isinstance(agent, dict):
            raise ValueError(f"execution agent diagnostic must be an object: {source}")
        for key in (
            "transit_collision",
            "transit_out_of_bounds",
            "observation_collision",
            "observation_out_of_bounds",
            "static_clearance_contract_violation",
        ):
            if agent.get(key) is not False:
                raise ValueError(f"input has unsafe {key}: {source}")
        agent_required = _finite_source_number(
            agent.get("static_clearance_contract_required_m"),
            f"agent {agent.get('agent_id')} static_clearance_contract_required_m",
            source,
        )
        if not math.isclose(agent_required, minimum_static_clearance_m, abs_tol=1.0e-12):
            raise ValueError(f"input agent uses a different static clearance contract: {source}")
        actual = _finite_source_number(
            agent.get("minimum_static_mesh_clearance_m"),
            f"agent {agent.get('agent_id')} minimum_static_mesh_clearance_m",
            source,
        )
        if actual + 1.0e-12 < minimum_static_clearance_m:
            raise ValueError(f"input agent breached static clearance contract: {source}")
    return {
        "static_clearance_contract_required_m": minimum_static_clearance_m,
        "source_trace_method": trace.get("method"),
        "source_trace_scope": trace.get("scope"),
    }


def _source_execution_profile(payload: dict[str, Any], source: Path) -> dict[str, object]:
    """Bind timing evidence to the controller, CF2X asset and integration ABI."""

    asset_hash = payload.get("cf2x_usd_sha256")
    if not isinstance(asset_hash, str) or len(asset_hash) != 64:
        raise ValueError(f"input has no CF2X asset SHA-256: {source}")
    fleet_size = payload.get("fleet_size")
    if not isinstance(fleet_size, int) or isinstance(fleet_size, bool) or fleet_size < 1:
        raise ValueError(f"input fleet_size must be a positive integer: {source}")
    return {
        "cf2x_usd_sha256": asset_hash,
        "fleet_size": fleet_size,
        "physics_dt_s": _positive_source_number(payload, "physics_dt_s", source),
        "arrival_tolerance_m": _positive_source_number(payload, "arrival_tolerance_m", source),
        "controller_tracking": _controller_tracking_profile(payload, source),
    }


def _source_censoring_contract(
    payload: dict[str, Any], source: Path, action_budget_s: float
) -> tuple[float, bool]:
    """Return the real execution horizon used to censor an unfinished transit.

    A calibration-only timeout probe deliberately preserves the normal token
    and planning budget, then stops the physical executor earlier.  Its lower
    bound is that real deadline, not the larger decision budget.  Old receipt
    artifacts predate this field and are valid only when their implicit
    execution horizon equals the action budget.
    """

    probe = payload.get("calibration_only_timeout_probe", False)
    if not isinstance(probe, bool):
        raise ValueError(f"calibration_only_timeout_probe must be boolean: {source}")
    deadline = _positive_source_number(
        {"execution_deadline_s": payload.get("execution_deadline_s", action_budget_s)},
        "execution_deadline_s",
        source,
    )
    engineering = payload.get("engineering_debug")
    execution = engineering.get("execution") if isinstance(engineering, dict) else None
    recorded_deadline = (
        execution.get("execution_deadline_s") if isinstance(execution, dict) else None
    )
    recorded_probe = (
        execution.get("calibration_only_timeout_probe") if isinstance(execution, dict) else None
    )
    if recorded_deadline is not None:
        diagnostics_deadline = _finite_source_number(
            recorded_deadline, "execution.execution_deadline_s", source
        )
        if not math.isclose(diagnostics_deadline, deadline, abs_tol=1.0e-12):
            raise ValueError(f"execution deadline disagrees with runtime diagnostics: {source}")
    if recorded_probe is not None and recorded_probe is not probe:
        raise ValueError(f"timeout-probe flag disagrees with runtime diagnostics: {source}")
    if probe:
        if not deadline < action_budget_s:
            raise ValueError(f"timeout probe must end before its action budget: {source}")
    elif not math.isclose(deadline, action_budget_s, abs_tol=1.0e-12):
        raise ValueError(f"non-probe execution deadline must equal action budget: {source}")
    return deadline, probe


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--decision-budget-s", required=True, type=float)
    parser.add_argument("--observation-dwell-s", required=True, type=float)
    parser.add_argument(
        "--tracking-margin-s",
        type=float,
        default=0.55,
        help="Frozen fixed tracking margin. It must be non-negative.",
    )
    parser.add_argument("--calibration-id", default="cf2x-hm3d-p07-r1")
    parser.add_argument(
        "--minimum-static-clearance-m",
        type=float,
        default=0.30,
        help="Physical static-mesh clearance required of every calibration trace.",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.decision_budget_s <= 0.0 or args.observation_dwell_s <= 0.0:
        raise ValueError("decision budget and observation dwell must be positive")
    if not 0.0 <= args.tracking_margin_s < args.decision_budget_s:
        raise ValueError("tracking margin must be non-negative and below the decision budget")
    if not math.isfinite(args.minimum_static_clearance_m) or args.minimum_static_clearance_m <= 0.0:
        raise ValueError("minimum static clearance must be finite and positive")
    inputs = tuple(path.expanduser().resolve() for path in args.input)
    if len(inputs) < 2 or len(set(inputs)) != len(inputs):
        raise ValueError("provide at least two distinct immutable P07 receipt files")
    if any(not path.is_file() for path in inputs):
        raise FileNotFoundError("a P07 receipt input is missing")
    rows: list[dict[str, object]] = []
    lower_bounds: list[dict[str, object]] = []
    execution_profile: dict[str, object] | None = None
    safety_contract: dict[str, object] | None = None
    for path in inputs:
        payload = json.loads(path.read_text(encoding="utf-8"))
        accepted_schemas = {
            "hm3d-p07-physx-execution-smoke-v1",
            "hm3d-p07-camera-free-exploration-execution-v1",
        }
        if (
            not isinstance(payload, dict)
            or payload.get("schema_version") not in accepted_schemas
            or payload.get("synthetic") is not False
            or payload.get("formal_result") is not False
        ):
            raise ValueError(f"input is not an immutable real P07 execution receipt: {path}")
        if (
            payload.get("schema_version") == "hm3d-p07-camera-free-exploration-execution-v1"
            and payload.get("status") != "P07_EXPLORATION_EXECUTION_COMPLETE"
        ):
            raise ValueError(f"current P07 execution receipt is not complete: {path}")
        if "evaluator_private_task_probe" in payload:
            raise ValueError("transit calibration accepts target-free execution evidence only")
        source_execution_profile = _source_execution_profile(payload, path)
        if execution_profile is None:
            execution_profile = source_execution_profile
        elif source_execution_profile != execution_profile:
            raise ValueError("calibration inputs use different execution profiles")
        source_safety_contract = _validate_source_safety(
            payload, path, args.minimum_static_clearance_m
        )
        if safety_contract is None:
            safety_contract = source_safety_contract
        elif source_safety_contract != safety_contract:
            raise ValueError("calibration inputs use different static trace-safety contracts")
        source_decision_budget_s = _positive_source_number(payload, "action_budget_s", path)
        source_execution_deadline_s, calibration_only_timeout_probe = _source_censoring_contract(
            payload, path, source_decision_budget_s
        )
        agents = payload.get("engineering_debug", {}).get("execution", {}).get("agents", [])
        if not isinstance(agents, list):
            raise ValueError(f"input has no P07 execution-agent diagnostics: {path}")
        source_hash = _sha256(path)
        for agent in agents:
            if not isinstance(agent, dict):
                raise ValueError("execution agent diagnostic must be an object")
            path_length_m = _path_length_m(agent.get("command_path_m"))
            transit_completed_at_s = agent.get("transit_completed_at_s")
            row = {
                "source_file_sha256": source_hash,
                "agent_id": agent.get("agent_id"),
                "command_path_length_m": path_length_m,
                "waypoint_segments": len(agent["command_path_m"]) - 1,
                "transit_completed": agent.get("transit_completed") is True,
                "source_decision_budget_s": source_decision_budget_s,
                "source_execution_deadline_s": source_execution_deadline_s,
                "calibration_only_timeout_probe": calibration_only_timeout_probe,
            }
            if agent.get("transit_completed") is True:
                duration_s = float(transit_completed_at_s)
                if not math.isfinite(duration_s) or duration_s <= args.tracking_margin_s:
                    raise ValueError("completed transit does not exceed the tracking margin")
                if duration_s > source_execution_deadline_s + 1.0e-9:
                    raise ValueError("completed transit extends beyond its execution deadline")
                row["observed_transit_seconds"] = duration_s
                rows.append(row)
            else:
                # Only an explicit time-limit outcome censors a transit lower
                # bound. Collision, out-of-bounds and executor failures are
                # safety/implementation evidence, never speed calibration data.
                if agent.get("transit_failure_reason") != "transit_timeout":
                    raise ValueError("unfinished transit lacks an explicit transit_timeout reason")
                if calibration_only_timeout_probe:
                    if agent.get("transit_attempted") is not True:
                        raise ValueError("timeout probe lacks a real attempted-transit receipt")
                    attempt_end_s = _finite_source_number(
                        agent.get("transit_attempt_actual_end_s"),
                        "transit_attempt_actual_end_s",
                        path,
                    )
                    if not math.isclose(attempt_end_s, source_execution_deadline_s, abs_tol=1.0e-9):
                        raise ValueError(
                            "timeout probe trace does not end at its execution deadline"
                        )
                lower_bounds.append(
                    {
                        **row,
                        "lower_bound_transit_seconds": source_execution_deadline_s,
                    }
                )
    unique_success_paths = {
        (round(float(row["command_path_length_m"]), 9), int(row["waypoint_segments"]))
        for row in rows
    }
    if len(rows) < 3 or len(unique_success_paths) < 3 or not lower_bounds:
        raise ValueError(
            "calibration needs at least three distinct completed paths and one censored timeout"
        )
    effective_speed_mps = min(
        float(row["command_path_length_m"])
        / (float(row["observed_transit_seconds"]) - args.tracking_margin_s)
        for row in rows
    )
    model = ConservativeTransitTimingModel(
        calibration_id=args.calibration_id,
        effective_speed_mps=effective_speed_mps,
        tracking_margin_s=args.tracking_margin_s,
    )
    completed_checks = [
        {
            **row,
            "predicted_transit_seconds": model.estimate_seconds(
                ((0.0, 0.0, 0.0), (float(row["command_path_length_m"]), 0.0, 0.0))
            ),
        }
        for row in rows
    ]
    timeout_checks = [
        {
            **row,
            "predicted_transit_seconds": model.estimate_seconds(
                ((0.0, 0.0, 0.0), (float(row["command_path_length_m"]), 0.0, 0.0))
            ),
        }
        for row in lower_bounds
    ]
    if any(
        float(row["predicted_transit_seconds"]) + args.observation_dwell_s
        > args.decision_budget_s + 1.0e-9
        for row in completed_checks
    ):
        raise ValueError("calibrated model would reject a completed calibration path")
    if not any(
        float(row["predicted_transit_seconds"]) + args.observation_dwell_s
        > float(row["source_execution_deadline_s"]) + 1.0e-9
        for row in timeout_checks
    ):
        raise ValueError("calibrated model does not reject any observed censoring deadline")
    payload = {
        "schema_version": "hm3d-cf2x-transit-timing-calibration-v1",
        "status": "CALIBRATION_PASS",
        "formal_result": False,
        "p07_task_validity_closed": False,
        "claim_limit": (
            "Receipt-calibrated public transit-time contract only. It is not a weak-baseline "
            "score, target-search metric, QD result, RFG result, or RL result."
        ),
        "time_model": model.to_dict(),
        "execution_profile": execution_profile,
        "execution_profile_sha256": canonical_sha256(execution_profile),
        "controller_tracking_profile": execution_profile["controller_tracking"],
        "controller_tracking_profile_sha256": canonical_sha256(
            execution_profile["controller_tracking"]
        ),
        "static_trace_safety_contract": safety_contract,
        "decision_budget_s": args.decision_budget_s,
        "observation_dwell_s": args.observation_dwell_s,
        "completed_transit_checks": completed_checks,
        "censored_timeout_checks": timeout_checks,
        "timeout_censoring_contract": (
            "A censored transit lower bound is the recorded physical execution deadline. "
            "Calibration-only timeout probes retain no evaluator truth and cannot enter replay."
        ),
        "source_evidence": [
            {"path": str(path), "sha256": _sha256(path)} for path in sorted(inputs)
        ],
        "identifiability": {
            "three_dimensional_length": "identified_by_upper_envelope",
            "turn_penalty": "unidentified_not_imputed",
            "vertical_penalty": "unidentified_not_imputed",
            "controller_convergence": "absorbed_in_tracking_margin_and_length_envelope",
        },
    }
    payload["calibration_record_sha256"] = canonical_sha256(payload)
    _write_new_json(args.output.expanduser().resolve(), payload)
    print(json.dumps({"status": payload["status"], "output": str(args.output.resolve())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
