"""Run a bounded U50/U150 default-versus-diffusion diagnostic from one discovery.

This runner is deliberately separate from ``run_t32_c3_forced_return_label``:
the latter produces the formal C3 U10--U500 return label and must not be
silently weakened for an early diagnostic.  This script replays the exact
same discovery command twice from episode start, first with the fixed default
candidate and then with the route-bound diffusion candidate.  It writes every
available U10--U500 curve point, marks the curve honestly incomplete before
U500, and has no training or formal-gate authority.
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


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for path in (ROOT, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import run_t32_c3_candidate_discovery as discovery  # noqa: E402
from t32_confirmed_return_curve import build_confirmed_return_curve  # noqa: E402


SCHEMA = "md_qd_swarm_t32_c3_prefix_paired_diagnostic_v2"
SUPPORTED_POLICY_UPDATES = frozenset({50, 150})
PREFIX_DISCOVERY_SCHEMA = "md_qd_swarm_t32_c3_prefix_horizon_discovery_smoke_v1"
U150_DISCOVERY_SCHEMA = "md_qd_swarm_t32_c3_u150_off_default_sparse_3d_stress_discovery_result_v2"
CURVE_KEYS = tuple(f"U{update}" for update in range(10, 501, 10))
DEFAULT_ROLE = "heuristic_default"
OPPORTUNITY_ROLE = "diffusion_opportunity"


class DiagnosticError(ValueError):
    """Raised before an Isaac process is launched."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise DiagnosticError(f"missing input: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _executor_binding() -> dict[str, Any]:
    """Bind the orchestration code as well as the child runner and inputs."""

    return _binding(Path(__file__).resolve())


def _read(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DiagnosticError(f"cannot read {label}: {path}") from exc
    if not isinstance(value, dict):
        raise DiagnosticError(f"{label} must be a JSON object")
    return value


def _write_new(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        raise DiagnosticError(f"refusing to overwrite diagnostic artifact: {path}")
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


def _replace_or_append(command: list[str], option: str, value: str) -> list[str]:
    output = list(command)
    count = output.count(option)
    if count > 1:
        raise DiagnosticError(f"base command contains {count} copies of {option}")
    if count == 0:
        return [*output, option, value]
    index = output.index(option)
    if index + 1 >= len(output):
        raise DiagnosticError(f"base command is missing a value for {option}")
    output[index + 1] = value
    return output


def _selected(source: dict[str, Any], role: str) -> dict[str, Any]:
    matches = [dict(row) for row in list(source.get("selected_actions") or []) if str(dict(row).get("role") or "") == role]
    if len(matches) != 1:
        raise DiagnosticError(f"source discovery must contain exactly one {role} action")
    action = dict(matches[0].get("action") or {})
    if not str(action.get("action_id") or ""):
        raise DiagnosticError(f"{role} action lacks action_id")
    route = dict(dict(action.get("metadata") or {}).get("public_route_contract") or {})
    if (
        route.get("public_only") is not True
        or route.get("evaluator_hidden_state_used") is not False
        or route.get("route_executable") is not True
        or not str(route.get("proposal_route_hash") or "")
        or not list(route.get("proposal_route_cells") or [])
    ):
        raise DiagnosticError(f"{role} action lacks a public, executable route binding")
    if role == OPPORTUNITY_ROLE and (
        route.get("endpoint_only_route_semantics") is True
        or len(list(route.get("proposal_route_cells") or [])) < 2
    ):
        raise DiagnosticError("diffusion diagnostic refuses endpoint-only route semantics")
    return {"role": role, "action": action, "route": route}


def _source_contract(source_path: Path, *, policy_updates: int) -> tuple[dict[str, Any], dict[str, Any]]:
    source = _read(source_path, label="prefix discovery result")
    expected_schema = PREFIX_DISCOVERY_SCHEMA if int(policy_updates) < 150 else U150_DISCOVERY_SCHEMA
    expected_status = "pass_c3_prefix_horizon_discovery_smoke" if int(policy_updates) < 150 else "pass_u150_off_default_stress_discovery"
    if source.get("schema") != expected_schema or source.get("status") != expected_status:
        raise DiagnosticError("source discovery schema/status does not match paired diagnostic horizon")
    if int(source.get("policy_updates", -1)) != int(policy_updates):
        raise DiagnosticError("source discovery horizon differs from paired diagnostic horizon")
    command = [str(value) for value in list(source.get("command") or [])]
    if len(command) < 2 or not Path(command[0]).is_file():
        raise DiagnosticError("source discovery has no executable Python command")
    candidate = dict(source.get("candidate_decision") or {})
    if not str(candidate.get("candidate_set_hash") or "") or int(candidate.get("update_index", -1)) < 0:
        raise DiagnosticError("source discovery lacks an exact candidate-set decision")
    selected = {
        DEFAULT_ROLE: _selected(source, DEFAULT_ROLE),
        OPPORTUNITY_ROLE: _selected(source, OPPORTUNITY_ROLE),
    }
    return source, {"command": command, "candidate": candidate, "selected": selected}


def _command_for(*, base: list[str], output: Path, action: dict[str, Any], candidate: dict[str, Any], policy_updates: int) -> list[str]:
    command = list(base)
    values = (
        ("--output-dir", str(output)),
        ("--policy-updates", str(int(policy_updates))),
        ("--t32-forced-oracle-evaluation-updates", str(int(policy_updates))),
        ("--t32-candidate-action-selector", "forced"),
        ("--t32-candidate-action-runtime-selector", "forced"),
        ("--t32-candidate-action-post-confirm-selector", "forced"),
        ("--t32-forced-candidate-action-id", str(action["action_id"])),
        ("--t32-forced-candidate-set-hash", str(candidate["candidate_set_hash"])),
        ("--t32-forced-decision-update-index", str(candidate["update_index"])),
    )
    for option, value in values:
        command = _replace_or_append(command, option, value)
    return command


def _plan(*, source_path: Path, output_root: Path, policy_updates: int) -> dict[str, Any]:
    if int(policy_updates) not in SUPPORTED_POLICY_UPDATES:
        raise DiagnosticError("paired diagnostic horizon must be U50 or U150")
    source, contract = _source_contract(source_path, policy_updates=int(policy_updates))
    if output_root.exists() or not output_root.is_relative_to(ROOT):
        raise DiagnosticError("output root must be fresh and project-local")
    actions: list[dict[str, Any]] = []
    for index, role in enumerate((DEFAULT_ROLE, OPPORTUNITY_ROLE)):
        item = dict(contract["selected"][role])
        output = output_root / "forced_replays" / f"action_{index:02d}_{role}"
        actions.append(
            {
                "action_index": index,
                "role": role,
                "action_id": str(item["action"]["action_id"]),
                "proposal_route_hash": str(item["route"]["proposal_route_hash"]),
                "proposal_route_cells": [int(cell) for cell in list(item["route"]["proposal_route_cells"])],
                "output_dir": str(output),
                "command": _command_for(
                    base=list(contract["command"]), output=output, action=item["action"], candidate=contract["candidate"], policy_updates=int(policy_updates)
                ),
            }
        )
    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "command_only",
        "executor": _executor_binding(),
        "formal_gate_authority": False,
        "training_authority": False,
        "claim_boundary": (
            f"One U{int(policy_updates)} same-seed default-versus-route-bound-diffusion diagnostic for the explicitly named "
            "off-default-route stress task. It is not a C3 gate, train label, generalization, C4/C5, validation, "
            "blind, sealed-final, or full-City result."
        ),
        "source_discovery": _binding(source_path),
        "source_seed": int(source.get("source_seed", -1)),
        "policy_updates": int(policy_updates),
        "candidate_set_hash": str(contract["candidate"]["candidate_set_hash"]),
        "public_state_hash": str(contract["candidate"].get("public_state_hash") or ""),
        "decision_context": str(contract["candidate"].get("context") or ""),
        "decision_update_index": int(contract["candidate"]["update_index"]),
        "actions": actions,
        "required_curve_keys": list(CURVE_KEYS),
        "success_rule": (
            f"diffusion confirmed@U{int(policy_updates)} > default confirmed@U{int(policy_updates)} "
            f"AND diffusion AUC-confirmed@U{int(policy_updates)} > default"
        ),
    }


def _report_for(gate: dict[str, Any], *, context: str, update: int) -> dict[str, Any] | None:
    for raw in list(gate.get("candidate_action_decision_reports") or []):
        row = dict(raw)
        if (
            str(row.get("t32_candidate_action_decision_context", row.get("decision_context", ""))) == context
            and int(row.get("t32_candidate_action_decision_policy_update_index", row.get("decision_update_index", -1))) == update
        ):
            return row
    return None


def _curve(gate: dict[str, Any]) -> dict[str, float | None]:
    raw = dict(gate.get("confirmed_return_curve") or {})
    if set(raw) != set(CURVE_KEYS):
        raise DiagnosticError("forced U150 gate lacks the U10...U500 curve")
    completed = int(gate.get("policy_update_count", -1))
    if completed < 0:
        raise DiagnosticError("forced U150 gate lacks completed policy updates")
    curve: dict[str, float | None] = {}
    for key in CURVE_KEYS:
        update = int(key[1:])
        value = raw[key]
        if update <= completed:
            if value is None or float(value) < 0.0:
                raise DiagnosticError("forced prefix curve lacks an observed nonnegative value")
            curve[key] = float(value)
        else:
            if value is not None:
                raise DiagnosticError("forced prefix curve fabricates an unobserved value")
            curve[key] = None
    return curve


def _horizon_curve_from_events(gate: dict[str, Any], *, policy_updates: int) -> tuple[dict[str, float | None], float]:
    """Rebuild the bounded return from the evaluator event source itself."""

    rebuilt = build_confirmed_return_curve(
        target_state_events=list(gate.get("target_state_events") or []),
        completed_policy_updates=int(policy_updates),
        curve_horizon_updates=500,
        curve_interval_updates=10,
        auc_horizons=(int(policy_updates),),
    )
    return (
        {
            key: (None if value is None else float(value))
            for key, value in dict(rebuilt["confirmed_return_curve"]).items()
        },
        float(dict(rebuilt["confirmed_auc_by_horizon"])[f"U{int(policy_updates)}"]),
    )


def _action_result(plan: dict[str, Any], action: dict[str, Any]) -> dict[str, Any]:
    policy_updates = int(plan["policy_updates"])
    output = Path(str(action["output_dir"])).resolve()
    output.mkdir(parents=True, exist_ok=False)
    log_path = output / "runtime_stdout_stderr.log"
    with log_path.open("x", encoding="utf-8", newline="\n") as stream:
        completed = subprocess.run(
            [str(value) for value in list(action["command"])],
            cwd=ROOT,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    gate_path = output / "gate_decision.json"
    promotion_error: str | None = None
    if completed.returncode == 0:
        try:
            gate = discovery._promote_after_child_exit(
                output=output,
                child_returncode=int(completed.returncode),
                expected_policy_updates=policy_updates,
                runner_path=Path(str(list(action["command"])[1])).resolve(),
            )
        except (discovery.DiscoveryError, OSError, KeyError, TypeError, ValueError) as exc:
            promotion_error = str(exc)
            gate = _read(gate_path, label="forced prefix gate") if gate_path.is_file() else {}
    else:
        gate = _read(gate_path, label="forced prefix gate") if gate_path.is_file() else {}
    row = _report_for(
        gate,
        context=str(plan["decision_context"]),
        update=int(plan["decision_update_index"]),
    )
    checks: dict[str, bool] = {
        "returncode_zero": completed.returncode == 0,
        "durable_gate": gate_path.is_file() and gate.get("live_run_state") == "process_exit_ready",
        "exact_requested_horizon": int(gate.get("policy_update_count", -1)) == policy_updates,
        "hidden_policy_false": gate.get("hidden_manifest_loaded_by_policy") is False,
        "safety_false": gate.get("quality_safety_rejected") is not True and gate.get("safety_terminated") is not True,
        "row_present": row is not None,
    }
    if row is not None:
        checks.update(
            {
                "candidate_set_hash": str(row.get("candidate_set_hash") or "") == str(plan["candidate_set_hash"]),
                "public_state_hash": str(row.get("public_state_hash") or "") == str(plan["public_state_hash"]),
                "forced_requested": row.get("forced_candidate_selector_requested") is True,
                "forced_applied": row.get("forced_candidate_selector_applied") is True,
                "forced_hash_match": row.get("forced_candidate_selector_hash_match") is True,
                "forced_update_match": row.get("forced_candidate_selector_update_match") is True,
                "action_id": str(row.get("actor_selected_action_id") or "") == str(action["action_id"]),
                "proposal_route_hash": str(row.get("candidate_action_bound_proposal_route_hash") or "") == str(action["proposal_route_hash"]),
                "route_chain_bound": row.get("candidate_action_route_matches_bound_proposal") is True,
                "route_execution": row.get("route_execution_ok") is True,
                "executed_route_hash": bool(str(row.get("executed_route_hash") or "")),
                "physical_response": row.get("physical_control_response_observed") is True
                and row.get("physical_control_trajectory_guard_intervened") is not True,
                "no_direct_default_override": int(row.get("heuristic_direct_override_count", 0) or 0) == 0,
            }
        )
    try:
        curve = _curve(gate)
        rebuilt_curve, auc_at_horizon = _horizon_curve_from_events(gate, policy_updates=policy_updates)
        checks["curve_u10_to_u500"] = curve == rebuilt_curve
    except (DiagnosticError, KeyError, TypeError, ValueError):
        curve = {}
        auc_at_horizon = None
        checks["curve_u10_to_u500"] = False
    curve_contract = dict(gate.get("confirmed_return_curve_contract") or {})
    checks["honest_prefix"] = (
        int(curve_contract.get("completed_policy_updates", -1)) == policy_updates
        and curve_contract.get("complete_through_curve_horizon") is (policy_updates >= 500)
    )
    result = {
        "action_index": int(action["action_index"]),
        "role": str(action["role"]),
        "action_id": str(action["action_id"]),
        "proposal_route_hash": str(action["proposal_route_hash"]),
        "output_dir": str(output),
        "runtime_log": _binding(log_path),
        "gate": _binding(gate_path) if gate_path.is_file() else None,
        "execution_returncode": int(completed.returncode),
        "parent_promotion_error": promotion_error,
        "checks": checks,
        "execution_valid": all(checks.values()),
        "confirmed_return_curve": curve,
        "confirmed_return_curve_contract": curve_contract,
        "confirmed_at_horizon": curve.get(f"U{policy_updates}"),
        "auc_confirmed_at_horizon": auc_at_horizon,
        "hidden_leakage": False,
    }
    _write_new(output / f"u{policy_updates}_forced_replay_result.json", result)
    return result


def _run_actions_sequentially(
    plan: dict[str, Any],
    actions: list[dict[str, Any]],
    *,
    action_runner: Any = _action_result,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Run the opportunity only after its same-manifest default is valid.

    A bounded diagnostic is still a live action sequence.  Starting the
    opportunity after an invalid default would consume a target-bearing replay
    with no admissible paired control, so it must be structurally impossible.
    """

    if [item.get("role") for item in actions] != [DEFAULT_ROLE, OPPORTUNITY_ROLE]:
        raise DiagnosticError("sequential paired action order drifted")
    default = dict(action_runner(plan, actions[0]))
    if default.get("execution_valid") is not True:
        return default, None
    return default, dict(action_runner(plan, actions[1]))


def _execute(plan_path: Path) -> dict[str, Any]:
    plan = _read(plan_path, label="prefix diagnostic plan")
    if plan.get("schema") != SCHEMA or plan.get("mode") != "command_only":
        raise DiagnosticError("unsupported prefix diagnostic plan")
    policy_updates = int(plan.get("policy_updates", -1))
    if policy_updates not in SUPPORTED_POLICY_UPDATES:
        raise DiagnosticError("diagnostic plan has an unsupported horizon")
    if dict(plan.get("executor") or {}) != _executor_binding():
        raise DiagnosticError("paired diagnostic executor drifted after command-only preflight")
    source = Path(str(dict(plan.get("source_discovery") or {}).get("path") or "")).resolve()
    if dict(plan.get("source_discovery") or {}) != _binding(source):
        raise DiagnosticError("source discovery binding drifted after command-only preflight")
    actions = [dict(item) for item in list(plan.get("actions") or [])]
    if [item.get("role") for item in actions] != [DEFAULT_ROLE, OPPORTUNITY_ROLE]:
        raise DiagnosticError("diagnostic plan action order drifted")
    default, opportunity = _run_actions_sequentially(plan, actions)
    results = [default] if opportunity is None else [default, opportunity]
    comparison = {
        f"default_confirmed_u{policy_updates}": default.get("confirmed_at_horizon"),
        f"opportunity_confirmed_u{policy_updates}": None if opportunity is None else opportunity.get("confirmed_at_horizon"),
        f"delta_confirmed_u{policy_updates}": (
            None
            if opportunity is None or default.get("confirmed_at_horizon") is None or opportunity.get("confirmed_at_horizon") is None
            else float(opportunity["confirmed_at_horizon"] - default["confirmed_at_horizon"])
        ),
        f"default_auc_confirmed_u{policy_updates}": default.get("auc_confirmed_at_horizon"),
        f"opportunity_auc_confirmed_u{policy_updates}": None if opportunity is None else opportunity.get("auc_confirmed_at_horizon"),
        f"delta_auc_confirmed_u{policy_updates}": (
            None
            if opportunity is None or default.get("auc_confirmed_at_horizon") is None or opportunity.get("auc_confirmed_at_horizon") is None
            else float(opportunity["auc_confirmed_at_horizon"] - default["auc_confirmed_at_horizon"])
        ),
    }
    comparison["opportunity_strictly_exceeds_default"] = (
        opportunity is not None
        and all(bool(row.get("execution_valid")) for row in results)
        and comparison[f"delta_confirmed_u{policy_updates}"] is not None
        and comparison[f"delta_auc_confirmed_u{policy_updates}"] is not None
        and float(comparison[f"delta_confirmed_u{policy_updates}"]) > 0.0
        and float(comparison[f"delta_auc_confirmed_u{policy_updates}"]) > 0.0
    )
    result = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "executed",
        "plan": _binding(plan_path),
        "policy_updates": policy_updates,
        "actions": results,
        "comparison": comparison,
        "opportunity_not_started_reason": (
            "same_manifest_default_execution_invalid" if opportunity is None else None
        ),
        "status": (
            f"fail_u{policy_updates}_default_execution_invalid_opportunity_not_started"
            if opportunity is None
            else f"pass_u{policy_updates}_opportunity_strictly_exceeds_default"
            if comparison["opportunity_strictly_exceeds_default"]
            else f"fail_u{policy_updates}_opportunity_does_not_strictly_exceed_default"
        ),
        "formal_gate_authority": False,
        "training_authority": False,
        "claim_boundary": plan["claim_boundary"],
    }
    _write_new(plan_path.parent / f"u{policy_updates}_paired_diagnostic_result.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    plan_parser = subparsers.add_parser("plan", help="CPU-only command and binding preflight")
    plan_parser.add_argument("--source-discovery", required=True, type=Path)
    plan_parser.add_argument("--output-root", required=True, type=Path)
    plan_parser.add_argument("--policy-updates", required=True, type=int, choices=sorted(SUPPORTED_POLICY_UPDATES))
    execute_parser = subparsers.add_parser("execute", help="run default then diffusion U50/U150 replays")
    execute_parser.add_argument("--plan", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.mode == "plan":
            plan = _plan(source_path=args.source_discovery.resolve(), output_root=args.output_root.resolve(), policy_updates=int(args.policy_updates))
            destination = args.output_root.resolve() / f"u{int(args.policy_updates)}_paired_diagnostic_plan.json"
            _write_new(destination, plan)
            print(json.dumps({"status": f"pass_u{int(args.policy_updates)}_paired_diagnostic_command_only", "plan": str(destination)}, sort_keys=True))
            return 0
        result = _execute(args.plan.resolve())
        print(json.dumps({"status": result["status"], "comparison": result["comparison"]}, sort_keys=True))
        return 0 if result["status"].startswith("pass_") else 1
    except (DiagnosticError, OSError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    raise SystemExit(main())
