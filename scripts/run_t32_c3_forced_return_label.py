"""Run one C3 forced action and emit a strict realized-return label."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import t32_c3_dispatch_loader as dispatch_contract
import build_t32_city_only_c3_forced_replay_binding as replay_binding_contract
from method.t32_qd_rl.closed_loop_labels import (
    C3_RETURN_WEIGHT_CONTRACT,
    C3_RETURN_WEIGHTS,
    ReturnWeights,
    build_candidate_return_label,
)
from method.t32_qd_rl.contracts import CandidateSet
from run_t32_c3_candidate_discovery import validate_discovery_result


RESULT_SCHEMA = "md_qd_swarm_t32_c3_forced_return_result_v1"
LABEL_SCHEMA = "md_qd_swarm_t32_c3_strict_closed_loop_label_v1"
EARLY_EFFICIENCY_HORIZON_UPDATES = 220
CONFIRMED_RETURN_CURVE_SCHEMA = "md_qd_swarm_t32_confirmed_return_curve_v1"
CONFIRMED_RETURN_CURVE_CONTRACT = "u10_to_u500_unique_confirmation_curve_v1"
CONFIRMED_RETURN_CURVE_KEYS = tuple(f"U{update}" for update in range(10, 501, 10))


class ForcedReturnError(ValueError):
    """Raised when forced execution cannot produce strict C3 evidence."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _validated_confirmed_return_curve(
    metrics: dict[str, Any], *, role: str
) -> dict[str, Any]:
    """Fail closed unless a complete coordinate-free U10...U500 curve exists.

    The live runner emits this evaluator-owned curve.  C3 labels must retain
    it verbatim rather than collapsing evidence to a few named horizons.
    """

    curve = dict(metrics.get("confirmed_return_curve") or {})
    contract = dict(metrics.get("confirmed_return_curve_contract") or {})
    # JSON artifacts are emitted with ``sort_keys=True``.  Once reloaded,
    # their mapping order is lexical (U10, U100, ..., U20), not numerical.
    # The observation contract constrains the *complete named point set* and
    # values, not a serializer-specific insertion order.  Iterate in the
    # canonical numeric order below, while accepting any JSON key ordering.
    if set(curve) != set(CONFIRMED_RETURN_CURVE_KEYS):
        raise ForcedReturnError(f"{role} lacks the exact U10...U500 confirmed-return curve")
    prior = -1.0
    for key in CONFIRMED_RETURN_CURVE_KEYS:
        value = curve.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ForcedReturnError(f"{role} confirmed-return curve is nonnumeric at {key}")
        numeric = float(value)
        if not math.isfinite(numeric) or numeric < 0.0 or numeric < prior:
            raise ForcedReturnError(f"{role} confirmed-return curve is not nondecreasing at {key}")
        prior = numeric
        curve[key] = numeric
    try:
        interval_updates = int(contract.get("curve_interval_updates", -1))
        horizon_updates = int(contract.get("curve_horizon_updates", -1))
        completed_updates = int(contract.get("completed_policy_updates", -1))
    except (TypeError, ValueError) as exc:
        raise ForcedReturnError(f"{role} confirmed-return curve contract has noninteger update bounds") from exc
    terminal_summary = metrics.get("confirmed@U500")
    if isinstance(terminal_summary, bool) or not isinstance(terminal_summary, (int, float)):
        raise ForcedReturnError(f"{role} lacks numeric confirmed@U500 summary")
    terminal_summary = float(terminal_summary)
    if not math.isfinite(terminal_summary):
        raise ForcedReturnError(f"{role} confirmed@U500 summary is nonfinite")
    if (
        contract.get("schema") != CONFIRMED_RETURN_CURVE_SCHEMA
        or contract.get("event_source") != "target_confirmed_release_agents"
        or list(contract.get("event_fields_consumed") or [])
        != ["event", "target_index", "policy_update_index"]
        or contract.get("hidden_coordinates_consumed") is not False
        or contract.get("unique_confirmation_rule") != "earliest_confirmation_per_target_index"
        or interval_updates != 10
        or horizon_updates != 500
        or completed_updates < 500
        or contract.get("complete_through_curve_horizon") is not True
    ):
        raise ForcedReturnError(f"{role} confirmed-return curve contract is incomplete or unsafe")
    if abs(terminal_summary - curve["U500"]) > 1.0e-9:
        raise ForcedReturnError(f"{role} U500 summary disagrees with its confirmed-return curve")
    return {
        "curve": curve,
        "contract": contract,
        "sha256": _canonical_hash({"curve": curve, "contract": contract}),
    }


def _validate_label_confirmed_return_curves(payload: dict[str, Any]) -> None:
    """Validate the complete curve pair added by the active v4 contract."""

    if payload.get("observation_contract") != CONFIRMED_RETURN_CURVE_CONTRACT:
        return
    candidate_curve = dict(payload.get("confirmed_return_curve") or {})
    baseline_curve = dict(payload.get("baseline_confirmed_return_curve") or {})
    delta_curve = dict(payload.get("delta_confirmed_return_curve") or {})
    contract = dict(payload.get("confirmed_return_curve_contract") or {})
    if (
        set(candidate_curve) != set(CONFIRMED_RETURN_CURVE_KEYS)
        or set(baseline_curve) != set(CONFIRMED_RETURN_CURVE_KEYS)
        or set(delta_curve) != set(CONFIRMED_RETURN_CURVE_KEYS)
    ):
        raise ForcedReturnError("C3 label lacks the exact U10...U500 candidate/default/delta curves")
    bound_contract = {
        "curve": candidate_curve,
        "contract": contract,
    }
    if str(payload.get("confirmed_return_curve_sha256") or "") != _canonical_hash(bound_contract):
        raise ForcedReturnError("C3 label confirmed-return curve hash mismatch")
    baseline_contract = dict(payload.get("baseline_confirmed_return_curve_contract") or {})
    if str(payload.get("baseline_confirmed_return_curve_sha256") or "") != _canonical_hash(
        {"curve": baseline_curve, "contract": baseline_contract}
    ):
        raise ForcedReturnError("C3 label baseline confirmed-return curve hash mismatch")
    for key in CONFIRMED_RETURN_CURVE_KEYS:
        candidate = candidate_curve.get(key)
        baseline = baseline_curve.get(key)
        delta = delta_curve.get(key)
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in (candidate, baseline, delta)):
            raise ForcedReturnError(f"C3 label has a nonnumeric confirmed-return curve value at {key}")
        if abs(float(delta) - (float(candidate) - float(baseline))) > 1.0e-9:
            raise ForcedReturnError(f"C3 label confirmed-return delta disagrees at {key}")
    if (
        contract.get("schema") != CONFIRMED_RETURN_CURVE_SCHEMA
        or baseline_contract.get("schema") != CONFIRMED_RETURN_CURVE_SCHEMA
        or contract.get("hidden_coordinates_consumed") is not False
        or baseline_contract.get("hidden_coordinates_consumed") is not False
        or int(contract.get("curve_horizon_updates", -1)) != 500
        or int(baseline_contract.get("curve_horizon_updates", -1)) != 500
        or contract.get("complete_through_curve_horizon") is not True
        or baseline_contract.get("complete_through_curve_horizon") is not True
    ):
        raise ForcedReturnError("C3 label curve contract is incomplete or consumes hidden coordinates")


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ForcedReturnError(f"expected JSON object: {path}")
    return payload


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    """Publish a launch artifact once; preflight bindings must never be replaced."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise ForcedReturnError(f"refusing to overwrite immutable forced artifact: {path}") from exc


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    return {
        "path": str(path),
        "sha256": _sha(path),
        "size_bytes": path.stat().st_size,
    }


def _write_live_launch_record(
    path: Path,
    *,
    command_plan_path: Path,
    action_index: int,
    output_dir: Path,
    supplied_baseline_path: Path | None,
    expected_baseline: dict[str, Any] | None,
) -> dict[str, Any]:
    """Record a live invocation before reading a non-default baseline payload.

    This is deliberately a prelaunch record: it proves only that the runner
    began validating the immutable plan and its invocation bridge.  It must
    never be used as evidence that Isaac or the selected candidate executed.
    """
    payload = {
        "schema": "md_qd_swarm_t32_c3_forced_return_launch_record_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "entrypoint": _binding(Path(__file__)),
        "command_plan": _binding(command_plan_path),
        "action_index": int(action_index),
        "output_dir": str(output_dir.resolve()),
        "supplied_baseline_result_path": (
            str(supplied_baseline_path.resolve()) if supplied_baseline_path is not None else None
        ),
        "expected_baseline_result": expected_baseline,
        "status": "recorded_before_baseline_payload_validation",
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": (
            "Invocation-bridge provenance only. This is not an Isaac start, "
            "candidate execution, return label, C3, RL, QD, validation, blind, "
            "or generalization result."
        ),
    }
    _write_new(path, payload)
    return payload


def _replace_or_append(command: list[Any], flag: str, value: str) -> list[str]:
    output = [str(item) for item in command]
    positions = [index for index, item in enumerate(output[:-1]) if item == flag]
    if positions:
        output[positions[-1] + 1] = str(value)
    else:
        output.extend([flag, str(value)])
    return output


def _report_for(gate: dict[str, Any], *, context: str, update: int) -> dict[str, Any] | None:
    for raw in gate.get("candidate_action_decision_reports") or []:
        if not isinstance(raw, dict):
            continue
        row_context = str(raw.get("t32_candidate_action_decision_context", raw.get("decision_context", "")))
        row_update = int(raw.get("t32_candidate_action_decision_policy_update_index", raw.get("decision_update_index", -999)))
        if row_context == context and row_update == int(update):
            return dict(raw)
    return None


def _confirmed_auc(gate: dict[str, Any], *, horizon_update: int) -> float:
    """Area under the unique confirmed-target count through a fixed horizon.

    This is computed from evaluator-owned confirmation events after the live
    rollout has ended.  It never exposes target coordinates to candidate
    generation, route selection, or selector features.
    """

    from t32_confirmed_return_curve import ConfirmedReturnCurveError, build_confirmed_return_curve

    try:
        metrics = build_confirmed_return_curve(
            target_state_events=list(gate.get("target_state_events") or []),
            completed_policy_updates=int(gate.get("policy_update_count", horizon_update) or horizon_update),
            curve_horizon_updates=max(10, ((int(horizon_update) + 9) // 10) * 10),
            curve_interval_updates=10,
            auc_horizons=(int(horizon_update),),
        )
    except ConfirmedReturnCurveError as exc:
        raise ForcedReturnError(str(exc)) from exc
    return float(dict(metrics["confirmed_auc_by_horizon"])[f"U{int(horizon_update)}"])


def _quality_metrics(gate: dict[str, Any], *, route_executed: bool, safety_fail: bool) -> dict[str, Any]:
    confirmed = dict(gate.get("confirmed_by_budget") or {})
    curve = dict(gate.get("confirmed_return_curve") or {})
    return {
        "confirmed@U120": float(confirmed.get("U120", 0.0)),
        "confirmed@U220": float(confirmed.get("U220", 0.0)),
        "confirmed@U440": float(confirmed.get("U440", 0.0)),
        "confirmed@U500": float(confirmed.get("U500", 0.0)),
        "confirmed_return_curve": curve,
        "confirmed_return_curve_contract": dict(gate.get("confirmed_return_curve_contract") or {}),
        "AURC-confirmed": float(gate.get("aurc_confirmed", 0.0) or 0.0),
        "AUC-confirmed@U220": _confirmed_auc(
            gate,
            horizon_update=EARLY_EFFICIENCY_HORIZON_UPDATES,
        ),
        "QD-score": float(gate.get("corrected_qd_score", gate.get("qd_score", 0.0)) or 0.0),
        "route_executed": bool(route_executed),
        "safety_fail": bool(safety_fail),
        "hidden_leakage": False,
        # Team duplicate coverage is not yet a realized-return telemetry field.
        # Unknown must remain unknown; zero would falsely assert no overlap.
        "duplicate_coverage_delta": None,
        "duplicate_coverage_status": "unknown_not_measured",
        "missed_target_delta": 0.0,
        "time_to_k_updates": dict(gate.get("time_to_k_updates") or {}),
    }


def validate_label_payload(payload: dict[str, Any], *, expected_return_contract: str | None = None) -> None:
    if payload.get("schema") != LABEL_SCHEMA:
        raise ForcedReturnError("wrong C3 label schema")
    if payload.get("closed_loop_label_training_eligible") is not True:
        raise ForcedReturnError("C3 label is not training eligible")
    if not str(payload.get("closed_loop_label_join_contract_status") or "").startswith("strict"):
        raise ForcedReturnError("C3 label is not a strict join")
    if (
        payload.get("route_executed") is not True
        or not str(payload.get("route_hash") or "")
        or not str(payload.get("executed_route_hash") or "")
        or payload.get("hidden_leakage") is not False
    ):
        raise ForcedReturnError("C3 label lacks route/executed-route or leakage evidence")
    if not str(payload.get("candidate_set_hash") or "") or not str(payload.get("candidate_action_id") or ""):
        raise ForcedReturnError("C3 label lacks CandidateSet/action identity")
    allowed_contracts = {
        C3_RETURN_WEIGHT_CONTRACT,
        "t32_c3_primary_long_horizon_u500_return_v1",
        "t32_c3_primary_task_return_v1",
    }
    if payload.get("return_weight_contract") not in allowed_contracts:
        raise ForcedReturnError("C3 label has wrong return-weight contract")
    if expected_return_contract is not None and payload.get("return_weight_contract") != expected_return_contract:
        raise ForcedReturnError("C3 label does not match the dispatch return-weight contract")
    weights = dict(payload.get("return_weights") or {})
    if float(weights.get("qd_score", -1)) != 0.0 or float(weights.get("duplicate_coverage", -1)) != 0.0:
        raise ForcedReturnError("C3 label gives QD/F6 nonzero return weight")
    if payload.get("return_weight_contract") == C3_RETURN_WEIGHT_CONTRACT:
        if float(weights.get("aurc_confirmed_u220", -1.0)) <= 0.0:
            raise ForcedReturnError("early-efficiency C3 label lacks positive U220 AUC weight")
        if float(weights.get("confirmed_u500", -1.0)) != 0.0:
            raise ForcedReturnError("early-efficiency C3 label must keep U500 outside the ranking return")
    if payload.get("snapshot_clone") is not False or payload.get("formal_oracle_claim") is not False:
        raise ForcedReturnError("C3 label overstates replay semantics")
    _validate_label_confirmed_return_curves(payload)


def _raw_result_metrics(result: dict[str, Any]) -> dict[str, Any]:
    metrics = dict(result.get("rollout_metrics") or {})
    if result.get("status") != "pass_c3_forced_return" or not metrics:
        raise ForcedReturnError("baseline forced result is absent or failed")
    return metrics


def build_parser() -> argparse.ArgumentParser:
    """Return the executable CLI contract for source-bound dispatch builders."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True, type=Path)
    parser.add_argument("--discovery-result", required=True, type=Path)
    parser.add_argument("--action-index", required=True, type=int)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--baseline-result", type=Path, default=None)
    parser.add_argument("--replay-binding", type=Path, default=None)
    parser.add_argument("--action-authorization", type=Path, default=None)
    parser.add_argument("--command-only", action="store_true")
    return parser


def _validate_selected_action_role(
    *,
    manifest: dict[str, Any],
    selected_row: dict[str, Any],
    action: dict[str, Any],
    action_index: int,
    decision: dict[str, Any],
) -> dict[str, Any] | None:
    """Bind a forced replay to the dispatch's immutable source-family role."""

    forced_order = list(dict(manifest.get("command_plan") or {}).get("forced_action_order") or [])
    if not 0 <= int(action_index) < len(forced_order):
        raise ForcedReturnError("dispatch lacks an expected role for the selected forced action")
    expected = dict(forced_order[int(action_index)])
    role = str(selected_row.get("role") or "")
    if int(expected.get("action_index", -1)) != int(action_index) or str(expected.get("expected_role") or "") != role:
        raise ForcedReturnError("selected discovery action does not match the dispatch action-role order")
    family = expected.get("opportunity_family")
    lineage = selected_row.get("opportunity_family_lineage")
    if family is None:
        if lineage not in (None, {}):
            raise ForcedReturnError("non-opportunity forced action unexpectedly carries family lineage")
        return None
    if not isinstance(lineage, dict):
        raise ForcedReturnError("City-Lite opportunity forced action is missing family lineage")
    if (
        lineage.get("role") != family
        or int(lineage.get("action_index", -1)) != int(action_index)
        or lineage.get("candidate_action_id") != action.get("action_id")
        or lineage.get("candidate_set_hash") != decision.get("candidate_set_hash")
        or lineage.get("public_state_hash") != decision.get("public_state_hash")
        or lineage.get("primary_source") != action.get("primary_source")
        or list(lineage.get("candidate_source_signature") or [])
        != sorted(str(source) for source in action.get("candidate_sources") or [])
    ):
        raise ForcedReturnError("City-Lite opportunity family lineage is stale or ambiguous")
    return dict(lineage)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.command_only and args.action_authorization is not None:
        raise SystemExit("command-only forced replay must not receive a live action authorization")
    manifest_path = args.job_manifest.resolve()
    discovery_path = args.discovery_result.resolve()
    recovery_output: tuple[Path, int] | None = None
    if args.replay_binding is not None:
        manifest = replay_binding_contract.validate(
            args.replay_binding.resolve(), manifest_path=manifest_path, discovery_path=discovery_path
        )
        recovery_output = replay_binding_contract.permitted_recovery_output_dir(
            args.replay_binding.resolve(), manifest_path=manifest_path, discovery_path=discovery_path
        )
    else:
        manifest = dispatch_contract.validate(manifest_path)
    discovery = _read(discovery_path)
    validate_discovery_result(discovery)
    if str(dict(discovery.get("dispatch_manifest") or {}).get("sha256") or "") != _sha(manifest_path):
        raise SystemExit("discovery result is bound to a different dispatch")
    selected = list(discovery.get("selected_actions") or [])
    if not 0 <= int(args.action_index) < len(selected):
        raise SystemExit("action index is outside the selected C3 slate")
    selected_row = dict(selected[int(args.action_index)])
    action = dict(selected_row.get("action") or {})
    action_id = str(action.get("action_id") or "")
    bound_public_route_contract = dict(
        dict(action.get("metadata") or {}).get("public_route_contract") or {}
    )
    bound_proposal_route_hash = str(
        bound_public_route_contract.get("proposal_route_hash") or ""
    )
    decision = dict(discovery["decision"])
    candidate_set = CandidateSet.from_decision_row(dict(decision["candidate_set"]))
    candidate_set.get_action(action_id)
    opportunity_family_lineage = _validate_selected_action_role(
        manifest=manifest,
        selected_row=selected_row,
        action=action,
        action_index=int(args.action_index),
        decision=decision,
    )
    output = args.output_dir.resolve()
    discovery_root = discovery_path.parent.resolve()
    expected_parent = (discovery_root / "forced_returns").resolve()
    ordinary_output = output.parent == expected_parent and output.name == f"action_{int(args.action_index):02d}"
    recovery_output_allowed = recovery_output is not None and int(args.action_index) == recovery_output[1] and output == recovery_output[0]
    if not ordinary_output and not recovery_output_allowed:
        raise SystemExit("forced output is not the isolated action shard under its discovery job")
    command_plan_path = output / "c3_forced_return_command_plan.json"
    launch_record_path = output / "c3_forced_return_launch_record.json"
    output.mkdir(parents=True, exist_ok=True)
    if not args.command_only:
        if not command_plan_path.is_file():
            raise SystemExit("actual forced execution requires the immutable command-only plan")
        frozen_plan = _read(command_plan_path)
        frozen_baseline: dict[str, Any] | None = None
        supplied_baseline: Path | None = None
        if int(args.action_index) != 0:
            frozen_baseline = dict(frozen_plan.get("baseline_result") or {})
            supplied_baseline = args.baseline_result.resolve() if args.baseline_result is not None else None
        if int(args.action_index) != 0:
            if supplied_baseline is None:
                raise SystemExit("immutable command-only plan requires a baseline result")
            if (
                not frozen_baseline
                or Path(str(frozen_baseline.get("path") or "")).resolve() != supplied_baseline
            ):
                raise SystemExit("immutable command-only plan baseline input does not match this execution")
    baseline_path: Path | None = None
    baseline_binding: dict[str, str] | None = None
    if int(args.action_index) == 0:
        if args.baseline_result is not None:
            raise SystemExit("the heuristic default must not receive a baseline result")
    else:
        if args.baseline_result is None:
            raise SystemExit("non-default action requires --baseline-result before command-only preflight")
        baseline_path = args.baseline_result.resolve()
        baseline_result_for_binding = _read(baseline_path)
        if (
            baseline_result_for_binding.get("status") != "pass_c3_forced_return"
            or baseline_result_for_binding.get("candidate_set_hash")
            != str(decision["candidate_set_hash"])
            or baseline_result_for_binding.get("public_state_hash")
            != str(decision["public_state_hash"])
            or baseline_result_for_binding.get("action_role") != "heuristic_default"
        ):
            raise SystemExit("baseline result is not the same-state passing heuristic default")
        baseline_binding = {"path": str(baseline_path), "sha256": _sha(baseline_path)}

    source_plan_path = Path(str(dict(discovery["source_plan"])["path"])).resolve()
    if not source_plan_path.is_file() or _sha(source_plan_path) != str(dict(discovery["source_plan"])["sha256"]):
        raise SystemExit("candidate discovery plan binding is stale")
    source_plan = _read(source_plan_path)
    command = [str(value) for value in source_plan.get("e8g_command") or []]
    if len(command) < 2:
        raise SystemExit("candidate discovery plan has no executable E8g command")
    command = _replace_or_append(command, "--output-dir", str(output))
    command = _replace_or_append(command, "--policy-updates", str(manifest["budget"]["forced_return_policy_updates"]))
    command = _replace_or_append(
        command, "--t32-forced-oracle-evaluation-updates",
        str(manifest["budget"]["forced_return_policy_updates"]),
    )
    for flag, value in (
        ("--t32-candidate-action-selector", "forced"),
        ("--t32-candidate-action-runtime-selector", "forced"),
        ("--t32-candidate-action-post-confirm-selector", "forced"),
        ("--t32-forced-candidate-action-id", action_id),
        ("--t32-forced-candidate-set-hash", str(decision["candidate_set_hash"])),
        ("--t32-forced-decision-update-index", str(decision["update_index"])),
    ):
        command = _replace_or_append(command, flag, value)
    plan = {
        "schema": "md_qd_swarm_t32_c3_forced_return_plan_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dispatch_manifest": {
            "path": str(manifest_path),
            "sha256": _sha(manifest_path),
            "payload_sha256": str(manifest.get("payload_sha256") or ""),
        },
        "job_manifest_payload_sha256": str(manifest.get("payload_sha256") or ""),
        "entrypoint": {"path": str(Path(__file__).resolve()), "sha256": _sha(Path(__file__).resolve())},
        "replay_binding": (
            {"path": str(args.replay_binding.resolve()), "sha256": _sha(args.replay_binding.resolve())}
            if args.replay_binding is not None else None
        ),
        "discovery_result": {"path": str(discovery_path), "sha256": _sha(discovery_path)},
        "baseline_result": baseline_binding,
        "action_index": int(args.action_index),
        "action_id": action_id,
        "action_role": str(selected_row.get("role") or ""),
        "opportunity_family_lineage": opportunity_family_lineage,
        "candidate_set_hash": str(decision["candidate_set_hash"]),
        "public_state_hash": str(decision["public_state_hash"]),
        "decision_context": str(decision["context"]),
        "decision_update_index": int(decision["update_index"]),
        "e8g_command": command,
        "command_only": True,
        "plan_role": "command_only_preflight",
        "gate_status": "pass_c3_forced_return_command_only",
        "isaac_started": False,
        "snapshot_clone": False,
        "replay_mode": "replay_from_episode_start",
        "formal_oracle_claim": False,
    }
    if args.command_only:
        _write_new(command_plan_path, plan)
        print(json.dumps(plan, sort_keys=True))
        return 0

    command_plan = _read(command_plan_path)
    if (
        command_plan.get("schema") != plan["schema"]
        or command_plan.get("command_only") is not True
        or command_plan.get("plan_role") != "command_only_preflight"
        or command_plan.get("e8g_command") != command
        or command_plan.get("candidate_set_hash") != plan["candidate_set_hash"]
        or command_plan.get("public_state_hash") != plan["public_state_hash"]
        or int(command_plan.get("action_index", -1)) != int(args.action_index)
        or command_plan.get("action_role") != plan["action_role"]
        or command_plan.get("opportunity_family_lineage") != plan["opportunity_family_lineage"]
        or command_plan.get("entrypoint") != plan["entrypoint"]
        or command_plan.get("replay_binding") != plan["replay_binding"]
        or command_plan.get("baseline_result") != plan["baseline_result"]
    ):
        raise SystemExit("immutable command-only plan does not match this forced execution")
    if args.action_authorization is None:
        raise SystemExit("actual forced replay requires a same-contract one-action authorization")
    authorization_path = args.action_authorization.resolve()
    authorization = dispatch_contract.validate_action_authorization(
        authorization_path,
        manifest_path=manifest_path,
        manifest=manifest,
        job=next(
            dict(row) for row in manifest.get("jobs") or []
            if str(row.get("job_id") or "") == str(discovery.get("job_id") or "")
        ),
        action_kind="forced_return",
        action_index=int(args.action_index),
        output_dir=output,
        entrypoint=Path(__file__).resolve(),
    )
    consumption = dispatch_contract.consume_action_authorization(
        authorization,
        authorization_path=authorization_path,
        output_dir=output,
    )
    _write_live_launch_record(
        launch_record_path,
        command_plan_path=command_plan_path,
        action_index=int(args.action_index),
        output_dir=output,
        supplied_baseline_path=baseline_path,
        expected_baseline=baseline_binding,
    )
    runtime_log_path = output / "c3_forced_return_runtime_stdout_stderr.log"
    execution_plan_path = output / "c3_forced_return_execution_plan.json"
    execution_plan = {
        **plan,
        "command_only": False,
        "plan_role": "execution_launch",
        "gate_status": "constructed_c3_forced_return_execution_launch",
        "command_plan": {"path": str(command_plan_path), "sha256": _sha(command_plan_path)},
        "action_authorization": {"path": str(authorization_path), "sha256": _sha(authorization_path)},
        "authorization_consumption": consumption,
        "launch_record": _binding(launch_record_path),
        "runtime_stdout_stderr_log": {"path": str(runtime_log_path)},
        "isaac_started": True,
    }
    _write_new(execution_plan_path, execution_plan)
    with runtime_log_path.open("x", encoding="utf-8", newline="\n") as runtime_log:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=runtime_log,
            stderr=subprocess.STDOUT,
        )
    gate_path = output / "gate_decision.json"
    gate = _read(gate_path) if gate_path.is_file() else {}
    row = _report_for(
        gate,
        context=str(decision["context"]),
        update=int(decision["update_index"]),
    )
    checks: dict[str, bool] = {
        "execution_returncode_zero": completed.returncode == 0,
        "gate_exists": gate_path.is_file(),
        "target_decision_exists": row is not None,
    }
    actual_sensor_tube_audit = dict(gate.get("actual_target_sensor_tube_audit") or {})
    if int(args.action_index) == 0:
        checks.update(
            {
                "fixed_default_actual_sensor_tube_audit_present": (
                    actual_sensor_tube_audit.get("schema")
                    == "md_qd_swarm_t32_actual_target_sensor_tube_audit_v1"
                    and actual_sensor_tube_audit.get("authority")
                    == "evaluator_only_actual_robot_pose_visibility"
                    and actual_sensor_tube_audit.get("target_coordinates_emitted") is False
                ),
                "fixed_default_actual_sensor_tube_exclusion": int(
                    actual_sensor_tube_audit.get("first_visible_target_count", -1)
                ) == 0,
            }
        )
    if row is not None:
        checks.update({
            "candidate_set_hash_match": str(row.get("candidate_set_hash") or "") == str(decision["candidate_set_hash"]),
            "public_state_hash_match": str(row.get("public_state_hash") or "") == str(decision["public_state_hash"]),
            "forced_selector_requested": bool(row.get("forced_candidate_selector_requested")),
            "forced_selector_applied": bool(row.get("forced_candidate_selector_applied")),
            "forced_hash_match": bool(row.get("forced_candidate_selector_hash_match")),
            "forced_update_match": bool(row.get("forced_candidate_selector_update_match")),
            "selected_action_match": str(row.get("actor_selected_action_id") or "") == action_id,
            "bound_proposal_route_hash_present": bool(bound_proposal_route_hash),
            "bound_proposal_route_hash_match": str(
                row.get("candidate_action_bound_proposal_route_hash") or ""
            ) == bound_proposal_route_hash,
            "bound_proposal_route_chain_match": bool(
                row.get("candidate_action_route_matches_bound_proposal")
            ),
            "route_execution_ok": bool(row.get("route_execution_ok")),
            "route_hash_present": bool(row.get("route_hash")),
            "executed_route_hash_present": bool(row.get("executed_route_hash")),
            "executed_route_hash_source": str(row.get("executed_route_hash_source")) == "per_decision_control_response_v1",
            "physical_control_handoff": bool(row.get("physical_control_handoff_applied"))
            and bool(row.get("physical_control_route_head_matches_command")),
            "physical_response_observed": bool(row.get("physical_control_response_observed"))
            and not bool(row.get("physical_control_trajectory_guard_intervened")),
            "no_direct_heuristic_override": int(row.get("heuristic_direct_override_count", 0) or 0) == 0,
        })
    candidate_curve_binding: dict[str, Any] | None = None
    try:
        candidate_curve_binding = _validated_confirmed_return_curve(
            {
                "confirmed_return_curve": gate.get("confirmed_return_curve"),
                "confirmed_return_curve_contract": gate.get("confirmed_return_curve_contract"),
                "confirmed@U500": dict(gate.get("confirmed_by_budget") or {}).get("U500"),
            },
            role="forced action",
        )
        checks["confirmed_return_curve_u10_to_u500_complete"] = True
    except ForcedReturnError:
        checks["confirmed_return_curve_u10_to_u500_complete"] = False
    route_executed = bool(checks) and all(checks.values())
    safety_fail = bool(
        gate.get("quality_safety_rejected", False)
        or gate.get("safety_terminated", False)
        or (row or {}).get("physical_control_trajectory_guard_intervened", False)
    )
    rollout_metrics = _quality_metrics(gate, route_executed=route_executed, safety_fail=safety_fail)
    result = {
        "schema": RESULT_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "pass_c3_forced_return" if route_executed and not safety_fail else "fail_c3_forced_return",
        "execution_returncode": int(completed.returncode),
        "activation_checks": checks,
        "dispatch_manifest": {"path": str(manifest_path), "sha256": _sha(manifest_path)},
        "discovery_result": {"path": str(discovery_path), "sha256": _sha(discovery_path)},
        "command_plan": {"path": str(command_plan_path), "sha256": _sha(command_plan_path)},
        "action_authorization": {"path": str(authorization_path), "sha256": _sha(authorization_path)},
        "authorization_consumption": consumption,
        "execution_plan": {"path": str(execution_plan_path), "sha256": _sha(execution_plan_path)},
        "runtime_stdout_stderr_log": {"path": str(runtime_log_path), "sha256": _sha(runtime_log_path)},
        "source_gate": {"path": str(gate_path), "sha256": _sha(gate_path)} if gate_path.is_file() else {},
        "layout_id": discovery["layout_id"],
        "base_seed": discovery["base_seed"],
        "scenario_cell_id": discovery["scenario_cell_id"],
        "candidate_set_hash": str(decision["candidate_set_hash"]),
        "public_state_hash": str(decision["public_state_hash"]),
        "candidate_action_id": action_id,
        "action_index": int(args.action_index),
        "action_role": selected_row.get("role"),
        "opportunity_family_lineage": opportunity_family_lineage,
        "decision_context": str(decision["context"]),
        "decision_update_index": int(decision["update_index"]),
        "route_hash": str((row or {}).get("route_hash") or ""),
        "executed_route_hash": str((row or {}).get("executed_route_hash") or ""),
        "bound_proposal_route_hash": bound_proposal_route_hash,
        "bound_proposal_route_cells": [
            int(value)
            for value in list(bound_public_route_contract.get("proposal_route_cells") or [])
        ],
        "rollout_metrics": rollout_metrics,
        "f6_telemetry": {
            "duplicate_coverage": gate.get("duplicate_coverage"),
            "weight_in_return": 0.0,
        },
        "actual_target_sensor_tube_audit": {
            "schema": actual_sensor_tube_audit.get("schema"),
            "authority": actual_sensor_tube_audit.get("authority"),
            "visibility_model": actual_sensor_tube_audit.get("visibility_model"),
            "raw_lidar_semantic_target_classifier": actual_sensor_tube_audit.get(
                "raw_lidar_semantic_target_classifier"
            ),
            "first_visible_target_count": actual_sensor_tube_audit.get(
                "first_visible_target_count"
            ),
            "target_coordinates_emitted": actual_sensor_tube_audit.get(
                "target_coordinates_emitted"
            ),
            "fixed_default_exclusion_required": int(args.action_index) == 0,
            "fixed_default_exclusion_passed": (
                None
                if int(args.action_index) != 0
                else int(actual_sensor_tube_audit.get("first_visible_target_count", -1)) == 0
            ),
        },
        "f9_stratum": {
            "role": selected_row.get("role"),
            "weight_in_actor_features": 0.0,
        },
        "hidden_leakage": False,
        "snapshot_clone": False,
        "replay_mode": "replay_from_episode_start",
        "formal_oracle_claim": False,
    }
    result_path = output / "c3_forced_return_result.json"
    _write(result_path, result)
    if result["status"] != "pass_c3_forced_return":
        return 1

    baseline_result = result
    if int(args.action_index) != 0:
        assert baseline_path is not None
        baseline_result = _read(baseline_path)
        if (
            baseline_result.get("candidate_set_hash") != result["candidate_set_hash"]
            or baseline_result.get("public_state_hash") != result["public_state_hash"]
            or baseline_result.get("action_role") != "heuristic_default"
        ):
            raise SystemExit("baseline result is not the same-state heuristic default")
    return_contract = dict(manifest.get("return_contract") or {})
    return_name = str(return_contract.get("name") or C3_RETURN_WEIGHT_CONTRACT)
    return_weights = ReturnWeights(**dict(return_contract.get("weights") or {}))
    baseline_metrics = _raw_result_metrics(baseline_result)
    baseline_curve_binding = _validated_confirmed_return_curve(
        baseline_metrics,
        role="same-state default",
    )
    if candidate_curve_binding is None:
        raise ForcedReturnError("passing forced result has no valid U10...U500 confirmed-return curve")
    label = build_candidate_return_label(
        candidate_set=candidate_set,
        candidate_action_id=action_id,
        rollout_metrics=rollout_metrics,
        baseline_metrics=baseline_metrics,
        weights=return_weights,
    ).to_dict()
    label.update({
        "schema": LABEL_SCHEMA,
        "layout_id": discovery["layout_id"],
        "base_seed": discovery["base_seed"],
        "scenario_cell_id": discovery["scenario_cell_id"],
        "public_state_hash": str(decision["public_state_hash"]),
        "decision_context": str(decision["context"]),
        "decision_update_index": int(decision["update_index"]),
        "route_hash": result["route_hash"],
        "executed_route_hash": result["executed_route_hash"],
        "closed_loop_label_training_eligible": bool(route_executed and not safety_fail),
        "closed_loop_label_join_contract_status": "strict_same_candidate_set_replay_from_episode_start_v1",
        "return_weight_contract": return_name,
        "return_weights": dict(return_contract["weights"]),
        "observation_contract": CONFIRMED_RETURN_CURVE_CONTRACT,
        "confirmed_return_curve": candidate_curve_binding["curve"],
        "baseline_confirmed_return_curve": baseline_curve_binding["curve"],
        "delta_confirmed_return_curve": {
            key: float(candidate_curve_binding["curve"][key] - baseline_curve_binding["curve"][key])
            for key in CONFIRMED_RETURN_CURVE_KEYS
        },
        "confirmed_return_curve_contract": candidate_curve_binding["contract"],
        "baseline_confirmed_return_curve_contract": baseline_curve_binding["contract"],
        "confirmed_return_curve_sha256": candidate_curve_binding["sha256"],
        "baseline_confirmed_return_curve_sha256": baseline_curve_binding["sha256"],
        "hidden_leakage": False,
        "snapshot_clone": False,
        "formal_oracle_claim": False,
        "source_forced_result": {"path": str(result_path), "sha256": _sha(result_path)},
    })
    validate_label_payload(label, expected_return_contract=return_name)
    _write(output / "c3_closed_loop_label.json", label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
