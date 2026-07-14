"""Read-only forensic decomposition for a frozen T32 C2b slate study.

This tool deliberately does *not* re-audit or overwrite the C2b oracle gate.
It joins its small, source-bound ``c2b_slate_live_result.json`` records with
episode-level safety telemetry retained in the much larger ``gate_decision``
files.  The result is a compact machine-readable diagnosis that distinguishes
execution/activation/lineage integrity from common-mode safety failures.

Important boundary: the top-level ``gate_decision`` selected-action fields
describe the final episode state, not necessarily the forced U24 action.  The
forced decision is read only from the C2b live-result's ``decision_lineage``
and activation checks, which are bound by the C2b wrapper.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "paper_notes" / "t32_c2b_preflight_20260711"
# Keep post-hoc diagnostics outside the frozen input tree.  A diagnosis must
# never look like a newly written C2b source artifact on a later discovery pass.
DEFAULT_OUTPUT = ROOT / "paper_notes" / "t32_c2b_failure_decomposition_20260711"
LIVE_RESULT_NAME = "c2b_slate_live_result.json"
GATE_DECISION_NAME = "gate_decision.json"
LIVE_TELEMETRY_NAME = "live_cf2x_city_policy_telemetry.json"
DEFAULT_HARD_CONTACT_THRESHOLD_N = 0.20


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object at {path}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve()).replace("\\", "/")


def _path_from_artifact(value: Any) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _as_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _top_level_object(path: Path, key: str) -> Any:
    """Read one top-level JSON value without materializing a huge artifact.

    ``gate_decision.json`` retains complete nested episode telemetry and can be
    tens of MiB per action.  We only need a few compact top-level objects.  The
    byte-level extractor is JSON-string aware and then delegates decoding to
    ``json.loads``.  It avoids confusing a nested copy of a field with the
    episode-level source of truth.
    """

    data = path.read_bytes()
    prefix = ("\n  \"" + key + "\":").encode("utf-8")
    start_key = data.find(prefix)
    if start_key < 0:
        # A valid pretty JSON object may put its first key directly after ``{``.
        prefix = ("{\n  \"" + key + "\":").encode("utf-8")
        start_key = data.find(prefix)
        if start_key < 0:
            return None
        start = start_key + len(prefix)
    else:
        start = start_key + len(prefix)
    while start < len(data) and data[start] in b" \t\r\n":
        start += 1
    if start >= len(data):
        return None

    opener = data[start]
    if opener not in (ord("{"), ord("[")):
        end = data.find(b"\n", start)
        if end < 0:
            end = len(data)
        value = data[start:end].rstrip().rstrip(b",")
        return json.loads(value)

    pairs = {ord("{"): ord("}"), ord("["): ord("]")}
    stack: list[int] = []
    in_string = False
    escaped = False
    end = None
    for offset in range(start, len(data)):
        byte = data[offset]
        if in_string:
            if escaped:
                escaped = False
            elif byte == ord("\\"):
                escaped = True
            elif byte == ord('"'):
                in_string = False
            continue
        if byte == ord('"'):
            in_string = True
        elif byte in pairs:
            stack.append(pairs[byte])
        elif stack and byte == stack[-1]:
            stack.pop()
            if not stack:
                end = offset + 1
                break
    if end is None:
        raise ValueError(f"Unterminated top-level value {key!r} in {path}")
    return json.loads(data[start:end])


def _top_level_scalars(path: Path, keys: set[str]) -> dict[str, Any]:
    """Extract compact scalar fields at JSON depth one.

    A line must begin with exactly two spaces to be considered top-level.  This
    intentionally ignores duplicated field names inside nested telemetry.
    """

    pattern = re.compile(rb'^  "([^\"]+)":\s*(.+?)(?:,)?\s*$')
    values: dict[str, Any] = {}
    with path.open("rb") as handle:
        for raw_line in handle:
            match = pattern.match(raw_line.rstrip(b"\r\n"))
            if match is None:
                continue
            key = match.group(1).decode("utf-8")
            if key not in keys:
                continue
            raw_value = match.group(2).rstrip().rstrip(b",")
            if raw_value[:1] in (b"{", b"["):
                continue
            try:
                values[key] = json.loads(raw_value)
            except json.JSONDecodeError:
                continue
    return values


def _contact_threshold(result: dict[str, Any]) -> tuple[float, str]:
    replay = result.get("replay_binding") or {}
    payload = replay.get("configuration_hash_payload") if isinstance(replay, dict) else {}
    command = payload.get("command") if isinstance(payload, dict) else None
    if isinstance(command, list):
        command_values = [str(value) for value in command]
        try:
            index = command_values.index("--contact-force-hard-fail-n")
            return float(command_values[index + 1]), "explicit_runner_argument"
        except (ValueError, IndexError):
            pass
    return DEFAULT_HARD_CONTACT_THRESHOLD_N, "runner_default"


def _lineage(result: dict[str, Any]) -> dict[str, Any]:
    source = result.get("decision_lineage")
    return dict(source) if isinstance(source, dict) else {}


def _activation(result: dict[str, Any]) -> dict[str, Any]:
    source = result.get("activation_checks")
    return dict(source) if isinstance(source, dict) else {}


def _quality(result: dict[str, Any]) -> dict[str, Any]:
    source = result.get("quality_telemetry")
    return dict(source) if isinstance(source, dict) else {}


def _action_gate_lookup(gate: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    rows = gate.get("rows") or []
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        job_id = str(row.get("job_id") or "")
        actions = row.get("actions") or {}
        if not job_id or not isinstance(actions, dict):
            continue
        for action_role, action in actions.items():
            if isinstance(action, dict):
                lookup[(job_id, str(action_role))] = dict(action)
    return lookup


def _contact_time_series(
    telemetry_path: Path,
    *,
    hard_threshold_n: float,
    forced_update_index: int | None,
) -> tuple[dict[str, Any], list[str]]:
    """Extract the update-level contact maximum from compact live telemetry.

    The frozen episode report contains a final sensor sample, while the runner
    applies its hard-contact gate to the maximum observed across update samples.
    The telemetry's ``records`` list preserves the latter time series.  Contact
    body/counterpart identity is still unavailable: ``ContactSensor`` reports
    only a max force over the broad matched body set.
    """

    errors: list[str] = []
    if not telemetry_path.is_file():
        return {
            "available": False,
            "telemetry_path": _relative(telemetry_path),
            "time_localized_contact_event_available": False,
        }, [f"Missing live telemetry: {_relative(telemetry_path)}"]
    try:
        records = _top_level_object(telemetry_path, "records")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return {
            "available": False,
            "telemetry_path": _relative(telemetry_path),
            "time_localized_contact_event_available": False,
        }, [f"Cannot read contact time series {_relative(telemetry_path)}: {exc}"]
    if not isinstance(records, list):
        return {
            "available": False,
            "telemetry_path": _relative(telemetry_path),
            "time_localized_contact_event_available": False,
        }, [f"Live telemetry lacks records list: {_relative(telemetry_path)}"]

    samples: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        sensor_sample = record.get("city_rescue_sensor_sample")
        contact = sensor_sample.get("contact") if isinstance(sensor_sample, dict) else None
        if not isinstance(contact, dict):
            continue
        force_n = _as_float(contact.get("max_net_force_n"))
        if force_n is None:
            continue
        route_state = {
            key: record.get(key)
            for key in (
                "assigned_public_cell_indices",
                "agent_route_sources",
                "agent_route_chain_ages",
                "agent_scan_goal_cell_indices",
            )
        }
        route_state_sha256 = hashlib.sha256(
            json.dumps(route_state, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        samples.append(
            {
                "policy_update_index": record.get("policy_update_index"),
                "time_s": _as_float(record.get("time_s")),
                "max_net_force_n": force_n,
                "contact_body_count_above_sensor_threshold": contact.get("contact_body_count_above_threshold"),
                "net_forces_w_shape": contact.get("net_forces_w_shape"),
                "route_state_sha256": route_state_sha256,
            }
        )
    if not samples:
        return {
            "available": False,
            "telemetry_path": _relative(telemetry_path),
            "time_localized_contact_event_available": False,
        }, [f"Live telemetry has no finite contact samples: {_relative(telemetry_path)}"]

    maximum = max(sample["max_net_force_n"] for sample in samples)
    # A no-contact row has 440 tied zero values.  Serializing all of them as
    # ``peak_samples`` would bloat a diagnostic artifact without adding any
    # evidence, so zero-contact rows retain counts but no artificial peak.
    peak_samples = (
        [
            sample
            for sample in samples
            if math.isclose(sample["max_net_force_n"], maximum, rel_tol=0.0, abs_tol=1e-12)
        ]
        if maximum > 0.0
        else []
    )
    threshold_samples = [sample for sample in samples if sample["max_net_force_n"] > hard_threshold_n]
    nonzero_samples = [sample for sample in samples if sample["max_net_force_n"] > 0.0]
    first_threshold_sample = min(
        threshold_samples,
        key=lambda item: (
            int(item["policy_update_index"])
            if isinstance(item.get("policy_update_index"), int)
            else 10**9
        ),
    ) if threshold_samples else None
    peak_timing = []
    for sample in peak_samples:
        update = sample.get("policy_update_index")
        if forced_update_index is None or not isinstance(update, int):
            relative = "unknown"
        elif update < forced_update_index:
            relative = "before_forced_u24"
        elif update == forced_update_index:
            relative = "at_forced_u24"
        else:
            relative = "after_forced_u24"
        peak_timing.append({**sample, "relative_to_forced_decision": relative})
    return {
        "available": True,
        "telemetry_path": _relative(telemetry_path),
        "telemetry_sha256": _sha256(telemetry_path),
        "record_count": len(records),
        "finite_contact_sample_count": len(samples),
        "nonzero_contact_sample_count": len(nonzero_samples),
        "hard_contact_sample_count": len(threshold_samples),
        "all_contact_samples_zero": not nonzero_samples,
        "contact_time_localized_event_available": True,
        "episode_max_contact_force_n_from_time_series": maximum,
        "peak_samples": peak_timing,
        "first_over_hard_threshold_sample": first_threshold_sample,
        "peak_contact_after_forced_decision": bool(peak_timing)
        and all(item["relative_to_forced_decision"] == "after_forced_u24" for item in peak_timing),
        "body_or_counterpart_identity_available": False,
        "claim_boundary": "Per-update time and broad-body count are available. Contacting body prim and counterpart identity are not retained.",
    }, errors


def _safe_equal(left: Any, right: Any) -> bool:
    if isinstance(left, (int, float)) and not isinstance(left, bool) and isinstance(right, (int, float)) and not isinstance(right, bool):
        return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-12)
    return left == right


def _row_from_artifacts(
    result_path: Path,
    action_gate: dict[str, Any] | None,
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    result = _read_json(result_path)
    if str(result.get("schema")) != "md_qd_swarm_t32_c2b_slate_live_result_v2":
        errors.append(f"Unsupported result schema: {_relative(result_path)}")
    gate_path = result_path.parent / GATE_DECISION_NAME
    if not gate_path.is_file():
        errors.append(f"Missing episode gate decision: {_relative(gate_path)}")
        episode_scalars: dict[str, Any] = {}
        contact_report: dict[str, Any] = {}
        quality_inputs: dict[str, Any] = {}
        mount_report: dict[str, Any] = {}
    else:
        episode_scalars = _top_level_scalars(
            gate_path,
            {
                "contact_force_max_n",
                "out_of_bounds_count",
                "trajectory_segment_collision_count",
                "trajectory_guard_intervention_count",
                "quality_safety_rejected",
                "route_execution_ok",
            },
        )
        raw_contact = _top_level_object(gate_path, "contact_sensor_report")
        raw_quality_inputs = _top_level_object(gate_path, "quality_input_metrics")
        raw_mount = _top_level_object(gate_path, "sensor_mount_report")
        raw_gate_checks = _top_level_object(gate_path, "gate_checks")
        contact_report = dict(raw_contact) if isinstance(raw_contact, dict) else {}
        quality_inputs = dict(raw_quality_inputs) if isinstance(raw_quality_inputs, dict) else {}
        mount_report = dict(raw_mount) if isinstance(raw_mount, dict) else {}
        gate_checks = dict(raw_gate_checks) if isinstance(raw_gate_checks, dict) else {}

    quality = _quality(result)
    lineage = _lineage(result)
    activation = _activation(result)
    threshold_n, threshold_source = _contact_threshold(result)
    aggregate_contact_n = _as_float(episode_scalars.get("contact_force_max_n"))
    external_contact_n = _as_float(result.get("external_collider_max_force_n"))
    external_contact_authority = (
        external_contact_n is not None
        and activation.get("external_contact_provenance_exists") is True
        and activation.get("external_contact_threshold_unchanged") is True
        and activation.get("external_contact_gate_pass") is True
    )
    contact_n = external_contact_n if external_contact_authority else aggregate_contact_n
    if external_contact_authority:
        threshold_source = "c2b_v3_external_collider_provenance"
    result_safety = _as_bool(quality.get("quality_safety_rejected"))
    episode_safety = _as_bool(episode_scalars.get("quality_safety_rejected"))
    gate_safety = _as_bool((action_gate or {}).get("safety_rejected"))
    gate_vs_result = gate_safety is not None and result_safety is not None and gate_safety == result_safety
    episode_vs_result = episode_safety is not None and result_safety is not None and episode_safety == result_safety
    if action_gate is None:
        errors.append(f"No frozen C2b gate action classification for {_relative(result_path)}")
    elif not gate_vs_result:
        errors.append(f"Frozen C2b action safety disagrees with live result: {_relative(result_path)}")
    if episode_safety is None or not episode_vs_result:
        errors.append(f"Episode safety telemetry is missing or disagrees with live result: {_relative(result_path)}")

    # The final contact sample is explicitly not a time-localized maximum.  It
    # is retained to expose the gap between end-of-episode sampling and the
    # all-update maximum used by the safety gate.
    final_contact_n = _as_float(contact_report.get("max_net_force_n"))
    force_stats = contact_report.get("force_norm_stats_n")
    if not isinstance(force_stats, dict):
        force_stats = {}
    inputs_safety = _as_bool(quality_inputs.get("safety_failure"))
    if inputs_safety is not None and result_safety is not None and inputs_safety != result_safety:
        errors.append(f"Quality input safety disagrees with live result: {_relative(result_path)}")
    gate_contact_check = _as_bool(gate_checks.get("contact_hard_fail_false"))
    expected_gate_contact_check = None if aggregate_contact_n is None else not bool(aggregate_contact_n > threshold_n)
    if not external_contact_authority and (
        gate_contact_check is None
        or expected_gate_contact_check is None
        or gate_contact_check != expected_gate_contact_check
    ):
        errors.append(f"Episode hard-contact gate disagrees with contact maximum: {_relative(result_path)}")

    activation_required = {
        "candidate_set_hash_match",
        "public_state_hash_match",
        "forced_hash_match",
        "forced_selector_applied",
        "forced_update_match",
        "per_decision_control_handoff",
        "per_decision_execution_hash",
        "route_execution_ok",
        "selected_action_match",
    }
    activation_missing_or_false = sorted(
        key for key in activation_required if activation.get(key) is not True
    )
    if activation_missing_or_false:
        errors.append(
            f"C2b activation check missing/false ({','.join(activation_missing_or_false)}): {_relative(result_path)}"
        )
    forced_update = lineage.get("t32_candidate_action_decision_policy_update_index")
    forced_update = forced_update if isinstance(forced_update, int) else None
    contact_time_series, time_series_errors = _contact_time_series(
        result_path.parent / LIVE_TELEMETRY_NAME,
        hard_threshold_n=threshold_n,
        forced_update_index=forced_update,
    )
    errors.extend(time_series_errors)
    time_series_max = _as_float(contact_time_series.get("episode_max_contact_force_n_from_time_series"))
    if aggregate_contact_n is not None and time_series_max is not None and not _safe_equal(aggregate_contact_n, time_series_max):
        errors.append(f"Episode contact maximum disagrees with update telemetry: {_relative(result_path)}")

    result_row = {
        "job_id": str(result.get("job_id") or ""),
        "scenario_cell_id": str(result.get("scenario_cell_id") or ""),
        "seed": result.get("seed"),
        "action_role": str(result.get("action_role") or ""),
        "action_estimand_role": str(result.get("action_estimand_role") or ""),
        "source": {
            "live_result": _relative(result_path),
            "live_result_sha256": _sha256(result_path),
            "episode_gate_decision": _relative(gate_path) if gate_path.is_file() else None,
            "episode_gate_decision_sha256": _sha256(gate_path) if gate_path.is_file() else None,
        },
        "execution": {
            "execution_ok": bool(result.get("execution_ok")),
            "outcome_horizon_completed": bool(result.get("outcome_horizon_completed")),
            "activation_gate_status": result.get("activation_gate_status"),
            "activation_required_checks_pass": not activation_missing_or_false,
            "activation_missing_or_false": activation_missing_or_false,
        },
        "forced_decision_lineage": {
            "candidate_set_hash": lineage.get("candidate_set_hash"),
            "public_state_hash": lineage.get("public_state_hash"),
            "selected_action_id": lineage.get("actor_selected_action_id"),
            "route_hash": lineage.get("route_hash"),
            "executed_route_hash": lineage.get("executed_route_hash"),
            "route_execution_ok": lineage.get("route_execution_ok"),
            "decision_context": lineage.get("t32_candidate_action_decision_context"),
            "decision_update_index": lineage.get("t32_candidate_action_decision_policy_update_index"),
        },
        "outcome": {
            "u440": _as_float((quality.get("confirmed_by_budget") or {}).get("U440")),
            "aurc_confirmed": _as_float(quality.get("aurc_confirmed")),
            "targets_confirmed": quality.get("targets_confirmed"),
        },
        "safety": {
            "hard_contact_threshold_n": threshold_n,
            "hard_contact_threshold_source": threshold_source,
            "contact_force_max_n_all_updates": contact_n,
            "aggregate_contact_force_max_n_diagnostic": aggregate_contact_n,
            "external_collider_max_force_n_authoritative": external_contact_n,
            "external_collider_contact_authority": external_contact_authority,
            "contact_force_over_hard_threshold": (
                None if contact_n is None else bool(contact_n > threshold_n)
            ),
            "out_of_bounds_count": episode_scalars.get("out_of_bounds_count"),
            "trajectory_segment_collision_count": episode_scalars.get("trajectory_segment_collision_count"),
            "trajectory_guard_intervention_count": episode_scalars.get("trajectory_guard_intervention_count"),
            "route_execution_ok_episode": episode_scalars.get("route_execution_ok"),
            "route_failure_rate": _as_float(quality_inputs.get("route_failure_rate")),
            "quality_input_safety_failure": inputs_safety,
            "quality_safety_rejected_live_result": result_safety,
            "quality_safety_rejected_episode": episode_safety,
            "quality_safety_rejected_frozen_c2b_gate": gate_safety,
            "gate_vs_result_safety_consistent": gate_vs_result,
            "episode_vs_result_safety_consistent": episode_vs_result,
            "contact_sensor": {
                "mounted": _as_bool(contact_report.get("mounted")),
                "sensor_contact_prim": mount_report.get("sensor_contact_prim"),
                "net_forces_w_shape": contact_report.get("net_forces_w_shape"),
                "force_threshold_n": _as_float(contact_report.get("force_threshold_n")),
                "contact_body_count_above_sensor_threshold_final_sample": contact_report.get("contact_body_count_above_threshold"),
                "max_net_force_n_final_sample": final_contact_n,
                "episode_max_exceeds_final_sample": (
                    None
                    if contact_n is None or final_contact_n is None
                    else bool(contact_n > final_contact_n)
                ),
                "final_sample_force_norm_stats_n": force_stats,
                "time_localized_contact_event_available": bool(
                    contact_time_series.get("contact_time_localized_event_available")
                ),
            },
            "contact_time_series": contact_time_series,
            "raw_episode_gate_checks": {
                "contact_hard_fail_false": gate_contact_check,
                "contact_hard_fail_false_applies_to_authoritative_c2b_v3_gate": (
                    not external_contact_authority
                ),
                "out_of_bounds_count_zero": _as_bool(gate_checks.get("out_of_bounds_count_zero")),
                "trajectory_segment_collision_count_zero": _as_bool(
                    gate_checks.get("trajectory_segment_collision_count_zero")
                ),
                "live_loop_complete": _as_bool(gate_checks.get("live_loop_complete")),
            },
        },
    }
    explicit_safety_causes = {
        "hard_contact": result_row["safety"]["contact_force_over_hard_threshold"] is True,
        "out_of_bounds": int(result_row["safety"]["out_of_bounds_count"] or 0) > 0,
        "trajectory_collision": int(result_row["safety"]["trajectory_segment_collision_count"] or 0) > 0,
        "route_failure": (_as_float(result_row["safety"]["route_failure_rate"]) or 0.0) > 0.0,
    }
    result_row["failure_classification"] = {
        "execution_failure": not result_row["execution"]["execution_ok"],
        "activation_lineage_failure": not result_row["execution"]["activation_required_checks_pass"],
        **explicit_safety_causes,
        "unresolved_safety_reason": bool(result_safety) and not any(explicit_safety_causes.values()),
        "episode_max_vs_final_contact_temporal_summary_disagreement": bool(
            result_row["safety"]["contact_sensor"]["episode_max_exceeds_final_sample"]
        ),
    }
    if not result_row["job_id"] or not result_row["action_role"]:
        errors.append(f"Result lacks C2b job/action identity: {_relative(result_path)}")
    return result_row, errors


def _seed_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    safety = [dict(row.get("safety") or {}) for row in rows]
    contact_values = [item.get("contact_force_max_n_all_updates") for item in safety]
    finite_contacts = [float(value) for value in contact_values if isinstance(value, (int, float)) and not isinstance(value, bool)]
    rejected = [item.get("quality_safety_rejected_live_result") is True for item in safety]
    over_contact = [item.get("contact_force_over_hard_threshold") is True for item in safety]
    route_ok = [item.get("route_execution_ok_episode") is True for item in safety]
    activation_ok = [bool((row.get("execution") or {}).get("activation_required_checks_pass")) for row in rows]
    unique_contact_values = sorted({round(value, 12) for value in finite_contacts})
    forced_actions = [str((row.get("forced_decision_lineage") or {}).get("selected_action_id") or "") for row in rows]
    route_hashes = [str((row.get("forced_decision_lineage") or {}).get("route_hash") or "") for row in rows]
    executed_hashes = [str((row.get("forced_decision_lineage") or {}).get("executed_route_hash") or "") for row in rows]
    return {
        "scenario_cell_id": rows[0].get("scenario_cell_id") if rows else None,
        "seed": rows[0].get("seed") if rows else None,
        "action_row_count": len(rows),
        "action_roles": sorted(str(row.get("action_role") or "") for row in rows),
        "all_execution_ok": bool(rows) and all(bool((row.get("execution") or {}).get("execution_ok")) for row in rows),
        "all_activation_checks_pass": bool(rows) and all(activation_ok),
        "all_safety_rejected": bool(rows) and all(rejected),
        "all_contact_over_hard_threshold": bool(rows) and all(over_contact),
        "all_route_execution_ok": bool(rows) and all(route_ok),
        "any_out_of_bounds": any(int(item.get("out_of_bounds_count") or 0) > 0 for item in safety),
        "any_trajectory_collision": any(int(item.get("trajectory_segment_collision_count") or 0) > 0 for item in safety),
        "any_route_failure": any((_as_float(item.get("route_failure_rate")) or 0.0) > 0.0 for item in safety),
        "contact_values_n": finite_contacts,
        "contact_values_identical_across_forced_roles": len(finite_contacts) == len(rows) and len(unique_contact_values) == 1,
        "unique_contact_values_n_rounded_1e12": unique_contact_values,
        "unique_forced_action_id_count": len({value for value in forced_actions if value}),
        "unique_route_hash_count": len({value for value in route_hashes if value}),
        "unique_executed_route_hash_count": len({value for value in executed_hashes if value}),
        "contact_time_localization_available": any(
            bool((item.get("contact_sensor") or {}).get("time_localized_contact_event_available"))
            for item in safety
        ),
        "peak_contact_after_forced_decision_for_all_roles": bool(rows) and all(
            bool((item.get("contact_time_series") or {}).get("peak_contact_after_forced_decision"))
            for item in safety
        ),
        "peak_contact_policy_update_indices": sorted(
            {
                item.get("policy_update_index")
                for safety_item in safety
                for item in (safety_item.get("contact_time_series") or {}).get("peak_samples") or []
                if isinstance(item.get("policy_update_index"), int)
            }
        ),
        "peak_contact_times_s": sorted(
            {
                item.get("time_s")
                for safety_item in safety
                for item in (safety_item.get("contact_time_series") or {}).get("peak_samples") or []
                if isinstance(item.get("time_s"), (int, float))
            }
        ),
        "unique_peak_route_state_hash_count": len(
            {
                str(item.get("route_state_sha256"))
                for safety_item in safety
                for item in (safety_item.get("contact_time_series") or {}).get("peak_samples") or []
                if item.get("route_state_sha256")
            }
        ),
    }


def build_decomposition(input_dir: Path) -> dict[str, Any]:
    input_dir = input_dir.resolve()
    c2b_gate_path = input_dir / "c2b_micro_gate.json"
    if not c2b_gate_path.is_file():
        raise FileNotFoundError(f"Missing frozen C2b micro gate: {c2b_gate_path}")
    gate = _read_json(c2b_gate_path)
    if str(gate.get("schema")) != "md_qd_swarm_t32_c2b_slate_oracle_gate_v2":
        raise ValueError(f"Unsupported C2b gate schema: {gate.get('schema')!r}")
    if str(gate.get("mode")) != "micro":
        raise ValueError("Failure decomposition accepts only the frozen C2b micro gate")
    action_lookup = _action_gate_lookup(gate)
    result_paths = sorted(input_dir.rglob(LIVE_RESULT_NAME))
    errors: list[str] = []
    rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    for result_path in result_paths:
        provisional = _read_json(result_path)
        key = (str(provisional.get("job_id") or ""), str(provisional.get("action_role") or ""))
        if not all(key):
            errors.append(f"Unreadable C2b identity: {_relative(result_path)}")
            continue
        if key in seen_keys:
            errors.append(f"Duplicate C2b live-result identity {key}: {_relative(result_path)}")
            continue
        seen_keys.add(key)
        row, row_errors = _row_from_artifacts(result_path, action_lookup.get(key))
        rows.append(row)
        errors.extend(row_errors)

    expected_keys = set(action_lookup)
    missing_results = sorted(expected_keys - seen_keys)
    unexpected_results = sorted(seen_keys - expected_keys)
    if missing_results:
        errors.append(f"Missing frozen C2b action results: {missing_results}")
    if unexpected_results:
        errors.append(f"Unexpected C2b action results: {unexpected_results}")

    by_seed_groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        try:
            seed = int(row.get("seed"))
        except (TypeError, ValueError):
            errors.append(f"Invalid C2b seed in row {row.get('job_id')}/{row.get('action_role')}")
            continue
        by_seed_groups[(str(row.get("scenario_cell_id") or ""), seed)].append(row)
    seed_summaries = [
        _seed_summary(group)
        for _key, group in sorted(by_seed_groups.items(), key=lambda item: (item[0][0], item[0][1]))
    ]
    common_mode_seed_summaries = [
        item
        for item in seed_summaries
        if item["all_safety_rejected"]
        and item["all_contact_over_hard_threshold"]
        and item["contact_values_identical_across_forced_roles"]
        and not item["any_out_of_bounds"]
        and not item["any_trajectory_collision"]
        and not item["any_route_failure"]
        and item["all_activation_checks_pass"]
    ]
    common_mode_keys = {
        (str(item["scenario_cell_id"]), int(item["seed"])) for item in common_mode_seed_summaries
    }
    for row in rows:
        try:
            key = (str(row.get("scenario_cell_id") or ""), int(row.get("seed")))
        except (TypeError, ValueError):
            key = ("", -1)
        row["failure_classification"]["common_mode_across_slate"] = key in common_mode_keys
    all_gate_consistent = bool(rows) and all(
        bool((row.get("safety") or {}).get("gate_vs_result_safety_consistent"))
        and bool((row.get("safety") or {}).get("episode_vs_result_safety_consistent"))
        for row in rows
    )
    all_sensor_broad = bool(rows) and all(
        str(((row.get("safety") or {}).get("contact_sensor") or {}).get("sensor_contact_prim") or "")
        == "/World/Env_.*/Robot/.*"
        for row in rows
    )
    any_time_localization = any(item["contact_time_localization_available"] for item in seed_summaries)
    source_integrity_pass = (
        not errors
        and len(rows) == len(expected_keys)
        and all_gate_consistent
        and all(bool((row.get("execution") or {}).get("activation_required_checks_pass")) for row in rows)
    )

    h1_supported = bool(common_mode_seed_summaries)
    h2_eliminated_for_observed_common_mode = h1_supported
    h3_unresolved = all_sensor_broad
    conclusions = {
        "H1_seed_or_shared_late_common_mode_contact": {
            "status": "supported_not_confirmed" if h1_supported else "not_supported_by_current_artifacts",
            "evidence": [
                {
                    "scenario_cell_id": item["scenario_cell_id"],
                    "seed": item["seed"],
                    "contact_values_n": item["contact_values_n"],
                    "peak_contact_policy_update_indices": item["peak_contact_policy_update_indices"],
                    "peak_contact_times_s": item["peak_contact_times_s"],
                    "peak_contact_after_forced_decision_for_all_roles": item[
                        "peak_contact_after_forced_decision_for_all_roles"
                    ],
                    "unique_peak_route_state_hash_count": item["unique_peak_route_state_hash_count"],
                }
                for item in common_mode_seed_summaries
            ],
            "boundary": "The common peak occurs after U24, yet is identical across forced roles even when their logged peak route states differ. This supports a shared late physical/sensor cause, but frozen telemetry cannot identify the contacting prim or counterpart.",
        },
        "H2_useful_action_causes_the_observed_safety_failure": {
            "status": "eliminated_for_common_mode_seed_rows" if h2_eliminated_for_observed_common_mode else "unresolved",
            "boundary": "This does not claim every future action is safety-equivalent; it only rules out action-specific attribution for identical-contact common-mode rows.",
        },
        "H3_sensor_or_threshold_semantic_mismatch": {
            "status": "unresolved_instrumentation_required" if h3_unresolved else "not_indicated_by_sensor_scope",
            "evidence": {
                "all_rows_use_broad_contact_prim": all_sensor_broad,
                "contact_time_localization_available": any_time_localization,
                "sensor_reduction": "max norm across every matched Robot/.* body at each sample, then max across episode samples",
            },
            "required_falsifier": "A new diagnostic-only run must log agent body prim and counterpart classification at each contact peak. It must preserve the frozen threshold and must not be used as C2b evidence.",
        },
        "H5_later_high_level_route_state_convergence": {
            "status": (
                "not_supported_by_logged_peak_route_state"
                if h1_supported and all(item["unique_peak_route_state_hash_count"] > 1 for item in common_mode_seed_summaries)
                else "unresolved"
            ),
            "boundary": "Different assigned-route state hashes at the identical contact peak do not prove different low-level trajectories or contact counterparts; they only rule out a simple logged high-level-state convergence explanation.",
        },
        "H4_gate_or_artifact_parser_inconsistency": {
            "status": "eliminated" if all_gate_consistent else "open_integrity_failure",
            "evidence": "Every frozen gate action classification is compared against the source live result and episode quality telemetry.",
        },
    }
    safety_provenance = {
        "live_runner": {
            "path": "scripts/run_s4_s5_e8g_live_cf2x_city_policy_smoke.py",
            "sha256": _sha256(ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"),
            "rule": "hard contact is `max_contact_force > contact_force_hard_fail_n`; the same result also fails safety on trajectory collision or out-of-bounds.",
        },
        "sensor_helper": {
            "path": "scripts/s4_s5_city_rescue_sensor_mounts.py",
            "sha256": _sha256(ROOT / "scripts" / "s4_s5_city_rescue_sensor_mounts.py"),
            "rule": "ContactSensor samples net-force norm for every body matching the configured prim expression; it logs a global max and does not retain body/counterpart identity in the current report.",
        },
    }
    linked_inputs: dict[str, dict[str, Any]] = {}
    for name, source_value in {
        "frozen_c2b_gate": c2b_gate_path,
        "job_manifest": _path_from_artifact(gate.get("job_manifest")),
        "parallel_summary": _path_from_artifact(gate.get("summary")),
        "machine_contract": _path_from_artifact(gate.get("machine_contract")),
    }.items():
        if source_value is None:
            linked_inputs[name] = {"path": None, "exists": False, "sha256": None}
            continue
        linked_inputs[name] = {
            "path": _relative(source_value),
            "exists": source_value.is_file(),
            "sha256": _sha256(source_value) if source_value.is_file() else None,
        }
    aggregate_failure_counts = {
        name: sum(bool((row.get("failure_classification") or {}).get(name)) for row in rows)
        for name in (
            "execution_failure",
            "activation_lineage_failure",
            "hard_contact",
            "out_of_bounds",
            "trajectory_collision",
            "route_failure",
            "unresolved_safety_reason",
            "episode_max_vs_final_contact_temporal_summary_disagreement",
            "common_mode_across_slate",
        )
    }
    return {
        "schema": "md_qd_swarm_t32_c2b_failure_decomposition_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_mode": "read_only_posthoc_diagnostic",
        "source_gate_status": gate.get("gate_status"),
        "retrain_permission": False,
        "scope": {
            "mode": "read_only_frozen_c2b_micro_forensics",
            "input_dir": _relative(input_dir),
            "frozen_c2b_gate": _relative(c2b_gate_path),
            "frozen_c2b_gate_sha256": _sha256(c2b_gate_path),
            "frozen_gate_status": gate.get("gate_status"),
            "frozen_gate_retrain_permission": gate.get("retrain_permission"),
            "claim_boundary": "This analysis neither changes nor supersedes the frozen C2b gate. It cannot unlock confirmatory C2b, C3, C4, C5, validation64, blind128 or a formal QD claim.",
        },
        "source_integrity": {
            "expected_action_row_count": len(expected_keys),
            "observed_action_row_count": len(rows),
            "gate_result_safety_consistency": all_gate_consistent,
            "all_activation_checks_pass": bool(rows) and all(
                bool((row.get("execution") or {}).get("activation_required_checks_pass")) for row in rows
            ),
            "errors": errors,
            "passed": source_integrity_pass,
        },
        "input_hashes": linked_inputs,
        "safety_provenance": safety_provenance,
        "action_rows": rows,
        "seed_summaries": seed_summaries,
        "common_mode_contact_seed_count": len(common_mode_seed_summaries),
        "common_mode_contact_seeds": [
            {"scenario_cell_id": item["scenario_cell_id"], "seed": item["seed"]}
            for item in common_mode_seed_summaries
        ],
        "aggregate_failure_counts": aggregate_failure_counts,
        "hypothesis_conclusions": conclusions,
        "decomposition_gate": {
            "status": (
                "diagnostic_complete_no_unlock_common_mode_contact_unresolved"
                if source_integrity_pass
                else "fail_source_integrity"
            ),
            "retrain_permission": False,
            "confirmatory_permission": False,
            "next_required_action": (
                "Implement and command-only validate a separately versioned, diagnostic-only contact provenance collector before any new runtime co-design decision. Do not lower the hard-contact threshold or retry the frozen C2b micro study."
                if source_integrity_pass
                else "Repair the source-artifact integrity discrepancy before drawing any physical or algorithmic conclusion."
            ),
        },
    }


def _render_markdown(payload: dict[str, Any]) -> str:
    integrity = payload["source_integrity"]
    gate = payload["decomposition_gate"]
    lines = [
        "# C2b micro safety failure decomposition",
        "",
        f"- Frozen C2b gate: `{payload['scope']['frozen_gate_status']}`",
        f"- Source-integrity gate: `{gate['status']}`",
        f"- Action rows: `{integrity['observed_action_row_count']}/{integrity['expected_action_row_count']}`",
        f"- Common-mode contact seeds: `{payload['common_mode_contact_seed_count']}`",
        "",
        "## Seed-level result",
        "",
        "| scenario | seed | roles | all safety-rejected | identical contact across roles | collision | OOB | route failure |",
        "|---|---:|---:|---|---|---|---|---|",
    ]
    for item in payload["seed_summaries"]:
        lines.append(
            "| {scenario} | {seed} | {roles} | {rejected} | {common} | {collision} | {oob} | {route} |".format(
                scenario=item["scenario_cell_id"],
                seed=item["seed"],
                roles=item["action_row_count"],
                rejected=item["all_safety_rejected"],
                common=item["contact_values_identical_across_forced_roles"],
                collision=item["any_trajectory_collision"],
                oob=item["any_out_of_bounds"],
                route=item["any_route_failure"],
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "The common-mode result rules out attributing those observed safety failures to the useful forced action alone. It does not prove the force is benign: the current broad contact sensor does not preserve contact time, body identity, or counterpart identity. The frozen threshold, slate, gate, and outcome remain unchanged.",
            "",
            "## Required next action",
            "",
            gate["next_required_action"],
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    input_dir = args.input_dir if args.input_dir.is_absolute() else ROOT / args.input_dir
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    try:
        output_dir.resolve().relative_to(input_dir.resolve())
    except ValueError:
        pass
    else:
        raise ValueError(
            "Output directory must be outside the frozen C2b input tree; choose a sibling diagnostic directory."
        )
    payload = build_decomposition(input_dir)
    _write_json(output_dir / "c2b_failure_decomposition.json", payload)
    (output_dir / "c2b_failure_decomposition.md").write_text(_render_markdown(payload), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": _relative(output_dir / "c2b_failure_decomposition.json"),
                "status": payload["decomposition_gate"]["status"],
                "source_integrity_passed": payload["source_integrity"]["passed"],
                "common_mode_contact_seeds": payload["common_mode_contact_seeds"],
                "claim_boundary": payload["scope"]["claim_boundary"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if payload["source_integrity"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
