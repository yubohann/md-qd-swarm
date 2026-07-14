#!/usr/bin/env python3
"""Fail-closed audit for the r7 G0T1 four-action City-only C3 slate.

Unlike the historical generic auditor, this entry point accepts one immutable
directory per action.  That is required because the action_02 prelaunch
recovery and the action_03 follow-up intentionally have independent output
roots; neither may be copied into or rewritten under the historical r7 root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
STATUS_MD = PLAN / "CURRENT_STATUS.md"
ACTIVE_AUTHORITY = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
ACTIVE_INDEX = PLAN / "ACTIVE_PLAN_SET_2026-07-12" / "00_INDEX_AND_AUTHORITY.md"
ROLES = (
    "heuristic_default",
    "runtime_opportunity",
    "runtime_opportunity",
    "f9_hard_negative",
)
STRICT_GATES = (
    "pass_city_only_c3_r7_action00_default_forced_return",
    "pass_city_only_c3_r7_action01_opportunity_forced_return",
    "pass_city_only_c3_r7_action02_prelaunch_recovery_forced_return",
    "pass_city_only_c3_r7_action03_followup_forced_return",
)
STRICT_LABEL_KEYS = (
    "strict_default_label",
    "strict_closed_loop_label",
    "closed_loop_label",
    "closed_loop_label",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise ValueError(f"missing artifact: {resolved}")
    return {"path": str(resolved), "sha256": _sha(resolved), "size_bytes": resolved.stat().st_size}


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path = path.resolve()
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=True, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    rendered = json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(rendered)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_text(path: Path, value: str) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _same_binding(value: Any, path: Path) -> bool:
    return isinstance(value, dict) and value == _binding(path)


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _action_row(
    discovery: dict[str, Any], index: int, action_dir: Path, strict_path: Path
) -> tuple[dict[str, Any], list[str]]:
    result_path = action_dir / "c3_forced_return_result.json"
    label_path = action_dir / "c3_closed_loop_label.json"
    live_path = action_dir / "live_run_status.json"
    required = (result_path, label_path, live_path, strict_path)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        return {"action_index": index, "action_dir": str(action_dir.resolve()), "missing": missing}, missing

    result, label, live, strict = (
        _read(result_path),
        _read(label_path),
        _read(live_path),
        _read(strict_path),
    )
    selected = list(discovery.get("selected_actions") or [])
    decision = dict(discovery.get("decision") or {})
    expected = dict(selected[index]) if index < len(selected) and isinstance(selected[index], dict) else {}
    action = dict(expected.get("action") or {})
    metrics = dict(result.get("rollout_metrics") or {})
    weights = dict(label.get("return_weights") or {})
    f6 = dict(result.get("f6_telemetry") or {})
    f9 = dict(result.get("f9_stratum") or {})
    strict_checks = dict(strict.get("checks") or {})
    checks = {
        "result_status": result.get("status") == "pass_c3_forced_return",
        "strict_gate": strict.get("gate_status") == STRICT_GATES[index],
        "strict_checks_nonfalse": bool(strict_checks) and not any(value is False for value in strict_checks.values()),
        "strict_result_binding": _same_binding(strict.get("forced_result"), result_path),
        "strict_label_binding": _same_binding(strict.get(STRICT_LABEL_KEYS[index]), label_path),
        "action_index": int(result.get("action_index", -1)) == index,
        "role": result.get("action_role") == ROLES[index] and expected.get("role") == ROLES[index],
        "action_id": result.get("candidate_action_id") == action.get("action_id"),
        "candidate_set": result.get("candidate_set_hash") == decision.get("candidate_set_hash"),
        "public_state": result.get("public_state_hash") == decision.get("public_state_hash"),
        "decision_context": result.get("decision_context") == "runtime_retask"
        and int(result.get("decision_update_index", -1)) == 24,
        "strict_label": label.get("closed_loop_label_training_eligible") is True
        and label.get("route_executed") is True
        and label.get("hidden_leakage") is False
        and _finite(label.get("score")),
        "route_lineage": metrics.get("route_executed") is True
        and bool(result.get("route_hash"))
        and bool(result.get("executed_route_hash")),
        "zero_qd_f6_weight": float(weights.get("qd_score", -1.0)) == 0.0
        and float(weights.get("duplicate_coverage", -1.0)) == 0.0
        and float(f6.get("weight_in_return", -1.0)) == 0.0,
        "f9_actor_exclusion": float(f9.get("weight_in_actor_features", -1.0)) == 0.0,
        "replay_semantics": result.get("replay_mode") == "replay_from_episode_start"
        and result.get("snapshot_clone") is False
        and result.get("formal_oracle_claim") is False,
        "safety": metrics.get("safety_fail") is False,
        "u120_completion": int(live.get("policy_update_count", -1)) == 120
        and live.get("matrix_row_execution_ok") is True,
        "local_output": str(action_dir.resolve()).lower().startswith(str(ROOT.resolve()).lower())
        and not str(action_dir.resolve()).lower().startswith("f:\\"),
    }
    failed = [name for name, passed in checks.items() if not passed]
    return {
        "action_index": index,
        "role": ROLES[index],
        "candidate_action_id": action.get("action_id"),
        "action_dir": str(action_dir.resolve()),
        "result": _binding(result_path),
        "label": _binding(label_path),
        "live_status": _binding(live_path),
        "strict_audit": _binding(strict_path),
        "return_score": float(label["score"]),
        "confirmed_u120": float(dict(label.get("confirmed_by_budget") or {}).get("U120", 0.0)),
        "aurc_confirmed": float(label.get("aurc_confirmed", 0.0)),
        "route_hash": result.get("route_hash"),
        "executed_route_hash": result.get("executed_route_hash"),
        "checks": checks,
        "failed_checks": failed,
    }, failed


def _publish(report_path: Path, report: dict[str, Any]) -> None:
    if report.get("gate_status") != "pass_city_only_c3_r7_g0t1_four_action_forced_slate":
        raise ValueError("only a passing four-action audit may update authority")
    registry, status = _read(REGISTRY), _read(STATUS)
    code = _binding(Path(__file__))
    permissions = dict(registry.get("current_permission") or {})
    permissions.update({
        "city_only_c3_r7_seed2026079701_g1t1_allowed": False,
        "city_only_c3_r7_second_seed_allowed": False,
        "c3_collection_allowed": False,
        "formal_training_allowed": False,
        "c4_allowed": False,
        "c5_allowed": False,
        "validation64_allowed": False,
        "blind128_allowed": False,
        "c3_reason": "r7 G0T1 has a completed four-action strict slate. A separately versioned G1T1 discovery authorization and CPU preflight are required; collection and training remain closed.",
    })
    entry = {
        "status": "passed_four_action_slate_g1t1_authorization_required",
        "within_city_only": True,
        "map_disjoint": False,
        "slate_audit": _binding(report_path),
        "discovery": report["discovery"],
        "dispatch": report["dispatch"],
        "actions": [
            {key: row[key] for key in ("action_index", "role", "result", "label", "strict_audit")}
            for row in report["actions"]
        ],
        "historical_action02_prelaunch_failure": report["historical_action02_prelaunch_failure"],
        "permissions": {
            "g1t1_discovery": False,
            "collection": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
            "validation64": False,
            "blind128": False,
        },
        "evidence_level": "within_city_single_seed_four_action_strict_forced_return_slate",
        "claim_boundary": report["claim_boundary"],
    }
    registry["city_only_c3_r7_g0t1_four_action_slate_v1"] = entry
    registry["current_permission"] = permissions
    for field in ("frozen_code", "active_train_side_code"):
        values = dict(registry.get(field) or {})
        values["c3_r7_g0t1_four_action_slate_auditor"] = code
        registry[field] = values
    source_binding = dict(registry.get("c3_source_binding") or {})
    current_code = dict(source_binding.get("current_code") or {})
    current_code["c3_r7_g0t1_four_action_slate_auditor"] = code
    source_binding["current_code"] = current_code
    source_binding["city_only_r7_g0t1_four_action_slate"] = {
        "audit": _binding(report_path),
        "gate_status": report["gate_status"],
    }
    registry["c3_source_binding"] = source_binding
    authority = dict(registry.get("authority") or {})
    authority["active_document_authority"] = _binding(ACTIVE_AUTHORITY)
    authority["active_execution_authority"] = _binding(ACTIVE_INDEX)
    authority["city_only_c3_r7_g0t1_four_action_slate"] = _binding(report_path)
    registry["authority"] = authority
    _atomic_json(REGISTRY, registry)

    sources = dict(status.get("sources") or {})
    sources.update({
        "experiment_registry": _binding(REGISTRY),
        "city_only_c3_r7_g0t1_four_action_slate_audit": _binding(report_path),
    })
    status["sources"] = sources
    status["current_permission"] = permissions
    status_binding = dict(status.get("c3_source_binding") or {})
    status_binding["registry_sha256"] = _sha(REGISTRY)
    status_binding["current_code"] = current_code
    status_binding["city_only_r7_g0t1_four_action_slate"] = source_binding[
        "city_only_r7_g0t1_four_action_slate"
    ]
    status["c3_source_binding"] = status_binding
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {
        "status": "city_only_r7_g0t1_four_action_slate_passed_g1t1_authorization_required",
        "reason": "The fixed G0T1 slate passed strict execution and label checks with non-default return variation. Only construction of a separate G1T1 discovery authorization and CPU preflight may follow; collection and C3 training remain closed.",
    }
    status["stage_status"] = stages
    status["one_sentence_status"] = "r7 City G0T1 has a passing four-action strict slate; G1T1 requires a separate discovery authorization and CPU preflight."
    status["next_actions"] = [
        "Construct and audit a separate r7 RIVERMARK_CITY/G1T1 discovery authorization; do not run collection or C3 training."
    ]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(
        STATUS_MD,
        "# T32 Current Status\n\nr7 `RIVERMARK_CITY`/G0T1 has a complete strict four-action slate with a real non-default return difference. This is City-only replay-from-episode-start forced-return evidence, not C3 training, RL, QD, map-disjoint, validation, blind, or generalization evidence. A separately versioned G1T1 discovery authorization and CPU preflight are required before any G1T1 rollout; collection and training remain closed.\n",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", required=True, type=Path)
    parser.add_argument("--discovery", required=True, type=Path)
    parser.add_argument("--action-00-dir", required=True, type=Path)
    parser.add_argument("--action-01-dir", required=True, type=Path)
    parser.add_argument("--action-02-dir", required=True, type=Path)
    parser.add_argument("--action-03-dir", required=True, type=Path)
    parser.add_argument("--action-00-audit", required=True, type=Path)
    parser.add_argument("--action-01-audit", required=True, type=Path)
    parser.add_argument("--action-02-audit", required=True, type=Path)
    parser.add_argument("--action-03-audit", required=True, type=Path)
    parser.add_argument("--historical-action02-prelaunch-failure", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--publish-authority", action="store_true")
    args = parser.parse_args()

    dispatch_path = args.dispatch.resolve()
    discovery_path = args.discovery.resolve()
    historical_failure_path = args.historical_action02_prelaunch_failure.resolve()
    dispatch, discovery, historical_failure = (
        _read(dispatch_path),
        _read(discovery_path),
        _read(historical_failure_path),
    )
    selected = list(discovery.get("selected_actions") or [])
    decision = dict(discovery.get("decision") or {})
    discovery_checks = {
        "dispatch_binding": str(dict(discovery.get("dispatch_manifest") or {}).get("sha256") or "") == _sha(dispatch_path),
        "city_g0t1": discovery.get("layout_id") == "RIVERMARK_CITY" and discovery.get("scenario_cell_id") == "G0T1" and int(discovery.get("base_seed", -1)) == 2026079701,
        "discovery_pass": discovery.get("status") == "pass_c3_candidate_discovery",
        "hidden_leakage_false": discovery.get("hidden_leakage") is False,
        "replay_semantics": discovery.get("replay_mode") == "replay_from_episode_start",
        "fixed_roles": [dict(row).get("role") for row in selected if isinstance(row, dict)] == list(ROLES),
        "no_teacher_score": all(dict(dict(row).get("action") or {}).get("teacher_score") is None for row in selected if isinstance(row, dict)),
        "decision_binding": decision.get("candidate_set_hash") == "5145ae677c4517b8" and decision.get("public_state_hash") == "af5607026245d4ef",
        "dispatch_job_identity": any(
            isinstance(row, dict)
            and row.get("job_id") == "city_only_c3_seed2026079701_g0t1"
            and row.get("layout_id") == "RIVERMARK_CITY"
            and row.get("scenario_cell_id") == "G0T1"
            and int(row.get("base_seed", -1)) == 2026079701
            and row.get("within_city_only") is True
            and row.get("map_disjoint") is False
            for row in list(dispatch.get("jobs") or [])
        ) and bool(str(dispatch.get("payload_sha256") or "")),
        "historical_action02_prelaunch_preserved": historical_failure.get("gate_status") == "fail_city_only_c3_r7_action02_prelaunch_parameter_bridge_authorization_consumed" and historical_failure.get("isaac_started") is False and historical_failure.get("long_rollout_started") is False,
    }
    action_dirs = tuple(path.resolve() for path in (args.action_00_dir, args.action_01_dir, args.action_02_dir, args.action_03_dir))
    audit_paths = tuple(path.resolve() for path in (args.action_00_audit, args.action_01_audit, args.action_02_audit, args.action_03_audit))
    rows: list[dict[str, Any]] = []
    errors = [f"discovery:{name}" for name, passed in discovery_checks.items() if not passed]
    for index, (action_dir, strict_path) in enumerate(zip(action_dirs, audit_paths, strict=True)):
        row, failed = _action_row(discovery, index, action_dir, strict_path)
        rows.append(row)
        errors.extend(f"action_{index:02d}:{name}" for name in failed)

    scores = [float(row.get("return_score", 0.0)) for row in rows]
    baseline = scores[0] if len(scores) == 4 else None
    deltas = [score - baseline for score in scores] if baseline is not None else []
    nondefault_difference = baseline is not None and any(score != baseline for score in scores[1:])
    strict_chain_pass = not errors
    if strict_chain_pass and nondefault_difference:
        gate_status = "pass_city_only_c3_r7_g0t1_four_action_forced_slate"
        next_gate = "eligible_for_separately_authorized_city_only_r7_g1t1_discovery_cpu_preflight_not_collection_or_training"
        failure_class = None
    elif strict_chain_pass:
        gate_status = "fail_city_only_c3_r7_g0t1_four_action_runtime_opportunity_failure"
        next_gate = "blocked_city_only_c3_g1t1_collection_and_training"
        failure_class = "runtime_opportunity_scientific_negative"
    else:
        gate_status = "fail_city_only_c3_r7_g0t1_four_action_execution_or_label_failure"
        next_gate = "blocked_city_only_c3_g1t1_collection_and_training"
        failure_class = "execution_or_return_label_failure"
    report = {
        "schema": "md_qd_swarm_t32_city_only_c3_r7_g0t1_four_action_slate_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "entrypoint": _binding(Path(__file__)),
        "dispatch": {**_binding(dispatch_path), "payload_sha256": dispatch.get("payload_sha256")},
        "discovery": _binding(discovery_path),
        "historical_action02_prelaunch_failure": _binding(historical_failure_path),
        "bounded_scope": "RIVERMARK_CITY / G0T1 / seed2026079701 / one fixed four-action forced slate",
        "discovery_checks": discovery_checks,
        "actions": rows,
        "return_scores": scores,
        "return_deltas_from_default": deltas,
        "nondefault_return_difference_observed": nondefault_difference,
        "strict_execution_and_label_chain_pass": strict_chain_pass,
        "gate_status": gate_status,
        "failure_class": failure_class,
        "next_gate": next_gate,
        "isaac_started": True,
        "long_rollout_started": True,
        "claim_boundary": "Within-city replay-from-episode-start forced-return slate only. It is not a cloned-state oracle, C3 training, true RL, QD, map-disjoint, validation, blind, or generalization evidence. A pass permits only separately authorized G1T1 discovery preflight.",
    }
    output_path = args.output.resolve()
    _write_new(output_path, report)
    if args.publish_authority:
        _publish(output_path, report)
    print(json.dumps({"output": str(output_path), "gate_status": gate_status, "errors": errors, "published_authority": args.publish_authority}, indent=2))
    return 0 if strict_chain_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
