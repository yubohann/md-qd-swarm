"""Fail-closed audit for one completed City-only G0T1 four-action C3 slate.

The audit establishes only that four forced replays share one discovered public
decision and yielded strict realized-return labels.  It does not authorize a
rollout, collection, training, RL, QD, validation, or blind evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA = "md_qd_swarm_t32_city_only_c3_g0t1_four_action_slate_audit_v1"
ROLES = (
    "heuristic_default",
    "runtime_opportunity",
    "runtime_opportunity",
    "f9_hard_negative",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"missing artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path = path.resolve()
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", delete=False, dir=path.parent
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


def _as_bool(value: Any) -> bool:
    return value is True


def _action_row(
    discovery: dict[str, Any], index: int, action_dir: Path, strict_audit_path: Path
) -> tuple[dict[str, Any], list[str]]:
    result_path = action_dir / "c3_forced_return_result.json"
    label_path = action_dir / "c3_closed_loop_label.json"
    live_path = action_dir / "live_run_status.json"
    required = (result_path, label_path, live_path, strict_audit_path)
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        return {"action_index": index, "action_dir": str(action_dir), "errors": missing}, missing

    result, label, live, strict = (
        _read(result_path),
        _read(label_path),
        _read(live_path),
        _read(strict_audit_path),
    )
    decision = dict(discovery.get("decision") or {})
    selected = list(discovery.get("selected_actions") or [])
    expected = dict(selected[index]) if index < len(selected) and isinstance(selected[index], dict) else {}
    expected_action = dict(expected.get("action") or {})
    expected_strict_gates = (
        {"pass_city_only_c3_collection_action00_default_forced_return"}
        if index == 0
        else {"pass_city_only_c3_collection_followup_forced_return"}
    )
    activation = dict(result.get("activation_checks") or {})
    metrics = dict(result.get("rollout_metrics") or {})
    weights = dict(label.get("return_weights") or {})
    f6 = dict(result.get("f6_telemetry") or {})
    f9 = dict(result.get("f9_stratum") or {})
    checks = {
        "result_pass": result.get("status") == "pass_c3_forced_return",
        "strict_audit_pass": strict.get("gate_status") in expected_strict_gates
        and not list(strict.get("errors") or []),
        "action_index": int(result.get("action_index", -1)) == index,
        "role": str(result.get("action_role") or "") == ROLES[index],
        "action_id": str(result.get("candidate_action_id") or "")
        == str(expected_action.get("action_id") or ""),
        "candidate_set": str(result.get("candidate_set_hash") or "")
        == str(decision.get("candidate_set_hash") or ""),
        "public_state": str(result.get("public_state_hash") or "")
        == str(decision.get("public_state_hash") or ""),
        "strict_training_label": _as_bool(label.get("closed_loop_label_training_eligible"))
        and str(label.get("closed_loop_label_join_contract_status") or "").startswith("strict")
        and _as_bool(label.get("route_executed")),
        "route_lineage": bool(str(result.get("route_hash") or ""))
        and bool(str(result.get("executed_route_hash") or ""))
        and _as_bool(metrics.get("route_executed")),
        "hidden_leakage_false": result.get("hidden_leakage") is False
        and label.get("hidden_leakage") is False,
        "return_weights": float(weights.get("qd_score", -1.0)) == 0.0
        and float(f6.get("weight_in_return", -1.0)) == 0.0,
        "replay_semantics": result.get("replay_mode") == "replay_from_episode_start"
        and result.get("snapshot_clone") is False
        and result.get("formal_oracle_claim") is False,
        "safety": metrics.get("safety_fail") is False,
        "activation": bool(activation) and all(value is True for value in activation.values()),
        "normal_u120_completion": int(live.get("policy_update_count", -1)) == 120
        and live.get("matrix_row_execution_ok") is True,
        "f9_excluded_from_actor": float(f9.get("weight_in_actor_features", -1.0)) == 0.0,
    }
    failed = [name for name, passed in checks.items() if not passed]
    return {
        "action_index": index,
        "role": ROLES[index],
        "candidate_action_id": str(expected_action.get("action_id") or ""),
        "result": _binding(result_path),
        "label": _binding(label_path),
        "live_status": _binding(live_path),
        "strict_audit": _binding(strict_audit_path),
        "return_score": float(label.get("score", 0.0)),
        "confirmed_u120": float(dict(label.get("confirmed_by_budget") or {}).get("U120", 0.0)),
        "aurc_confirmed": float(label.get("aurc_confirmed", 0.0)),
        "route_hash": str(result.get("route_hash") or ""),
        "executed_route_hash": str(result.get("executed_route_hash") or ""),
        "checks": checks,
        "failed_checks": failed,
    }, failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", required=True, type=Path)
    parser.add_argument("--discovery", required=True, type=Path)
    parser.add_argument("--forced-root", required=True, type=Path)
    parser.add_argument("--action-00-audit", required=True, type=Path)
    parser.add_argument("--action-01-audit", required=True, type=Path)
    parser.add_argument("--action-02-audit", required=True, type=Path)
    parser.add_argument("--action-03-audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    dispatch_path, discovery_path, forced_root = (
        args.dispatch.resolve(),
        args.discovery.resolve(),
        args.forced_root.resolve(),
    )
    dispatch, discovery = _read(dispatch_path), _read(discovery_path)
    selected = list(discovery.get("selected_actions") or [])
    decision = dict(discovery.get("decision") or {})
    discovery_checks = {
        "dispatch_binding": str(dict(discovery.get("dispatch_manifest") or {}).get("sha256") or "")
        == _sha(dispatch_path),
        "city_g0t1": str(discovery.get("layout_id") or "") == "RIVERMARK_CITY"
        and str(discovery.get("scenario_cell_id") or "") == "G0T1",
        "discovery_pass": discovery.get("status") == "pass_c3_candidate_discovery",
        "hidden_leakage_false": discovery.get("hidden_leakage") is False,
        "replay_semantics": discovery.get("replay_mode") == "replay_from_episode_start",
        "four_roles": [str(dict(row).get("role") or "") for row in selected] == list(ROLES),
        "no_teacher_score": all(
            dict(dict(row).get("action") or {}).get("teacher_score") is None
            for row in selected
            if isinstance(row, dict)
        ),
        "decision_hashes_present": bool(str(decision.get("candidate_set_hash") or ""))
        and bool(str(decision.get("public_state_hash") or "")),
        "dispatch_payload_present": bool(str(dispatch.get("payload_sha256") or "")),
    }
    audits = (
        args.action_00_audit.resolve(),
        args.action_01_audit.resolve(),
        args.action_02_audit.resolve(),
        args.action_03_audit.resolve(),
    )
    rows: list[dict[str, Any]] = []
    errors = [f"discovery:{name}" for name, passed in discovery_checks.items() if not passed]
    for index, strict_audit in enumerate(audits):
        row, failed = _action_row(discovery, index, forced_root / f"action_{index:02d}", strict_audit)
        rows.append(row)
        errors.extend(f"action_{index:02d}:{name}" for name in failed)

    scores = [float(row.get("return_score", 0.0)) for row in rows]
    baseline = scores[0] if len(scores) == 4 else None
    nondefault_difference = baseline is not None and any(score != baseline for score in scores[1:])
    deltas = [score - baseline for score in scores] if baseline is not None else []
    strict_chain_pass = not errors
    if strict_chain_pass and nondefault_difference:
        gate_status = "pass_city_only_c3_g0t1_four_action_forced_slate"
        next_gate = "eligible_for_city_only_c3_collection_scale_review_cpu_only_not_training_ready"
        failure_class = None
    elif strict_chain_pass:
        gate_status = "fail_city_only_c3_g0t1_four_action_runtime_opportunity_failure"
        next_gate = "blocked_city_only_c3_collection_and_training"
        failure_class = "runtime_opportunity_failure_with_scientific_negative_result"
    else:
        gate_status = "fail_city_only_c3_g0t1_four_action_execution_or_label_failure"
        next_gate = "blocked_city_only_c3_collection_and_training"
        failure_class = "execution_or_return_label_failure"
    report = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "entrypoint": _binding(Path(__file__).resolve()),
        "dispatch": {**_binding(dispatch_path), "payload_sha256": dispatch.get("payload_sha256")},
        "discovery": _binding(discovery_path),
        "bounded_scope": f"RIVERMARK_CITY / G0T1 / seed{discovery.get('base_seed')} / one fixed four-action forced slate",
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
        "claim_boundary": (
            "Within-city replay-from-episode-start forced-return slate only; not a cloned-state oracle, "
            "C3 training, RL, QD, map-disjoint, validation, or blind result. A pass permits only CPU-only "
            "construction and review of a new collection-scale contract."
        ),
    }
    _write_new(args.output, report)
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": gate_status, "errors": errors}, indent=2))
    return 0 if strict_chain_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
