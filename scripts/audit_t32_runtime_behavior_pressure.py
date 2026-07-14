"""Audit whether F4/F5/F6/F9 have runtime, rather than static-proxy, evidence.

With no ``--row`` arguments the script performs a source-readiness audit. With
row summaries it additionally checks observed activations. Pending scientific
evidence is reported as a status, not hidden as a passing mechanism claim.
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.experiment_protocol import (  # noqa: E402
    load_t32_behavior_pressure_contract,
    load_t32_machine_contract,
)
from method.t32_qd_rl.contracts import F9_PUBLIC_STATE_DETECTOR_VERSION  # noqa: E402

PLAN_DIR = ROOT / "T32_SPLIT_PLANS_2026-07-07"
DEFAULT_OUTPUT = PLAN_DIR / "RUNTIME_BEHAVIOR_PRESSURE_READINESS.json"
LIVE_RUNNER = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
CANDIDATE_BUILDER = ROOT / "scripts" / "build_t32_candidate_action_dataset.py"


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def _row_paths(values: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for value in values:
        path = _resolve(value)
        if path.is_dir():
            paths.extend(sorted(path.rglob("row_summary.json")))
        elif path.is_file():
            paths.append(path)
        else:
            raise FileNotFoundError(path)
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def _list_of_dicts(payload: dict[str, Any], key: str) -> list[dict[str, Any]]:
    value = payload.get(key)
    return [dict(item) for item in value or [] if isinstance(item, dict)]


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return str(node.func.id)
    if isinstance(node.func, ast.Attribute):
        return str(node.func.attr)
    return ""


def _post_confirm_source_contract(source: str) -> dict[str, Any]:
    tree = ast.parse(source)
    post_confirm_calls: list[ast.Call] = []
    route_contract_calls: list[ast.Call] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        keyword_map = {str(item.arg): item.value for item in node.keywords if item.arg}
        if _call_name(node) == "_t32_candidate_action_route_start_selection":
            context = keyword_map.get("decision_context")
            if isinstance(context, ast.Constant) and context.value == "post_confirm":
                post_confirm_calls.append(node)
        if _call_name(node) == "_build_route_execution_contract":
            authority = keyword_map.get("authority_report")
            if isinstance(authority, ast.Name) and authority.id == "post_confirm_report":
                route_contract_calls.append(node)

    required_public_keywords = {
        "public_manifest",
        "public_cells",
        "base_assignments",
        "allowed_agent_ids",
        "observed_cell_indices",
        "assigned_cell_ages",
        "recent_retask_agent_ids",
        "selector",
    }
    forbidden_policy_keywords = {
        "targets",
        "target_coordinates",
        "hidden_manifest",
        "known_target_estimates",
    }
    keyword_sets = [
        {str(item.arg) for item in node.keywords if item.arg}
        for node in post_confirm_calls
    ]
    public_state_fields_complete = any(
        required_public_keywords.issubset(keyword_set) for keyword_set in keyword_sets
    )
    forbidden_hidden_inputs_absent = all(
        not keyword_set.intersection(forbidden_policy_keywords)
        for keyword_set in keyword_sets
    )
    checks = {
        "post_confirm_candidate_call_exists": len(post_confirm_calls) == 1,
        "public_state_fields_complete": bool(public_state_fields_complete),
        "forbidden_hidden_inputs_absent": bool(
            post_confirm_calls and forbidden_hidden_inputs_absent
        ),
        "post_confirm_route_contract_exists": len(route_contract_calls) == 1,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "post_confirm_candidate_call_count": len(post_confirm_calls),
        "post_confirm_route_contract_call_count": len(route_contract_calls),
        "candidate_call_keyword_sets": [sorted(values) for values in keyword_sets],
    }


def _source_readiness() -> dict[str, Any]:
    live = LIVE_RUNNER.read_text(encoding="utf-8-sig")
    builder = CANDIDATE_BUILDER.read_text(encoding="utf-8-sig")
    f5_call_contract = _post_confirm_source_contract(live)
    f4_ready = all(
        token in live
        for token in (
            'decision_context="runtime_retask"',
            "runtime_route_chain_age_values",
            "route_hash",
            "executed_route_hash",
        )
    )
    f5_actor_call_ready = all(
        token in live
        for token in (
            '"event": "t32_candidate_action_actor_post_confirm"',
            "_validate_t32_post_confirm_actor_eligibility",
            '"--t32-candidate-action-post-confirm-eligibility-artifact"',
            '"post_confirm_source_readiness_is_mechanism_evidence": False',
            "post_confirm_selector_effective",
        )
    ) and bool(f5_call_contract["passed"])
    f5_fallback_ready = all(
        token in live
        for token in (
            'choices=["fail_closed", "heuristic_fallback"]',
            '"heuristic_fallback_applied": True',
            '"target_coordinates_used": False',
            '"hidden_manifest_used_by_candidate_policy": False',
        )
    )
    f5_event_ready = "target_confirmed_release_agents" in live and "post_confirm_debt" in builder
    f6_telemetry_ready = all(
        token in live
        for token in (
            "duplicate_coverage_rate",
            "route_sequences_by_agent",
            "policy_records",
        )
    )
    f9_detector_ready = all(
        token in builder
        for token in (
            "def _annotate_f9_public_state_ambiguity_pairs",
            "F9_PUBLIC_STATE_DETECTOR_VERSION",
            "f9_candidate_membership_changed",
            "f9_actor_feature_included",
            "f9_annotation_sha256",
            "f9_target_coordinates_used",
        )
    ) and all(
        token in live
        for token in (
            "f9_ambiguity_pair_count",
            "f9_annotation_sha256",
            "f9_candidate_membership_changed",
            "f9_actor_feature_included",
        )
    )
    return {
        "f4": {
            "source_status": "runtime_retask_candidate_path_implemented" if f4_ready else "missing",
            "source_ready": f4_ready,
            "claim_boundary": "paired route-commitment intervention evidence pending",
        },
        "f5": {
            "source_status": (
                "post_confirm_candidate_path_implemented_paired_evidence_pending"
                if f5_actor_call_ready and f5_fallback_ready
                else (
                    "confirmation_event_and_proxy_exist_but_legacy_sentinel_still_has_authority"
                    if f5_event_ready
                    else "missing"
                )
            ),
            "source_ready": bool(f5_actor_call_ready and f5_fallback_ready),
            "post_confirm_call_site_ready": bool(f5_actor_call_ready),
            "post_confirm_source_contract": f5_call_contract,
            "fail_closed_or_explicit_fallback_ready": bool(f5_fallback_ready),
            "claim_boundary": (
                "source path, actor-off activation, or heuristic fallback is not paired F5 mechanism evidence"
            ),
        },
        "f6": {
            "source_status": "team_duplicate_coverage_telemetry_implemented" if f6_telemetry_ready else "missing",
            "source_ready": f6_telemetry_ready,
            "claim_boundary": "paired coordination intervention and outcome delta pending",
        },
        "f9": {
            "source_status": (
                "post_build_public_state_ambiguity_pair_detector_v2_ready"
                if f9_detector_ready
                else "missing"
            ),
            "source_ready": f9_detector_ready,
            "detector_version": F9_PUBLIC_STATE_DETECTOR_VERSION,
            "candidate_membership_changed": False,
            "actor_feature_included": False,
            "claim_boundary": (
                "detector/source readiness is only an oracle-sampling stratum; matched-public-state replay, "
                "source ablation and causal evidence remain pending"
            ),
        },
    }


def _audit_payload(row: dict[str, Any], *, path_label: str) -> dict[str, Any]:
    decisions = _list_of_dicts(row, "candidate_action_decision_reports")
    coverage_events = _list_of_dicts(row, "coverage_assignment_events")
    target_events = _list_of_dicts(row, "target_state_events")
    f4_decisions = [
        item
        for item in decisions
        if str(item.get("t32_candidate_action_decision_context")) == "runtime_retask"
    ]
    f5_decisions = [
        item
        for item in decisions
        if str(item.get("t32_candidate_action_decision_context")) == "post_confirm"
    ]
    f5_actor_on_decisions = [
        item
        for item in f5_decisions
        if str(item.get("t32_candidate_action_selector", item.get("selector", ""))) == "actor_on"
        and int(item.get("fallback_to_heuristic_count", 0) or 0) == 0
    ]
    f5_actor_off_decisions = [
        item
        for item in f5_decisions
        if str(item.get("t32_candidate_action_selector", item.get("selector", ""))) == "actor_off"
    ]
    f5_fallback_decisions = [
        item
        for item in f5_decisions
        if int(item.get("fallback_to_heuristic_count", 0) or 0) > 0
        or bool(
            (item.get("t32_candidate_action_post_confirm_actor_readiness") or {}).get(
                "heuristic_fallback_applied", False
            )
        )
    ]
    confirmation_events = [
        item for item in target_events if str(item.get("event")) == "target_confirmed_release_agents"
    ]
    sentinel_events = [
        item for item in coverage_events if str(item.get("event")) == "post_confirm_sentinel_reassignment"
    ]
    duplicate_rate = row.get("duplicate_coverage_rate")
    if duplicate_rate is None:
        duplicate_rate = (row.get("quality_input_metrics") or {}).get("duplicate_coverage_rate")
    f9_pairs = sum(
        int(item.get("f9_ambiguity_pair_count", item.get("f9_ambiguity_cluster_count", 0)) or 0)
        for item in decisions
    )
    f9_forced = any(str(item.get("t32_candidate_action_selector")) == "forced" for item in decisions)
    f9_current_detector_rows = [
        item
        for item in decisions
        if str(
            item.get("f9_detector_version", item.get("f9_runtime_candidate_logic_version", ""))
            or ""
        )
        == F9_PUBLIC_STATE_DETECTOR_VERSION
    ]
    f9_annotation_contract_ready = bool(f9_current_detector_rows) and all(
        not bool(item.get("f9_candidate_membership_changed", True))
        and not bool(item.get("f9_actor_feature_included", True))
        and bool(str(item.get("f9_annotation_sha256", "") or ""))
        for item in f9_current_detector_rows
    )
    f5_route_lineage_complete = bool(f5_decisions) and all(
        bool(item.get("candidate_set_hash"))
        and bool(item.get("actor_selected_action_id"))
        and bool(item.get("route_hash"))
        and bool(item.get("executed_route_hash"))
        for item in f5_decisions
    )
    f5_learned_actor_eligibility_complete = all(
        str(item.get("t32_candidate_action_selector", item.get("selector", ""))) != "actor_on"
        or (
            bool(item.get("t32_candidate_action_post_confirm_eligibility_valid", False))
            and bool(
                (item.get("t32_candidate_action_post_confirm_actor_readiness") or {}).get(
                    "eligibility_valid", False
                )
            )
            and not bool(
                (item.get("t32_candidate_action_post_confirm_actor_readiness") or {}).get(
                    "source_readiness_only", True
                )
            )
        )
        for item in f5_decisions
    )
    f5_public_only = bool(f5_decisions) and all(
        not bool(item.get("target_coordinates_used", True))
        and not bool(item.get("hidden_manifest_used_by_candidate_policy", True))
        and not bool(item.get("confirmed_target_index_used_for_candidate_features", True))
        for item in f5_decisions
    )
    f5_runtime_activation_ready = bool(
        confirmation_events
        and f5_decisions
        and f5_route_lineage_complete
        and f5_public_only
        and f5_learned_actor_eligibility_complete
    )
    return {
        "path": str(path_label),
        "execution_complete": bool(row.get("matrix_row_execution_ok", row.get("live_loop_complete", False))),
        "f4": {
            "runtime_retask_decision_count": len(f4_decisions),
            "route_lineage_complete": bool(f4_decisions)
            and all(bool(item.get("route_hash")) and bool(item.get("executed_route_hash")) for item in f4_decisions),
            "mechanism_evidence_ready": False,
        },
        "f5": {
            "confirmation_event_count": len(confirmation_events),
            "post_confirm_actor_decision_count": len(f5_decisions),
            "post_confirm_learned_actor_decision_count": len(f5_actor_on_decisions),
            "post_confirm_actor_off_decision_count": len(f5_actor_off_decisions),
            "post_confirm_explicit_fallback_count": len(f5_fallback_decisions),
            "legacy_sentinel_reassignment_count": len(sentinel_events),
            "route_lineage_complete": bool(f5_route_lineage_complete),
            "public_state_only": bool(f5_public_only),
            "learned_actor_eligibility_complete": bool(
                f5_learned_actor_eligibility_complete
            ),
            "runtime_activation_ready": bool(f5_runtime_activation_ready),
            "paired_runtime_evidence_present": False,
            "mechanism_evidence_ready": False,
            "claim_boundary": (
                "a confirmation-triggered decision is an activation check; paired continue-versus-retask outcomes are pending"
            ),
        },
        "f6": {
            "duplicate_coverage_rate": duplicate_rate,
            "telemetry_present": duplicate_rate is not None,
            "mechanism_evidence_ready": False,
        },
        "f9": {
            "ambiguity_pair_count": int(f9_pairs),
            "forced_selector_present": bool(f9_forced),
            "annotation_contract_ready": bool(f9_annotation_contract_ready),
            "oracle_sampling_activation_ready": bool(
                f9_pairs > 0 and f9_forced and f9_annotation_contract_ready
            ),
            "mechanism_evidence_ready": False,
            "claim_boundary": (
                "a detected pair plus one forced activation is not paired causal evidence; matched replay "
                "outcomes, source ablation and confidence intervals remain required"
            ),
        },
    }


def _audit_row(path: Path) -> dict[str, Any]:
    return _audit_payload(_read_json(path), path_label=str(path))


def _synthetic_smoke() -> dict[str, Any]:
    confirmation = {
        "event": "target_confirmed_release_agents",
        "policy_update_index": 8,
        "released_agent_ids": [2],
    }

    def _decision(selector: str, *, fallback_count: int = 0, leaked: bool = False) -> dict[str, Any]:
        actor_on = str(selector) == "actor_on" and int(fallback_count) == 0
        return {
            "t32_candidate_action_decision_context": "post_confirm",
            "t32_candidate_action_selector": str(selector),
            "fallback_to_heuristic_count": int(fallback_count),
            "candidate_set_hash": "synthetic_candidate_set_hash",
            "actor_selected_action_id": "synthetic_action",
            "route_hash": "synthetic_route_hash",
            "executed_route_hash": "synthetic_executed_route_hash",
            "target_coordinates_used": bool(leaked),
            "hidden_manifest_used_by_candidate_policy": False,
            "confirmed_target_index_used_for_candidate_features": False,
            "t32_candidate_action_post_confirm_eligibility_valid": bool(actor_on),
            "t32_candidate_action_post_confirm_actor_readiness": {
                "eligibility_valid": bool(actor_on),
                "source_readiness_only": False,
                "heuristic_fallback_applied": bool(fallback_count),
            },
            "f9_detector_version": F9_PUBLIC_STATE_DETECTOR_VERSION,
            "f9_ambiguity_pair_count": 0,
            "f9_candidate_membership_changed": False,
            "f9_actor_feature_included": False,
            "f9_annotation_sha256": "synthetic_f9_annotation_hash",
        }

    base = {
        "matrix_row_execution_ok": True,
        "target_state_events": [confirmation],
        "coverage_assignment_events": [],
    }
    actor_off = _audit_payload(
        {**base, "candidate_action_decision_reports": [_decision("actor_off")]},
        path_label="synthetic_actor_off",
    )
    actor_on = _audit_payload(
        {**base, "candidate_action_decision_reports": [_decision("actor_on")]},
        path_label="synthetic_actor_on",
    )
    actor_on_missing_eligibility_decision = _decision("actor_on")
    actor_on_missing_eligibility_decision[
        "t32_candidate_action_post_confirm_eligibility_valid"
    ] = False
    actor_on_missing_eligibility_decision[
        "t32_candidate_action_post_confirm_actor_readiness"
    ]["eligibility_valid"] = False
    actor_on_missing_eligibility = _audit_payload(
        {
            **base,
            "candidate_action_decision_reports": [
                actor_on_missing_eligibility_decision
            ],
        },
        path_label="synthetic_actor_on_missing_eligibility",
    )
    leaked = _audit_payload(
        {**base, "candidate_action_decision_reports": [_decision("actor_on", leaked=True)]},
        path_label="synthetic_hidden_leak",
    )
    forced_f9_decision = _decision("forced")
    forced_f9_decision["f9_ambiguity_pair_count"] = 1
    forced_f9 = _audit_payload(
        {**base, "candidate_action_decision_reports": [forced_f9_decision]},
        path_label="synthetic_single_forced_f9",
    )
    checks = {
        "actor_off_activation_is_not_mechanism_evidence": bool(
            actor_off["f5"]["runtime_activation_ready"]
            and not actor_off["f5"]["mechanism_evidence_ready"]
        ),
        "single_actor_on_activation_is_not_paired_evidence": bool(
            actor_on["f5"]["runtime_activation_ready"]
            and actor_on["f5"]["post_confirm_learned_actor_decision_count"] == 1
            and not actor_on["f5"]["mechanism_evidence_ready"]
        ),
        "actor_on_without_eligibility_is_not_runtime_ready": bool(
            not actor_on_missing_eligibility["f5"][
                "learned_actor_eligibility_complete"
            ]
            and not actor_on_missing_eligibility["f5"]["runtime_activation_ready"]
        ),
        "hidden_coordinate_use_blocks_public_activation": bool(
            not leaked["f5"]["public_state_only"]
            and not leaked["f5"]["runtime_activation_ready"]
        ),
        "single_forced_f9_activation_is_not_mechanism_evidence": bool(
            forced_f9["f9"]["oracle_sampling_activation_ready"]
            and not forced_f9["f9"]["mechanism_evidence_ready"]
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", action="append", default=[], help="row_summary.json or directory; repeatable")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--require-row-mechanisms", action="store_true")
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Exercise F5 activation/evidence boundaries without starting Isaac.",
    )
    args = parser.parse_args()

    machine_contract = load_t32_machine_contract()
    behavior_contract = load_t32_behavior_pressure_contract()
    source = _source_readiness()
    rows = [_audit_row(path) for path in _row_paths(args.row)]
    synthetic = _synthetic_smoke() if bool(args.synthetic_smoke) else None
    errors: list[str] = []
    if not source["f4"]["source_ready"]:
        errors.append("F4 runtime retask source path is missing")
    if not source["f5"]["source_ready"]:
        errors.append("F5 confirmation-triggered candidate path or its fail-closed gate is missing")
    if not source["f6"]["source_ready"]:
        errors.append("F6 duplicate-coverage telemetry is missing")
    if not source["f9"]["source_ready"]:
        errors.append("F9 post-build public-state ambiguity-pair detector is missing")
    if synthetic is not None and not bool(synthetic["passed"]):
        errors.append("F5 synthetic activation/evidence boundary smoke failed")
    if args.require_row_mechanisms:
        if not rows:
            errors.append("Runtime mechanism evidence was required but no rows were supplied")
        for row in rows:
            for axis in ("f4", "f5", "f6", "f9"):
                if not bool(row[axis]["mechanism_evidence_ready"]):
                    errors.append(f"{row['path']}: {axis.upper()} mechanism evidence is incomplete")

    report = {
        "schema": "md_qd_swarm_t32_runtime_behavior_pressure_readiness_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "machine_contract_sha256": str(machine_contract["_contract_sha256"]),
        "behavior_pressure_contract_sha256": str(behavior_contract["_contract_sha256"]),
        "passed": not errors,
        "error_count": len(errors),
        "errors": errors,
        "source_readiness": source,
        "row_count": len(rows),
        "row_reports": rows,
        "synthetic_smoke": synthetic,
        "synthetic_smoke_passed": None if synthetic is None else bool(synthetic.get("passed")),
        "claim_boundary": [
            "Source readiness is not scientific mechanism evidence.",
            "F4 needs paired commitment/retask outcomes; F5 needs a real confirmation event and paired continue-versus-retask outcomes.",
            "An actor-off activation, explicit heuristic fallback, or one actor-on row cannot establish F5 causality.",
            "F6 needs a paired coordination intervention; F9 needs matched-public-state replay forced oracle and source ablation.",
            "The current forced wrapper replays from episode start and does not restore a cloned simulator-state snapshot.",
        ],
    }
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "passed": report["passed"],
                "error_count": report["error_count"],
                "row_count": report["row_count"],
                "synthetic_smoke_passed": None if synthetic is None else bool(synthetic["passed"]),
                "source_status": {axis: value["source_status"] for axis, value in source.items()},
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
