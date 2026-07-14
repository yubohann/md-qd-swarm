"""Build and validate the fail-closed C2b slate-oracle JobManifest.

Unlike historical C2a, C2b does not call one ordered proposal ``best``.  It
requires a fixed four-action slate at each matched public state:

* heuristic default anchor;
* F9 tempting hard negative (F9 discrimination diagnostic only);
* the paired F9 useful alternative;
* an independent mixed/opportunity candidate.

The headroom estimand is the maximum of the two *useful* non-default actions,
not the hard negative.  This is train-side discovery evidence only and never
unlocks C3 directly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
MACHINE = PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"
BEHAVIOR = PLAN / "T32_BEHAVIOR_PRESSURE_CONTRACT_2026-07-11.json"
ACTOROFF_VALIDATOR = ROOT / "scripts" / "build_t32_actoroff_micro_job_manifest.py"
ACTOROFF_LIVE_RUNNER = ROOT / "scripts" / "run_t32_phase03_actoroff_micro_live.py"
ACTOROFF_RECONCILER = ROOT / "scripts" / "reconcile_t32_actoroff_micro_execution_result.py"
ACTOROFF_RECONCILIATION_FILENAME = "actoroff_micro_execution_reconciliation.json"
ACTOROFF_RECONCILIATION_SCHEMA = "md_qd_swarm_t32_actoroff_micro_execution_reconciliation_v1"
ACTOROFF_RECONCILIATION_RULE = "initial_route_start_sentinel_validator_reconciliation_v1"

SCHEMA = "md_qd_swarm_t32_c2b_slate_job_manifest_v2"
PROTOCOL = "matched_public_state_replay_pre_registered_candidate_slate"
OUTCOME_HORIZON_UPDATES = 440
ROLE_ORDER = (
    "forced_default_anchor",
    "f9_tempting_hard_negative",
    "f9_useful_peer",
    "mixed_opportunity_candidate",
)
USEFUL_ROLES = {"f9_useful_peer", "mixed_opportunity_candidate"}
OPPORTUNITY_SOURCES = {
    "sector_altitude_debt",
    "far_tail_sparse",
    "post_confirm_debt",
    "descriptor_cell_ranker_candidate",
    "graph_attention_candidate",
    "diffusion_route_proposal",
}
CONSERVATIVE_SOURCES = {
    "continue_current_route",
    "nearest_frontier",
    "frontier_utility",
    "spread_balance",
    "route_continuity",
}


class ContractError(ValueError):
    pass


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ContractError(f"expected JSON object: {path}")
    return value


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def resolve(value: str, *, base: Path = ROOT, exists: bool = True) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    path = path.resolve()
    if exists and not path.is_file() and not path.is_dir():
        raise ContractError(f"missing path: {path}")
    return path


def single_command_value(command: list[Any], flag: str) -> str:
    """Return one required argv value and reject duplicate/ambiguous flags."""
    values = [str(command[index + 1]) for index, item in enumerate(command[:-1]) if str(item) == flag]
    if len(values) != 1 or not values[0]:
        raise ContractError(f"source command must contain exactly one nonempty {flag}")
    return values[0]


def as_int(value: Any, default: int = -1) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def as_float(value: Any, default: float = float("nan")) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def metadata(candidate: dict[str, Any]) -> dict[str, Any]:
    value = candidate.get("metadata") or {}
    return dict(value) if isinstance(value, dict) else {}


def field(candidate: dict[str, Any], name: str, default: Any = None) -> Any:
    return candidate[name] if name in candidate else metadata(candidate).get(name, default)


def f9_field(candidate: dict[str, Any], name: str, legacy_name: str | None = None, default: Any = None) -> Any:
    """Read the current public F9 detector schema with its archived alias.

    F9 annotations are post-build public-state metadata.  They intentionally
    did not become top-level CandidateSet fields, so the C2b consumer must
    read both the v2 name and the v1 cluster alias rather than silently
    treating a valid public F9 pair as absent.
    """
    value = field(candidate, name, None)
    if value is not None:
        return value
    if legacy_name:
        value = field(candidate, legacy_name, None)
        if value is not None:
            return value
    return default


def candidate_sources(candidate: dict[str, Any]) -> set[str]:
    return {str(value) for value in list(candidate.get("candidate_sources") or []) if str(value)}


def rank_key(candidate: dict[str, Any]) -> tuple[int, str]:
    return (as_int(field(candidate, "candidate_rank"), 10**9), str(candidate.get("action_id", "")))


def is_f9_role(candidate: dict[str, Any], role: str) -> bool:
    return str(f9_field(candidate, "f9_ambiguity_pair_role", "f9_ambiguity_cluster_role", "")) == role


def is_f9_candidate(candidate: dict[str, Any]) -> bool:
    value = f9_field(
        candidate,
        "f9_public_state_ambiguity_pair_candidate",
        "f9_ambiguity_cluster_candidate",
        None,
    )
    if value is None:
        # Archived C2b fixtures used the intermediate pair spelling before
        # the current public-state detector adopted its explicit v2 name.
        value = field(candidate, "f9_ambiguity_pair_candidate", False)
    return bool(value)


def is_public_only_f9(candidate: dict[str, Any]) -> bool:
    return bool(
        is_f9_candidate(candidate)
        and not bool(f9_field(candidate, "f9_target_coordinates_used", default=False))
        and not bool(f9_field(candidate, "f9_candidate_membership_changed", default=False))
        and not bool(f9_field(candidate, "f9_actor_feature_included", default=False))
    )


def is_opportunity_candidate(candidate: dict[str, Any]) -> bool:
    return bool(field(candidate, "rl_opportunity_candidate", False)) or bool(
        candidate_sources(candidate).intersection(OPPORTUNITY_SOURCES)
    )


def is_pure_conservative(candidate: dict[str, Any]) -> bool:
    sources = candidate_sources(candidate)
    return bool(sources) and sources.issubset(CONSERVATIVE_SOURCES)


def is_mixed_opportunity(candidate: dict[str, Any]) -> bool:
    explicit = field(candidate, "candidate_mixed_opportunity_conservative", None)
    mixed = bool(explicit) if explicit is not None else bool(
        is_opportunity_candidate(candidate) and not is_pure_conservative(candidate)
    )
    return (
        is_opportunity_candidate(candidate)
        and mixed
        and not is_f9_candidate(candidate)
        and not bool(field(candidate, "hard_negative_candidate", False))
    )


def validate_actoroff(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [sys.executable, str(ACTOROFF_VALIDATOR), "validate", "--job-manifest", str(path)],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if result.returncode:
        raise ContractError("actor-off JobManifest no longer validates: " + result.stderr.strip())
    return json.loads(result.stdout)


def require_current_actoroff_runner(actoroff_result: dict[str, Any]) -> str:
    current_sha256 = sha(ACTOROFF_LIVE_RUNNER)
    if str(actoroff_result.get("runner_sha256", "")) != current_sha256:
        raise ContractError("source actor-off result was produced by a stale runner")
    return current_sha256


def source_execution_evidence(
    *, plan_path: Path, result_path: Path, plan: dict[str, Any], raw_result: dict[str, Any]
) -> tuple[dict[str, Any], Path, str, str]:
    """Resolve current live evidence or the tightly-scoped sentinel sidecar.

    A reconciliation is not a generic stale-runner escape hatch.  It is
    accepted only for a raw row that returned from Isaac successfully and was
    false-failed by the exact initial-route sentinel predicate documented in
    the sidecar.  The original result remains a separately hash-bound source.
    """
    raw_runner_sha256 = str(raw_result.get("runner_sha256", ""))
    if (
        bool(raw_result.get("execution_ok", False))
        and str(raw_result.get("lineage_gate_status", "")) == "pass_actoroff_execution_lineage"
        and raw_result.get("c2b_replay_binding_ready") is True
    ):
        current_sha256 = require_current_actoroff_runner(raw_result)
        if str(plan.get("runner_sha256", "")) != current_sha256:
            raise ContractError("source actor-off plan/result runner hashes disagree")
        return raw_result, result_path, "live_result_v1", current_sha256

    reconciliation_path = result_path.parent / ACTOROFF_RECONCILIATION_FILENAME
    if not reconciliation_path.is_file():
        raise ContractError("source actor-off row did not pass execution lineage and has no valid reconciliation")
    reconciliation = read(reconciliation_path)
    source = dict(reconciliation.get("source") or {})
    reconciler = dict(reconciliation.get("reconciler") or {})
    if reconciliation.get("schema") != ACTOROFF_RECONCILIATION_SCHEMA:
        raise ContractError("unsupported actor-off reconciliation schema")
    if reconciliation.get("reconciliation_rule_id") != ACTOROFF_RECONCILIATION_RULE:
        raise ContractError("unsupported actor-off reconciliation rule")
    if reconciliation.get("execution_ok") is not True or reconciliation.get("c2b_replay_binding_ready") is not True:
        raise ContractError("actor-off reconciliation did not establish execution eligibility")
    if str(reconciliation.get("lineage_gate_status", "")) != "pass_actoroff_execution_lineage_reconciled":
        raise ContractError("actor-off reconciliation has an invalid lineage gate")
    if reconciliation.get("raw_rollout_reused_no_physics_rerun") is not True:
        raise ContractError("actor-off reconciliation does not preserve raw-rollout provenance")
    if str(source.get("actoroff_plan_path", "")) != str(plan_path) or str(source.get("actoroff_plan_sha256", "")) != sha(plan_path):
        raise ContractError("actor-off reconciliation plan source is stale")
    if str(source.get("actoroff_result_path", "")) != str(result_path) or str(source.get("actoroff_result_sha256", "")) != sha(result_path):
        raise ContractError("actor-off reconciliation result source is stale")
    if str(source.get("source_actoroff_runner_sha256", "")) != raw_runner_sha256:
        raise ContractError("actor-off reconciliation source runner hash disagrees with raw result")
    if str(plan.get("runner_sha256", "")) != raw_runner_sha256:
        raise ContractError("actor-off reconciliation plan/result runner hashes disagree")
    if source.get("source_runner_changed_since_execution") is not True:
        raise ContractError("actor-off reconciliation is not limited to a changed historical runner")
    if str(source.get("current_actoroff_runner_sha256", "")) != sha(ACTOROFF_LIVE_RUNNER):
        raise ContractError("actor-off reconciliation is stale against the current live runner")
    if Path(str(reconciler.get("path", ""))).resolve() != ACTOROFF_RECONCILER.resolve():
        raise ContractError("actor-off reconciliation uses a noncanonical reconciler")
    if str(reconciler.get("sha256", "")) != sha(ACTOROFF_RECONCILER):
        raise ContractError("actor-off reconciliation was built by a stale reconciler")
    trace = list(reconciliation.get("decision_trace") or [])
    if canonical_sha(trace) != str(reconciliation.get("decision_trace_sha256", "")):
        raise ContractError("actor-off reconciliation trace hash mismatch")
    if int(raw_result.get("execution_returncode", -1)) != 0 or raw_result.get("execution_ok") is not False:
        raise ContractError("actor-off reconciliation source is not the exact historical wrapper false failure")
    return reconciliation, reconciliation_path, "initial_route_start_sentinel_reconciled_v1", raw_runner_sha256


def registered_study(study_id: str) -> dict[str, Any]:
    contract = read(MACHINE)
    studies = [
        dict(value)
        for value in contract.values()
        if isinstance(value, dict)
        and value.get("schema") == "md_qd_swarm_t32_c2b_slate_micro_preregistration_v1"
        and str(value.get("study_id", "")) == str(study_id)
    ]
    if len(studies) != 1:
        raise ContractError(f"missing or ambiguous C2b preregistration for study_id={study_id!r}")
    study = studies[0]
    if study.get("schema") != "md_qd_swarm_t32_c2b_slate_micro_preregistration_v1":
        raise ContractError("missing or unsupported C2b micro preregistration")
    if str(study.get("mode", "")) not in {"micro", "confirmatory"}:
        raise ContractError("C2b preregistration must declare micro or confirmatory mode")
    if str(study.get("decision_context", "")) != "runtime_retask":
        raise ContractError("C2b micro preregistration must freeze runtime_retask")
    if str(study.get("decision_timing_selection_rule", "")) != "fixed_first_scheduled_runtime_retask_u24_v1":
        raise ContractError("unsupported C2b decision-timing selection rule")
    if as_int(study.get("decision_update_index")) != 24:
        raise ContractError("C2b micro preregistration must freeze U24")
    execution = dict(study.get("execution_contract") or {})
    if (
        as_int(execution.get("outcome_horizon_updates")) != OUTCOME_HORIZON_UPDATES
        or execution.get("early_stop_disabled") is not True
    ):
        raise ContractError("C2b micro preregistration must freeze exact U440/no-early-stop")
    required_cells = tuple(study.get("required_scenario_cells") or [])
    if set(required_cells) != {"G0T1", "G1T1"} or len(required_cells) != 2:
        raise ContractError("C2b micro preregistration must bind exactly G0T1 and G1T1")
    base_seeds = [as_int(value) for value in list(study.get("base_seed_block") or [])]
    if not base_seeds or len(set(base_seeds)) != len(base_seeds) or any(value < 0 for value in base_seeds):
        raise ContractError("C2b preregistration must bind a nonempty unique base-seed block")
    if as_int(study.get("jobs_per_scenario")) != len(base_seeds):
        raise ContractError("C2b preregistration jobs_per_scenario/base_seed_block mismatch")
    return study


def registered_micro_study() -> dict[str, Any]:
    study = registered_study("t32_c2b_slate_micro_train_innerdev9252_9255_20260711")
    if study.get("mode") != "micro":
        raise ContractError("frozen C2b micro study mode changed")
    return study


def scenario_for(actoroff: dict[str, Any], behavior: dict[str, Any]) -> str:
    combination_id = str((actoroff.get("combination") or {}).get("id", ""))
    registry = dict(behavior.get("combination_registry") or {})
    scenario = str((registry.get(combination_id) or {}).get("scenario_cell_id", ""))
    if scenario not in {"G0T1", "G1T1"}:
        raise ContractError(f"actor-off combination {combination_id!r} is not a legal T1 scenario cell")
    return scenario


def report_for(gate: dict[str, Any], binding: dict[str, Any]) -> dict[str, Any]:
    matches = [
        dict(row)
        for row in list(gate.get("candidate_action_decision_reports") or [])
        if str(row.get("t32_candidate_action_decision_context", row.get("decision_context", "")))
        == str(binding["decision_context"])
        and as_int(row.get("t32_candidate_action_decision_policy_update_index", row.get("decision_update_index")))
        == as_int(binding["decision_update_index"])
        and str(row.get("candidate_set_hash", "")) == str(binding["candidate_set_hash"])
        and str(row.get("public_state_hash", "")) == str(binding["public_state_hash"])
    ]
    if len(matches) != 1:
        raise ContractError(f"expected exactly one full replay-bound source report, found {len(matches)}")
    return matches[0]


def trace_for(
    actoroff_result: dict[str, Any],
    binding: dict[str, Any],
    report: dict[str, Any],
) -> dict[str, Any]:
    if str(actoroff_result.get("trace_schema_version", "")) != "per_decision_full_replay_binding_v2":
        raise ContractError("C2b requires fresh actor-off trace_schema_version=per_decision_full_replay_binding_v2")
    matches = [
        dict(row)
        for row in list(actoroff_result.get("decision_trace") or [])
        if str(row.get("context", "")) == str(binding["decision_context"])
        and as_int(row.get("decision_update_index")) == as_int(binding["decision_update_index"])
        and str(row.get("candidate_set_hash", "")) == str(binding["candidate_set_hash"])
        and str(row.get("public_state_hash", "")) == str(binding["public_state_hash"])
    ]
    if len(matches) != 1:
        raise ContractError(f"expected exactly one full replay-bound source trace, found {len(matches)}")
    trace = matches[0]
    required = (
        "route_execution_ok",
        "physical_control_handoff_applied",
        "physical_control_route_head_matches_command",
        "physical_control_response_observed",
    )
    if not all(bool(trace.get(key)) for key in required) or bool(trace.get("physical_control_trajectory_guard_intervened")):
        raise ContractError("source trace does not have complete physical execution lineage")
    if str(trace.get("executed_route_hash_source", "")) != "per_decision_control_response_v1":
        raise ContractError("source trace has no per-decision execution hash")
    trace_report_pairs = (
        ("selected_action_id", "actor_selected_action_id"),
        ("route_hash", "route_hash"),
        ("executed_route_hash", "executed_route_hash"),
        ("executed_route_hash_source", "executed_route_hash_source"),
        ("route_execution_ok", "route_execution_ok"),
        ("physical_control_handoff_applied", "physical_control_handoff_applied"),
        ("physical_control_route_head_matches_command", "physical_control_route_head_matches_command"),
        ("physical_control_response_observed", "physical_control_response_observed"),
        ("physical_control_trajectory_guard_intervened", "physical_control_trajectory_guard_intervened"),
        ("heuristic_direct_override_count", "heuristic_direct_override_count"),
    )
    for trace_key, report_key in trace_report_pairs:
        if trace.get(trace_key) != report.get(report_key):
            raise ContractError(
                f"source trace/report lineage mismatch for {trace_key}/{report_key}"
            )
    return trace


def slate_from(report: dict[str, Any], binding: dict[str, Any]) -> list[dict[str, Any]]:
    contract = dict(report.get("candidate_set_contract") or {})
    candidates = [dict(value) for value in list(contract.get("candidate_actions") or []) if isinstance(value, dict)]
    if not candidates:
        raise ContractError("source report has no candidate actions")
    by_id = {str(value.get("action_id", "")): value for value in candidates}
    default_id = str(contract.get("heuristic_default_action_id", report.get("heuristic_default_action_id", "")))
    default = by_id.get(default_id)
    if default is None:
        raise ContractError("source default action is absent from CandidateSet")
    hard_rows = sorted(
        [value for value in candidates if is_f9_role(value, "tempting_myopic_hard_negative")],
        key=rank_key,
    )
    if not hard_rows:
        raise ContractError("C2b requires an annotated F9 tempting hard-negative candidate")
    hard = hard_rows[0]
    hard_pair = str(f9_field(hard, "f9_ambiguity_pair_id", "f9_ambiguity_cluster_id", ""))
    if not hard_pair or not is_public_only_f9(hard) or not bool(field(hard, "hard_negative_candidate", False)):
        raise ContractError("C2b hard-negative selection is not a complete F9 hard-negative annotation")
    useful_rows = sorted(
        [
            value
            for value in candidates
            if is_f9_role(value, "useful_lower_risk_alternative")
            and str(f9_field(value, "f9_ambiguity_pair_id", "f9_ambiguity_cluster_id", "")) == hard_pair
            and str(f9_field(value, "f9_ambiguity_pair_peer_action_id", "f9_ambiguity_peer_action_id", "")) == str(hard.get("action_id", ""))
            and is_public_only_f9(value)
            and not bool(field(value, "hard_negative_candidate", False))
        ],
        key=rank_key,
    )
    if not useful_rows:
        raise ContractError("C2b requires the useful peer of its selected F9 hard negative")
    useful = useful_rows[0]
    occupied = {str(default.get("action_id")), str(hard.get("action_id")), str(useful.get("action_id"))}
    mixed_rows = sorted(
        [value for value in candidates if is_mixed_opportunity(value) and str(value.get("action_id")) not in occupied],
        key=rank_key,
    )
    if not mixed_rows:
        raise ContractError("C2b requires a non-F9 mixed/opportunity candidate")
    mixed = mixed_rows[0]
    selections = (
        ("forced_default_anchor", default, "anchor_not_headroom_candidate"),
        ("f9_tempting_hard_negative", hard, "f9_discrimination_only_not_headroom"),
        ("f9_useful_peer", useful, "headroom_candidate_f9_useful_peer"),
        ("mixed_opportunity_candidate", mixed, "headroom_candidate_independent_mixed_opportunity"),
    )
    rows: list[dict[str, Any]] = []
    for role, candidate, estimand in selections:
        candidate_id = str(candidate.get("action_id", ""))
        if not candidate_id:
            raise ContractError(f"C2b {role} has empty action id")
        rows.append(
            {
                "role": role,
                "action_id": candidate_id,
                "candidate_rank": as_int(field(candidate, "candidate_rank"), 10**9),
                "candidate_sources": list(candidate.get("candidate_sources") or []),
                "rl_opportunity_candidate": bool(candidate.get("rl_opportunity_candidate", False)),
                "hard_negative_candidate": bool(candidate.get("hard_negative_candidate", False)),
                "f9_pair_id": f9_field(candidate, "f9_ambiguity_pair_id", "f9_ambiguity_cluster_id"),
                "f9_pair_role": f9_field(candidate, "f9_ambiguity_pair_role", "f9_ambiguity_cluster_role", "none"),
                "estimand_role": estimand,
            }
        )
    if len({str(value["action_id"]) for value in rows}) != len(rows):
        raise ContractError("C2b slate action IDs are not unique")
    return rows


def decision_timing_from(
    report: dict[str, Any],
    binding: dict[str, Any],
    *,
    source_policy_updates: int,
) -> dict[str, Any]:
    decision_update = as_int(binding["decision_update_index"])
    decision_time_s = as_float(report.get("t32_candidate_action_decision_time_s"))
    response_max_updates = as_int(report.get("physical_control_response_max_updates"))
    if source_policy_updates < 1 or source_policy_updates > OUTCOME_HORIZON_UPDATES:
        raise ContractError(
            f"source --policy-updates must be in [1,{OUTCOME_HORIZON_UPDATES}] for exact-U440 C2b"
        )
    if decision_update < 0 or decision_time_s != decision_time_s or response_max_updates < 0:
        raise ContractError("source decision timing/response window is incomplete")
    if decision_update > source_policy_updates - 1 - response_max_updates:
        raise ContractError("source decision had no bounded response window inside its actor-off horizon")
    if decision_update > OUTCOME_HORIZON_UPDATES - 1 - response_max_updates:
        raise ContractError("source decision cannot retain a bounded response window inside U440")
    return {
        "decision_context": str(binding["decision_context"]),
        "decision_update_index": decision_update,
        "decision_time_s": decision_time_s,
        "source_policy_updates": source_policy_updates,
        "outcome_horizon_updates": OUTCOME_HORIZON_UPDATES,
        "post_decision_horizon_updates": OUTCOME_HORIZON_UPDATES - decision_update,
        "control_response_max_updates": response_max_updates,
        "early_stop_disabled": True,
    }


def source_from_v1(row: dict[str, Any], behavior: dict[str, Any]) -> dict[str, Any]:
    baseline = resolve(str(row.get("baseline_gate_decision", "")))
    plan_path = baseline.parent / "actoroff_micro_live_plan.json"
    result_path = baseline.parent / "actoroff_micro_live_result.json"
    plan, raw_actoroff_result = read(plan_path), read(result_path)
    actoroff_result, evidence_path, evidence_kind, actoroff_runner_sha256 = source_execution_evidence(
        plan_path=plan_path,
        result_path=result_path,
        plan=plan,
        raw_result=raw_actoroff_result,
    )
    job_path = resolve(str(plan.get("job_manifest", "")))
    actoroff = validate_actoroff(job_path)
    binding = dict(row.get("matched_public_state_replay_binding") or {})
    binding["decision_context"] = str(row.get("decision_context", ""))
    required = ("seed", "candidate_set_hash", "public_state_hash", "decision_update_index", "decision_context")
    missing = [key for key in required if binding.get(key) in (None, "")]
    if missing:
        raise ContractError(f"source v1 row lacks replay fields: {missing}")
    if as_int(binding["seed"]) != as_int(row.get("seed")):
        raise ContractError("source v1 seed/replay binding mismatch")
    gate = read(baseline)
    report = report_for(gate, binding)
    trace_for(actoroff_result, binding, report)
    command = list(plan.get("e8g_command") or [])
    if len(command) < 2:
        raise ContractError("source actor-off plan has no E8g command")
    runtime = dict(plan.get("runtime_interpreter") or {})
    runtime_path = resolve(str(runtime.get("path", "")))
    if sha(runtime_path) != str(runtime.get("sha256", "")) or Path(str(command[0])).resolve() != runtime_path:
        raise ContractError("source actor-off runtime interpreter is stale or unbound")
    e8g_runner = dict(plan.get("runtime_e8g_runner") or {})
    runner_path = resolve(str(e8g_runner.get("path", "")))
    if sha(runner_path) != str(e8g_runner.get("sha256", "")) or Path(str(command[1])).resolve() != runner_path:
        raise ContractError("source actor-off E8g runner is stale or unbound")
    public = resolve(single_command_value(command, "--public-manifest"))
    hidden = resolve(single_command_value(command, "--hidden-manifest"))
    if as_int(single_command_value(command, "--smoke-seed")) != as_int(binding["seed"]):
        raise ContractError("source actor-off command seed does not match replay binding")
    source_policy_updates = as_int(single_command_value(command, "--policy-updates"))
    source_row_timeout_sec = as_int(dict(actoroff.get("budget") or {}).get("row_timeout_sec"))
    if source_row_timeout_sec <= 0:
        raise ContractError("source actor-off JobManifest lacks a positive row_timeout_sec")
    if as_int(gate.get("smoke_seed")) != as_int(binding["seed"]):
        raise ContractError("source actor-off gate seed does not match replay binding")
    if str(gate.get("public_manifest_hash_sha256", "")) != sha(public):
        raise ContractError("source actor-off gate public manifest hash does not match command")
    if str(gate.get("hidden_manifest_hash_sha256", "")) != sha(hidden):
        raise ContractError("source actor-off gate hidden manifest hash does not match command")
    scenario = scenario_for(actoroff, behavior)
    slate = slate_from(report, binding)
    decision_timing = decision_timing_from(
        report,
        binding,
        source_policy_updates=source_policy_updates,
    )
    config_payload = {
        "seed": as_int(binding["seed"]),
        "scenario_cell_id": scenario,
        "command": command,
        "runtime_interpreter_sha256": sha(runtime_path),
        "e8g_runner_sha256": sha(runner_path),
        "public_manifest_sha256": sha(public),
        "hidden_manifest_sha256": sha(hidden),
        "decision_context": binding["decision_context"],
        "decision_update_index": as_int(binding["decision_update_index"]),
        "public_state_hash": str(binding["public_state_hash"]),
        "candidate_set_hash": str(binding["candidate_set_hash"]),
        "decision_timing": decision_timing,
        "row_timeout_sec": source_row_timeout_sec,
    }
    return {
        "scenario_cell_id": scenario,
        "seed": as_int(binding["seed"]),
        "decision_context": binding["decision_context"],
        "decision_update_index": as_int(binding["decision_update_index"]),
        "replay_binding": {
            "protocol": PROTOCOL,
            "true_snapshot_clone_implemented": False,
            **binding,
            "decision_timing": decision_timing,
            "configuration_sha256": canonical_sha(config_payload),
            "configuration_hash_payload": config_payload,
        },
        "source": {
            "candidate_manifest_row_sha256": canonical_sha(row),
            "baseline_gate_decision_path": str(baseline),
            "baseline_gate_decision_sha256": sha(baseline),
            "actoroff_plan_path": str(plan_path),
            "actoroff_plan_sha256": sha(plan_path),
            "actoroff_result_path": str(result_path),
            "actoroff_result_sha256": sha(result_path),
            "actoroff_execution_evidence_path": str(evidence_path),
            "actoroff_execution_evidence_sha256": sha(evidence_path),
            "actoroff_execution_evidence_kind": evidence_kind,
            "actoroff_job_manifest_path": str(job_path),
            "actoroff_job_manifest_sha256": sha(job_path),
            "actoroff_job_payload_sha256": str(actoroff.get("payload_sha256", "")),
            "actoroff_live_runner_path": str(ACTOROFF_LIVE_RUNNER),
            "actoroff_live_runner_sha256": actoroff_runner_sha256,
        },
        "episode_input": {
            "e8g_command": command,
            "runtime_interpreter": {"path": str(runtime_path), "sha256": sha(runtime_path)},
            "e8g_runner": {"path": str(runner_path), "sha256": sha(runner_path)},
            "public_manifest": str(public),
            "public_manifest_sha256": sha(public),
            "hidden_manifest": str(hidden),
            "hidden_manifest_sha256": sha(hidden),
            "actoroff_profile_id": str((actoroff.get("combination") or {}).get("profile_id", "")),
            "actoroff_combination_id": str((actoroff.get("combination") or {}).get("id", "")),
            "actoroff_budget": dict(actoroff.get("budget") or {}),
            "source_policy_updates": source_policy_updates,
            "row_timeout_sec": source_row_timeout_sec,
            "c2b_outcome_horizon_updates": OUTCOME_HORIZON_UPDATES,
            "disable_early_stop_required": True,
        },
        "forced_actions": slate,
        "oracle_evaluation": {
            "policy_updates": OUTCOME_HORIZON_UPDATES,
            "row_timeout_sec": source_row_timeout_sec,
            "primary_outcome": "confirmed_by_budget.U440",
            "secondary_outcomes": ("aurc_confirmed", "quality", "duplicate_coverage_rate_penalty"),
            "safety_noninferiority_required": True,
        },
        "f9_oracle_sampling_stratum": dict(row.get("f9_oracle_sampling_stratum") or {}),
        "formal_qd_score_allowed": False,
        "paper_main_table_permission": False,
    }


def validate(payload: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if payload.get("schema") != SCHEMA:
        errors.append("wrong schema")
    if payload.get("oracle_protocol") != PROTOCOL or payload.get("snapshot_clone") is not False:
        errors.append("wrong replay protocol")
    if payload.get("formal_qd_score_allowed") is not False or payload.get("paper_main_table_permission") is not False:
        errors.append("formal permission is forbidden")
    if str(payload.get("builder_sha256", "")) != sha(Path(__file__).resolve()):
        errors.append("stale C2b JobManifest builder")
    if str((payload.get("contracts") or {}).get("machine", {}).get("sha256", "")) != sha(MACHINE):
        errors.append("stale machine contract")
    if str((payload.get("contracts") or {}).get("behavior_pressure", {}).get("sha256", "")) != sha(BEHAVIOR):
        errors.append("stale behavior-pressure contract")
    study = registered_study(str(payload.get("study_id", "")))
    required_cells = set(payload.get("required_scenario_cells") or [])
    if required_cells != set(study["required_scenario_cells"]):
        errors.append("C2b must bind exactly G0T1 and G1T1")
    jobs_per_scenario = as_int(payload.get("jobs_per_scenario"), 0)
    if jobs_per_scenario != as_int(study.get("jobs_per_scenario")):
        errors.append("jobs_per_scenario disagrees with C2b micro preregistration")
    if str(payload.get("study_id", "")) != str(study.get("study_id", "")):
        errors.append("study_id disagrees with C2b micro preregistration")
    if str(payload.get("study_mode", "")) != str(study.get("mode", "")):
        errors.append("study_mode disagrees with C2b preregistration")
    timing_preregistration = dict(payload.get("decision_timing_preregistration") or {})
    expected_context = str(timing_preregistration.get("decision_context", ""))
    expected_rule = str(timing_preregistration.get("selection_rule", ""))
    expected_update = as_int(timing_preregistration.get("decision_update_index"))
    if (
        expected_context != str(study.get("decision_context"))
        or expected_rule != str(study.get("decision_timing_selection_rule"))
        or expected_update != as_int(study.get("decision_update_index"))
    ):
        errors.append("C2b decision-timing preregistration disagrees with the machine contract")
    if as_int(timing_preregistration.get("outcome_horizon_updates")) != OUTCOME_HORIZON_UPDATES:
        errors.append("C2b requires an exact U440 outcome horizon")
    if timing_preregistration.get("early_stop_disabled") is not True:
        errors.append("C2b must disable early stop")
    payload_body = dict(payload)
    recorded_payload_sha = str(payload_body.pop("payload_sha256", ""))
    if recorded_payload_sha != canonical_sha(payload_body):
        errors.append("payload sha mismatch")
    behavior = read(BEHAVIOR)
    seen: set[tuple[str, int]] = set()
    for raw in list(payload.get("jobs") or []):
        job = dict(raw)
        try:
            scenario, seed = str(job["scenario_cell_id"]), as_int(job["seed"])
            if scenario not in {"G0T1", "G1T1"}:
                raise ContractError("illegal scenario cell")
            if (scenario, seed) in seen:
                raise ContractError("duplicate scenario/seed row")
            seen.add((scenario, seed))
            source = dict(job["source"])
            for key in (
                "baseline_gate_decision",
                "actoroff_plan",
                "actoroff_result",
                "actoroff_execution_evidence",
                "actoroff_job_manifest",
                "candidate_manifest_v1",
            ):
                path = resolve(str(source[f"{key}_path"]))
                if sha(path) != str(source[f"{key}_sha256"]):
                    raise ContractError(f"stale source {key}")
            actoroff = validate_actoroff(resolve(str(source["actoroff_job_manifest_path"])))
            if str(source["actoroff_job_payload_sha256"]) != str(actoroff.get("payload_sha256", "")):
                raise ContractError("actor-off JobManifest payload changed")
            if scenario_for(actoroff, behavior) != scenario:
                raise ContractError("scenario cell changed")
            study_cell = dict(dict(study.get("scenario_cells") or {}).get(scenario) or {})
            combination = dict(actoroff.get("combination") or {})
            if str(combination.get("id", "")) != str(study_cell.get("combination_id", "")):
                raise ContractError("actor-off combination disagrees with C2b micro preregistration")
            if str(combination.get("profile_id", "")) != str(study_cell.get("profile_id", "")):
                raise ContractError("actor-off profile disagrees with C2b micro preregistration")
            if seed not in {as_int(value) for value in list(study_cell.get("base_seeds") or [])}:
                raise ContractError("seed is outside the preregistered C2b micro base block")
            binding = dict(job["replay_binding"])
            if as_int(binding.get("seed")) != seed or str(binding.get("decision_context", "")) != str(job["decision_context"]):
                raise ContractError("replay binding mismatch")
            if as_int(binding.get("decision_update_index")) != as_int(job["decision_update_index"]):
                raise ContractError("replay update mismatch")
            plan_path = resolve(str(source["actoroff_plan_path"]))
            result_path = resolve(str(source["actoroff_result_path"]))
            plan, raw_result = read(plan_path), read(result_path)
            result, evidence_path, evidence_kind, actoroff_runner_sha256 = source_execution_evidence(
                plan_path=plan_path,
                result_path=result_path,
                plan=plan,
                raw_result=raw_result,
            )
            if evidence_path != resolve(str(source["actoroff_execution_evidence_path"])):
                raise ContractError("actor-off execution evidence path changed")
            if evidence_kind != str(source.get("actoroff_execution_evidence_kind", "")):
                raise ContractError("actor-off execution evidence kind changed")
            bound_actoroff_runner = resolve(str(source["actoroff_live_runner_path"]))
            if bound_actoroff_runner != ACTOROFF_LIVE_RUNNER.resolve():
                raise ContractError("actor-off live runner is noncanonical")
            if str(source.get("actoroff_live_runner_sha256", "")) != actoroff_runner_sha256:
                raise ContractError("source actor-off plan/result runner hashes disagree")
            gate = read(resolve(str(source["baseline_gate_decision_path"])))
            report = report_for(gate, binding)
            trace_for(result, binding, report)
            command = list(dict(job["episode_input"])["e8g_command"])
            runtime = dict(dict(job["episode_input"])["runtime_interpreter"])
            runner = dict(dict(job["episode_input"])["e8g_runner"])
            runtime_path, runner_path = resolve(str(runtime["path"])), resolve(str(runner["path"]))
            if sha(runtime_path) != str(runtime["sha256"]) or sha(runner_path) != str(runner["sha256"]):
                raise ContractError("stale runtime binding")
            if len(command) < 2 or Path(str(command[0])).resolve() != runtime_path or Path(str(command[1])).resolve() != runner_path:
                raise ContractError("command is not manifest-bound")
            public = resolve(single_command_value(command, "--public-manifest"))
            hidden = resolve(single_command_value(command, "--hidden-manifest"))
            source_policy_updates = as_int(single_command_value(command, "--policy-updates"))
            source_row_timeout_sec = as_int(dict(actoroff.get("budget") or {}).get("row_timeout_sec"))
            if source_row_timeout_sec <= 0:
                raise ContractError("source actor-off JobManifest lacks a positive row_timeout_sec")
            if as_int(single_command_value(command, "--smoke-seed")) != seed:
                raise ContractError("command seed does not match replay binding")
            if as_int(gate.get("smoke_seed")) != seed:
                raise ContractError("gate seed does not match replay binding")
            if str(gate.get("public_manifest_hash_sha256", "")) != sha(public):
                raise ContractError("gate public manifest hash does not match command")
            if str(gate.get("hidden_manifest_hash_sha256", "")) != sha(hidden):
                raise ContractError("gate hidden manifest hash does not match command")
            timing = decision_timing_from(
                report,
                binding,
                source_policy_updates=source_policy_updates,
            )
            if timing != dict(binding.get("decision_timing") or {}):
                raise ContractError("replay decision timing is stale")
            if (
                timing["decision_context"] != expected_context
                or timing["decision_update_index"] != expected_update
            ):
                raise ContractError("job does not belong to the preregistered decision-timing stratum")
            config = dict(binding.get("configuration_hash_payload") or {})
            if str(binding.get("configuration_sha256", "")) != canonical_sha(config):
                raise ContractError("configuration hash is stale")
            if (
                config.get("command") != command
                or config.get("public_manifest_sha256") != sha(public)
                or config.get("hidden_manifest_sha256") != sha(hidden)
                or config.get("seed") != seed
                or config.get("scenario_cell_id") != scenario
                or config.get("decision_context") != binding.get("decision_context")
                or as_int(config.get("decision_update_index")) != as_int(binding.get("decision_update_index"))
                or config.get("public_state_hash") != binding.get("public_state_hash")
                or config.get("candidate_set_hash") != binding.get("candidate_set_hash")
                or config.get("decision_timing") != timing
                or as_int(config.get("row_timeout_sec")) != source_row_timeout_sec
            ):
                raise ContractError("configuration payload does not bind command/manifests")
            episode_input = dict(job.get("episode_input") or {})
            if (
                as_int(episode_input.get("source_policy_updates")) != source_policy_updates
                or as_int(episode_input.get("row_timeout_sec")) != source_row_timeout_sec
                or as_int(episode_input.get("c2b_outcome_horizon_updates")) != OUTCOME_HORIZON_UPDATES
                or episode_input.get("disable_early_stop_required") is not True
            ):
                raise ContractError("episode input does not bind exact U440/no-early-stop execution")
            slate = slate_from(report, binding)
            if list(job.get("forced_actions") or []) != slate:
                raise ContractError("slate differs from deterministic preregistered source selection")
            if tuple(str(item.get("role", "")) for item in slate) != tuple(study.get("action_roles") or []):
                raise ContractError("slate roles disagree with C2b micro preregistration")
            outcome = dict(job.get("oracle_evaluation") or {})
            if (
                as_int(outcome.get("policy_updates")) != OUTCOME_HORIZON_UPDATES
                or as_int(outcome.get("row_timeout_sec")) != source_row_timeout_sec
                or outcome.get("primary_outcome") != "confirmed_by_budget.U440"
                or "aurc_confirmed" not in tuple(outcome.get("secondary_outcomes") or ())
                or outcome.get("safety_noninferiority_required") is not True
            ):
                raise ContractError("C2b requires U440 confirmed outcome")
        except (KeyError, ContractError, OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"{job.get('job_id', '<unknown>')}: {exc}")
    if not seen:
        errors.append("zero jobs")
    if any(sum(1 for scenario, _seed in seen if scenario == cell) != jobs_per_scenario for cell in required_cells):
        errors.append("job counts do not match jobs_per_scenario in every required scenario")
    for cell in required_cells:
        expected_seeds = {as_int(value) for value in list(dict(study["scenario_cells"])[cell]["base_seeds"])}
        actual_seeds = {seed for scenario, seed in seen if scenario == cell}
        if actual_seeds != expected_seeds:
            errors.append(f"{cell} seed block disagrees with C2b micro preregistration")
    if errors:
        raise ContractError("; ".join(errors))
    return dict(payload)


def build(args: argparse.Namespace) -> dict[str, Any]:
    behavior = read(BEHAVIOR)
    study = registered_study(str(args.study_id))
    if str(args.study_id) != str(study["study_id"]):
        raise ContractError("study-id must match the frozen C2b micro preregistration")
    required_cells = tuple(study["required_scenario_cells"])
    jobs_per_scenario = as_int(study["jobs_per_scenario"])
    decision_update_index = as_int(study["decision_update_index"])
    rows: list[dict[str, Any]] = []
    for raw_path in args.candidate_manifest_v1:
        source_path = resolve(raw_path)
        source = read(source_path)
        if source.get("schema") != "md_qd_swarm_t32_forced_candidate_rollout_job_manifest_v1":
            raise ContractError(f"wrong candidate manifest schema: {source_path}")
        for row in list(source.get("jobs") or []):
            value = source_from_v1(dict(row), behavior)
            value["source"]["candidate_manifest_v1_path"] = str(source_path)
            value["source"]["candidate_manifest_v1_sha256"] = sha(source_path)
            rows.append(value)
    rows = [
        row
        for row in rows
        if row["decision_context"] == "runtime_retask"
        and int(row["decision_update_index"]) == decision_update_index
    ]
    selected: list[dict[str, Any]] = []
    for cell in required_cells:
        cell_spec = dict(dict(study["scenario_cells"])[cell])
        expected_seeds = [as_int(value) for value in list(cell_spec["base_seeds"])]
        if expected_seeds != [as_int(value) for value in list(study["base_seed_block"])]:
            raise ContractError(f"{cell} does not preserve the shared preregistered base seed block")
        for seed in expected_seeds:
            candidates = [
                row
                for row in rows
                if row["scenario_cell_id"] == cell and as_int(row["seed"]) == seed
            ]
            if len(candidates) != 1:
                raise ContractError(
                    f"{cell}/seed{seed} requires exactly one complete U{decision_update_index} C2b source slate; found {len(candidates)}"
                )
            selected.append(candidates[0])
    if len(selected) != len(required_cells) * jobs_per_scenario:
        raise ContractError("C2b selected job count disagrees with preregistration")
    for index, row in enumerate(selected):
        row["job_id"] = f"c2b_{row['scenario_cell_id'].lower()}_{index:02d}_seed{row['seed']}_u{row['decision_update_index']}"
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "builder_sha256": sha(Path(__file__).resolve()),
        "study_id": args.study_id,
        "study_mode": study["mode"],
        "oracle_protocol": PROTOCOL,
        "snapshot_clone": False,
        "required_scenario_cells": list(required_cells),
        "jobs_per_scenario": jobs_per_scenario,
        "decision_timing_preregistration": {
            "decision_context": "runtime_retask",
            "selection_rule": study["decision_timing_selection_rule"],
            "decision_update_index": decision_update_index,
            "outcome_horizon_updates": OUTCOME_HORIZON_UPDATES,
            "early_stop_disabled": True,
        },
        "contracts": {"machine": {"path": str(MACHINE), "sha256": sha(MACHINE)}, "behavior_pressure": {"path": str(BEHAVIOR), "sha256": sha(BEHAVIOR)}},
        "jobs": selected,
        "formal_qd_score_allowed": False,
        "paper_main_table_permission": False,
        "claim_boundary": [
            "C2b measures a pre-registered slate maximum over executed useful alternatives only.",
            "F9 hard-negative rows are discrimination diagnostics and never count as headroom candidates.",
            "Matched replay starts at episode start; it is not a simulator snapshot clone.",
            "A C2b micro pass can only unlock its registered 12-seed confirmatory oracle, never C3/C4 directly.",
        ],
    }
    payload["payload_sha256"] = canonical_sha(payload)
    return validate(payload)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--study-id", required=True)
    build_parser.add_argument("--candidate-manifest-v1", action="append", required=True)
    build_parser.add_argument("--output", required=True)
    check_parser = sub.add_parser("validate")
    check_parser.add_argument("--job-manifest", required=True)
    args = parser.parse_args()
    try:
        if args.command == "validate":
            value = validate(read(resolve(args.job_manifest)))
            print(json.dumps({"status": "pass", "schema": value["schema"], "job_count": len(value["jobs"]), "payload_sha256": value["payload_sha256"]}, sort_keys=True))
            return 0
        value = build(args)
        output = Path(args.output).resolve()
        dump(output, value)
        print(json.dumps({"status": "written", "output": str(output), "job_count": len(value["jobs"]), "execution_row_count": len(value["jobs"]) * len(ROLE_ORDER), "payload_sha256": value["payload_sha256"]}, sort_keys=True))
        return 0
    except ContractError as exc:
        raise SystemExit(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
