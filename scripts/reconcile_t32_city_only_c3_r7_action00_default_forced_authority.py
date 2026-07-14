"""Publish the narrow r7/action_00 default-forced execution authorization."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
ACTIVE = PLAN / "ACTIVE_PLAN_SET_2026-07-12"
ACTIVE_DOCUMENT_AUTHORITY = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
STATUS_MD = PLAN / "CURRENT_STATUS.md"
AUTHORIZATION = PLAN / "T32_CITY_ONLY_C3_R7_ACTION00_DEFAULT_FORCED_AUTHORIZATION_V2_2026-07-13.json"
AUTH_SCHEMA = "md_qd_swarm_t32_city_only_c3_r7_action00_default_forced_authorization_v2"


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
        raise ValueError(f"missing bound artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _atomic_json(path: Path, payload: dict[str, Any], *, must_not_exist: bool = False) -> None:
    if must_not_exist and path.exists():
        raise ValueError(f"refusing to overwrite immutable authorization: {path}")
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False, dir=path.parent) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=True, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if must_not_exist:
            # O_EXCL is needed because a separate authority publisher must not race this one.
            with path.open("x", encoding="utf-8", newline="\n") as destination:
                destination.write(temporary.read_text(encoding="utf-8"))
                destination.flush()
                os.fsync(destination.fileno())
            temporary.unlink()
        else:
            os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_text(path: Path, text: str) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False, dir=path.parent) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _require_gate(path: Path, expected: str) -> dict[str, Any]:
    value = _read(path)
    if value.get("gate_status") != expected:
        raise ValueError(f"wrong gate at {path}: {value.get('gate_status')}")
    return value


def _validate(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    paths = {
        "dispatch": args.dispatch.resolve(),
        "discovery_result": args.discovery_result.resolve(),
        "discovery_strict_audit": args.discovery_strict_audit.resolve(),
        "completion_audit": args.completion_audit.resolve(),
        "replay_binding": args.replay_binding.resolve(),
        "cpu_smoke": args.cpu_smoke.resolve(),
        "source_binding": args.source_binding.resolve(),
        "smoke_field_audit": args.smoke_field_audit.resolve(),
        "long_budget_preflight": args.long_budget_preflight.resolve(),
        "command_plan": args.command_plan.resolve(),
    }
    smoke = _require_gate(paths["smoke_field_audit"], "pass_city_only_c3_r7_action00_default_forced_smoke_field_audit_v2")
    long = _require_gate(paths["long_budget_preflight"], "pass_city_only_c3_r7_action00_default_forced_long_budget_preflight_v2")
    source = _require_gate(paths["source_binding"], "pass_city_only_c3_forced_return_v2_current_source_binding")
    cpu = _require_gate(paths["cpu_smoke"], "pass_city_only_c3_forced_return_v2_cpu_smoke")
    completion = _require_gate(paths["completion_audit"], "pass_city_only_c3_first_fresh_discovery_completion_reconciled")
    strict = _require_gate(paths["discovery_strict_audit"], "pass_city_only_c3_collection_discovery_strict_lineage_and_runtime_opportunity")
    replay = _require_gate(paths["replay_binding"], "pass_city_only_c3_forced_replay_binding")
    plan = _read(paths["command_plan"])
    if (
        plan.get("schema") != "md_qd_swarm_t32_c3_forced_return_plan_v2"
        or plan.get("command_only") is not True
        or plan.get("plan_role") != "command_only_preflight"
        or int(plan.get("action_index", -1)) != 0
        or plan.get("action_id") != "RIVERMARK_CITY|d0|a3|p4|descriptor_cell_ranker_candidate+route_continuity"
        or paths["command_plan"].parent.name != "action_00"
    ):
        raise ValueError("command plan is not the immutable r7/action_00 default preflight")
    if any(path.exists() for path in (
        paths["command_plan"].parent / "c3_forced_return_execution_plan.json",
        paths["command_plan"].parent / "c3_forced_return_runtime_stdout_stderr.log",
        paths["command_plan"].parent / "c3_forced_return_result.json",
        paths["command_plan"].parent / "c3_closed_loop_label.json",
    )):
        raise ValueError("action_00 already has execution output")
    if not all(bool(value) for value in dict(smoke.get("checks") or {}).values()):
        raise ValueError("smoke-field audit contains a failed check")
    if not all(bool(value) for value in dict(long.get("checks") or {}).values()):
        raise ValueError("long-budget preflight contains a failed check")
    if dict(smoke.get("inputs") or {}).get("command_plan") != _binding(paths["command_plan"]):
        raise ValueError("smoke-field audit binds a different command plan")
    if dict(long.get("inputs") or {}).get("command_plan") != _binding(paths["command_plan"]):
        raise ValueError("long-budget preflight binds a different command plan")
    if dict(long.get("smoke_field_audit") or {}) != _binding(paths["smoke_field_audit"]):
        raise ValueError("long-budget preflight binds a different smoke-field audit")
    if dict(source.get("command_plan") or {}) != _binding(paths["command_plan"]):
        raise ValueError("source-binding audit binds a different command plan")
    if dict(cpu.get("command_plan") or {}) != _binding(paths["command_plan"]):
        raise ValueError("CPU smoke binds a different command plan")
    if not (
        completion.get("isaac_started") is False
        and source.get("isaac_started") is False
        and source.get("long_rollout_started") is False
        and cpu.get("isaac_started") is False
    ):
        raise ValueError("prelaunch artifact incorrectly reports an action_00 execution")
    return {name: _binding(path) for name, path in paths.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", required=True, type=Path)
    parser.add_argument("--discovery-result", required=True, type=Path)
    parser.add_argument("--discovery-strict-audit", required=True, type=Path)
    parser.add_argument("--completion-audit", required=True, type=Path)
    parser.add_argument("--replay-binding", required=True, type=Path)
    parser.add_argument("--cpu-smoke", required=True, type=Path)
    parser.add_argument("--source-binding", required=True, type=Path)
    parser.add_argument("--smoke-field-audit", required=True, type=Path)
    parser.add_argument("--long-budget-preflight", required=True, type=Path)
    parser.add_argument("--command-plan", required=True, type=Path)
    parser.add_argument(
        "--refresh-existing-authorization",
        action="store_true",
        help="reconcile current status/registry only after verifying the immutable authorization",
    )
    args = parser.parse_args()
    bindings = _validate(args)
    if AUTHORIZATION.exists() and not args.refresh_existing_authorization:
        raise ValueError(f"authorization already exists and is immutable: {AUTHORIZATION}")

    proposed_authorization = {
        "schema": AUTH_SCHEMA,
        "authorization_id": "city_only_c3_r7_seed2026079701_g0t1_action00_default_forced_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "authorized_exactly_one_action00_forced_replay",
        "evidence_inputs": bindings,
        "effective_execution": {
            "layout_id": "RIVERMARK_CITY",
            "base_seed": 2026079701,
            "scenario_cell_id": "G0T1",
            "geometry_owner": "G0",
            "runtime_overlay": "T1_F4_F5",
            "within_city_only": True,
            "map_disjoint": False,
            "action_index": 0,
            "action_role": "heuristic_default",
            "forced_action_count": 1,
            "policy_updates": 120,
            "steps_per_update": 80,
            "parallelism": 1,
            "maximum_retries": 0,
            "expected_output_dir": str(args.command_plan.resolve().parent),
            "replay_mode": "replay_from_episode_start",
            "snapshot_clone": False,
            "formal_matched_state_oracle_claim": False,
        },
        "permissions": {
            "r7_seed2026079701_g0t1_action00_default_forced_replay": True,
            "discovery": False,
            "non_default_actions": False,
            "g1t1": False,
            "second_seed": False,
            "collection": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
            "validation64": False,
            "blind128": False,
        },
        "stop_rule": "One invocation only. Any execution, route, return-label, safety, or physics failure closes this authorization; no retry is authorized.",
        "claim_boundary": "This authorizes exactly one replay-from-episode-start default action. It is neither a discovery rerun nor evidence of C3 training, true RL, QD, map-disjointness, cross-map generalization, validation, or blind performance.",
    }
    if AUTHORIZATION.exists():
        authorization = _read(AUTHORIZATION)
        if (
            authorization.get("schema") != AUTH_SCHEMA
            or authorization.get("authorization_id") != proposed_authorization["authorization_id"]
            or dict(authorization.get("evidence_inputs") or {}) != bindings
            or dict(authorization.get("effective_execution") or {})
            != dict(proposed_authorization["effective_execution"])
            or dict(authorization.get("permissions") or {})
            != dict(proposed_authorization["permissions"])
        ):
            raise ValueError("existing authorization differs from the validated immutable V2 authorization")
    else:
        authorization = proposed_authorization
        _atomic_json(AUTHORIZATION, authorization, must_not_exist=True)

    registry = _read(REGISTRY)
    status = _read(STATUS)
    source_binding_payload = _read(args.source_binding.resolve())
    auth_binding = _binding(AUTHORIZATION)
    r7_entry = {
        "status": "preflight_passed_action00_default_forced_authorized",
        "within_city_only": True,
        "map_disjoint": False,
        "authorization": auth_binding,
        "bindings": bindings,
        "permissions": copy.deepcopy(authorization["permissions"]),
        "claim_boundary": authorization["claim_boundary"],
    }
    registry["city_only_c3_r7_action00_default_forced_v2"] = r7_entry
    city = dict(registry.get("city_only_c3_first_fresh_discovery") or {})
    city["status"] = "discovery_completed_action00_default_forced_authorized"
    city["r7_action00_default_forced_authorization"] = auth_binding
    city["permissions"] = {
        **dict(city.get("permissions") or {}),
        "one_fresh_g0t1_discovery": False,
        "forced_actions": False,
        "r7_action00_default_only": True,
        "g1t1": False,
        "second_seed": False,
        "collection_rollout": False,
        "c3_training": False,
        "c4": False,
        "c5": False,
        "validation64": False,
        "blind128": False,
    }
    city["claim_boundary"] = "Discovery is immutable r7 evidence; v2 authorizes only action_00 default replay from a new episode start. No non-default, collection, training, RL, QD, validation, blind, map-disjoint, or generalization claim is authorized."
    registry["city_only_c3_first_fresh_discovery"] = city
    permission = dict(registry.get("current_permission") or {})
    permission.update({
        "city_only_first_fresh_g0t1_discovery_allowed_after_preflight": False,
        "city_only_c3_r7_seed2026079701_g0t1_action00_default_forced_allowed_after_v2_preflight": True,
        "city_only_c3_r7_seed2026079701_g0t1_nondefault_forced_allowed": False,
        "city_only_c3_r7_seed2026079701_g1t1_allowed": False,
        "city_only_c3_r7_second_seed_allowed": False,
        "c3_collection_allowed": False,
        "formal_training_allowed": False,
        "validation64_allowed": False,
        "blind128_allowed": False,
        "c3_reason": "r7/seed2026079701 G0T1 discovery is completed historical evidence. The v2 preflight now authorizes exactly one action_00 heuristic-default forced replay from a new episode start; discovery, non-default actions, G1T1, second seed, collection, C3 training, C4/C5, validation and blind remain closed.",
    })
    registry["current_permission"] = permission
    authority = dict(registry.get("authority") or {})
    authority["active_document_authority"] = _binding(ACTIVE_DOCUMENT_AUTHORITY)
    authority["active_execution_authority"] = _binding(ACTIVE / "00_INDEX_AND_AUTHORITY.md")
    registry["authority"] = authority
    binding = dict(registry.get("c3_source_binding") or {})
    forced = dict(binding.get("city_only_forced_return_v2") or {})
    forced.update({
        "r7_action00_smoke_field_audit": bindings["smoke_field_audit"],
        "r7_action00_long_budget_preflight": bindings["long_budget_preflight"],
        "r7_action00_authorization": auth_binding,
        "gate_status": "pass_city_only_c3_r7_action00_default_forced_authorized",
        "claim_boundary": "Current-code v2 binding plus one-action preflight/authorization. It does not alter the historical r7 discovery and authorizes no action beyond action_00.",
    })
    binding["city_only_forced_return_v2"] = forced
    binding["current_code"] = dict(source_binding_payload.get("current_code") or {})
    registry["c3_source_binding"] = binding
    active_train_side_code = dict(registry.get("active_train_side_code") or {})
    active_train_side_code.update(dict(source_binding_payload.get("current_code") or {}))
    registry["active_train_side_code"] = active_train_side_code
    frozen = dict(registry.get("frozen_code") or {})
    frozen["c3_r7_action00_default_forced_preflight_auditor"] = _binding(ROOT / "scripts" / "audit_t32_city_only_c3_r7_action00_default_forced_preflight.py")
    frozen["c3_r7_action00_default_forced_authority_reconciler"] = _binding(ROOT / "scripts" / "reconcile_t32_city_only_c3_r7_action00_default_forced_authority.py")
    for name, row in dict(source_binding_payload.get("current_code") or {}).items():
        frozen[name] = dict(row)
    registry["frozen_code"] = frozen
    _atomic_json(REGISTRY, registry)

    sources = dict(status.get("sources") or {})
    sources["active_document_authority"] = _binding(ACTIVE_DOCUMENT_AUTHORITY)
    sources["active_execution_authority"] = _binding(ACTIVE / "00_INDEX_AND_AUTHORITY.md")
    sources["experiment_registry"] = _binding(REGISTRY)
    sources["city_only_c3_r7_action00_default_forced_authorization"] = auth_binding
    sources["city_only_c3_r7_action00_default_forced_smoke_field_audit"] = bindings["smoke_field_audit"]
    sources["city_only_c3_r7_action00_default_forced_long_budget_preflight"] = bindings["long_budget_preflight"]
    sources["city_only_c3_r7_action00_default_forced_command_plan"] = bindings["command_plan"]
    status["sources"] = sources
    status["current_permission"] = copy.deepcopy(permission)
    status_binding = dict(status.get("c3_source_binding") or {})
    status_binding["registry_sha256"] = _sha(REGISTRY)
    status_binding["current_code"] = dict(source_binding_payload.get("current_code") or {})
    status_binding["city_only_forced_return_v2"] = forced
    status["c3_source_binding"] = status_binding
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {
        "status": "city_only_r7_seed2026079701_g0t1_action00_default_forced_authorized",
        "reason": "The r7 City-only discovery passed strict lineage/runtime opportunity. V2 now authorizes exactly one action_00 heuristic-default forced replay at U120 x 80 with one process and zero retries. Non-default actions, G1T1, another seed, collection, training, C4/C5, validation and blind remain closed.",
    }
    stages["city_only_clean_episode_g0t1"] = {
        "status": "discovery_completed_action00_default_forced_authorized",
        "reason": "r7 discovery is immutable. The separate v2 authorization binds only action_00 to the same CandidateSet/public-state identity under replay-from-episode-start semantics.",
    }
    status["stage_status"] = stages
    status["one_sentence_status"] = "r7 City G0T1 discovery is complete; v2 authorizes exactly one action_00 default forced replay under the immutable command plan, one-process and zero-retry contract."
    status["next_actions"] = ["Run exactly one r7/seed2026079701/G0T1/action_00 forced replay, then audit its strict return label before considering any other action."]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, """# T32 Current Status

## Active City C3 Gate

The r7 `RIVERMARK_CITY`/G0T1/seed `2026079701` discovery is immutable completed within-City evidence. Its strict audit binds the four-action CandidateSet, public decision identity, route lineage, safety, and runtime opportunity. Discovery must not be rerun.

V2 authorizes exactly one `action_00` `heuristic_default` forced replay from episode start: U120, 80 steps/update, one Isaac process and zero retries. The immutable command plan, current source binding, smoke-field audit and long-budget preflight are bound. An execution plan and combined stdout/stderr log must be newly created by that one launch.

## Boundaries

No non-default action, G1T1, second seed, collection, C3 training, C4, C5, validation64 or blind128 is authorized. The replay is not a cloned simulator state or formal matched-state oracle. Any resulting evidence remains City-only and cannot claim RL, QD, map-disjointness, cross-map generalization, validation or blind performance.
""")
    print(json.dumps({
        "authorization": auth_binding,
        "registry": _binding(REGISTRY),
        "status": _binding(STATUS),
        "status_markdown": _binding(STATUS_MD),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
