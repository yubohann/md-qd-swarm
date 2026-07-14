#!/usr/bin/env python3
"""Publish the completed and consumed state of the one r7/action_00 authorization."""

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
AUTH_SCHEMA = "md_qd_swarm_t32_city_only_c3_r7_action00_default_forced_authorization_v2"
COMPLETION_SCHEMA = "md_qd_swarm_t32_city_only_c3_r7_action00_default_forced_completion_v1"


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
        raise ValueError(f"missing required artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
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


def _atomic_text(path: Path, text: str) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", delete=False, dir=path.parent
        ) as stream:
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
    payload = _read(path)
    if payload.get("gate_status") != expected:
        raise ValueError(f"wrong gate at {path}: {payload.get('gate_status')}")
    return payload


def _match_ref(row: dict[str, Any], path: Path) -> bool:
    return Path(str(row.get("path") or "")).resolve() == path.resolve() and str(
        row.get("sha256") or ""
    ) == _sha(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorization", required=True, type=Path)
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
    parser.add_argument("--execution-plan", required=True, type=Path)
    parser.add_argument("--runtime-log", required=True, type=Path)
    parser.add_argument("--runtime-log-audit", required=True, type=Path)
    parser.add_argument("--forced-result", required=True, type=Path)
    parser.add_argument("--strict-forced-audit", required=True, type=Path)
    parser.add_argument("--closed-loop-label", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    paths = {
        name: getattr(args, name).resolve()
        for name in (
            "authorization",
            "dispatch",
            "discovery_result",
            "discovery_strict_audit",
            "completion_audit",
            "replay_binding",
            "cpu_smoke",
            "source_binding",
            "smoke_field_audit",
            "long_budget_preflight",
            "command_plan",
            "execution_plan",
            "runtime_log",
            "runtime_log_audit",
            "forced_result",
            "strict_forced_audit",
            "closed_loop_label",
        )
    }
    if any(path.drive.upper() == "F:" or not path.is_relative_to(ROOT.resolve()) for path in paths.values()):
        raise ValueError("all completion artifacts must be under the project root and outside F:")
    authorization = _read(paths["authorization"])
    if authorization.get("schema") != AUTH_SCHEMA or authorization.get("status") != "authorized_exactly_one_action00_forced_replay":
        raise ValueError("authorization is not the immutable r7/action_00 V2 record")
    auth_permissions = dict(authorization.get("permissions") or {})
    if auth_permissions.get("r7_seed2026079701_g0t1_action00_default_forced_replay") is not True or any(
        auth_permissions.get(name) is not False
        for name in ("discovery", "non_default_actions", "g1t1", "second_seed", "collection", "c3_training", "c4", "c5", "validation64", "blind128")
    ):
        raise ValueError("immutable authorization has an invalid permission surface")
    prelaunch = {
        name: _binding(paths[name])
        for name in (
            "dispatch", "discovery_result", "discovery_strict_audit", "completion_audit",
            "replay_binding", "cpu_smoke", "source_binding", "smoke_field_audit",
            "long_budget_preflight", "command_plan",
        )
    }
    if dict(authorization.get("evidence_inputs") or {}) != prelaunch:
        raise ValueError("immutable authorization no longer binds the supplied prelaunch artifacts")
    command_plan = _read(paths["command_plan"])
    execution_plan = _read(paths["execution_plan"])
    result = _read(paths["forced_result"])
    label = _read(paths["closed_loop_label"])
    strict_forced_audit = _require_gate(
        paths["strict_forced_audit"], "pass_city_only_c3_r7_action00_default_forced_return"
    )
    runtime_log_audit = _require_gate(
        paths["runtime_log_audit"], "pass_city_only_c3_r7_action00_runtime_log_audit"
    )
    if not (
        command_plan.get("command_only") is True
        and command_plan.get("plan_role") == "command_only_preflight"
        and execution_plan.get("command_only") is False
        and execution_plan.get("plan_role") == "execution_launch"
        and execution_plan.get("isaac_started") is True
        and _match_ref(dict(execution_plan.get("command_plan") or {}), paths["command_plan"])
        and result.get("status") == "pass_c3_forced_return"
        and int(result.get("execution_returncode", -1)) == 0
        and _match_ref(dict(result.get("execution_plan") or {}), paths["execution_plan"])
        and _match_ref(dict(result.get("runtime_stdout_stderr_log") or {}), paths["runtime_log"])
        and label.get("closed_loop_label_training_eligible") is True
        and label.get("route_executed") is True
        and label.get("hidden_leakage") is False
        and float(dict(label.get("return_weights") or {}).get("qd_score", -1)) == 0.0
        and float(dict(label.get("return_weights") or {}).get("duplicate_coverage", -1)) == 0.0
        and dict(strict_forced_audit.get("runtime_stdout_stderr_log") or {}) == _binding(paths["runtime_log"])
        and dict(runtime_log_audit.get("forced_result") or {}) == _binding(paths["forced_result"])
        and dict(runtime_log_audit.get("strict_forced_return_audit") or {}) == _binding(paths["strict_forced_audit"])
        and dict(runtime_log_audit.get("execution_plan") or {}) == _binding(paths["execution_plan"])
    ):
        raise ValueError("completed execution chain failed strict reconciliation")

    completion = {
        "schema": COMPLETION_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": _binding(paths["authorization"]),
        "prelaunch_bindings": prelaunch,
        "execution_bindings": {
            name: _binding(paths[name])
            for name in (
                "execution_plan", "runtime_log", "runtime_log_audit", "forced_result",
                "strict_forced_audit", "closed_loop_label",
            )
        },
        "execution_summary": {
            "layout_id": result.get("layout_id"),
            "base_seed": result.get("base_seed"),
            "scenario_cell_id": result.get("scenario_cell_id"),
            "action_index": result.get("action_index"),
            "action_role": result.get("action_role"),
            "candidate_action_id": result.get("candidate_action_id"),
            "candidate_set_hash": result.get("candidate_set_hash"),
            "public_state_hash": result.get("public_state_hash"),
            "route_hash": result.get("route_hash"),
            "executed_route_hash": result.get("executed_route_hash"),
            "route_executed": dict(result.get("rollout_metrics") or {}).get("route_executed"),
            "realized_return": label.get("score"),
            "confirmed_u120": dict(result.get("rollout_metrics") or {}).get("confirmed@U120"),
            "aurc_confirmed": dict(result.get("rollout_metrics") or {}).get("AURC-confirmed"),
            "hidden_leakage": result.get("hidden_leakage"),
            "replay_mode": result.get("replay_mode"),
            "snapshot_clone": result.get("snapshot_clone"),
        },
        "consumed_permissions": {
            "r7_seed2026079701_g0t1_action00_default_forced_replay": False,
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
        "gate_status": "pass_city_only_c3_r7_action00_default_forced_completion_reconciled",
        "next_gate": "no_automatic_nondefault_authorization",
        "claim_boundary": (
            "The one V2 action_00 authorization is consumed. This is a City-only strict default return "
            "label from replay-from-episode-start, not a selector comparison, C3 training, RL, QD, "
            "map-disjoint, validation, blind, or generalization result."
        ),
    }
    output = args.output.resolve()
    if output.exists():
        existing = _read(output)
        expected_without_timestamp = dict(completion)
        existing_without_timestamp = dict(existing)
        expected_without_timestamp.pop("created_utc", None)
        existing_without_timestamp.pop("created_utc", None)
        if existing_without_timestamp != expected_without_timestamp:
            raise ValueError("completion reconciliation already exists with different content")
        completion = existing
    else:
        _atomic_json(output, completion)

    registry = _read(REGISTRY)
    status = _read(STATUS)
    auth_binding = _binding(paths["authorization"])
    completion_binding = _binding(output)
    execution_bindings = completion["execution_bindings"]
    r7_entry = {
        "status": "completed_action00_default_forced_authorization_consumed",
        "within_city_only": True,
        "map_disjoint": False,
        "authorization": auth_binding,
        "bindings": prelaunch,
        "completion": completion_binding,
        "execution_bindings": execution_bindings,
        "permissions": copy.deepcopy(completion["consumed_permissions"]),
        "evidence_level": "within_city_single_default_strict_closed_loop_label",
        "claim_boundary": completion["claim_boundary"],
    }
    registry["city_only_c3_r7_action00_default_forced_v2"] = r7_entry
    city = dict(registry.get("city_only_c3_first_fresh_discovery") or {})
    city["status"] = "discovery_completed_action00_default_forced_completed"
    city["r7_action00_default_forced_authorization"] = auth_binding
    city["r7_action00_default_forced_completion"] = completion_binding
    city["permissions"] = {
        **dict(city.get("permissions") or {}),
        "one_fresh_g0t1_discovery": False,
        "forced_actions": False,
        "r7_action00_default_only": False,
        "g1t1": False,
        "second_seed": False,
        "collection_rollout": False,
        "c3_training": False,
        "c4": False,
        "c5": False,
        "validation64": False,
        "blind128": False,
    }
    city["claim_boundary"] = completion["claim_boundary"]
    registry["city_only_c3_first_fresh_discovery"] = city
    permission = dict(registry.get("current_permission") or {})
    permission.update({
        "city_only_first_fresh_g0t1_discovery_allowed_after_preflight": False,
        "city_only_c3_r7_seed2026079701_g0t1_action00_default_forced_allowed_after_v2_preflight": False,
        "city_only_c3_r7_seed2026079701_g0t1_nondefault_forced_allowed": False,
        "city_only_c3_r7_seed2026079701_g1t1_allowed": False,
        "city_only_c3_r7_second_seed_allowed": False,
        "c3_collection_allowed": False,
        "formal_training_allowed": False,
        "c4_allowed": False,
        "c5_allowed": False,
        "validation64_allowed": False,
        "blind128_allowed": False,
        "c3_reason": (
            "r7/seed2026079701/G0T1 action_00 default forced replay is completed and its one-action "
            "authorization is consumed. Non-default actions, G1T1, another seed, collection, C3 training, "
            "C4/C5, validation and blind remain closed pending separate authority."
        ),
    })
    registry["current_permission"] = permission
    authority = dict(registry.get("authority") or {})
    authority["active_document_authority"] = _binding(ACTIVE_DOCUMENT_AUTHORITY)
    authority["active_execution_authority"] = _binding(ACTIVE / "00_INDEX_AND_AUTHORITY.md")
    registry["authority"] = authority
    frozen = dict(registry.get("frozen_code") or {})
    completion_code = {
        "c3_r7_action00_runtime_log_auditor": _binding(
        ROOT / "scripts" / "audit_t32_city_only_c3_r7_action00_runtime_log.py"
        ),
        "c3_r7_action00_completion_reconciler": _binding(
        ROOT / "scripts" / "reconcile_t32_city_only_c3_r7_action00_default_forced_completion.py"
        ),
    }
    frozen.update(completion_code)
    registry["frozen_code"] = frozen
    registry_binding = dict(registry.get("c3_source_binding") or {})
    registry_current_code = dict(registry_binding.get("current_code") or {})
    registry_current_code.update(completion_code)
    registry_binding["current_code"] = registry_current_code
    registry["c3_source_binding"] = registry_binding
    active_train_side_code = dict(registry.get("active_train_side_code") or {})
    active_train_side_code.update(completion_code)
    registry["active_train_side_code"] = active_train_side_code
    _atomic_json(REGISTRY, registry)

    sources = dict(status.get("sources") or {})
    sources["active_document_authority"] = _binding(ACTIVE_DOCUMENT_AUTHORITY)
    sources["active_execution_authority"] = _binding(ACTIVE / "00_INDEX_AND_AUTHORITY.md")
    sources["experiment_registry"] = _binding(REGISTRY)
    sources["city_only_c3_r7_action00_default_forced_authorization"] = auth_binding
    sources["city_only_c3_r7_action00_default_forced_command_plan"] = prelaunch["command_plan"]
    sources["city_only_c3_r7_action00_default_forced_smoke_field_audit"] = prelaunch["smoke_field_audit"]
    sources["city_only_c3_r7_action00_default_forced_long_budget_preflight"] = prelaunch["long_budget_preflight"]
    sources["city_only_c3_r7_action00_default_forced_completion"] = completion_binding
    sources["city_only_c3_r7_action00_default_forced_execution_plan"] = execution_bindings["execution_plan"]
    sources["city_only_c3_r7_action00_default_forced_runtime_log"] = execution_bindings["runtime_log"]
    sources["city_only_c3_r7_action00_default_forced_runtime_log_audit"] = execution_bindings["runtime_log_audit"]
    sources["city_only_c3_r7_action00_default_forced_result"] = execution_bindings["forced_result"]
    sources["city_only_c3_r7_action00_default_forced_strict_audit"] = execution_bindings["strict_forced_audit"]
    sources["city_only_c3_r7_action00_default_forced_closed_loop_label"] = execution_bindings["closed_loop_label"]
    status["sources"] = sources
    status["current_permission"] = copy.deepcopy(permission)
    status_binding = dict(status.get("c3_source_binding") or {})
    status_binding["registry_sha256"] = _sha(REGISTRY)
    status_binding["current_code"] = registry_current_code
    forced_binding = dict(status_binding.get("city_only_forced_return_v2") or {})
    forced_binding.update({
        "r7_action00_authorization": auth_binding,
        "r7_action00_completion": completion_binding,
        "r7_action00_runtime_log_audit": execution_bindings["runtime_log_audit"],
        "gate_status": "pass_city_only_c3_r7_action00_default_forced_completion_reconciled",
        "claim_boundary": completion["claim_boundary"],
    })
    status_binding["city_only_forced_return_v2"] = forced_binding
    status["c3_source_binding"] = status_binding
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {
        "status": "city_only_r7_seed2026079701_g0t1_action00_default_forced_completed",
        "reason": (
            "The one authorized City-only r7 G0T1 action_00 default forced replay completed with a strict "
            "closed-loop label. The authorization is consumed. It is not a selector comparison or C3 training; "
            "non-default actions, G1T1, another seed, collection, C3 training, C4/C5, validation and blind remain closed."
        ),
    }
    stages["city_only_clean_episode_g0t1"] = {
        "status": "discovery_completed_action00_default_forced_completed",
        "reason": (
            "r7 discovery and exactly one separate action_00 replay are immutable completed evidence. "
            "The V2 action authorization is consumed and cannot be rerun."
        ),
    }
    status["stage_status"] = stages
    status["one_sentence_status"] = (
        "r7 City G0T1 discovery and its one action_00 default forced replay are complete; the authorization is consumed and no further Isaac work is open."
    )
    status["next_actions"] = [
        "Preserve the completed strict default label and its warning audit; do not start another Isaac action without separate authority."
    ]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, """# T32 Current Status

## Active City C3 Gate

The r7 `RIVERMARK_CITY`/G0T1/seed `2026079701` discovery and its separately authorized `action_00` `heuristic_default` forced replay are complete immutable within-City evidence. The default replay ran from episode start at U120 with 80 steps/update, one Isaac process and zero retries. Its execution plan, forced result, strict closed-loop label, route lineage and persisted stdout/stderr log are bound. The V2 authorization is consumed and must not be reused.

The action completed with `confirmed@U120=4`, confirmed AURC `230.0`, route execution, no hidden leakage, no safety termination and a default-relative return label of `0.0`. That zero is expected for a default action scored against itself; it is not a selector comparison or a method-performance result. The persisted log records missing USD references and PhysX point-instancer warnings. They were nonfatal in this execution but remain an explicit asset/scene-observability concern and do not unlock collection or training.

## Boundaries

No discovery rerun, non-default action, G1T1, second seed, collection, C3 training, C4, C5, validation64 or blind128 is authorized. The replay is not a cloned simulator state or formal matched-state oracle. This evidence remains City-only and cannot claim RL, QD, map-disjointness, cross-map generalization, validation or blind performance.
""")
    print(json.dumps({
        "completion": completion_binding,
        "registry": _binding(REGISTRY),
        "status": _binding(STATUS),
        "status_markdown": _binding(STATUS_MD),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
