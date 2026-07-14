#!/usr/bin/env python3
"""Authorize exactly one r7/G0T1/action_01 forced replay after CPU gates pass."""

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
ACTIVE_AUTHORITY = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
STATUS_MD = PLAN / "CURRENT_STATUS.md"
SCHEMA = "md_qd_swarm_t32_city_only_c3_r7_action01_opportunity_forced_authorization_v1"
ACTION_ID = (
    "RIVERMARK_CITY|d0|a1|p15|descriptor_cell_ranker_candidate+far_tail_sparse+"
    "myopic_confusable_candidate+route_continuity"
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"missing artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _match(row: dict[str, Any], path: Path) -> bool:
    return Path(str(row.get("path") or "")).resolve() == path.resolve() and str(
        row.get("sha256") or ""
    ) == _sha(path)


def _under_root(path: Path) -> bool:
    return path.resolve().drive.upper() != "F:" and path.resolve().is_relative_to(ROOT.resolve())


def _atomic_json(path: Path, payload: dict[str, Any], *, exclusive: bool = False) -> None:
    path = path.resolve()
    if exclusive and path.exists():
        raise ValueError(f"refusing to overwrite immutable authorization: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", delete=False, dir=path.parent
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=True, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_text(path: Path, text: str) -> None:
    path = path.resolve()
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", delete=False, dir=path.parent
        ) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "authorization", "dispatch", "discovery_result", "discovery_strict_audit",
        "discovery_completion", "action00_completion", "replay_binding", "cpu_smoke",
        "source_binding", "smoke_field_audit", "long_preflight", "command_plan",
        "baseline_result",
    ):
        parser.add_argument("--" + name.replace("_", "-"), dest=name, required=True, type=Path)
    args = parser.parse_args()
    paths = {name: getattr(args, name).resolve() for name in vars(args)}
    if not all(_under_root(path) for path in paths.values()):
        raise ValueError("authorization inputs and output must be project-local and outside F:")

    dispatch = _read(paths["dispatch"])
    discovery = _read(paths["discovery_result"])
    command_plan = _read(paths["command_plan"])
    baseline = _read(paths["baseline_result"])
    registry = _read(REGISTRY)
    status = _read(STATUS)
    source_binding = _read(paths["source_binding"])
    smoke = _read(paths["smoke_field_audit"])
    preflight = _read(paths["long_preflight"])
    action00_completion = _read(paths["action00_completion"])
    output_dir = paths["command_plan"].parent
    expected_output_dir = (
        ROOT / "paper_notes" / "t32_city_only_c3_collection_dispatch_cityslate_20260713_r7"
        / "runs" / "seed2026079701" / "g0t1" / "forced_returns" / "action_01"
    ).resolve()
    existing_runtime = [
        output_dir / name for name in (
            "c3_forced_return_execution_plan.json", "c3_forced_return_runtime_stdout_stderr.log",
            "c3_forced_return_result.json", "c3_closed_loop_label.json", "gate_decision.json",
        )
    ]
    current = dict(registry.get("current_permission") or {})
    status_current = dict(status.get("current_permission") or {})
    expected_inputs = {
        "dispatch": _binding(paths["dispatch"]),
        "discovery_result": _binding(paths["discovery_result"]),
        "discovery_strict_audit": _binding(paths["discovery_strict_audit"]),
        "discovery_completion": _binding(paths["discovery_completion"]),
        "action00_completion": _binding(paths["action00_completion"]),
        "replay_binding": _binding(paths["replay_binding"]),
        "cpu_smoke": _binding(paths["cpu_smoke"]),
        "source_binding": _binding(paths["source_binding"]),
        "smoke_field_audit": _binding(paths["smoke_field_audit"]),
        "long_preflight": _binding(paths["long_preflight"]),
        "command_plan": _binding(paths["command_plan"]),
        "baseline_result": _binding(paths["baseline_result"]),
    }
    checks = {
        "preflight_and_smoke_passed": (
            smoke.get("gate_status") == "pass_city_only_c3_r7_action01_opportunity_smoke_field_audit"
            and preflight.get("gate_status") == "pass_city_only_c3_r7_action01_opportunity_long_budget_preflight"
            and all(dict(preflight.get("checks") or {}).values())
            and _match(dict(preflight.get("smoke_field_audit") or {}), paths["smoke_field_audit"])
        ),
        "source_binding_passed": (
            source_binding.get("gate_status") == "pass_city_only_c3_r7_action01_opportunity_current_source_binding"
            and source_binding.get("isaac_started") is False
            and source_binding.get("long_rollout_started") is False
        ),
        "exact_action01_command_plan": (
            output_dir == expected_output_dir
            and command_plan.get("command_only") is True
            and command_plan.get("plan_role") == "command_only_preflight"
            and int(command_plan.get("action_index", -1)) == 1
            and command_plan.get("action_id") == ACTION_ID
            and command_plan.get("candidate_set_hash") == "5145ae677c4517b8"
            and command_plan.get("public_state_hash") == "af5607026245d4ef"
            and command_plan.get("decision_context") == "runtime_retask"
            and int(command_plan.get("decision_update_index", -1)) == 24
            and not any(path.exists() for path in existing_runtime)
            and not (output_dir / "c3_forced_return_plan.json").exists()
        ),
        "r7_city_dispatch_and_default_baseline": (
            dispatch.get("payload_sha256") == "c258abd780d38501c41eddf0c4cc889cb471a6be9155d5e56c9ff6eb2b55c1f3"
            and discovery.get("status") == "pass_c3_candidate_discovery"
            and baseline.get("status") == "pass_c3_forced_return"
            and baseline.get("action_role") == "heuristic_default"
            and baseline.get("candidate_set_hash") == command_plan.get("candidate_set_hash")
            and baseline.get("public_state_hash") == command_plan.get("public_state_hash")
            and _match(
                dict(dict(action00_completion.get("execution_bindings") or {}).get("forced_result") or {}),
                paths["baseline_result"],
            )
        ),
        "preauthorization_permissions_are_closed": (
            current == status_current
            and current.get("city_only_c3_r7_seed2026079701_g0t1_action00_default_forced_allowed_after_v2_preflight") is False
            and current.get("city_only_c3_r7_seed2026079701_g0t1_nondefault_forced_allowed") is False
            and current.get("city_only_c3_r7_seed2026079701_g0t1_action01_forced_allowed_after_preflight", False) is False
            and all(current.get(key) is False for key in (
                "city_only_c3_r7_seed2026079701_g1t1_allowed", "city_only_c3_r7_second_seed_allowed",
                "c3_collection_allowed", "formal_training_allowed", "c4_allowed", "c5_allowed",
                "validation64_allowed", "blind128_allowed",
            ))
        ),
    }
    if not all(checks.values()):
        raise ValueError(f"action_01 authorization prerequisites failed: {[name for name, ok in checks.items() if not ok]}")

    authorization = {
        "schema": SCHEMA,
        "authorization_id": "city_only_c3_r7_seed2026079701_g0t1_action01_runtime_opportunity_forced_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "authorized_exactly_one_action01_runtime_opportunity_forced_replay",
        "evidence_inputs": expected_inputs,
        "effective_execution": {
            "layout_id": "RIVERMARK_CITY", "base_seed": 2026079701, "scenario_cell_id": "G0T1",
            "geometry_owner": "G0", "runtime_overlay": "T1_F4_F5", "within_city_only": True,
            "map_disjoint": False, "action_index": 1, "action_role": "runtime_opportunity",
            "action_id": ACTION_ID, "candidate_set_hash": "5145ae677c4517b8",
            "public_state_hash": "af5607026245d4ef", "decision_context": "runtime_retask",
            "decision_update_index": 24, "forced_action_count": 1, "policy_updates": 120,
            "steps_per_update": 80, "parallelism": 1, "maximum_retries": 0,
            "replay_mode": "replay_from_episode_start", "snapshot_clone": False,
            "formal_matched_state_oracle_claim": False, "expected_output_dir": str(expected_output_dir),
        },
        "permissions": {
            "r7_seed2026079701_g0t1_action01_runtime_opportunity_forced_replay": True,
            "discovery": False, "action00": False, "action02": False, "action03": False,
            "g1t1": False, "second_seed": False, "collection": False, "c3_training": False,
            "c4": False, "c5": False, "validation64": False, "blind128": False,
        },
        "stop_rule": "One invocation only. Execution, route override, return-label, safety, physics, or runtime failure consumes this authorization; no retry or automatic next action is authorized.",
        "claim_boundary": "This authorizes exactly one City-only replay-from-episode-start action_01 runtime-opportunity action against the completed action_00 default. It is neither a discovery rerun nor C3 training, true RL, QD, map-disjoint, cross-map, validation, blind, or generalization evidence.",
    }
    _atomic_json(paths["authorization"], authorization, exclusive=True)
    auth_binding = _binding(paths["authorization"])

    codes = {
        "c3_r7_action01_opportunity_preflight_auditor": _binding(ROOT / "scripts" / "audit_t32_city_only_c3_r7_action01_opportunity_preflight.py"),
        "c3_r7_action01_opportunity_source_binding_auditor": _binding(ROOT / "scripts" / "audit_t32_city_only_c3_r7_action01_opportunity_source_binding.py"),
        "c3_r7_action01_opportunity_authorizer": _binding(Path(__file__)),
    }
    new_permission = copy.deepcopy(current)
    new_permission.update({
        "city_only_c3_r7_seed2026079701_g0t1_action00_default_forced_allowed_after_v2_preflight": False,
        "city_only_c3_r7_seed2026079701_g0t1_nondefault_forced_allowed": False,
        "city_only_c3_r7_seed2026079701_g0t1_action01_forced_allowed_after_preflight": True,
        "city_only_c3_r7_seed2026079701_g1t1_allowed": False,
        "city_only_c3_r7_second_seed_allowed": False, "c3_collection_allowed": False,
        "formal_training_allowed": False, "c4_allowed": False, "c5_allowed": False,
        "validation64_allowed": False, "blind128_allowed": False,
        "c3_reason": "A new separate authority permits exactly r7/seed2026079701/G0T1/action_01 runtime-opportunity forced replay once. Discovery, action_00, actions_02/03, G1T1, another seed, collection, training, C4/C5, validation and blind remain closed.",
    })
    registry["city_only_c3_r7_action01_opportunity_forced_v1"] = {
        "status": "preflight_passed_action01_runtime_opportunity_forced_authorized",
        "within_city_only": True, "map_disjoint": False, "authorization": auth_binding,
        "bindings": expected_inputs,
        "permissions": copy.deepcopy(authorization["permissions"]),
        "evidence_level": "within_city_single_runtime_opportunity_prelaunch_authorization",
        "claim_boundary": authorization["claim_boundary"],
    }
    registry["current_permission"] = new_permission
    authority = dict(registry.get("authority") or {})
    authority["active_document_authority"] = _binding(ACTIVE_AUTHORITY)
    authority["active_execution_authority"] = _binding(ACTIVE / "00_INDEX_AND_AUTHORITY.md")
    authority["city_only_c3_r7_action01_opportunity_authorization"] = auth_binding
    registry["authority"] = authority
    for field in ("frozen_code", "active_train_side_code"):
        values = dict(registry.get(field) or {})
        values.update(codes)
        registry[field] = values
    source_values = dict(registry.get("c3_source_binding") or {})
    current_code = dict(source_values.get("current_code") or {})
    current_code.update(codes)
    source_values["current_code"] = current_code
    source_values["city_only_forced_return_v2_action01"] = {
        "authorization": auth_binding, "replay_binding": expected_inputs["replay_binding"],
        "cpu_smoke": expected_inputs["cpu_smoke"], "source_binding": expected_inputs["source_binding"],
        "smoke_field_audit": expected_inputs["smoke_field_audit"], "long_preflight": expected_inputs["long_preflight"],
        "command_plan": expected_inputs["command_plan"], "gate_status": "authorized_exactly_one_action01_runtime_opportunity_forced_replay",
        "claim_boundary": authorization["claim_boundary"],
    }
    registry["c3_source_binding"] = source_values
    _atomic_json(REGISTRY, registry)

    status_sources = dict(status.get("sources") or {})
    status_sources.update({
        "active_document_authority": _binding(ACTIVE_AUTHORITY),
        "active_execution_authority": _binding(ACTIVE / "00_INDEX_AND_AUTHORITY.md"),
        "experiment_registry": _binding(REGISTRY),
        "city_only_c3_r7_action01_opportunity_authorization": auth_binding,
        "city_only_c3_r7_action01_opportunity_replay_binding": expected_inputs["replay_binding"],
        "city_only_c3_r7_action01_opportunity_cpu_smoke": expected_inputs["cpu_smoke"],
        "city_only_c3_r7_action01_opportunity_source_binding": expected_inputs["source_binding"],
        "city_only_c3_r7_action01_opportunity_smoke_field_audit": expected_inputs["smoke_field_audit"],
        "city_only_c3_r7_action01_opportunity_long_budget_preflight": expected_inputs["long_preflight"],
        "city_only_c3_r7_action01_opportunity_command_plan": expected_inputs["command_plan"],
        "city_only_c3_r7_action01_opportunity_default_baseline": expected_inputs["baseline_result"],
    })
    status["sources"] = status_sources
    status["current_permission"] = copy.deepcopy(new_permission)
    status_binding = dict(status.get("c3_source_binding") or {})
    status_binding["registry_sha256"] = _sha(REGISTRY)
    status_binding["current_code"] = current_code
    status_binding["city_only_forced_return_v2_action01"] = source_values["city_only_forced_return_v2_action01"]
    status["c3_source_binding"] = status_binding
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {
        "status": "city_only_r7_seed2026079701_g0t1_action01_runtime_opportunity_forced_authorized",
        "reason": "All CPU gates passed for exactly one action_01 replay. No C3 training, selector, RL, QD, G1, second seed, collection, validation or blind permission exists.",
    }
    stages["city_only_clean_episode_g0t1"] = {
        "status": "discovery_completed_action00_completed_action01_authorized",
        "reason": "Discovery and action_00 are immutable; only action_01 has a separate unconsumed one-invocation authorization.",
    }
    status["stage_status"] = stages
    status["one_sentence_status"] = "r7 City G0T1 action_01 runtime-opportunity forced replay is the only open Isaac action; all other downstream work remains closed."
    status["next_actions"] = ["Run only the separately authorized r7/G0T1/action_01 replay once, then complete its strict audit before considering any further authority."]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, """# T32 Current Status

## Active City C3 Gate

The r7 `RIVERMARK_CITY`/G0T1/seed `2026079701` discovery and its separately authorized `action_00` default replay are immutable completed within-City evidence. `action_00` is consumed. The completed default strict label has `confirmed@U120=4`, confirmed AURC `230.0`, route lineage, no hidden leakage and default-relative return `0.0`; it is a baseline label, not a selector comparison.

All CPU-only gates now pass for exactly one separate replay: `action_01`, the fixed `runtime_opportunity` candidate at the same CandidateSet/public state. It may run once from episode start at U120 with 80 steps/update, one Isaac process and zero retries. Its immutable command plan is distinct from its future execution plan and persisted stdout/stderr log.

## Boundaries

No discovery rerun, action_00 rerun, actions_02/03, G1T1, second seed, collection, C3 training, C4, C5, validation64 or blind128 is authorized. This remains City-only replay-from-episode-start evidence, not a cloned simulator-state oracle, C3 training, RL, QD, map-disjoint, cross-map or generalization claim.
""")
    print(json.dumps({"authorization": auth_binding, "registry": _binding(REGISTRY), "status": _binding(STATUS), "checks": checks}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
