"""Publish one immutable default forced-return authorization for City collection block 9702."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
STATUS_MD = PLAN / "CURRENT_STATUS.md"
AUTHORITY = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
ACTIVE_INDEX = PLAN / "ACTIVE_PLAN_SET_2026-07-12" / "00_INDEX_AND_AUTHORITY.md"
AUTHORIZATION = PLAN / "T32_CITY_ONLY_C3_COLLECTION_FIRST_BLOCK_G0T1_ACTION00_DEFAULT_FORCED_AUTHORIZATION_V1_2026-07-14.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"required artifact is missing: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _atomic_json(path: Path, payload: dict[str, Any], *, must_not_exist: bool = False) -> None:
    if must_not_exist and path.exists():
        raise ValueError(f"refusing to overwrite immutable authorization: {path}")
    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    if must_not_exist:
        try:
            with path.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(rendered)
                handle.flush()
                os.fsync(handle.fileno())
            return
        except FileExistsError as exc:
            raise ValueError(f"refusing to overwrite immutable authorization: {path}") from exc
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_text(path: Path, text: str) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _require_gate(path: Path, gate: str) -> dict[str, Any]:
    payload = _read(path)
    if payload.get("gate_status") != gate:
        raise ValueError(f"required gate is not passing: {path}")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", type=Path, required=True)
    parser.add_argument("--discovery-result", type=Path, required=True)
    parser.add_argument("--discovery-strict-audit", type=Path, required=True)
    parser.add_argument("--completion-audit", type=Path, required=True)
    parser.add_argument("--replay-binding", type=Path, required=True)
    parser.add_argument("--cpu-smoke", type=Path, required=True)
    parser.add_argument("--source-binding", type=Path, required=True)
    parser.add_argument("--smoke-field-audit", type=Path, required=True)
    parser.add_argument("--long-budget-preflight", type=Path, required=True)
    parser.add_argument("--command-plan", type=Path, required=True)
    parser.add_argument(
        "--refresh-existing-authorization",
        action="store_true",
        help="refresh dynamic registry/status bindings after verifying the immutable authorization",
    )
    args = parser.parse_args()
    paths = {name: getattr(args, name).resolve() for name in (
        "dispatch", "discovery_result", "discovery_strict_audit", "completion_audit", "replay_binding",
        "cpu_smoke", "source_binding", "smoke_field_audit", "long_budget_preflight", "command_plan",
    )}
    dispatch = _read(paths["dispatch"])
    discovery = _read(paths["discovery_result"])
    strict = _require_gate(paths["discovery_strict_audit"], "pass_city_only_c3_collection_discovery_strict_lineage_and_runtime_opportunity")
    completion = _require_gate(paths["completion_audit"], "pass_city_only_c3_first_fresh_discovery_completion_reconciled")
    replay = _require_gate(paths["replay_binding"], "pass_city_only_c3_forced_replay_binding")
    _require_gate(paths["cpu_smoke"], "pass_city_only_c3_forced_return_v2_cpu_smoke")
    _require_gate(paths["source_binding"], "pass_city_only_c3_forced_return_v2_current_source_binding")
    _require_gate(paths["smoke_field_audit"], "pass_city_only_c3_collection_action00_forced_smoke_field_audit")
    long = _require_gate(paths["long_budget_preflight"], "pass_city_only_c3_collection_action00_forced_long_budget_preflight")
    command_plan = _read(paths["command_plan"])
    job_id = "city_only_c3_seed2026079702_g0t1"
    jobs = [dict(row) for row in dispatch.get("jobs") or [] if row.get("job_id") == job_id]
    selected = [dict(row) for row in discovery.get("selected_actions") or []]
    action = dict(dict(selected[0]).get("action") or {}) if selected else {}
    action_dir = paths["command_plan"].parent
    execution_artifacts = [
        action_dir / "c3_forced_return_execution_plan.json",
        action_dir / "c3_forced_return_runtime_stdout_stderr.log",
        action_dir / "c3_forced_return_launch_record.json",
        action_dir / "c3_forced_return_result.json",
        action_dir / "c3_closed_loop_label.json",
    ]
    if (
        len(jobs) != 1
        or discovery.get("status") != "pass_c3_candidate_discovery"
        or str(dict(discovery.get("dispatch_manifest") or {}).get("sha256") or "") != _sha(paths["dispatch"])
        or dict(strict.get("discovery_result") or {}) != _binding(paths["discovery_result"])
        or dict(completion.get("discovery_result") or {}) != _binding(paths["discovery_result"])
        or replay.get("job_id") != job_id
        or dict(replay.get("historical_dispatch") or {}) != _binding(paths["dispatch"])
        or dict(replay.get("discovery_result") or {}) != _binding(paths["discovery_result"])
        or len(selected) != 4
        or selected[0].get("role") != "heuristic_default"
        or command_plan.get("schema") != "md_qd_swarm_t32_c3_forced_return_plan_v2"
        or command_plan.get("plan_role") != "command_only_preflight"
        or command_plan.get("action_index") != 0
        or command_plan.get("action_id") != action.get("action_id")
        or action_dir.name != "action_00"
        or any(path.exists() for path in execution_artifacts)
        or long.get("isaac_started") is not False
        or long.get("long_rollout_started") is not False
    ):
        raise ValueError("default action preflight does not bind exactly one clean collection-block action_00")

    registry, status = _read(REGISTRY), _read(STATUS)
    block = dict(registry.get("city_only_c3_collection_first_block_g0t1") or {})
    initial_state = (
        block.get("status") == "discovery_completed_strict_forced_preflight_required"
        and dict(block.get("permissions") or {}).get("forced_actions") is False
    )
    refresh_state = (
        args.refresh_existing_authorization
        and block.get("status") == "preflight_passed_action00_default_forced_authorized"
        and dict(block.get("permissions") or {}).get("action00_default_forced") is True
    )
    if (
        not (initial_state or refresh_state)
        or dict(registry.get("current_permission") or {}).get("c3_collection_allowed") is not False
        or dict(registry.get("current_permission") or {}).get("formal_training_allowed") is not False
    ):
        raise ValueError("collection block is not in its completed-discovery preflight-only state")

    evidence = {name: _binding(path) for name, path in paths.items()}
    proposed_authorization = {
        "schema": "md_qd_swarm_t32_city_only_c3_collection_first_block_action00_authorization_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "authorization_id": "city_only_c3_seed2026079702_g0t1_action00_default_forced_v1",
        "decision": "authorize_exactly_one_completed_collection_block_default_forced_replay",
        "status": "authorized_exactly_one_action00_default_forced_replay",
        "evidence_inputs": evidence,
        "effective_execution": {
            "layout_id": "RIVERMARK_CITY",
            "base_seed": 2026079702,
            "scenario_cell_id": "G0T1",
            "action_index": 0,
            "action_id": action.get("action_id"),
            "action_role": "heuristic_default",
            "forced_action_count": 1,
            "policy_updates": 120,
            "steps_per_update": 80,
            "parallelism": 1,
            "maximum_retries": 0,
            "output_dir": str(action_dir),
            "replay_mode": "replay_from_episode_start",
            "snapshot_clone": False,
        },
        "permissions": {
            "action00_default_forced": True,
            "action01": False,
            "action02": False,
            "action03": False,
            "discovery": False,
            "g1t1": False,
            "second_seed": False,
            "collection_rollout": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
            "validation64": False,
            "blind128": False,
        },
        "stop_rule": "Exactly one invocation. Any execution, route, return-label, safety, physics, source-binding, or output-isolation failure consumes this authorization; no retry or next action is authorized.",
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "This authorizes only one City-only replay-from-episode-start heuristic default action. It is not discovery, collection, C3 training, true RL, QD, map-disjoint, validation, blind, or generalization authorization.",
    }
    if AUTHORIZATION.exists():
        if not args.refresh_existing_authorization:
            raise ValueError(f"authorization already exists and is immutable: {AUTHORIZATION}")
        authorization = _read(AUTHORIZATION)
        for key in ("schema", "authorization_id", "evidence_inputs", "effective_execution", "permissions"):
            if authorization.get(key) != proposed_authorization.get(key):
                raise ValueError("existing authorization differs from the validated immutable authorization")
    else:
        authorization = proposed_authorization
        _atomic_json(AUTHORIZATION, authorization, must_not_exist=True)
    authorization_binding = _binding(AUTHORIZATION)
    block.update({
        "status": "preflight_passed_action00_default_forced_authorized",
        "action00_default_forced_authorization": authorization_binding,
        "action00_default_forced": evidence,
        "permissions": dict(authorization["permissions"]),
        "claim_boundary": authorization["claim_boundary"],
    })
    registry["city_only_c3_collection_first_block_g0t1"] = block
    permission = dict(registry.get("current_permission") or {})
    permission.update({
        "city_only_collection_first_block_g0t1_discovery_allowed_after_preflight": False,
        "city_only_collection_first_block_g0t1_action00_default_forced_allowed_after_preflight": True,
        "c3_collection_allowed": False,
        "formal_training_allowed": False,
        "validation64_allowed": False,
        "blind128_allowed": False,
        "c3_reason": "The first fresh City collection-block discovery completed. One source-bound action_00 default forced replay is authorized; all other actions, discovery, collection expansion and training remain closed.",
    })
    registry["current_permission"] = permission
    current_builder = _binding(ROOT / "scripts" / "build_t32_city_only_c3_forced_replay_binding.py")
    for key in ("frozen_code", "active_train_side_code"):
        code = dict(registry.get(key) or {})
        code["c3_city_forced_replay_binding_builder"] = current_builder
        registry[key] = code
    registry_source_binding = dict(registry.get("c3_source_binding") or {})
    registry_current_code = dict(registry_source_binding.get("current_code") or {})
    registry_current_code["c3_city_forced_replay_binding_builder"] = current_builder
    registry_source_binding["current_code"] = registry_current_code
    registry["c3_source_binding"] = registry_source_binding
    authority = dict(registry.get("authority") or {})
    authority.update({
        "city_only_c3_collection_first_block_g0t1_action00_authorization": authorization_binding,
        "active_document_authority": _binding(AUTHORITY),
        "active_execution_authority": _binding(ACTIVE_INDEX),
    })
    registry["authority"] = authority
    _atomic_json(REGISTRY, registry)

    sources = dict(status.get("sources") or {})
    sources.update({
        "experiment_registry": _binding(REGISTRY),
        "city_only_c3_collection_first_block_g0t1_action00_authorization": authorization_binding,
        "city_only_c3_collection_first_block_g0t1_action00_command_plan": evidence["command_plan"],
        "city_only_c3_collection_first_block_g0t1_action00_smoke_field_audit": evidence["smoke_field_audit"],
        "city_only_c3_collection_first_block_g0t1_action00_long_budget_preflight": evidence["long_budget_preflight"],
        "city_only_c3_collection_first_block_g0t1_action00_source_binding": evidence["source_binding"],
        "active_document_authority": _binding(AUTHORITY),
        "active_execution_authority": _binding(ACTIVE_INDEX),
    })
    status["sources"] = sources
    binding = dict(status.get("c3_source_binding") or {})
    binding["registry_sha256"] = _sha(REGISTRY)
    status_current_code = dict(binding.get("current_code") or {})
    status_current_code["c3_city_forced_replay_binding_builder"] = current_builder
    binding["current_code"] = status_current_code
    binding["city_only_collection_action00_forced_preflight_auditor"] = _binding(
        ROOT / "scripts" / "audit_t32_city_only_c3_collection_action00_forced_preflight.py"
    )
    binding["city_only_collection_action00_forced_authority_reconciler"] = _binding(Path(__file__))
    status["c3_source_binding"] = binding
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {
        "status": "city_only_collection_first_block_g0t1_action00_default_forced_authorized",
        "reason": "Exactly one fresh City G0T1 action_00 default forced replay is authorized at U120 with one process and zero retries. No other action, seed, collection expansion or training is authorized.",
    }
    stages["city_only_collection_first_block_g0t1"] = {
        "status": "preflight_passed_action00_default_forced_authorized",
        "reason": "The discovery remains immutable. The authorization binds only action_00 to its same CandidateSet/public-state identity under replay-from-episode-start semantics.",
    }
    status["stage_status"] = stages
    status["current_permission"] = permission
    status["one_sentence_status"] = "City collection first-block G0T1 discovery is complete; exactly one action_00 default forced replay is authorized."
    status["next_actions"] = ["Run exactly one seed2026079702/G0T1/action_00 forced replay, then audit its strict return label before any other action."]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(
        STATUS_MD,
        "# T32 Current Status\n\nThe fresh City collection first-block `RIVERMARK_CITY`/G0T1/seed `2026079702` discovery is complete. Exactly one `action_00` heuristic-default replay-from-episode-start forced return is authorized at U120, 80 steps/update, one Isaac process and zero retries. No other action, G1T1, new seed, collection expansion, training, C4/C5, validation or blind run is authorized.\n",
    )
    print(json.dumps({"authorization": authorization_binding, "registry": _binding(REGISTRY), "status": _binding(STATUS)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
