#!/usr/bin/env python3
"""Consume the one action_01 authority only after its strict result is complete."""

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
AUTH_SCHEMA = "md_qd_swarm_t32_city_only_c3_r7_action01_opportunity_forced_authorization_v1"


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


def _matches(row: dict[str, Any], path: Path) -> bool:
    return Path(str(row.get("path") or "")).resolve() == path.resolve() and str(
        row.get("sha256") or ""
    ) == _sha(path)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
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
        "authorization", "execution_plan", "runtime_log", "forced_result", "label", "strict_audit", "output",
    ):
        parser.add_argument("--" + name.replace("_", "-"), required=True, type=Path)
    args = parser.parse_args()
    paths = {name: getattr(args, name).resolve() for name in vars(args)}
    if any(path.drive.upper() == "F:" or not path.is_relative_to(ROOT.resolve()) for path in paths.values()):
        raise ValueError("all completion paths must be project-local and outside F:")
    authorization = _read(paths["authorization"])
    execution = _read(paths["execution_plan"])
    result = _read(paths["forced_result"])
    label = _read(paths["label"])
    strict = _read(paths["strict_audit"])
    prelaunch = dict(authorization.get("evidence_inputs") or {})
    command_path = Path(str(dict(prelaunch.get("command_plan") or {}).get("path") or "")).resolve()
    command = _read(command_path) if command_path.is_file() else {}
    checks = {
        "immutable_one_action_authorization": (
            authorization.get("schema") == AUTH_SCHEMA
            and authorization.get("status") == "authorized_exactly_one_action01_runtime_opportunity_forced_replay"
            and dict(authorization.get("permissions") or {}).get("r7_seed2026079701_g0t1_action01_runtime_opportunity_forced_replay") is True
        ),
        "prelaunch_bindings_intact": all(
            isinstance(row, dict) and _matches(row, Path(str(row.get("path") or "")).resolve())
            for row in prelaunch.values()
        ),
        "execution_chain_strictly_bound": (
            command.get("command_only") is True and command.get("plan_role") == "command_only_preflight"
            and execution.get("command_only") is False and execution.get("plan_role") == "execution_launch"
            and execution.get("isaac_started") is True and _matches(dict(execution.get("command_plan") or {}), command_path)
            and _matches(dict(result.get("execution_plan") or {}), paths["execution_plan"])
            and _matches(dict(result.get("runtime_stdout_stderr_log") or {}), paths["runtime_log"])
            and result.get("status") == "pass_c3_forced_return" and int(result.get("execution_returncode", -1)) == 0
        ),
        "strict_label_and_log_audit_pass": (
            label.get("closed_loop_label_training_eligible") is True and label.get("route_executed") is True
            and label.get("hidden_leakage") is False
            and float(dict(label.get("return_weights") or {}).get("qd_score", -1)) == 0.0
            and float(dict(label.get("return_weights") or {}).get("duplicate_coverage", -1)) == 0.0
            and strict.get("gate_status") == "pass_city_only_c3_r7_action01_opportunity_forced_return"
            and strict.get("failure_classification") == "valid_runtime_opportunity_comparison"
            and _matches(dict(strict.get("forced_result") or {}), paths["forced_result"])
            and _matches(dict(strict.get("strict_closed_loop_label") or {}), paths["label"])
            and _matches(dict(strict.get("runtime_stdout_stderr_log") or {}), paths["runtime_log"])
        ),
    }
    if not all(checks.values()):
        raise ValueError(f"action_01 completion reconciliation failed: {[name for name, ok in checks.items() if not ok]}")
    execution_bindings = {name: _binding(paths[name]) for name in ("execution_plan", "runtime_log", "forced_result", "label", "strict_audit")}
    completion = {
        "schema": "md_qd_swarm_t32_city_only_c3_r7_action01_opportunity_completion_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": _binding(paths["authorization"]),
        "prelaunch_bindings": prelaunch,
        "execution_bindings": execution_bindings,
        "checks": checks,
        "execution_summary": {
            "layout_id": result.get("layout_id"), "base_seed": result.get("base_seed"),
            "scenario_cell_id": result.get("scenario_cell_id"), "action_index": result.get("action_index"),
            "action_role": result.get("action_role"), "candidate_action_id": result.get("candidate_action_id"),
            "candidate_set_hash": result.get("candidate_set_hash"), "public_state_hash": result.get("public_state_hash"),
            "route_hash": result.get("route_hash"), "executed_route_hash": result.get("executed_route_hash"),
            "route_executed": dict(result.get("rollout_metrics") or {}).get("route_executed"),
            "confirmed_u120": dict(result.get("rollout_metrics") or {}).get("confirmed@U120"),
            "aurc_confirmed": dict(result.get("rollout_metrics") or {}).get("AURC-confirmed"),
            "realized_return_delta_vs_default": label.get("score"), "hidden_leakage": result.get("hidden_leakage"),
            "replay_mode": result.get("replay_mode"), "snapshot_clone": result.get("snapshot_clone"),
        },
        "consumed_permissions": {
            "r7_seed2026079701_g0t1_action01_runtime_opportunity_forced_replay": False,
            "discovery": False, "action00": False, "action02": False, "action03": False, "g1t1": False,
            "second_seed": False, "collection": False, "c3_training": False, "c4": False, "c5": False,
            "validation64": False, "blind128": False,
        },
        "gate_status": "pass_city_only_c3_r7_action01_opportunity_completion_reconciled",
        "next_gate": "no_automatic_next_action_authorization",
        "claim_boundary": "The one action_01 authority is consumed. This is a valid City-only strict default-versus-runtime-opportunity return comparison from replay-from-episode-start, not C3 training, RL, QD, map-disjoint, validation, blind, or generalization evidence.",
    }
    if paths["output"].exists():
        raise ValueError(f"refusing to overwrite completion artifact: {paths['output']}")
    _atomic_json(paths["output"], completion)

    registry = _read(REGISTRY)
    status = _read(STATUS)
    codes = {
        "c3_r7_action01_opportunity_strict_auditor": _binding(ROOT / "scripts" / "audit_t32_city_only_c3_r7_action01_opportunity_forced_return.py"),
        "c3_r7_action01_opportunity_completion_reconciler": _binding(Path(__file__)),
    }
    entry = dict(registry.get("city_only_c3_r7_action01_opportunity_forced_v1") or {})
    entry.update({
        "status": "completed_action01_runtime_opportunity_forced_authorization_consumed",
        "completion": _binding(paths["output"]), "execution_bindings": execution_bindings,
        "permissions": copy.deepcopy(completion["consumed_permissions"]),
        "evidence_level": "within_city_single_runtime_opportunity_strict_closed_loop_comparison",
        "claim_boundary": completion["claim_boundary"],
    })
    registry["city_only_c3_r7_action01_opportunity_forced_v1"] = entry
    permission = dict(registry.get("current_permission") or {})
    permission.update({
        "city_only_c3_r7_seed2026079701_g0t1_action01_forced_allowed_after_preflight": False,
        "city_only_c3_r7_seed2026079701_g0t1_nondefault_forced_allowed": False,
        "city_only_c3_r7_seed2026079701_g1t1_allowed": False, "city_only_c3_r7_second_seed_allowed": False,
        "c3_collection_allowed": False, "formal_training_allowed": False, "c4_allowed": False,
        "c5_allowed": False, "validation64_allowed": False, "blind128_allowed": False,
        "c3_reason": "r7/seed2026079701/G0T1 action_01 completed with a valid strict +8.2 default-relative runtime-opportunity label. Its one-action authority is consumed; all later actions and downstream phases remain closed pending separate authority.",
    })
    registry["current_permission"] = permission
    authority = dict(registry.get("authority") or {})
    authority["active_document_authority"] = _binding(ACTIVE_AUTHORITY)
    authority["active_execution_authority"] = _binding(ACTIVE / "00_INDEX_AND_AUTHORITY.md")
    authority["city_only_c3_r7_action01_opportunity_completion"] = _binding(paths["output"])
    registry["authority"] = authority
    for field in ("frozen_code", "active_train_side_code"):
        values = dict(registry.get(field) or {})
        values.update(codes)
        registry[field] = values
    binding = dict(registry.get("c3_source_binding") or {})
    current_code = dict(binding.get("current_code") or {})
    current_code.update(codes)
    binding["current_code"] = current_code
    binding["city_only_forced_return_v2_action01_completion"] = {
        "completion": _binding(paths["output"]), **execution_bindings,
        "gate_status": completion["gate_status"], "claim_boundary": completion["claim_boundary"],
    }
    registry["c3_source_binding"] = binding
    _atomic_json(REGISTRY, registry)

    sources = dict(status.get("sources") or {})
    sources.update({
        "active_document_authority": _binding(ACTIVE_AUTHORITY),
        "active_execution_authority": _binding(ACTIVE / "00_INDEX_AND_AUTHORITY.md"),
        "experiment_registry": _binding(REGISTRY),
        "city_only_c3_r7_action01_opportunity_completion": _binding(paths["output"]),
        "city_only_c3_r7_action01_opportunity_execution_plan": execution_bindings["execution_plan"],
        "city_only_c3_r7_action01_opportunity_runtime_log": execution_bindings["runtime_log"],
        "city_only_c3_r7_action01_opportunity_forced_result": execution_bindings["forced_result"],
        "city_only_c3_r7_action01_opportunity_strict_audit": execution_bindings["strict_audit"],
        "city_only_c3_r7_action01_opportunity_closed_loop_label": execution_bindings["label"],
    })
    status["sources"] = sources
    status["current_permission"] = copy.deepcopy(permission)
    status_binding = dict(status.get("c3_source_binding") or {})
    status_binding["registry_sha256"] = _sha(REGISTRY)
    status_binding["current_code"] = current_code
    status_binding["city_only_forced_return_v2_action01_completion"] = binding["city_only_forced_return_v2_action01_completion"]
    status["c3_source_binding"] = status_binding
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {
        "status": "city_only_r7_seed2026079701_g0t1_action01_runtime_opportunity_forced_completed",
        "reason": "One strict City-only action_01 versus action_00 comparison passed with +8.2 realized return. The authority is consumed; no C3 training, later action, RL or QD permission follows automatically.",
    }
    stages["city_only_clean_episode_g0t1"] = {
        "status": "discovery_completed_action00_completed_action01_completed",
        "reason": "r7 discovery, action_00 and the separately authorized action_01 are immutable completed evidence; all rollout authority is closed.",
    }
    status["stage_status"] = stages
    status["one_sentence_status"] = "r7 City G0T1 action_01 produced a valid strict +8.2 runtime-opportunity return delta versus default; its one-action authority is consumed."
    status["next_actions"] = ["Preserve action_01 evidence and do not start actions_02/03, G1T1, a second seed, collection or training without separate authority."]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, """# T32 Current Status

## Active City C3 Gate

The r7 `RIVERMARK_CITY`/G0T1/seed `2026079701` discovery, action_00 default replay and separately authorized action_01 runtime-opportunity replay are immutable within-City evidence. The action_01 execution completed normally at U120 in one Isaac process with zero retries, 5 confirmed targets, confirmed AURC `290.0`, route/executed-route lineage, no hidden leakage and no safety failure. Its strict default-relative realized-return label is `+8.2` (`+1` confirmed target and `+60.0` confirmed AURC versus action_00).

This is a valid single runtime-opportunity comparison under the same CandidateSet/public-state binding. It is not selector training, true RL, QD, map-disjoint, cross-map, validation, blind or generalization evidence. The action_01 authority is consumed.

## Boundaries

No discovery rerun, actions_02/03, G1T1, second seed, collection, C3 training, C4, C5, validation64 or blind128 is authorized. Replay remains from episode start, not a cloned simulator-state or formal matched-state oracle.
""")
    print(json.dumps({"completion": _binding(paths["output"]), "registry": _binding(REGISTRY), "status": _binding(STATUS), "checks": checks}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
