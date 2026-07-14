"""Consume one completed City collection action_00 authorization without opening another action."""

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
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
STATUS_MD = PLAN / "CURRENT_STATUS.md"
AUTHORITY = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
ACTIVE_INDEX = PLAN / "ACTIVE_PLAN_SET_2026-07-12" / "00_INDEX_AND_AUTHORITY.md"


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


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    rendered = json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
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
    parser.add_argument("--authorization", required=True, type=Path)
    parser.add_argument("--strict-forced-audit", required=True, type=Path)
    parser.add_argument("--execution-plan", required=True, type=Path)
    parser.add_argument("--runtime-log", required=True, type=Path)
    parser.add_argument("--forced-result", required=True, type=Path)
    parser.add_argument("--closed-loop-label", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    paths = {name: getattr(args, name).resolve() for name in (
        "authorization", "strict_forced_audit", "execution_plan", "runtime_log", "forced_result", "closed_loop_label"
    )}
    if any(path.drive.upper() == "F:" or not path.is_relative_to(ROOT.resolve()) for path in (*paths.values(), args.output.resolve())):
        raise ValueError("all completion artifacts must be project-local and outside F drive")
    authorization = _read(paths["authorization"])
    strict = _require_gate(paths["strict_forced_audit"], "pass_city_only_c3_collection_action00_default_forced_return")
    execution = _read(paths["execution_plan"])
    result = _read(paths["forced_result"])
    label = _read(paths["closed_loop_label"])
    if (
        authorization.get("schema") != "md_qd_swarm_t32_city_only_c3_collection_first_block_action00_authorization_v1"
        or authorization.get("status") != "authorized_exactly_one_action00_default_forced_replay"
        or dict(authorization.get("permissions") or {}).get("action00_default_forced") is not True
        or dict(strict.get("authorization") or {}) != _binding(paths["authorization"])
        or dict(strict.get("execution_plan") or {}) != _binding(paths["execution_plan"])
        or dict(strict.get("runtime_stdout_stderr_log") or {}) != _binding(paths["runtime_log"])
        or dict(strict.get("forced_result") or {}) != _binding(paths["forced_result"])
        or dict(strict.get("strict_default_label") or {}) != _binding(paths["closed_loop_label"])
        or execution.get("isaac_started") is not True
        or result.get("status") != "pass_c3_forced_return"
        or label.get("closed_loop_label_training_eligible") is not True
    ):
        raise ValueError("action_00 execution chain is not a strict completed replay")
    completion = {
        "schema": "md_qd_swarm_t32_city_only_c3_collection_action00_completion_reconciliation_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": _binding(paths["authorization"]),
        "strict_forced_audit": _binding(paths["strict_forced_audit"]),
        "execution_bindings": {name: _binding(path) for name, path in paths.items() if name != "authorization" and name != "strict_forced_audit"},
        "checks": {
            "authorization_exact": True,
            "strict_forced_audit_passed": True,
            "execution_plan_bound": True,
            "runtime_log_persisted": True,
            "forced_result_passed": True,
            "strict_label_training_eligible": True,
        },
        "consumed_permissions": {
            "action00_default_forced": False,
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
        "realized_return": float(label.get("score")),
        "gate_status": "pass_city_only_c3_collection_action00_default_forced_completion_reconciled",
        "next_gate": "action01_cpu_preflight_only_no_automatic_launch",
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "The one City-only default action authorization is consumed. This is a strict default return label from replay-from-episode-start, not a selector comparison, C3 training, true RL, QD, map-disjoint, validation, blind, or generalization result.",
    }
    output = args.output.resolve()
    if output.exists():
        existing = _read(output)
        expected, observed = dict(completion), dict(existing)
        expected.pop("created_utc", None)
        observed.pop("created_utc", None)
        if expected != observed:
            raise ValueError("completion reconciliation already exists with different content")
        completion = existing
    else:
        _atomic_json(output, completion)

    registry, status = _read(REGISTRY), _read(STATUS)
    block = dict(registry.get("city_only_c3_collection_first_block_g0t1") or {})
    if (
        block.get("status") != "preflight_passed_action00_default_forced_authorized"
        or dict(block.get("action00_default_forced_authorization") or {}) != _binding(paths["authorization"])
        or dict(block.get("permissions") or {}).get("action00_default_forced") is not True
    ):
        raise ValueError("collection block is not in the one-action authorized state")
    completion_binding = _binding(output)
    block.update({
        "status": "action00_default_forced_completed_authorization_consumed",
        "action00_default_forced_completion": completion_binding,
        "action00_default_forced_execution": completion["execution_bindings"],
        "permissions": copy.deepcopy(completion["consumed_permissions"]),
        "claim_boundary": completion["claim_boundary"],
    })
    registry["city_only_c3_collection_first_block_g0t1"] = block
    permission = dict(registry.get("current_permission") or {})
    permission.update({
        "city_only_collection_first_block_g0t1_discovery_allowed_after_preflight": False,
        "city_only_collection_first_block_g0t1_action00_default_forced_allowed_after_preflight": False,
        "c3_collection_allowed": False,
        "formal_training_allowed": False,
        "validation64_allowed": False,
        "blind128_allowed": False,
        "c3_reason": "The one fresh City collection-block action_00 default replay completed with a strict label and its authorization is consumed. Only a separately built action_01 CPU preflight may proceed; no rollout is automatically authorized.",
    })
    registry["current_permission"] = permission
    authority = dict(registry.get("authority") or {})
    authority.update({
        "city_only_c3_collection_first_block_g0t1_action00_completion": completion_binding,
        "active_document_authority": _binding(AUTHORITY),
        "active_execution_authority": _binding(ACTIVE_INDEX),
    })
    registry["authority"] = authority
    _atomic_json(REGISTRY, registry)

    sources = dict(status.get("sources") or {})
    sources.update({
        "experiment_registry": _binding(REGISTRY),
        "city_only_c3_collection_first_block_g0t1_action00_completion": completion_binding,
        "city_only_c3_collection_first_block_g0t1_action00_execution_plan": completion["execution_bindings"]["execution_plan"],
        "city_only_c3_collection_first_block_g0t1_action00_runtime_log": completion["execution_bindings"]["runtime_log"],
        "city_only_c3_collection_first_block_g0t1_action00_result": completion["execution_bindings"]["forced_result"],
        "city_only_c3_collection_first_block_g0t1_action00_strict_audit": _binding(paths["strict_forced_audit"]),
        "city_only_c3_collection_first_block_g0t1_action00_closed_loop_label": completion["execution_bindings"]["closed_loop_label"],
        "active_document_authority": _binding(AUTHORITY),
        "active_execution_authority": _binding(ACTIVE_INDEX),
    })
    status["sources"] = sources
    status["current_permission"] = copy.deepcopy(permission)
    binding = dict(status.get("c3_source_binding") or {})
    binding["registry_sha256"] = _sha(REGISTRY)
    binding["city_only_collection_action00_forced_auditor"] = _binding(
        ROOT / "scripts" / "audit_t32_city_only_c3_collection_action00_forced_return.py"
    )
    binding["city_only_collection_action00_completion_reconciler"] = _binding(Path(__file__))
    status["c3_source_binding"] = binding
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {
        "status": "city_only_collection_first_block_g0t1_action00_default_forced_completed_action01_preflight_required",
        "reason": "The one default replay completed with a strict label and the authorization is consumed. Only CPU preflight construction for action_01 may proceed; no non-default action is automatically authorized.",
    }
    stages["city_only_collection_first_block_g0t1"] = {
        "status": "action00_default_forced_completed_authorization_consumed",
        "reason": "The discovery and action_00 default replay are immutable completed evidence. action_01 requires a separate source-bound preflight and authorization.",
    }
    status["stage_status"] = stages
    status["one_sentence_status"] = "City collection first-block G0T1 action_00 default forced replay is complete; only action_01 CPU preflight may proceed."
    status["next_actions"] = ["Build and audit a separate action_01 runtime-opportunity command plan; do not launch it without a new one-action authorization."]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(
        STATUS_MD,
        "# T32 Current Status\n\nThe fresh City collection first-block `RIVERMARK_CITY`/G0T1/seed `2026079702` discovery and its separately authorized `action_00` default forced replay are complete immutable within-City evidence. The default result has `confirmed@U120=9`, AURC `417.0`, strict route lineage, no hidden leakage, QD/F6 zero return weight and no safety failure. Its default-relative return is `0.0`, which is expected for a default scored against itself and is not a selector comparison. The action_00 authorization is consumed. Only CPU preflight for action_01 may proceed; no other rollout, collection expansion, training, C4/C5, validation or blind work is authorized.\n",
    )
    print(json.dumps({"completion": completion_binding, "registry": _binding(REGISTRY), "status": _binding(STATUS)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
