"""Close one completed City-only collection discovery without authorizing a replay."""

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


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"required artifact is missing: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _bound_row(value: dict[str, Any], key: str) -> dict[str, Any]:
    row = dict(value.get(key) or {})
    path = Path(str(row.get("path") or "")).resolve()
    if not row or row != _binding(path):
        raise ValueError(f"stale or missing binding: {key}")
    return row


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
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


def _atomic_text(path: Path, value: str) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--completion-audit", type=Path, required=True)
    args = parser.parse_args()
    completion_path = args.completion_audit.resolve()
    completion = _read(completion_path)
    if (
        completion.get("gate_status")
        != "pass_city_only_c3_first_fresh_discovery_completion_reconciled"
        or completion.get("isaac_started") is not False
        or completion.get("long_rollout_started") is not False
    ):
        raise ValueError("completed collection discovery audit is not passing")
    dispatch = _bound_row(completion, "dispatch")
    discovery_result = _bound_row(completion, "discovery_result")
    strict_audit = _bound_row(completion, "strict_discovery_audit")
    live_status = _bound_row(completion, "live_status")
    strict = _read(Path(strict_audit["path"]))
    if strict.get("gate_status") != "pass_city_only_c3_collection_discovery_strict_lineage_and_runtime_opportunity":
        raise ValueError("strict discovery audit is not passing")
    warnings = list(completion.get("warnings") or [])
    registry, status = _read(REGISTRY), _read(STATUS)
    block = dict(registry.get("city_only_c3_collection_first_block_g0t1") or {})
    authorization = dict(block.get("authorization") or {})
    if (
        block.get("status") != "preflight_passed_one_collection_first_block_discovery_authorized"
        or not authorization
        or dict(registry.get("current_permission") or {}).get(
            "city_only_collection_first_block_g0t1_discovery_allowed_after_preflight"
        ) is not True
        or dict(block.get("dispatch") or {}) != dispatch
    ):
        raise ValueError("collection first-block discovery is not in the expected one-time authorization state")
    result = _read(Path(discovery_result["path"]))
    if result.get("status") != "pass_c3_candidate_discovery":
        raise ValueError("collection first-block discovery did not pass")
    permissions = {
        "one_fresh_g0t1_discovery": False,
        "forced_actions": False,
        "g1t1": False,
        "second_seed": False,
        "collection_rollout": False,
        "c3_training": False,
        "c4": False,
        "c5": False,
        "validation64": False,
        "blind128": False,
    }
    block.update({
        "status": "discovery_completed_strict_forced_preflight_required",
        "completion_audit": _binding(completion_path),
        "discovery_result": discovery_result,
        "strict_discovery_audit": strict_audit,
        "live_status": live_status,
        "permissions": permissions,
        "observability": {
            "stdout_stderr_persisted": not bool(warnings),
            "classification": (
                "historical_discovery_stdout_stderr_not_persisted_nonfatal_strict_gate_passed"
                if warnings else "runtime_stdout_stderr_persisted"
            ),
            "warnings": warnings,
            "future_collection_requirement": "All subsequent discovery and forced replays must persist runner stdout/stderr before launch.",
        },
        "claim_boundary": "One City-only discovery completed with strict runtime opportunity and lineage. No forced replay, G1T1, seed expansion, collection, training, RL, QD, validation, blind, or generalization result is authorized.",
    })
    registry["city_only_c3_collection_first_block_g0t1"] = block
    permission = dict(registry.get("current_permission") or {})
    permission.update({
        "city_only_collection_first_block_g0t1_discovery_allowed_after_preflight": False,
        "c3_collection_allowed": False,
        "formal_training_allowed": False,
        "validation64_allowed": False,
        "blind128_allowed": False,
        "c3_reason": "The one fresh City collection-first-block G0T1 discovery completed with strict runtime opportunity and lineage. Default forced replay requires a separate immutable command plan, source binding, smoke-field audit and long-budget authorization; all other rollouts and downstream stages remain closed.",
    })
    registry["current_permission"] = permission
    authority = dict(registry.get("authority") or {})
    authority.update({
        "city_only_c3_collection_first_block_g0t1_completion_audit": _binding(completion_path),
        "active_document_authority": _binding(AUTHORITY),
        "active_execution_authority": _binding(ACTIVE_INDEX),
    })
    registry["authority"] = authority
    _atomic_json(REGISTRY, registry)

    sources = dict(status.get("sources") or {})
    sources.update({
        "experiment_registry": _binding(REGISTRY),
        "city_only_c3_collection_first_block_g0t1_completion_audit": _binding(completion_path),
        "city_only_c3_collection_first_block_g0t1_discovery_result": discovery_result,
        "city_only_c3_collection_first_block_g0t1_strict_audit": strict_audit,
        "city_only_c3_collection_first_block_g0t1_live_status": live_status,
        "active_document_authority": _binding(AUTHORITY),
        "active_execution_authority": _binding(ACTIVE_INDEX),
    })
    status["sources"] = sources
    status.setdefault("c3_source_binding", {})["registry_sha256"] = _sha(REGISTRY)
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {
        "status": "city_only_collection_first_block_g0t1_discovery_completed_forced_preflight_required",
        "reason": "The one authorized City G0T1 discovery completed with strict runtime opportunity and route lineage. Forced replay remains closed until an independent default-action preflight and authorization pass.",
    }
    stages["city_only_collection_first_block_g0t1"] = {
        "status": "discovery_completed_strict_forced_preflight_required",
        "reason": "Discovery authorization is consumed. The recorded stdout/stderr observability warning is retained; no replay can start until the separate forced-return gate is complete.",
    }
    status["stage_status"] = stages
    status["current_permission"] = permission
    status["one_sentence_status"] = "City collection first-block G0T1 discovery is complete; only default forced-return CPU preflight may proceed."
    status["next_actions"] = ["Build and audit an immutable default forced-return command plan for this completed discovery; do not rerun discovery or start a non-default action."]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(
        STATUS_MD,
        "# T32 Current Status\n\nCity collection first-block G0T1 discovery is complete with strict runtime opportunity and route lineage. Its stdout/stderr observability warning is retained. Only default forced-return CPU preflight may proceed; all other replay, seed expansion, collection, training, C4/C5, validation and blind work remains closed.\n",
    )
    print(json.dumps({"completion_audit": _binding(completion_path), "registry": _binding(REGISTRY), "status": _binding(STATUS), "warnings": warnings}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
