"""Atomically close a completed City discovery authorization without opening rollout."""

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
CURRENT_CODE = {
    "c3_candidate_discovery_runner": ROOT / "scripts" / "run_t32_c3_candidate_discovery.py",
    "c3_forced_return_runner": ROOT / "scripts" / "run_t32_c3_forced_return_label.py",
    "c3_collection_dispatch_builder": ROOT / "scripts" / "build_t32_c3_collection_dispatch_manifest.py",
    "c3_bounded_paired_pilot_auditor": ROOT / "scripts" / "audit_t32_c3_bounded_paired_pilot.py",
    "c3_bounded_paired_pilot_audit_contract_smoke": ROOT / "scripts" / "smoke_t32_c3_bounded_paired_pilot_audit.py",
    "c3_collection_executor_smoke": ROOT / "scripts" / "smoke_t32_c3_collection_executor.py",
    "c3_city_forced_replay_binding_builder": ROOT / "scripts" / "build_t32_city_only_c3_forced_replay_binding.py",
    "c3_city_forced_return_v2_cpu_smoke": ROOT / "scripts" / "smoke_t32_city_only_c3_forced_return_v2.py",
}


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


def _atomic_text(path: Path, content: str) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--completion-audit", type=Path, required=True)
    parser.add_argument("--forced-v2-source-binding", type=Path, required=True)
    parser.add_argument("--replay-binding", type=Path, required=True)
    parser.add_argument("--forced-v2-cpu-smoke", type=Path, required=True)
    args = parser.parse_args()
    completion_path = args.completion_audit.resolve()
    source_path = args.forced_v2_source_binding.resolve()
    replay_path = args.replay_binding.resolve()
    smoke_path = args.forced_v2_cpu_smoke.resolve()
    completion, source, replay, smoke = (
        _read(completion_path), _read(source_path), _read(replay_path), _read(smoke_path)
    )
    if (
        completion.get("gate_status") != "pass_city_only_c3_first_fresh_discovery_completion_reconciled"
        or source.get("gate_status") != "pass_city_only_c3_forced_return_v2_current_source_binding"
        or replay.get("gate_status") != "pass_city_only_c3_forced_replay_binding"
        or smoke.get("gate_status") != "pass_city_only_c3_forced_return_v2_cpu_smoke"
        or any(payload.get("isaac_started") is not False for payload in (completion, source, replay, smoke))
    ):
        raise ValueError("completion or v2 source-binding prerequisite is stale, failed, or over-permissive")
    registry, status = _read(REGISTRY), _read(STATUS)
    fresh = dict(registry.get("city_only_c3_first_fresh_discovery") or {})
    if fresh.get("status") != "preflight_passed_one_fresh_discovery_authorized":
        raise ValueError("first fresh City discovery is not in the expected one-time authorization state")
    if dict(registry.get("current_permission") or {}).get("city_only_first_fresh_g0t1_discovery_allowed_after_preflight") is not True:
        raise ValueError("first fresh City discovery permission is already closed or inconsistent")

    current_code = {name: _binding(path) for name, path in CURRENT_CODE.items()}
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
    fresh.update({
        "status": "discovery_completed_runtime_opportunity_passed_forced_v2_preflight_pending",
        "completion_audit": _binding(completion_path),
        "forced_return_v2_source_binding": _binding(source_path),
        "forced_return_v2_replay_binding": _binding(replay_path),
        "forced_return_v2_cpu_smoke": _binding(smoke_path),
        "permissions": permissions,
        "claim_boundary": "One fresh City discovery completed with strict lineage and runtime opportunity. The current forced-return v2 preflight is CPU-only; no forced replay, C3 collection/training, RL, QD, validation, blind, or generalization result is authorized or claimed.",
    })
    registry["city_only_c3_first_fresh_discovery"] = fresh
    registry["city_only_c3_forced_return_v2"] = {
        "status": "current_source_bound_default_forced_preflight_complete_execution_not_authorized",
        "within_city_only": True,
        "map_disjoint": False,
        "replay_binding": _binding(replay_path),
        "cpu_smoke": _binding(smoke_path),
        "source_binding_audit": _binding(source_path),
        "permissions": {"default_forced_execution": False, "nondefault_forced_execution": False, "g1t1": False, "collection": False, "training": False, "c4": False, "c5": False, "validation64": False, "blind128": False},
        "claim_boundary": "Immutable command-only default forced-return preflight and source binding only. The action has not been executed.",
    }
    for section_name in ("frozen_code", "active_train_side_code"):
        section = dict(registry.get(section_name) or {})
        section.update(current_code)
        registry[section_name] = section
    c3_binding = dict(registry.get("c3_source_binding") or {})
    c3_current = dict(c3_binding.get("current_code") or {})
    c3_current.update(current_code)
    c3_binding["current_code"] = c3_current
    c3_binding["city_only_forced_return_v2"] = {
        "replay_binding": _binding(replay_path),
        "cpu_smoke": _binding(smoke_path),
        "source_binding_audit": _binding(source_path),
        "gate_status": "pass_city_only_c3_forced_return_v2_current_source_binding",
        "claim_boundary": "Current code binding only; it does not retroactively change r7 discovery or claim a forced rollout.",
    }
    registry["c3_source_binding"] = c3_binding
    permission = dict(registry.get("current_permission") or {})
    permission.update({
        "city_only_first_fresh_g0t1_discovery_allowed_after_preflight": False,
        "c3_collection_allowed": False,
        "formal_training_allowed": False,
        "validation64_allowed": False,
        "blind128_allowed": False,
        "c3_reason": "The sole fresh City G0T1 discovery completed and passed strict runtime/lineage audit. Forced-return v2 is source-bound and preflighted only; default execution, non-default actions, G1T1, more seeds, collection, training, C4/C5, validation and blind remain closed pending a separate long-budget execution authorization.",
    })
    registry["current_permission"] = permission
    authority = dict(registry.get("authority") or {})
    authority.update({
        "active_document_authority": _binding(AUTHORITY),
        "active_execution_authority": _binding(ACTIVE_INDEX),
        "city_only_c3_first_fresh_discovery_completion_audit": _binding(completion_path),
        "city_only_c3_forced_return_v2_source_binding": _binding(source_path),
    })
    registry["authority"] = authority
    _atomic_json(REGISTRY, registry)

    sources = dict(status.get("sources") or {})
    sources.update({
        "experiment_registry": _binding(REGISTRY),
        "active_document_authority": _binding(AUTHORITY),
        "active_execution_authority": _binding(ACTIVE_INDEX),
        "city_only_c3_first_fresh_discovery_completion_audit": _binding(completion_path),
        "city_only_c3_first_fresh_discovery_result": dict(completion.get("discovery_result") or {}),
        "city_only_c3_first_fresh_discovery_strict_audit": dict(completion.get("strict_discovery_audit") or {}),
        "city_only_c3_forced_return_v2_source_binding": _binding(source_path),
        "city_only_c3_forced_return_v2_replay_binding": _binding(replay_path),
        "city_only_c3_forced_return_v2_cpu_smoke": _binding(smoke_path),
    })
    status["sources"] = sources
    status_c3_binding = dict(status.get("c3_source_binding") or {})
    status_current = dict(status_c3_binding.get("current_code") or {})
    status_current.update(current_code)
    status_c3_binding["current_code"] = status_current
    status_c3_binding["city_only_forced_return_v2"] = dict(c3_binding["city_only_forced_return_v2"])
    status_c3_binding["registry_sha256"] = _sha(REGISTRY)
    status["c3_source_binding"] = status_c3_binding
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {
        "status": "city_only_first_fresh_g0t1_discovery_completed_forced_v2_preflight_pending",
        "reason": "The one authorized RIVERMARK_CITY/G0T1/seed2026079701 discovery completed with strict lineage and runtime opportunity. A v2 immutable forced-return command plan and source-binding smoke pass, but no forced action is authorized; collection/training remain closed.",
    }
    stages["city_only_clean_episode_g0t1"] = {
        "status": "discovery_completed_runtime_opportunity_passed_forced_v2_preflight_pending",
        "reason": "The discovery cannot be launched again. Its r7 execution fact is bound by completion audit; any future default forced replay requires a separate long-budget authorization and v2 execution plan/log binding.",
    }
    status["stage_status"] = stages
    status["current_permission"] = permission
    status["one_sentence_status"] = "Fresh City G0T1 discovery is complete; v2 default forced-return is CPU source-bound but execution remains closed pending a separate long-budget authorization."
    status["next_actions"] = ["Construct and audit a v2 default forced-return long-budget authorization from the immutable command plan; do not relaunch discovery or start collection/training."]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(
        STATUS_MD,
        "# T32 Current Status\n\nFresh RIVERMARK_CITY/G0T1 seed 2026079701 discovery completed with strict lineage and runtime opportunity. The v2 default forced-return command plan is source-bound and CPU-smoked, but no forced action is authorized or executed; G1T1, additional seeds, collection, training, C4/C5, validation and blind remain closed.\n",
    )
    print(json.dumps({"registry": _binding(REGISTRY), "status": _binding(STATUS), "completion_audit": _binding(completion_path), "source_binding": _binding(source_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
