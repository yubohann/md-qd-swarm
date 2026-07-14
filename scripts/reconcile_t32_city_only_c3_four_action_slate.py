"""Publish a completed City-only four-action slate as CPU-review-only authority."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
STATUS_MD = PLAN / "CURRENT_STATUS.md"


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
        raise ValueError(f"missing artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False, dir=path.parent) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=True, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorization", required=True, type=Path)
    parser.add_argument("--slate-audit", required=True, type=Path)
    parser.add_argument("--action03-result", required=True, type=Path)
    parser.add_argument("--action03-strict-audit", required=True, type=Path)
    parser.add_argument("--action03-preflight", required=True, type=Path)
    args = parser.parse_args()

    authorization = _read(args.authorization.resolve())
    slate = _read(args.slate_audit.resolve())
    result = _read(args.action03_result.resolve())
    strict = _read(args.action03_strict_audit.resolve())
    preflight = _read(args.action03_preflight.resolve())
    if authorization.get("schema") != "md_qd_swarm_t32_city_only_clean_episode_c3_nondefault_forced_authorization_v1":
        raise ValueError("wrong action-3 authorization schema")
    allowed = dict(authorization.get("allowed_after_all_required_prelaunch_gates") or {})
    if int(allowed.get("action_index", -1)) != 3 or allowed.get("action_role") != "f9_hard_negative":
        raise ValueError("authorization is not the action-3 F9 authority")
    if slate.get("schema") != "md_qd_swarm_t32_city_only_c3_g0t1_four_action_slate_audit_v1" or slate.get("gate_status") != "pass_city_only_c3_g0t1_four_action_forced_slate":
        raise ValueError("four-action slate did not pass")
    if slate.get("strict_execution_and_label_chain_pass") is not True or slate.get("nondefault_return_difference_observed") is not True:
        raise ValueError("slate is not discriminative strict evidence")
    if result.get("status") != "pass_c3_forced_return" or int(result.get("action_index", -1)) != 3:
        raise ValueError("action-3 forced result is invalid")
    if strict.get("gate_status") != "pass_city_only_c3_g0t1_nondefault_forced_return" or list(strict.get("errors") or []):
        raise ValueError("action-3 strict audit is invalid")
    if preflight.get("gate_status") != "pass_city_only_c3_g0t1_nondefault_forced_long_budget_preflight":
        raise ValueError("action-3 preflight is invalid")

    registry, status = _read(REGISTRY), _read(STATUS)
    active = dict(registry.get("city_only_clean_episode_g0t1_active_nondefault_forced") or {})
    if int(active.get("action_index", -1)) != 3:
        raise ValueError("registry does not currently bind action 3")
    active.update({
        "status": "completed_action03_historical",
        "completed_forced_result": _binding(args.action03_result),
        "completed_forced_strict_audit": _binding(args.action03_strict_audit),
        "permissions": {"action_01": False, "action_02": False, "action_03": False, "g1": False, "second_seed": False, "collection": False, "training": False, "c4": False, "c5": False, "validation64": False, "blind128": False},
        "claim_boundary": "Completed within-city action-3 F9 forced replay. Its mutable action-shard plan is historical prelaunch evidence; no action replay remains authorized.",
    })
    registry["city_only_clean_episode_g0t1_active_nondefault_forced"] = active
    registry["city_only_clean_episode_g0t1_four_action_slate"] = {
        "status": "four_action_slate_passed_collection_scale_review_cpu_only",
        "within_city_only": True,
        "map_disjoint": False,
        "slate_audit": _binding(args.slate_audit),
        "action03_authorization": _binding(args.authorization),
        "action03_forced_result": _binding(args.action03_result),
        "action03_strict_audit": _binding(args.action03_strict_audit),
        "action03_long_budget_preflight": _binding(args.action03_preflight),
        "permissions": {"collection_scale_review_cpu_only": True, "isaac_rollout": False, "new_forced_action": False, "g1": False, "second_seed": False, "collection": False, "training": False, "c4": False, "c5": False, "validation64": False, "blind128": False},
        "claim_boundary": "A within-city four-action forced-return slate permits only construction and CPU audit of a fresh collection-scale contract. It is not collection, training, RL, QD, map-disjoint, validation, or blind evidence.",
    }
    permission = dict(registry.get("current_permission") or {})
    permission.update({
        "city_only_clean_episode_g0t1_action01_forced_allowed_after_long_budget_preflight": False,
        "city_only_clean_episode_g0t1_action02_forced_allowed_after_long_budget_preflight": False,
        "city_only_clean_episode_g0t1_action03_forced_allowed_after_long_budget_preflight": False,
        "c3_collection_scale_review_allowed": True,
        "c3_collection_allowed": False,
        "formal_training_allowed": False,
        "validation64_allowed": False,
        "blind128_allowed": False,
        "c3_reason": "The City G0T1 four-action slate passed strict labels with non-default return differences. Only CPU-only collection-scale contract construction/review is allowed; no Isaac rollout, collection, training, C4/C5, validation, or blind is authorized.",
    })
    registry["current_permission"] = permission
    registry.setdefault("authority", {})["city_only_clean_episode_c3_four_action_slate_audit"] = _binding(args.slate_audit)
    _atomic_json(REGISTRY, registry)

    sources = dict(status.get("sources") or {})
    sources.update({
        "experiment_registry": _binding(REGISTRY),
        "city_only_clean_episode_c3_nondefault_forced_authorization": _binding(args.authorization),
        "city_only_clean_episode_c3_four_action_slate_audit": _binding(args.slate_audit),
        "city_only_clean_episode_action03_completed_forced_result": _binding(args.action03_result),
        "city_only_clean_episode_action03_completed_strict_audit": _binding(args.action03_strict_audit),
        "city_only_clean_episode_action03_long_budget_preflight": _binding(args.action03_preflight),
    })
    status["sources"] = sources
    status.setdefault("c3_source_binding", {})["registry_sha256"] = _sha(REGISTRY)
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {"status": "city_only_clean_episode_g0t1_four_action_slate_passed_collection_scale_review_cpu_only", "reason": "Four strict within-city G0T1 forced labels show that non-default returns differ from default. This authorizes only CPU-only collection-scale review, not collection, C3 training, RL, or QD."}
    stages["city_only_clean_episode_g0t1"] = {"status": "four_action_slate_passed_collection_scale_review_cpu_only", "reason": "Action 0-3 are completed historical evidence under one fixed CandidateSet/public state; no forced replay remains authorized."}
    status["stage_status"] = stages
    status["current_permission"] = permission
    status["one_sentence_status"] = "The City G0T1 four-action strict forced-return slate passed; only CPU-only collection-scale contract review is authorized."
    status["next_actions"] = ["Construct and CPU-audit a fresh City-only collection-scale contract; do not launch Isaac or collection."]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    STATUS_MD.write_text(
        "# T32 Current Status\n\nThe City G0T1 four-action strict forced-return slate passed with non-default return differences. Only CPU-only construction and audit of a fresh City-only collection-scale contract is authorized; no Isaac rollout, collection, training, C4/C5, validation or blind is authorized.\n",
        encoding="utf-8",
    )
    print(json.dumps({"registry": _binding(REGISTRY), "status": _binding(STATUS), "slate_audit": _binding(args.slate_audit)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
