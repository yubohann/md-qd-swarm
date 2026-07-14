"""Publish the reviewed City-only collection contract without authorizing rollout."""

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
AUTHORITY = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
ACTIVE_INDEX = PLAN / "ACTIVE_PLAN_SET_2026-07-12" / "00_INDEX_AND_AUTHORITY.md"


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
    parser.add_argument("--review", required=True, type=Path)
    parser.add_argument("--contract", required=True, type=Path)
    args = parser.parse_args()
    review, contract = _read(args.review.resolve()), _read(args.contract.resolve())
    if review.get("schema") != "md_qd_swarm_t32_city_only_c3_collection_scale_review_v1" or review.get("gate_status") != "pass_c3_city_only_collection_scale_review_dispatch_construction_allowed":
        raise ValueError("City scale review is not a passing CPU-only artifact")
    if contract.get("schema") != "md_qd_swarm_t32_city_only_c3_collection_contract_v1" or contract.get("status") != "city_only_collection_dispatch_construction_and_preflight_allowed_not_rollout":
        raise ValueError("City collection contract is not dispatch-construction only")
    permissions = dict(contract.get("permissions") or {})
    if permissions.get("target_manifest_generation") is not True or permissions.get("dispatch_construction") is not True or any(permissions.get(key) is not False for key in ("collection_rollout", "c3_training", "c4", "c5", "validation64", "blind128")):
        raise ValueError("City collection contract permissions are over-permissive")
    if contract.get("isaac_started") is not False or contract.get("long_rollout_started") is not False:
        raise ValueError("City collection contract is not CPU-only")

    registry, status = _read(REGISTRY), _read(STATUS)
    slate = dict(registry.get("city_only_clean_episode_g0t1_four_action_slate") or {})
    if slate.get("status") != "four_action_slate_passed_collection_scale_review_cpu_only":
        raise ValueError("four-action slate authority is absent")
    registry["city_only_collection_contract_cityslate"] = {
        "status": "dispatch_construction_cpu_only_authorized",
        "within_city_only": True,
        "map_disjoint": False,
        "scale_review": _binding(args.review),
        "collection_contract": _binding(args.contract),
        "permissions": {"no_app_target_generation": True, "dispatch_construction": True, "preflight": True, "isaac_rollout": False, "collection": False, "training": False, "c4": False, "c5": False, "validation64": False, "blind128": False},
        "claim_boundary": "Authorizes only no-app City target/adapter and dispatch construction plus CPU preflight. It does not authorize Isaac rollout, C3 collection, training, RL, QD, validation, or blind evaluation.",
    }
    permission = dict(registry.get("current_permission") or {})
    permission.update({
        "city_only_collection_dispatch_construction_allowed": True,
        "c3_target_generation_allowed": True,
        "c3_collection_allowed": False,
        "formal_training_allowed": False,
        "validation64_allowed": False,
        "blind128_allowed": False,
        "c3_reason": "Current City four-action evidence passed. Only no-app target/adapter and dispatch construction with CPU preflight are allowed; Isaac rollout, collection, training, C4/C5, validation and blind remain closed.",
    })
    registry["current_permission"] = permission
    registry_authority = dict(registry.get("authority") or {})
    registry_authority.update({
        "city_only_collection_contract_cityslate": _binding(args.contract),
        "active_document_authority": _binding(AUTHORITY),
        "active_execution_authority": _binding(ACTIVE_INDEX),
    })
    registry["authority"] = registry_authority
    _atomic_json(REGISTRY, registry)

    sources = dict(status.get("sources") or {})
    sources.update({
        "experiment_registry": _binding(REGISTRY),
        "city_only_collection_scale_review_cityslate": _binding(args.review),
        "city_only_collection_contract_cityslate": _binding(args.contract),
        "active_document_authority": _binding(AUTHORITY),
        "active_execution_authority": _binding(ACTIVE_INDEX),
    })
    status["sources"] = sources
    status.setdefault("c3_source_binding", {})["registry_sha256"] = _sha(REGISTRY)
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {"status": "city_only_collection_dispatch_construction_cpu_only_authorized", "reason": "The completed City four-action slate shows that non-default returns differ. Only no-app target/adapter and dispatch construction are authorized; rollout and training remain closed."}
    stages["city_only_clean_episode_g0t1"] = {"status": "collection_dispatch_construction_cpu_only_authorized", "reason": "Fresh seed target/adapter and dispatch construction may proceed without SimulationApp; no new City replay is authorized."}
    status["stage_status"] = stages
    status["current_permission"] = permission
    status["one_sentence_status"] = "City collection contract construction is authorized only on fresh seeds without SimulationApp; Isaac rollout and training remain closed."
    status["next_actions"] = ["Build and validate fresh no-app City target/adapter dispatch, then run CPU-only dispatch smoke and preflight."]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    STATUS_MD.write_text("# T32 Current Status\n\nCity collection contract construction is authorized only for fresh no-app target/adapter and dispatch work. Isaac rollout, collection, training, C4/C5, validation and blind remain closed.\n", encoding="utf-8")
    print(json.dumps({"registry": _binding(REGISTRY), "status": _binding(STATUS), "contract": _binding(args.contract)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
