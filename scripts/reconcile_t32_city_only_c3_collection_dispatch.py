"""Publish an accepted City-only CPU dispatch without enabling rollout."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from audit_t32_city_only_c3_collection_dispatch import SCHEMA as AUDIT_SCHEMA
from build_t32_city_only_c3_collection_dispatch import ROOT, validate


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


def _bound_manifest_row(manifest: dict[str, Any], key: str) -> dict[str, Any]:
    row = dict(manifest.get(key) or {})
    path = Path(str(row.get("path") or "")).resolve()
    if not row or row != _binding(path):
        raise ValueError(f"dispatch has stale or missing {key} binding")
    return row


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=True, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", type=Path, required=True)
    parser.add_argument("--acceptance-audit", type=Path, required=True)
    args = parser.parse_args()
    manifest = validate(args.dispatch.resolve())
    collection_contract_binding = _bound_manifest_row(manifest, "city_only_collection_contract")
    scale_review_binding = _bound_manifest_row(manifest, "city_only_scale_review")
    acceptance = _read(args.acceptance_audit.resolve())
    if (
        acceptance.get("schema") != AUDIT_SCHEMA
        or acceptance.get("gate_status") != "pass_city_only_c3_collection_dispatch_cpu_acceptance"
        or acceptance.get("isaac_started") is not False
        or acceptance.get("long_rollout_started") is not False
        or dict(acceptance.get("dispatch") or {}) != _binding(args.dispatch)
    ):
        raise ValueError("City dispatch acceptance audit is stale, failed, or over-permissive")
    if any(dict(manifest.get("permissions") or {}).get(key) is not False for key in ("collection_rollout", "c3_training", "c4", "c5", "validation64", "blind128")):
        raise ValueError("accepted City dispatch unexpectedly permits a rollout or downstream stage")

    registry = _read(REGISTRY)
    status = _read(STATUS)
    contract = dict(registry.get("city_only_collection_contract_cityslate") or {})
    if contract.get("status") != "dispatch_construction_cpu_only_authorized":
        raise ValueError("City collection contract authority is absent")
    registry["city_only_collection_contract_cityslate"] = {
        "status": "dispatch_construction_cpu_only_authorized",
        "within_city_only": True,
        "map_disjoint": False,
        "scale_review": scale_review_binding,
        "collection_contract": collection_contract_binding,
        "previous_contract_binding": dict(contract.get("collection_contract") or {}),
        "permissions": {
            "no_app_target_generation": True,
            "dispatch_construction": True,
            "preflight": True,
            "isaac_rollout": False,
            "collection": False,
            "training": False,
            "c4": False,
            "c5": False,
            "validation64": False,
            "blind128": False,
        },
        "claim_boundary": "Current r8 contract authorizes only no-app City target/adapter and dispatch construction plus CPU preflight. It does not authorize Isaac rollout, C3 collection, training, RL, QD, validation, blind, or a generalization claim.",
    }
    registry["city_only_collection_dispatch_cityslate"] = {
        "status": "cpu_dispatch_accepted_prelaunch_gates_pending",
        "within_city_only": True,
        "map_disjoint": False,
        "dispatch": _binding(args.dispatch),
        "acceptance_audit": _binding(args.acceptance_audit),
        "permissions": {
            "cpu_dispatch_accepted": True,
            "isaac_rollout": False,
            "collection": False,
            "training": False,
            "c4": False,
            "c5": False,
            "validation64": False,
            "blind128": False,
        },
        "claim_boundary": "Accepted CPU-only City target/adapter dispatch. It remains prelaunch-only and does not authorize Isaac rollout, C3 collection/training, RL, QD, validation, blind, or a generalization claim.",
    }
    registry_authority = dict(registry.get("authority") or {})
    registry_authority.update({
        "city_only_collection_dispatch_cityslate": _binding(args.dispatch),
        "city_only_collection_dispatch_acceptance_audit": _binding(args.acceptance_audit),
        "city_only_collection_scale_review_cityslate": scale_review_binding,
        "city_only_collection_contract_cityslate": collection_contract_binding,
        "active_document_authority": _binding(AUTHORITY),
        "active_execution_authority": _binding(ACTIVE_INDEX),
    })
    registry["authority"] = registry_authority
    permission = dict(registry.get("current_permission") or {})
    permission.update({
        "city_only_collection_dispatch_construction_allowed": True,
        "c3_target_generation_allowed": True,
        "c3_collection_allowed": False,
        "formal_training_allowed": False,
        "validation64_allowed": False,
        "blind128_allowed": False,
        "c3_reason": "City-only r8 CPU dispatch is accepted. Only command/smoke-field/source-binding/long-budget prelaunch work may proceed; Isaac rollout, collection, training, C4/C5, validation and blind remain closed.",
    })
    registry["current_permission"] = permission
    _atomic_json(REGISTRY, registry)

    sources = dict(status.get("sources") or {})
    sources.update({
        "experiment_registry": _binding(REGISTRY),
        "city_only_collection_dispatch_cityslate": _binding(args.dispatch),
        "city_only_collection_dispatch_acceptance_audit": _binding(args.acceptance_audit),
        "city_only_collection_scale_review_cityslate": scale_review_binding,
        "city_only_collection_contract_cityslate": collection_contract_binding,
        "active_document_authority": _binding(AUTHORITY),
        "active_execution_authority": _binding(ACTIVE_INDEX),
    })
    status["sources"] = sources
    status.setdefault("c3_source_binding", {})["registry_sha256"] = _sha(REGISTRY)
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {
        "status": "city_only_collection_dispatch_cpu_accepted_prelaunch_gates_pending",
        "reason": "City-only r8 CPU dispatch and acceptance audit pass. Command-only, smoke-field, source-binding and long-budget prelaunch gates remain required before any new Isaac discovery; rollout and training remain closed.",
    }
    stages["city_only_clean_episode_g0t1"] = {
        "status": "collection_dispatch_cpu_accepted_prelaunch_gates_pending",
        "reason": "Fresh City target/adapter dispatch is source-bound and accepted without SimulationApp. No new City replay is authorized until the separate prelaunch gates pass.",
    }
    status["stage_status"] = stages
    status["current_permission"] = permission
    status["one_sentence_status"] = "City r8 CPU dispatch is accepted; only prelaunch gates may proceed before a fresh single-lane Isaac discovery."
    status["next_actions"] = ["Run source-bound City dispatch command, smoke-field, source-binding and long-budget preflight gates before considering one fresh G0T1 discovery."]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    STATUS_MD.write_text(
        "# T32 Current Status\n\nCity r8 CPU dispatch is accepted. Command-only, smoke-field, source-binding and long-budget preflight gates remain required before any fresh single-lane Isaac discovery; collection, training, C4/C5, validation and blind remain closed.\n",
        encoding="utf-8",
    )
    print(json.dumps({"registry": _binding(REGISTRY), "status": _binding(STATUS), "dispatch": _binding(args.dispatch), "acceptance_audit": _binding(args.acceptance_audit)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
