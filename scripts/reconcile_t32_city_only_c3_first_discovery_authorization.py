"""Authorize exactly one fresh City G0T1 discovery after a passing preflight."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from audit_t32_city_only_c3_discovery_preflight import SCHEMA as PREFLIGHT_SCHEMA
from build_t32_city_only_c3_collection_dispatch import ROOT, validate


PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
STATUS_MD = PLAN / "CURRENT_STATUS.md"
AUTHORITY = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
ACTIVE_INDEX = PLAN / "ACTIVE_PLAN_SET_2026-07-12" / "00_INDEX_AND_AUTHORITY.md"
SCHEMA = "md_qd_swarm_t32_city_only_c3_first_fresh_discovery_authorization_v1"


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


def _atomic_json(path: Path, value: dict[str, Any], *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise ValueError(f"refusing to overwrite immutable authorization: {path}")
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
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--command-plan", type=Path, required=True)
    parser.add_argument("--smoke-field-audit", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    args = parser.parse_args()
    manifest = validate(args.dispatch.resolve())
    job_rows = [dict(row) for row in manifest.get("jobs") or [] if row.get("job_id") == args.job_id]
    job = job_rows[0] if len(job_rows) == 1 else {}
    train_seeds = [int(seed) for seed in list(dict(manifest.get("seed_partition") or {}).get("train_city_seeds") or [])]
    pilot_seeds = {int(seed) for seed in list(dict(manifest.get("seed_partition") or {}).get("pilot_seeds_excluded") or [])}
    first_train_seed = min(train_seeds) if train_seeds else -1
    authorization_path = args.authorization.resolve()
    if not authorization_path.is_relative_to(PLAN.resolve()) or authorization_path.drive.lower() == "f:":
        raise ValueError("authorization must be a new project-plan file outside F drive")
    command_plan, smoke, preflight = _read(args.command_plan.resolve()), _read(args.smoke_field_audit.resolve()), _read(args.preflight.resolve())
    if (
        len(job_rows) != 1
        or job.get("job_id") != f"city_only_c3_seed{first_train_seed}_g0t1"
        or int(job.get("base_seed", -1)) != first_train_seed
        or int(job.get("base_seed", -1)) in pilot_seeds
        or job.get("scenario_cell_id") != "G0T1"
        or preflight.get("schema") != PREFLIGHT_SCHEMA
        or preflight.get("gate_status") != "pass_city_only_c3_first_discovery_preflight"
        or preflight.get("isaac_started") is not False
        or preflight.get("long_rollout_started") is not False
        or dict(preflight.get("dispatch") or {}) != _binding(args.dispatch)
        or dict(preflight.get("command_plan") or {}) != _binding(args.command_plan)
        or dict(preflight.get("smoke_field_audit") or {}) != _binding(args.smoke_field_audit)
        or command_plan.get("gate_status") != "pass_c3_candidate_discovery_command_only"
        or smoke.get("gate_status") != "pass_long_budget_smoke_field_audit"
    ):
        raise ValueError("first fresh City discovery prerequisites are stale or incomplete")
    registry, status = _read(REGISTRY), _read(STATUS)
    dispatch_registry = dict(registry.get("city_only_collection_dispatch_cityslate") or {})
    if dispatch_registry.get("status") != "cpu_dispatch_accepted_prelaunch_gates_pending":
        raise ValueError("CPU dispatch acceptance is absent")
    authorization = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "decision": "authorize_exactly_one_fresh_city_g0t1_discovery_after_cpu_preflight",
        "dispatch": _binding(args.dispatch),
        "dispatch_payload_sha256": str(manifest.get("payload_sha256") or ""),
        "job_id": args.job_id,
        "job": job,
        "command_plan": _binding(args.command_plan),
        "smoke_field_audit": _binding(args.smoke_field_audit),
        "preflight": _binding(args.preflight),
        "budget": {
            "policy_updates": 120,
            "steps_per_update": 80,
            "forced_actions": 0,
            "parallelism": 1,
            "maximum_retries": 0,
        },
        "vram_strategy": "one Isaac process; capture baseline GPU snapshot and do not launch a second lane",
        "permissions": {
            "one_fresh_g0t1_discovery": True,
            "forced_actions": False,
            "g1t1": False,
            "second_seed": False,
            "collection_rollout": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
            "validation64": False,
            "blind128": False,
        },
        "stop_rule": "If this discovery fails execution, CandidateSet coverage, runtime opportunity, route lineage, return-contract, or safety gates, preserve the result and diagnose before any forced action, G1T1, seed expansion, task change, or training.",
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "Authorization for exactly one first fresh City discovery. It is not forced-return, collection, C3 training, RL, QD, validation, blind, or generalization authorization.",
    }
    _atomic_json(authorization_path, authorization, overwrite=False)
    registry["city_only_c3_collection_first_block_g0t1"] = {
        "status": "preflight_passed_one_collection_first_block_discovery_authorized",
        "within_city_only": True,
        "map_disjoint": False,
        "authorization": _binding(authorization_path),
        "dispatch": _binding(args.dispatch),
        "preflight": _binding(args.preflight),
        "command_plan": _binding(args.command_plan),
        "smoke_field_audit": _binding(args.smoke_field_audit),
        "permissions": dict(authorization["permissions"]),
        "claim_boundary": authorization["claim_boundary"],
    }
    permission = dict(registry.get("current_permission") or {})
    permission.update({
        "city_only_collection_first_block_g0t1_discovery_allowed_after_preflight": True,
        "c3_collection_allowed": False,
        "formal_training_allowed": False,
        "validation64_allowed": False,
        "blind128_allowed": False,
        "c3_reason": f"Exactly one fresh City G0T1 discovery at seed {first_train_seed} is authorized after r8 CPU dispatch and preflight. Forced actions, G1T1, more seeds, collection, training, C4/C5, validation and blind remain closed.",
    })
    registry["current_permission"] = permission
    registry_authority = dict(registry.get("authority") or {})
    registry_authority.update({
        "city_only_c3_collection_first_block_g0t1_authorization": _binding(authorization_path),
        "active_document_authority": _binding(AUTHORITY),
        "active_execution_authority": _binding(ACTIVE_INDEX),
    })
    registry["authority"] = registry_authority
    _atomic_json(REGISTRY, registry, overwrite=True)

    sources = dict(status.get("sources") or {})
    sources.update({
        "experiment_registry": _binding(REGISTRY),
        "city_only_c3_collection_first_block_g0t1_authorization": _binding(authorization_path),
        "city_only_c3_collection_first_block_g0t1_preflight": _binding(args.preflight),
        "city_only_c3_collection_first_block_g0t1_command_plan": _binding(args.command_plan),
        "city_only_c3_collection_first_block_g0t1_smoke_field_audit": _binding(args.smoke_field_audit),
        "active_document_authority": _binding(AUTHORITY),
        "active_execution_authority": _binding(ACTIVE_INDEX),
    })
    status["sources"] = sources
    status.setdefault("c3_source_binding", {})["registry_sha256"] = _sha(REGISTRY)
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {
        "status": "city_only_collection_first_block_g0t1_discovery_authorized",
        "reason": f"r8 CPU dispatch, command-only plan, smoke-field audit and City preflight passed. Exactly one fresh G0T1 discovery at seed {first_train_seed} and U120 is authorized; forced actions, G1T1, additional seeds and training remain closed.",
    }
    stages["city_only_collection_first_block_g0t1"] = {
        "status": "preflight_passed_one_collection_first_block_discovery_authorized",
        "reason": f"One source-bound RIVERMARK_CITY/G0T1/seed{first_train_seed} discovery may start in one Isaac process. No forced replay may start until discovery lineage and runtime opportunity pass.",
    }
    status["stage_status"] = stages
    status["current_permission"] = permission
    status["one_sentence_status"] = "One fresh City G0T1 discovery is authorized after all CPU prelaunch gates; forced actions and downstream stages remain closed."
    status["next_actions"] = [f"Run exactly one G0T1/seed{first_train_seed} U120 discovery, then audit its runtime opportunity and lineage before any forced action."]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status, overwrite=True)
    STATUS_MD.write_text(
        f"# T32 Current Status\n\nExactly one fresh City G0T1 discovery at seed {first_train_seed} is authorized after r8 CPU prelaunch. Forced actions, G1T1, additional seeds, collection, training, C4/C5, validation and blind remain closed.\n",
        encoding="utf-8",
    )
    print(json.dumps({"authorization": _binding(authorization_path), "registry": _binding(REGISTRY), "status": _binding(STATUS)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
