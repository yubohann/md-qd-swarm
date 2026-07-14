"""Record the one R14/V14 City/U500 first-block authorization.

This reconciler does not start Isaac.  It promotes only a passing R14 CPU
dispatch, source audit, smoke, and one block preflight into active authority.
R13 remains immutable historical negative evidence.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
STATUS_MD = PLAN / "CURRENT_STATUS.md"
AUTHORITY = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
ACTIVE_INDEX = PLAN / "ACTIVE_PLAN_SET_2026-07-12" / "00_INDEX_AND_AUTHORITY.md"
MACHINE = PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"
R14_ROOT = ROOT / "debug" / "t32_c3_candidate_contract_r14_v14_20260714"
DISPATCH_ROOT = ROOT / "paper_notes" / "t32_city_only_c3_collection_dispatch_cityslate_20260714_r14_v14_u500_r3"
DISPATCH = DISPATCH_ROOT / "c3_city_u500_r14_v14_transfer_dispatch_manifest.json"
DISPATCH_AUTHORITY = DISPATCH_ROOT / "c3_city_u500_r14_v14_transfer_authority.json"
TARGET_AUDIT = DISPATCH_ROOT / "c3_city_u500_r14_v14_target_adapter_audit.json"
SOURCE_AUDIT = R14_ROOT / "r14_v14_v3_transfer_source_binding_audit.json"
DISPATCH_SMOKE = R14_ROOT / "r14_v14_v3_transfer_dispatch_smoke.json"
PREFLIGHT = R14_ROOT / "r14_v14_v3_seed2026079725_g0t1_collection_block_preflight.json"
BLOCK_AUTHORIZATION = R14_ROOT / "r14_v14_v3_seed2026079725_g0t1_collection_block_authorization.json"
DISCOVERY = DISPATCH_ROOT / "runs" / "seed2026079725" / "g0t1" / "c3_candidate_discovery_result.json"
STRICT_DISCOVERY_AUDIT = R14_ROOT / "first_block_execution_v3" / "city_only_c3_city_u500_r14_v14_transfer_seed2026079725_g0t1_discovery_strict_audit_v1.json"
REPLAY_BINDING = R14_ROOT / "r14_v14_v3_seed2026079725_g0t1_forced_replay_binding_v2.json"
RESUME_PREFLIGHT = R14_ROOT / "r14_v14_v4_seed2026079725_g0t1_resume_collection_block_preflight.json"
RESUME_AUTHORIZATION = R14_ROOT / "r14_v14_v4_seed2026079725_g0t1_resume_collection_block_authorization.json"
V14_AUDIT = ROOT / "debug" / "t32_c3_candidate_contract_r13_20260714" / "v14_candidate_contract_cpu_audit.json"
R13_GATE = ROOT / "debug" / "t32_c3_candidate_contract_r13_20260714" / "r13_v11_transfer_gate_audit.json"
R14_JOB = "city_u500_r14_v14_transfer_seed2026079725_g0t1"
R14_STAGE = "city_u500_r14_v14_first_block_authorized_not_collection_or_training"
R14_RESUME_STAGE = "city_u500_r14_v14_discovery_completed_forced_actions_authorized_not_collection_or_training"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file() or path.drive.upper() == "F:":
        raise ValueError(f"required project-local artifact missing or out of scope: {path}")
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError(f"artifact is outside project root: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(rendered)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_text(path: Path, content: str) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _current_code() -> dict[str, dict[str, Any]]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.audit_t32_active_authority_consistency import C3_CURRENT_CODE

    return {name: _binding(path) for name, path in C3_CURRENT_CODE.items()}


def _validate_inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import scripts.t32_city_u500_r14_v14_transfer_dispatch as r14

    dispatch = r14.validate(DISPATCH)
    source_audit = _read(SOURCE_AUDIT)
    smoke = _read(DISPATCH_SMOKE)
    preflight = _read(PREFLIGHT)
    authorization = _read(BLOCK_AUTHORIZATION)
    if source_audit.get("gate_status") != "pass_city_u500_r14_v14_transfer_source_binding":
        raise ValueError("R14 source-binding audit is not passing")
    if smoke.get("gate_status") != "pass_city_u500_r14_v14_transfer_dispatch_smoke":
        raise ValueError("R14 dispatch smoke is not passing")
    if (
        preflight.get("gate_status") != "pass_city_only_c3_collection_block_preflight"
        or not all(dict(preflight.get("checks") or {}).values())
        or preflight.get("isaac_started") is not False
        or str(preflight.get("job_id") or "") != R14_JOB
    ):
        raise ValueError("R14 first-block preflight is not passing")
    permissions = dict(authorization.get("permissions") or {})
    if (
        authorization.get("status") != "authorized_exactly_one_city_only_c3_collection_block"
        or str(dict(authorization.get("preflight") or {}).get("sha256") or "") != _sha(PREFLIGHT)
        or dict(authorization.get("effective_execution") or {}).get("job_id") != R14_JOB
        or permissions.get("this_collection_block") is not True
        or permissions.get("transfer_gate_block") is not True
        or permissions.get("v14_transfer_gate_block") is not True
        or any(permissions.get(key) is not False for key in ("parallel_forced_actions", "second_seed", "parallel_block", "c3_training", "c4", "c5", "validation64", "blind128"))
    ):
        raise ValueError("R14 authorization is not exact and fail-closed")
    runtime_outputs = [
        *DISPATCH_ROOT.rglob("c3_candidate_discovery_result.json"),
        *DISPATCH_ROOT.rglob("c3_forced_return_result.json"),
        *DISPATCH_ROOT.rglob("c3_closed_loop_label.json"),
    ]
    if runtime_outputs:
        raise ValueError(f"R14 authority can only precede runtime; found {runtime_outputs}")
    if dispatch.get("permissions", {}).get("scoped_transfer_block_rollout_after_preflight") is not False:
        raise ValueError("immutable dispatch must not self-authorize rollout")
    return dispatch, preflight, authorization


def reconcile(output: Path) -> dict[str, Any]:
    if output.exists():
        raise ValueError(f"refusing to overwrite reconciliation artifact: {output}")
    dispatch, preflight, authorization = _validate_inputs()
    registry, status = _read(REGISTRY), _read(STATUS)
    code = _current_code()
    record = {
        "schema": "md_qd_swarm_t32_city_u500_r14_v14_first_block_authority_v1",
        "status": "authorized_exactly_one_r14_v14_first_block_not_started",
        "within_city_only": True,
        "map_disjoint": False,
        "gradient_or_development_data": False,
        "dispatch": _binding(DISPATCH),
        "dispatch_authority": _binding(DISPATCH_AUTHORITY),
        "target_adapter_audit": _binding(TARGET_AUDIT),
        "source_binding_audit": _binding(SOURCE_AUDIT),
        "dispatch_smoke": _binding(DISPATCH_SMOKE),
        "v14_candidate_contract_cpu_audit": _binding(V14_AUDIT),
        "r13_negative_headroom_provenance": _binding(R13_GATE),
        "first_block_preflight": _binding(PREFLIGHT),
        "first_block_authorization": _binding(BLOCK_AUTHORIZATION),
        "execution": {"job_id": R14_JOB, "base_seed": 2026079725, "scenario_cell_id": "G0T1", "horizon_policy_updates": 500, "steps_per_update": 80, "forced_actions": 4, "max_parallel_isaac_processes": 1, "retries": 0},
        "permissions": {"isaac_rollout": True, "this_exact_first_block": True, "second_seed": False, "parallel_block": False, "formal_collection": False, "c3_training": False, "c4": False, "c5": False, "validation64": False, "blind128": False},
        "claim_boundary": "R14 authorizes exactly one fresh City/U500 V14 first block. It is a C2d transfer validation, not collection, C3 training, RL, QD, validation, blind, map-disjoint, or generalization evidence.",
    }

    registry_authority = dict(registry.get("authority") or {})
    registry_authority.update({"active_document_authority": _binding(AUTHORITY), "active_execution_authority": _binding(ACTIVE_INDEX), "machine_contract": _binding(MACHINE)})
    registry["authority"] = registry_authority
    for section_name in ("frozen_code", "active_train_side_code"):
        section = dict(registry.get(section_name) or {})
        section.update(code)
        registry[section_name] = section
    c3_binding = dict(registry.get("c3_source_binding") or {})
    c3_binding["current_code"] = code
    c3_binding["city_u500_r14_v14_first_block"] = {"dispatch": _binding(DISPATCH), "source_binding_audit": _binding(SOURCE_AUDIT), "dispatch_smoke": _binding(DISPATCH_SMOKE), "preflight": _binding(PREFLIGHT), "authorization": _binding(BLOCK_AUTHORIZATION), "gate_status": "pass_city_u500_r14_v14_first_block_authority_pre_runtime"}
    registry["c3_source_binding"] = c3_binding
    registry["city_only_c3_u500_r14_v14_first_block"] = record
    registry["active_c3_execution"] = {"id": "city_u500_r14_v14_first_block_authorized", "record": "city_only_c3_u500_r14_v14_first_block", "status": record["status"], "first_block_preflight": record["first_block_preflight"], "first_block_authorization": record["first_block_authorization"], "claim_boundary": record["claim_boundary"]}
    permission = dict(registry.get("current_permission") or {})
    permission.update({"c3_r13_forced_only_continuation_allowed": False, "c3_u500_collection_block_preflight_allowed": False, "c3_candidate_contract_revision_cpu_only_allowed": False, "c3_r14_v14_first_block_allowed": True, "c3_collection_allowed": False, "formal_training_allowed": False, "c4_allowed": False, "c5_allowed": False, "validation64_allowed": False, "blind128_allowed": False, "c3_reason": "R13 remains a completed headroom negative. R14 V14 has passed CPU dispatch/source/smoke and exactly one first-block preflight; only seed2026079725/G0T1 may run once, with no retry or expansion."})
    registry["current_permission"] = permission
    _atomic_json(REGISTRY, registry)

    status_sources = dict(status.get("sources") or {})
    status_sources.update({"experiment_registry": _binding(REGISTRY), "active_document_authority": _binding(AUTHORITY), "active_execution_authority": _binding(ACTIVE_INDEX), "machine_contract": _binding(MACHINE), "city_u500_r14_v14_transfer_dispatch": _binding(DISPATCH), "city_u500_r14_v14_transfer_authority": _binding(DISPATCH_AUTHORITY), "city_u500_r14_v14_target_adapter_audit": _binding(TARGET_AUDIT), "city_u500_r14_v14_source_binding_audit": _binding(SOURCE_AUDIT), "city_u500_r14_v14_dispatch_smoke": _binding(DISPATCH_SMOKE), "city_u500_r14_v14_first_block_preflight": _binding(PREFLIGHT), "city_u500_r14_v14_first_block_authorization": _binding(BLOCK_AUTHORIZATION)})
    status["sources"] = status_sources
    status["machine_contract_sha256"] = _sha(MACHINE)
    status["current_permission"] = permission
    status["active_c3_execution"] = registry["active_c3_execution"]
    status_binding = dict(status.get("c3_source_binding") or {})
    status_binding.update({"current_code": code, "city_u500_r14_v14_first_block": c3_binding["city_u500_r14_v14_first_block"], "registry_sha256": _sha(REGISTRY), "gate_status": "pass_c3_current_executor_source_binding", "isaac_started": False, "long_rollout_started": False})
    status["c3_source_binding"] = status_binding
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {"status": R14_STAGE, "evidence": "R14 V14 first block is authorized but no rollout, collection or training has started.", "next_gate": "run_exactly_one_seed2026079725_g0t1_block_once"}
    stages["city_u500_r14_v14_first_block"] = {"status": "authorized_pre_runtime", "job_id": R14_JOB, "next_gate": "strict_discovery_then_four_strict_forced_labels"}
    status["stage_status"] = stages
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, "# T32 Current Status\n\nR13 remains immutable City-only U500 transfer evidence with insufficient stable opportunity headroom. R14 V14 repairs the public candidate contract with source-diverse, detour-bounded opportunities and has passed fresh-target construction, source binding, dispatch smoke and one command-only preflight. Exactly one new runtime block is authorized: `RIVERMARK_CITY`, seed `2026079725`, `G0T1`, U500, 80 steps/update, four frozen actions, one Isaac process and zero retries. It is not collection, C3 training, RL, QD, validation, blind, map-disjoint or generalization evidence.\n")
    report = {"schema": "md_qd_swarm_t32_city_u500_r14_v14_first_block_authority_reconciliation_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "registry": _binding(REGISTRY), "status": _binding(STATUS), "status_markdown": _binding(STATUS_MD), "active_document_authority": _binding(AUTHORITY), "active_execution_authority": _binding(ACTIVE_INDEX), "current_code": code, "r14_record": record, "gate_status": "pass_city_u500_r14_v14_first_block_authority_pre_runtime", "isaac_started": False, "long_rollout_started": False, "claim_boundary": record["claim_boundary"]}
    _atomic_json(output.resolve(), report)
    return report


def reconcile_discovery_completion(output: Path) -> dict[str, Any]:
    """Consume discovery once and authorize only its prebound forced actions."""

    if output.exists():
        raise ValueError(f"refusing to overwrite reconciliation artifact: {output}")
    registry, status = _read(REGISTRY), _read(STATUS)
    prior = dict(registry.get("city_only_c3_u500_r14_v14_first_block") or {})
    discovery, strict = _read(DISCOVERY), _read(STRICT_DISCOVERY_AUDIT)
    replay, preflight, authorization = _read(REPLAY_BINDING), _read(RESUME_PREFLIGHT), _read(RESUME_AUTHORIZATION)
    if (
        prior.get("status") != "authorized_exactly_one_r14_v14_first_block_not_started"
        or str(dict(prior.get("dispatch") or {}).get("sha256") or "") != _sha(DISPATCH)
        or discovery.get("status") != "pass_c3_candidate_discovery"
        or strict.get("gate_status") != "pass_city_only_c3_collection_discovery_strict_lineage_and_runtime_opportunity"
        or dict(strict.get("discovery_result") or {}) != _binding(DISCOVERY)
        or replay.get("gate_status") != "pass_city_only_c3_forced_replay_binding"
        or dict(replay.get("discovery_result") or {}) != _binding(DISCOVERY)
        or preflight.get("gate_status") != "pass_city_only_c3_collection_block_preflight"
        or not all(dict(preflight.get("checks") or {}).values())
        or preflight.get("recovery_of_completed_discovery") is not True
        or authorization.get("status") != "authorized_exactly_one_city_only_c3_collection_block"
        or str(dict(authorization.get("preflight") or {}).get("sha256") or "") != _sha(RESUME_PREFLIGHT)
    ):
        raise ValueError("R14 discovery-completion lineage or resume authorization is invalid")
    forced_outputs = [*DISPATCH_ROOT.rglob("c3_forced_return_result.json"), *DISPATCH_ROOT.rglob("c3_closed_loop_label.json")]
    if forced_outputs:
        raise ValueError(f"forced outputs already exist before resume authority: {forced_outputs}")
    code = _current_code()
    record = dict(prior)
    record.update({
        "status": "discovery_completed_resume_forced_actions_authorized_not_started",
        "discovery": _binding(DISCOVERY),
        "strict_discovery_audit": _binding(STRICT_DISCOVERY_AUDIT),
        "replay_binding": _binding(REPLAY_BINDING),
        "resume_forced_actions_preflight": _binding(RESUME_PREFLIGHT),
        "resume_forced_actions_authorization": _binding(RESUME_AUTHORIZATION),
        "permissions": {"isaac_rollout": True, "this_exact_forced_actions_resume": True, "discovery_rerun": False, "second_seed": False, "parallel_block": False, "formal_collection": False, "c3_training": False, "c4": False, "c5": False, "validation64": False, "blind128": False},
        "claim_boundary": "R14 discovery completed once with strict lineage. Only the four prebound forced replays from that same public CandidateSet are authorized; this is not collection, training, RL, QD, validation, blind, map-disjoint, or generalization evidence.",
    })
    for section_name in ("frozen_code", "active_train_side_code"):
        section = dict(registry.get(section_name) or {})
        section.update(code)
        registry[section_name] = section
    c3_binding = dict(registry.get("c3_source_binding") or {})
    c3_binding["current_code"] = code
    c3_binding["city_u500_r14_v14_first_block"] = {"dispatch": _binding(DISPATCH), "discovery": _binding(DISCOVERY), "strict_discovery_audit": _binding(STRICT_DISCOVERY_AUDIT), "replay_binding": _binding(REPLAY_BINDING), "resume_preflight": _binding(RESUME_PREFLIGHT), "resume_authorization": _binding(RESUME_AUTHORIZATION), "gate_status": "pass_city_u500_r14_v14_discovery_completion_resume_authority"}
    registry["c3_source_binding"] = c3_binding
    registry["city_only_c3_u500_r14_v14_first_block"] = record
    registry["active_c3_execution"] = {"id": "city_u500_r14_v14_forced_actions_resume_authorized", "record": "city_only_c3_u500_r14_v14_first_block", "status": record["status"], "discovery": record["discovery"], "strict_discovery_audit": record["strict_discovery_audit"], "resume_forced_actions_preflight": record["resume_forced_actions_preflight"], "resume_forced_actions_authorization": record["resume_forced_actions_authorization"], "claim_boundary": record["claim_boundary"]}
    permission = dict(registry.get("current_permission") or {})
    permission.update({"c3_r14_v14_first_block_allowed": False, "c3_r14_v14_forced_actions_resume_allowed": True, "c3_collection_allowed": False, "formal_training_allowed": False, "c4_allowed": False, "c5_allowed": False, "validation64_allowed": False, "blind128_allowed": False, "c3_reason": "R14 discovery passed strict lineage and is consumed. Exactly its four forced actions may execute once under the resume authorization; no discovery rerun, second seed, collection, or training is allowed."})
    registry["current_permission"] = permission
    _atomic_json(REGISTRY, registry)
    status_sources = dict(status.get("sources") or {})
    status_sources.update({"experiment_registry": _binding(REGISTRY), "city_u500_r14_v14_discovery": _binding(DISCOVERY), "city_u500_r14_v14_strict_discovery_audit": _binding(STRICT_DISCOVERY_AUDIT), "city_u500_r14_v14_replay_binding": _binding(REPLAY_BINDING), "city_u500_r14_v14_resume_forced_actions_preflight": _binding(RESUME_PREFLIGHT), "city_u500_r14_v14_resume_forced_actions_authorization": _binding(RESUME_AUTHORIZATION)})
    status["sources"] = status_sources
    status["current_permission"] = permission
    status["active_c3_execution"] = registry["active_c3_execution"]
    status_binding = dict(status.get("c3_source_binding") or {})
    status_binding.update({"current_code": code, "city_u500_r14_v14_first_block": c3_binding["city_u500_r14_v14_first_block"], "registry_sha256": _sha(REGISTRY), "gate_status": "pass_c3_current_executor_source_binding", "isaac_started": False, "long_rollout_started": False})
    status["c3_source_binding"] = status_binding
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {"status": R14_RESUME_STAGE, "evidence": "R14 discovery strict audit passed; only four forced replays from the frozen CandidateSet are authorized.", "next_gate": "action00_then_actions01_02_then_action03"}
    stages["city_u500_r14_v14_first_block"] = {"status": "discovery_completed_resume_forced_actions_authorized", "job_id": R14_JOB, "next_gate": "strict_default_label_before_nondefault_actions"}
    status["stage_status"] = stages
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, "# T32 Current Status\n\nR13 remains immutable City-only U500 transfer evidence with insufficient stable opportunity headroom. R14 V14 discovery for `RIVERMARK_CITY/2026079725/G0T1` completed once, passed strict lineage/runtime-opportunity/safety/no-leakage checks, and froze a V14 four-role CandidateSet. Exactly four replay-from-episode-start forced actions from this same decision are authorized under a new resume preflight: default, diffusion opportunity, descriptor opportunity, and F9 diagnostic. No discovery rerun, second seed, collection, C3 training, RL/QD claim, validation or blind execution is authorized.\n")
    report = {"schema": "md_qd_swarm_t32_city_u500_r14_v14_discovery_completion_authority_reconciliation_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "registry": _binding(REGISTRY), "status": _binding(STATUS), "status_markdown": _binding(STATUS_MD), "discovery": _binding(DISCOVERY), "strict_discovery_audit": _binding(STRICT_DISCOVERY_AUDIT), "replay_binding": _binding(REPLAY_BINDING), "resume_preflight": _binding(RESUME_PREFLIGHT), "resume_authorization": _binding(RESUME_AUTHORIZATION), "current_code": code, "gate_status": "pass_city_u500_r14_v14_discovery_completion_resume_authority", "isaac_started": False, "long_rollout_started": False, "claim_boundary": record["claim_boundary"]}
    _atomic_json(output.resolve(), report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--discovery-complete", action="store_true")
    args = parser.parse_args()
    try:
        report = reconcile_discovery_completion(args.output.resolve()) if args.discovery_complete else reconcile(args.output.resolve())
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"gate_status": report["gate_status"], "output": str(args.output.resolve())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
