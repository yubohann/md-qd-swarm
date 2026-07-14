"""Reconcile completed R13 City/U500 transfer evidence into active authority.

R13 completed its exact 16 forced returns. This reconciler records that
completion and its headroom gate without changing the immutable dispatch,
discovery, forced-return, or strict-label artifacts. It closes all Isaac,
collection, training, C4/C5, validation, and blind permissions.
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
R13_ROOT = ROOT / "debug" / "t32_c3_candidate_contract_r13_20260714"
DISPATCH_ROOT = ROOT / "paper_notes" / "t32_city_only_c3_collection_dispatch_cityslate_20260714_r13_v2_u500"
DISPATCH = DISPATCH_ROOT / "c3_city_u500_r13_transfer_dispatch_manifest.json"
DISPATCH_AUTHORITY = DISPATCH_ROOT / "c3_city_u500_r13_transfer_authority.json"
DISPATCH_RECEIPT = DISPATCH_ROOT / "r13_transfer_dispatch_build_receipt.json"
LEDGER = DISPATCH_ROOT / "C3_RUN_LEDGER.md"
SOURCE_AUDIT = R13_ROOT / "r13_v7_forced_only_continuation_source_binding_audit.json"
WAVE_AUTHORIZATION = R13_ROOT / "r13_v7_forced_only_continuation_wave_authorization.json"
WAVE_COMPLETION = R13_ROOT / "r13_v8_forced_only_continuation_wave" / "r13_forced_only_continuation_completion.json"
DATASET_HEALTH = R13_ROOT / "r13_v10_postwave_dataset_health" / "city_only_c3_dataset_manifest.json"
TRANSFER_GATE = R13_ROOT / "r13_v11_transfer_gate_audit.json"
V14_CANDIDATE_CONTRACT = R13_ROOT / "v14_candidate_contract_cpu_audit.json"
EXPECTED_JOBS = {
    "city_u500_r13_transfer_seed2026079723_g0t1",
    "city_u500_r13_transfer_seed2026079723_g1t1",
    "city_u500_r13_transfer_seed2026079724_g0t1",
    "city_u500_r13_transfer_seed2026079724_g1t1",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file() or path.drive.upper() == "F:":
        raise ValueError(f"required project-local artifact missing or out of scope: {path}")
    try:
        path.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"artifact is outside project root: {path}") from exc
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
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


def _current_code() -> dict[str, dict[str, Any]]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.audit_t32_active_authority_consistency import C3_CURRENT_CODE

    return {name: _binding(path) for name, path in C3_CURRENT_CODE.items()}


def reconcile(output: Path) -> dict[str, Any]:
    dispatch = _read(DISPATCH)
    authorization = _read(WAVE_AUTHORIZATION)
    completion = _read(WAVE_COMPLETION)
    dataset_health = _read(DATASET_HEALTH)
    transfer_gate = _read(TRANSFER_GATE)
    v14_candidate_contract = _read(V14_CANDIDATE_CONTRACT)
    if dispatch.get("schema") != "md_qd_swarm_t32_city_u500_r13_c2_to_c3_transfer_dispatch_v1":
        raise ValueError("R13 dispatch schema mismatch")
    if authorization.get("schema") != "md_qd_swarm_t32_city_u500_r13_forced_only_continuation_authorization_v1":
        raise ValueError("R13 wave authorization schema mismatch")
    if completion.get("schema") != "md_qd_swarm_t32_city_u500_r13_forced_only_continuation_completion_v1":
        raise ValueError("R13 wave completion schema mismatch")
    completed_jobs = {str(row.get("job_id") or "") for row in completion.get("workers") or []}
    if completed_jobs != EXPECTED_JOBS or len(completion.get("workers") or []) != 4:
        raise ValueError("R13 completion does not bind exactly four expected jobs")
    completion_exit_codes = [row.get("returncode") for row in completion.get("workers") or []]
    if any(code is None or int(code) != 0 for code in completion_exit_codes):
        raise ValueError("R13 completion does not have four successful worker exit codes")
    # The immutable R13 completion artifact predates the zero-exit-code fix in
    # the wave manager and therefore records all_workers_passed=false despite
    # four returncode=0 workers.  Preserve that artifact; bind the objective
    # worker evidence and the later strict transfer gate instead.
    legacy_zero_exit_metadata_bug = completion.get("all_workers_passed") is False
    if dataset_health.get("status") != "complete_city_only_c3_transfer_dataset_not_training_eligible" or dataset_health.get("training_input_permission") is not False:
        raise ValueError("R13 dataset health must remain transfer-only")
    if transfer_gate.get("integrity_gate") != "pass_r13_transfer_execution_and_label_integrity":
        raise ValueError("R13 execution/label integrity gate did not pass")
    if transfer_gate.get("headroom_gate") != "fail_r13_c2_to_city_u500_insufficient_stable_opportunity_headroom":
        raise ValueError("this reconciler is only for the observed R13 insufficient-headroom outcome")
    if transfer_gate.get("formal_collection_permission") is not False or transfer_gate.get("training_input_permission") is not False:
        raise ValueError("R13 gate must not authorize collection or training")
    if (
        v14_candidate_contract.get("gate_status") != "pass_city_u500_v14_candidate_contract_cpu_only"
        or dict(v14_candidate_contract.get("checks") or {}).get("isaac_started") is not False
        or dict(v14_candidate_contract.get("checks") or {}).get("runtime_permission") is not False
    ):
        raise ValueError("V14 candidate-contract audit must remain CPU-only and pass")

    registry, status = _read(REGISTRY), _read(STATUS)
    code = _current_code()
    execution = dict(authorization.get("execution") or {})
    r13_record = {
        "schema": "md_qd_swarm_t32_city_u500_r13_postwave_authority_v1",
        "status": "completed_exact_four_block_forced_only_continuation_headroom_insufficient",
        "within_city_only": True,
        "map_disjoint": False,
        "gradient_or_development_data": False,
        "dispatch": _binding(DISPATCH),
        "dispatch_authority": _binding(DISPATCH_AUTHORITY),
        "dispatch_receipt": _binding(DISPATCH_RECEIPT),
        "source_binding_audit": _binding(SOURCE_AUDIT),
        "wave_authorization": _binding(WAVE_AUTHORIZATION),
        "wave_completion": _binding(WAVE_COMPLETION),
        "wave_completion_metadata": {
            "all_workers_passed_field": completion.get("all_workers_passed"),
            "worker_returncodes": completion_exit_codes,
            "legacy_zero_exit_metadata_bug": legacy_zero_exit_metadata_bug,
        },
        "run_ledger": _binding(LEDGER),
        "dataset_health": _binding(DATASET_HEALTH),
        "transfer_gate": _binding(TRANSFER_GATE),
        "v14_candidate_contract_cpu_audit": _binding(V14_CANDIDATE_CONTRACT),
        "execution": execution,
        "permissions": {
            "isaac_rollout": False,
            "discovery_rerun": False,
            "replacement_seed": False,
            "formal_collection": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
            "validation64": False,
            "blind128": False,
            "cpu_only_candidate_contract_revision": True,
        },
        "claim_boundary": "Completed R13 City-only C2-to-C3 transfer evidence. Strict execution and labels passed, but stable opportunity headroom did not. This is not C3 training, RL, QD, validation, blind, map-disjoint, or generalization evidence.",
    }
    authority = dict(registry.get("authority") or {})
    authority.update({
        "active_document_authority": _binding(AUTHORITY),
        "active_execution_authority": _binding(ACTIVE_INDEX),
        "machine_contract": _binding(MACHINE),
    })
    registry["authority"] = authority
    for section_name in ("frozen_code", "active_train_side_code"):
        section = dict(registry.get(section_name) or {})
        section.update(code)
        registry[section_name] = section
    c3_binding = dict(registry.get("c3_source_binding") or {})
    c3_binding["current_code"] = code
    c3_binding["city_u500_r13_postwave"] = {
        "source_binding_audit": _binding(SOURCE_AUDIT),
        "wave_completion": _binding(WAVE_COMPLETION),
        "transfer_gate": _binding(TRANSFER_GATE),
        "dataset_health": _binding(DATASET_HEALTH),
        "v14_candidate_contract_cpu_audit": _binding(V14_CANDIDATE_CONTRACT),
        "gate_status": transfer_gate["integrity_gate"],
    }
    registry["c3_source_binding"] = c3_binding
    registry["city_only_c3_u500_r13_forced_only_continuation"] = r13_record
    registry["active_c3_execution"] = {
        "id": "city_u500_r13_transfer_gate_complete",
        "record": "city_only_c3_u500_r13_forced_only_continuation",
        "status": r13_record["status"],
        "wave_completion": r13_record["wave_completion"],
        "transfer_gate": r13_record["transfer_gate"],
        "v14_candidate_contract_cpu_audit": r13_record["v14_candidate_contract_cpu_audit"],
        "claim_boundary": r13_record["claim_boundary"],
    }
    permission = dict(registry.get("current_permission") or {})
    permission.update({
        "c3_r13_forced_only_continuation_allowed": False,
        "c3_u500_collection_block_preflight_allowed": False,
        "c3_collection_allowed": False,
        "formal_training_allowed": False,
        "c3_candidate_contract_revision_cpu_only_allowed": True,
        "c4_allowed": False,
        "c5_allowed": False,
        "validation64_allowed": False,
        "blind128_allowed": False,
        "c3_reason": "R13 completed all 16 prebound U500 forced returns with strict execution/label integrity, but only 2/8 rankable opportunities were strictly positive and seed 2026079723 had none. Formal collection and C3 training remain blocked; only CPU-only candidate-contract revision is open.",
    })
    registry["current_permission"] = permission
    _atomic_json(REGISTRY, registry)

    status_sources = dict(status.get("sources") or {})
    status_sources.update({
        "experiment_registry": _binding(REGISTRY),
        "active_document_authority": _binding(AUTHORITY),
        "active_execution_authority": _binding(ACTIVE_INDEX),
        "machine_contract": _binding(MACHINE),
        "city_u500_r13_transfer_dispatch": _binding(DISPATCH),
        "city_u500_r13_transfer_dispatch_authority": _binding(DISPATCH_AUTHORITY),
        "city_u500_r13_forced_only_source_binding_audit": _binding(SOURCE_AUDIT),
        "city_u500_r13_forced_only_wave_authorization": _binding(WAVE_AUTHORIZATION),
        "city_u500_r13_forced_only_wave_completion": _binding(WAVE_COMPLETION),
        "city_u500_r13_run_ledger": _binding(LEDGER),
        "city_u500_r13_dataset_health": _binding(DATASET_HEALTH),
        "city_u500_r13_transfer_gate": _binding(TRANSFER_GATE),
        "city_u500_r13_v14_candidate_contract_cpu_audit": _binding(V14_CANDIDATE_CONTRACT),
    })
    status["sources"] = status_sources
    status["machine_contract_sha256"] = _sha(MACHINE)
    status["current_permission"] = permission
    status["active_c3_execution"] = registry["active_c3_execution"]
    binding = dict(status.get("c3_source_binding") or {})
    binding.update({
        "current_code": code,
        "city_u500_r13_postwave": c3_binding["city_u500_r13_postwave"],
        "registry_sha256": _sha(REGISTRY),
        "gate_status": "pass_c3_current_executor_source_binding",
        "isaac_started": False,
        "long_rollout_started": False,
    })
    status["c3_source_binding"] = binding
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {
        "status": "city_only_u500_r13_transfer_completed_headroom_insufficient",
        "reason": "R13 completed 16/16 strict U500 labels. Transfer integrity passed, but 2/8 rankable opportunities were strictly positive and seed2026079723 had 0/4; see r13_v11_transfer_gate_audit.json. V14 CPU candidate-contract checks pass but authorize no runtime. Formal collection and C3 training are blocked.",
    }
    stages["city_only_clean_episode_g0t1"] = {
        "status": "r13_transfer_completed_cpu_candidate_contract_revision_only",
        "reason": "R13 immutable execution is complete. V14 CPU candidate-contract checks pass, but no replay, replacement seed, collection, or training is authorized.",
    }
    stages["city_u500_r13_forced_only_continuation"] = {
        "status": "completed_headroom_insufficient_formal_collection_blocked",
        "reason": "All 16 prebound forced replays completed with strict integrity. The transfer headroom gate failed, so formal collection is blocked.",
    }
    status["stage_status"] = stages
    status["one_sentence_status"] = "R13 City/U500 transfer execution completed 16/16 strict labels, but stable opportunity headroom was insufficient; V14 is CPU-only and formal collection and C3 training remain blocked."
    status["next_actions"] = [
        "Use only CPU-only evidence to specify and audit a new versioned public candidate contract; do not rerun R13 or launch Isaac.",
        "A future runtime intervention requires fresh train-side seeds, an independent dispatch, pre-registered stop rule, and a new authorization explaining why it is not a retry of R13.",
    ]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(
        STATUS_MD,
        "# T32 Current Status\n\n"
        "R13 `RIVERMARK_CITY` U500 transfer execution completed all 16 prebound forced replays with strict execution, route, safety, and no-leakage labels. The C2-to-C3 transfer headroom gate failed: only 2 of 8 rankable opportunities were strictly positive and seed `2026079723` had none. The result is a candidate-contract scientific negative, not an Isaac execution failure. The V14 public CandidateSet CPU audit passes source-diverse opportunity, public-cost, F9-slot and source-overlap regressions, but is not runtime evidence. Formal collection, C3 training, C4/C5, validation64, and blind128 remain blocked; only CPU-only candidate-contract revision is open.\n",
    )
    report = {
        "schema": "md_qd_swarm_t32_city_u500_r13_postwave_authority_reconciliation_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "registry": _binding(REGISTRY),
        "status": _binding(STATUS),
        "status_markdown": _binding(STATUS_MD),
        "active_document_authority": _binding(AUTHORITY),
        "active_execution_authority": _binding(ACTIVE_INDEX),
        "current_code": code,
        "r13_record": r13_record,
        "gate_status": "pass_city_u500_r13_postwave_authority_reconciliation",
        "claim_boundary": "This records R13 completion and its insufficient-headroom transfer gate. It does not authorize a retry, formal collection, training, RL, QD, validation, or blind evaluation.",
    }
    _atomic_json(output, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    try:
        output.relative_to(ROOT.resolve())
    except ValueError:
        parser.error("--output must be project-local")
    if output.drive.upper() == "F:":
        parser.error("F: is read-only and cannot receive output")
    try:
        report = reconcile(output)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"output": str(output), "gate_status": report["gate_status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
