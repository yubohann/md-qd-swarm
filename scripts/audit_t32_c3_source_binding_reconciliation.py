#!/usr/bin/env python3
"""Fail-closed C3 historical-pilot/current-code source-binding reconciliation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS_JSON = PLAN / "CURRENT_STATUS.json"
STATUS_MD = PLAN / "CURRENT_STATUS.md"
PILOT_ROOT = ROOT / "paper_notes" / "t32_c3_collection_pilot_l0_seed2026079400_20260713_r15"
CANONICAL_DISPATCH = PILOT_ROOT / "c3_collection_dispatch_manifest.json"
CANONICAL_EXECUTOR_SMOKE = PILOT_ROOT / "c3_collection_executor_contract_smoke_v4.json"
CANONICAL_PILOT_AUDIT = PILOT_ROOT / "c3_bounded_paired_pilot_audit.json"
DEFAULT_OUTPUT = ROOT / "debug" / "c3_source_binding_reconciliation_20260713" / "c3_source_binding_reconciliation_audit.json"
PRE_RECONCILIATION_SNAPSHOT = DEFAULT_OUTPUT.parent / "pre_reconciliation_source_binding_snapshot.json"

C3_CODE = {
    "c3_candidate_discovery_runner": ROOT / "scripts" / "run_t32_c3_candidate_discovery.py",
    "c3_forced_return_runner": ROOT / "scripts" / "run_t32_c3_forced_return_label.py",
    "c3_collection_dispatch_builder": ROOT / "scripts" / "build_t32_c3_collection_dispatch_manifest.py",
    "c3_bounded_paired_pilot_auditor": ROOT / "scripts" / "audit_t32_c3_bounded_paired_pilot.py",
    "c3_bounded_paired_pilot_audit_contract_smoke": ROOT / "scripts" / "smoke_t32_c3_bounded_paired_pilot_audit.py",
    "c3_collection_executor_smoke": ROOT / "scripts" / "smoke_t32_c3_collection_executor.py",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _source(path: Path) -> dict[str, Any]:
    return {"path": _rel(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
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


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def _current_code() -> dict[str, dict[str, Any]]:
    return {name: _source(path) for name, path in C3_CODE.items()}


def _historical_binding() -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    dispatch = _read(CANONICAL_DISPATCH)
    executor_smoke = _read(CANONICAL_EXECUTOR_SMOKE)
    pilot_audit = _read(CANONICAL_PILOT_AUDIT)
    runtime = dict(dispatch.get("runtime") or {})
    smoke_hashes = dict(executor_smoke.get("source_hashes") or {})
    expected = {
        "c3_candidate_discovery_runner": str(dict(runtime.get("candidate_discovery_runner") or {}).get("sha256") or ""),
        "c3_forced_return_runner": str(dict(runtime.get("forced_return_runner") or {}).get("sha256") or ""),
        "c3_collection_dispatch_builder": str(smoke_hashes.get("dispatch_builder") or ""),
        "c3_bounded_paired_pilot_auditor": str(dict(pilot_audit.get("entrypoint") or {}).get("sha256") or ""),
    }
    for name, historical_hash in expected.items():
        if not historical_hash:
            errors.append(f"canonical historical binding missing {name}")
    return {
        "canonical_dispatch_manifest": _source(CANONICAL_DISPATCH),
        "canonical_executor_smoke": _source(CANONICAL_EXECUTOR_SMOKE),
        "canonical_paired_pilot_audit": _source(CANONICAL_PILOT_AUDIT),
        "canonical_dispatch_payload_sha256": dispatch.get("payload_sha256"),
        "historical_runner_hashes": expected,
        "historical_current_boundary": "historical_pilot_bindings_are_execution_facts_not_retroactive_current_code_claims",
        "canonical_pilot_gate": pilot_audit.get("gate_status"),
        "canonical_pilot_next_gate": pilot_audit.get("next_gate"),
    }, errors


def _relationship(historical: dict[str, Any], current: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for name, historical_hash in dict(historical.get("historical_runner_hashes") or {}).items():
        current_hash = str(dict(current.get(name) or {}).get("sha256") or "")
        rows[name] = {
            "historical_sha256": historical_hash,
            "current_sha256": current_hash,
            "relationship": (
                "same_hash_at_reconciliation_not_retroactive"
                if historical_hash == current_hash
                else "distinct_historical_and_current_code"
            ),
        }
    return rows


def apply_registry() -> dict[str, Any]:
    registry = _read(REGISTRY)
    current = _current_code()
    historical, errors = _historical_binding()
    if errors:
        raise ValueError("; ".join(errors))
    _write_json(
        PRE_RECONCILIATION_SNAPSHOT,
        {
            "schema": "md_qd_swarm_t32_c3_source_binding_pre_reconciliation_snapshot_v1",
            "captured_utc": datetime.now(timezone.utc).isoformat(),
            "registry_before": _source(REGISTRY),
            "status_before": _source(STATUS_JSON),
            "registry_frozen_code_before": {
                name: dict((registry.get("frozen_code") or {}).get(name) or {})
                for name in C3_CODE
            },
            "registry_active_train_side_code_before": {
                name: dict((registry.get("active_train_side_code") or {}).get(name) or {})
                for name in C3_CODE
            },
            "actual_current_code_at_capture": current,
            "finding": "registry declarations were compared to raw on-disk bytes before any authority update",
            "isaac_started": False,
        },
    )
    registry.setdefault("frozen_code", {}).update(current)
    registry.setdefault("active_train_side_code", {}).update(current)
    registry["c3_source_binding"] = {
        "schema": "md_qd_swarm_t32_c3_source_binding_v1",
        "current_code": current,
        "historical_pilot_binding": historical,
        "historical_current_relation": _relationship(historical, current),
        "historical_current_boundary": historical["historical_current_boundary"],
        "current_executor_status": "requires_fresh_cpu_smoke_and_authority_audits",
        "claim_boundary": (
            "This updates current-code authority only. The canonical L0/seed2026079400 pilot remains "
            "bound to its historical dispatch/audit inputs and is not claimed to have executed later code."
        ),
    }
    c3 = registry.setdefault("c3_development", {})
    c3["current_source_binding"] = {
        "registry_key": "c3_source_binding",
        "historical_pilot_status": "runtime_opportunity_scientific_negative_preserved",
        "current_executor_status": "requires_fresh_cpu_smoke_and_authority_audits",
        "does_not_authorize": ["Isaac rollout", "full C3 collection", "C3 training", "C4", "C5", "validation64", "blind128"],
    }
    _write_json(REGISTRY, registry)
    return {"registry": _source(REGISTRY), "current_code": current}


def _validate_executor_smoke(path: Path) -> dict[str, Any]:
    smoke = _read(path)
    current = _current_code()
    hashes = dict(smoke.get("source_hashes") or {})
    required = {
        "candidate_discovery_runner": current["c3_candidate_discovery_runner"]["sha256"],
        "forced_return_runner": current["c3_forced_return_runner"]["sha256"],
        "dispatch_builder": current["c3_collection_dispatch_builder"]["sha256"],
        "experiment_registry": _sha(REGISTRY),
    }
    if (
        smoke.get("schema") != "md_qd_swarm_t32_c3_collection_executor_contract_smoke_v1"
        or smoke.get("passed") is not True
        or smoke.get("isaac_started") is not False
        or smoke.get("long_rollout_started") is not False
        or any(hashes.get(name) != value for name, value in required.items())
    ):
        raise ValueError(f"current executor smoke is not source-bound: {path}")
    return _source(path)


def finalize_registry(executor_smoke: Path) -> dict[str, Any]:
    _validate_executor_smoke(executor_smoke.resolve())
    registry = _read(REGISTRY)
    binding = dict(registry.get("c3_source_binding") or {})
    if dict(binding.get("current_code") or {}) != _current_code():
        raise ValueError("registry current C3 code changed before source-binding finalization")
    binding["current_executor_status"] = "pass_c3_current_executor_source_binding"
    registry["c3_source_binding"] = binding
    c3 = registry.setdefault("c3_development", {})
    current_binding = dict(c3.get("current_source_binding") or {})
    current_binding["current_executor_status"] = "pass_c3_current_executor_source_binding"
    c3["current_source_binding"] = current_binding
    _write_json(REGISTRY, registry)
    return {"registry": _source(REGISTRY)}


def apply_status(executor_smoke: Path) -> dict[str, Any]:
    executor_smoke = executor_smoke.resolve()
    smoke_source = _validate_executor_smoke(executor_smoke)
    status = _read(STATUS_JSON)
    current = _current_code()
    historical, errors = _historical_binding()
    if errors:
        raise ValueError("; ".join(errors))
    status["c3_source_binding"] = {
        "schema": "md_qd_swarm_t32_c3_source_binding_status_v1",
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass_c3_current_executor_source_binding",
        "registry_sha256": _sha(REGISTRY),
        "current_code": current,
        "current_executor_cpu_smoke": smoke_source,
        "historical_pilot_binding": historical,
        "historical_current_relation": _relationship(historical, current),
        "isaac_started": False,
        "long_rollout_started": False,
        "historical_current_boundary": historical["historical_current_boundary"],
        "claim_boundary": (
            "Current C3 executor source binding is CPU-only and does not change the historical pilot's "
            "execution facts. It does not repair the runtime-opportunity failure or authorize a rollout, "
            "full C3 collection/training, C4/C5, validation64, or blind128."
        ),
    }
    status.setdefault("preregistration_status", {})["registry_sha256"] = _sha(REGISTRY)
    sources = status.setdefault("sources", {})
    sources["experiment_registry"] = {"exists": True, **_source(REGISTRY), "modified_utc": datetime.fromtimestamp(REGISTRY.stat().st_mtime, timezone.utc).isoformat()}
    sources["c3_collection_executor_contract_smoke"] = {"exists": True, **smoke_source, "modified_utc": datetime.fromtimestamp(executor_smoke.stat().st_mtime, timezone.utc).isoformat(), "optional_pending": False, "pending_reason": None}
    sources["c3_historical_pilot_dispatch"] = {"exists": True, **_source(CANONICAL_DISPATCH), "modified_utc": datetime.fromtimestamp(CANONICAL_DISPATCH.stat().st_mtime, timezone.utc).isoformat()}
    sources["c3_historical_executor_smoke"] = {"exists": True, **_source(CANONICAL_EXECUTOR_SMOKE), "modified_utc": datetime.fromtimestamp(CANONICAL_EXECUTOR_SMOKE.stat().st_mtime, timezone.utc).isoformat()}
    stage = status.setdefault("stage_status", {}).setdefault("return_supervised_training", {})
    reason = str(stage.get("reason") or "")
    suffix = " Current executor code is source-bound by a fresh CPU-only reconciliation; this preserves the runtime-opportunity scientific-negative gate."
    if suffix.strip() not in reason:
        stage["reason"] = reason.rstrip() + suffix
    status["one_sentence_status"] = (
        "The canonical L0/seed2026079400 G0T1/G1T1 C3 paired pilot remains a historically bound "
        "runtime-opportunity scientific negative: eight strict labels were valid but all returns were 0.0. "
        "Current C3 executor sources are CPU-only source-bound; this neither alters the pilot nor authorizes "
        "full C3 collection/training, C4/C5, validation64, or blind128."
    )
    _write_json(STATUS_JSON, status)
    _update_markdown(status, smoke_source, current, historical)
    return {"status_json": _source(STATUS_JSON), "status_markdown": _source(STATUS_MD)}


def _update_markdown(status: dict[str, Any], smoke_source: dict[str, Any], current: dict[str, dict[str, Any]], historical: dict[str, Any]) -> None:
    text = STATUS_MD.read_text(encoding="utf-8-sig")
    updated = datetime.now(timezone.utc).isoformat()
    text = re.sub(r"Updated \(UTC\): `[^`]+`", f"Updated (UTC): `{updated}`", text, count=1)
    text = re.sub(
        r"(?s)(## One-sentence conclusion\n\n).*?(\n\n## Latest static-artifact interpretation)",
        r"\1" + status["one_sentence_status"] + r"\2",
        text,
        count=1,
    )
    smoke_line = f"- `c3_collection_executor_contract_smoke`: `{smoke_source['path']}` / `{smoke_source['sha256']}`"
    text = re.sub(r"(?m)^- `c3_collection_executor_contract_smoke`:.*$", smoke_line, text, count=1)
    text = re.sub(
        r"(?m)^- `experiment_registry`:.*$",
        f"- `experiment_registry`: `T32_SPLIT_PLANS_2026-07-07/EXPERIMENT_REGISTRY.yaml` / `{_sha(REGISTRY)}`",
        text,
        count=1,
    )
    text = re.sub(r"\n## C3 Source-Binding Reconciliation\n.*\Z", "\n", text)
    current_rows = "\n".join(
        f"- `{name}`: `{row['sha256']}`" for name, row in current.items()
    )
    historical_rows = "\n".join(
        f"- `{name}`: historical `{row['historical_sha256']}`, current `{row['current_sha256']}` ({row['relationship']})"
        for name, row in _relationship(historical, current).items()
    )
    text += (
        "\n## C3 Source-Binding Reconciliation\n\n"
        "- current executor binding: `pass_c3_current_executor_source_binding` (CPU-only; `isaac_started=false`)\n"
        f"- current executor smoke: `{smoke_source['path']}` / `{smoke_source['sha256']}`\n"
        f"- canonical historical dispatch: `{historical['canonical_dispatch_manifest']['path']}` / `{historical['canonical_dispatch_manifest']['sha256']}`\n"
        f"- canonical historical executor smoke: `{historical['canonical_executor_smoke']['path']}` / `{historical['canonical_executor_smoke']['sha256']}`\n"
        "- boundary: historical pilot bindings remain execution facts; no later source change is back-propagated as a pilot fact.\n\n"
        "Current code hashes:\n" + current_rows + "\n\nHistorical/current comparison:\n" + historical_rows + "\n"
    )
    _write_text(STATUS_MD, text)


def audit() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(check_id: str, passed: bool, evidence: Any) -> None:
        checks.append({"id": check_id, "passed": bool(passed), "evidence": evidence})

    inputs = {
        "candidate_discovery_runner": _source(C3_CODE["c3_candidate_discovery_runner"]),
        "forced_return_runner": _source(C3_CODE["c3_forced_return_runner"]),
        "dispatch_builder": _source(C3_CODE["c3_collection_dispatch_builder"]),
        "paired_pilot_auditor": _source(C3_CODE["c3_bounded_paired_pilot_auditor"]),
        "paired_pilot_audit_smoke": _source(C3_CODE["c3_bounded_paired_pilot_audit_contract_smoke"]),
        "executor_smoke_script": _source(C3_CODE["c3_collection_executor_smoke"]),
        "canonical_dispatch_manifest": _source(CANONICAL_DISPATCH),
        "experiment_registry": _source(REGISTRY),
        "current_status_json": _source(STATUS_JSON),
        "current_status_markdown": _source(STATUS_MD),
    }
    current = _current_code()
    historical, historical_errors = _historical_binding()
    registry = _read(REGISTRY)
    status = _read(STATUS_JSON)
    registry_binding = dict(registry.get("c3_source_binding") or {})
    registry_current = dict(registry_binding.get("current_code") or {})
    status_binding = dict(status.get("c3_source_binding") or {})
    status_current = dict(status_binding.get("current_code") or {})
    mapping_ok = all(registry_current.get(name) == row and status_current.get(name) == row for name, row in current.items())
    check("current_code_declared_hashes_match_raw_bytes", mapping_ok, {"current": current, "registry": registry_current, "status": status_current})
    historical_relation = _relationship(historical, current)
    historical_ok = not historical_errors and all(
        row["relationship"] == "same_hash_at_reconciliation_not_retroactive"
        for row in historical_relation.values()
    )
    check("historical_pilot_binding_is_explicit_and_unchanged", historical_ok, {"historical": historical, "relation": historical_relation, "errors": historical_errors})
    status_sources = dict(status.get("sources") or {})
    executor_smoke_source = dict(status_sources.get("c3_collection_executor_contract_smoke") or {})
    executor_smoke_path = _resolve(str(executor_smoke_source.get("path") or ""))
    executor_smoke = _read(executor_smoke_path) if executor_smoke_path.is_file() else {}
    executor_hashes = dict(executor_smoke.get("source_hashes") or {})
    smoke_ok = (
        executor_smoke_path.is_file()
        and str(executor_smoke_source.get("sha256") or "") == _sha(executor_smoke_path)
        and executor_smoke.get("passed") is True
        and executor_smoke.get("isaac_started") is False
        and executor_smoke.get("long_rollout_started") is False
        and executor_hashes.get("candidate_discovery_runner") == current["c3_candidate_discovery_runner"]["sha256"]
        and executor_hashes.get("forced_return_runner") == current["c3_forced_return_runner"]["sha256"]
        and executor_hashes.get("dispatch_builder") == current["c3_collection_dispatch_builder"]["sha256"]
        and executor_hashes.get("experiment_registry") == _sha(REGISTRY)
    )
    check("fresh_cpu_executor_smoke_source_bound", smoke_ok, {"source": executor_smoke_source, "source_hashes": executor_hashes})
    status_ok = (
        status_binding.get("gate_status") == "pass_c3_current_executor_source_binding"
        and status_binding.get("isaac_started") is False
        and status_binding.get("long_rollout_started") is False
        and status_binding.get("registry_sha256") == _sha(REGISTRY)
        and dict(status.get("stage_status") or {}).get("return_supervised_training", {}).get("status")
        == "blocked_bounded_c3_pilot_runtime_opportunity_failure"
    )
    check("status_preserves_runtime_negative_and_current_source_binding", status_ok, status_binding)
    audit_coverage = {
        "active_authority_consistency": _source(ROOT / "scripts" / "audit_t32_active_authority_consistency.py"),
        "active_plan_contract": _source(ROOT / "scripts" / "audit_t32_active_plan_contract.py"),
        "required_current_runner_keys": list(C3_CODE),
    }
    coverage_text = (ROOT / "scripts" / "audit_t32_active_authority_consistency.py").read_text(encoding="utf-8")
    coverage_ok = all(name in coverage_text for name in C3_CODE)
    check("auditors_cover_all_current_c3_runner_hashes", coverage_ok, audit_coverage)
    pre_snapshot = _read(PRE_RECONCILIATION_SNAPSHOT) if PRE_RECONCILIATION_SNAPSHOT.is_file() else {}
    pre_frozen = dict(pre_snapshot.get("registry_frozen_code_before") or {})
    pre_active = dict(pre_snapshot.get("registry_active_train_side_code_before") or {})
    pre_drifted = [
        name
        for name, row in current.items()
        if dict(pre_frozen.get(name) or {}).get("sha256") not in {None, row["sha256"]}
        or dict(pre_active.get(name) or {}).get("sha256") not in {None, row["sha256"]}
    ]
    failed = [row["id"] for row in checks if not row["passed"]]
    return {
        "schema": "md_qd_swarm_t32_c3_source_binding_reconciliation_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "passed": not failed,
        "gate_status": "pass_c3_current_executor_source_binding" if not failed else "fail_c3_current_executor_source_binding",
        "failed_checks": failed,
        "actual_file_hashes": inputs,
        "canonical_dispatch_binding": historical,
        "registry_current_code_declaration": registry_current,
        "status_current_code_declaration": status_current,
        "historical_current_relation": historical_relation,
        "pre_reconciliation_snapshot": _source(PRE_RECONCILIATION_SNAPSHOT) if PRE_RECONCILIATION_SNAPSHOT.is_file() else None,
        "reconciliation_root_cause": {
            "source": "pre_reconciliation_source_binding_snapshot",
            "drifted_registry_entries_before_reconciliation": pre_drifted,
            "finding": "registry declarations were stale while canonical pilot source bindings already matched the current discovery/forced/builder files; no canonical pilot artifact was rewritten.",
        },
        "auditor_coverage": audit_coverage,
        "execution_proof": {"isaac_started": False, "long_rollout_started": False, "training_started": False, "full_collection_started": False, "validation64_started": False, "blind128_started": False},
        "checks": checks,
        "claim_boundary": "Source-binding reconciliation only. It preserves the canonical runtime-opportunity negative and supplies no Isaac, training, collection, C4/C5, validation, blind, RL, QD, or performance evidence.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply-registry", action="store_true")
    parser.add_argument("--finalize-registry", action="store_true")
    parser.add_argument("--apply-status", action="store_true")
    parser.add_argument("--executor-smoke", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.apply_registry:
        print(json.dumps(apply_registry(), indent=2))
    if args.finalize_registry:
        if args.executor_smoke is None:
            raise ValueError("--finalize-registry requires --executor-smoke")
        print(json.dumps(finalize_registry(args.executor_smoke), indent=2))
    if args.apply_status:
        if args.executor_smoke is None:
            raise ValueError("--apply-status requires --executor-smoke")
        print(json.dumps(apply_status(args.executor_smoke), indent=2))
    report = audit()
    _write_json(args.output.resolve(), report)
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": report["gate_status"], "failed_checks": report["failed_checks"]}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
