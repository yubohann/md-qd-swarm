#!/usr/bin/env python3
"""Audit and publish the completed r7 City G1T1 four-action forced slate."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
REGISTRY, STATUS, STATUS_MD = PLAN / "EXPERIMENT_REGISTRY.yaml", PLAN / "CURRENT_STATUS.json", PLAN / "CURRENT_STATUS.md"
AUTHORITY, ACTIVE_INDEX = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json", PLAN / "ACTIVE_PLAN_SET_2026-07-12" / "00_INDEX_AND_AUTHORITY.md"
OUT = ROOT / "paper_notes" / "t32_city_only_c3_r7_g1t1_discovery_v2_20260714"
JOB = OUT / "runs" / "seed2026079701" / "g1t1"
DISCOVERY = JOB / "c3_candidate_discovery_result.json"
DISCOVERY_STRICT = OUT / "c3_g1t1_discovery_strict_lineage_audit_v2.json"
DEBUG = ROOT / "debug" / "t32_systemic_audit_20260713"
AUDIT = DEBUG / "city_only_c3_r7_g1t1_four_action_slate_audit_v1.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"missing artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name); json.dump(payload, stream, ensure_ascii=True, indent=2, sort_keys=True); stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path); temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    body = json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n"; temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name); stream.write(body); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path); temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_text(path: Path, text: str) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name); stream.write(text); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path); temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    if AUDIT.exists():
        raise SystemExit(f"immutable slate audit already exists: {AUDIT}")
    registry, status = _read(REGISTRY), _read(STATUS)
    if dict(status.get("stage_status") or {}).get("return_supervised_training", {}).get("status") != "city_only_r7_g1t1_action03_f9_hard_negative_forced_completed":
        raise SystemExit("G1 action_03 completion is not the active predecessor")
    discovery, discovery_strict = _read(DISCOVERY), _read(DISCOVERY_STRICT)
    rows = [dict(row) for row in list(discovery.get("selected_actions") or [])]
    expected_roles = ["heuristic_default", "runtime_opportunity", "runtime_opportunity", "f9_hard_negative"]
    actions: list[dict[str, Any]] = []
    checks: dict[str, bool] = {
        "discovery_strict": discovery_strict.get("gate_status") == "pass_city_only_c3_r7_g1t1_discovery_strict_lineage_and_runtime_opportunity",
        "four_roles": [row.get("role") for row in rows] == expected_roles,
    }
    for index, row in enumerate(rows):
        tag = f"action{index:02d}"
        result = JOB / "forced_returns" / f"action_{index:02d}" / "c3_forced_return_result.json"
        label = JOB / "forced_returns" / f"action_{index:02d}" / "c3_closed_loop_label.json"
        strict = DEBUG / f"city_only_c3_r7_g1t1_{tag}_{'strict_forced_audit_v1.json' if index == 0 else 'strict_forced_audit_v1.json'}"
        completion = DEBUG / f"city_only_c3_r7_g1t1_{tag}_completion_v1.json"
        result_payload, label_payload, strict_payload, completion_payload = _read(result), _read(label), _read(strict), _read(completion)
        role = str(row.get("role") or "")
        expected_gate = f"pass_city_only_c3_r7_g1t1_{tag}_{'default_forced_return' if index == 0 else 'forced_return'}"
        expected_completion = f"pass_city_only_c3_r7_g1t1_{tag}_{'default_forced_completed' if index == 0 else 'forced_completed'}"
        checks[f"{tag}_strict"] = (
            result_payload.get("status") == "pass_c3_forced_return"
            and strict_payload.get("gate_status") == expected_gate
            and completion_payload.get("gate_status") == expected_completion
            and label_payload.get("closed_loop_label_training_eligible") is True
            and label_payload.get("route_executed") is True
            and label_payload.get("hidden_leakage") is False
            and float(dict(label_payload.get("return_weights") or {}).get("qd_score", -1.0)) == 0.0
            and float(dict(label_payload.get("return_weights") or {}).get("duplicate_coverage", -1.0)) == 0.0
        )
        actions.append({
            "index": index, "role": role, "action_id": result_payload.get("candidate_action_id"),
            "forced_result": _binding(result), "closed_loop_label": _binding(label),
            "strict_audit": _binding(strict), "completion": _binding(completion),
            "confirmed_u120": dict(result_payload.get("rollout_metrics") or {}).get("confirmed@U120"),
            "aurc_confirmed": dict(result_payload.get("rollout_metrics") or {}).get("AURC-confirmed"),
            "realized_return_delta_vs_default": float(label_payload.get("score", 0.0)),
        })
    identity_pairs = [(row["forced_result"], _read(Path(str(row["forced_result"]["path"])))) for row in actions]
    checks["same_candidate_set_public_state"] = all(
        result.get("candidate_set_hash") == discovery.get("decision", {}).get("candidate_set_hash")
        and result.get("public_state_hash") == discovery.get("decision", {}).get("public_state_hash")
        for _, result in identity_pairs
    )
    f9_result = _read(Path(str(actions[3]["forced_result"]["path"])))
    f9_label = _read(Path(str(actions[3]["closed_loop_label"]["path"])))
    checks["f9_excluded_from_actor_and_return"] = (
        f9_result.get("f9_stratum", {}).get("weight_in_actor_features") == 0.0
        and float(dict(f9_label.get("return_weights") or {}).get("qd_score", -1.0)) == 0.0
    )
    scores = [float(row["realized_return_delta_vs_default"]) for row in actions]
    checks["nondefault_return_difference_observed"] = any(abs(score) > 0.0 for score in scores[1:])
    passed = all(checks.values())
    payload = {
        "schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_four_action_slate_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "discovery": _binding(DISCOVERY), "discovery_strict_audit": _binding(DISCOVERY_STRICT),
        "actions": actions, "checks": checks, "strict_execution_and_label_chain_pass": all(value for key, value in checks.items() if key != "nondefault_return_difference_observed"),
        "nondefault_return_difference_observed": checks["nondefault_return_difference_observed"],
        "within_city_only": True, "map_disjoint": False, "isaac_started": False, "long_rollout_started": False,
        "gate_status": "pass_city_only_c3_r7_g1t1_four_action_forced_slate" if passed else "fail_city_only_c3_r7_g1t1_four_action_forced_slate",
        "next_gate": "collection_scale_review_cpu_only" if passed else "preserve_negative_or_execution_failure",
        "claim_boundary": "Completed City-only G1T1 forced-return slate only. It is not full collection, C3 training, RL, QD, validation, blind, map-disjoint, or generalization evidence.",
    }
    _write_new(AUDIT, payload)
    if not passed:
        print(json.dumps({"audit": _binding(AUDIT), "gate_status": payload["gate_status"], "failed_checks": [key for key, value in checks.items() if not value]}, indent=2)); return 2
    permission = dict(registry.get("current_permission") or {}); permission.update({"city_only_c3_r7_seed2026079701_g1t1_action03_forced_allowed_after_preflight": False, "city_only_c3_r7_seed2026079701_g1t1_allowed": False, "city_only_c3_r7_second_seed_allowed": False, "c3_collection_allowed": False, "formal_training_allowed": False, "c4_allowed": False, "c5_allowed": False, "validation64_allowed": False, "blind128_allowed": False, "c3_reason": "The r7 G1T1 four-action City-only slate passed strict lineage, safety and return-label checks. It admits collection-scale review only; no collection rollout or training is authorized."})
    registry["city_only_c3_r7_g1t1_four_action_slate_v1"] = {"status": "passed_four_action_slate_collection_scale_review_required", "within_city_only": True, "map_disjoint": False, "slate_audit": _binding(AUDIT), "permissions": {"collection_scale_review": True, "collection": False, "c3_training": False, "c4": False, "c5": False, "validation64": False, "blind128": False}, "claim_boundary": payload["claim_boundary"]}; registry["current_permission"] = permission
    binding = dict(registry.get("c3_source_binding") or {}); binding["city_only_r7_g1t1_four_action_slate"] = _binding(AUDIT); registry["c3_source_binding"] = binding
    authority = dict(registry.get("authority") or {}); authority.update({"active_document_authority": _binding(AUTHORITY), "active_execution_authority": _binding(ACTIVE_INDEX)}); registry["authority"] = authority; _atomic_json(REGISTRY, registry)
    sources = dict(status.get("sources") or {}); sources.update({"experiment_registry": _binding(REGISTRY), "city_only_c3_r7_g1t1_four_action_slate_audit": _binding(AUDIT)}); status["sources"] = sources; status["current_permission"] = permission
    status_binding = dict(status.get("c3_source_binding") or {}); status_binding["registry_sha256"] = _sha(REGISTRY); status_binding["city_only_r7_g1t1_four_action_slate"] = _binding(AUDIT); status["c3_source_binding"] = status_binding
    stages = dict(status.get("stage_status") or {}); stages["return_supervised_training"] = {"status": "city_only_r7_g1t1_four_action_slate_passed_collection_scale_review_required", "reason": "All G1T1 fixed slate actions have strict City-only labels and non-default/default return variation. Only collection-scale review is admitted; collection rollout and training remain closed."}; status["stage_status"] = stages; status["one_sentence_status"] = "r7 City G1T1 four-action strict forced-return slate passed; collection-scale review is required before any collection rollout."; status["next_actions"] = ["Construct and audit City-only collection-scale review; do not launch collection or training until its separate gate passes."]; status["updated_utc"] = datetime.now(timezone.utc).isoformat(); _atomic_json(STATUS, status); _atomic_text(STATUS_MD, "# T32 Current Status\n\nr7 `RIVERMARK_CITY`/G1T1 completed its four-action strict City-only forced-return slate. This admits collection-scale review only; it does not authorize collection rollout, C3 training, RL, QD, validation, blind, map-disjoint, or generalization claims.\n")
    print(json.dumps({"audit": _binding(AUDIT), "gate_status": payload["gate_status"], "scores": scores}, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
