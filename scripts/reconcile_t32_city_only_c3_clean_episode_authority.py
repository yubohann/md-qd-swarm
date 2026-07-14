"""Publish the V7 City clean-episode discovery authority without touching history."""

from __future__ import annotations

import argparse
import copy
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
V7 = PLAN / "T32_CITY_ONLY_CLEAN_EPISODE_C3_DISCOVERY_AUTHORIZATION_V7_2026-07-13.json"
DISPATCH = ROOT / "paper_notes" / "t32_city_only_c3_g0t1_clean_episode_pilot_20260713_r1" / "c3_city_only_g0t1_clean_episode_dispatch.json"
COMMAND_PLAN = DISPATCH.parent / "runs" / "g0t1" / "c3_candidate_discovery_plan.json"
EXECUTOR_SMOKE = DISPATCH.parent / "smoke" / "c3_city_only_g0t1_clean_episode_executor_smoke.json"
SMOKE_FIELD_AUDIT = DISPATCH.parent / "preflight" / "c3_city_only_g0t1_smoke_field_audit.json"
LONG_PREFLIGHT = DISPATCH.parent / "preflight" / "c3_city_only_g0t1_long_budget_preflight.json"
SOURCE_AUDIT = DISPATCH.parent / "preflight" / "city_only_clean_episode_source_binding_reconciliation.json"

CURRENT_C3 = {
    "c3_candidate_discovery_runner": ROOT / "scripts" / "run_t32_c3_candidate_discovery.py",
    "c3_forced_return_runner": ROOT / "scripts" / "run_t32_c3_forced_return_label.py",
    "c3_collection_dispatch_builder": ROOT / "scripts" / "build_t32_c3_collection_dispatch_manifest.py",
    "c3_bounded_paired_pilot_auditor": ROOT / "scripts" / "audit_t32_c3_bounded_paired_pilot.py",
    "c3_bounded_paired_pilot_audit_contract_smoke": ROOT / "scripts" / "smoke_t32_c3_bounded_paired_pilot_audit.py",
    "c3_collection_executor_smoke": ROOT / "scripts" / "smoke_t32_c3_collection_executor.py",
}
CITY_CODE = {
    "e8g_runner": ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py",
    "single_lane_dispatch_contract": ROOT / "scripts" / "t32_city_only_c3_single_lane_contract.py",
    "dispatch_loader": ROOT / "scripts" / "t32_c3_dispatch_loader.py",
    "executor_smoke": ROOT / "scripts" / "smoke_t32_city_only_c3_g0t1_clean_episode.py",
    "preflight_auditor": ROOT / "scripts" / "audit_t32_city_only_c3_g0t1_clean_episode_preflight.py",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"missing required artifact: {path}")
    return {"path": _rel(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False, dir=path.parent) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=True, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False, dir=path.parent) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _require_pass(path: Path, expected_gate: str) -> dict[str, Any]:
    value = _read(path)
    if value.get("gate_status") != expected_gate:
        raise ValueError(f"required gate did not pass: {path} -> {value.get('gate_status')}")
    if value.get("isaac_started") is True or value.get("long_rollout_started") is True:
        raise ValueError(f"CPU prelaunch artifact unexpectedly started Isaac: {path}")
    return value


def _current_code() -> dict[str, Any]:
    rows = {name: _binding(path) for name, path in CURRENT_C3.items()}
    rows["city_only_clean_episode"] = {name: _binding(path) for name, path in CITY_CODE.items()}
    return rows


def _validate_inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    authorization = _read(V7)
    dispatch = _read(DISPATCH)
    command = _read(COMMAND_PLAN)
    smoke = _require_pass(EXECUTOR_SMOKE, "pass_city_only_c3_g0t1_clean_episode_executor_smoke")
    _require_pass(SMOKE_FIELD_AUDIT, "pass_city_only_c3_g0t1_smoke_field_audit")
    _require_pass(LONG_PREFLIGHT, "pass_city_only_c3_g0t1_long_budget_preflight")
    if authorization.get("schema") != "md_qd_swarm_t32_city_only_clean_episode_c3_discovery_authorization_v1":
        raise ValueError("V7 authorization schema mismatch")
    if str(dict(authorization["evidence_inputs"]["clean_episode_dispatch"]).get("sha256") or "") != _sha(DISPATCH):
        raise ValueError("V7 dispatch binding is stale")
    if str(dict(command.get("dispatch_manifest") or {}).get("sha256") or "") != _sha(DISPATCH):
        raise ValueError("command-only plan binds another dispatch")
    if command.get("gate_status") != "pass_c3_candidate_discovery_command_only" or command.get("isaac_started") is not False:
        raise ValueError("command-only plan is not a clean CPU pass")
    if str(dispatch.get("payload_sha256") or "") != str(dict(command.get("dispatch_manifest") or {}).get("payload_sha256") or ""):
        raise ValueError("command-only plan payload binding is stale")
    return authorization, dispatch, command, smoke


def _source_audit(authorization: dict[str, Any], dispatch: dict[str, Any], command: dict[str, Any], smoke: dict[str, Any]) -> dict[str, Any]:
    code = _current_code()
    auth_code = dict(authorization.get("current_source_binding") or {})
    checks: dict[str, bool] = {}
    for name, row in auth_code.items():
        path = ROOT / str(dict(row).get("path") or "")
        checks[f"authorization_source_{name}"] = path.is_file() and str(dict(row).get("sha256") or "") == _sha(path)
    checks["dispatch_hash"] = _sha(DISPATCH) == str(dict(authorization["evidence_inputs"]["clean_episode_dispatch"]).get("sha256") or "")
    checks["command_plan_dispatch_hash"] = str(dict(command.get("dispatch_manifest") or {}).get("sha256") or "") == _sha(DISPATCH)
    checks["command_plan_runner_hash"] = str(dict(command.get("entrypoint") or {}).get("sha256") or "") == _sha(CURRENT_C3["c3_candidate_discovery_runner"])
    checks["smoke_current_discovery_hash"] = str(dict(smoke.get("source_hashes") or {}).get("discovery") or "") == _sha(CURRENT_C3["c3_candidate_discovery_runner"])
    checks["smoke_current_forced_hash"] = str(dict(smoke.get("source_hashes") or {}).get("forced") or "") == _sha(CURRENT_C3["c3_forced_return_runner"])
    checks["smoke_current_contract_hash"] = str(dict(smoke.get("source_hashes") or {}).get("contract") or "") == _sha(CITY_CODE["single_lane_dispatch_contract"])
    checks["smoke_current_loader_hash"] = str(dict(smoke.get("source_hashes") or {}).get("loader") or "") == _sha(CITY_CODE["dispatch_loader"])
    checks["blocked_stages_stay_false"] = all(dict(dispatch.get("permissions") or {}).get(name) is False for name in ("full_c3_collection", "c3_training", "c4", "c5", "validation64", "blind128"))
    checks["clean_episode_lifecycle"] = str(dict(dispatch.get("execution_boundary") or {}).get("scene_lifecycle") or "") == "fresh_clean_dynamic_city_episode_per_discovery_or_forced_replay"
    return {
        "schema": "md_qd_swarm_t32_city_only_clean_episode_source_binding_reconciliation_v1",
        "authorization": _binding(V7),
        "dispatch": {**_binding(DISPATCH), "payload_sha256": dispatch.get("payload_sha256")},
        "command_only_plan": _binding(COMMAND_PLAN),
        "executor_smoke": _binding(EXECUTOR_SMOKE),
        "smoke_field_audit": _binding(SMOKE_FIELD_AUDIT),
        "long_budget_preflight": _binding(LONG_PREFLIGHT),
        "current_code": code,
        "checks": checks,
        "passed": all(checks.values()),
        "gate_status": "pass_city_only_clean_episode_current_source_binding" if all(checks.values()) else "fail_city_only_clean_episode_current_source_binding",
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "Current-code and prelaunch binding only. It authorizes neither a forced action nor a C3/RL/QD/validation/blind claim.",
    }


def _status_markdown(registry_sha: str, audit_sha: str) -> str:
    return f"""# T32 Current Status

## Active City Discovery

The immutable self-built L0 pilot remains a runtime-opportunity scientific negative. The completed V10 original-Rivermark-City paired pilot remains within-city bounded forced-return evidence only. Neither artifact is modified or rerun.

V6 completed fresh `RIVERMARK_CITY` target realization for `seed2026079700`/G0 and then closed that target-generation session under a terminal-close receipt. V7 now authorizes exactly one clean-dynamic-episode discovery after its CPU and long-budget gates: `RIVERMARK_CITY`, `G0T1`, seed `2026079700`, U120 x 80 steps/update, one Isaac process, zero forced actions, `legacy_hover_pd`, and isolated output. Static USD, target manifests and the active-E8g adapter remain fixed; dynamic physics, drones and sensors are rebuilt from episode start. This is not a cloned-state oracle.

## Boundaries

No canonical L0 or V10 mutation/rerun. No forced return before strict V7 discovery and a later source-bound preflight. No second seed, collection, C3 training, C4, C5, validation64 or blind128. City evidence is within-city only and is not map-disjoint, cross-map, generalization, RL or QD evidence.

## Gate

`pass_city_only_clean_episode_current_source_binding` binds the V7 authorization, exact dispatch, command-only plan, CPU executor smoke, smoke-field audit and long-budget preflight. It permits only the one discovery described above.

## Sources

- Registry SHA-256: `{registry_sha}`
- V7 source-binding audit SHA-256: `{audit_sha}`
- V7 dispatch: `paper_notes/t32_city_only_c3_g0t1_clean_episode_pilot_20260713_r1/c3_city_only_g0t1_clean_episode_dispatch.json`
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-audit", type=Path, default=SOURCE_AUDIT)
    args = parser.parse_args()
    if args.source_audit.resolve().exists():
        raise ValueError(f"refusing to overwrite immutable source audit: {args.source_audit.resolve()}")
    authorization, dispatch, command, smoke = _validate_inputs()
    audit = _source_audit(authorization, dispatch, command, smoke)
    if audit["passed"] is not True:
        raise ValueError(f"source binding failed: {[key for key, value in audit['checks'].items() if not value]}")
    _atomic_json(args.source_audit.resolve(), audit)

    registry = _read(REGISTRY)
    status = _read(STATUS)
    code = audit["current_code"]
    for container_name in ("frozen_code", "active_train_side_code"):
        container = dict(registry.get(container_name) or {})
        for name in CURRENT_C3:
            container[name] = copy.deepcopy(code[name])
        registry[container_name] = container
    binding = dict(registry.get("c3_source_binding") or {})
    binding["current_code"] = copy.deepcopy(code)
    binding["gate_status"] = "pass_c3_current_executor_source_binding"
    binding["isaac_started"] = False
    binding["city_only_clean_episode"] = {
        "gate_status": audit["gate_status"], "authorization": audit["authorization"],
        "dispatch": audit["dispatch"], "command_only_plan": audit["command_only_plan"],
        "executor_smoke": audit["executor_smoke"], "smoke_field_audit": audit["smoke_field_audit"],
        "long_budget_preflight": audit["long_budget_preflight"], "source_audit": _binding(args.source_audit.resolve()),
        "claim_boundary": audit["claim_boundary"],
    }
    registry["c3_source_binding"] = binding
    authority = dict(registry.get("authority") or {})
    authority["active_document_authority"] = _binding(AUTHORITY)
    authority["active_execution_authority"] = _binding(ACTIVE_INDEX)
    authority["city_only_clean_episode_c3_discovery_authorization"] = _binding(V7)
    registry["authority"] = authority
    permission = dict(registry.get("current_permission") or {})
    permission.update({
        "city_only_clean_episode_g0t1_discovery_allowed_after_long_budget_preflight": True,
        "c3_collection_allowed": False, "formal_training_allowed": False,
        "validation64_allowed": False, "blind128_allowed": False,
        "c3_reason": "V7 authorizes one fresh clean-episode City G0T1/U120 discovery after exact CPU and long-budget gates. It does not authorize forced returns, a second seed, collection, training, C4, C5, validation or blind.",
    })
    registry["current_permission"] = permission
    registry["city_only_clean_episode_g0t1"] = {
        "status": "preflight_passed_one_discovery_authorized",
        "within_city_only": True, "map_disjoint": False,
        "authorization": audit["authorization"], "dispatch": audit["dispatch"],
        "command_only_plan": audit["command_only_plan"], "executor_smoke": audit["executor_smoke"],
        "smoke_field_audit": audit["smoke_field_audit"], "long_budget_preflight": audit["long_budget_preflight"],
        "source_binding_audit": _binding(args.source_audit.resolve()),
        "permissions": {"discovery": True, "forced_returns": False, "collection": False, "training": False, "c4": False, "c5": False, "validation64": False, "blind128": False},
        "claim_boundary": "One City-only clean-episode G0T1 discovery; no C3 training, RL, QD, map-disjoint, validation or blind claim.",
    }
    _atomic_json(REGISTRY, registry)

    status_sources = dict(status.get("sources") or {})
    status_sources["active_document_authority"] = _binding(AUTHORITY)
    status_sources["active_execution_authority"] = _binding(ACTIVE_INDEX)
    status_sources["experiment_registry"] = _binding(REGISTRY)
    status_sources["city_only_clean_episode_c3_discovery_authorization"] = _binding(V7)
    status_sources["city_only_clean_episode_dispatch"] = audit["dispatch"]
    status_sources["city_only_clean_episode_command_only_plan"] = audit["command_only_plan"]
    status_sources["city_only_clean_episode_executor_smoke"] = audit["executor_smoke"]
    status_sources["city_only_clean_episode_smoke_field_audit"] = audit["smoke_field_audit"]
    status_sources["city_only_clean_episode_long_budget_preflight"] = audit["long_budget_preflight"]
    status_sources["city_only_clean_episode_source_binding_audit"] = _binding(args.source_audit.resolve())
    status["sources"] = status_sources
    status_binding = dict(status.get("c3_source_binding") or {})
    status_binding["current_code"] = copy.deepcopy(code)
    status_binding["gate_status"] = "pass_c3_current_executor_source_binding"
    status_binding["isaac_started"] = False
    status_binding["registry_sha256"] = _sha(REGISTRY)
    status_binding["city_only_clean_episode"] = copy.deepcopy(binding["city_only_clean_episode"])
    status["c3_source_binding"] = status_binding
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {
        "status": "city_only_clean_episode_g0t1_discovery_authorized",
        "reason": "The immutable L0 negative and V10 recovery evidence remain preserved; V10 non-default returns differ from defaults. V7 now permits only one source-bound City G0T1/U120 clean-episode discovery after passing CPU, smoke-field and long-budget gates. Forced returns, collection and training remain closed.",
    }
    stages["city_only_clean_episode_g0t1"] = {
        "status": "preflight_passed_one_discovery_authorized",
        "reason": "V7 binds seed2026079700/G0T1 with immutable City static inputs and a fresh dynamic episode. It permits one discovery only.",
    }
    status["stage_status"] = stages
    status["current_permission"] = copy.deepcopy(permission)
    status["one_sentence_status"] = "V7 source binding and preflight pass; one City-only clean-episode G0T1/U120 discovery is authorized, while forced returns, collection, training, C4/C5, validation and blind remain closed."
    status["next_actions"] = ["Launch exactly one V7 RIVERMARK_CITY/G0T1/seed2026079700 U120 discovery in one Isaac process, then audit lineage and runtime opportunity before any later authorization."]
    _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, _status_markdown(_sha(REGISTRY), _sha(args.source_audit.resolve())))
    print(json.dumps({"registry": _binding(REGISTRY), "status": _binding(STATUS), "status_markdown": _binding(STATUS_MD), "source_audit": _binding(args.source_audit.resolve()), "gate_status": audit["gate_status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
