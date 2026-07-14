"""Publish the narrow V8 City default-forced authority after all prelaunch gates pass."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
ACTIVE = PLAN / "ACTIVE_PLAN_SET_2026-07-12"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
STATUS_MD = PLAN / "CURRENT_STATUS.md"
V8 = PLAN / "T32_CITY_ONLY_CLEAN_EPISODE_C3_DEFAULT_FORCED_AUTHORIZATION_V8_2026-07-13.json"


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


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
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


def _atomic_text(path: Path, content: str) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False, dir=path.parent) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _resolved_binding(row: dict[str, Any]) -> bool:
    path = Path(str(row.get("path") or ""))
    path = path if path.is_absolute() else ROOT / path
    return path.is_file() and str(row.get("sha256") or "") == _sha(path)


def _validate(
    *, authorization_path: Path, dispatch_path: Path, discovery_audit_path: Path, forced_plan_path: Path,
    smoke_path: Path, preflight_path: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    authorization = _read(authorization_path)
    dispatch = _read(dispatch_path)
    discovery_audit = _read(discovery_audit_path)
    forced_plan = _read(forced_plan_path)
    smoke = _read(smoke_path)
    preflight = _read(preflight_path)
    if authorization.get("schema") != "md_qd_swarm_t32_city_only_clean_episode_c3_default_forced_authorization_v1":
        raise ValueError("wrong V8 authority schema")
    if any(not _resolved_binding(dict(row)) for row in dict(authorization.get("evidence_inputs") or {}).values()):
        raise ValueError("V8 evidence binding is stale")
    if any(not _resolved_binding(dict(row)) for row in dict(authorization.get("current_source_binding") or {}).values()):
        raise ValueError("V8 current-source binding is stale")
    if discovery_audit.get("gate_status") != "pass_city_only_c3_g0t1_strict_discovery_lineage_and_runtime_opportunity":
        raise ValueError("strict City discovery audit is not pass")
    if forced_plan.get("gate_status") != "pass_c3_forced_return_command_only" or forced_plan.get("command_only") is not True:
        raise ValueError("default forced command-only plan is not pass")
    if int(forced_plan.get("action_index", -1)) != 0:
        raise ValueError("V8 accepts only default action index 0")
    if smoke.get("gate_status") != "pass_city_only_c3_g0t1_default_forced_smoke_field_audit":
        raise ValueError("default forced smoke-field audit is not pass")
    if preflight.get("gate_status") != "pass_city_only_c3_g0t1_default_forced_long_budget_preflight":
        raise ValueError("default forced long-budget preflight is not pass")
    if str(dict(preflight.get("authorization") or {}).get("sha256") or "") != _sha(authorization_path):
        raise ValueError("default forced preflight binds another authorization")
    if str(dict(preflight.get("forced_plan") or {}).get("sha256") or "") != _sha(forced_plan_path):
        raise ValueError("default forced preflight binds another command plan")
    if str(dict(preflight.get("smoke_field_audit") or {}).get("sha256") or "") != _sha(smoke_path):
        raise ValueError("default forced preflight binds another smoke-field audit")
    return authorization, dispatch, discovery_audit, forced_plan, smoke, preflight


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorization", type=Path, default=V8)
    parser.add_argument("--dispatch", required=True, type=Path)
    parser.add_argument("--discovery-audit", required=True, type=Path)
    parser.add_argument("--forced-plan", required=True, type=Path)
    parser.add_argument("--smoke-field-audit", required=True, type=Path)
    parser.add_argument("--long-budget-preflight", required=True, type=Path)
    args = parser.parse_args()
    authorization, dispatch, discovery_audit, forced_plan, smoke, preflight = _validate(
        authorization_path=args.authorization.resolve(), dispatch_path=args.dispatch.resolve(),
        discovery_audit_path=args.discovery_audit.resolve(), forced_plan_path=args.forced_plan.resolve(),
        smoke_path=args.smoke_field_audit.resolve(), preflight_path=args.long_budget_preflight.resolve(),
    )
    registry = _read(REGISTRY)
    status = _read(STATUS)
    v8 = {
        "status": "preflight_passed_one_default_forced_authorized",
        "within_city_only": True,
        "map_disjoint": False,
        "authorization": _binding(args.authorization.resolve()),
        "dispatch": {**_binding(args.dispatch.resolve()), "payload_sha256": dispatch.get("payload_sha256")},
        "discovery_lineage_audit": _binding(args.discovery_audit.resolve()),
        "forced_command_only_plan": _binding(args.forced_plan.resolve()),
        "smoke_field_audit": _binding(args.smoke_field_audit.resolve()),
        "long_budget_preflight": _binding(args.long_budget_preflight.resolve()),
        "permissions": {
            "default_forced_return": True,
            "non_default_forced_returns": False,
            "g1": False,
            "second_seed": False,
            "collection": False,
            "training": False,
            "c4": False,
            "c5": False,
            "validation64": False,
            "blind128": False,
        },
        "claim_boundary": "One City-only default forced replay is authorized after V8 gates. It is not C3 training, RL, QD, map-disjoint, validation, or blind evidence.",
    }
    historical_v7 = dict(registry.get("city_only_clean_episode_g0t1") or {})
    historical_v7.update({
        "status": "discovery_passed_v8_default_forced_authorized",
        "completed_discovery_audit": _binding(args.discovery_audit.resolve()),
        "permissions": {"discovery": False, "forced_returns": False, "collection": False, "training": False, "c4": False, "c5": False, "validation64": False, "blind128": False},
        "claim_boundary": "V7 discovery is completed historical evidence. V8 separately authorizes only the default forced replay.",
    })
    registry["city_only_clean_episode_g0t1"] = historical_v7
    registry["city_only_clean_episode_g0t1_default_forced"] = v8
    permission = dict(registry.get("current_permission") or {})
    permission.update({
        "city_only_clean_episode_g0t1_discovery_allowed_after_long_budget_preflight": False,
        "city_only_clean_episode_g0t1_default_forced_allowed_after_long_budget_preflight": True,
        "c3_collection_allowed": False,
        "formal_training_allowed": False,
        "validation64_allowed": False,
        "blind128_allowed": False,
        "c3_reason": "V7 discovery passed strict lineage and runtime-opportunity audit. V8 authorizes only action_00 heuristic-default City G0T1 replay after exact smoke-field and long-budget gates; non-default actions, G1, second seed, collection, training, C4, C5, validation and blind remain closed.",
    })
    registry["current_permission"] = permission
    authority = dict(registry.get("authority") or {})
    authority["active_document_authority"] = _binding(PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json")
    authority["active_execution_authority"] = _binding(ACTIVE / "00_INDEX_AND_AUTHORITY.md")
    authority["city_only_clean_episode_c3_default_forced_authorization"] = _binding(args.authorization.resolve())
    registry["authority"] = authority
    source_binding = dict(registry.get("c3_source_binding") or {})
    source_binding["city_only_clean_episode_default_forced"] = {
        "authorization": _binding(args.authorization.resolve()),
        "preflight": _binding(args.long_budget_preflight.resolve()),
        "claim_boundary": "V8 source/prelaunch binding only; it does not establish a return result or broader C3/RL/QD claim.",
    }
    registry["c3_source_binding"] = source_binding
    _atomic_json(REGISTRY, registry)

    sources = dict(status.get("sources") or {})
    sources["active_document_authority"] = _binding(PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json")
    sources["active_execution_authority"] = _binding(ACTIVE / "00_INDEX_AND_AUTHORITY.md")
    sources["experiment_registry"] = _binding(REGISTRY)
    sources["city_only_clean_episode_discovery_lineage_audit"] = _binding(args.discovery_audit.resolve())
    sources["city_only_clean_episode_c3_default_forced_authorization"] = _binding(args.authorization.resolve())
    sources["city_only_clean_episode_default_forced_command_only_plan"] = _binding(args.forced_plan.resolve())
    sources["city_only_clean_episode_default_forced_smoke_field_audit"] = _binding(args.smoke_field_audit.resolve())
    sources["city_only_clean_episode_default_forced_long_budget_preflight"] = _binding(args.long_budget_preflight.resolve())
    status["sources"] = sources
    status_binding = dict(status.get("c3_source_binding") or {})
    status_binding["registry_sha256"] = _sha(REGISTRY)
    status["c3_source_binding"] = status_binding
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {
        "status": "city_only_clean_episode_g0t1_default_forced_authorized",
        "reason": "V7 City G0T1 discovery passed strict lineage and runtime-opportunity audit (8 confirmed targets at U120). V8 now authorizes only the matching default forced replay. Non-default action, G1, second seed, collection, training, C4, C5, validation and blind remain closed.",
    }
    stages["city_only_clean_episode_g0t1"] = {
        "status": "discovery_passed_default_forced_authorized",
        "reason": "The V7 discovery is complete; V8 binds action_00 heuristic-default forced replay to the same dispatch, CandidateSet and public decision from a clean episode start.",
    }
    status["stage_status"] = stages
    status["current_permission"] = copy.deepcopy(permission)
    status["one_sentence_status"] = "V7 City G0T1 discovery passed strict lineage/runtime-opportunity audit; V8 authorizes exactly one clean-episode default forced replay, while non-default actions, G1, second seed, collection, training, C4/C5, validation and blind remain closed."
    status["next_actions"] = ["Run only V8 action_00 heuristic-default forced replay, then audit its strict return label before considering any separate non-default authorization."]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, f"""# T32 Current Status

## Active City C3 Gate

V7 City-only `RIVERMARK_CITY`/G0T1/seed `2026079700` discovery completed from a clean dynamic episode. The strict r2 lineage audit confirms the fixed four-action CandidateSet, public decision and route lineage, `hidden_leakage=false`, normal U120 completion, and 8 discovered/confirmed targets. It is within-city discovery evidence only.

V8 now authorizes exactly one matching action-0 `heuristic_default` forced replay from another clean episode start. Its dispatch, CandidateSet, decision context, public-state hash, U120 budget, one-process/zero-retry rule, source hashes, smoke-field audit and long-budget preflight are bound. This is replay-from-episode-start, not retained dynamic state, a simulator-state clone, or a formal matched-state oracle.

## Boundaries

No canonical L0 or V10 mutation/rerun. No non-default forced action, G1, second seed, collection, C3 training, C4, C5, validation64 or blind128. City evidence is within-city only; it is not map-disjoint, cross-map, generalization, RL or QD evidence.

## Sources

- Registry SHA-256: `{_sha(REGISTRY)}`
- V8 authorization: `T32_CITY_ONLY_CLEAN_EPISODE_C3_DEFAULT_FORCED_AUTHORIZATION_V8_2026-07-13.json`
- Discovery lineage audit: `paper_notes/t32_city_only_c3_g0t1_clean_episode_pilot_20260713_r1/audit/c3_city_only_g0t1_discovery_lineage_audit_r2.json`
- Default forced preflight: `paper_notes/t32_city_only_c3_g0t1_clean_episode_pilot_20260713_r1/runs/g0t1/forced_returns/action_00_preflight.json`
""")
    print(json.dumps({"registry": _binding(REGISTRY), "status": _binding(STATUS), "status_markdown": _binding(STATUS_MD), "v8_authorization": _binding(args.authorization.resolve())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
