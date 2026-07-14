"""Rebind the eight active plan hashes without changing inactive provenance."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
AUTHORITY = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
ACTIVE = PLAN / "ACTIVE_PLAN_SET_2026-07-12"
ACTIVE_INDEX = ACTIVE / "00_INDEX_AND_AUTHORITY.md"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
EXPECTED = [
    "00_INDEX_AND_AUTHORITY.md",
    "01_RESEARCH_AND_FACTOR_CONTRACTS.md",
    "02_SCENE_TARGET_AND_DATA_PIPELINE.md",
    "03_C3_RETURN_SUPERVISED_SELECTOR.md",
    "04_C4_TRUE_ACTOR_CRITIC_RL.md",
    "05_C5_DESCRIPTOR_CAUSALITY_AND_ONLINE_QD.md",
    "06_BASELINES_FORMAL_EVALUATION_AND_STATISTICS.md",
    "07_OPERATIONS_ARTIFACTS_VIDEO_AND_PAPER.md",
]
EXPECTED_STATIC_AUTHORITIES = [
    "T32_MACHINE_CONTRACT_2026-07-11.json",
    "T32_BEHAVIOR_PRESSURE_CONTRACT_2026-07-11.json",
    "T32_LAYOUT_SPLIT_AND_BUDGET_CONTRACT_2026-07-12.json",
    "T32_C3_DEVELOPMENT_AUTHORIZATION_2026-07-12.json",
    "METHOD_CONTRACT.md",
    "EXPERIMENT_PROTOCOL.md",
]
CITY_LITE_MACHINE_ROLES = {
    "T32_MACHINE_CONTRACT_2026-07-11.json": "immutable_base_facts_only_not_city_lite_cli_authority",
    "T32_BEHAVIOR_PRESSURE_CONTRACT_2026-07-11.json": "immutable_factor_semantics_only",
    "T32_LAYOUT_SPLIT_AND_BUDGET_CONTRACT_2026-07-12.json": "historical_l0_l9_only_not_city_lite_runtime",
    "T32_C3_DEVELOPMENT_AUTHORIZATION_2026-07-12.json": "historical_pre_city_lite_only_not_runtime",
    "METHOD_CONTRACT.md": "scientific_method_boundary_only",
    "EXPERIMENT_PROTOCOL.md": "scientific_protocol_boundary_only",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _relative(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")


def _binding(path: Path) -> dict[str, object]:
    path = path.resolve()
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main() -> int:
    authority = json.loads(AUTHORITY.read_text(encoding="utf-8-sig"))
    if authority.get("schema") != "md_qd_swarm_t32_active_document_authority_v2":
        raise ValueError("unexpected active-document authority schema")
    current = [Path(str(row.get("path") or "")).name for row in authority.get("active_plans") or []]
    if current != EXPECTED:
        raise ValueError(f"active plan membership/order drift: {current}")
    rows = []
    for name in EXPECTED:
        path = ACTIVE / name
        if not path.is_file():
            raise ValueError(f"missing active plan: {path}")
        rows.append({"path": _relative(path), "sha256": _sha(path), "size_bytes": path.stat().st_size})
    authority["active_plans"] = rows
    static_names = [
        Path(str(row.get("path") or "")).name
        for row in authority.get("static_machine_authorities") or []
    ]
    if static_names != EXPECTED_STATIC_AUTHORITIES:
        raise ValueError(f"static machine authority membership/order drift: {static_names}")
    authority["static_machine_authorities"] = [
        {
            "path": _relative(PLAN / name),
            "sha256": _sha(PLAN / name),
            "size_bytes": (PLAN / name).stat().st_size,
            "city_lite_execution_role": CITY_LITE_MACHINE_ROLES[name],
        }
        for name in EXPECTED_STATIC_AUTHORITIES
    ]
    authority["rules"] = [
        "Only active_plans may provide narrative execution authority.",
        "New executable values come only from the current parser/source, explicit stage inputs and a newly generated source-bound JobManifest.",
        "Recorded machine authorities retain only the immutable fact scope stated by city_lite_execution_role; they cannot supply a City-Lite CLI, seed, path, budget or fallback.",
        "R14-bound dynamic status records the last safe historical state and forbids R14 continuation; its complete-package recovery reason does not block City-Lite construction.",
        "Inactive documents are provenance only and cannot provide gates, defaults, permission or current results.",
        "Plans exchange result, gate, bindings and status_patch rather than parsing prose or newest-directory names.",
    ]
    authority["gate_status"] = "pass_active_plan_set_authorized"
    _atomic_json(AUTHORITY, authority)

    registry = json.loads(REGISTRY.read_text(encoding="utf-8-sig"))
    registry_authority = dict(registry.get("authority") or {})
    registry_authority["active_document_authority"] = _binding(AUTHORITY)
    registry_authority["active_execution_authority"] = _binding(ACTIVE_INDEX)
    registry_authority["rule"] = (
        "The active plans authorize City-Lite construction and admission only. "
        "R13/R14 and L0-L9 remain immutable historical evidence and cannot "
        "provide a current CLI, seed, path, fallback, rollout, or downstream release."
    )
    registry["authority"] = registry_authority
    _atomic_json(REGISTRY, registry)

    status = json.loads(STATUS.read_text(encoding="utf-8-sig"))
    status_sources = dict(status.get("sources") or {})
    status_sources["active_document_authority"] = _binding(AUTHORITY)
    status_sources["active_execution_authority"] = _binding(ACTIVE_INDEX)
    status_sources["experiment_registry"] = _binding(REGISTRY)
    status["sources"] = status_sources
    status_c3_binding = dict(status.get("c3_source_binding") or {})
    status_c3_binding["registry_sha256"] = _sha(REGISTRY)
    status["c3_source_binding"] = status_c3_binding
    _atomic_json(STATUS, status)

    print(json.dumps({
        "authority": _binding(AUTHORITY),
        "registry": _binding(REGISTRY),
        "status": _binding(STATUS),
        "active_plan_count": len(rows),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
