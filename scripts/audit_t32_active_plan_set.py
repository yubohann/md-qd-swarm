#!/usr/bin/env python3
"""Build and fail-closed audit the active, low-coupling T32 plan set."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
PLAN_ROOT = ROOT / "T32_SPLIT_PLANS_2026-07-07"
ACTIVE_ROOT = PLAN_ROOT / "ACTIVE_PLAN_SET_2026-07-12"
AUTHORITY_PATH = PLAN_ROOT / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
AUDIT_PATH = ACTIVE_ROOT / "PLAN_SET_AUDIT.json"

ACTIVE_FILES = (
    "00_INDEX_AND_AUTHORITY.md",
    "01_RESEARCH_AND_FACTOR_CONTRACTS.md",
    "02_SCENE_TARGET_AND_DATA_PIPELINE.md",
    "03_C3_RETURN_SUPERVISED_SELECTOR.md",
    "04_C4_TRUE_ACTOR_CRITIC_RL.md",
    "05_C5_DESCRIPTOR_CAUSALITY_AND_ONLINE_QD.md",
    "06_BASELINES_FORMAL_EVALUATION_AND_STATISTICS.md",
    "07_OPERATIONS_ARTIFACTS_VIDEO_AND_PAPER.md",
)

PUBLICATION_FIRST_SECTION = "Publication-First Supreme Execution Directive (2026-07-15)"

REQUIRED_SECTIONS = {
    "00_INDEX_AND_AUTHORITY.md": (
        "Ownership", "Active Plan Set", "Global Execution Order",
        "Promotion Interface", "Completion Definition", "Stop Rules",
    ),
    "01_RESEARCH_AND_FACTOR_CONTRACTS.md": (
        "Ownership", "Research Objective", "Two Separate Factorials",
        "F1-F9 Roles", "Layout And Split Contract", "Information Boundary",
        "Claim Levels", "Change Control",
    ),
    "02_SCENE_TARGET_AND_DATA_PIPELINE.md": (
        "Ownership", "Inputs", "Target Generation", "Scene Admission Gate",
        "Outputs", "Exit Conditions", "Stop Rules",
    ),
    "03_C3_RETURN_SUPERVISED_SELECTOR.md": (
        "Ownership", "Inputs", "Entry Conditions", "Outputs",
        "Exit Conditions", "Stop Rules",
    ),
    "04_C4_TRUE_ACTOR_CRITIC_RL.md": (
        "Ownership", "Inputs", "Entry Conditions", "Outputs",
        "Exit Conditions", "Stop Rules",
    ),
    "05_C5_DESCRIPTOR_CAUSALITY_AND_ONLINE_QD.md": (
        "Ownership", "Inputs", "Entry Conditions", "Outputs",
        "Exit Conditions", "Stop Rules",
    ),
    "06_BASELINES_FORMAL_EVALUATION_AND_STATISTICS.md": (
        "Ownership", "Inputs", "Entry Conditions", "Outputs",
        "Exit Conditions", "Stop Rules",
    ),
    "07_OPERATIONS_ARTIFACTS_VIDEO_AND_PAPER.md": (
        "Ownership", "Inputs", "Entry Conditions", "Outputs",
        "Exit Conditions", "Operational Stop Rules",
    ),
}

STATIC_MACHINE_AUTHORITIES = (
    "T32_MACHINE_CONTRACT_2026-07-11.json",
    "T32_BEHAVIOR_PRESSURE_CONTRACT_2026-07-11.json",
    "T32_LAYOUT_SPLIT_AND_BUDGET_CONTRACT_2026-07-12.json",
    "T32_C3_DEVELOPMENT_AUTHORIZATION_2026-07-12.json",
    "METHOD_CONTRACT.md",
    "EXPERIMENT_PROTOCOL.md",
)

CITY_LITE_MACHINE_ROLES = {
    "T32_MACHINE_CONTRACT_2026-07-11.json": "immutable_base_facts_only_not_city_lite_cli_authority",
    "T32_BEHAVIOR_PRESSURE_CONTRACT_2026-07-11.json": "immutable_factor_semantics_only",
    "T32_LAYOUT_SPLIT_AND_BUDGET_CONTRACT_2026-07-12.json": "historical_l0_l9_only_not_city_lite_runtime",
    "T32_C3_DEVELOPMENT_AUTHORIZATION_2026-07-12.json": "historical_pre_city_lite_only_not_runtime",
    "METHOD_CONTRACT.md": "scientific_method_boundary_only",
    "EXPERIMENT_PROTOCOL.md": "scientific_protocol_boundary_only",
}

DYNAMIC_MACHINE_AUTHORITIES = (
    "CURRENT_STATUS.json",
    "CURRENT_STATUS.md",
    "EXPERIMENT_REGISTRY.yaml",
)

PROHIBITED_PATTERNS = {
    "historical_c2_stage_term": re.compile(r"\bC2(?:b|c|d)?\b", re.IGNORECASE),
    "historical_matched_replay_term": re.compile(
        r"matched[ -]replay\s+(?:forced[ -])?oracle", re.IGNORECASE
    ),
    "embedded_sha256": re.compile(r"\b[0-9a-f]{64}\b", re.IGNORECASE),
    "absolute_windows_path": re.compile(r"\b[A-Z]:\\", re.IGNORECASE),
    "paper_notes_artifact_path": re.compile(r"\bpaper_notes[/\\]", re.IGNORECASE),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rel(path: Path) -> str:
    return Path(os.path.relpath(path, ROOT)).as_posix()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def legacy_sources() -> list[Path]:
    numbered = [
        path for path in PLAN_ROOT.glob("*.md")
        if re.match(r"^(?:0\d|1\d)_", path.name)
    ]
    return sorted(numbered, key=lambda path: path.name.lower())


def archive_for(source: Path) -> tuple[Path, str]:
    if source.name == "00_ACTIVE_EXECUTION_AUTHORITY_2026-07-12.md":
        archive = (
            ROOT.parent.parent.parent
            / "legacy_archives"
            / "md_qd_swarm_plan_authority_v1_superseded_20260712"
            / source.name
        )
        marker = "<!-- T32-SUPERSEDED-DOCUMENT: INACTIVE -->"
    else:
        archive = ROOT.parent / "_archive_t32_split_plans_deactivated_20260712" / source.name
        marker = "<!-- T32-LEGACY-DOCUMENT: INACTIVE -->"
    return archive, marker


def build_authority() -> dict[str, Any]:
    active_plans = []
    for name in ACTIVE_FILES:
        path = ACTIVE_ROOT / name
        if not path.is_file():
            raise FileNotFoundError(path)
        active_plans.append({
            "path": rel(path),
            "sha256": sha256(path),
            "size_bytes": path.stat().st_size,
        })

    static_authorities = []
    for name in STATIC_MACHINE_AUTHORITIES:
        path = PLAN_ROOT / name
        if not path.is_file():
            raise FileNotFoundError(path)
        static_authorities.append({
            "path": rel(path),
            "sha256": sha256(path),
            "size_bytes": path.stat().st_size,
            "city_lite_execution_role": CITY_LITE_MACHINE_ROLES[name],
        })

    inactive_documents = []
    for source in legacy_sources():
        archive, marker = archive_for(source)
        if not archive.is_file():
            raise FileNotFoundError(archive)
        inactive_documents.append({
            "archive_path": rel(archive),
            "archive_sha256": sha256(archive),
            "inactive_marker": marker,
            "inactive_path": rel(source),
            "inactive_sha256": sha256(source),
            "status": "inactive_historical_only",
        })

    return {
        "active_plan_audit_path": rel(AUDIT_PATH),
        "active_plans": active_plans,
        "dynamic_machine_authorities": [
            {"path": rel(PLAN_ROOT / name), "binding": "dynamic_no_embedded_hash"}
            for name in DYNAMIC_MACHINE_AUTHORITIES
        ],
        "gate_status": "pass_active_plan_set_authorized",
        "inactive_document_count": len(inactive_documents),
        "inactive_documents": inactive_documents,
        "rules": [
            "Only active_plans may provide narrative execution authority.",
            "New executable values come only from the current parser/source, explicit stage inputs and a newly generated source-bound JobManifest.",
            "Recorded machine authorities retain only the immutable fact scope stated by city_lite_execution_role; they cannot supply a City-Lite CLI, seed, path, budget or fallback.",
            "R14-bound dynamic status records the last safe historical state and forbids R14 continuation; its complete-package recovery reason does not block City-Lite construction.",
            "Inactive documents are provenance only and cannot provide gates, defaults, permission or current results.",
            "Plans exchange result, gate, bindings and status_patch rather than parsing prose or newest-directory names.",
        ],
        "schema": "md_qd_swarm_t32_active_document_authority_v2",
        "static_machine_authorities": static_authorities,
    }


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: Any) -> None:
    checks.append({"check": name, "passed": bool(passed), "detail": detail})


def audit(authority: dict[str, Any]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    active_names = set(ACTIVE_FILES)
    authority_by_name = {
        Path(item["path"]).name: item for item in authority.get("active_plans", [])
    }

    add_check(
        checks,
        "active_plan_inventory",
        set(authority_by_name) == active_names,
        {"expected": sorted(active_names), "actual": sorted(authority_by_name)},
    )

    legacy_names = {path.name for path in legacy_sources()}
    for name in ACTIVE_FILES:
        path = ACTIVE_ROOT / name
        exists = path.is_file()
        add_check(checks, f"{name}:exists", exists, rel(path))
        if not exists:
            continue
        text = path.read_text(encoding="utf-8")
        item = authority_by_name.get(name, {})
        add_check(
            checks,
            f"{name}:authority_hash",
            item.get("sha256") == sha256(path),
            {"expected": item.get("sha256"), "actual": sha256(path)},
        )
        add_check(
            checks,
            f"{name}:active_marker",
            bool(re.search(r"^Status:\s*active\s*$", text, re.MULTILINE)),
            "Status: active",
        )
        headings = set(re.findall(r"^##\s+(.+?)\s*$", text, re.MULTILINE))
        missing = sorted(set(REQUIRED_SECTIONS[name]) - headings)
        add_check(checks, f"{name}:required_sections", not missing, missing)
        directive_tokens = (
            PUBLICATION_FIRST_SECTION,
            "Generate the complete CLI/JobManifest from the current entrypoint parser",
            "Compare every opportunity family with the same-contract default on a predeclared paired cohort",
            "A historical version must never start by accident",
            "`RIVERMARK_CITY_LITE_v1`",
        )
        missing_directive = [token for token in directive_tokens if token not in text]
        add_check(
            checks,
            f"{name}:publication_first_city_lite_directive",
            not missing_directive,
            missing_directive,
        )

        references = set(re.findall(r"(?<![A-Za-z0-9_.-])([A-Za-z0-9_.-]+\.md)\b", text))
        stale_references = sorted(references & legacy_names)
        add_check(checks, f"{name}:no_inactive_plan_reference", not stale_references, stale_references)
        for label, pattern in PROHIBITED_PATTERNS.items():
            matches = sorted(set(match.group(0) for match in pattern.finditer(text)))
            add_check(checks, f"{name}:no_{label}", not matches, matches)

    inactive_items = authority.get("inactive_documents", [])
    add_check(
        checks,
        "inactive_inventory_count",
        len(inactive_items) == len(legacy_names),
        {"expected": len(legacy_names), "actual": len(inactive_items)},
    )
    for item in inactive_items:
        source = ROOT / item["inactive_path"]
        archive = (ROOT / item["archive_path"]).resolve()
        source_ok = source.is_file()
        archive_ok = archive.is_file()
        marker_ok = source_ok and source.read_text(encoding="utf-8").startswith(item["inactive_marker"])
        hash_ok = (
            source_ok
            and archive_ok
            and sha256(source) == item.get("inactive_sha256")
            and sha256(archive) == item.get("archive_sha256")
        )
        add_check(
            checks,
            f"inactive:{source.name}",
            source_ok and archive_ok and marker_ok and hash_ok,
            {
                "source_exists": source_ok,
                "archive_exists": archive_ok,
                "marker_ok": marker_ok,
                "hash_binding_ok": hash_ok,
            },
        )

    for item in authority.get("static_machine_authorities", []):
        path = ROOT / item["path"]
        name = Path(item["path"]).name
        passed = (
            path.is_file()
            and sha256(path) == item.get("sha256")
            and item.get("city_lite_execution_role") == CITY_LITE_MACHINE_ROLES.get(name)
        )
        add_check(checks, f"machine_authority:{Path(item['path']).name}", passed, item)

    failed = [check["check"] for check in checks if not check["passed"]]
    return {
        "authority_path": rel(AUTHORITY_PATH),
        "authority_sha256": sha256(AUTHORITY_PATH),
        "check_count": len(checks),
        "checks": checks,
        "failed_checks": failed,
        "gate_status": "pass_active_plan_set_audit" if not failed else "fail_active_plan_set_audit",
        "schema": "md_qd_swarm_t32_active_plan_set_audit_v1",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--write-authority",
        action="store_true",
        help="Atomically replace the authority with hashes of the audited plan set.",
    )
    args = parser.parse_args()

    expected = build_authority()
    if args.write_authority:
        atomic_json(AUTHORITY_PATH, expected)
    elif not AUTHORITY_PATH.is_file():
        raise FileNotFoundError(AUTHORITY_PATH)

    actual = json.loads(AUTHORITY_PATH.read_text(encoding="utf-8"))
    result = audit(actual)
    if actual != expected:
        result["failed_checks"].append("authority_payload_matches_current_files")
        result["gate_status"] = "fail_active_plan_set_audit"
        result["checks"].append({
            "check": "authority_payload_matches_current_files",
            "passed": False,
            "detail": "Run with --write-authority after reviewing intended plan changes.",
        })
        result["check_count"] = len(result["checks"])
    else:
        result["checks"].append({
            "check": "authority_payload_matches_current_files",
            "passed": True,
            "detail": "exact_match",
        })
        result["check_count"] = len(result["checks"])

    atomic_json(AUDIT_PATH, result)
    print(json.dumps({
        "audit_path": rel(AUDIT_PATH),
        "authority_path": rel(AUTHORITY_PATH),
        "check_count": result["check_count"],
        "failed_checks": result["failed_checks"],
        "gate_status": result["gate_status"],
    }, indent=2, sort_keys=True))
    return 0 if result["gate_status"].startswith("pass_") else 1


if __name__ == "__main__":
    raise SystemExit(main())
