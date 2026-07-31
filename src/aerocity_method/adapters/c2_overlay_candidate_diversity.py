"""Audit C2 runtime candidate diversity from public aggregate reports only.

The private selector evidence intentionally never enters this module.  Each
input is the target-free output of ``c2_overlay_runtime_admission``.  This
keeps the diversity gate auditable without publishing route IDs, poses,
source-observation IDs, or any evaluator-private target information.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aerocity_method.adapters.c2_overlay_runtime_admission import (
    C2_OVERLAY_RUNTIME_ADMISSION_SCHEMA_VERSION,
)
from aerocity_method.contracts.io import read_json_object, require_identifier

C2_OVERLAY_CANDIDATE_DIVERSITY_SCHEMA_VERSION = "c2-overlay-candidate-diversity-v1"
_SCENE_ROLES = frozenset({"development", "diagnostic_only", "frozen_holdout"})
_REPORT_FIELDS = frozenset(
    {
        "schema_version",
        "status",
        "evidence_scope",
        "source_runtime_evidence_sha256",
        "agent_count",
        "observed_agent_count",
        "decision_windows",
        "windows_with_any_legal_candidate",
        "windows_with_two_or_more_legal_candidates",
        "candidate_count",
        "legal_mask",
        "actions_issued",
        "receipts",
        "execution_agents_with_commands",
        "execution_agents_with_measured_motion",
        "candidate_diversity_status",
        "issues",
        "claim_limit",
    }
)


def _nonnegative_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _load_public_report(path: Path, scene_id: str, issues: list[str]) -> dict[str, Any] | None:
    if not path.is_file():
        issues.append(f"{scene_id}:PUBLIC_REPORT_MISSING")
        return None
    report = read_json_object(path)
    if set(report) != _REPORT_FIELDS:
        issues.append(f"{scene_id}:PUBLIC_REPORT_FIELDS_INVALID")
        return None
    if report.get("schema_version") != C2_OVERLAY_RUNTIME_ADMISSION_SCHEMA_VERSION:
        issues.append(f"{scene_id}:PUBLIC_REPORT_SCHEMA_INVALID")
    if report.get("status") != "PASS":
        issues.append(f"{scene_id}:RUNTIME_ADMISSION_NOT_PASS")
    if report.get("evidence_scope") != "aggregate_only":
        issues.append(f"{scene_id}:PRIVATE_RUNTIME_DATA_NOT_PERMITTED")
    if not isinstance(report.get("source_runtime_evidence_sha256"), str) or len(
        report["source_runtime_evidence_sha256"]
    ) != 64:
        issues.append(f"{scene_id}:SOURCE_DIGEST_INVALID")
    return report


def _scene_summary(
    scene_id: str,
    role: str,
    report: dict[str, Any],
    issues: list[str],
) -> dict[str, Any]:
    scalar_names = (
        "decision_windows",
        "windows_with_any_legal_candidate",
        "windows_with_two_or_more_legal_candidates",
        "execution_agents_with_commands",
        "execution_agents_with_measured_motion",
    )
    values: dict[str, int] = {}
    for name in scalar_names:
        value = _nonnegative_int(report.get(name))
        if value is None:
            issues.append(f"{scene_id}:{name.upper()}_INVALID")
            value = 0
        values[name] = value
    windows = values["decision_windows"]
    if windows < 1:
        issues.append(f"{scene_id}:NO_DECISION_WINDOWS")
    if values["windows_with_any_legal_candidate"] > windows:
        issues.append(f"{scene_id}:ANY_LEGAL_WINDOW_COUNT_INVALID")
    if values["windows_with_two_or_more_legal_candidates"] > windows:
        issues.append(f"{scene_id}:MULTI_LEGAL_WINDOW_COUNT_INVALID")

    candidate_count = report.get("candidate_count")
    legal_mask = report.get("legal_mask")
    receipts = report.get("receipts")
    if not isinstance(candidate_count, dict) or set(candidate_count) != {
        "total",
        "minimum_per_window",
        "maximum_per_window",
    }:
        issues.append(f"{scene_id}:CANDIDATE_COUNT_INVALID")
        candidate_count = {}
    if not isinstance(legal_mask, dict) or set(legal_mask) != {"legal_entries", "masked_entries"}:
        issues.append(f"{scene_id}:LEGAL_MASK_INVALID")
        legal_mask = {}
    if not isinstance(receipts, dict) or set(receipts) != {"bound", "applied", "rejected"}:
        issues.append(f"{scene_id}:RECEIPTS_INVALID")
        receipts = {}
    for label, payload in (
        ("CANDIDATE_COUNT", candidate_count),
        ("LEGAL_MASK", legal_mask),
        ("RECEIPTS", receipts),
    ):
        if any(_nonnegative_int(value) is None for value in payload.values()):
            issues.append(f"{scene_id}:{label}_VALUES_INVALID")

    return {
        "scene_id": scene_id,
        "role": role,
        "source_runtime_evidence_sha256": report.get("source_runtime_evidence_sha256"),
        "decision_windows": values["decision_windows"],
        "windows_with_any_legal_candidate": values["windows_with_any_legal_candidate"],
        "windows_with_two_or_more_legal_candidates": values[
            "windows_with_two_or_more_legal_candidates"
        ],
        "candidate_count": candidate_count,
        "legal_mask": legal_mask,
        "receipts": receipts,
    }


def audit_c2_overlay_candidate_diversity(root: Path, config_path: Path) -> dict[str, Any]:
    """Audit only public per-run aggregates against frozen diversity criteria."""

    root = root.resolve()
    config = read_json_object(config_path)
    issues: list[str] = []
    if config.get("schema_version") != C2_OVERLAY_CANDIDATE_DIVERSITY_SCHEMA_VERSION:
        issues.append("CONFIG_SCHEMA_INVALID")
    criteria = config.get("criteria")
    runs = config.get("runs")
    if not isinstance(criteria, dict) or set(criteria) != {
        "minimum_development_scenes",
        "minimum_decision_windows_per_scene",
        "minimum_legal_candidates_per_window",
        "forbid_frozen_holdout",
    }:
        issues.append("CRITERIA_INVALID")
        criteria = {}
    minimum_development_scenes = _nonnegative_int(criteria.get("minimum_development_scenes"))
    minimum_windows = _nonnegative_int(criteria.get("minimum_decision_windows_per_scene"))
    minimum_legal = _nonnegative_int(criteria.get("minimum_legal_candidates_per_window"))
    if minimum_development_scenes is None or minimum_development_scenes < 2:
        issues.append("MINIMUM_DEVELOPMENT_SCENES_INVALID")
        minimum_development_scenes = 2
    if minimum_windows is None or minimum_windows < 1:
        issues.append("MINIMUM_DECISION_WINDOWS_INVALID")
        minimum_windows = 1
    if minimum_legal != 2:
        issues.append("MINIMUM_LEGAL_CANDIDATES_MUST_BE_TWO")
        minimum_legal = 2
    if not isinstance(criteria.get("forbid_frozen_holdout"), bool):
        issues.append("FROZEN_HOLDOUT_POLICY_INVALID")

    if not isinstance(runs, list) or not runs:
        issues.append("RUNS_MISSING")
        runs = []
    summaries: list[dict[str, Any]] = []
    seen_scenes: set[str] = set()
    seen_digests: set[str] = set()
    for row in runs:
        if not isinstance(row, dict) or set(row) != {"scene_id", "role", "report_path"}:
            issues.append("RUN_ROW_INVALID")
            continue
        scene_id = row["scene_id"]
        role = row["role"]
        report_path = row["report_path"]
        if (
            not isinstance(scene_id, str)
            or not isinstance(role, str)
            or not isinstance(report_path, str)
        ):
            issues.append("RUN_ROW_TYPES_INVALID")
            continue
        try:
            require_identifier(scene_id, "C2 candidate-diversity scene_id")
        except ValueError:
            issues.append(f"{scene_id}:SCENE_ID_INVALID")
            continue
        if scene_id in seen_scenes:
            issues.append(f"{scene_id}:DUPLICATE_SCENE")
            continue
        seen_scenes.add(scene_id)
        if role not in _SCENE_ROLES:
            issues.append(f"{scene_id}:ROLE_INVALID")
            continue
        if role == "frozen_holdout" and criteria.get("forbid_frozen_holdout"):
            issues.append(f"{scene_id}:FROZEN_HOLDOUT_NOT_PERMITTED")
            continue
        report = _load_public_report(root / report_path, scene_id, issues)
        if report is None:
            continue
        digest = report.get("source_runtime_evidence_sha256")
        if isinstance(digest, str) and digest in seen_digests:
            issues.append(f"{scene_id}:DUPLICATE_RUNTIME_EVIDENCE")
        if isinstance(digest, str):
            seen_digests.add(digest)
        summaries.append(_scene_summary(scene_id, role, report, issues))

    development = [summary for summary in summaries if summary["role"] == "development"]
    if len(development) < minimum_development_scenes:
        issues.append("DEVELOPMENT_SCENE_COUNT_BELOW_MINIMUM")
    for summary in development:
        scene_id = str(summary["scene_id"])
        windows = int(summary["decision_windows"])
        any_legal = int(summary["windows_with_any_legal_candidate"])
        multi_legal = int(summary["windows_with_two_or_more_legal_candidates"])
        if windows < minimum_windows:
            issues.append(f"{scene_id}:DECISION_WINDOW_COUNT_BELOW_MINIMUM")
        if any_legal != windows:
            issues.append(f"{scene_id}:WINDOW_WITHOUT_LEGAL_CANDIDATE")
        if multi_legal != windows:
            issues.append(f"{scene_id}:WINDOW_WITHOUT_TWO_LEGAL_CANDIDATES")

    return {
        "schema_version": C2_OVERLAY_CANDIDATE_DIVERSITY_SCHEMA_VERSION,
        "status": "PASS" if not issues else "NOT_READY",
        "evidence_scope": "public_aggregate_reports_only",
        "criteria": {
            "minimum_development_scenes": minimum_development_scenes,
            "minimum_decision_windows_per_scene": minimum_windows,
            "minimum_legal_candidates_per_window": minimum_legal,
            "forbid_frozen_holdout": bool(criteria.get("forbid_frozen_holdout", True)),
        },
        "audited_scene_count": len(summaries),
        "development_scene_count": len(development),
        "scene_summaries": summaries,
        "issues": sorted(set(issues)),
        "claim_limit": (
            "Candidate-space readiness only. Inputs are public aggregate reports; this audit "
            "contains no target truth, poses, candidate IDs, source-observation IDs, state hashes "
            "or route geometry. PASS would not establish target validity, QD/RL/RFG benefit, "
            "baseline fairness, dynamics safety, or benchmark performance."
        ),
    }
