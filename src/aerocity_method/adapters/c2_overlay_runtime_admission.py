"""Aggregate-only admission audit for a live isolated C2 overlay.

The input is evaluator-private runtime evidence.  It may contain route IDs,
source-observation IDs, and poses, none of which are copied into the returned
report.  A PASS means only that the bounded selection interface was exercised
with native C2 route ownership; it deliberately does not establish a
multi-candidate decision space or any search-performance result.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from aerocity_method.contracts.io import read_json_object

C2_OVERLAY_RUNTIME_ADMISSION_SCHEMA_VERSION = "c2-overlay-runtime-admission-v1"
_RAW_SCHEMA_VERSION = "c2-overlay-runtime-selector-v1"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _as_positive_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def audit_c2_overlay_runtime_admission(runtime_evidence_path: Path) -> dict[str, Any]:
    """Validate private runtime lineage and return only a target-free aggregate."""

    runtime_evidence_path = runtime_evidence_path.resolve()
    errors: list[str] = []
    if not runtime_evidence_path.is_file():
        return {
            "schema_version": C2_OVERLAY_RUNTIME_ADMISSION_SCHEMA_VERSION,
            "status": "NOT_READY",
            "issues": ["RUNTIME_EVIDENCE_MISSING"],
            "claim_limit": "No runtime evidence was available.",
        }
    raw = read_json_object(runtime_evidence_path)
    if raw.get("schema_version") != _RAW_SCHEMA_VERSION:
        errors.append("RAW_SCHEMA_VERSION_MISMATCH")
    if raw.get("status") != "PASS":
        errors.append("RAW_SELECTOR_STATUS_NOT_PASS")
    if raw.get("failures") not in ([], ()):
        errors.append("SELECTOR_FAILURES_PRESENT")
    if raw.get("parse_errors") not in ([], ()):
        errors.append("SELECTOR_PARSE_ERRORS_PRESENT")

    agents = raw.get("agents")
    if (
        not isinstance(agents, list)
        or not agents
        or any(_as_positive_int(agent) is None for agent in agents)
        or len(set(agents)) != len(agents)
    ):
        errors.append("AGENT_SET_INVALID")
        agent_ids: tuple[int, ...] = ()
    else:
        agent_ids = tuple(sorted(agents))

    snapshots = raw.get("snapshots")
    actions = raw.get("actions")
    receipts = raw.get("receipts")
    execution = raw.get("execution_evidence")
    if not isinstance(snapshots, dict) or not snapshots:
        errors.append("SNAPSHOTS_MISSING")
        snapshots = {}
    if not isinstance(actions, dict):
        errors.append("ACTIONS_INVALID")
        actions = {}
    if not isinstance(receipts, list):
        errors.append("RECEIPTS_INVALID")
        receipts = []
    if not isinstance(execution, dict):
        errors.append("EXECUTION_EVIDENCE_INVALID")
        execution = {}

    candidate_counts: list[int] = []
    legal_counts: list[int] = []
    legal_by_snapshot: dict[str, set[str]] = {}
    manifests: dict[str, str] = {}
    for snapshot_id, snapshot in snapshots.items():
        if not isinstance(snapshot_id, str) or not isinstance(snapshot, dict):
            errors.append("SNAPSHOT_INVALID")
            continue
        candidates = snapshot.get("candidate_ids")
        legal_mask = snapshot.get("legal_mask")
        source_ids = snapshot.get("source_observation_ids")
        if (
            not isinstance(candidates, list)
            or not candidates
            or any(not isinstance(candidate, str) or not candidate for candidate in candidates)
            or len(set(candidates)) != len(candidates)
        ):
            errors.append("SNAPSHOT_CANDIDATES_INVALID")
            continue
        if (
            not isinstance(legal_mask, list)
            or len(legal_mask) != len(candidates)
            or any(not isinstance(value, bool) for value in legal_mask)
            or not any(legal_mask)
        ):
            errors.append("SNAPSHOT_LEGAL_MASK_INVALID")
            continue
        if not isinstance(source_ids, list) or not source_ids or any(
            not isinstance(source_id, str) or not source_id for source_id in source_ids
        ):
            errors.append("SNAPSHOT_SOURCE_LINEAGE_INVALID")
        if snapshot.get("agent_id") not in agent_ids:
            errors.append("SNAPSHOT_AGENT_INVALID")
        if not _is_sha256(snapshot.get("candidate_manifest_hash")):
            errors.append("SNAPSHOT_MANIFEST_HASH_INVALID")
        if not _is_sha256(snapshot.get("public_state_hash")):
            errors.append("SNAPSHOT_PUBLIC_STATE_HASH_INVALID")
        candidate_counts.append(len(candidates))
        legal = {
            candidate
            for candidate, permitted in zip(candidates, legal_mask, strict=True)
            if permitted
        }
        legal_counts.append(len(legal))
        legal_by_snapshot[snapshot_id] = legal
        manifests[snapshot_id] = str(snapshot.get("candidate_manifest_hash", ""))

    if set(actions) != set(snapshots):
        errors.append("ACTION_SNAPSHOT_COVERAGE_MISMATCH")
    action_count = 0
    for snapshot_id, action in actions.items():
        if not isinstance(action, dict) or snapshot_id not in legal_by_snapshot:
            errors.append("ACTION_INVALID")
            continue
        candidate_id = action.get("candidate_id")
        if candidate_id not in legal_by_snapshot[snapshot_id]:
            errors.append("ACTION_SELECTS_NONLEGAL_CANDIDATE")
        if (
            not isinstance(action.get("action_id"), str)
            or not isinstance(action.get("token_id"), str)
        ):
            errors.append("ACTION_BINDING_INVALID")
        action_count += 1

    applied_receipts = 0
    rejected_receipts = 0
    bound_receipts = 0
    for receipt in receipts:
        if not isinstance(receipt, dict):
            errors.append("RECEIPT_INVALID")
            continue
        snapshot_id = receipt.get("snapshot_id")
        action = actions.get(snapshot_id)
        if not isinstance(action, dict):
            errors.append("RECEIPT_UNBOUND_SNAPSHOT")
            continue
        if any(
            receipt.get(key) != action.get(key)
            for key in ("action_id", "token_id", "candidate_id")
        ) or receipt.get("candidate_manifest_hash") != manifests.get(snapshot_id):
            errors.append("RECEIPT_BINDING_MISMATCH")
            continue
        status = receipt.get("status")
        if status == "APPLIED" and _is_sha256(receipt.get("route_digest")):
            applied_receipts += 1
            bound_receipts += 1
        elif status == "REJECTED" and isinstance(receipt.get("rejection_reason"), str):
            rejected_receipts += 1
            bound_receipts += 1
        else:
            errors.append("RECEIPT_STATUS_INVALID")
    if applied_receipts < 1:
        errors.append("NO_APPLIED_NATIVE_ROUTE_RECEIPT")

    command_agents = 0
    moving_agents = 0
    for agent_id in agent_ids:
        row = execution.get(str(agent_id))
        if not isinstance(row, dict):
            errors.append("EXECUTION_AGENT_EVIDENCE_MISSING")
            continue
        if _as_positive_int(row.get("odom_messages")) is None:
            errors.append("EXECUTION_ODOMETRY_MISSING")
        if _as_positive_int(row.get("position_command_messages")) is None:
            errors.append("EXECUTION_COMMAND_MISSING")
        else:
            command_agents += 1
        displacement = row.get("max_displacement_m")
        if (
            not isinstance(displacement, (int, float))
            or isinstance(displacement, bool)
            or displacement <= 0.0
        ):
            errors.append("EXECUTION_DISPLACEMENT_MISSING")
        else:
            moving_agents += 1

    report_status = "PASS" if not errors else "NOT_READY"
    windows_with_two_or_more = sum(count >= 2 for count in legal_counts)
    return {
        "schema_version": C2_OVERLAY_RUNTIME_ADMISSION_SCHEMA_VERSION,
        "status": report_status,
        "evidence_scope": "aggregate_only",
        "source_runtime_evidence_sha256": _sha256(runtime_evidence_path),
        "agent_count": len(agent_ids),
        "observed_agent_count": len(agent_ids),
        "decision_windows": len(candidate_counts),
        "windows_with_any_legal_candidate": sum(count >= 1 for count in legal_counts),
        "windows_with_two_or_more_legal_candidates": windows_with_two_or_more,
        "candidate_count": {
            "total": sum(candidate_counts),
            "minimum_per_window": min(candidate_counts) if candidate_counts else 0,
            "maximum_per_window": max(candidate_counts) if candidate_counts else 0,
        },
        "legal_mask": {
            "legal_entries": sum(legal_counts),
            "masked_entries": sum(
                total - legal
                for total, legal in zip(candidate_counts, legal_counts, strict=True)
            ),
        },
        "actions_issued": action_count,
        "receipts": {
            "bound": bound_receipts,
            "applied": applied_receipts,
            "rejected": rejected_receipts,
        },
        "execution_agents_with_commands": command_agents,
        "execution_agents_with_measured_motion": moving_agents,
        "candidate_diversity_status": (
            "NOT_READY"
            if windows_with_two_or_more != len(candidate_counts)
            else "NOT_SUFFICIENT_FOR_BENCHMARK_ADMISSION"
        ),
        "issues": sorted(set(errors)),
        "claim_limit": (
            "Runtime overlay selection-interface admission only. This aggregate contains no "
            "target truth, poses, source-observation IDs, candidate IDs, state hashes or route "
            "geometry. It does not establish per-window candidate diversity, task validity, "
            "baseline fairness, QD/RL/RFG benefit, or benchmark performance."
        ),
    }
