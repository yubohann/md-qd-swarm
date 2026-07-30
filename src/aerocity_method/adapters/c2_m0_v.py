"""C2-specific M0-V task-validity readiness gate.

This gate is intentionally conservative. Current C2 evidence proves public
occupied-surface map progress in three scenes, not target-search validity or
method performance.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aerocity_method.adapters.c2 import C2Protocol
from aerocity_method.contracts.io import read_json_object, require_identifier
from aerocity_method.evaluation.validity import EvaluationValidityEvidence, evaluate_validity

C2_M0_V_SCHEMA_VERSION = "c2-m0-v-validity-gate-v1"
KNOWN_BLOCKER_IDS = frozenset(
    {
        "TARGET_SEARCH_SEMANTICS_MISSING",
        "SCENE_ASSET_RESET_AUDIT_MISSING",
        "TARGET_OPPORTUNITY_AUDIT_MISSING",
        "ORACLE_BRACKET_MISSING",
        "OVERLAY_RUNTIME_ADMISSION_MISSING",
        "BASELINE_BRACKET_MISSING",
        "FORMAL_FAILURE_DENOMINATOR_MISSING",
    }
)


@dataclass(frozen=True, slots=True)
class ValidityBlocker:
    blocker_id: str
    reason: str
    required_evidence: tuple[str, ...]

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ValidityBlocker:
        expected = {"blocker_id", "reason", "required_evidence"}
        if set(payload) != expected:
            raise ValueError("C2 M0-V blocker fields mismatch")
        return cls(
            blocker_id=str(payload["blocker_id"]),
            reason=str(payload["reason"]),
            required_evidence=tuple(str(row) for row in payload["required_evidence"]),
        )

    def validate(self) -> list[str]:
        errors: list[str] = []
        require_identifier(self.blocker_id, "C2 M0-V blocker_id")
        if self.blocker_id not in KNOWN_BLOCKER_IDS:
            errors.append("UNKNOWN_BLOCKER")
        if not self.reason.strip():
            errors.append("BLOCKER_REASON_MISSING")
        if not self.required_evidence or any(
            not evidence.strip() for evidence in self.required_evidence
        ):
            errors.append("REQUIRED_EVIDENCE_MISSING")
        return errors


def _read_optional_json(root: Path, relative: str, errors: list[str], label: str) -> dict[str, Any]:
    path = root / relative
    if not path.is_file():
        errors.append(f"{label}_MISSING")
        return {}
    return read_json_object(path)


def _task_progress_summary(root: Path, audit: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
    rows: list[dict[str, Any]] = []
    all_budgets_registered = True
    for case in audit.get("task_progress_cases", ()):
        if not isinstance(case, dict):
            continue
        progress_path = root / str(case.get("task_progress_path", ""))
        summary_path = root / str(case.get("summary_path", ""))
        progress = read_json_object(progress_path) if progress_path.is_file() else {}
        summary = read_json_object(summary_path) if summary_path.is_file() else {}
        team_progress = progress.get("team_map_progress", {})
        growth = (
            team_progress.get("team_occupied_surface_voxel_union_growth")
            if isinstance(team_progress, dict)
            else None
        )
        budget_present = bool(summary.get("resource_limits")) and bool(
            summary.get("runtime_gate")
        )
        all_budgets_registered = all_budgets_registered and budget_present
        rows.append(
            {
                "case_id": case.get("case_id"),
                "scene": case.get("scene"),
                "status": case.get("status"),
                "minimum_growth_voxels": case.get("minimum_growth_voxels"),
                "team_occupied_surface_voxel_union_growth": growth,
                "public_streams_ready": (
                    team_progress.get("all_streams_ready")
                    if isinstance(team_progress, dict)
                    else None
                ),
                "budget_registered": budget_present,
                "claim_limit": progress.get("claim_limit"),
            }
        )
    return rows, all_budgets_registered


def _validity_evidence(
    *,
    protocol: C2Protocol,
    protocol_audit_passed: bool,
    history_gate_passed: bool,
    observation_schema_passed: bool,
    scene_reset_passed: bool,
    scene_reset_report: dict[str, Any],
    all_budgets_registered: bool,
    progress_rows: list[dict[str, Any]],
    blockers: tuple[ValidityBlocker, ...],
) -> EvaluationValidityEvidence:
    # Public progress covers scene/topology variation only. The target-search
    # fields remain zero until C2 has an admitted target/opportunity/oracle layer.
    split_count = len(protocol.scene_splits)
    progress_growths = [
        float(row["team_occupied_surface_voxel_union_growth"])
        for row in progress_rows
        if isinstance(row.get("team_occupied_surface_voxel_union_growth"), int)
    ]
    growth_range = max(progress_growths) - min(progress_growths) if progress_growths else 0.0
    return EvaluationValidityEvidence(
        scene_validator_passed=scene_reset_passed,
        reset_stable=scene_reset_report.get("reset_stable") is True,
        asset_closure_passed=scene_reset_report.get("asset_closure_passed") is True,
        targets_total=0,
        legal_targets=0,
        reachable_targets=0,
        observable_targets=0,
        opportunities_total=0,
        oracle_feasible_instances=0,
        oracle_total_instances=0,
        random_score=0.0,
        strong_baseline_score=0.0,
        oracle_score=0.0,
        score_floor=0.0,
        score_ceiling=1.0,
        richness_ranges=(
            ("scene_split_count", float(split_count)),
            ("public_map_progress_growth_range", growth_range),
        ),
        metric_monotonic=False,
        split_registered=True,
        budget_registered=all_budgets_registered,
        privileges_equal=False,
        failure_denominator_complete=False,
        independent_units=len(progress_rows),
        unresolved_contradictions=(),
    )


def audit_c2_m0_v(root: Path, config_path: Path) -> dict[str, Any]:
    root = root.resolve()
    config = read_json_object(config_path)
    errors: list[str] = []
    if config.get("schema_version") != C2_M0_V_SCHEMA_VERSION:
        errors.append("SCHEMA_VERSION_MISMATCH")
    if config.get("benchmark_id") != "C2-Explorer-MARSIM":
        errors.append("BENCHMARK_ID_MISMATCH")
    protocol_path = str(config.get("protocol_path", ""))
    audit_path = str(config.get("protocol_audit_path", ""))
    history_path = str(config.get("history_gate_path", ""))
    observation_schema_path = str(config.get("observation_schema_gate_path", ""))
    scene_reset_path = str(config.get("scene_reset_audit_path", ""))
    overlay_schema_path = str(config.get("overlay_schema_gate_path", ""))
    blockers = tuple(
        ValidityBlocker.from_dict(row) for row in config.get("required_open_blockers", ())
    )
    if not blockers:
        errors.append("OPEN_BLOCKERS_EMPTY")
    blocker_ids = {blocker.blocker_id for blocker in blockers}
    if len(blocker_ids) != len(blockers):
        errors.append("DUPLICATE_BLOCKER_ID")
    for blocker in blockers:
        errors.extend(f"{blocker.blocker_id}:{error}" for error in blocker.validate())

    try:
        protocol = C2Protocol.load(root / protocol_path)
    except Exception as exc:  # pragma: no cover - exercised through fail-closed tests.
        errors.append(f"PROTOCOL_LOAD_FAILED:{type(exc).__name__}")
        protocol = None
    protocol_audit = _read_optional_json(root, audit_path, errors, "PROTOCOL_AUDIT")
    history_gate = _read_optional_json(root, history_path, errors, "M0_H_HISTORY_GATE")
    observation_schema_gate = _read_optional_json(
        root,
        observation_schema_path,
        errors,
        "OBSERVATION_SCHEMA_GATE",
    )
    overlay_schema_gate = _read_optional_json(
        root,
        overlay_schema_path,
        errors,
        "OVERLAY_SCHEMA_GATE",
    )
    scene_reset_path_resolved = root / scene_reset_path
    scene_reset_gate = (
        read_json_object(scene_reset_path_resolved)
        if scene_reset_path and scene_reset_path_resolved.is_file()
        else {}
    )
    protocol_audit_passed = protocol_audit.get("status") == "PASS"
    history_gate_passed = history_gate.get("status") == "PASS"
    observation_schema_passed = observation_schema_gate.get("status") == "PASS"
    overlay_schema_passed = overlay_schema_gate.get("status") == "PASS"
    scene_reset_passed = scene_reset_gate.get("status") == "PASS"
    if not protocol_audit_passed:
        errors.append("PROTOCOL_AUDIT_NOT_PASS")
    if not history_gate_passed:
        errors.append("M0_H_HISTORY_GATE_NOT_PASS")
    if not observation_schema_passed:
        errors.append("OBSERVATION_SCHEMA_GATE_NOT_PASS")
    if not overlay_schema_passed:
        errors.append("OVERLAY_SCHEMA_GATE_NOT_PASS")
    expected_open_blockers = set(KNOWN_BLOCKER_IDS)
    if scene_reset_passed:
        expected_open_blockers.discard("SCENE_ASSET_RESET_AUDIT_MISSING")
    missing_required = sorted(expected_open_blockers - blocker_ids)
    unexpected_open = sorted(blocker_ids - expected_open_blockers)
    errors.extend(f"{blocker_id}:REQUIRED_BLOCKER_MISSING" for blocker_id in missing_required)
    errors.extend(f"{blocker_id}:RESOLVED_BLOCKER_STILL_OPEN" for blocker_id in unexpected_open)
    progress_rows, all_budgets_registered = _task_progress_summary(root, protocol_audit)
    progress_scenes = {
        str(row.get("scene")) for row in progress_rows if row.get("status") == "PASS"
    }
    protocol_scenes = set()
    if protocol is not None:
        protocol_scenes = {scene for _, scenes in protocol.scene_splits for scene in scenes}
    if progress_scenes != protocol_scenes:
        errors.append("TASK_PROGRESS_SCENE_COVERAGE_INCOMPLETE")
    if any(row.get("status") != "PASS" for row in progress_rows):
        errors.append("TASK_PROGRESS_CASE_NOT_PASS")
    if not all_budgets_registered:
        errors.append("TASK_PROGRESS_BUDGET_MISSING")

    if protocol is None:
        validity_report = {
            "status": "VALIDITY_NOT_READY",
            "reasons": ("PROTOCOL_UNAVAILABLE",),
            "aggregates": {},
        }
    else:
        evidence = _validity_evidence(
            protocol=protocol,
            protocol_audit_passed=protocol_audit_passed,
            history_gate_passed=history_gate_passed,
            observation_schema_passed=observation_schema_passed,
            scene_reset_passed=scene_reset_passed,
            scene_reset_report=scene_reset_gate,
            all_budgets_registered=all_budgets_registered,
            progress_rows=progress_rows,
            blockers=blockers,
        )
        validity_report = evaluate_validity(evidence).to_dict()

    precondition_status = "PASS" if not errors else "NOT_READY"
    return {
        "schema_version": C2_M0_V_SCHEMA_VERSION,
        "benchmark_id": "C2-Explorer-MARSIM",
        "status": "VALIDITY_NOT_READY",
        "precondition_status": precondition_status,
        "precondition_errors": sorted(set(errors)),
        "passed_preconditions": {
            "protocol_loaded": protocol is not None,
            "protocol_audit_passed": protocol_audit_passed,
            "history_gate_passed": history_gate_passed,
            "observation_schema_gate_passed": observation_schema_passed,
            "overlay_schema_gate_passed": overlay_schema_passed,
            "scene_reset_audit_passed": scene_reset_passed,
            "task_progress_scene_count": len(progress_scenes),
            "task_progress_scenes": sorted(progress_scenes),
            "budget_registered": all_budgets_registered,
            "split_registered": protocol is not None,
            "public_stream_rule": "/sdf_map/occupancy_all_<agent_id>",
        },
        "open_blockers": [
            {
                "blocker_id": blocker.blocker_id,
                "reason": blocker.reason,
                "required_evidence": list(blocker.required_evidence),
            }
            for blocker in blockers
        ],
        "task_progress_witnesses": progress_rows,
        "validity_report": validity_report,
        "claim_limit": (
            "M0-V readiness only. Current C2 evidence proves public occupied-surface "
            "progress in three scenes; it does not prove target-search validity, "
            "adapter readiness, method performance, QD/RL/RFG benefit or overlay safety."
        ),
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Audit C2 M0-V task-validity readiness")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_c2_m0_v(args.root, args.config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "precondition_status": report["precondition_status"],
                "open_blockers": len(report["open_blockers"]),
            }
        )
    )
    return 0 if report["precondition_status"] == "PASS" else 8


if __name__ == "__main__":
    raise SystemExit(main())
