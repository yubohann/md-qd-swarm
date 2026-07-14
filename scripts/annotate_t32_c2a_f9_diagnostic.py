"""Attach a fail-closed C2a F9 diagnostic interpretation to frozen artifacts.

Historical C2 v2 jobs force exactly one ordered non-default action.  That
action was selected from the F9 public-state sampling stratum, so the result
can describe activation/discrimination telemetry only.  It cannot estimate a
CandidateSet best-action upper bound and can never unlock C3/C4.

This tool creates a separate annotation artifact.  It never rewrites a frozen
JobManifest, parallel summary, result, or log.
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.experiment_protocol import (  # noqa: E402
    DEFAULT_CONTRACT_PATH,
    load_t32_machine_contract,
)


HISTORICAL_ROOT = (
    ROOT
    / "paper_notes"
    / "t32_phase03_forced_oracle_hybrid_lineagefix4_20260711"
)
DEFAULT_JOB_MANIFEST = HISTORICAL_ROOT / "c2_oracle_job_manifest.json"
DEFAULT_PARALLEL_SUMMARY = HISTORICAL_ROOT / "u440_parallel" / "forced_oracle_parallel_summary.json"
DEFAULT_OUTPUT = HISTORICAL_ROOT / "c2a_f9_diagnostic_gate.json"
CURRENT_ACTOROFF_RUNNER = ROOT / "scripts" / "run_t32_phase03_actoroff_micro_live.py"

ANNOTATION_SCHEMA = "md_qd_swarm_t32_c2a_f9_diagnostic_annotation_v1"
MANIFEST_SCHEMA = "md_qd_swarm_t32_forced_oracle_job_manifest_v2"
SUMMARY_SCHEMA = "md_qd_swarm_t32_forced_oracle_parallel_summary_v2"
CANDIDATE_SCHEMA = "md_qd_swarm_t32_forced_candidate_rollout_job_manifest_v1"


class AnnotationError(ValueError):
    """A historical artifact is not safe to classify as C2a."""


def _reject_non_finite(value: str) -> None:
    raise AnnotationError(f"Non-finite JSON number is forbidden: {value}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, value in pairs:
        if key in payload:
            raise AnnotationError(f"Duplicate JSON key is forbidden: {key!r}")
        payload[key] = value
    return payload


def _read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            payload = json.load(
                handle,
                parse_constant=_reject_non_finite,
                object_pairs_hook=_reject_duplicate_keys,
            )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AnnotationError(f"Cannot read JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise AnnotationError(f"Expected JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise AnnotationError(f"Cannot hash {path}: {exc}") from exc


def _canonical_sha256(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _resolve(path_text: str, *, base: Path = ROOT) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def _source(path: Path) -> dict[str, Any]:
    return {
        "path": _relative(path),
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
    }


def _atomic_write(path: Path, payload: dict[str, Any]) -> None:
    content = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _as_int(value: Any, *, field: str) -> int:
    if isinstance(value, bool):
        raise AnnotationError(f"{field} must be an integer, not bool")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise AnnotationError(f"{field} must be an integer: {value!r}") from exc


def _binding_key(row: dict[str, Any]) -> tuple[int, str, int, str, str]:
    binding = dict(row.get("matched_public_state_replay_binding") or row.get("replay_binding") or {})
    return (
        _as_int(row.get("seed", binding.get("seed")), field="seed"),
        str(row.get("decision_context", binding.get("decision_context", ""))),
        _as_int(
            row.get("decision_update_index", binding.get("decision_update_index")),
            field="decision_update_index",
        ),
        str(row.get("candidate_set_hash", binding.get("candidate_set_hash", ""))),
        str(binding.get("public_state_hash", "")),
    )


def _action_for_role(job: dict[str, Any], role: str) -> str:
    matches = [
        str(action.get("action_id", ""))
        for raw in list(job.get("forced_actions") or [])
        if isinstance(raw, dict)
        for action in [dict(raw)]
        if str(action.get("role", "")) == role
    ]
    if len(matches) != 1 or not matches[0]:
        raise AnnotationError(f"{job.get('job_id', '<unknown>')}: expected one {role} action")
    return matches[0]


def _read_failure_reason(record: dict[str, Any]) -> str:
    output_dir = _resolve(str(record.get("output_dir") or ""))
    stderr_path = output_dir / "stderr.log"
    if not stderr_path.is_file():
        return "missing_stderr"
    try:
        stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise AnnotationError(f"Cannot read {stderr_path}: {exc}") from exc
    return "stale_source_runner" if "stale source runner" in stderr.lower() else "unclassified_execution_failure"


def _latest_records(summary: dict[str, Any], jobs: dict[str, dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for raw in list(summary.get("records") or []):
        if not isinstance(raw, dict):
            raise AnnotationError("Parallel summary has a non-object record")
        record = dict(raw)
        job_id = str(record.get("job_id") or "")
        role = str(record.get("action_role") or "")
        if job_id not in jobs:
            raise AnnotationError(f"Parallel summary references unknown job {job_id!r}")
        if role not in {"forced_default_anchor", "forced_nondefault_candidate"}:
            raise AnnotationError(f"Parallel summary has unsupported C2a role {role!r}")
        _action_for_role(jobs[job_id], role)
        key = (job_id, role)
        attempt = _as_int(record.get("attempt"), field=f"{job_id}/{role}.attempt")
        previous = latest.get(key)
        if previous is None or attempt > _as_int(previous.get("attempt"), field=f"{job_id}/{role}.attempt"):
            latest[key] = record
        elif attempt == _as_int(previous.get("attempt"), field=f"{job_id}/{role}.attempt"):
            raise AnnotationError(f"Parallel summary has duplicate latest attempt for {job_id}/{role}")
    return latest


def _candidate_rows(candidate_manifest: dict[str, Any]) -> dict[tuple[int, str, int, str, str], dict[str, Any]]:
    rows: dict[tuple[int, str, int, str, str], dict[str, Any]] = {}
    for raw in list(candidate_manifest.get("jobs") or []):
        if not isinstance(raw, dict):
            raise AnnotationError("Candidate manifest has a non-object job")
        row = dict(raw)
        key = _binding_key(row)
        if not all(key):
            raise AnnotationError(f"Candidate manifest has incomplete replay binding: {key}")
        if key in rows:
            raise AnnotationError(f"Candidate manifest has duplicate replay binding: {key}")
        rows[key] = row
    if not rows:
        raise AnnotationError("Candidate manifest has zero jobs")
    return rows


def _historical_job_report(
    job: dict[str, Any],
    candidate_row: dict[str, Any],
    latest_records: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    job_id = str(job.get("job_id") or "")
    if not job_id:
        raise AnnotationError("C2a manifest job has no job_id")
    actions = list(job.get("forced_actions") or [])
    if len(actions) != 2:
        raise AnnotationError(f"{job_id}: C2a must have exactly two forced actions")
    if [str(dict(action).get("role", "")) for action in actions] != [
        "forced_default_anchor",
        "forced_nondefault_candidate",
    ]:
        raise AnnotationError(f"{job_id}: C2a forced action roles are not the historical two-action layout")
    default_action = _action_for_role(job, "forced_default_anchor")
    selected_action = _action_for_role(job, "forced_nondefault_candidate")
    selected = [str(value) for value in list(candidate_row.get("forced_candidate_action_ids") or [])]
    if len(selected) < 2 or selected[0] != default_action or selected[1] != selected_action:
        raise AnnotationError(
            f"{job_id}: manifest does not bind to the historical default + first ordered alternative"
        )
    f9 = dict(candidate_row.get("f9_oracle_sampling_stratum") or {})
    f9_actions = {str(value) for value in list(f9.get("forced_pair_action_ids") or [])}
    if selected_action not in f9_actions:
        raise AnnotationError(f"{job_id}: selected alternative is not in the F9 forced-pair stratum")
    if not (
        str(f9.get("role")) == "post_build_public_state_annotation_only"
        and not bool(f9.get("candidate_membership_changed"))
        and not bool(f9.get("actor_feature_included"))
        and not bool(f9.get("target_coordinates_used"))
    ):
        raise AnnotationError(f"{job_id}: F9 annotation boundary is not diagnostic-only")
    role_records: dict[str, dict[str, Any]] = {}
    for role in ("forced_default_anchor", "forced_nondefault_candidate"):
        record = latest_records.get((job_id, role))
        if record is None:
            role_records[role] = {
                "status": "missing_parallel_record",
                "execution_ok": False,
                "attempt": None,
                "returncode": None,
            }
            continue
        execution_ok = bool(record.get("execution_ok"))
        status = "execution_ready" if execution_ok else _read_failure_reason(record)
        role_records[role] = {
            "status": status,
            "execution_ok": execution_ok,
            "attempt": _as_int(record.get("attempt"), field=f"{job_id}/{role}.attempt"),
            "returncode": _as_int(record.get("returncode"), field=f"{job_id}/{role}.returncode"),
            "output_dir": _relative(_resolve(str(record.get("output_dir") or ""))),
        }
    return {
        "job_id": job_id,
        "seed": _as_int(job.get("seed"), field=f"{job_id}.seed"),
        "decision_context": str(job.get("decision_context") or ""),
        "decision_update_index": _as_int(
            job.get("decision_update_index"), field=f"{job_id}.decision_update_index"
        ),
        "selected_nondefault_action_id": selected_action,
        "selected_nondefault_interpretation": "historical_f9_sampling_stratum_first_ordered_alternative",
        "selection_binding": {
            "candidate_manifest_forced_action_index": 1,
            "candidate_manifest_selection_reason": str(candidate_row.get("selection_reason") or ""),
            "f9_detector_version": str(f9.get("detector_version") or ""),
            "f9_forced_pair_action_ids": sorted(f9_actions),
        },
        "execution": role_records,
    }


def _completed_pair_telemetry(summary: dict[str, Any], reports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    report_by_job = {str(report["job_id"]): report for report in reports}
    telemetry: list[dict[str, Any]] = []
    for raw in list(summary.get("comparisons") or []):
        if not isinstance(raw, dict):
            raise AnnotationError("Parallel summary has a non-object comparison")
        comparison = dict(raw)
        job_id = str(comparison.get("job_id") or "")
        report = report_by_job.get(job_id)
        if report is None:
            raise AnnotationError(f"Parallel summary comparison references unknown job {job_id!r}")
        execution = dict(report.get("execution") or {})
        if not (
            bool(dict(execution.get("forced_default_anchor") or {}).get("execution_ok"))
            and bool(dict(execution.get("forced_nondefault_candidate") or {}).get("execution_ok"))
        ):
            continue
        delta = comparison.get("alternative_minus_anchor_confirmed_u440")
        if not isinstance(delta, (int, float)) or isinstance(delta, bool):
            raise AnnotationError(f"{job_id}: completed pair lacks numeric U440 delta")
        telemetry.append(
            {
                "job_id": job_id,
                "seed": int(report["seed"]),
                "f9_selected_alternative_minus_default_confirmed_u440": float(delta),
                "interpretation": "F9 diagnostic telemetry only; excluded from useful-slate headroom estimand.",
            }
        )
    return telemetry


def build_annotation(job_manifest_path: Path, summary_path: Path) -> dict[str, Any]:
    manifest = _read_json(job_manifest_path)
    summary = _read_json(summary_path)
    if str(manifest.get("schema")) != MANIFEST_SCHEMA:
        raise AnnotationError(f"Expected C2a manifest schema {MANIFEST_SCHEMA}, got {manifest.get('schema')!r}")
    if str(summary.get("schema")) != SUMMARY_SCHEMA:
        raise AnnotationError(f"Expected C2a summary schema {SUMMARY_SCHEMA}, got {summary.get('schema')!r}")
    source_candidate = dict(manifest.get("source_candidate_manifest_v1") or {})
    candidate_path = _resolve(str(source_candidate.get("path") or ""))
    if not candidate_path.is_file():
        raise AnnotationError(f"C2a candidate manifest is missing: {candidate_path}")
    if str(source_candidate.get("sha256") or "") != _sha256(candidate_path):
        raise AnnotationError("C2a candidate manifest hash is stale")
    candidate_manifest = _read_json(candidate_path)
    if str(candidate_manifest.get("schema")) != CANDIDATE_SCHEMA:
        raise AnnotationError(f"Expected candidate manifest schema {CANDIDATE_SCHEMA}")
    candidate_by_key = _candidate_rows(candidate_manifest)
    jobs: dict[str, dict[str, Any]] = {}
    for raw in list(manifest.get("jobs") or []):
        if not isinstance(raw, dict):
            raise AnnotationError("C2a manifest has a non-object job")
        job = dict(raw)
        job_id = str(job.get("job_id") or "")
        if not job_id or job_id in jobs:
            raise AnnotationError(f"C2a manifest has absent or duplicate job_id {job_id!r}")
        jobs[job_id] = job
    if not jobs:
        raise AnnotationError("C2a manifest has zero jobs")
    if _as_int(summary.get("task_count"), field="summary.task_count") != len(jobs) * 2:
        raise AnnotationError("C2a parallel summary task count does not match the two-action manifest")
    latest_records = _latest_records(summary, jobs)
    reports: list[dict[str, Any]] = []
    for job in jobs.values():
        key = _binding_key(job)
        candidate_row = candidate_by_key.get(key)
        if candidate_row is None:
            raise AnnotationError(f"{job['job_id']}: no matching v1 candidate-manifest replay binding")
        reports.append(_historical_job_report(job, candidate_row, latest_records))
    telemetry = _completed_pair_telemetry(summary, reports)
    execution_rows = [
        row
        for report in reports
        for row in dict(report.get("execution") or {}).values()
    ]
    completed_rows = sum(bool(row.get("execution_ok")) for row in execution_rows)
    stale_rows = sum(str(row.get("status")) == "stale_source_runner" for row in execution_rows)
    unknown_rows = sum(
        str(row.get("status")) in {"missing_parallel_record", "unclassified_execution_failure"}
        for row in execution_rows
    )
    if completed_rows != _as_int(summary.get("completed_execution_ready_rows"), field="summary.completed_execution_ready_rows"):
        raise AnnotationError("C2a summary completed-row count disagrees with latest per-role records")
    if unknown_rows:
        execution_status = "partial_execution_with_unclassified_failure"
    elif stale_rows:
        execution_status = "partial_execution_invalidated_by_source_runner_version_change"
    elif completed_rows == len(execution_rows):
        execution_status = "complete_execution_diagnostic_only"
    else:
        execution_status = "incomplete_execution_without_classification"
    source_runner_hashes = sorted(
        {
            str(dict(job.get("source_actoroff") or {}).get("runner_sha256") or "")
            for job in jobs.values()
        }
    )
    if not all(len(value) == 64 for value in source_runner_hashes):
        raise AnnotationError("C2a source actor-off runner hash is absent or malformed")
    current_runner_hash = _sha256(CURRENT_ACTOROFF_RUNNER)
    contract = load_t32_machine_contract(DEFAULT_CONTRACT_PATH)
    c2a_gate = dict((contract.get("gate_registry") or {}).get("G_C2A_F9_DIAGNOSTIC") or {})
    c2b_micro_gate = dict((contract.get("gate_registry") or {}).get("G_C2B_SLATE_MICRO") or {})
    c2b_confirmatory_gate = dict(
        (contract.get("gate_registry") or {}).get("G_C2B_SLATE_CONFIRMATORY") or {}
    )
    if not c2a_gate or str(c2a_gate.get("unlocks")) != "none":
        raise AnnotationError("Current machine contract does not preserve C2a as no-unlock diagnostic")
    if not c2b_micro_gate or not c2b_confirmatory_gate:
        raise AnnotationError("Current machine contract has no C2b replacement gates")
    payload: dict[str, Any] = {
        "schema": ANNOTATION_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "diagnostic_annotation_complete_no_unlock",
        "diagnostic_only": True,
        "unlocks": None,
        "retrain_permission": False,
        "headroom_estimand_evaluable": False,
        "headroom_conclusion": "not_evaluable_from_single_F9_selected_alternative",
        "required_successor": "G_C2B_SLATE_MICRO_then_G_C2B_SLATE_CONFIRMATORY",
        "machine_contract": _source(Path(DEFAULT_CONTRACT_PATH)),
        "gate_policy": {
            "c2a": c2a_gate,
            "c2b_micro": c2b_micro_gate,
            "c2b_confirmatory": c2b_confirmatory_gate,
        },
        "sources": {
            "historical_c2a_job_manifest": _source(job_manifest_path),
            "historical_c2a_parallel_summary": _source(summary_path),
            "historical_v1_candidate_manifest": _source(candidate_path),
        },
        "execution_status": execution_status,
        "execution_counts": {
            "planned_rows": len(execution_rows),
            "completed_execution_ready_rows": completed_rows,
            "stale_source_runner_rows": stale_rows,
            "unclassified_or_missing_rows": unknown_rows,
            "completed_paired_f9_diagnostic_rows": len(telemetry),
        },
        "historical_source_runner_binding": {
            "runner_path": _relative(CURRENT_ACTOROFF_RUNNER),
            "frozen_manifest_runner_sha256s": source_runner_hashes,
            "current_runner_sha256": current_runner_hash,
            "matches_current_runner": current_runner_hash in source_runner_hashes,
            "failure_interpretation": (
                "A stale source runner is an execution-version invalidation. It is not an algorithm, "
                "F9, CandidateSet, or oracle-effect failure."
            ),
        },
        "scenario_coverage": {
            "observed_profile_ids": sorted(
                {
                    str(dict(job.get("episode_input") or {}).get("profile_id") or "")
                    for job in jobs.values()
                }
            ),
            "historical_scope": "G1T1_hybrid_only_inferred_from_registered_profile",
            "g0t1_seed_count": 0,
            "g1t1_seed_count": len(jobs),
            "gx_t_interaction_estimable": False,
            "c2b_required_scenario_cells": list(c2b_micro_gate.get("required_scenario_cells") or []),
        },
        "jobs": reports,
        "completed_pair_diagnostic_telemetry": telemetry,
        "claim_boundary": [
            "C2a historical v2 has one forced non-default action per matched public state.",
            "That action is the first ordered F9 sampling-stratum alternative, not a useful-slate maximum.",
            "A tie, positive delta, negative delta, partial completion, or execution invalidation cannot establish or deny CandidateSet best-action headroom.",
            "C2a never unlocks C3/C4; only the pre-registered C2b useful-slate micro and confirmatory gates can progress the pipeline.",
        ],
    }
    payload["annotation_payload_sha256"] = _canonical_sha256(payload)
    return payload


def validate_annotation(path: Path) -> dict[str, Any]:
    annotation = _read_json(path)
    if str(annotation.get("schema")) != ANNOTATION_SCHEMA:
        raise AnnotationError(f"Wrong annotation schema: {annotation.get('schema')!r}")
    if not bool(annotation.get("diagnostic_only")):
        raise AnnotationError("C2a annotation must be diagnostic_only")
    if annotation.get("unlocks") is not None or bool(annotation.get("retrain_permission")):
        raise AnnotationError("C2a annotation cannot unlock retraining")
    if bool(annotation.get("headroom_estimand_evaluable")):
        raise AnnotationError("C2a annotation cannot evaluate useful-slate headroom")
    if str(annotation.get("required_successor")) != "G_C2B_SLATE_MICRO_then_G_C2B_SLATE_CONFIRMATORY":
        raise AnnotationError("C2a annotation has the wrong successor gate")
    expected_hash = str(annotation.get("annotation_payload_sha256") or "")
    body = dict(annotation)
    body.pop("annotation_payload_sha256", None)
    if expected_hash != _canonical_sha256(body):
        raise AnnotationError("C2a annotation payload hash is stale")
    for source_name, raw in dict(annotation.get("sources") or {}).items():
        source = dict(raw or {})
        source_path = _resolve(str(source.get("path") or ""))
        if not source_path.is_file() or str(source.get("sha256") or "") != _sha256(source_path):
            raise AnnotationError(f"C2a annotation source is stale: {source_name}")
    # This is historical provenance rather than a promotion input.  Later
    # machine-contract versions must not invalidate a no-unlock annotation or
    # tempt callers to rewrite frozen C2a sources just to obtain a new hash.
    machine = dict(annotation.get("machine_contract") or {})
    machine_hash = str(machine.get("sha256") or "").lower()
    if not str(machine.get("path") or "") or len(machine_hash) != 64 or any(
        char not in "0123456789abcdef" for char in machine_hash
    ):
        raise AnnotationError("C2a annotation lacks valid historical machine-contract provenance")
    return annotation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build_parser = subparsers.add_parser("build", help="Write a separate C2a diagnostic annotation")
    build_parser.add_argument("--job-manifest", default=str(DEFAULT_JOB_MANIFEST))
    build_parser.add_argument("--parallel-summary", default=str(DEFAULT_PARALLEL_SUMMARY))
    build_parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    validate_parser = subparsers.add_parser("validate", help="Validate an existing annotation without rewriting it")
    validate_parser.add_argument("--annotation", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    try:
        if args.command == "validate":
            annotation = validate_annotation(_resolve(args.annotation))
            print(
                json.dumps(
                    {
                        "status": "pass",
                        "gate_status": annotation["gate_status"],
                        "execution_status": annotation["execution_status"],
                        "retrain_permission": annotation["retrain_permission"],
                    },
                    sort_keys=True,
                )
            )
            return 0
        job_manifest = _resolve(args.job_manifest)
        parallel_summary = _resolve(args.parallel_summary)
        output = _resolve(args.output)
        if output.resolve() in {job_manifest.resolve(), parallel_summary.resolve()}:
            raise AnnotationError("Annotation output must not overwrite a frozen historical source artifact")
        annotation = build_annotation(job_manifest, parallel_summary)
        _atomic_write(output, annotation)
        validate_annotation(output)
        print(
            json.dumps(
                {
                    "status": "written",
                    "output": _relative(output),
                    "gate_status": annotation["gate_status"],
                    "execution_status": annotation["execution_status"],
                    "retrain_permission": annotation["retrain_permission"],
                },
                sort_keys=True,
            )
        )
        return 0
    except AnnotationError as exc:
        print(f"C2a annotation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
