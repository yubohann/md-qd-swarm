"""Close a preregistered C2b micro when its success gate is unreachable.

This auditor is deliberately narrower than the complete-study C2b auditor.  It
accepts a partially executed *micro* only when all retained complete slates pass
the frozen execution, lineage, visual-integrity, external-contact and U440 data
contracts, and a preregistered per-scenario positive-seed requirement has become
mathematically unreachable.  Missing rows are never imputed as zero-return
scientific outcomes: started rows are classified as interrupted execution and
unstarted rows as stopped-by-futility.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import audit_t32_c2b_slate_oracle as parent  # noqa: E402


PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
MACHINE = PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"
BUILDER = ROOT / "scripts" / "build_t32_c2b_v4_timeout_slate_job_manifest.py"
LIVE_RUNNER = ROOT / "scripts" / "run_t32_c2b_v4_timeout_slate_oracle_live.py"
PARALLEL_RUNNER = ROOT / "scripts" / "run_t32_c2b_v4_timeout_slate_oracle_parallel.py"
MANIFEST_SCHEMA = "md_qd_swarm_t32_c2b_v4_timeout_slate_job_manifest_v1"
PLAN_SCHEMA = "md_qd_swarm_t32_c2b_slate_parallel_plan_v2"
SUMMARY_SCHEMA = "md_qd_swarm_t32_c2b_micro_early_futility_summary_v1"
GATE_SCHEMA = "md_qd_swarm_t32_c2b_slate_oracle_gate_v2"
USEFUL_ROLES = parent.USEFUL_ROLES
REQUIRED_ROLES = parent.REQUIRED_ROLES


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def latest_attempt_dir(plan_dir: Path, job_id: str, role: str) -> Path | None:
    role_dir = plan_dir / job_id / role
    attempts = sorted(
        (path for path in role_dir.glob("attempt_*") if path.is_dir()),
        key=lambda path: int(path.name.split("_", 1)[1]),
    )
    return attempts[-1] if attempts else None


def partial_record(
    *,
    result_path: Path,
    result: dict[str, Any],
    job_index: int,
    row_timeout_sec: int,
) -> dict[str, Any]:
    return {
        "job_id": result.get("job_id"),
        "job_index": job_index,
        "action_role": result.get("action_role"),
        "attempt": int(result_path.parent.name.split("_", 1)[1]),
        "row_timeout_sec": row_timeout_sec,
        "timed_out": False,
        "execution_ok": result.get("execution_ok") is True,
        "output_dir": str(result_path.parent.resolve()),
        "result_sha256": sha(result_path),
        "result_schema": result.get("schema"),
        "result_job_manifest_sha256": result.get("job_manifest_sha256"),
        "result_job_manifest_payload_sha256": result.get(
            "job_manifest_payload_sha256"
        ),
        "execution_configuration_sha256": result.get(
            "execution_configuration_sha256"
        ),
    }


def action_summary(result: dict[str, Any], action: dict[str, Any]) -> dict[str, Any]:
    telemetry = dict(result.get("quality_telemetry") or {})
    components = dict(telemetry.get("quality_components") or {})
    return {
        "role_id_frozen": str(result.get("action_role") or ""),
        "neutral_role_description": (
            "higher_proxy_risk_pair_member"
            if result.get("action_role") == "f9_tempting_hard_negative"
            else "lower_proxy_risk_pair_member"
            if result.get("action_role") == "f9_useful_peer"
            else "default_anchor"
            if result.get("action_role") == "forced_default_anchor"
            else "independent_mixed_opportunity_candidate"
        ),
        "candidate_rank_is_generator_order_not_value_rank": action.get(
            "candidate_rank"
        ),
        "candidate_sources": list(action.get("candidate_sources") or []),
        "f9_pair_role_frozen": action.get("f9_pair_role"),
        "confirmed_u440": parent.u440(result),
        "aurc_confirmed": parent.as_float(telemetry.get("aurc_confirmed")),
        "quality_diagnostic_only": parent.as_float(telemetry.get("quality")),
        "safety_rejected": parent.strict_bool(
            telemetry.get("quality_safety_rejected")
        ),
        "duplicate_coverage_rate_penalty": parent.as_float(
            components.get("duplicate_coverage_rate_penalty")
        ),
        "external_collider_max_force_n": parent.as_float(
            result.get("external_collider_max_force_n")
        ),
        "visual_integrity_pass": bool(
            dict(result.get("activation_checks") or {}).get(
                "visual_integrity_gate_pass"
            )
        ),
        "route_execution_ok": bool(
            dict(result.get("decision_lineage") or {}).get("route_execution_ok")
        ),
        "route_hash": dict(result.get("decision_lineage") or {}).get("route_hash"),
        "executed_route_hash": dict(result.get("decision_lineage") or {}).get(
            "executed_route_hash"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    parser.add_argument("--parallel-plan", required=True)
    parser.add_argument("--output-summary", required=True)
    parser.add_argument("--output-gate", required=True)
    args = parser.parse_args()

    manifest_path = Path(args.job_manifest).resolve()
    plan_path = Path(args.parallel_plan).resolve()
    summary_path = Path(args.output_summary).resolve()
    gate_path = Path(args.output_gate).resolve()

    validation = subprocess.run(
        [
            sys.executable,
            str(BUILDER),
            "validate",
            "--job-manifest",
            str(manifest_path),
            "--deep",
            "--quiet",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if validation.returncode:
        raise SystemExit(
            "C2b-v4 deep manifest validation failed: " + validation.stderr.strip()
        )

    manifest, plan, contract = read(manifest_path), read(plan_path), read(MACHINE)
    structural_errors: list[str] = []
    if manifest.get("schema") != MANIFEST_SCHEMA:
        structural_errors.append("wrong v4 JobManifest schema")
    if manifest.get("study_mode") != "micro":
        structural_errors.append("early futility is permitted only for micro mode")
    if plan.get("schema") != PLAN_SCHEMA:
        structural_errors.append("wrong parallel-plan schema")
    if str(plan.get("job_manifest_sha256") or "") != sha(manifest_path):
        structural_errors.append("parallel plan is not bound to JobManifest file")
    if str(plan.get("job_manifest_payload_sha256") or "") != str(
        manifest.get("payload_sha256") or ""
    ):
        structural_errors.append("parallel plan is not bound to JobManifest payload")
    if str(plan.get("parallel_runner_sha256") or "") != sha(PARALLEL_RUNNER):
        structural_errors.append("parallel plan was built by a stale v4 runner")
    if str(plan.get("live_runner_sha256") or "") != sha(LIVE_RUNNER):
        structural_errors.append("parallel plan references a stale v4 live runner")

    jobs = [dict(value) for value in list(manifest.get("jobs") or [])]
    tasks = [dict(value) for value in list(plan.get("tasks") or [])]
    expected_task_count = len(jobs) * len(REQUIRED_ROLES)
    if len(tasks) != expected_task_count or int(plan.get("task_count", -1)) != expected_task_count:
        structural_errors.append("parallel task count differs from frozen slate")

    parent.BUILDER = BUILDER
    parent.LIVE_RUNNER = LIVE_RUNNER
    parent.PARALLEL_RUNNER = PARALLEL_RUNNER
    parent.MANIFEST_SCHEMA = MANIFEST_SCHEMA

    records: list[dict[str, Any]] = []
    result_paths: dict[tuple[str, str], Path] = {}
    task_states: list[dict[str, Any]] = []
    for task in tasks:
        job_id = str(task.get("job_id") or "")
        role = str(task.get("action_role") or "")
        attempt_dir = latest_attempt_dir(plan_path.parent, job_id, role)
        result_path = attempt_dir / "c2b_slate_live_result.json" if attempt_dir else None
        if result_path is not None and result_path.is_file():
            result = read(result_path)
            record = partial_record(
                result_path=result_path,
                result=result,
                job_index=int(task.get("job_index", -1)),
                row_timeout_sec=int(task.get("row_timeout_sec", -1)),
            )
            records.append(record)
            result_paths[(job_id, role)] = result_path
            state = "completed_result_present"
        elif attempt_dir is not None:
            state = "interrupted_execution_no_result"
        else:
            state = "not_started_stopped_by_futility"
        task_states.append(
            {
                "job_id": job_id,
                "scenario_cell_id": next(
                    (str(job.get("scenario_cell_id")) for job in jobs if job.get("job_id") == job_id),
                    None,
                ),
                "seed": next(
                    (int(job.get("seed")) for job in jobs if job.get("job_id") == job_id),
                    None,
                ),
                "action_role": role,
                "state": state,
                "attempt_dir": rel(attempt_dir) if attempt_dir else None,
            }
        )

    partial_summary = {"records": records}
    complete_rows: list[dict[str, Any]] = []
    execution_errors: list[str] = []
    for job_index, job in enumerate(jobs):
        job_id = str(job.get("job_id") or "")
        if not all((job_id, role) in result_paths for role in REQUIRED_ROLES):
            continue
        values: dict[str, dict[str, Any]] = {}
        actions_by_role = {
            str(action.get("role")): dict(action)
            for action in list(job.get("forced_actions") or [])
        }
        for role in REQUIRED_ROLES:
            result, errors = parent.result_for(
                partial_summary,
                manifest_path=manifest_path,
                manifest=manifest,
                job_index=job_index,
                job=job,
                role=role,
            )
            execution_errors.extend(errors)
            if result is not None:
                force = parent.as_float(result.get("external_collider_max_force_n"))
                if force is None or force > 0.2:
                    execution_errors.append(
                        f"{job_id}/{role}: external collider force exceeds frozen 0.20 N gate"
                    )
                values[role] = action_summary(result, actions_by_role[role])
        if len(values) != len(REQUIRED_ROLES):
            continue
        default_u440 = float(values["forced_default_anchor"]["confirmed_u440"])
        useful_u440 = {
            role: float(values[role]["confirmed_u440"]) for role in USEFUL_ROLES
        }
        best_role = max(USEFUL_ROLES, key=lambda role: useful_u440[role])
        best_u440 = useful_u440[best_role]
        hard_u440 = float(values["f9_tempting_hard_negative"]["confirmed_u440"])
        lower_risk_u440 = float(values["f9_useful_peer"]["confirmed_u440"])
        complete_rows.append(
            {
                "job_id": job_id,
                "scenario_cell_id": str(job.get("scenario_cell_id")),
                "seed": int(job.get("seed")),
                "actions": values,
                "default_confirmed_u440": default_u440,
                "best_registered_useful_role_frozen": best_role,
                "best_registered_useful_confirmed_u440": best_u440,
                "best_registered_useful_minus_default_confirmed_u440": best_u440
                - default_u440,
                "higher_proxy_risk_minus_lower_proxy_risk_confirmed_u440": hard_u440
                - lower_risk_u440,
                "f9_legacy_label_inversion": hard_u440 >= lower_risk_u440,
            }
        )

    thresholds = dict(
        dict(contract.get("gate_registry") or {}).get("G_C2B_SLATE_MICRO") or {}
    )
    required_scenarios = [str(value) for value in manifest.get("required_scenario_cells") or []]
    required_n = int(thresholds.get("minimum_seeds_per_scenario", thresholds.get("minimum_seeds", 0)))
    min_positive_fraction = float(thresholds.get("minimum_positive_seed_fraction", 1.1))
    required_positive_count = math.ceil(required_n * min_positive_fraction - 1e-12)
    per_scenario: dict[str, dict[str, Any]] = {}
    unreachable_scenarios: list[str] = []
    for scenario in required_scenarios:
        planned_jobs = [job for job in jobs if str(job.get("scenario_cell_id")) == scenario]
        rows = [row for row in complete_rows if row["scenario_cell_id"] == scenario]
        deltas = [
            float(row["best_registered_useful_minus_default_confirmed_u440"])
            for row in rows
        ]
        positive_count = sum(delta > 0.0 for delta in deltas)
        remaining_seed_count = len(planned_jobs) - len(rows)
        maximum_achievable_positive_count = positive_count + remaining_seed_count
        reachable = maximum_achievable_positive_count >= required_positive_count
        if not reachable:
            unreachable_scenarios.append(scenario)
        per_scenario[scenario] = {
            "planned_seed_count": len(planned_jobs),
            "completed_full_slate_seed_count": len(rows),
            "positive_seed_count": positive_count,
            "remaining_seed_count": remaining_seed_count,
            "required_positive_seed_count": required_positive_count,
            "maximum_achievable_positive_seed_count": maximum_achievable_positive_count,
            "maximum_achievable_positive_fraction": (
                maximum_achievable_positive_count / required_n if required_n else 0.0
            ),
            "positive_fraction_gate_reachable": reachable,
            "observed_deltas_u440": deltas,
            "observed_median_delta_u440": statistics.median(deltas) if deltas else None,
        }

    task_state_counts = {
        state: sum(row["state"] == state for row in task_states)
        for state in (
            "completed_result_present",
            "interrupted_execution_no_result",
            "not_started_stopped_by_futility",
        )
    }
    mathematically_unreachable = bool(unreachable_scenarios)
    valid_terminal_futility = (
        not structural_errors
        and not execution_errors
        and bool(complete_rows)
        and mathematically_unreachable
    )
    gate_status = (
        "fail_c2b_micro_futility_mathematically_unreachable"
        if valid_terminal_futility
        else "fail_c2b_micro_futility_evidence_invalid"
    )

    summary = {
        "schema": SUMMARY_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "study_mode": "micro",
        "job_manifest": rel(manifest_path),
        "job_manifest_sha256": sha(manifest_path),
        "job_manifest_payload_sha256": manifest.get("payload_sha256"),
        "parallel_plan": rel(plan_path),
        "parallel_plan_sha256": sha(plan_path),
        "machine_contract": rel(MACHINE),
        "machine_contract_sha256": sha(MACHINE),
        "expected_action_rows": expected_task_count,
        "task_state_counts": task_state_counts,
        "task_states": task_states,
        "complete_full_slates": complete_rows,
        "completed_full_slate_count": len(complete_rows),
        "per_scenario": per_scenario,
        "unreachable_scenarios": unreachable_scenarios,
        "mathematically_unreachable": mathematically_unreachable,
        "structural_errors": structural_errors,
        "retained_result_contract_errors": execution_errors,
        "legacy_f9_label_inversion_count": sum(
            bool(row["f9_legacy_label_inversion"]) for row in complete_rows
        ),
        "legacy_f9_label_inversion_fraction": (
            sum(bool(row["f9_legacy_label_inversion"]) for row in complete_rows)
            / len(complete_rows)
            if complete_rows
            else None
        ),
        "scientific_failure_not_execution_failure": valid_terminal_futility,
        "claim_boundary": (
            "Only complete four-action slates are scientific rows. Interrupted and unstarted "
            "tasks are execution bookkeeping and are not imputed outcomes. Frozen F9 role IDs "
            "are retained for provenance, but their useful/hard-negative names are proxy labels, "
            "not return-value truth."
        ),
    }
    dump(summary_path, summary)

    gate_artifact = {
        "schema": GATE_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "micro",
        "job_manifest": rel(manifest_path),
        "job_manifest_sha256": sha(manifest_path),
        "job_manifest_payload_sha256": manifest.get("payload_sha256"),
        "summary": rel(summary_path),
        "summary_sha256": sha(summary_path),
        "machine_contract": rel(MACHINE),
        "machine_contract_sha256": sha(MACHINE),
        "gate_status": gate_status,
        "early_stop": True,
        "early_stop_reason": "preregistered_positive_seed_fraction_mathematically_unreachable",
        "unreachable_scenarios": unreachable_scenarios,
        "thresholds": thresholds,
        "per_scenario": per_scenario,
        "rows": complete_rows,
        "execution_errors": structural_errors + execution_errors,
        "completed_action_rows": task_state_counts["completed_result_present"],
        "expected_action_rows": expected_task_count,
        "interrupted_execution_action_rows": task_state_counts[
            "interrupted_execution_no_result"
        ],
        "not_started_action_rows": task_state_counts[
            "not_started_stopped_by_futility"
        ],
        "unlocks": None,
        "retrain_permission": False,
        "formal_qd_score_allowed": False,
        "paper_main_table_permission": False,
        "scientific_failure_not_execution_failure": valid_terminal_futility,
        "claim_boundary": (
            "This terminal micro failure blocks confirmatory scaling, C3 and C4. It does not "
            "prove RL is impossible; it falsifies the frozen proxy-ranked four-action slate as a "
            "reliable useful-headroom screen on this train-innerdev micro."
        ),
    }
    dump(gate_path, gate_artifact)
    print(
        json.dumps(
            {
                "gate_status": gate_status,
                "completed_action_rows": gate_artifact["completed_action_rows"],
                "interrupted_execution_action_rows": gate_artifact[
                    "interrupted_execution_action_rows"
                ],
                "not_started_action_rows": gate_artifact["not_started_action_rows"],
                "unreachable_scenarios": unreachable_scenarios,
                "execution_error_count": len(structural_errors) + len(execution_errors),
            },
            sort_keys=True,
        )
    )
    return 0 if valid_terminal_futility else 2


if __name__ == "__main__":
    raise SystemExit(main())
