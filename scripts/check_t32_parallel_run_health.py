"""Periodic health-check for long-running T32 parallel shard evaluations.

Use this during long train/inference waits so execution can continue in parallel
with other plan work instead of staring at a single console.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _mtime_iso(path: Path) -> str | None:
    if not path.exists():
        return None
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()


def _mtime_age_sec(path: Path) -> float | None:
    if not path.exists():
        return None
    return max(0.0, datetime.now(timezone.utc).timestamp() - path.stat().st_mtime)


def _maybe_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _maybe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _pid_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        output = subprocess.check_output(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
        ).strip()
    except Exception:
        return False
    if not output or output.startswith("INFO:"):
        return False
    rows = list(csv.reader(io.StringIO(output)))
    if not rows:
        return False
    first = rows[0]
    if len(first) < 2:
        return False
    try:
        return int(first[1]) == int(pid)
    except ValueError:
        return False


def _iter_row_gates(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.rglob("gate_decision.json")
        if "row_" in path.parent.name
    )


def _gate_brief(path: Path) -> dict[str, Any]:
    row = _read_json(path)
    return {
        "seed": int(row.get("smoke_seed", -1)),
        "targets_found": int(row.get("targets_found", 0) or 0),
        "targets_confirmed": int(row.get("targets_confirmed", 0) or 0),
        "qd_score": float(row.get("qd_score", row.get("quality", 0.0)) or 0.0),
        "route_execution_ok": bool(row.get("route_execution_ok", False)),
        "artifact_path": str(path),
        "mtime_utc": _mtime_iso(path),
    }


def _root_status(root: Path) -> dict[str, Any]:
    gates = _iter_row_gates(root)
    latest = gates[-1] if gates else None
    matrix_status_path = root / "matrix_run_status.json"
    matrix_status = _read_json(matrix_status_path) if matrix_status_path.exists() else {}
    row_dirs = sorted(
        [path for path in root.glob("row_*") if path.is_dir()],
        key=lambda path: path.stat().st_mtime if path.exists() else 0.0,
    )
    latest_row = row_dirs[-1] if row_dirs else None
    live_status_path = None if latest_row is None else latest_row / "live_run_status.json"
    live_status = _read_json(live_status_path) if live_status_path and live_status_path.exists() else {}
    isaac_log_path = None if latest_row is None else latest_row / "isaaclab_process.log"
    live_status_age_sec = None if live_status_path is None else _mtime_age_sec(live_status_path)
    log_age_sec = None if isaac_log_path is None else _mtime_age_sec(isaac_log_path)
    latest_row_live_state = str(live_status.get("live_run_state", "") or "")
    running_status_stale_warning = bool(
        latest_row_live_state == "running" and live_status_age_sec is not None and live_status_age_sec > 300.0
    )
    running_log_stale_warning = bool(
        latest_row_live_state == "running"
        and log_age_sec is not None
        and log_age_sec > 300.0
        and (live_status_age_sec is None or live_status_age_sec > 300.0)
    )
    return {
        "gate_count": int(len(gates)),
        "latest_gate": None if latest is None else _gate_brief(latest),
        "matrix_run_state": str(matrix_status.get("run_state", "") or ""),
        "matrix_elapsed_wall_time_sec": _maybe_float(matrix_status.get("elapsed_wall_time_sec")),
        "current_row_seed": _maybe_int((matrix_status.get("current_row", {}) or {}).get("seed")),
        "current_row_output_dir": str((matrix_status.get("current_row", {}) or {}).get("output_dir", "") or ""),
        "latest_row_dir": None if latest_row is None else str(latest_row),
        "latest_row_live_state": latest_row_live_state,
        "latest_row_progress_phase": str(live_status.get("progress_phase", "") or ""),
        "latest_row_latest_event": str(live_status.get("latest_event", "") or ""),
        "latest_row_policy_update_count": _maybe_int(live_status.get("policy_update_count")),
        "latest_row_planned_policy_update_count": _maybe_int(live_status.get("planned_policy_update_count")),
        "latest_row_candidate_action_decision_count": _maybe_int(live_status.get("candidate_action_decision_count")),
        "latest_row_retask_actor_decision_count": _maybe_int(live_status.get("retask_actor_decision_count")),
        "latest_row_targets_confirmed_so_far": int(
            len(list(live_status.get("confirmed_target_indices_so_far") or []))
        ),
        "latest_row_targets_discovered_so_far": int(
            len(list(live_status.get("discovered_target_indices_so_far") or []))
        ),
        "latest_row_live_status_mtime_utc": (
            None if live_status_path is None else _mtime_iso(live_status_path)
        ),
        "latest_row_live_status_age_sec": live_status_age_sec,
        "latest_row_log_mtime_utc": None if isaac_log_path is None else _mtime_iso(isaac_log_path),
        "latest_row_log_age_sec": log_age_sec,
        "latest_row_log_size_bytes": (
            None if isaac_log_path is None or not isaac_log_path.exists() else int(isaac_log_path.stat().st_size)
        ),
        "running_status_stale_warning": running_status_stale_warning,
        "running_log_stale_warning": running_log_stale_warning,
    }


def _stderr_nonempty(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def _tail_text(path: Path, line_count: int = 3) -> list[str]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return lines[-line_count:]


def _shard_status(shard: dict[str, Any]) -> dict[str, Any]:
    output_dir = Path(str(shard.get("output_dir", "")))
    stdout = Path(str(shard.get("stdout", "")))
    stderr = Path(str(shard.get("stderr", "")))
    pid = int(shard.get("pid", 0) or 0)
    actor_off_root = output_dir / "runtime_actor_off"
    actor_on_root = output_dir / "runtime_actor_on"
    actor_off = _root_status(actor_off_root)
    actor_on = _root_status(actor_on_root)
    paired_summary_exists = (output_dir / "paired_summary.json").exists()
    if actor_on["gate_count"] > 0:
        phase = "runtime_actor_on_completed"
    elif actor_on.get("latest_row_live_state") == "running":
        phase = "runtime_actor_on_running"
    elif actor_off["gate_count"] > 0:
        phase = "runtime_actor_off_completed_waiting_actor_on"
    elif actor_off.get("latest_row_live_state") == "running":
        phase = "runtime_actor_off_running"
    elif _pid_alive(pid):
        phase = "running_no_gate_yet"
    elif _stderr_nonempty(stderr):
        phase = "stopped_check_stderr"
    else:
        phase = "no_progress_visible"
    return {
        "shard_name": str(shard.get("shard_name", "")),
        "seeds": list(shard.get("seeds", []) or []),
        "pid": pid,
        "pid_alive": _pid_alive(pid),
        "phase": phase,
        "output_dir": str(output_dir),
        "stdout_mtime_utc": _mtime_iso(stdout),
        "stderr_mtime_utc": _mtime_iso(stderr),
        "stderr_nonempty": _stderr_nonempty(stderr),
        "stdout_tail": _tail_text(stdout),
        "stderr_tail": _tail_text(stderr),
        "runtime_actor_off": actor_off,
        "runtime_actor_on": actor_on,
        "paired_summary_exists": paired_summary_exists,
    }


def _actoroff_collection_shard_status(shard: dict[str, Any]) -> dict[str, Any]:
    output_dir = Path(str(shard.get("output_dir", "")))
    stdout = Path(str(shard.get("stdout", "")))
    stderr = Path(str(shard.get("stderr", "")))
    pid = int(shard.get("pid", 0) or 0)
    root_status = _root_status(output_dir)
    decisions_summary_path = output_dir / "candidate_action_decisions_summary.json"
    candidate_pool_audit_path = output_dir / "candidate_pool_v2_audit.json"
    integrity_audit_path = output_dir / "integrity_audit.json"
    if integrity_audit_path.exists():
        phase = "actoroff_collection_completed"
    elif decisions_summary_path.exists() or candidate_pool_audit_path.exists():
        phase = "actoroff_collection_postrun_auditing"
    elif root_status.get("latest_row_live_state") == "running":
        phase = "actoroff_collection_running"
    elif int(root_status.get("gate_count", 0) or 0) > 0:
        phase = "actoroff_collection_matrix_completed_waiting_extract"
    elif _pid_alive(pid):
        phase = "running_no_gate_yet"
    elif _stderr_nonempty(stderr):
        phase = "stopped_check_stderr"
    else:
        phase = "no_progress_visible"
    return {
        "shard_name": str(shard.get("shard_name", "")),
        "seeds": list(shard.get("seeds", []) or []),
        "pid": pid,
        "pid_alive": _pid_alive(pid),
        "phase": phase,
        "output_dir": str(output_dir),
        "stdout_mtime_utc": _mtime_iso(stdout),
        "stderr_mtime_utc": _mtime_iso(stderr),
        "stderr_nonempty": _stderr_nonempty(stderr),
        "stdout_tail": _tail_text(stdout),
        "stderr_tail": _tail_text(stderr),
        "runtime_actoroff_collection": root_status,
        "decisions_summary_exists": decisions_summary_path.exists(),
        "candidate_pool_audit_exists": candidate_pool_audit_path.exists(),
        "integrity_audit_exists": integrity_audit_path.exists(),
    }


def _forced_run_status(run_root: Path) -> dict[str, Any]:
    return {
        "run_name": run_root.name,
        "run_root": str(run_root),
        "status": _root_status(run_root),
    }


def _forced_job_status(job: dict[str, Any]) -> dict[str, Any]:
    output_dir = Path(str(job.get("output_dir", "")))
    stdout = Path(str(job.get("stdout", "")))
    stderr = Path(str(job.get("stderr", "")))
    pid = int(job.get("pid", 0) or 0)
    baseline_gate_decision = str(job.get("baseline_gate_decision", "") or "")
    uses_external_baseline = bool(baseline_gate_decision)
    actor_off = _root_status(output_dir / "actor_off")
    forced_roots = sorted(path for path in output_dir.glob("forced_*") if path.is_dir())
    forced_runs = [_forced_run_status(path) for path in forced_roots]
    latest_forced_run: dict[str, Any] | None = None
    latest_forced_key = (-1.0, -1)
    for item in forced_runs:
        status = dict(item.get("status", {}) or {})
        age_sec = status.get("latest_row_live_status_age_sec")
        update_idx = status.get("latest_row_policy_update_count")
        sort_key = (
            -1.0 if age_sec is None else -float(age_sec),
            -1 if update_idx is None else int(update_idx),
        )
        if latest_forced_run is None or sort_key > latest_forced_key:
            latest_forced_run = item
            latest_forced_key = sort_key
    expected_forced_action_count = int(len(list(job.get("forced_candidate_action_ids", []) or [])))
    forced_progress_path = output_dir / "forced_rollout_progress.json"
    forced_progress = _read_json(forced_progress_path) if forced_progress_path.exists() else {}
    closed_loop_labels_path = output_dir / "closed_loop_return_labels.jsonl"
    closed_loop_summary_path = output_dir / "closed_loop_return_labels_summary.json"
    oracle_gate_path = output_dir / "candidate_oracle_gate.json"
    curriculum_gate_path = output_dir / "phase03_curriculum_gate.json"
    forced_completed_count = int(sum(1 for item in forced_runs if int(item["status"]["gate_count"]) > 0))
    if curriculum_gate_path.exists() and oracle_gate_path.exists() and closed_loop_labels_path.exists():
        phase = "forced_job_completed"
    elif forced_completed_count == len(forced_runs) and len(forced_runs) > 0:
        phase = "forced_rows_completed_waiting_label_build"
    elif any(str(item["status"].get("latest_row_live_state", "")) == "running" for item in forced_runs):
        phase = "forced_rows_running"
    elif str(forced_progress.get("phase", "")) == "running_forced_matrix" and _pid_alive(pid):
        phase = "forced_rows_running"
    elif _pid_alive(pid) and 0 < len(forced_runs) < expected_forced_action_count:
        phase = "forced_rows_expanding"
    elif not uses_external_baseline and int(actor_off["gate_count"]) > 0:
        phase = "actor_off_completed_waiting_forced_rows"
    elif not uses_external_baseline and str(actor_off.get("latest_row_live_state", "")) == "running":
        phase = "actor_off_running"
    elif _pid_alive(pid):
        phase = "running_no_gate_yet"
    elif _stderr_nonempty(stderr):
        phase = "stopped_check_stderr"
    else:
        phase = "no_progress_visible"
    return {
        "job_name": str(job.get("job_name", "")),
        "seed": _maybe_int(job.get("seed")),
        "baseline_gate_decision": baseline_gate_decision,
        "uses_external_baseline": uses_external_baseline,
        "candidate_set_hash": str(job.get("candidate_set_hash", "")),
        "decision_update_index": _maybe_int(job.get("decision_update_index")),
        "pid": pid,
        "pid_alive": _pid_alive(pid),
        "phase": phase,
        "output_dir": str(output_dir),
        "forced_wrapper_progress_exists": forced_progress_path.exists(),
        "forced_wrapper_phase": str(forced_progress.get("phase", "") or ""),
        "forced_wrapper_action_completed_count": _maybe_int(forced_progress.get("action_completed_count")),
        "forced_wrapper_action_total_count": _maybe_int(forced_progress.get("action_total_count")),
        "forced_wrapper_current_action_index": _maybe_int(forced_progress.get("current_action_index")),
        "forced_wrapper_current_action_id": str(forced_progress.get("current_action_id", "") or ""),
        "forced_wrapper_status_updated_at_utc": str(forced_progress.get("status_updated_at_utc", "") or ""),
        "stdout_mtime_utc": _mtime_iso(stdout),
        "stderr_mtime_utc": _mtime_iso(stderr),
        "stderr_nonempty": _stderr_nonempty(stderr),
        "stdout_tail": _tail_text(stdout),
        "stderr_tail": _tail_text(stderr),
        "actor_off": actor_off,
        "expected_forced_action_count": expected_forced_action_count,
        "forced_run_count": int(len(forced_runs)),
        "missing_forced_run_count": max(0, expected_forced_action_count - int(len(forced_runs))),
        "forced_completed_count": forced_completed_count,
        "latest_forced_run_name": None if latest_forced_run is None else str(latest_forced_run.get("run_name", "")),
        "latest_forced_row_live_state": (
            None
            if latest_forced_run is None
            else str((latest_forced_run.get("status", {}) or {}).get("latest_row_live_state", "") or "")
        ),
        "latest_forced_row_progress_phase": (
            None
            if latest_forced_run is None
            else str((latest_forced_run.get("status", {}) or {}).get("latest_row_progress_phase", "") or "")
        ),
        "latest_forced_row_policy_update_count": (
            None
            if latest_forced_run is None
            else _maybe_int((latest_forced_run.get("status", {}) or {}).get("latest_row_policy_update_count"))
        ),
        "latest_forced_row_planned_policy_update_count": (
            None
            if latest_forced_run is None
            else _maybe_int((latest_forced_run.get("status", {}) or {}).get("latest_row_planned_policy_update_count"))
        ),
        "latest_forced_row_candidate_action_decision_count": (
            None
            if latest_forced_run is None
            else _maybe_int((latest_forced_run.get("status", {}) or {}).get("latest_row_candidate_action_decision_count"))
        ),
        "latest_forced_row_retask_actor_decision_count": (
            None
            if latest_forced_run is None
            else _maybe_int((latest_forced_run.get("status", {}) or {}).get("latest_row_retask_actor_decision_count"))
        ),
        "latest_forced_row_targets_confirmed_so_far": (
            None
            if latest_forced_run is None
            else _maybe_int((latest_forced_run.get("status", {}) or {}).get("latest_row_targets_confirmed_so_far"))
        ),
        "latest_forced_row_targets_discovered_so_far": (
            None
            if latest_forced_run is None
            else _maybe_int((latest_forced_run.get("status", {}) or {}).get("latest_row_targets_discovered_so_far"))
        ),
        "latest_forced_row_live_status_mtime_utc": (
            None
            if latest_forced_run is None
            else str((latest_forced_run.get("status", {}) or {}).get("latest_row_live_status_mtime_utc", "") or "")
        ),
        "latest_forced_row_live_status_age_sec": (
            None
            if latest_forced_run is None
            else _maybe_float((latest_forced_run.get("status", {}) or {}).get("latest_row_live_status_age_sec"))
        ),
        "forced_runs": forced_runs,
        "closed_loop_labels_exists": closed_loop_labels_path.exists(),
        "closed_loop_labels_mtime_utc": _mtime_iso(closed_loop_labels_path),
        "closed_loop_labels_summary_exists": closed_loop_summary_path.exists(),
        "closed_loop_labels_summary_mtime_utc": _mtime_iso(closed_loop_summary_path),
        "oracle_gate_exists": oracle_gate_path.exists(),
        "oracle_gate_mtime_utc": _mtime_iso(oracle_gate_path),
        "curriculum_gate_exists": curriculum_gate_path.exists(),
        "curriculum_gate_mtime_utc": _mtime_iso(curriculum_gate_path),
    }


def _build_shard_report(run_root: Path, plan_path: Path) -> dict[str, Any]:
    plan = _read_json(plan_path)
    shards = [_shard_status(item) for item in list(plan.get("shards", []) or [])]
    return {
        "schema": "md_qd_swarm_t32_parallel_run_health_v1",
        "mode": "paired_runtime_split_parallel_shards",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_root": str(run_root),
        "parallel_shards_requested": int(plan.get("parallel_shards_requested", 0) or 0),
        "shard_count": int(plan.get("shard_count", 0) or 0),
        "paired_summary_exists": bool((run_root / "paired_summary.json").exists()),
        "alive_shard_count": int(sum(1 for shard in shards if bool(shard.get("pid_alive", False)))),
        "actor_off_completed_shards": int(
            sum(1 for shard in shards if int(shard["runtime_actor_off"]["gate_count"]) > 0)
        ),
        "actor_on_completed_shards": int(
            sum(1 for shard in shards if int(shard["runtime_actor_on"]["gate_count"]) > 0)
        ),
        "shards": shards,
        "claim_boundary": [
            "This is a run-health report only.",
            "It is meant for periodic checks during long waits so other plan work can continue safely.",
            "It is not a method-quality conclusion and must not replace paired summary analysis.",
        ],
    }


def _build_actoroff_collection_shard_report(run_root: Path, plan_path: Path) -> dict[str, Any]:
    plan = _read_json(plan_path)
    shards = [_actoroff_collection_shard_status(item) for item in list(plan.get("shards", []) or [])]
    return {
        "schema": "md_qd_swarm_t32_parallel_run_health_v1",
        "mode": "runtime_actoroff_collection_parallel_shards",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_root": str(run_root),
        "parallel_shards_requested": int(plan.get("parallel_shards_requested", 0) or 0),
        "shard_count": int(plan.get("shard_count", 0) or 0),
        "parallel_summary_exists": bool((run_root / "parallel_collection_summary.json").exists()),
        "alive_shard_count": int(sum(1 for shard in shards if bool(shard.get("pid_alive", False)))),
        "collection_completed_shards": int(
            sum(1 for shard in shards if bool(shard.get("integrity_audit_exists", False)))
        ),
        "matrix_completed_shards": int(
            sum(1 for shard in shards if int((shard.get("runtime_actoroff_collection", {}) or {}).get("gate_count", 0) or 0) > 0)
        ),
        "shards": shards,
        "claim_boundary": [
            "This is a train256 actor_off collection run-health report only.",
            "It is meant for periodic checks during long waits so adjacent plan/code work can continue safely.",
            "It does not prove RL success, QD closure, or benchmark superiority.",
        ],
    }


def _build_forced_job_report(run_root: Path, plan_path: Path) -> dict[str, Any]:
    plan = _read_json(plan_path)
    jobs = [_forced_job_status(item) for item in list(plan.get("jobs", []) or [])]
    return {
        "schema": "md_qd_swarm_t32_parallel_run_health_v1",
        "mode": "forced_candidate_parallel_jobs",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_root": str(run_root),
        "parallel_jobs_requested": int(plan.get("parallel_jobs", 0) or 0),
        "job_count": int(plan.get("job_count", 0) or 0),
        "parallel_failure_report_exists": bool((run_root / "parallel_job_failures.json").exists()),
        "alive_job_count": int(sum(1 for job in jobs if bool(job.get("pid_alive", False)))),
        "actor_off_completed_jobs": int(sum(1 for job in jobs if int(job["actor_off"]["gate_count"]) > 0)),
        "external_baseline_job_count": int(sum(1 for job in jobs if bool(job.get("uses_external_baseline", False)))),
        "forced_completed_jobs": int(
            sum(
                1
                for job in jobs
                if bool(job.get("closed_loop_labels_exists"))
                and bool(job.get("oracle_gate_exists"))
                and bool(job.get("curriculum_gate_exists"))
            )
        ),
        "jobs": jobs,
        "claim_boundary": [
            "This is a forced-job run-health report only.",
            "It is meant for periodic checks during long waits so label expansion can run in parallel with other work.",
            "It is not an RL/QD quality conclusion and must not replace oracle or paired evaluation.",
        ],
    }


def build_report(run_root: Path) -> dict[str, Any]:
    shard_plan_path = run_root / "parallel_shard_plan.json"
    if shard_plan_path.exists():
        plan = _read_json(shard_plan_path)
        schema = str(plan.get("schema", "") or "")
        if schema == "md_qd_swarm_t32_runtime_actoroff_collection_parallel_shard_plan_v1":
            return _build_actoroff_collection_shard_report(run_root, shard_plan_path)
        return _build_shard_report(run_root, shard_plan_path)
    forced_plan_path = run_root / "parallel_job_plan.json"
    if forced_plan_path.exists():
        return _build_forced_job_report(run_root, forced_plan_path)
    raise FileNotFoundError(
        f"parallel plan not found under {run_root}. Expected parallel_shard_plan.json or parallel_job_plan.json"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    report = build_report(Path(args.run_root))
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
