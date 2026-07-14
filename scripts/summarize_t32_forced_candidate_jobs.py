"""Summarize Phase03 forced-candidate rollout jobs.

This is a diagnostic/result summary for both:
  - a parallel forced-job root containing `parallel_job_plan.json`
  - a single forced-rollout root containing `forced_rollout_config.json`

It focuses on the questions that matter for Phase03:
  1. did forced control actually activate?
  2. did the target action appear in the runtime candidate pool?
  3. did labels include non-default / target-action rows?
  4. did oracle headroom pass?
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    text = path.read_text(encoding="utf-8-sig")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        payload = json.loads(line)
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def _maybe_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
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
    if not rows or len(rows[0]) < 2:
        return False
    try:
        return int(rows[0][1]) == int(pid)
    except ValueError:
        return False


def _tail(path: Path, line_count: int = 5) -> list[str]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return lines[-line_count:]


def _iter_job_roots(run_root: Path) -> list[dict[str, Any]]:
    parallel_plan = run_root / "parallel_job_plan.json"
    if parallel_plan.exists():
        payload = _read_json(parallel_plan)
        jobs = list(payload.get("jobs", []) or [])
        return [
            {
                "job_name": str(job.get("job_name", "")),
                "job_root": Path(str(job.get("output_dir", ""))),
                "job_plan": dict(job),
            }
            for job in jobs
        ]
    if (run_root / "forced_rollout_config.json").exists():
        return [{"job_name": run_root.name, "job_root": run_root, "job_plan": {}}]
    raise FileNotFoundError(
        f"Could not identify forced-candidate job layout under {run_root}. "
        "Expected parallel_job_plan.json or forced_rollout_config.json."
    )


def _find_single_gate(root: Path) -> Path | None:
    gates = sorted(root.rglob("gate_decision.json"))
    row_gates = [path for path in gates if "row_" in path.parent.name]
    if len(row_gates) == 1:
        return row_gates[0]
    if len(row_gates) > 1:
        return row_gates[-1]
    if len(gates) == 1:
        return gates[0]
    return None


def _load_forced_reports(forced_run_root: Path) -> list[dict[str, Any]]:
    gate = _find_single_gate(forced_run_root)
    if gate is None:
        return []
    row = _read_json(gate)
    reports = list(row.get("candidate_action_decision_reports", []) or [])
    return [dict(item) for item in reports]


def _summarize_forced_runs(
    job_root: Path,
    target_action_ids: set[str],
    target_update: int | None,
) -> dict[str, Any]:
    forced_run_roots = sorted(path for path in job_root.glob("forced_*") if path.is_dir())
    expected_forced_action_count = len(target_action_ids)
    run_rows: list[dict[str, Any]] = []
    runs_with_gate = 0
    total_activation_count = 0
    total_selector_forced_count = 0
    target_update_hits = 0
    target_action_present_hits = 0
    target_action_selected_hits = 0
    for forced_root in forced_run_roots:
        reports = _load_forced_reports(forced_root)
        activation_reports = [
            report
            for report in reports
            if bool(report.get("forced_candidate_control_active"))
            or bool(report.get("forced_candidate_selector_applied"))
            or str(report.get("selector", report.get("t32_candidate_action_selector", ""))) == "forced"
        ]
        total_activation_count += len(activation_reports)
        total_selector_forced_count += sum(
            1
            for report in reports
            if str(report.get("selector", report.get("t32_candidate_action_selector", ""))) == "forced"
        )
        target_report_summary: dict[str, Any] | None = None
        for report in reports:
            update_index = _maybe_int(
                report.get(
                    "policy_update_index",
                    report.get("t32_candidate_action_decision_policy_update_index"),
                )
            )
            if target_update is None or update_index != target_update:
                continue
            target_update_hits += 1
            candidate_actions = list(report.get("candidate_actions", []) or [])
            action_ids = [str(item.get("action_id", "")) for item in candidate_actions]
            target_present = any(action_id in target_action_ids for action_id in action_ids)
            target_selected = str(report.get("actor_selected_action_id", "")) in target_action_ids
            if target_present:
                target_action_present_hits += 1
            if target_selected:
                target_action_selected_hits += 1
            target_report_summary = {
                "policy_update_index": update_index,
                "decision_context": str(
                    report.get(
                        "decision_context",
                        report.get("t32_candidate_action_decision_context", ""),
                    )
                ),
                "candidate_set_hash": str(report.get("candidate_set_hash", "")),
                "selector": str(report.get("selector", report.get("t32_candidate_action_selector", ""))),
                "forced_candidate_control_active": bool(report.get("forced_candidate_control_active")),
                "actor_selected_action_id": str(report.get("actor_selected_action_id", "")),
                "heuristic_default_action_id": str(report.get("heuristic_default_action_id", "")),
                "target_action_present_in_pool": bool(target_present),
                "target_action_selected": bool(target_selected),
                "candidate_count": len(candidate_actions),
            }
            break
        gate = _find_single_gate(forced_root)
        if gate is not None:
            runs_with_gate += 1
        run_rows.append(
            {
                "forced_run_root": str(forced_root),
                "gate_decision": "" if gate is None else str(gate),
                "report_count": len(reports),
                "activation_count": len(activation_reports),
                "target_update_report": target_report_summary,
            }
        )
    return {
        "expected_forced_action_count": expected_forced_action_count,
        "forced_run_count": len(forced_run_roots),
        "missing_forced_run_count": max(0, expected_forced_action_count - len(forced_run_roots)),
        "all_expected_forced_runs_present": len(forced_run_roots) >= expected_forced_action_count,
        "forced_run_with_gate_count": runs_with_gate,
        "total_activation_count": total_activation_count,
        "total_selector_forced_count": total_selector_forced_count,
        "target_update_report_count": target_update_hits,
        "target_action_present_hit_count": target_action_present_hits,
        "target_action_selected_hit_count": target_action_selected_hits,
        "runs": run_rows,
    }


def _summarize_labels(job_root: Path, target_action_ids: set[str]) -> dict[str, Any]:
    labels_path = job_root / "closed_loop_return_labels.jsonl"
    if not labels_path.exists():
        return {
            "labels_exist": False,
            "label_count": 0,
            "candidate_set_count": 0,
            "non_default_label_count": 0,
            "target_action_label_count": 0,
        }
    rows = _read_jsonl(labels_path)
    candidate_sets = {str(row.get("candidate_set_hash", "")) for row in rows if str(row.get("candidate_set_hash", ""))}
    non_default_count = sum(
        1
        for row in rows
        if str(row.get("candidate_action_id", row.get("action_id", "")))
        != str(row.get("heuristic_default_action_id", ""))
    )
    target_action_count = sum(
        1
        for row in rows
        if str(row.get("candidate_action_id", row.get("action_id", ""))) in target_action_ids
    )
    return {
        "labels_exist": True,
        "label_count": len(rows),
        "candidate_set_count": len(candidate_sets),
        "non_default_label_count": int(non_default_count),
        "target_action_label_count": int(target_action_count),
    }


def _summarize_oracle(job_root: Path) -> dict[str, Any]:
    oracle_path = job_root / "candidate_oracle_gate.json"
    if not oracle_path.exists():
        return {
            "oracle_exists": False,
            "passed": False,
            "candidate_set_count": 0,
            "passed_candidate_set_count": 0,
            "pass_rate": 0.0,
            "failure_reasons": [],
        }
    payload = _read_json(oracle_path)
    return {
        "oracle_exists": True,
        "passed": bool(payload.get("passed", False)),
        "candidate_set_count": int(payload.get("candidate_set_count", 0) or 0),
        "passed_candidate_set_count": int(payload.get("passed_candidate_set_count", 0) or 0),
        "pass_rate": float(payload.get("pass_rate", 0.0) or 0.0),
        "failure_reasons": list(payload.get("failure_reasons", []) or []),
    }


def _summarize_job(job_name: str, job_root: Path, job_plan: dict[str, Any]) -> dict[str, Any]:
    config_path = job_root / "forced_rollout_config.json"
    config = _read_json(config_path) if config_path.exists() else {}
    target_action_ids = {
        str(value)
        for value in list(
            config.get(
                "forced_candidate_action_ids",
                job_plan.get("forced_candidate_action_ids", []),
            )
            or []
        )
        if str(value)
    }
    target_update = _maybe_int(
        config.get(
            "forced_decision_update_index",
            job_plan.get("decision_update_index"),
        )
    )
    target_candidate_set_hash = str(
        config.get(
            "effective_forced_candidate_set_hash",
            job_plan.get("candidate_set_hash", ""),
        )
        or ""
    )
    baseline_candidate_set_hash = str(config.get("baseline_candidate_set_hash", "") or "")
    disable_hash_gate = bool(
        config.get("disable_forced_candidate_set_hash_gate", job_plan.get("disable_forced_candidate_set_hash_gate", False))
    )
    labels = _summarize_labels(job_root, target_action_ids)
    oracle = _summarize_oracle(job_root)
    forced_runs = _summarize_forced_runs(job_root, target_action_ids, target_update)
    stderr_path = job_root / "stderr.log"
    stdout_path = job_root / "stdout.log"
    pid = _maybe_int(job_plan.get("pid"))

    if oracle["oracle_exists"]:
        state = "oracle_ready"
    elif forced_runs["forced_run_count"] > 0 and forced_runs["forced_run_with_gate_count"] == 0 and _pid_alive(pid):
        state = "running_no_gate_yet"
    elif forced_runs["forced_run_count"] > 0 and not forced_runs["all_expected_forced_runs_present"] and _pid_alive(pid):
        state = "running_partial_forced_run_expansion"
    elif forced_runs["forced_run_count"] > 0 and forced_runs["total_activation_count"] > 0:
        state = "forced_rows_present_waiting_oracle"
    elif forced_runs["forced_run_count"] > 0:
        state = "forced_rows_present_no_activation_yet"
    elif _pid_alive(pid):
        state = "running"
    elif stderr_path.exists() and stderr_path.stat().st_size > 0:
        state = "failed_check_stderr"
    else:
        state = "no_visible_progress"

    return {
        "job_name": job_name,
        "job_root": str(job_root),
        "pid": pid,
        "pid_alive": _pid_alive(pid),
        "state": state,
        "seed": _maybe_int(job_plan.get("seed", config.get("seed"))),
        "target_candidate_set_hash": target_candidate_set_hash,
        "baseline_candidate_set_hash": baseline_candidate_set_hash,
        "disable_forced_candidate_set_hash_gate": disable_hash_gate,
        "target_action_ids": sorted(target_action_ids),
        "target_decision_update_index": target_update,
        "stdout_tail": _tail(stdout_path),
        "stderr_tail": _tail(stderr_path),
        "labels": labels,
        "oracle": oracle,
        "forced_runs": forced_runs,
    }


def build_summary(run_root: Path) -> dict[str, Any]:
    job_roots = _iter_job_roots(run_root)
    jobs = [
        _summarize_job(item["job_name"], Path(item["job_root"]), dict(item["job_plan"]))
        for item in job_roots
    ]
    return {
        "schema": "md_qd_swarm_t32_forced_candidate_job_summary_v1",
        "run_root": str(run_root),
        "job_count": len(jobs),
        "jobs": jobs,
        "jobs_with_oracle": int(sum(1 for job in jobs if bool(job["oracle"]["oracle_exists"]))),
        "jobs_oracle_passed": int(sum(1 for job in jobs if bool(job["oracle"]["passed"]))),
        "jobs_with_forced_activation": int(
            sum(1 for job in jobs if int(job["forced_runs"]["total_activation_count"]) > 0)
        ),
        "jobs_with_all_expected_forced_runs_present": int(
            sum(1 for job in jobs if bool(job["forced_runs"]["all_expected_forced_runs_present"]))
        ),
        "jobs_with_target_action_label": int(
            sum(1 for job in jobs if int(job["labels"]["target_action_label_count"]) > 0)
        ),
        "jobs_with_non_default_label": int(
            sum(1 for job in jobs if int(job["labels"]["non_default_label_count"]) > 0)
        ),
        "claim_boundary": [
            "This is a forced-candidate data-collection summary only.",
            "It does not by itself prove RL success, QD success, or paper-table performance.",
            "Its purpose is to reveal whether forced bridge activation and oracle-expansion are genuinely working.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    run_root = _resolve(args.run_root)
    summary = build_summary(run_root)
    text = json.dumps(summary, indent=2, sort_keys=True)
    if args.output:
        output_path = _resolve(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
