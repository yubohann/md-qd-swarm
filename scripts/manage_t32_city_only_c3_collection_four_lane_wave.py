"""Run four isolated City-only C3 collection blocks under one global GPU cap.

Each worker delegates to the existing single-lane block manager.  That keeps a
block's discovery -> default -> opportunity -> opportunity -> F9 evidence chain
ordered while the wave manager limits the *total* number of Isaac processes to
four.  The script never retries a block and never starts a replacement block
after a failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
MANAGER = ROOT / "scripts" / "manage_t32_city_only_c3_collection_block.py"
PAIR_AUDIT_SCHEMA = "md_qd_swarm_t32_city_only_c3_r8_paired_pilot_audit_v1"
SUPPORTED_WAVE_SIZES = {2, 4}


class WaveError(ValueError):
    """Raised for a fail-closed four-lane collection contract error."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise WaveError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise WaveError(f"required artifact is missing: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _payload_sha256(manifest: dict[str, Any]) -> str:
    body = {key: value for key, value in manifest.items() if key not in {"payload_sha256", "prelaunch_review"}}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _project_local(path: Path, *, kind: str) -> Path:
    path = path.resolve()
    if not path.is_relative_to(ROOT.resolve()) or path.drive.lower() == "f:":
        raise WaveError(f"{kind} must be project-local and outside F:")
    return path


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path = _project_local(path, kind="output")
    if path.exists():
        raise WaveError(f"refusing to overwrite immutable artifact: {path}")
    _atomic_json(path, payload)


def _job(manifest: dict[str, Any], job_id: str) -> dict[str, Any]:
    matches = [dict(row) for row in manifest.get("jobs") or [] if str(row.get("job_id") or "") == job_id]
    if len(matches) != 1:
        raise WaveError(f"collection job is missing or ambiguous: {job_id}")
    return matches[0]


def _gpu_snapshot() -> dict[str, Any]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(command, text=True, capture_output=True, timeout=20, check=False)
    except OSError as exc:
        return {"available": False, "error": str(exc)}
    return {
        "available": completed.returncode == 0,
        "returncode": completed.returncode,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


def _worker_paths(audit_root: Path, job_id: str) -> tuple[Path, Path, Path]:
    root = audit_root / "four_lane_wave_workers" / job_id
    return root / "collection_block_preflight.json", root / "collection_block_authorization.json", root / "preflight_stdout_stderr.log"


def _available_output(path: Path) -> bool:
    """Permit only a prior immutable command-only plan, never live output."""

    if not path.exists():
        return True
    if not path.is_dir():
        return False
    entries = list(path.iterdir())
    return len(entries) == 1 and entries[0].name == "c3_candidate_discovery_plan.json" and entries[0].is_file()


def _run_command(command: list[str], log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    if log.exists():
        raise WaveError(f"refusing to overwrite immutable log: {log}")
    with log.open("x", encoding="utf-8", newline="\n") as stream:
        completed = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, text=True)
    return int(completed.returncode)


def _worker_preflight(
    *, interpreter: Path, dispatch: Path, paired_audit: Path, job: dict[str, Any], audit_root: Path,
    allow_development: bool,
) -> dict[str, Any]:
    job_id = str(job["job_id"])
    output = Path(str(job["output_dir"])).resolve()
    preflight, authorization, log = _worker_paths(audit_root, job_id)
    command = [
        str(interpreter), str(MANAGER), "preflight", "--dispatch", str(dispatch), "--paired-audit", str(paired_audit),
        "--job-id", job_id, "--output-dir", str(output), "--audit-root", str(audit_root / "four_lane_wave_workers" / job_id),
        "--preflight", str(preflight), "--authorization", str(authorization), "--max-parallel-isaac-processes", "1",
    ]
    if allow_development:
        command.append("--allow-development")
    returncode = _run_command(command, log)
    report = _read(preflight) if preflight.is_file() else {}
    auth = _read(authorization) if authorization.is_file() else {}
    passed = (
        returncode == 0
        and report.get("gate_status") == "pass_city_only_c3_collection_block_preflight"
        and auth.get("status") == "authorized_exactly_one_city_only_c3_collection_block"
        and int(dict(auth.get("effective_execution") or {}).get("max_parallel_isaac_processes", -1)) == 1
        and bool(dict(auth.get("permissions") or {}).get("development_collection_block", False)) == allow_development
    )
    return {
        "job_id": job_id,
        "output_dir": str(output),
        "preflight": _binding(preflight) if preflight.is_file() else {"path": str(preflight), "exists": False},
        "authorization": _binding(authorization) if authorization.is_file() else {"path": str(authorization), "exists": False},
        "command_stdout_stderr": _binding(log),
        "returncode": returncode,
        "passed": passed,
    }


def preflight(args: argparse.Namespace) -> int:
    dispatch_path = _project_local(args.dispatch, kind="dispatch")
    paired_path = _project_local(args.paired_audit, kind="paired pilot audit")
    audit_root = _project_local(args.audit_root, kind="audit root")
    preflight_path = _project_local(args.preflight, kind="preflight")
    authorization_path = _project_local(args.authorization, kind="authorization")
    if not dispatch_path.is_file() or not paired_path.is_file() or not MANAGER.is_file():
        raise WaveError("dispatch, paired audit, or block manager is missing")
    if preflight_path.exists() or authorization_path.exists():
        raise WaveError("four-lane preflight or authorization already exists")
    worker_count = int(args.worker_count)
    if worker_count not in SUPPORTED_WAVE_SIZES or len(args.job_id) != worker_count or len(set(args.job_id)) != worker_count:
        raise WaveError("a collection wave requires exactly two or four distinct job IDs matching --worker-count")
    manifest, paired = _read(dispatch_path), _read(paired_path)
    jobs = [_job(manifest, job_id) for job_id in args.job_id]
    runtime = dict(manifest.get("runtime") or {})
    python_binding = dict(runtime.get("isaac_python") or {})
    interpreter = Path(str(python_binding.get("path") or "")).resolve()
    budget = dict(manifest.get("budget") or {})
    partition = dict(manifest.get("seed_partition") or {})
    train = {int(value) for value in partition.get("train_city_seeds") or []}
    development = {int(value) for value in partition.get("development_city_seeds") or []}
    expected_role = "fresh_city_development_no_gradient" if args.allow_development else "fresh_city_train"
    expected_seeds = development if args.allow_development else train
    outputs = [Path(str(job.get("output_dir") or "")).resolve() for job in jobs]
    checks = {
        "dispatch_payload": manifest.get("schema") == "md_qd_swarm_t32_city_only_c3_collection_dispatch_v1"
        and str(manifest.get("payload_sha256") or "") == _payload_sha256(manifest),
        "paired_pilot": paired.get("schema") == PAIR_AUDIT_SCHEMA
        and paired.get("gate_status") == "pass_city_only_c3_r8_paired_pilot_collection_block_preflight_only",
        "u500_contract": int(budget.get("candidate_discovery_policy_updates", -1)) == 500
        and int(budget.get("forced_return_policy_updates", -1)) == 500
        and int(budget.get("steps_per_update", -1)) == 80,
        "four_isolated_city_jobs": all(
            job.get("layout_id") == "RIVERMARK_CITY"
            and job.get("scenario_cell_id") in {"G0T1", "G1T1"}
            and job.get("layout_split_role") == expected_role
            and int(job.get("base_seed", -1)) in expected_seeds
            and job.get("within_city_only") is True
            and job.get("map_disjoint") is False
            for job in jobs
        ),
        "output_isolation": len({str(path) for path in outputs}) == worker_count
        and all(path.is_relative_to(ROOT.resolve()) and path.drive.lower() != "f:" and _available_output(path) for path in outputs),
        "per_worker_single_lane": int(budget.get("maximum_parallel_isaac_processes", -1)) >= 1,
        "interpreter_binding": interpreter.is_file()
        and str(python_binding.get("sha256") or "") == _sha(interpreter),
        "downstream_closed": all(
            dict(manifest.get("permissions") or {}).get(key) is False
            for key in ("c3_training", "c4", "c5", "validation64", "blind128")
        ),
    }
    worker_rows: list[dict[str, Any]] = []
    if all(checks.values()):
        for job in jobs:
            worker_rows.append(
                _worker_preflight(
                    interpreter=interpreter, dispatch=dispatch_path, paired_audit=paired_path, job=job, audit_root=audit_root,
                    allow_development=bool(args.allow_development),
                )
            )
    checks["all_worker_preflights"] = len(worker_rows) == worker_count and all(row["passed"] for row in worker_rows)
    passed = all(checks.values())
    report = {
        "schema": "md_qd_swarm_t32_city_only_c3_four_lane_wave_preflight_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dispatch": {**_binding(dispatch_path), "payload_sha256": manifest.get("payload_sha256")},
        "paired_pilot_audit": _binding(paired_path),
        "four_lane_executor": _binding(Path(__file__).resolve()),
        "single_lane_worker_executor": _binding(MANAGER),
        "jobs": [{"job_id": job["job_id"], "base_seed": job["base_seed"], "scenario_cell_id": job["scenario_cell_id"], "output_dir": job["output_dir"]} for job in jobs],
        "workers": worker_rows,
        "global_maximum_parallel_isaac_processes": worker_count,
        "per_worker_maximum_parallel_isaac_processes": 1,
        "gpu_baseline": _gpu_snapshot(),
        "checks": checks,
        "isaac_started": False,
        "long_rollout_started": False,
        "gate_status": "pass_city_only_c3_four_lane_wave_preflight" if passed else "fail_city_only_c3_four_lane_wave_preflight",
        "claim_boundary": "CPU-only authorization for exactly four fresh City blocks. Each block remains single-lane; the wave is globally capped at four isolated Isaac processes. Development blocks are selection-only and never gradient input. No training, C4, C5, validation, blind, map-disjoint, or generalization claim is authorized.",
    }
    _write_new(preflight_path, report)
    authorization = {
        "schema": "md_qd_swarm_t32_city_only_c3_four_lane_wave_authorization_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "authorized_exact_city_only_c3_collection_wave" if passed else "blocked_city_only_c3_collection_wave",
        "preflight": _binding(preflight_path),
        "workers": worker_rows,
        "effective_execution": {
            "job_ids": list(args.job_id), "global_maximum_parallel_isaac_processes": worker_count,
            "per_worker_maximum_parallel_isaac_processes": 1, "retry": 0, "forced_actions_per_block": 4,
            "policy_updates": 500, "steps_per_update": 80,
        },
        "permissions": {
            "this_four_block_wave": passed, "additional_block": False, "retry": False, "c3_training": False,
            "c4": False, "c5": False, "validation64": False, "blind128": False,
        },
        "stop_rule": "Start exactly these isolated workers. A failed worker prevents every subsequent wave; no worker is retried or replaced.",
    }
    _write_new(authorization_path, authorization)
    print(json.dumps({"preflight": _binding(preflight_path), "authorization": _binding(authorization_path), "gate_status": report["gate_status"]}, indent=2))
    return 0 if passed else 2


def execute(args: argparse.Namespace) -> int:
    preflight_path = _project_local(args.preflight, kind="preflight")
    authorization_path = _project_local(args.authorization, kind="authorization")
    audit_root = _project_local(args.audit_root, kind="audit root")
    completion_path = _project_local(args.completion, kind="completion")
    if completion_path.exists():
        raise WaveError("four-lane wave completion already exists")
    preflight_doc, authorization = _read(preflight_path), _read(authorization_path)
    if (
        preflight_doc.get("gate_status") != "pass_city_only_c3_four_lane_wave_preflight"
        or authorization.get("status") != "authorized_exact_city_only_c3_collection_wave"
        or str(dict(authorization.get("preflight") or {}).get("sha256") or "") != _sha(preflight_path)
        or int(dict(authorization.get("effective_execution") or {}).get("global_maximum_parallel_isaac_processes", -1)) not in SUPPORTED_WAVE_SIZES
    ):
        raise WaveError("four-lane wave is not authorized by its immutable preflight")
    if (
        str(dict(preflight_doc.get("four_lane_executor") or {}).get("sha256") or "")
        != _sha(Path(__file__).resolve())
        or str(dict(preflight_doc.get("single_lane_worker_executor") or {}).get("sha256") or "")
        != _sha(MANAGER)
    ):
        raise WaveError("four-lane executor source drifted after preflight")
    workers = list(preflight_doc.get("workers") or [])
    worker_count = int(dict(authorization.get("effective_execution") or {}).get("global_maximum_parallel_isaac_processes", -1))
    if len(workers) != worker_count or not all(row.get("passed") is True for row in workers):
        raise WaveError("collection-wave preflight lacks its passing worker bindings")
    dispatch_path = Path(str(dict(preflight_doc.get("dispatch") or {}).get("path") or "")).resolve()
    manifest = _read(dispatch_path)
    python_binding = dict(dict(manifest.get("runtime") or {}).get("isaac_python") or {})
    interpreter = Path(str(python_binding.get("path") or "")).resolve()
    if not interpreter.is_file() or str(python_binding.get("sha256") or "") != _sha(interpreter):
        raise WaveError("dispatch Isaac Python binding drifted after four-lane preflight")
    commands: list[tuple[str, list[str], Path]] = []
    for worker in workers:
        job_id = str(worker.get("job_id") or "")
        paths = _worker_paths(audit_root, job_id)
        preflight, worker_auth, _ = paths
        execution_log = audit_root / "four_lane_wave_workers" / job_id / "execute_stdout_stderr.log"
        if execution_log.exists():
            raise WaveError(f"worker execution log already exists: {execution_log}")
        commands.append((job_id, [str(interpreter), str(MANAGER), "execute", "--preflight", str(preflight), "--authorization", str(worker_auth), "--audit-root", str(audit_root / "four_lane_wave_workers" / job_id)], execution_log))
    processes: dict[str, tuple[subprocess.Popen[str], Path]] = {}
    for job_id, command, log in commands:
        log.parent.mkdir(parents=True, exist_ok=True)
        stream = log.open("x", encoding="utf-8", newline="\n")
        try:
            processes[job_id] = (subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, text=True), stream)
        except BaseException:
            stream.close()
            raise
    health_path = audit_root / "four_lane_wave_live_health.json"
    last_health: dict[str, Any] = {}
    while processes:
        states: list[dict[str, Any]] = []
        for job_id, (process, stream) in list(processes.items()):
            returncode = process.poll()
            states.append({"job_id": job_id, "pid": process.pid, "returncode": returncode})
            if returncode is not None:
                stream.close()
                del processes[job_id]
        last_health = {
            "schema": "md_qd_swarm_t32_city_only_c3_four_lane_wave_live_health_v1",
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "active_worker_count": len(processes), "worker_states": states, "gpu": _gpu_snapshot(),
        }
        _atomic_json(health_path, last_health)
        if processes:
            time.sleep(max(5, int(args.poll_seconds)))
    rows: list[dict[str, Any]] = []
    all_passed = True
    for worker in workers:
        job_id = str(worker["job_id"])
        completion = audit_root / "four_lane_wave_workers" / job_id / f"city_only_c3_{job_id}_collection_block_completion_v1.json"
        log = audit_root / "four_lane_wave_workers" / job_id / "execute_stdout_stderr.log"
        child = _read(completion) if completion.is_file() else {}
        passed = child.get("gate_status") == "pass_city_only_c3_collection_block"
        rows.append({"job_id": job_id, "completion": _binding(completion) if completion.is_file() else {"path": str(completion), "exists": False}, "execute_stdout_stderr": _binding(log), "passed": passed})
        all_passed = all_passed and passed
    completion = {
        "schema": "md_qd_swarm_t32_city_only_c3_four_lane_wave_completion_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(), "preflight": _binding(preflight_path),
        "authorization": _binding(authorization_path), "workers": rows,
        "global_maximum_parallel_isaac_processes": worker_count, "per_worker_maximum_parallel_isaac_processes": 1,
        "final_gpu": _gpu_snapshot(), "last_live_health": _binding(health_path) if health_path.is_file() else None,
        "gate_status": "pass_city_only_c3_four_lane_wave" if all_passed else "fail_city_only_c3_four_lane_wave",
        "claim_boundary": "Four fresh City train collection blocks, if passed, are strict collection evidence only. They are not C3 training, true RL, QD, development evaluation, validation, blind, map-disjoint, or generalization evidence.",
    }
    _write_new(completion_path, completion)
    print(json.dumps({"completion": _binding(completion_path), "gate_status": completion["gate_status"]}, indent=2))
    return 0 if all_passed else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pre = sub.add_parser("preflight")
    pre.add_argument("--dispatch", type=Path, required=True)
    pre.add_argument("--paired-audit", type=Path, required=True)
    pre.add_argument("--job-id", action="append", required=True)
    pre.add_argument("--audit-root", type=Path, required=True)
    pre.add_argument("--preflight", type=Path, required=True)
    pre.add_argument("--authorization", type=Path, required=True)
    pre.add_argument("--allow-development", action="store_true")
    pre.add_argument("--worker-count", type=int, choices=(2, 4), default=4)
    exe = sub.add_parser("execute")
    exe.add_argument("--preflight", type=Path, required=True)
    exe.add_argument("--authorization", type=Path, required=True)
    exe.add_argument("--audit-root", type=Path, required=True)
    exe.add_argument("--completion", type=Path, required=True)
    exe.add_argument("--poll-seconds", type=int, default=30)
    args = parser.parse_args()
    try:
        return preflight(args) if args.command == "preflight" else execute(args)
    except (WaveError, OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        print(json.dumps({"error": str(exc), "command": args.command}, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
