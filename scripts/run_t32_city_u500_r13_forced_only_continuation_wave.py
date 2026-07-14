"""Audit, authorize, and run the R13 forced-only continuation wave.

This executor is deliberately narrower than the original R13 wave: it can
reuse only the four immutable completed discovery artifacts from the failed
pre-Isaac binding wave, and can run only their previously unstarted forced
replays.  It never launches discovery, replacement seeds, training, C4/C5,
validation, or blind evaluation.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
MANAGER = ROOT / "scripts" / "manage_t32_city_only_c3_collection_block.py"
SCHEMA = "md_qd_swarm_t32_city_u500_r13_forced_only_continuation_authorization_v1"
AUDIT_SCHEMA = "md_qd_swarm_t32_city_u500_r13_forced_only_continuation_source_binding_audit_v1"
STATUS_SCHEMA = "md_qd_swarm_t32_city_u500_r13_forced_only_continuation_status_v1"
COMPLETION_SCHEMA = "md_qd_swarm_t32_city_u500_r13_forced_only_continuation_completion_v1"
TRANSFER_ROLE = "fresh_city_transfer_gate_not_gradient_or_development"
EXPECTED_JOBS = {
    "city_u500_r13_transfer_seed2026079723_g0t1",
    "city_u500_r13_transfer_seed2026079723_g1t1",
    "city_u500_r13_transfer_seed2026079724_g0t1",
    "city_u500_r13_transfer_seed2026079724_g1t1",
}
CURRENT_CODE = {
    "manager": MANAGER,
    "replay_binding": ROOT / "scripts" / "build_t32_city_only_c3_forced_replay_binding.py",
    "forced": ROOT / "scripts" / "run_t32_c3_forced_return_label.py",
    "discovery": ROOT / "scripts" / "run_t32_c3_candidate_discovery.py",
    "discovery_auditor": ROOT / "scripts" / "audit_t32_city_only_c3_collection_discovery.py",
    "ledger": ROOT / "scripts" / "render_t32_c3_run_ledger.py",
}


class ContinuationError(ValueError):
    """Raised when a continuation would exceed its immutable recovery scope."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ContinuationError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ContinuationError(f"required file is missing: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _project(path: Path) -> bool:
    try:
        path = path.resolve()
        return path.drive.upper() != "F:" and path.is_relative_to(ROOT.resolve())
    except (OSError, ValueError):
        return False


def _atomic_json(path: Path, payload: dict[str, Any], *, overwrite: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise ContinuationError(f"refusing to overwrite immutable artifact: {path}")
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=True, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _gpu_snapshot() -> dict[str, Any]:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            capture_output=True,
            timeout=15,
        )
        return {"available": completed.returncode == 0, "stdout": completed.stdout.strip(), "stderr": completed.stderr.strip()}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "error": repr(exc)}


def _pair_checks(preflight_path: Path, authorization_path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, bool]]:
    preflight, authorization = _read(preflight_path), _read(authorization_path)
    job = dict(preflight.get("job") or {})
    output = Path(str(preflight.get("output_dir") or "")).resolve()
    strict = Path(str(dict(preflight.get("strict_discovery_audit") or {}).get("path") or "")).resolve()
    discovery = output / "c3_candidate_discovery_result.json"
    forced_root = output / "forced_returns"
    code = dict(preflight.get("current_code") or {})
    permissions = dict(authorization.get("permissions") or {})
    checks = {
        "preflight_gate": preflight.get("gate_status") == "pass_city_only_c3_collection_block_preflight",
        "authorization_gate": authorization.get("status") == "authorized_exactly_one_city_only_c3_collection_block",
        "authorization_binds_preflight": str(dict(authorization.get("preflight") or {}).get("sha256") or "") == _sha(preflight_path),
        "recovery_only": preflight.get("recovery_of_completed_discovery") is True and preflight.get("reused_prior_command_only_plan") is False,
        "exact_transfer_job": str(job.get("job_id") or "") in EXPECTED_JOBS and str(job.get("layout_split_role") or "") == TRANSFER_ROLE,
        "output_isolation": _project(output) and output == Path(str(job.get("output_dir") or "")).resolve(),
        "existing_discovery": discovery.is_file() and strict.is_file() and _read(strict).get("gate_status") == "pass_city_only_c3_collection_discovery_strict_lineage_and_runtime_opportunity",
        "strict_audit_binds_discovery": strict.is_file() and str(dict(_read(strict).get("discovery_result") or {}).get("sha256") or "") == _sha(discovery),
        "no_prior_forced_shards": not forced_root.exists() or not any(forced_root.iterdir()),
        "current_code_bound": all(
            path.is_file() and str(dict(code.get(name) or {}).get("sha256") or "") == _sha(path)
            for name, path in CURRENT_CODE.items()
        ),
        "scope_closed": permissions.get("this_collection_block") is True
        and permissions.get("transfer_gate_block") is True
        and all(permissions.get(key) is False for key in ("c3_training", "c4", "c5", "validation64", "blind128", "second_seed", "parallel_block")),
    }
    return preflight, authorization, checks


def _validated_blocks(preflights: list[Path], authorizations: list[Path]) -> list[dict[str, Any]]:
    if len(preflights) != 4 or len(authorizations) != 4:
        raise ContinuationError("R13 continuation requires exactly four preflight/authorization pairs")
    rows: list[dict[str, Any]] = []
    for preflight_path, authorization_path in zip(preflights, authorizations):
        preflight_path, authorization_path = preflight_path.resolve(), authorization_path.resolve()
        if not _project(preflight_path) or not _project(authorization_path):
            raise ContinuationError("continuation inputs must be project-local and outside F:")
        preflight, authorization, checks = _pair_checks(preflight_path, authorization_path)
        if not all(checks.values()):
            raise ContinuationError(f"continuation pair failed: {preflight_path}: {[key for key, value in checks.items() if not value]}")
        strict = Path(str(dict(preflight.get("strict_discovery_audit") or {}).get("path") or "")).resolve()
        rows.append({
            "job_id": str(preflight.get("job_id") or ""),
            "preflight": _binding(preflight_path),
            "authorization": _binding(authorization_path),
            "strict_discovery_audit": _binding(strict),
            "output_dir": str(preflight.get("output_dir") or ""),
            "checks": checks,
        })
    if {row["job_id"] for row in rows} != EXPECTED_JOBS:
        raise ContinuationError("continuation jobs are not exactly the R13 four-block set")
    return sorted(rows, key=lambda row: row["job_id"])


def audit(*, preflights: list[Path], authorizations: list[Path], output: Path) -> dict[str, Any]:
    rows = _validated_blocks(preflights, authorizations)
    payload = {
        "schema": AUDIT_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "entrypoint": _binding(Path(__file__)),
        "current_code": {name: _binding(path) for name, path in CURRENT_CODE.items()},
        "blocks": rows,
        "checks": {"four_exact_blocks": len(rows) == 4, "all_pair_checks": all(all(row["checks"].values()) for row in rows)},
        "gate_status": "pass_city_u500_r13_forced_only_continuation_source_binding",
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "CPU-only source/preflight reconciliation for four forced-only continuations. It neither reruns discovery nor authorizes collection, training, RL, QD, validation, blind, C4, or C5.",
    }
    _atomic_json(output.resolve(), payload, overwrite=False)
    return payload


def authorize(*, preflights: list[Path], authorizations: list[Path], audit_path: Path, output: Path) -> dict[str, Any]:
    audit_path = audit_path.resolve()
    if not _project(audit_path) or not audit_path.is_file():
        raise ContinuationError("continuation source-binding audit is missing or out of scope")
    audit_payload = _read(audit_path)
    if audit_payload.get("schema") != AUDIT_SCHEMA or audit_payload.get("gate_status") != "pass_city_u500_r13_forced_only_continuation_source_binding":
        raise ContinuationError("continuation source-binding audit did not pass")
    rows = _validated_blocks(preflights, authorizations)
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "entrypoint": _binding(Path(__file__)),
        "source_binding_audit": _binding(audit_path),
        "blocks": rows,
        "execution": {"global_maximum_isaac_processes": 4, "per_block_maximum_isaac_processes": 1, "retries": 0, "forced_actions_per_block": 4, "horizon_policy_updates": 500, "steps_per_update": 80},
        "permissions": {"this_exact_forced_only_wave": True, "discovery_rerun": False, "replacement_seed": False, "formal_collection": False, "c3_training": False, "c4": False, "c5": False, "validation64": False, "blind128": False},
        "stop_rule": "Run these four forced-only continuations once. Any action failure is preserved; do not rerun discovery, retry an action, alter a candidate, add a seed, or admit training.",
        "claim_boundary": "R13 forced-only continuation execution. It reuses immutable completed discoveries and executes only the previously unstarted forced returns; it is not C3 training, RL, QD, validation, blind, map-disjoint, or generalization evidence.",
    }
    _atomic_json(output.resolve(), payload, overwrite=False)
    return payload


def execute(*, authorization_path: Path, wave_root: Path) -> dict[str, Any]:
    authorization_path, wave_root = authorization_path.resolve(), wave_root.resolve()
    if not _project(authorization_path) or not _project(wave_root):
        raise ContinuationError("continuation authorization and output must be project-local and outside F:")
    authority = _read(authorization_path)
    if authority.get("schema") != SCHEMA or dict(authority.get("permissions") or {}).get("this_exact_forced_only_wave") is not True:
        raise ContinuationError("forced-only continuation authorization is not active")
    if str(dict(authority.get("entrypoint") or {}).get("sha256") or "") != _sha(Path(__file__)):
        raise ContinuationError("continuation executor source drifted after authorization")
    if wave_root.exists():
        raise ContinuationError(f"continuation wave root already exists: {wave_root}")
    blocks = list(authority.get("blocks") or [])
    if {str(row.get("job_id") or "") for row in blocks} != EXPECTED_JOBS:
        raise ContinuationError("continuation authorization does not have the exact four jobs")
    wave_root.mkdir(parents=True, exist_ok=False)
    workers: list[dict[str, Any]] = []
    processes: list[tuple[dict[str, Any], subprocess.Popen[str], Any]] = []
    for block in blocks:
        job_id = str(block["job_id"])
        preflight = Path(str(dict(block["preflight"]).get("path") or "")).resolve()
        per_block_authorization = Path(str(dict(block["authorization"]).get("path") or "")).resolve()
        strict = Path(str(dict(block["strict_discovery_audit"]).get("path") or "")).resolve()
        _, _, checks = _pair_checks(preflight, per_block_authorization)
        if not all(checks.values()):
            raise ContinuationError(f"continuation source/preflight drift before launch: {job_id}")
        log = wave_root / "workers" / job_id / "manager_stdout_stderr.log"
        log.parent.mkdir(parents=True, exist_ok=False)
        stream = log.open("x", encoding="utf-8", newline="\n")
        command = [str(sys.executable), str(MANAGER), "execute", "--preflight", str(preflight), "--authorization", str(per_block_authorization), "--audit-root", str(wave_root / "block_audits" / job_id), "--resume-discovery", "--strict-discovery-audit", str(strict)]
        process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, text=True)
        row = {"job_id": job_id, "command": command, "pid": process.pid, "log": str(log), "preflight": _binding(preflight), "authorization": _binding(per_block_authorization), "strict_discovery_audit": _binding(strict)}
        workers.append(row)
        processes.append((row, process, stream))
    status_path = wave_root / "r13_forced_only_continuation_status.json"
    while any(process.poll() is None for _, process, _ in processes):
        payload = {"schema": STATUS_SCHEMA, "updated_utc": datetime.now(timezone.utc).isoformat(), "authorization": _binding(authorization_path), "workers": [{**row, "returncode": process.poll(), "running": process.poll() is None} for row, process, _ in processes], "gpu": _gpu_snapshot(), "isaac_started": True, "long_rollout_started": True}
        _atomic_json(status_path, payload)
        time.sleep(15)
    exit_rows = []
    for row, process, stream in processes:
        stream.close()
        exit_rows.append({**row, "returncode": process.returncode})
    # `0` is a successful subprocess exit code but is falsy in Python.  Do
    # not coerce it with ``or`` before evaluating worker completion.
    completion = {"schema": COMPLETION_SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(), "authorization": _binding(authorization_path), "workers": exit_rows, "all_workers_passed": all(row.get("returncode") is not None and int(row["returncode"]) == 0 for row in exit_rows), "final_gpu": _gpu_snapshot(), "isaac_started": True, "long_rollout_started": True, "claim_boundary": "Execution completion only. Individual action strict audits and the R13 transfer gate determine admissibility."}
    _atomic_json(wave_root / "r13_forced_only_continuation_completion.json", completion)
    _atomic_json(status_path, {**completion, "schema": STATUS_SCHEMA, "state": "completed"})
    return completion


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "authorize"):
        current = sub.add_parser(name)
        current.add_argument("--preflight", type=Path, action="append", required=True)
        current.add_argument("--block-authorization", type=Path, action="append", required=True)
        current.add_argument("--output", type=Path, required=True)
        if name == "authorize":
            current.add_argument("--source-binding-audit", type=Path, required=True)
    execute_parser = sub.add_parser("execute")
    execute_parser.add_argument("--wave-authorization", type=Path, required=True)
    execute_parser.add_argument("--wave-root", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "audit":
            payload = audit(preflights=args.preflight, authorizations=args.block_authorization, output=args.output)
        elif args.command == "authorize":
            payload = authorize(preflights=args.preflight, authorizations=args.block_authorization, audit_path=args.source_binding_audit, output=args.output)
        else:
            payload = execute(authorization_path=args.wave_authorization, wave_root=args.wave_root)
    except (ContinuationError, OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"schema": payload.get("schema"), "gate": payload.get("all_workers_passed", payload.get("gate_status", payload.get("permissions", {}).get("this_exact_forced_only_wave")))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
