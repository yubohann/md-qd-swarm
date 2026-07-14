"""Authorize and run the bounded four-lane R13 City/U500 transfer wave."""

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
SCHEMA = "md_qd_swarm_t32_city_u500_r13_transfer_wave_authorization_v1"
STATUS_SCHEMA = "md_qd_swarm_t32_city_u500_r13_transfer_wave_status_v1"
COMPLETION_SCHEMA = "md_qd_swarm_t32_city_u500_r13_transfer_wave_completion_v1"
EXPECTED_JOBS = {
    "city_u500_r13_transfer_seed2026079723_g0t1",
    "city_u500_r13_transfer_seed2026079723_g1t1",
    "city_u500_r13_transfer_seed2026079724_g0t1",
    "city_u500_r13_transfer_seed2026079724_g1t1",
}
TRANSFER_ROLE = "fresh_city_transfer_gate_not_gradient_or_development"


class WaveError(ValueError):
    """Raised for a stale or over-permissive R13 four-lane wave."""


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
        raise WaveError(f"missing bound artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _project(path: Path) -> bool:
    try:
        return path.resolve().is_relative_to(ROOT.resolve()) and path.resolve().drive.upper() != "F:"
    except (OSError, ValueError):
        return False


def _atomic_json(path: Path, payload: dict[str, Any], *, overwrite: bool = True) -> None:
    if path.exists() and not overwrite:
        raise WaveError(f"refusing to overwrite immutable artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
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


def _warnings(paths: list[Path]) -> dict[str, list[str]]:
    needles = ("nan", "out of memory", "oom", "physx", "fatal", "native crash")
    found: dict[str, list[str]] = {}
    for path in paths:
        if not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[-300:]
        except OSError:
            continue
        matches = [line[-500:] for line in lines if any(token in line.lower() for token in needles)]
        if matches:
            found[str(path)] = matches[-12:]
    return found


def authorize(*, preflights: list[Path], authorizations: list[Path], output: Path) -> dict[str, Any]:
    if len(preflights) != 4 or len(authorizations) != 4 or not _project(output):
        raise WaveError("R13 wave requires exactly four project-local preflight/authorization pairs")
    rows: list[dict[str, Any]] = []
    dispatches: set[tuple[str, str]] = set()
    for preflight_path, authorization_path in zip(preflights, authorizations):
        preflight, authorization = _read(preflight_path.resolve()), _read(authorization_path.resolve())
        if (
            preflight.get("gate_status") != "pass_city_only_c3_collection_block_preflight"
            or authorization.get("status") != "authorized_exactly_one_city_only_c3_collection_block"
            or str(dict(authorization.get("preflight") or {}).get("sha256") or "") != _sha(preflight_path.resolve())
        ):
            raise WaveError(f"preflight/authorization is not active: {preflight_path}")
        job = dict(preflight.get("job") or {})
        effective = dict(authorization.get("effective_execution") or {})
        permissions = dict(authorization.get("permissions") or {})
        if (
            str(job.get("job_id") or "") not in EXPECTED_JOBS
            or str(job.get("layout_split_role") or "") != TRANSFER_ROLE
            or int(effective.get("max_parallel_isaac_processes", -1)) != 1
            or int(effective.get("retries", -1)) != 0
            or int(effective.get("forced_actions", -1)) != 4
            or permissions.get("this_collection_block") is not True
            or permissions.get("transfer_gate_block") is not True
            or permissions.get("parallel_forced_actions") is not False
        ):
            raise WaveError(f"R13 block does not match one-process transfer contract: {job.get('job_id')}")
        dispatch = dict(preflight.get("dispatch") or {})
        dispatches.add((str(dispatch.get("path") or ""), str(dispatch.get("sha256") or "")))
        rows.append({"job_id": job["job_id"], "preflight": _binding(preflight_path), "authorization": _binding(authorization_path), "output_dir": str(preflight.get("output_dir") or "")})
    if {row["job_id"] for row in rows} != EXPECTED_JOBS or len(dispatches) != 1:
        raise WaveError("R13 wave jobs or dispatch binding are not exactly the preregistered four")
    rows.sort(key=lambda row: row["job_id"])
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dispatch": {"path": next(iter(dispatches))[0], "sha256": next(iter(dispatches))[1]},
        "blocks": rows,
        "execution": {"global_maximum_isaac_processes": 4, "per_block_maximum_isaac_processes": 1, "retries": 0, "actions_per_block": 4, "horizon_policy_updates": 500, "steps_per_update": 80},
        "gpu_baseline": _gpu_snapshot(),
        "permissions": {"this_exact_four_block_wave": True, "second_transfer_wave": False, "formal_collection": False, "c3_training": False, "c4": False, "c5": False, "validation64": False, "blind128": False},
        "stop_rule": "Run exactly these four blocks once. A failed block is preserved and does not retry, alter a candidate, launch a replacement seed, or admit training.",
        "claim_boundary": "R13 City/U500 C2-to-C3 transfer execution only. It is not formal collection data, C3 training, RL, QD, validation, blind, map-disjoint, or generalization evidence.",
    }
    _atomic_json(output.resolve(), payload, overwrite=False)
    return payload


def execute(*, authorization_path: Path, wave_root: Path) -> dict[str, Any]:
    authorization_path, wave_root = authorization_path.resolve(), wave_root.resolve()
    if not _project(authorization_path) or not _project(wave_root):
        raise WaveError("R13 wave inputs must be project-local and outside F:")
    authority = _read(authorization_path)
    if authority.get("schema") != SCHEMA or dict(authority.get("permissions") or {}).get("this_exact_four_block_wave") is not True:
        raise WaveError("R13 four-lane wave authorization is not active")
    if wave_root.exists():
        raise WaveError(f"R13 wave root already exists: {wave_root}")
    wave_root.mkdir(parents=True, exist_ok=False)
    workers: list[dict[str, Any]] = []
    processes: list[tuple[dict[str, Any], subprocess.Popen[str], Any]] = []
    for block in list(authority.get("blocks") or []):
        job_id = str(block.get("job_id") or "")
        preflight = Path(str(dict(block.get("preflight") or {}).get("path") or "")).resolve()
        per_block_authorization = Path(str(dict(block.get("authorization") or {}).get("path") or "")).resolve()
        if _sha(preflight) != str(dict(block.get("preflight") or {}).get("sha256") or "") or _sha(per_block_authorization) != str(dict(block.get("authorization") or {}).get("sha256") or ""):
            raise WaveError(f"preflight source drift before wave launch: {job_id}")
        log = wave_root / "workers" / job_id / "manager_stdout_stderr.log"
        log.parent.mkdir(parents=True, exist_ok=False)
        stream = log.open("x", encoding="utf-8", newline="\n")
        command = [str(sys.executable), str(MANAGER), "execute", "--preflight", str(preflight), "--authorization", str(per_block_authorization), "--audit-root", str(wave_root / "block_audits" / job_id)]
        process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, text=True)
        row = {"job_id": job_id, "command": command, "pid": process.pid, "log": str(log), "preflight": _binding(preflight), "authorization": _binding(per_block_authorization)}
        workers.append(row)
        processes.append((row, process, stream))

    status_path = wave_root / "r13_transfer_wave_status.json"
    while any(process.poll() is None for _, process, _ in processes):
        payload = {
            "schema": STATUS_SCHEMA,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "wave_authorization": _binding(authorization_path),
            "workers": [{**row, "returncode": process.poll(), "running": process.poll() is None} for row, process, _ in processes],
            "gpu": _gpu_snapshot(),
            "warnings": _warnings([Path(row["log"]) for row, _, _ in processes]),
            "isaac_started": True,
            "long_rollout_started": True,
        }
        _atomic_json(status_path, payload)
        time.sleep(15)
    exit_rows = []
    for row, process, stream in processes:
        stream.close()
        exit_rows.append({**row, "returncode": process.returncode})
    completion = {
        "schema": COMPLETION_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "wave_authorization": _binding(authorization_path),
        "workers": exit_rows,
        "all_workers_passed": all(int(row["returncode"] or -1) == 0 for row in exit_rows),
        "final_gpu": _gpu_snapshot(),
        "warnings": _warnings([Path(row["log"]) for row in exit_rows]),
        "isaac_started": True,
        "long_rollout_started": True,
        "claim_boundary": "Execution completion only. Individual strict audits and the transfer gate determine whether any result is admissible.",
    }
    _atomic_json(wave_root / "r13_transfer_wave_completion.json", completion)
    _atomic_json(status_path, {**completion, "schema": STATUS_SCHEMA, "state": "completed"})
    return completion


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    auth = sub.add_parser("authorize")
    auth.add_argument("--preflight", type=Path, action="append", required=True)
    auth.add_argument("--block-authorization", type=Path, action="append", required=True)
    auth.add_argument("--output", type=Path, required=True)
    exe = sub.add_parser("execute")
    exe.add_argument("--wave-authorization", type=Path, required=True)
    exe.add_argument("--wave-root", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "authorize":
            payload = authorize(preflights=args.preflight, authorizations=args.block_authorization, output=args.output)
        else:
            payload = execute(authorization_path=args.wave_authorization, wave_root=args.wave_root)
    except (WaveError, OSError, json.JSONDecodeError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    print(json.dumps({"schema": payload.get("schema"), "gate": payload.get("all_workers_passed", payload.get("permissions", {}).get("this_exact_four_block_wave"))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
