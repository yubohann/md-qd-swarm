#!/usr/bin/env python3
"""Launch exactly one already-authorized City-Lite C3 action detached.

The launcher exists solely to prevent a foreground orchestration timeout from
orphaning an in-progress Isaac action.  It derives the command from the bound
dispatch, accepts no arbitrary command text, starts no follow-up action, and
writes a durable launch record before returning.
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
from typing import Any

import t32_c3_dispatch_loader as loader


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_t32_c3_detached_one_action_launch_v1"


class LaunchError(ValueError):
    """Raised before any detached child can be started."""


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise LaunchError(f"expected JSON object: {path}")
    return value


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _action_spec(
    *, manifest: dict[str, Any], job_id: str, action_kind: str, action_index: int | None
) -> tuple[dict[str, Any], list[str], Path, Path, Path]:
    job = next((dict(row) for row in manifest.get("jobs") or [] if row.get("job_id") == job_id), None)
    if job is None:
        raise LaunchError("dispatch has no unique requested job")
    output = Path(str(job.get("output_dir") or "")).resolve()
    plan = dict(manifest.get("command_plan") or {})
    if action_kind == "candidate_discovery" and action_index is None:
        command = [str(value) for value in plan.get("discovery_command_only") or []]
        action_output = output
        entrypoint = Path(str(command[1] if len(command) > 1 else "")).resolve()
    elif action_kind == "forced_return" and action_index in (0, 1):
        rows = [
            dict(row) for row in plan.get("forced_action_order") or []
            if int(row.get("action_index", -1)) == int(action_index)
        ]
        if len(rows) != 1:
            raise LaunchError("dispatch does not expose exactly one requested canary forced action")
        command = [str(value) for value in rows[0].get("command_only") or []]
        action_output = output / "forced_returns" / f"action_{int(action_index):02d}"
        entrypoint = Path(str(command[1] if len(command) > 1 else "")).resolve()
    else:
        raise LaunchError("detached launcher permits only discovery, default, or diffusion action 1")
    if not command or command[-1] != "--command-only":
        raise LaunchError("dispatch lacks immutable command-only action plan")
    if "--action-authorization" in command:
        raise LaunchError("command-only action plan unexpectedly includes authorization")
    return job, command, action_output, entrypoint, output


def _live_command(command_only: list[str], authorization: Path) -> list[str]:
    command = [token for token in command_only if token != "--command-only"]
    return [*command, "--action-authorization", str(authorization)]


def preflight(
    *, dispatch_path: Path, job_id: str, action_kind: str, action_index: int | None
) -> dict[str, Any]:
    dispatch_path = dispatch_path.resolve()
    manifest = loader.validate(dispatch_path)
    job, command_only, action_output, entrypoint, _ = _action_spec(
        manifest=manifest, job_id=job_id, action_kind=action_kind, action_index=action_index
    )
    if not entrypoint.is_file() or not Path(command_only[0]).is_file():
        raise LaunchError("current command-only plan has a missing Python or entrypoint")
    return {
        "schema": SCHEMA,
        "command_only": True,
        "dispatch": _binding(dispatch_path),
        "job_id": job_id,
        "action": {
            "kind": action_kind,
            "index": action_index,
            "output_dir": str(action_output),
        },
        "command": command_only,
        "entrypoint": _binding(entrypoint),
        "isaac_started": False,
        "automatic_follow_up": False,
        "claim_boundary": "Detached-launcher command-only preflight only; no authorization consumption, Isaac process, candidate result, label, paired result, collection, training, C4/C5, validation, sealed-final or full-City claim.",
    }


def launch(
    *, dispatch_path: Path, job_id: str, action_kind: str, action_index: int | None,
    authorization_path: Path,
) -> dict[str, Any]:
    dispatch_path = dispatch_path.resolve()
    authorization_path = authorization_path.resolve()
    manifest = loader.validate(dispatch_path)
    job, command_only, action_output, entrypoint, root_output = _action_spec(
        manifest=manifest, job_id=job_id, action_kind=action_kind, action_index=action_index
    )
    if authorization_path != action_output / "c3_one_action_authorization.json":
        raise LaunchError("authorization must be the immutable action-shard authorization")
    loader.validate_action_authorization(
        authorization_path,
        manifest_path=dispatch_path,
        manifest=manifest,
        job=job,
        action_kind=action_kind,
        action_index=action_index,
        output_dir=action_output,
        entrypoint=entrypoint,
    )
    launch_record = action_output / "c3_detached_launch_record.json"
    if launch_record.exists():
        raise LaunchError("detached launch record already exists; retry is forbidden")
    result = (
        root_output / "c3_candidate_discovery_result.json"
        if action_kind == "candidate_discovery"
        else action_output / "c3_forced_return_result.json"
    )
    if result.exists():
        raise LaunchError("action result already exists; detached launch is forbidden")
    live_command = _live_command(command_only, authorization_path)
    stdout_path = action_output / "c3_detached_stdout.txt"
    stderr_path = action_output / "c3_detached_stderr.txt"
    action_output.mkdir(parents=True, exist_ok=True)
    flags = 0
    if os.name == "nt":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
        child = subprocess.Popen(
            live_command,
            cwd=str(ROOT),
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            creationflags=flags,
            close_fds=True,
        )
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "detached_one_action_started_no_automatic_follow_up",
        "dispatch": _binding(dispatch_path),
        "job_id": job_id,
        "action": {
            "kind": action_kind,
            "index": action_index,
            "output_dir": str(action_output),
        },
        "authorization": _binding(authorization_path),
        "entrypoint": _binding(entrypoint),
        "child_pid": int(child.pid),
        "command": live_command,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "retry": 0,
        "one_isaac_process": True,
        "automatic_follow_up": False,
        "claim_boundary": "One detached City-Lite action only. Completion must still be read from its durable result; this launch record is not a candidate result, forced label, paired headroom, collection, training, C4/C5, validation, sealed-final or full-City evidence.",
    }
    _atomic(launch_record, payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", required=True, type=Path)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--action-kind", required=True, choices=("candidate_discovery", "forced_return"))
    parser.add_argument("--action-index", type=int, default=None)
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--command-only", action="store_true")
    args = parser.parse_args()
    try:
        if args.command_only:
            if args.authorization is not None:
                raise LaunchError("command-only launch preflight cannot carry authorization")
            payload = preflight(
                dispatch_path=args.dispatch, job_id=args.job_id,
                action_kind=args.action_kind, action_index=args.action_index,
            )
        else:
            if args.authorization is None:
                raise LaunchError("live detached launch requires exactly one authorization")
            payload = launch(
                dispatch_path=args.dispatch, job_id=args.job_id, action_kind=args.action_kind,
                action_index=args.action_index, authorization_path=args.authorization,
            )
    except (LaunchError, ValueError, OSError) as exc:
        print(json.dumps({"status": "blocked_detached_one_action_launch", "error": str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
