"""Audit a persistent City session that exited at an authorized terminal control.

This is intentionally external to Isaac.  It handles Kit versions where
``SimulationApp.close`` ends the process before the worker can write its final
receipt.  It does not turn a process absence into any scientific outcome.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import os
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_t32_city_only_persistent_session_terminal_close_audit_v1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise ValueError(f"missing file: {resolved}")
    return {"path": str(resolved), "sha256": _sha(resolved), "size_bytes": resolved.stat().st_size}


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected object: {path}")
    return value


def _pid_alive(pid: int) -> bool:
    completed = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
        capture_output=True,
        check=False,
        text=True,
    )
    return str(pid) in completed.stdout


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite audit artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False, dir=path.parent) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, indent=2, sort_keys=True, ensure_ascii=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def audit(session_root: Path, pid: int) -> dict[str, Any]:
    root = session_root.resolve()
    terminal = root / "terminal_control.json"
    heartbeat = root / "session_heartbeat.json"
    ready = root / "session_ready.json"
    if not root.is_dir() or not terminal.is_file() or not heartbeat.is_file() or not ready.is_file():
        raise ValueError("persistent session lacks its required close-observer inputs")
    control, heartbeat_payload, ready_payload = _read(terminal), _read(heartbeat), _read(ready)
    session_id = str(ready_payload.get("session_id") or "")
    checks = {
        "terminal_schema": control.get("schema") == "md_qd_swarm_t32_persistent_city_session_terminal_control_v1",
        "terminal_operation": control.get("operation") == "close_persistent_city_session",
        "terminal_session_matches_ready": str(control.get("session_id") or "") == session_id,
        "heartbeat_session_matches_ready": str(heartbeat_payload.get("session_id") or "") == session_id,
        "heartbeat_recorded_no_scientific_command": "No discovery, forced return, collection, training, RL, QD, validation, or blind command has run." in str(heartbeat_payload.get("claim_boundary") or ""),
        "expected_pid_not_alive": not _pid_alive(pid),
        "worker_final_receipt_absent": not (root / "session_closed.json").exists(),
        "f_drive_not_used": root.drive.upper() != "F:",
    }
    passed = all(checks.values())
    return {
        "schema": SCHEMA,
        "created_utc": _utc_now(),
        "session_root": str(root),
        "expected_pid": int(pid),
        "session_id": session_id,
        "checks": checks,
        "terminal_control": _binding(terminal),
        "session_ready": _binding(ready),
        "last_heartbeat": _binding(heartbeat),
        "gate_status": "pass_authorized_terminal_close_observed_externally" if passed else "fail_terminal_close_observer_audit",
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "External lifecycle observation only. The worker final receipt was not written after SimulationApp.close; no C3, RL, QD, validation, or blind conclusion follows.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-root", type=Path, required=True)
    parser.add_argument("--expected-pid", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = audit(args.session_root, args.expected_pid)
    _write_new(args.output.resolve(), payload)
    print(json.dumps({"gate_status": payload["gate_status"], "output": str(args.output.resolve())}, indent=2))
    return 0 if payload["gate_status"].startswith("pass_") else 1


if __name__ == "__main__":
    raise SystemExit(main())
