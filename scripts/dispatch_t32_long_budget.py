"""Dispatch a long T32 budget only after a fresh bound preflight passes.

The dispatcher is the only supported launch path for new long T32 budgets.
It defaults to command-only output; ``--execute`` is required to start the
bound command.  It is intentionally generic so C3/C4/C5 and formal methods
share the same guard rather than accumulating wrapper-specific defaults.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
POLICY_PATH = PLAN / "T32_LONG_BUDGET_PREFLIGHT_POLICY_2026-07-12.json"
PREFLIGHT_SCHEMA = "md_qd_swarm_t32_long_budget_preflight_v1"
SCHEMA = "md_qd_swarm_t32_long_budget_dispatch_v1"


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def _parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", type=Path, required=True)
    parser.add_argument("--entrypoint", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="command after --; it must name the bound entrypoint")
    args = parser.parse_args()

    manifest_path = args.job_manifest.resolve()
    entrypoint = args.entrypoint.resolve()
    preflight_path = args.preflight.resolve()
    run_root = args.run_root.resolve()
    try:
        policy = _read(POLICY_PATH)
        report = _read(preflight_path)
        if str(report.get("schema")) != PREFLIGHT_SCHEMA:
            raise ValueError("preflight schema is unsupported")
        if str(report.get("gate_status")) != "pass_long_budget_dispatch_preflight":
            raise ValueError("preflight did not pass")
        expected_manifest_hash = _sha256(manifest_path)
        expected_entrypoint_hash = _sha256(entrypoint)
        if str(dict(report.get("job_manifest") or {}).get("sha256")) != expected_manifest_hash:
            raise ValueError("preflight is bound to a different JobManifest")
        if str(dict(report.get("entrypoint") or {}).get("sha256")) != expected_entrypoint_hash:
            raise ValueError("preflight is bound to a different entrypoint")
        if Path(str(report.get("run_root") or "")).resolve() != run_root:
            raise ValueError("preflight run_root differs from dispatch run_root")
        max_age_minutes = float(dict(policy.get("hard_limits") or {}).get("maximum_preflight_age_minutes", 30))
        age_minutes = (datetime.now(timezone.utc) - _parse_utc(str(report.get("created_utc") or ""))).total_seconds() / 60.0
        if age_minutes < 0 or age_minutes > max_age_minutes:
            raise ValueError(f"preflight age {age_minutes:.1f} minutes exceeds {max_age_minutes:.1f}")
        if run_root.exists() and any(run_root.iterdir()):
            raise ValueError("run_root became nonempty after preflight")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    command = [str(value) for value in args.command]
    if command and command[0] == "--":
        command = command[1:]
    if args.execute:
        if not command:
            parser.error("--execute requires a command after --")
        if str(entrypoint) not in command:
            parser.error("dispatch command does not include the exact bound entrypoint")
    dispatch = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "job_manifest": {"path": str(manifest_path), "sha256": _sha256(manifest_path)},
        "entrypoint": {"path": str(entrypoint), "sha256": _sha256(entrypoint)},
        "preflight": {"path": str(preflight_path), "sha256": _sha256(preflight_path)},
        "run_root": str(run_root),
        "command": command,
        "execute_requested": bool(args.execute),
        "dispatch_status": "command_only_preflight_verified",
    }
    if not args.execute:
        print(json.dumps(dispatch, indent=2))
        return 0

    run_root.mkdir(parents=True, exist_ok=False)
    _write(run_root / "long_budget_dispatch.json", dispatch)
    result = subprocess.run(command, cwd=ROOT)
    dispatch["completed_utc"] = datetime.now(timezone.utc).isoformat()
    dispatch["returncode"] = int(result.returncode)
    dispatch["dispatch_status"] = "completed" if result.returncode == 0 else "execution_failed"
    _write(run_root / "long_budget_dispatch.json", dispatch)
    return int(result.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
