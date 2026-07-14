"""Fail closed when a C2d slate mixes execution-runner implementations.

Forced-candidate deltas are comparable only when every seed in a U220 screen
or U440 confirmation slate uses the same live execution shell.  A repair
runner is a new executable version, not a per-seed exception.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def inspect_manifest(manifest_path: Path) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    payload = _read_json(manifest_path)
    errors: list[str] = []
    runner_records: list[dict[str, Any]] = []
    jobs = list(payload.get("jobs") or [])
    if not jobs:
        errors.append("manifest_has_no_jobs")
    for job in jobs:
        job_id = str(job.get("job_id") or "missing")
        seed = job.get("seed")
        command = list(dict(job.get("episode_input") or {}).get("command") or [])
        if len(command) < 2:
            errors.append(f"{job_id}:missing_episode_runner_command")
            continue
        runner = Path(str(command[1])).resolve()
        if not runner.is_file():
            errors.append(f"{job_id}:runner_missing")
            runner_hash = None
        else:
            runner_hash = _sha256(runner)
        runner_records.append(
            {
                "job_id": job_id,
                "seed": seed,
                "runner": str(runner),
                "runner_sha256": runner_hash,
            }
        )
    identities = {
        (str(row.get("runner")), str(row.get("runner_sha256")))
        for row in runner_records
        if row.get("runner_sha256")
    }
    if len(identities) != 1:
        errors.append("mixed_execution_runner_path_or_hash")
    report = {
        "schema": "md_qd_swarm_t32_c2d_execution_uniformity_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "job_count": len(jobs),
        "runner_records": runner_records,
        "distinct_runner_identity_count": len(identities),
        "errors": errors,
        "gate_status": (
            "pass_c2d_uniform_execution_runner_contract"
            if not errors
            else "fail_c2d_mixed_or_missing_execution_runner"
        ),
        "c2_oracle_permission": False,
        "training_permission": False,
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    audit = subparsers.add_parser("audit")
    audit.add_argument("--manifest", required=True)
    audit.add_argument("--output", required=True)
    args = parser.parse_args()
    report = inspect_manifest(Path(args.manifest))
    _write_json(Path(args.output).resolve(), report)
    print(json.dumps({"gate_status": report["gate_status"], "error_count": len(report["errors"])}, sort_keys=True))
    return 0 if not report["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
