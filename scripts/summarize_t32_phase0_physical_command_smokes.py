#!/usr/bin/env python3
"""Fail-closed aggregate of per-job Phase-0 physical command smokes."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_t32_rivermark_layout_live_target_guard_manifest as manifest_module


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        handle.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", type=Path, required=True)
    parser.add_argument("--smoke-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest_path = args.job_manifest.resolve()
    manifest = manifest_module.validate(manifest_path)
    expected = [str(row["job_id"]) for row in list(manifest.get("jobs") or [])]
    physical = dict(manifest.get("physical_execution") or {})
    errors: list[str] = []
    rows: list[dict[str, Any]] = []
    for job_id in expected:
        path = args.smoke_dir.resolve() / f"{job_id}.json"
        if not path.is_file():
            errors.append(f"missing smoke: {job_id}")
            continue
        row = read_json(path)
        checks = dict(row.get("checks") or {})
        if (
            str(row.get("gate_status")) != "pass_phase1_physical_guard_command_smoke"
            or str(row.get("job_id")) != job_id
            or str(dict(row.get("job_manifest") or {}).get("payload_sha256")) != str(manifest.get("payload_sha256"))
            or str(row.get("runner_sha256")) != str(dict(physical.get("runner") or {}).get("sha256"))
            or not checks
            or not all(bool(value) for value in checks.values())
        ):
            errors.append(f"invalid or stale physical command smoke: {job_id}")
        rows.append({
            "job_id": job_id,
            "smoke": manifest_module._binding(path),
            "output_dir": str(row.get("output_dir") or ""),
            "checks": checks,
            "gate_status": str(row.get("gate_status") or ""),
        })

    payload = {
        "schema": "md_qd_swarm_t32_phase0_physical_command_smoke_summary_v1",
        "job_manifest": {
            **manifest_module._binding(manifest_path),
            "payload_sha256": str(manifest.get("payload_sha256")),
        },
        "job_manifest_payload_sha256": str(manifest.get("payload_sha256")),
        "runner": dict(physical.get("runner") or {}),
        "dispatch_runner": dict(physical.get("dispatch_runner") or {}),
        "expected_job_ids": expected,
        "rows": rows,
        "errors": errors,
        "gate_status": "pass_phase0_physical_command_smoke_summary" if not errors and len(rows) == len(expected) else "fail_phase0_physical_command_smoke_summary",
        "claim_boundary": "Command/output-isolation smoke only; no Isaac physics, replay, C3, RL or QD execution occurred.",
    }
    write_json(args.output.resolve(), payload)
    print(json.dumps({"gate_status": payload["gate_status"], "job_count": len(rows), "output": str(args.output.resolve())}, indent=2))
    return 0 if not errors and len(rows) == len(expected) else 1


if __name__ == "__main__":
    raise SystemExit(main())
