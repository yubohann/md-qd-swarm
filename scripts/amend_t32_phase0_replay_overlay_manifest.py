#!/usr/bin/env python3
"""Create a replay-only overlay bound to completed Phase-0 physical evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from amend_t32_phase0_physical_arrival_gate_manifest import validate
import build_t32_rivermark_layout_live_target_guard_manifest as manifest_module


ROOT = Path(__file__).resolve().parents[1]
REPLAY_RUNNER = ROOT / "scripts" / "run_t32_rivermark_layout_physical_trace_replay.py"
REPLAY_BATCH_RUNNER = ROOT / "scripts" / "run_t32_phase0_trace_replay_batch.ps1"
AMENDMENT_BUILDER = Path(__file__).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "sha256": _sha256(path), "size_bytes": int(path.stat().st_size)}


def _write_immutable(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    descriptor = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--replay-run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source_path = args.source_manifest.resolve()
    replay_root = args.replay_run_root.resolve()
    output = args.output.resolve()
    source = validate(source_path)
    if ROOT not in replay_root.parents:
        raise ValueError("replay run root must remain inside the project")
    physical = dict(source.get("physical_execution") or {})
    physical["physical_evidence_manifest"] = _binding(source_path)
    physical["replay_amendment_builder"] = _binding(AMENDMENT_BUILDER)
    physical["trace_replay_runner"] = _binding(REPLAY_RUNNER)
    physical["trace_replay_batch_runner"] = _binding(REPLAY_BATCH_RUNNER)
    physical["replay_output_dirs"] = {
        str(job["job_id"]): str(replay_root / str(job["job_id"]))
        for job in list(source.get("jobs") or [])
    }
    source["physical_execution"] = physical
    source["prelaunch_review"] = {
        "operator_time_notice_given": False,
        "parameter_bridge_checked": False,
        "output_isolation_checked": False,
        "smoke_fields_read": False,
        "estimated_wall_clock_minutes": None,
        "estimate_basis": "",
        "reviewed_sources": [],
        "smoke_field_audit": {},
    }
    if manifest_module._static_contract_sha256(source) != str(source.get("static_contract_sha256") or ""):
        raise ValueError("replay-only overlay changed the static contract")
    source["payload_sha256"] = manifest_module._payload_sha256(source)
    _write_immutable(output, source)
    validate(output)
    print(json.dumps({
        "gate_status": "pass_phase0_replay_overlay_amendment",
        "output": str(output),
        "physical_evidence_manifest": _binding(source_path),
        "replay_job_count": len(list(source.get("jobs") or [])),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
