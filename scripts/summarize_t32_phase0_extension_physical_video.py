#!/usr/bin/env python3
"""Summarize L1/L2/L5 physical execution and fresh-process replay evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from amend_t32_phase0_physical_arrival_gate_manifest import validate


EXPECTED_CELLS = {("L1", "G0"), ("L1", "G1"), ("L2", "G0"), ("L2", "G1"), ("L5", "G0"), ("L5", "G1")}
REQUIRED_CHECKS = {
    "aggregate_contact_never_exceeds_0_20_n",
    "all_positions_finite",
    "all_segments_reached",
    "frozen_static_guard_bound",
    "no_live_safety_termination",
    "per_step_trace_complete",
    "physical_proxy_clearance_at_least_0_75_m",
    "physical_trace_video_nonblank",
    "physical_video_has_three_keyframes",
    "static_contract_bound",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "sha256": _sha256(path), "size_bytes": int(path.stat().st_size)}


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _bound(binding: Any) -> bool:
    row = dict(binding or {})
    path = Path(str(row.get("path") or "")).resolve()
    return path.is_file() and str(row.get("sha256") or "") == _sha256(path)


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
    parser.add_argument("--job-manifest", type=Path, required=True)
    parser.add_argument("--physical-batch-summary", type=Path, required=True)
    parser.add_argument("--replay-batch-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest_path = args.job_manifest.resolve()
    manifest = validate(manifest_path)
    physical = dict(manifest["physical_execution"])
    physical_manifest = dict(physical.get("physical_evidence_manifest") or {})
    physical_outputs = dict(physical.get("output_dirs") or {})
    replay_outputs = dict(physical.get("replay_output_dirs") or {})
    physical_batch_path = args.physical_batch_summary.resolve()
    replay_batch_path = args.replay_batch_summary.resolve()
    physical_batch, replay_batch = _read(physical_batch_path), _read(replay_batch_path)
    errors: list[str] = []
    if str(physical_batch.get("gate_status")) != "pass_phase0_physical_execution_batch_video_pending":
        errors.append("physical batch summary is not passing")
    if str(replay_batch.get("gate_status")) != "pass_phase0_six_cell_physical_trace_replay":
        errors.append("replay batch summary is not passing")
    cells = {(str(job.get("layout_id")), str(job.get("geometry_owner"))) for job in list(manifest.get("jobs") or [])}
    if cells != EXPECTED_CELLS:
        errors.append("manifest cells differ from frozen L1/L2/L5 x G0/G1")
    static_jobs: list[dict[str, Any]] = []
    physical_jobs: list[dict[str, Any]] = []
    for job in list(manifest.get("jobs") or []):
        job_id = str(job["job_id"])
        cell = (str(job["layout_id"]), str(job["geometry_owner"]))
        static_path = Path(str(job["output_dir"])).resolve() / "target_live_guard_result.json"
        execution_path = Path(str(physical_outputs[job_id])).resolve() / "physical_live_flight_execution_result.json"
        replay_path = Path(str(replay_outputs[job_id])).resolve() / "physical_live_flight_guard_result.json"
        try:
            static, execution, replay = _read(static_path), _read(execution_path), _read(replay_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"{cell}: cannot read static/physical/replay evidence: {exc}")
            continue
        static_jobs.append({
            "job_id": job_id,
            "layout_id": cell[0],
            "geometry_owner": cell[1],
            "static_contract_sha256": str(static.get("static_contract_sha256") or ""),
            "static_guard_result": _binding(static_path),
        })
        if str(execution.get("gate_status")) != "pass_phase1_physical_execution_guard_video_pending" or execution.get("physical_execution_guard_passed") is not True:
            errors.append(f"{cell}: physical execution did not pass")
        if str(replay.get("gate_status")) != "pass_phase1_physical_layout_flight_guard" or replay.get("physical_contact_trajectory_video_guard_passed") is not True:
            errors.append(f"{cell}: fresh-process replay did not pass")
        if str(dict(execution.get("job_manifest") or {}).get("sha256") or "") != str(physical_manifest.get("sha256") or ""):
            errors.append(f"{cell}: physical execution binds another evidence manifest")
        if str(dict(replay.get("job_manifest") or {}).get("sha256") or "") != _sha256(manifest_path):
            errors.append(f"{cell}: replay binds another replay manifest")
        checks = dict(replay.get("checks") or {})
        if not all(checks.get(name) is True for name in REQUIRED_CHECKS):
            errors.append(f"{cell}: required physical/video checks are incomplete")
        observed = dict(replay.get("observed") or {})
        if int(observed.get("physics_steps", 0)) <= 0 or float(observed.get("max_aggregate_contact_force_n", 1.0)) > 0.20 or float(observed.get("min_proxy_clearance_m", -1.0)) < 0.75:
            errors.append(f"{cell}: physical telemetry violates the frozen envelope")
        video = dict(replay.get("video") or {})
        keyframes = list(video.get("keyframes") or [])
        if int(video.get("frames_written", 0)) != 16 or int(video.get("nonblank_frame_count", 0)) != 16 or len(keyframes) != 3:
            errors.append(f"{cell}: replay is not exactly 16/16 frames plus 3 keyframes")
        for binding in [replay.get("physical_execution_result"), replay.get("trace"), video.get("video"), *keyframes]:
            if not _bound(binding):
                errors.append(f"{cell}: replay/trace/video binding is stale")
        physical_jobs.append(replay)
    passed = not errors and len(static_jobs) == 6 and len(physical_jobs) == 6
    payload = {
        "schema": "md_qd_swarm_t32_rivermark_layout_live_target_guard_summary_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass_phase1_layout_target_live_guard" if passed else "fail_phase1_layout_target_live_guard",
        "scope": "L1_L2_L5_x_G0_G1_scene_feasibility_extension",
        "job_manifest": _binding(manifest_path),
        "physical_evidence_manifest": physical_manifest,
        "physical_batch_summary": _binding(physical_batch_path),
        "replay_batch_summary": _binding(replay_batch_path),
        "expected_job_count": 6,
        "completed_job_count": len(physical_jobs),
        "jobs": static_jobs,
        "physical_jobs": physical_jobs,
        "errors": errors,
        "physical_contact_trajectory_video_guard_passed": passed,
        "c3_scene_feasibility_extension_passed": passed,
        "training_or_oracle_permission": False,
        "claim_boundary": "L1/L2/L5 scene feasibility only. Combined C3 permission still requires the independently validated L0/L3/L4 artifact and C3's own development manifest; this is not RL/QD evidence.",
    }
    _write_immutable(args.output.resolve(), payload)
    print(json.dumps({"gate_status": payload["gate_status"], "error_count": len(errors), "output": str(args.output.resolve())}, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
