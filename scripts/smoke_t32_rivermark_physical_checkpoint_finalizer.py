"""Manifest-bound positive/negative smoke for Phase-1 checkpoint finalization.

The fixture has no Isaac physics claim.  It only verifies that a complete,
hash-bound checkpoint can be finalized and that altered or incomplete traces
cannot be promoted to a passing physical execution result.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import finalize_t32_rivermark_layout_physical_execution as finalizer
import run_t32_rivermark_layout_live_flight_guard as physical_runner


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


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


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _expected_checks(*, all_segments_reached: bool) -> dict[str, bool]:
    return {
        "frozen_static_guard_bound": True,
        "static_contract_bound": True,
        "all_segments_reached": bool(all_segments_reached),
        "per_step_trace_complete": True,
        "all_positions_finite": True,
        "no_live_safety_termination": True,
        "physical_proxy_clearance_at_least_0_75_m": True,
        "aggregate_contact_never_exceeds_0_20_n": True,
    }


def _build_fixture(
    directory: Path,
    manifest_path: Path,
    job_id: str,
    *,
    omit_last_segment: bool = False,
    unreached_last_segment: bool = False,
    stop_before_last_after_unreached: bool = False,
) -> tuple[Path, Path]:
    """Create a strictly bound synthetic trace fixture outside experiment output."""

    if sum((omit_last_segment, unreached_last_segment, stop_before_last_after_unreached)) > 1:
        raise ValueError("fixture modes are mutually exclusive")
    from scripts.amend_t32_phase0_physical_arrival_gate_manifest import validate

    manifest = validate(manifest_path)
    jobs = [dict(row) for row in list(manifest["jobs"]) if str(row.get("job_id")) == job_id]
    if len(jobs) != 1:
        raise ValueError(f"fixture requires exactly one manifest job: {job_id}")
    job = jobs[0]
    static_path = Path(str(job["output_dir"])) / "target_live_guard_result.json"
    static = _read(static_path)
    if str(static.get("gate_status")) != "pass_final_stage_target_geometry_render_guard_contact_pending":
        raise ValueError("fixture requires a passing current static guard")
    audit_path = Path(str(dict(job["target"])["audit_manifest"]["path"])).resolve()
    hidden_path = Path(str(dict(job["target"])["hidden_manifest_evaluator_only"]["path"])).resolve()
    bounds_path = Path(str(job["final_stage_audit"]["path"])).resolve()
    scene_path = Path(str(job["scene_usda"]["path"])).resolve()
    representative_index, target = physical_runner._representative_target(_read(audit_path), job_id, None)
    route = [[float(value) for value in row] for row in list(target["canonical_route_waypoints_m"])]
    stable_steps = int(dict(manifest["physical_execution"])["waypoint_stable_steps"])
    records: list[dict[str, Any]] = []
    segment_reports: list[dict[str, Any]] = []
    executable_segment_count = len(route) - 1 - int(omit_last_segment or stop_before_last_after_unreached)
    for segment_index, waypoint in enumerate(route[1:]):
        if segment_index >= executable_segment_count:
            if omit_last_segment:
                segment_reports.append({
                    "segment_index": segment_index,
                    "waypoint_xyz_m": waypoint,
                    "reached": False,
                    "physics_steps": 0,
                    "min_proxy_clearance_m": 2.0,
                    "max_aggregate_contact_force_n": 0.0,
                    "safety_termination_reason": None,
                })
            continue
        is_unreached = (
            (unreached_last_segment and segment_index == len(route) - 2)
            or (stop_before_last_after_unreached and segment_index == executable_segment_count - 1)
        )
        distance = 2.0 if is_unreached else 0.1
        for segment_step in range(stable_steps):
            records.append({
                "physics_step": len(records),
                "segment_index": segment_index,
                "segment_step": segment_step,
                "root_pos_w": waypoint,
                "root_lin_vel_w": [0.0, 0.0, 0.0],
                "distance_to_waypoint_m": distance,
                "min_proxy_clearance_m": 2.0,
                "aggregate_contact_force_n": 0.0,
                "route_waypoint_xyz_m": waypoint,
                "contact_counterpart_identity": "fixture_only",
            })
        segment_reports.append({
            "segment_index": segment_index,
            "waypoint_xyz_m": waypoint,
            "reached": not is_unreached,
            "physics_steps": stable_steps,
            "min_proxy_clearance_m": 2.0,
            "max_aggregate_contact_force_n": 0.0,
            "safety_termination_reason": None,
        })
    all_segments_reached = not omit_last_segment and not unreached_last_segment and not stop_before_last_after_unreached
    checks = _expected_checks(all_segments_reached=all_segments_reached)
    trace_path = directory / "physical_live_flight_trace.json"
    trace = {
        "schema": finalizer.TRACE_SCHEMA,
        "created_utc": "fixture",
        "job_id": job_id,
        "layout_id": str(job["layout_id"]),
        "geometry_owner": str(job["geometry_owner"]),
        "base_seed": int(dict(job["target"])["base_seed"]),
        "representative_target_index": representative_index,
        "representative_target_id": str(target["candidate_id"]),
        "trace_stride": 1,
        "dt_s": float(dict(manifest["physical_execution"])["physics_dt_s"]),
        "route_waypoints_m": route,
        "steps_recorded": len(records),
        "steps_simulated": len(records),
        "records": records,
    }
    _write(trace_path, trace)
    observed = {
        "physics_steps": len(records),
        "min_proxy_clearance_m": 2.0,
        "max_aggregate_contact_force_n": 0.0,
        "contact_counterpart_identity": "fixture_only",
        "nonfinite_state": False,
        "safety_terminated": False,
        "safety_termination_reason": None,
    }
    passed = all(checks.values())
    execution_template = {
        "schema": finalizer.RESULT_SCHEMA,
        "created_utc": "fixture",
        "gate_status": "pass_phase1_physical_execution_guard_video_pending" if passed else "fail_phase1_physical_execution_guard",
        "job_manifest": _binding(manifest_path),
        "job_id": job_id,
        "layout_id": str(job["layout_id"]),
        "layout_split_role": str(job["layout_split_role"]),
        "geometry_owner": str(job["geometry_owner"]),
        "base_seed": int(dict(job["target"])["base_seed"]),
        "static_contract_sha256": str(manifest["static_contract_sha256"]),
        "final_scene_usda": _binding(scene_path),
        "static_guard_result": _binding(static_path),
        "final_stage_bounds_audit": _binding(bounds_path),
        "audit_manifest": _binding(audit_path),
        "hidden_manifest_evaluator_only": _binding(hidden_path),
        "representative_route": {
            "selection": "fixture uses production deterministic selection",
            "target_index": representative_index,
            "target_id": str(target["candidate_id"]),
            "stratum": str(target.get("stratum")),
            "waypoints_m": route,
        },
        "physical_executor": {"controller": "fixture_only_not_isaac"},
        "run_config": {
            "device": "fixture_cpu_only",
            "dt_s": float(dict(manifest["physical_execution"])["physics_dt_s"]),
            "max_steps_per_segment": int(dict(manifest["physical_execution"])["max_steps_per_segment"]),
            "waypoint_tolerance_m": float(dict(manifest["physical_execution"])["waypoint_tolerance_m"]),
            "waypoint_stable_steps": stable_steps,
            "waypoint_max_speed_m_s": float(dict(manifest["physical_execution"])["waypoint_max_speed_m_s"]),
            "horizontal_max_speed_m_s": float(dict(manifest["physical_execution"])["horizontal_max_speed_m_s"]),
            "horizontal_position_to_velocity_gain": float(
                dict(manifest["physical_execution"])["horizontal_position_to_velocity_gain"]
            ),
            "horizontal_velocity_gain": float(dict(manifest["physical_execution"])["horizontal_velocity_gain"]),
            "max_tilt_rad": float(dict(manifest["physical_execution"])["max_tilt_rad"]),
            "trace_stride": 1,
        },
        "segments": segment_reports,
        "observed": observed,
        "trace": _binding(trace_path),
        "checks": checks,
        "physical_execution_guard_passed": passed,
        "physical_contact_trajectory_video_guard_passed": False,
        "diagnostic_only_scene_feasibility": True,
        "training_or_oracle_permission": False,
        "claim_boundary": "Synthetic finalizer fixture only; it has no Isaac physics or scene-feasibility claim.",
    }
    checkpoint_path = directory / "physical_live_flight_completion_checkpoint.json"
    checkpoint = {
        "schema": finalizer.CHECKPOINT_SCHEMA,
        "created_utc": "fixture",
        "checkpoint_state": "complete_route_execution_before_isaac_shutdown",
        "runner": _binding(finalizer.PHYSICAL_RUNNER),
        "job_manifest": _binding(manifest_path),
        "job_id": job_id,
        "layout_id": str(job["layout_id"]),
        "layout_split_role": str(job["layout_split_role"]),
        "geometry_owner": str(job["geometry_owner"]),
        "base_seed": int(dict(job["target"])["base_seed"]),
        "static_contract_sha256": str(manifest["static_contract_sha256"]),
        "static_guard_result": _binding(static_path),
        "trace": _binding(trace_path),
        "representative_route": dict(execution_template["representative_route"]),
        "run_config": dict(execution_template["run_config"]),
        "segments": segment_reports,
        "observed": observed,
        "all_segments_reached": all_segments_reached,
        "safety": {
            "safety_terminated": False,
            "safety_termination_reason": None,
            "all_positions_finite": True,
        },
        "presentation_fleet_handling": {
            "presentation_drone_collision_paths_disabled": [],
            "presentation_drone_collision_disabled_count": 0,
            "layout_collision_proxy_paths_modified": [],
            "reason": "fixture_only",
        },
        "checks": checks,
        "physical_execution_guard_passed": passed,
        "execution_result_template": execution_template,
        "claim_boundary": "Synthetic immutable checkpoint smoke only; it cannot establish a physical or method result.",
    }
    finalizer._write_immutable(checkpoint_path, checkpoint)
    return checkpoint_path, trace_path


def _run_finalizer(manifest_path: Path, checkpoint_path: Path, output: Path, audit: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "finalize_t32_rivermark_layout_physical_execution.py"),
            "--job-manifest", str(manifest_path),
            "--checkpoint", str(checkpoint_path),
            "--output", str(output),
            "--audit-output", str(audit),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", type=Path, required=True)
    parser.add_argument("--job-id", default="phase1_l0_g0_seed2026079300")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest_path = args.job_manifest.resolve()
    output = args.output.resolve()
    checks: dict[str, bool] = {}
    diagnostics: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="t32_checkpoint_finalizer_smoke_") as temporary:
        root = Path(temporary)

        positive_dir = root / "positive"
        positive_dir.mkdir()
        checkpoint_path, trace_path = _build_fixture(positive_dir, manifest_path, str(args.job_id))
        positive_output, positive_audit = positive_dir / "result.json", positive_dir / "audit.json"
        positive = _run_finalizer(manifest_path, checkpoint_path, positive_output, positive_audit)
        diagnostics["positive_stdout"] = positive.stdout[-1000:]
        positive_result = _read(positive_output) if positive_output.is_file() else {}
        checks["complete_hash_bound_checkpoint_finalizes"] = (
            positive.returncode == 0
            and str(positive_result.get("gate_status")) == "pass_phase1_physical_execution_guard_video_pending"
            and bool(positive_result.get("finalized_cpu_only"))
        )

        tampered_trace = _read(trace_path)
        tampered_trace["records"][0]["distance_to_waypoint_m"] = 99.0
        _write(trace_path, tampered_trace)
        tamper_output, tamper_audit = positive_dir / "tamper_result.json", positive_dir / "tamper_audit.json"
        tampered = _run_finalizer(manifest_path, checkpoint_path, tamper_output, tamper_audit)
        diagnostics["tampered_stdout"] = tampered.stdout[-1000:]
        checks["trace_hash_tamper_fails_closed"] = tampered.returncode != 0 and not tamper_output.exists()

        missing_dir = root / "missing_segment"
        missing_dir.mkdir()
        missing_checkpoint, _ = _build_fixture(missing_dir, manifest_path, str(args.job_id), omit_last_segment=True)
        missing_output, missing_audit = missing_dir / "result.json", missing_dir / "audit.json"
        missing = _run_finalizer(manifest_path, missing_checkpoint, missing_output, missing_audit)
        diagnostics["missing_segment_stdout"] = missing.stdout[-1000:]
        missing_result = _read(missing_output) if missing_output.is_file() else {}
        checks["missing_segment_fails_closed"] = missing.returncode != 0 and not missing_output.exists()

        unreached_dir = root / "unreached_route"
        unreached_dir.mkdir()
        unreached_checkpoint, _ = _build_fixture(unreached_dir, manifest_path, str(args.job_id), unreached_last_segment=True)
        unreached_output, unreached_audit = unreached_dir / "result.json", unreached_dir / "audit.json"
        unreached = _run_finalizer(manifest_path, unreached_checkpoint, unreached_output, unreached_audit)
        diagnostics["unreached_stdout"] = unreached.stdout[-1000:]
        unreached_result = _read(unreached_output) if unreached_output.is_file() else {}
        checks["unreached_route_cannot_pass"] = (
            unreached.returncode == 0
            and str(unreached_result.get("gate_status")) == "fail_phase1_physical_execution_guard"
            and unreached_result.get("physical_execution_guard_passed") is False
        )

        truncated_dir = root / "terminal_unreached_before_last"
        truncated_dir.mkdir()
        truncated_checkpoint, _ = _build_fixture(
            truncated_dir,
            manifest_path,
            str(args.job_id),
            stop_before_last_after_unreached=True,
        )
        truncated_output, truncated_audit = truncated_dir / "result.json", truncated_dir / "audit.json"
        truncated = _run_finalizer(manifest_path, truncated_checkpoint, truncated_output, truncated_audit)
        diagnostics["terminal_unreached_stdout"] = truncated.stdout[-1000:]
        truncated_result = _read(truncated_output) if truncated_output.is_file() else {}
        checks["terminal_unreached_route_is_valid_negative_evidence"] = (
            truncated.returncode == 0
            and str(truncated_result.get("gate_status")) == "fail_phase1_physical_execution_guard"
            and truncated_result.get("physical_execution_guard_passed") is False
        )

        overwrite_rejected = False
        try:
            finalizer._write_immutable(checkpoint_path, {"invalid": True})
        except FileExistsError:
            overwrite_rejected = True
        checks["immutable_checkpoint_overwrite_rejected"] = overwrite_rejected

    report = {
        "schema": "md_qd_swarm_t32_rivermark_physical_checkpoint_finalizer_smoke_v2",
        "job_manifest": _binding(manifest_path),
        "job_id": str(args.job_id),
        "checks": checks,
        "diagnostics": diagnostics,
        "gate_status": "pass_physical_checkpoint_finalizer_smoke" if checks and all(checks.values()) else "fail_physical_checkpoint_finalizer_smoke",
        "claim_boundary": "CPU-only synthetic finalizer contract smoke. It executes no Isaac physics and establishes no scene or method result.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    _write(output, report)
    print(json.dumps({"gate_status": report["gate_status"], "checks": checks, "output": str(output)}, sort_keys=True))
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
