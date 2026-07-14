"""Finalize a completed Phase-1 physical route from an immutable checkpoint.

The Isaac worker writes the checkpoint after completing physics and before its
native shutdown. This CPU-only tool refuses to infer missing execution state:
it recomputes route completion and safety from the per-step trace before it
may create an execution result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PHYSICAL_RUNNER = ROOT / "scripts" / "run_t32_rivermark_layout_live_flight_guard.py"
FINAL_SCHEMA = "md_qd_swarm_t32_rivermark_physical_execution_finalization_audit_v1"
CHECKPOINT_SCHEMA = "md_qd_swarm_t32_rivermark_physical_completion_checkpoint_v1"
RESULT_SCHEMA = "md_qd_swarm_t32_rivermark_layout_live_flight_execution_result_v1"
TRACE_SCHEMA = "md_qd_swarm_t32_rivermark_layout_live_flight_trace_v1"
CONTACT_LIMIT_N = 0.20
CLEARANCE_LIMIT_M = 0.75


class FinalizationError(ValueError):
    """Raised when an execution checkpoint cannot be finalized safely."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "sha256": _sha256(path), "size_bytes": int(path.stat().st_size)}


def _reject_non_finite(value: str) -> None:
    raise FinalizationError(f"non-finite JSON value is forbidden: {value}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise FinalizationError(f"duplicate JSON key is forbidden: {key}")
        result[key] = value
    return result


def _read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            value = json.load(handle, parse_constant=_reject_non_finite, object_pairs_hook=_reject_duplicate_keys)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FinalizationError(f"cannot read strict JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise FinalizationError(f"expected JSON object: {path}")
    return value


def _write_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def _write_immutable(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    descriptor = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _same_number(left: Any, right: Any, *, tolerance: float = 1.0e-6) -> bool:
    try:
        return math.isfinite(float(left)) and math.isfinite(float(right)) and abs(float(left) - float(right)) <= tolerance
    except (TypeError, ValueError):
        return False


def _binding_path(binding: Any, *, label: str, errors: list[str]) -> Path | None:
    if not isinstance(binding, dict):
        errors.append(f"{label} binding is absent")
        return None
    raw_path, recorded_hash = binding.get("path"), binding.get("sha256")
    if not isinstance(raw_path, str) or not isinstance(recorded_hash, str):
        errors.append(f"{label} binding path/hash is absent")
        return None
    path = Path(raw_path).resolve()
    if not path.is_file():
        errors.append(f"{label} file is missing: {path}")
        return None
    if _sha256(path) != recorded_hash:
        errors.append(f"{label} hash is stale: {path}")
        return None
    return path


def _load_manifest(path: Path) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    try:
        import sys

        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        raw = _read_json(path)
        if str(dict(raw.get("physical_execution") or {}).get("controller")) == "deterministic_velocity_limited_position_pd_v2_not_learned":
            from scripts.amend_t32_phase0_physical_arrival_gate_manifest import validate
        else:
            from scripts.build_t32_rivermark_layout_live_target_guard_manifest import validate

        return validate(path), errors
    except Exception as exc:
        errors.append(f"JobManifest validation failed: {exc!r}")
        return {}, errors


def _validate_trace(
    trace: dict[str, Any],
    checkpoint: dict[str, Any],
    template: dict[str, Any],
    errors: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[bool]]:
    route = list(dict(checkpoint.get("representative_route") or {}).get("waypoints_m") or [])
    segments = list(checkpoint.get("segments") or [])
    records = list(trace.get("records") or [])
    run_config = dict(template.get("run_config") or {})
    stable_required = int(run_config.get("waypoint_stable_steps", 0))
    tolerance = float(run_config.get("waypoint_tolerance_m", -1.0))
    maximum_speed = float(run_config.get("waypoint_max_speed_m_s", -1.0))
    if str(trace.get("schema")) != TRACE_SCHEMA:
        errors.append("trace has wrong schema")
    for key in ("job_id", "layout_id", "geometry_owner", "base_seed"):
        if trace.get(key) != checkpoint.get(key):
            errors.append(f"trace {key} does not match checkpoint")
    if list(trace.get("route_waypoints_m") or []) != route:
        errors.append("trace route does not match checkpoint route")
    if int(trace.get("trace_stride", -1)) != 1:
        errors.append("finalizer requires an every-step trace")
    if int(trace.get("steps_recorded", -1)) != len(records) or int(trace.get("steps_simulated", -1)) != len(records):
        errors.append("trace step counts are incomplete")
    total_segment_count = max(0, len(route) - 1)
    if len(route) < 2 or stable_required < 1 or tolerance <= 0 or maximum_speed <= 0:
        errors.append("checkpoint route/segment/run configuration is invalid")

    grouped: list[list[dict[str, Any]]] = [[] for _ in range(total_segment_count)]
    max_contact = 0.0
    min_clearance = math.inf
    nonfinite = False
    last_segment_index = -1
    for index, raw in enumerate(records):
        if not isinstance(raw, dict):
            errors.append(f"trace record {index} is not an object")
            continue
        required = ("physics_step", "segment_index", "segment_step", "root_pos_w", "root_lin_vel_w", "distance_to_waypoint_m", "min_proxy_clearance_m", "aggregate_contact_force_n", "route_waypoint_xyz_m")
        if any(key not in raw for key in required):
            errors.append(f"trace record {index} is missing required fields")
            continue
        segment_index = raw.get("segment_index")
        if int(raw.get("physics_step", -1)) != index or not isinstance(segment_index, int) or not 0 <= segment_index < len(grouped):
            errors.append(f"trace record {index} has invalid step/segment identity")
            continue
        if segment_index < last_segment_index or segment_index > last_segment_index + 1:
            errors.append(f"trace record {index} has noncontiguous segment execution order")
        last_segment_index = max(last_segment_index, segment_index)
        if int(raw.get("segment_step", -1)) != len(grouped[segment_index]):
            errors.append(f"trace record {index} has noncontiguous segment step")
        grouped[segment_index].append(raw)
        values = list(raw.get("root_pos_w") or []) + list(raw.get("root_lin_vel_w") or []) + [raw.get("distance_to_waypoint_m"), raw.get("min_proxy_clearance_m"), raw.get("aggregate_contact_force_n")]
        if len(list(raw.get("root_pos_w") or [])) != 3 or len(list(raw.get("root_lin_vel_w") or [])) != 3 or not all(_same_number(value, value) for value in values):
            nonfinite = True
            errors.append(f"trace record {index} has non-finite state or telemetry")
            continue
        max_contact = max(max_contact, float(raw["aggregate_contact_force_n"]))
        min_clearance = min(min_clearance, float(raw["min_proxy_clearance_m"]))

    attempted_segment_count = last_segment_index + 1
    if not records or attempted_segment_count < 1:
        errors.append("trace contains no attempted route segment")
    if len(segments) != attempted_segment_count:
        errors.append("checkpoint must report exactly the contiguous attempted route segments")

    reached: list[bool] = []
    max_steps_per_segment = int(run_config.get("max_steps_per_segment", 0))
    for segment_index in range(attempted_segment_count):
        expected_waypoint = route[segment_index + 1]
        entries = grouped[segment_index]
        report = dict(segments[segment_index]) if segment_index < len(segments) and isinstance(segments[segment_index], dict) else {}
        if int(report.get("segment_index", -1)) != segment_index or list(report.get("waypoint_xyz_m") or []) != expected_waypoint:
            errors.append(f"segment report {segment_index} has wrong identity/waypoint")
        if int(report.get("physics_steps", -1)) != len(entries):
            errors.append(f"segment report {segment_index} step count disagrees with trace")
        if not entries or max_steps_per_segment < 1 or len(entries) > max_steps_per_segment:
            errors.append(f"trace segment {segment_index} has invalid execution length")
        if any(list(entry.get("route_waypoint_xyz_m") or []) != expected_waypoint for entry in entries):
            errors.append(f"trace segment {segment_index} waypoint disagrees with route")
        stable = len(entries) >= stable_required and all(
            float(entry["distance_to_waypoint_m"]) <= tolerance
            and math.sqrt(sum(float(value) ** 2 for value in list(entry["root_lin_vel_w"]))) <= maximum_speed
            for entry in entries[-stable_required:]
        )
        reached.append(bool(stable))
        if bool(report.get("reached")) != bool(stable):
            errors.append(f"segment report {segment_index} reached flag is not reproducible from trace")
    if any(not value for value in reached[:-1]):
        errors.append("trace executes a later segment after an unreached segment")
    if attempted_segment_count < total_segment_count and (not reached or reached[-1]):
        errors.append("an incomplete route must end with exactly one terminal unreached segment")
    return {"max_contact_n": max_contact, "min_clearance_m": min_clearance, "nonfinite": nonfinite, "record_count": len(records)}, segments, reached


def _checkpoint_run_config(manifest: dict[str, Any], checkpoint: dict[str, Any], errors: list[str]) -> dict[str, Any]:
    """Verify the minimal worker configuration against the frozen contract."""

    run_config = dict(checkpoint.get("run_config") or {})
    physical = dict(manifest.get("physical_execution") or {})
    expected = {
        "dt_s": float(physical.get("physics_dt_s", -1.0)),
        "max_steps_per_segment": int(physical.get("max_steps_per_segment", -1)),
        "waypoint_tolerance_m": float(physical.get("waypoint_tolerance_m", -1.0)),
        "waypoint_stable_steps": int(physical.get("waypoint_stable_steps", -1)),
        "waypoint_max_speed_m_s": float(physical.get("waypoint_max_speed_m_s", -1.0)),
        "horizontal_max_speed_m_s": float(physical.get("horizontal_max_speed_m_s", -1.0)),
        "horizontal_position_to_velocity_gain": float(physical.get("horizontal_position_to_velocity_gain", -1.0)),
        "horizontal_velocity_gain": float(physical.get("horizontal_velocity_gain", -1.0)),
        "max_tilt_rad": float(physical.get("max_tilt_rad", -1.0)),
        "trace_stride": 1,
    }
    for key, value in expected.items():
        observed = run_config.get(key)
        if isinstance(value, float):
            matches = _same_number(observed, value)
        else:
            try:
                matches = int(observed) == value
            except (TypeError, ValueError):
                matches = False
        if not matches:
            errors.append(f"checkpoint run_config {key} differs from the frozen physical contract")
    if not isinstance(run_config.get("device"), str) or not str(run_config["device"]):
        errors.append("checkpoint run_config device is absent")
    return run_config


def _manifest_binding(binding: Any, *, label: str, errors: list[str]) -> dict[str, Any]:
    """Return a current bound file only after manifest hash verification."""

    path = _binding_path(binding, label=label, errors=errors)
    return _binding(path) if path is not None else {}


def _build_execution_template(
    manifest: dict[str, Any], job: dict[str, Any], checkpoint: dict[str, Any], errors: list[str],
) -> dict[str, Any]:
    """Rebuild nonessential presentation fields in the CPU finalizer only."""

    target_meta = dict(job.get("target") or {})
    scene = _manifest_binding(job.get("scene_usda"), label="manifest final scene", errors=errors)
    bounds = _manifest_binding(job.get("final_stage_audit"), label="manifest final-stage bounds audit", errors=errors)
    audit_binding = _manifest_binding(target_meta.get("audit_manifest"), label="manifest audit manifest", errors=errors)
    hidden = _manifest_binding(target_meta.get("hidden_manifest_evaluator_only"), label="manifest hidden evaluator manifest", errors=errors)
    run_config = _checkpoint_run_config(manifest, checkpoint, errors)
    route = dict(checkpoint.get("representative_route") or {})
    audit_path = Path(str(audit_binding.get("path") or ""))
    if audit_path.is_file():
        try:
            audit = _read_json(audit_path)
            targets = [dict(row) for row in list(audit.get("targets") or [])]
            expected_index = int(hashlib.sha256(str(checkpoint.get("job_id")).encode("utf-8")).hexdigest()[:8], 16) % len(targets) if targets else -1
            target_index = int(route.get("target_index", -1))
            if len(targets) != 32 or target_index != expected_index or not 0 <= target_index < len(targets):
                errors.append("checkpoint representative target index is not the frozen deterministic choice")
            else:
                target = targets[target_index]
                expected_route = list(target.get("canonical_route_waypoints_m") or [])
                if (
                    str(route.get("target_id") or "") != str(target.get("candidate_id") or "")
                    or list(route.get("waypoints_m") or []) != expected_route
                    or target.get("canonical_aabb_route_clear") is not True
                    or target.get("approach_to_target_los_clear") is not True
                ):
                    errors.append("checkpoint representative route is not the frozen legal audit route")
        except FinalizationError as exc:
            errors.append(str(exc))
    elif audit_binding:
        errors.append("manifest audit manifest is unavailable for route verification")
    physical = dict(manifest.get("physical_execution") or {})
    checks = dict(checkpoint.get("checks") or {})
    passed = bool(checkpoint.get("physical_execution_guard_passed"))
    presentation = dict(checkpoint.get("presentation_fleet_handling") or {})
    if not presentation or list(presentation.get("layout_collision_proxy_paths_modified") or []):
        errors.append("checkpoint presentation-fleet handling is absent or modified collision proxies")
    return {
        "schema": RESULT_SCHEMA,
        "created_utc": _utc_now(),
        "gate_status": "pass_phase1_physical_execution_guard_video_pending" if passed else "fail_phase1_physical_execution_guard",
        "job_manifest": dict(checkpoint.get("job_manifest") or {}),
        "job_id": str(checkpoint.get("job_id") or ""),
        "layout_id": str(checkpoint.get("layout_id") or ""),
        "layout_split_role": str(checkpoint.get("layout_split_role") or ""),
        "geometry_owner": str(checkpoint.get("geometry_owner") or ""),
        "base_seed": int(checkpoint.get("base_seed", -1)),
        "static_contract_sha256": str(checkpoint.get("static_contract_sha256") or ""),
        "final_scene_usda": scene,
        "static_guard_result": dict(checkpoint.get("static_guard_result") or {}),
        "final_stage_bounds_audit": bounds,
        "audit_manifest": audit_binding,
        "hidden_manifest_evaluator_only": hidden,
        "representative_route": route,
        "physical_executor": {
            "controller": str(physical.get("controller") or ""),
            "agent_clearance_radius_m": CLEARANCE_LIMIT_M,
            "hard_contact_threshold_n": CONTACT_LIMIT_N,
            "contact_sensor": "aggregate_all_cf2x_bodies_no_filter",
            "contact_counterpart_identity": "aggregate_only; final-stage collision-proxy clearance is recorded every physics step",
            "presentation_fleet_handling": presentation,
        },
        "run_config": {**run_config, "video": dict(physical.get("video") or {})},
        "segments": list(checkpoint.get("segments") or []),
        "observed": dict(checkpoint.get("observed") or {}),
        "safety": dict(checkpoint.get("safety") or {}),
        "trace": dict(checkpoint.get("trace") or {}),
        "checks": checks,
        "physical_execution_guard_passed": passed,
        "physical_contact_trajectory_video_guard_passed": False,
        "replay_contract": dict(physical.get("video") or {}),
        "diagnostic_only_scene_feasibility": True,
        "training_or_oracle_permission": False,
        "claim_boundary": "One physical representative-route scene guard only. It validates neither a learned policy nor all 32 live routes. A separately bound fresh-process trace replay is still required before the physical/video gate can pass; neither artifact grants C3/C4/C5/formal-QD permission.",
    }


def _validate_checkpoint(manifest_path: Path, checkpoint_path: Path) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    errors: list[str] = []
    manifest, manifest_errors = _load_manifest(manifest_path)
    errors.extend(manifest_errors)
    try:
        checkpoint = _read_json(checkpoint_path)
    except FinalizationError as exc:
        return {}, {}, [str(exc)]
    if str(checkpoint.get("schema")) != CHECKPOINT_SCHEMA or str(checkpoint.get("checkpoint_state")) != "complete_route_execution_before_isaac_shutdown":
        errors.append("checkpoint schema or completion state is invalid")
    if not manifest:
        return checkpoint, {}, errors
    jobs = [dict(row) for row in list(manifest.get("jobs") or []) if str(row.get("job_id")) == str(checkpoint.get("job_id"))]
    if len(jobs) != 1:
        errors.append("checkpoint job is absent or ambiguous in JobManifest")
        return checkpoint, {}, errors
    job = jobs[0]
    manifest_binding = _binding_path(checkpoint.get("job_manifest"), label="checkpoint JobManifest", errors=errors)
    if manifest_binding != manifest_path.resolve():
        errors.append("checkpoint binds a different JobManifest")
    runner_path = _binding_path(checkpoint.get("runner"), label="physical runner", errors=errors)
    if runner_path != PHYSICAL_RUNNER.resolve():
        errors.append("checkpoint binds a different physical runner")
    if str(checkpoint.get("static_contract_sha256") or "") != str(manifest.get("static_contract_sha256") or ""):
        errors.append("checkpoint static contract differs from JobManifest")
    for key in ("layout_id", "layout_split_role", "geometry_owner"):
        if str(checkpoint.get(key) or "") != str(job.get(key) or ""):
            errors.append(f"checkpoint {key} differs from JobManifest")
    if int(checkpoint.get("base_seed", -1)) != int(dict(job.get("target") or {}).get("base_seed", -2)):
        errors.append("checkpoint base seed differs from JobManifest")
    template = _build_execution_template(manifest, job, checkpoint, errors)
    if str(template.get("schema")) != RESULT_SCHEMA or str(template.get("job_id")) != str(job.get("job_id")):
        errors.append("CPU-built execution template is invalid")
        return checkpoint, template, errors
    static_path = _binding_path(checkpoint.get("static_guard_result"), label="static guard", errors=errors)
    trace_path = _binding_path(checkpoint.get("trace"), label="trace", errors=errors)
    if static_path is not None:
        try:
            static = _read_json(static_path)
            if str(static.get("gate_status")) != "pass_final_stage_target_geometry_render_guard_contact_pending" or str(static.get("job_id")) != str(job.get("job_id")) or str(static.get("static_contract_sha256") or "") != str(manifest.get("static_contract_sha256") or ""):
                errors.append("static guard is not current and passing for this checkpoint")
        except FinalizationError as exc:
            errors.append(str(exc))
    trace: dict[str, Any] = {}
    if trace_path is not None:
        try:
            trace = _read_json(trace_path)
        except FinalizationError as exc:
            errors.append(str(exc))
    if trace:
        derived, segments, reached = _validate_trace(trace, checkpoint, template, errors)
        expected_checks = {
            "frozen_static_guard_bound": True,
            "static_contract_bound": True,
            "all_segments_reached": bool(len(reached) == len(list(dict(checkpoint.get("representative_route") or {}).get("waypoints_m") or [])) - 1 and reached and all(reached)),
            "per_step_trace_complete": derived["record_count"] == int(trace.get("steps_simulated", -1)),
            "all_positions_finite": not derived["nonfinite"],
            "no_live_safety_termination": derived["max_contact_n"] <= CONTACT_LIMIT_N and derived["min_clearance_m"] + 1.0e-9 >= CLEARANCE_LIMIT_M and not derived["nonfinite"],
            "physical_proxy_clearance_at_least_0_75_m": derived["min_clearance_m"] + 1.0e-9 >= CLEARANCE_LIMIT_M,
            "aggregate_contact_never_exceeds_0_20_n": derived["max_contact_n"] <= CONTACT_LIMIT_N,
        }
        checkpoint_checks = dict(checkpoint.get("checks") or {})
        template_checks = dict(template.get("checks") or {})
        for key, expected in expected_checks.items():
            if checkpoint_checks.get(key) is not expected or template_checks.get(key) is not expected:
                errors.append(f"checkpoint/template check {key} is not reproducible from trace")
        if bool(checkpoint.get("all_segments_reached")) != expected_checks["all_segments_reached"]:
            errors.append("checkpoint all_segments_reached is not reproducible from trace")
        safety = dict(checkpoint.get("safety") or {})
        if (
            bool(safety.get("safety_terminated")) != (not expected_checks["no_live_safety_termination"])
            or bool(safety.get("all_positions_finite")) != expected_checks["all_positions_finite"]
        ):
            errors.append("checkpoint safety state is inconsistent with trace")
        observed = dict(checkpoint.get("observed") or {})
        template_observed = dict(template.get("observed") or {})
        for observed_block in (observed, template_observed):
            if int(observed_block.get("physics_steps", -1)) != derived["record_count"] or not _same_number(observed_block.get("min_proxy_clearance_m"), derived["min_clearance_m"]) or not _same_number(observed_block.get("max_aggregate_contact_force_n"), derived["max_contact_n"]) or bool(observed_block.get("nonfinite_state")) != bool(derived["nonfinite"]):
                errors.append("checkpoint/template observed telemetry is not reproducible from trace")
            if bool(observed_block.get("safety_terminated")) != (not expected_checks["no_live_safety_termination"]):
                errors.append("checkpoint/template safety state is inconsistent with trace")
        derived_pass = all(expected_checks.values())
        if bool(checkpoint.get("physical_execution_guard_passed")) != derived_pass or bool(template.get("physical_execution_guard_passed")) != derived_pass:
            errors.append("checkpoint/template pass state is inconsistent with trace")
        expected_gate = "pass_phase1_physical_execution_guard_video_pending" if derived_pass else "fail_phase1_physical_execution_guard"
        if str(template.get("gate_status")) != expected_gate:
            errors.append("checkpoint template gate is inconsistent with trace")
    return checkpoint, template, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()
    manifest_path, checkpoint_path = args.job_manifest.resolve(), args.checkpoint.resolve()
    default_output = checkpoint_path.parent / "physical_live_flight_execution_result.json"
    output = args.output.resolve() if args.output else default_output
    audit_output = args.audit_output.resolve() if args.audit_output else checkpoint_path.parent / "physical_execution_finalization_audit.json"
    checkpoint, template, errors = _validate_checkpoint(manifest_path, checkpoint_path)
    result: dict[str, Any] | None = None
    if not errors:
        result = dict(template)
        result.update({
            "created_utc": _utc_now(),
            "completion_checkpoint": _binding(checkpoint_path),
            "finalizer": _binding(Path(__file__).resolve()),
            "finalized_cpu_only": True,
        })
        if output.exists():
            try:
                existing = _read_json(output)
                existing_checkpoint = dict(existing.get("completion_checkpoint") or {})
                if str(existing_checkpoint.get("sha256") or "") != _sha256(checkpoint_path):
                    errors.append("existing execution result belongs to a different checkpoint")
            except FinalizationError as exc:
                errors.append(f"existing execution result is unreadable: {exc}")
        else:
            try:
                _write_immutable(output, result)
            except OSError as exc:
                errors.append(f"cannot create immutable execution result: {exc}")
    audit = {
        "schema": FINAL_SCHEMA,
        "created_utc": _utc_now(),
        "job_manifest": _binding(manifest_path) if manifest_path.is_file() else {"path": str(manifest_path)},
        "checkpoint": _binding(checkpoint_path) if checkpoint_path.is_file() else {"path": str(checkpoint_path)},
        "finalizer": _binding(Path(__file__).resolve()),
        "output": str(output),
        "error_count": len(errors),
        "errors": errors,
        "gate_status": "pass_physical_execution_checkpoint_finalization" if not errors else "fail_physical_execution_checkpoint_finalization",
        "claim_boundary": "CPU finalization validates an immutable physical checkpoint; it creates neither new physics, video, learned-policy, nor QD/RL evidence.",
    }
    _write_atomic(audit_output, audit)
    print(json.dumps({"gate_status": audit["gate_status"], "output": str(output), "audit_output": str(audit_output), "error_count": len(errors)}, indent=2))
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
