"""Run one evaluator-only U10 TiledCamera semantic-installation calibration.

This is not a C3 action, label, target sampler, or performance comparison.  It
places three hidden non-colliding markers around the first public vehicle start
solely to exercise the real camera's forward/rear/edge geometry and rendered
semantic/depth path before a sparse-3D target manifest is generated.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for directory in (ROOT, SCRIPTS):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import build_t32_city_lite_runtime_admission as admission  # noqa: E402
import derive_t32_rivermark_city_lite as city_lite  # noqa: E402
from method.t32_qd_rl.camera_semantic_discovery import (  # noqa: E402
    CameraIntrinsics,
    CameraPose,
    camera_forward_yaw_deg,
    project_hidden_target,
)


SCHEMA = "md_qd_swarm_t32_camera_semantic_u10_calibration_v1"
POLICY_UPDATES = 10


class CalibrationError(ValueError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise CalibrationError(f"missing source-bound calibration input: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CalibrationError(f"cannot read {label}: {path}") from exc
    if not isinstance(payload, dict):
        raise CalibrationError(f"{label} must be a JSON object")
    return payload


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise CalibrationError(f"refusing to overwrite calibration artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _contains_forbidden_camera_coordinate_key(payload: Any) -> bool:
    if isinstance(payload, dict):
        for key, value in payload.items():
            lowered = str(key).lower()
            if any(token in lowered for token in (
                "target_estimate_xyz", "broadcast_target_estimate_xyz", "target_coordinate_broadcast",
            )) and value not in (False, None, []):
                return True
            if _contains_forbidden_camera_coordinate_key(value):
                return True
    elif isinstance(payload, list):
        return any(_contains_forbidden_camera_coordinate_key(value) for value in payload)
    return False


def _wrap_degrees(value: float) -> float:
    return ((float(value) + 180.0) % 360.0) - 180.0


def _initial_camera_calibration_audit(
    *,
    initial_snapshot: dict[str, Any],
    intrinsics: CameraIntrinsics,
    targets: dict[str, Any],
    expected_reset_body_yaw_deg: float,
) -> dict[str, Any]:
    """Audit the pre-route camera pose used by the U10 calibration fixture.

    The calibration markers are deliberately placed relative to the public
    start pose.  That is valid only because the runner resets every vehicle to
    a registered identity quaternion *before* route scheduling.  Reading the
    pose after the first route-control update would silently turn a yaw-control
    failure into a false camera-mount failure, so the runner records this
    snapshot immediately after reset and this helper validates that premise.
    """

    try:
        root = CameraPose.from_values(
            xyz_w=initial_snapshot["root_xyz"],
            quat_w_world=initial_snapshot["root_quat_w"],
        )
        camera = CameraPose.from_values(
            xyz_w=initial_snapshot["semantic_camera_pose_w"],
            quat_w_world=initial_snapshot["semantic_camera_quat_w_world"],
        )
    except (KeyError, TypeError, ValueError) as exc:
        return {"valid": False, "reason": f"missing_initial_camera_or_root_pose:{exc!r}"}
    projections: dict[str, Any] = {}
    try:
        for role, xyz in targets.items():
            projections[str(role)] = project_hidden_target(
                camera=camera,
                intrinsics=intrinsics,
                target_xyz_w=xyz,
                max_depth_m=8.0,
            ).to_audit()
    except (TypeError, ValueError) as exc:
        return {"valid": False, "reason": f"invalid_calibration_target_geometry:{exc!r}"}
    body_yaw = camera_forward_yaw_deg(root)
    camera_yaw = camera_forward_yaw_deg(camera)
    return {
        "valid": True,
        "root_body_yaw_deg": float(body_yaw),
        "camera_optical_yaw_deg": float(camera_yaw),
        "camera_minus_body_yaw_deg": float(_wrap_degrees(camera_yaw - body_yaw)),
        "expected_reset_body_yaw_deg": float(expected_reset_body_yaw_deg),
        "reset_body_yaw_error_deg": float(_wrap_degrees(body_yaw - expected_reset_body_yaw_deg)),
        "projections": projections,
    }


def _camera_mount_calibration(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Derive public camera extrinsics from actual root/camera telemetry.

    The calculation contains only robot and camera poses.  It is deliberately
    independent of the three evaluator-only calibration marker coordinates.
    """

    offsets: list[tuple[float, float, float]] = []
    yaw_offsets: list[float] = []
    camera_yaws: list[float] = []
    for row in records:
        try:
            root_xyz = [float(value) for value in list(row["root_xyz"])[:3]]
            root_quat = [float(value) for value in list(row["root_quat_w"])[:4]]
            camera_xyz = [float(value) for value in list(row["semantic_camera_pose_w"])[:3]]
            camera_quat = [float(value) for value in list(row["semantic_camera_quat_w_world"])[:4]]
            body_yaw = camera_forward_yaw_deg(
                CameraPose.from_values(xyz_w=root_xyz, quat_w_world=root_quat)
            )
            camera_yaw = camera_forward_yaw_deg(
                CameraPose.from_values(xyz_w=camera_xyz, quat_w_world=camera_quat)
            )
        except (KeyError, TypeError, ValueError):
            continue
        yaw_rad = math.radians(float(body_yaw))
        dx, dy, dz = camera_xyz[0] - root_xyz[0], camera_xyz[1] - root_xyz[1], camera_xyz[2] - root_xyz[2]
        offsets.append(
            (
                math.cos(yaw_rad) * dx + math.sin(yaw_rad) * dy,
                -math.sin(yaw_rad) * dx + math.cos(yaw_rad) * dy,
                dz,
            )
        )
        yaw_offsets.append(_wrap_degrees(float(camera_yaw) - float(body_yaw)))
        camera_yaws.append(float(camera_yaw))
    if not offsets or not yaw_offsets:
        return {
            "valid": False,
            "reason": "missing_actual_root_or_camera_pose",
            "sample_count": 0,
        }
    offset_mean = [sum(row[axis] for row in offsets) / len(offsets) for axis in range(3)]
    offset_spread = max(
        math.sqrt(sum((row[axis] - offset_mean[axis]) ** 2 for axis in range(3)))
        for row in offsets
    )
    yaw_mean = sum(yaw_offsets) / len(yaw_offsets)
    yaw_residual = max(abs(_wrap_degrees(value - yaw_mean)) for value in yaw_offsets)
    yaw_span = max(camera_yaws) - min(camera_yaws)
    return {
        "valid": True,
        "sample_count": len(offsets),
        "camera_mount_offset_body_m": [round(float(value), 6) for value in offset_mean],
        "camera_mount_offset_max_residual_m": float(offset_spread),
        "camera_optical_yaw_offset_deg": round(float(_wrap_degrees(yaw_mean)), 6),
        "camera_optical_yaw_offset_max_residual_deg": float(yaw_residual),
        "camera_optical_yaw_span_deg": float(yaw_span),
    }


def _plan(*, output_root: Path, scene_contract: Path, isaac_python: Path, seed: int) -> dict[str, Any]:
    output_root, scene_contract, isaac_python = output_root.resolve(), scene_contract.resolve(), isaac_python.resolve()
    if output_root.exists() or not output_root.is_relative_to(ROOT):
        raise CalibrationError("calibration output root must be fresh and project-local")
    if not isaac_python.is_file() or int(seed) < 1:
        raise CalibrationError("Isaac Python or calibration seed is invalid")
    scene = city_lite.validate_contract(scene_contract)
    if scene.get("gate_status") != "pass_city_lite_static_construction":
        raise CalibrationError("City-Lite scene contract is not admitted")
    geometry = admission._mission_geometry(scene)
    final_usd = Path(str(dict(dict(scene.get("outputs") or {}).get("final_combined_usd") or {}).get("path") or "")).resolve()
    if not final_usd.is_file() or len(list(geometry.get("drone_starts") or [])) != 8:
        raise CalibrationError("City-Lite geometry is incomplete")
    start = [float(value) for value in list(geometry["drone_starts"])[0][:3]]
    # The visible class evidence is checked against real pose/intrinsics after
    # rendering.  These coordinates never enter the public manifest or route
    # planner.  They are intentionally a calibration fixture, not a target
    # distribution or C3 stress instance.
    hidden_targets = [
        {"target_id": "calibration_front", "xyz_m": [start[0] + 5.0, start[1], start[2] + 0.04]},
        {"target_id": "calibration_rear", "xyz_m": [start[0] - 3.5, start[1], start[2] + 0.04]},
        {"target_id": "calibration_edge", "xyz_m": [start[0] + 4.0, start[1] + 5.0, start[2] + 0.04]},
    ]
    public_path = output_root / "public_manifest.json"
    hidden_path = output_root / "evaluator_hidden_manifest.json"
    run_dir = output_root / "run"
    public = {
        "schema": "md_qd_swarm_t32_rivermark_layout_public_mission_manifest_v1",
        "layout_id": city_lite.SCENE_ID,
        "geometry_owner": "CAMERA_SEMANTIC_U10_EVALUATOR_CALIBRATION",
        "base_seed": int(seed),
        "scene_contract_hash_sha256": _sha(scene_contract),
        "layout_hash": _sha(final_usd),
        "usd_path": str(final_usd),
        "agent_count": 8,
        "drone_starts": geometry["drone_starts"],
        "formal_scoring_volume_m": geometry["formal_scoring_volume_m"],
        "flight_envelope_m": geometry["flight_envelope_m"],
        "flight_command_envelope_m": geometry["flight_command_envelope_m"],
        "target_count": len(hidden_targets),
        "target_ids": [str(target["target_id"]) for target in hidden_targets],
        "policy_may_load_this_file": True,
        "target_coordinates_available_to_policy": False,
        "hidden_outcome_available_to_policy": False,
        "camera_semantic_calibration_only": True,
        "camera_calibration_geometry": {
            "marker_frame": "registered_public_start_pose_identity_world_axes",
            "expected_reset_body_yaw_deg": 0.0,
            "requires_post_reset_pre_route_camera_snapshot": True,
            "target_coordinates_available_to_policy": False,
        },
    }
    hidden = {
        "schema": "md_qd_swarm_t32_rivermark_layout_hidden_target_manifest_v1",
        "audit_only": True,
        "base_seed": int(seed),
        "geometry_owner": "CAMERA_SEMANTIC_U10_EVALUATOR_CALIBRATION",
        "layout_hash": _sha(final_usd),
        "layout_id": city_lite.SCENE_ID,
        "policy_loadable": False,
        "targets": hidden_targets,
    }
    _write_new(public_path, public)
    _write_new(hidden_path, hidden)
    runner = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
    semantic_marker_mount = ROOT / "scripts" / "s4_s5_city_rescue_sensor_mounts.py"
    semantic_discovery = ROOT / "method" / "t32_qd_rl" / "camera_semantic_discovery.py"
    command = [
        str(isaac_python), str(runner),
        "--city-lite-scene-contract", str(scene_contract),
        # The calibration uses the isolated City-Lite execution path only to
        # avoid loading retired full-City E8G/E8J artifacts.  Candidate-action
        # flags remain absent, so it cannot create a C3 candidate decision.
        "--city-lite-c3-candidate-mode",
        "--matrix-row-mode",
        "--live-method", "proposed_descriptor_conditioned_qd_rl",
        "--public-manifest", str(public_path),
        "--hidden-manifest", str(hidden_path),
        "--output-dir", str(run_dir),
        "--smoke-seed", str(int(seed)),
        "--device", "cuda:0",
        "--policy-updates", str(POLICY_UPDATES),
        "--steps-per-update", "80",
        "--settle-steps", "80",
        "--telemetry-stride-updates", "1",
        "--low-level-controller", "legacy_hover_pd",
        "--reset-public-start-pose-after-sim-reset",
        "--disable-static-presentation-drone-collisions",
        "--enable-proposed-neutral-public-sweep-base",
        "--enable-public-cell-route-planner",
        "--enable-camera-route-heading-control",
        "--coverage-curriculum-alpha", "1.0",
        "--actor-command-residual-gain-m", "0.0",
        "--enable-distance-aware-public-route-timeout",
        "--disable-early-stop-on-all-confirmed",
        "--enable-city-rescue-semantic-camera",
        "--sensor-strict",
        "--semantic-target-marker-radius-m", "0.50",
    ]
    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "command_only",
        "seed": int(seed),
        "policy_updates": POLICY_UPDATES,
        "scene_contract": _binding(scene_contract),
        "isaac_python": _binding(isaac_python),
        "runner": _binding(runner),
        "semantic_marker_mount": _binding(semantic_marker_mount),
        "semantic_discovery": _binding(semantic_discovery),
        "public_manifest": _binding(public_path),
        "hidden_manifest_evaluator_only": _binding(hidden_path),
        "target_roles": ["calibration_front", "calibration_rear", "calibration_edge"],
        "run_dir": str(run_dir),
        "command": command,
        "claim_boundary": "Evaluator-only U10 camera installation calibration. It creates no C3 action, label, paired outcome, collection, training, C4/C5, validation, sealed-final, or full-City claim.",
    }


def _summarize_execution(
    *,
    plan_path: Path,
    plan: dict[str, Any],
    log_path: Path,
    child_exit_zero: bool,
    mode: str,
) -> dict[str, Any]:
    """Evaluate immutable U10 artifacts without rerunning IsaacLab."""

    run_dir = Path(str(plan["run_dir"])).resolve()
    gate_path, telemetry_path = run_dir / "gate_decision.json", run_dir / "live_cf2x_city_policy_telemetry.json"
    gate = _read(gate_path, label="camera calibration gate") if gate_path.is_file() else {}
    telemetry = _read(telemetry_path, label="camera calibration telemetry") if telemetry_path.is_file() else {}
    contract = dict(gate.get("camera_semantic_discovery_contract") or {})
    records = list(telemetry.get("policy_records") or [])
    hidden = _read(Path(str(dict(plan["hidden_manifest_evaluator_only"])["path"])), label="calibration hidden manifest")
    targets = {str(row["target_id"]): row["xyz_m"] for row in list(hidden.get("targets") or [])}
    first_agent_row = next((row for row in records if int(row.get("agent_id", -1)) == 0 and int(row.get("policy_update_index", -1)) == 0), {})
    initial_snapshot = dict(gate.get("camera_semantic_initial_pose") or {})
    initial_audit: dict[str, Any] = {}
    try:
        matrices = list(contract.get("camera_intrinsic_matrices") or [])
        shape = list(contract.get("camera_image_shape_px") or [])
        intrinsics = CameraIntrinsics.from_matrix(width=int(shape[1]), height=int(shape[0]), matrix=matrices[0])
        geometry = dict(_read(Path(str(dict(plan["public_manifest"])["path"])), label="calibration public manifest").get("camera_calibration_geometry") or {})
        initial_audit = _initial_camera_calibration_audit(
            initial_snapshot=initial_snapshot,
            intrinsics=intrinsics,
            targets=targets,
            expected_reset_body_yaw_deg=float(geometry.get("expected_reset_body_yaw_deg", float("nan"))),
        )
    except (KeyError, TypeError, ValueError) as exc:
        initial_audit = {"valid": False, "reason": f"calibration_error:{exc!r}"}
    projections = dict(initial_audit.get("projections") or {})
    discovery_events = list(telemetry.get("discovery_events") or [])
    # Discovery events keep their top-level payload public-only.  The
    # evaluator's visibility-model tag therefore belongs to the nested sensor
    # evidence.  Inspect it there rather than falsely treating a real rendered
    # detection as absent because it did not duplicate evaluator metadata.
    camera_events = [
        event
        for event in discovery_events
        if (
            event.get("visibility_model") == "isaaclab_tiled_camera_semantic_depth_continuity_v2"
            or dict(event.get("sensor_evidence") or {}).get("visibility_model")
            == "isaaclab_tiled_camera_semantic_depth_continuity_v2"
        )
    ]
    mount_calibration = _camera_mount_calibration([dict(row) for row in records])
    checks = {
        "child_exit_zero": bool(child_exit_zero),
        "u10_completed": int(gate.get("policy_update_count", -1)) == POLICY_UPDATES,
        "semantic_camera_contract_v2": contract.get("schema") == "md_qd_swarm_t32_camera_semantic_discovery_v2",
        "semantic_camera_mounted": bool(dict(gate.get("gate_checks") or {}).get("semantic_camera_mounted_when_required")),
        "post_reset_pre_route_camera_snapshot_recorded": bool(initial_audit.get("valid")),
        "registered_start_body_yaw_matches_fixture": bool(initial_audit.get("valid")) and abs(float(initial_audit.get("reset_body_yaw_error_deg", float("inf")))) <= 5.0,
        "actual_camera_pose_and_intrinsics_recorded": bool(first_agent_row.get("semantic_camera_pose_w")) and bool(first_agent_row.get("semantic_camera_quat_w_world")) and len(list(contract.get("camera_intrinsic_matrices") or [])) == 8,
        "actual_root_pose_recorded_for_camera_extrinsics": bool(first_agent_row.get("root_quat_w")),
        "camera_mount_extrinsics_stable": bool(mount_calibration.get("valid")) and int(mount_calibration.get("sample_count", 0)) >= 8 and float(mount_calibration.get("camera_mount_offset_max_residual_m", float("inf"))) <= 0.15,
        "camera_optical_axis_tracks_body_yaw": bool(mount_calibration.get("valid")) and float(mount_calibration.get("camera_optical_yaw_offset_max_residual_deg", float("inf"))) <= 5.0,
        "camera_optical_axis_exercises_yaw_motion": bool(mount_calibration.get("valid")) and float(mount_calibration.get("camera_optical_yaw_span_deg", 0.0)) >= 5.0,
        "front_projects_inside_actual_image": bool(dict(projections.get("calibration_front") or {}).get("visible_frustum")),
        "rear_rejected_by_actual_camera": not bool(dict(projections.get("calibration_rear") or {}).get("visible_frustum")),
        "edge_rejected_by_actual_camera": not bool(dict(projections.get("calibration_edge") or {}).get("visible_frustum")),
        "rendered_semantic_depth_event_observed": any(int(dict(event.get("sensor_evidence") or {}).get("semantic_pixel_count", 0)) >= int(contract.get("minimum_semantic_pixels", 1)) and dict(event.get("sensor_evidence") or {}).get("measured_depth_m") is not None for event in camera_events),
        "no_target_coordinate_payload_in_public_results": not _contains_forbidden_camera_coordinate_key({"gate": gate, "telemetry": telemetry}),
        "no_collision_or_guard": int(gate.get("trajectory_segment_collision_count", -1)) == 0 and int(gate.get("trajectory_guard_intervention_count", -1)) == 0,
        "flight_envelope_respected": bool(dict(gate.get("gate_checks") or {}).get("city_lite_flight_envelope_respected")),
    }
    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": str(mode),
        "plan": _binding(plan_path),
        "runtime_log": _binding(log_path),
        "gate": _binding(gate_path) if gate_path.is_file() else None,
        "telemetry": _binding(telemetry_path) if telemetry_path.is_file() else None,
        "checks": checks,
        "camera_projection_audits": projections,
        "initial_camera_calibration_audit": initial_audit,
        "camera_mount_calibration": mount_calibration,
        "semantic_discovery_event_count": len(camera_events),
        "status_name": "pass_camera_semantic_u10_calibration" if all(checks.values()) else "fail_camera_semantic_u10_calibration",
        "claim_boundary": plan["claim_boundary"],
    }


def _execute(plan_path: Path) -> dict[str, Any]:
    plan = _read(plan_path, label="camera calibration plan")
    if plan.get("schema") != SCHEMA or plan.get("mode") != "command_only":
        raise CalibrationError("unsupported camera calibration plan")
    for key in (
        "scene_contract",
        "isaac_python",
        "runner",
        "semantic_marker_mount",
        "semantic_discovery",
        "public_manifest",
        "hidden_manifest_evaluator_only",
    ):
        binding = dict(plan.get(key) or {})
        if binding != _binding(Path(str(binding.get("path") or ""))):
            raise CalibrationError(f"source binding drifted: {key}")
    run_dir = Path(str(plan["run_dir"])).resolve()
    if run_dir.exists():
        raise CalibrationError("calibration run output already exists")
    log_path = plan_path.parent / "u10_camera_calibration_stdout_stderr.log"
    with log_path.open("x", encoding="utf-8", newline="\n") as stream:
        completed = subprocess.run([str(value) for value in list(plan["command"])], cwd=ROOT, text=True, encoding="utf-8", errors="replace", stdout=stream, stderr=subprocess.STDOUT)
    return _summarize_execution(
        plan_path=plan_path,
        plan=plan,
        log_path=log_path,
        child_exit_zero=completed.returncode == 0,
        mode="executed",
    )


def _reaudit(plan_path: Path, prior_result_path: Path) -> dict[str, Any]:
    """Correct a verifier-only defect from immutable, completed U10 evidence.

    This command never starts a SimulationApp.  The original execution receipt
    must prove a zero child exit and bind the exact plan, log, gate and
    telemetry before its evidence can be reclassified under the repaired
    verifier.
    """

    plan = _read(plan_path, label="camera calibration plan")
    prior = _read(prior_result_path, label="prior camera calibration result")
    if plan.get("schema") != SCHEMA or plan.get("mode") != "command_only":
        raise CalibrationError("unsupported camera calibration plan")
    if dict(prior.get("plan") or {}) != _binding(plan_path):
        raise CalibrationError("prior calibration result is not bound to this plan")
    if not bool(dict(prior.get("checks") or {}).get("child_exit_zero")):
        raise CalibrationError("prior calibration result does not prove a clean child exit")
    log_path = plan_path.parent / "u10_camera_calibration_stdout_stderr.log"
    for key, path in (
        ("runtime_log", log_path),
        ("gate", Path(str(plan["run_dir"])).resolve() / "gate_decision.json"),
        ("telemetry", Path(str(plan["run_dir"])).resolve() / "live_cf2x_city_policy_telemetry.json"),
    ):
        if dict(prior.get(key) or {}) != _binding(path):
            raise CalibrationError(f"prior calibration result binding drifted: {key}")
    payload = _summarize_execution(
        plan_path=plan_path,
        plan=plan,
        log_path=log_path,
        child_exit_zero=True,
        mode="evidence_reaudit_no_isaac_rerun",
    )
    payload["prior_execution_result"] = _binding(prior_result_path)
    payload["reclassification_reason"] = (
        "The original verifier filtered discovery events only by a top-level visibility_model, "
        "but camera events deliberately place evaluator visibility metadata in sensor_evidence. "
        "This re-audit reads the same immutable runtime artifacts and starts no Isaac process."
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--output-root", required=True, type=Path)
    plan.add_argument("--scene-contract", required=True, type=Path)
    plan.add_argument("--isaac-python", required=True, type=Path)
    plan.add_argument("--seed", required=True, type=int)
    execute = commands.add_parser("execute")
    execute.add_argument("--plan", required=True, type=Path)
    audit = commands.add_parser("reaudit")
    audit.add_argument("--plan", required=True, type=Path)
    audit.add_argument("--prior-result", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.mode == "plan":
            payload = _plan(output_root=args.output_root, scene_contract=args.scene_contract, isaac_python=args.isaac_python, seed=int(args.seed))
            path = args.output_root.resolve() / "u10_camera_calibration_plan.json"
            _write_new(path, payload)
            print(json.dumps({"status": "pass_camera_semantic_u10_calibration_command_only", "plan": str(path)}, sort_keys=True))
            return 0
        if args.mode == "reaudit":
            payload = _reaudit(args.plan.resolve(), args.prior_result.resolve())
            path = args.plan.resolve().parent / "u10_camera_calibration_reaudit_v2.json"
        else:
            payload = _execute(args.plan.resolve())
            path = args.plan.resolve().parent / "u10_camera_calibration_result.json"
        _write_new(path, payload)
        print(json.dumps({"status": payload["status_name"], "checks": payload["checks"]}, sort_keys=True))
        return 0 if payload["status_name"].startswith("pass_") else 1
    except (CalibrationError, OSError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    raise SystemExit(main())
