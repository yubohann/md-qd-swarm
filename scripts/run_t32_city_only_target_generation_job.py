"""Realize one fresh City target job inside a persistent Isaac City session.

The worker creates the mutable runtime stage from the immutable City USD,
realizes the target manifest while that stage is alive, then remains resident
for a later, separately authorized same-session command.  This entrypoint does
not itself authorize discovery, forced returns, collection, training, C4, C5,
validation, or blind evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import build_t32_city_only_c3_collection_dispatch as dispatch
import build_t32_city_only_target_generation_preflight as preflight


ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "scripts" / "generate_s4_s5_city_target_density_manifolds.py"
E8G_RUNNER = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"


class RealizationError(ValueError):
    """Raised when the live target realization contract is not satisfied."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _job(payload: dict[str, Any], job_id: str) -> dict[str, Any]:
    rows = [dict(row) for row in payload.get("jobs") or [] if str(row.get("job_id")) == job_id]
    if len(rows) != 1:
        raise RealizationError(f"unknown or ambiguous City target-generation job: {job_id}")
    return rows[0]


def _write(path: Path, payload: dict[str, Any]) -> None:
    dispatch._atomic_json(path, payload)


def command_only(payload: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
    command = [str(value) for value in job["command"]]
    if "--no-simulation-app" in command:
        raise RealizationError("live target realization command may not use --no-simulation-app")
    if int(job["base_seed"]) == 2026079601 or str(job["layout_id"]) != "RIVERMARK_CITY":
        raise RealizationError("forbidden historical seed or non-City target realization")
    return {
        "schema": "md_qd_swarm_t32_city_only_target_generation_command_plan_v1",
        "created_utc": _utc_now(),
        "isaac_started": False,
        "long_rollout_started": False,
        "preflight_payload_sha256": payload["payload_sha256"],
        "job_id": job["job_id"],
        "layout_id": job["layout_id"],
        "base_seed": job["base_seed"],
        "geometry_owner": job["geometry_owner"],
        "target_count": 32,
        "command": command,
        "target_output_dir": job["target_output_dir"],
        "execution_mode": "persistent_city_scene_session",
        "scene_lifecycle": "create_city_stage_then_generate_targets_then_keep_session_alive",
        "claim_boundary": "Command-only persistent City target-generation plan; no Isaac process or target manifest was created.",
    }


def _generator_args(command: list[str]) -> tuple[Any, Any]:
    """Parse the preflight-generated generator command without starting a second app."""

    if len(command) < 3 or Path(str(command[1])).resolve() != GENERATOR.resolve():
        raise RealizationError("City target command does not bind the registered generator")
    import generate_s4_s5_city_target_density_manifolds as generator

    args = generator.build_argparser().parse_args([str(value) for value in command[2:]])
    if bool(args.no_simulation_app):
        raise RealizationError("persistent City target realization may not request --no-simulation-app")
    return generator, args


def _generate_while_city_stage_is_alive(command: list[str]) -> dict[str, Any]:
    """Generate targets using the existing app and active City stage."""

    generator, args = _generator_args(command)
    generator._apply_selected_composite_profile(str(args.selected_composite_profile))
    return generator.generate(
        base_public_path=Path(args.base_public),
        base_hidden_path=Path(args.base_hidden),
        base_scene_path=Path(args.base_scene),
        output_dir=Path(args.output_dir),
        target_counts=generator._parse_int_list(args.target_counts),
        seeds=generator._parse_int_list(args.seeds),
        min_start_target_xy_m=float(args.min_start_target_xy_m),
        min_pairwise_target_xy_m=float(args.min_pairwise_target_xy_m),
        min_target_z_span_m=float(args.min_target_z_span_m),
        min_pairwise_target_z_delta_m=float(args.min_pairwise_target_z_delta_m),
        require_target_visibility_reachability=not bool(args.skip_target_visibility_reachability_filter),
        xy_step_m=float(args.xy_step_m),
        z_values_m=[float(value) for value in args.z_values_m],
        obstacle_clearance_m=float(args.obstacle_clearance_m),
        path_clearance_m=float(args.path_clearance_m),
        detection_range_m=float(args.detection_range_m),
        vertical_fov_min_deg=float(args.vertical_fov_min_deg),
        vertical_fov_max_deg=float(args.vertical_fov_max_deg),
        los_clearance_m=float(args.los_clearance_m),
        route_graph_max_edge_dist_m=float(args.route_graph_max_edge_dist_m),
        route_graph_max_edge_z_delta_m=float(args.route_graph_max_edge_z_delta_m),
        route_nearest_start_limit=int(args.route_nearest_start_limit),
        min_reachable_visible_cells=int(args.min_reachable_visible_cells),
        target_candidate_grid_mode=str(args.target_candidate_grid_mode),
        target_candidate_xy_step_m=float(args.target_candidate_xy_step_m),
        target_altitude_mode=str(args.target_altitude_mode),
        target_distribution_mode=str(args.target_distribution_mode),
        challenge_family=str(args.challenge_family),
        geometry_source=str(args.geometry_source),
        opening_aware_geometry_dir=str(args.opening_aware_geometry_dir),
        allow_repeated_target_altitudes=bool(args.allow_repeated_target_altitudes),
        target_ground_mode=str(args.target_ground_mode),
        enforce_target_placement_audit_filter=bool(args.enforce_target_placement_audit_filter),
        target_radius_m=float(args.target_radius_m),
        target_height_m=float(args.target_height_m),
        min_recommended_clearance_m=float(args.min_recommended_clearance_m),
        max_selection_attempts=int(args.max_selection_attempts),
        nearest_challenge_selection_pool_size=int(args.nearest_challenge_selection_pool_size),
        nearest_challenge_selection_score_window=float(args.nearest_challenge_selection_score_window),
    )


def _validate_generated_target_output(target_root: Path, job: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    index = target_root / "manifest_index.json"
    if not index.is_file():
        raise RealizationError("live City target generation did not write manifest_index.json")
    index_payload = dispatch._read(index)
    rows = [dict(row) for row in index_payload.get("manifests") or [] if int(row.get("seed", -1)) == int(job["base_seed"])]
    if index_payload.get("gate_status") != "pass_static_generation" or len(rows) != 1:
        raise RealizationError("live City target output failed manifest schema/gate")
    row = rows[0]
    for key in ("public_manifest", "hidden_manifest", "audit_scene_manifest"):
        artifact = dispatch._resolve_from_root(str(row.get(key) or ""))
        if not artifact.is_file():
            raise RealizationError(f"generated City target output lacks {key}")
    return dispatch._binding(index), row


def _session_id(payload: dict[str, Any], job: dict[str, Any], city_usd: Path) -> str:
    material = "|".join(
        [
            str(payload["payload_sha256"]),
            str(job["job_id"]),
            dispatch._sha(city_usd),
            _utc_now(),
        ]
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _close_app(app: Any) -> None:
    try:
        app.close(wait_for_replicator=False, skip_cleanup=True)
    except TypeError:
        app.close()


def _wait_for_terminal_control(*, session_root: Path, session_id: str, app: Any, heartbeat_seconds: float) -> None:
    """Keep the City stage alive; only a bound explicit terminal control can close it."""

    import time

    control_path = session_root / "terminal_control.json"
    heartbeat_path = session_root / "session_heartbeat.json"
    while True:
        _write(
            heartbeat_path,
            {
                "schema": "md_qd_swarm_t32_persistent_city_session_heartbeat_v1",
                "updated_utc": _utc_now(),
                "session_id": session_id,
                "state": "ready_for_next_authorized_same_session_command",
                "isaac_started": True,
                "simulation_app_closed": False,
                "claim_boundary": "The live City stage is retained. No discovery, forced return, collection, training, RL, QD, validation, or blind command has run.",
            },
        )
        if control_path.is_file():
            control = dispatch._read(control_path)
            if (
                control.get("schema") != "md_qd_swarm_t32_persistent_city_session_terminal_control_v1"
                or control.get("session_id") != session_id
                or control.get("operation") != "close_persistent_city_session"
            ):
                raise RealizationError("persistent City session received an unbound or unauthorized terminal control")
            # Some Kit builds terminate the Python process from app.close().  Persist
            # the bound intent before that call so clean shutdown stays auditable.
            _write(
                session_root / "session_close_requested.json",
                {
                    "schema": "md_qd_swarm_t32_persistent_city_session_close_requested_v1",
                    "requested_utc": _utc_now(),
                    "session_id": session_id,
                    "control": dispatch._binding(control_path),
                    "simulation_app_closed": False,
                    "claim_boundary": "Authorized terminal close requested after recorded session work only; this is not a simulator result.",
                },
            )
            _close_app(app)
            _write(
                session_root / "session_closed.json",
                {
                    "schema": "md_qd_swarm_t32_persistent_city_session_closed_v1",
                    "closed_utc": _utc_now(),
                    "session_id": session_id,
                    "control": dispatch._binding(control_path),
                    "simulation_app_closed": True,
                    "claim_boundary": "The session was explicitly closed; no unrecorded Isaac operation ran after target realization.",
                },
            )
            return
        time.sleep(max(1.0, float(heartbeat_seconds)))


def run(payload: dict[str, Any], job: dict[str, Any], output: Path, heartbeat_seconds: float) -> dict[str, Any]:
    plan = command_only(payload, job)
    target_root = Path(str(job["target_output_dir"])).resolve()
    output = output.resolve()
    session_root = output.parent / f"persistent_city_session_{job['job_id']}"
    if output.exists():
        raise RealizationError(f"refusing to overwrite target realization receipt: {output}")
    if target_root.exists() or session_root.exists():
        raise RealizationError("refusing to reuse target-generation output or persistent City session directory")
    dispatch._reject_forbidden_path(target_root, "City target-generation output")
    dispatch._reject_forbidden_path(output, "City target-generation receipt")
    dispatch._reject_forbidden_path(session_root, "persistent City session output")
    output.parent.mkdir(parents=True, exist_ok=True)
    session_root.mkdir(parents=True, exist_ok=False)
    started = _utc_now()
    app: Any | None = None
    try:
        # Importing the E8g bridge creates exactly one IsaacLab AppLauncher.
        # Targets are generated below through its already-live SimulationApp.
        import run_s4_s5_e8g_live_cf2x_city_policy_smoke as e8g

        app = e8g.cf2x.simulation_app
        city_usd = Path(str(dict(payload["source_contract"]["city_usd"])["path"])).resolve()
        if not city_usd.is_file():
            raise RealizationError(f"City USD disappeared before session startup: {city_usd}")
        e8g.cf2x._new_stage()
        scene_reference = e8g._reference_city_scene(city_usd)
        app.update()
        generation_report = _generate_while_city_stage_is_alive(plan["command"])
        manifest_index, target_row = _validate_generated_target_output(target_root, job)
        session_id = _session_id(payload, job, city_usd)
        result: dict[str, Any] = {
            "schema": "md_qd_swarm_t32_city_only_target_generation_execution_v2",
            "started_utc": started,
            "target_realized_utc": _utc_now(),
            "isaac_started": True,
            "long_rollout_started": False,
            "job_id": job["job_id"],
            "preflight_payload_sha256": payload["payload_sha256"],
            "command": plan["command"],
            "target_output_dir": str(target_root),
            "source_scene_asset_mutated": False,
            "execution_mode": "persistent_city_scene_session",
            "session_id": session_id,
            "session_root": str(session_root),
            "session_state": "ready_for_next_authorized_same_session_command",
            "simulation_app_closed": False,
            "city_usd": dispatch._binding(city_usd),
            "scene_reference_report": scene_reference,
            "generator_report_gate_status": generation_report.get("gate_status"),
            "manifest_index": manifest_index,
            "generated_target_row": target_row,
            "gate_status": "pass_city_only_live_target_generation_persistent_scene_ready",
            "claim_boundary": "Live City target realization in a retained scene only. No C3 discovery, forced return, collection, training, RL, QD, validation, or blind result.",
        }
        _write(output, result)
        _write(
            session_root / "session_ready.json",
            {
                "schema": "md_qd_swarm_t32_persistent_city_session_ready_v1",
                "created_utc": _utc_now(),
                "session_id": session_id,
                "state": "ready_for_next_authorized_same_session_command",
                "isaac_started": True,
                "simulation_app_closed": False,
                "target_realization_receipt": dispatch._binding(output),
                "city_usd": dispatch._binding(city_usd),
                "entrypoint": dispatch._binding(Path(__file__).resolve()),
                "e8g_bridge": dispatch._binding(E8G_RUNNER),
                "target_generator": dispatch._binding(GENERATOR),
                "claim_boundary": "The scene is retained after target realization. V6 alone authorizes no subsequent simulator command.",
            },
        )
        _wait_for_terminal_control(
            session_root=session_root,
            session_id=session_id,
            app=app,
            heartbeat_seconds=heartbeat_seconds,
        )
        return result
    except Exception:
        if app is not None:
            _close_app(app)
        raise
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--heartbeat-seconds", type=float, default=15.0)
    parser.add_argument("--command-only", action="store_true")
    args = parser.parse_args()
    try:
        payload = preflight.validate(args.preflight)
        job = _job(payload, args.job_id)
        if args.command_only:
            result = command_only(payload, job)
            output = args.output.resolve()
            if output.exists():
                raise RealizationError(f"refusing to overwrite command-only target plan: {output}")
            dispatch._reject_forbidden_path(output, "City target-generation command-only plan")
            output.parent.mkdir(parents=True, exist_ok=True)
            _write(output, result)
        else:
            result = run(payload, job, args.output, args.heartbeat_seconds)
    except (RealizationError, preflight.PreflightError, dispatch.CityContractError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
