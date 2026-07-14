"""Run one isolated T32 ContactSensor provenance calibration case.

This runner is deliberately separate from the frozen C2b E8g live runner.
It uses a generated collision primitive and records every physics step through
``ContactProvenanceCollector``.  The three cases are controls for sensor
semantics, not task-performance or oracle evidence:

* ``empty_hover``: filtered obstacle is deliberately far away;
* ``known_safe_near_pass``: cf2x flies past a cylinder with wide clearance;
* ``known_collision``: cf2x begins in a generated cylinder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
ISAACLAB_ROOT = ROOT.parents[2]
DEFAULT_OUTPUT_ROOT = ROOT / "paper_notes" / "t32_contact_provenance_calibration_20260711"
HARD_CONTACT_THRESHOLD_N = 0.20

for _path in (ROOT, SCRIPT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        required=True,
        choices=["empty_hover", "known_safe_near_pass", "known_collision"],
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--study-id", default="t32_contact_provenance_calibration_20260711")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--initial-height-m", type=float, default=2.0)
    parser.add_argument("--obstacle-radius-m", type=float, default=0.65)
    parser.add_argument("--obstacle-height-m", type=float, default=2.4)
    parser.add_argument("--safe-pass-offset-y-m", type=float, default=2.0)
    parser.add_argument("--safe-pass-start-x-m", type=float, default=-2.0)
    parser.add_argument("--safe-pass-target-x-m", type=float, default=2.0)
    parser.add_argument("--trajectory-guard-clearance-m", type=float, default=0.50)
    parser.add_argument("--u24-anchor-update", type=int, default=24)
    parser.add_argument("--record-force-min-n", type=float, default=0.0)
    parser.add_argument("--max-contact-data-count-per-prim", type=int, default=64)
    parser.add_argument(
        "--drone-usd",
        default=str(ROOT.parents[1] / "assets" / "new" / "cf2x.usd"),
    )
    parser.add_argument(
        "--command-only",
        action="store_true",
        help="Emit the exact standalone plan without launching Isaac Sim.",
    )
    return parser


def _resolve_output(path: str) -> Path:
    candidate = Path(path)
    return candidate.resolve() if candidate.is_absolute() else (ROOT / candidate).resolve()


def _case_configuration(args: argparse.Namespace) -> dict[str, Any]:
    height = float(args.initial_height_m)
    if str(args.case) == "empty_hover":
        return {
            "case": "empty_hover",
            "start_xyz": [0.0, 0.0, height],
            "target_xyz": [0.0, 0.0, height],
            "obstacle_xyz": [100.0, 100.0, 100.0],
            "expected_hard_contact": False,
            "expected_min_root_to_obstacle_distance_m": 50.0,
            "motion_mode": "hover",
        }
    if str(args.case) == "known_safe_near_pass":
        offset = float(args.safe_pass_offset_y_m)
        return {
            "case": "known_safe_near_pass",
            "start_xyz": [float(args.safe_pass_start_x_m), offset, height],
            "target_xyz": [float(args.safe_pass_target_x_m), offset, height],
            "obstacle_xyz": [0.0, 0.0, height],
            "expected_hard_contact": False,
            "expected_min_root_to_obstacle_distance_m": float(args.obstacle_radius_m) + float(args.trajectory_guard_clearance_m),
            "motion_mode": "lateral_pd_pass",
        }
    return {
        "case": "known_collision",
        "start_xyz": [0.0, 0.0, height],
        "target_xyz": [0.0, 0.0, height],
        "obstacle_xyz": [0.0, 0.0, height],
        "expected_hard_contact": True,
        "expected_min_root_to_obstacle_distance_m": 0.0,
        "motion_mode": "overlap_hold",
    }


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = _resolve_output(args.output_dir)
    collector_path = output_dir / "contact_provenance.json"
    result_path = output_dir / "calibration_result.json"
    from scripts.t32_contact_provenance import assert_diagnostic_output_path

    assert_diagnostic_output_path(collector_path)
    assert_diagnostic_output_path(result_path)
    if not math.isclose(HARD_CONTACT_THRESHOLD_N, 0.20, abs_tol=1.0e-12):
        raise RuntimeError("The hard-contact calibration constant is unexpectedly mutable")
    return {
        "schema": "md_qd_swarm_t32_contact_provenance_calibration_case_plan_v1",
        "study_id": str(args.study_id),
        "case": _case_configuration(args),
        "runner": {
            "path": str(Path(__file__).resolve()),
            "sha256": _sha256(Path(__file__).resolve()),
        },
        "collector": {
            "path": str(ROOT / "scripts" / "t32_contact_provenance.py"),
            "sha256": _sha256(ROOT / "scripts" / "t32_contact_provenance.py"),
        },
        "output_dir": str(output_dir),
        "contact_provenance_path": str(collector_path),
        "calibration_result_path": str(result_path),
        "physics": {
            "device": str(args.device),
            "headless": bool(args.headless),
            "dt_s": float(args.dt),
            "physics_step_count": int(args.steps),
            "trajectory_guard_applied": False,
            "trajectory_guard_clearance_proxy_m": float(args.trajectory_guard_clearance_m),
        },
        "sensor": {
            "aggregate_sensor_prim": "/World/Env_0/Robot/.*",
            "filtered_sensor_body_prim": "/World/Env_0/Robot/body",
            "filtered_counterpart_prim": "/World/CalibrationObstacle",
            "track_pose": True,
            "track_contact_points": True,
            "track_friction_forces": True,
            "max_contact_data_count_per_prim": int(args.max_contact_data_count_per_prim),
        },
        "hard_contact_threshold_n": HARD_CONTACT_THRESHOLD_N,
        "threshold_changed": False,
        "diagnostic_only": True,
        "c2b_retry": False,
        "training_or_oracle_permission": False,
        "claim_boundary": (
            "Generated-primitive sensor semantic calibration only. It does not identify a C2b contact "
            "counterpart, rerun C2b, change its 0.20 N threshold, or grant C3/C4 training permission."
        ),
    }


def _bootstrap_isaac_paths() -> None:
    source_root = ISAACLAB_ROOT / "source"
    paths = [ROOT, SCRIPT_DIR, ROOT.parents[1]]
    if source_root.is_dir():
        paths.extend(path for path in source_root.iterdir() if path.is_dir())
    for path in paths:
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def _run_case(args: argparse.Namespace, plan: dict[str, Any]) -> dict[str, Any]:
    """Run one fresh control with no dependency on a C2b artifact or runner."""

    _bootstrap_isaac_paths()
    from isaaclab.app import AppLauncher

    simulation_app = AppLauncher(headless=bool(args.headless)).app
    try:
        import omni.usd
        import torch
        from pxr import Gf, UsdGeom

        import isaaclab.sim as sim_utils
        import isaaclab.utils.math as math_utils
        from isaaclab.sensors import ContactSensor, ContactSensorCfg
        from isaaclab_contrib.actuators import ThrusterCfg
        from isaaclab_contrib.assets import Multirotor, MultirotorCfg

        from scripts.t32_contact_provenance import ContactProvenanceCollector

        case = dict(plan["case"])
        output_dir = Path(str(plan["output_dir"])).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        context = omni.usd.get_context()
        context.new_stage()
        stage = context.get_stage()
        if stage is None:
            raise RuntimeError("Unable to create Isaac stage for contact calibration")

        env = UsdGeom.Xform.Define(stage, "/World/Env_0")
        env.AddTranslateOp().Set(
            Gf.Vec3d(
                float(case["start_xyz"][0]),
                float(case["start_xyz"][1]),
                float(case["start_xyz"][2]) - float(args.initial_height_m),
            )
        )
        obstacle_cfg = sim_utils.CylinderCfg(
            radius=float(args.obstacle_radius_m),
            height=float(args.obstacle_height_m),
            axis="Z",
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.12, 0.08)),
        )
        obstacle_cfg.func(
            "/World/CalibrationObstacle",
            obstacle_cfg,
            translation=tuple(float(value) for value in case["obstacle_xyz"]),
        )

        arm = 0.046
        yaw_ratio = 0.006
        allocation_matrix = [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [-arm, arm, arm, -arm],
            [-arm, -arm, arm, arm],
            [yaw_ratio, -yaw_ratio, yaw_ratio, -yaw_ratio],
        ]
        drone_path = Path(args.drone_usd).resolve()
        if not drone_path.is_file():
            raise FileNotFoundError(f"Missing cf2x USD: {drone_path}")
        cfg = MultirotorCfg(
            prim_path="/World/Env_.*/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(drone_path),
                activate_contact_sensors=True,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=False,
                    linear_damping=0.02,
                    angular_damping=0.02,
                    max_linear_velocity=12.0,
                    max_angular_velocity=60.0,
                    max_depenetration_velocity=1.0,
                ),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=False,
                    solver_position_iteration_count=8,
                    solver_velocity_iteration_count=1,
                ),
            ),
            init_state=MultirotorCfg.InitialStateCfg(
                pos=(0.0, 0.0, float(args.initial_height_m)),
                rot=(1.0, 0.0, 0.0, 0.0),
                lin_vel=(0.0, 0.0, 0.0),
                ang_vel=(0.0, 0.0, 0.0),
                rps={name: 0.0 for name in ("m1_prop", "m2_prop", "m3_prop", "m4_prop")},
            ),
            actuators={
                "thrusters": ThrusterCfg(
                    dt=float(args.dt),
                    thrust_range=(0.0, 0.18),
                    max_thrust_rate=100000.0,
                    thrust_const_range=(1.0e-6, 1.0e-6),
                    tau_inc_range=(0.04, 0.06),
                    tau_dec_range=(0.02, 0.03),
                    torque_to_thrust_ratio=yaw_ratio,
                    thruster_names_expr=["m1_prop", "m2_prop", "m3_prop", "m4_prop"],
                )
            },
            allocation_matrix=allocation_matrix,
            rotor_directions=[1, -1, 1, -1],
        )
        sim_cfg = sim_utils.SimulationCfg(dt=float(args.dt), device=str(args.device))
        sim_cfg.gravity = (0.0, 0.0, -9.81)
        sim = sim_utils.SimulationContext(sim_cfg)
        robot = Multirotor(cfg)
        aggregate_sensor = ContactSensor(
            ContactSensorCfg(
                prim_path="/World/Env_0/Robot/.*",
                update_period=0.0,
                history_length=1,
                force_threshold=0.01,
            )
        )
        filtered_sensor = ContactSensor(
            ContactSensorCfg(
                prim_path="/World/Env_0/Robot/body",
                update_period=0.0,
                history_length=1,
                track_pose=True,
                track_contact_points=True,
                track_friction_forces=True,
                track_air_time=True,
                force_threshold=0.01,
                filter_prim_paths_expr=["/World/CalibrationObstacle"],
                max_contact_data_count_per_prim=max(1, int(args.max_contact_data_count_per_prim)),
            )
        )
        sim.reset()
        robot.update(sim.cfg.dt)
        aggregate_sensor.reset()
        filtered_sensor.reset()
        aggregate_sensor.update(sim.cfg.dt)
        filtered_sensor.update(sim.cfg.dt)

        collector = ContactProvenanceCollector(
            output_path=Path(str(plan["contact_provenance_path"])),
            study_id=str(args.study_id),
            case_id=str(args.case),
            dt=float(args.dt),
            steps_per_update=1,
            u24_anchor_update=int(args.u24_anchor_update),
            hard_contact_threshold_n=HARD_CONTACT_THRESHOLD_N,
            record_force_min_n=float(args.record_force_min_n),
            max_nearest_geometry=1,
        )
        base_thrust = torch.full((1,), 0.06935, device=robot.device, dtype=torch.float32)
        target_xyz = torch.tensor([case["target_xyz"]], device=robot.device, dtype=torch.float32)
        geometry_box = {
            "path": "/World/CalibrationObstacle",
            "geometry_class": "generated_cylinder_aabb_proxy",
            "classification_reason": "known_calibration_counterpart",
            "min": [
                float(case["obstacle_xyz"][0]) - float(args.obstacle_radius_m),
                float(case["obstacle_xyz"][1]) - float(args.obstacle_radius_m),
                float(case["obstacle_xyz"][2]) - float(args.obstacle_height_m) * 0.5,
            ],
            "max": [
                float(case["obstacle_xyz"][0]) + float(args.obstacle_radius_m),
                float(case["obstacle_xyz"][1]) + float(args.obstacle_radius_m),
                float(case["obstacle_xyz"][2]) + float(args.obstacle_height_m) * 0.5,
            ],
        }
        before = robot.data.root_state_w.detach().clone()
        for step in range(max(1, int(args.steps))):
            position = robot.data.root_pos_w
            linear_velocity = robot.data.root_lin_vel_w
            roll, pitch, _ = math_utils.euler_xyz_from_quat(robot.data.root_quat_w)
            angular_velocity = robot.data.root_ang_vel_b
            collective = base_thrust * float(robot.num_thrusters)
            collective = collective + 0.12 * (target_xyz[:, 2] - position[:, 2]) - 0.08 * linear_velocity[:, 2]
            desired_acc_xy = 1.2 * (target_xyz[:, :2] - position[:, :2]) - 0.8 * linear_velocity[:, :2]
            desired_tilt = torch.clamp(desired_acc_xy / 9.81, min=-0.25, max=0.25)
            wrench = torch.zeros((1, 6), device=robot.device, dtype=torch.float32)
            wrench[:, 2] = torch.clamp(collective, min=0.0, max=0.18 * float(robot.num_thrusters))
            wrench[:, 3] = 0.015 * (-desired_tilt[:, 1] - roll) - 0.006 * angular_velocity[:, 0]
            wrench[:, 4] = 0.015 * (desired_tilt[:, 0] - pitch) - 0.006 * angular_velocity[:, 1]
            wrench[:, 5] = -0.0015 * angular_velocity[:, 2]
            thrust_target = (torch.linalg.pinv(robot.allocation_matrix) @ wrench.T).T
            robot.set_thrust_target(torch.clamp(thrust_target, min=0.0, max=0.18))
            robot.write_data_to_sim()
            sim.step(render=False)
            robot.update(sim.cfg.dt)
            aggregate_sensor.update(sim.cfg.dt)
            filtered_sensor.update(sim.cfg.dt)
            raw = robot.data.root_state_w.detach().clone()
            collector.record_inner_step(
                policy_update_index=int(step),
                inner_step_index=0,
                root_state_before=before,
                root_state_pre_guard=raw,
                root_state_final=raw,
                trajectory_blocking_boxes=[geometry_box],
                trajectory_guard_events=[],
                trajectory_guard_enabled=False,
                trajectory_guard_clearance_m=float(args.trajectory_guard_clearance_m),
                sensors=[
                    {
                        "sensor": aggregate_sensor,
                        "sensor_role": "aggregate_all_cf2x_bodies",
                        "counterpart_scope": "unfiltered_all_contacts",
                        "configured_filter_patterns": [],
                    },
                    {
                        "sensor": filtered_sensor,
                        "sensor_role": "filtered_generated_calibration_obstacle",
                        "counterpart_scope": "single_known_generated_prim_filter_slot",
                        "configured_filter_patterns": ["/World/CalibrationObstacle"],
                    },
                ],
            )
            before = raw
        summary = collector.finalize(
            extra_metadata={
                "calibration_case": case,
                "generated_counterpart_prim": "/World/CalibrationObstacle",
                "trajectory_guard_applied": False,
                "trajectory_guard_distance_is_proxy": True,
                "sensor_semantics_control": True,
            }
        )
        payload = json.loads(Path(str(plan["contact_provenance_path"])).read_text(encoding="utf-8"))
        capability = dict(
            (payload.get("sensor_capabilities") or {}).get("filtered_generated_calibration_obstacle") or {}
        )
        point_distances = [
            float(item["point_distance_m"])
            for record in list(payload.get("records") or [])
            for agent in list(record.get("agent_states") or [])
            for item in list((agent.get("trajectory_guard") or {}).get("nearest_collision_geometry") or [])
            if item.get("point_distance_m") is not None
        ]
        min_root_to_obstacle_distance = min(point_distances) if point_distances else None
        observed_hard_contact = bool(summary.get("first_hard_contact"))
        checks = {
            "diagnostic_only": True,
            "c2b_retry_false": True,
            "threshold_is_exactly_0_20_n": math.isclose(HARD_CONTACT_THRESHOLD_N, 0.20, abs_tol=1.0e-12),
            "all_inner_physics_steps_recorded": int(summary.get("record_count", 0)) == max(1, int(args.steps)),
            "filtered_force_matrix_available": bool(capability.get("per_pair_force_available")),
            "average_contact_point_available": bool(capability.get("average_contact_point_available")),
            "generated_counterpart_filter_bound": capability.get("configured_filter_patterns") == ["/World/CalibrationObstacle"],
            "expected_contact_polarity": observed_hard_contact == bool(case["expected_hard_contact"]),
        }
        if str(args.case) == "known_safe_near_pass":
            checks["safe_pass_has_geometry_clearance"] = bool(
                min_root_to_obstacle_distance is not None
                and float(min_root_to_obstacle_distance) > float(case["expected_min_root_to_obstacle_distance_m"])
            )
        if str(args.case) == "empty_hover":
            checks["empty_hover_far_from_filter_geometry"] = bool(
                min_root_to_obstacle_distance is not None
                and float(min_root_to_obstacle_distance) > float(case["expected_min_root_to_obstacle_distance_m"])
            )
        result = {
            "schema": "md_qd_swarm_t32_contact_provenance_calibration_case_result_v1",
            "created_utc": _utc_now(),
            "plan": plan,
            "contact_provenance": summary,
            "observed": {
                "hard_contact": observed_hard_contact,
                "max_recorded_contact_force_n": float(summary.get("max_recorded_contact_force_n") or 0.0),
                "min_root_to_obstacle_aabb_distance_m": min_root_to_obstacle_distance,
            },
            "checks": checks,
            "gate_status": (
                "pass_contact_provenance_calibration_case"
                if bool(checks) and all(bool(value) for value in checks.values())
                else "fail_contact_provenance_calibration_case"
            ),
            "diagnostic_only": True,
            "c2b_retry": False,
            "training_or_oracle_permission": False,
        }
        _write_json(Path(str(plan["calibration_result_path"])), result)
        return result
    finally:
        try:
            simulation_app.close(wait_for_replicator=False, skip_cleanup=True)
        except TypeError:
            simulation_app.close()


def main() -> int:
    args = build_argparser().parse_args()
    plan = build_plan(args)
    if bool(args.command_only):
        print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    result_path = Path(str(plan["calibration_result_path"]))
    try:
        result = _run_case(args, plan)
    except Exception as exc:
        result = {
            "schema": "md_qd_swarm_t32_contact_provenance_calibration_case_result_v1",
            "created_utc": _utc_now(),
            "plan": plan,
            "gate_status": "fail_contact_provenance_calibration_case",
            "error": repr(exc),
            "traceback": traceback.format_exc(),
            "diagnostic_only": True,
            "c2b_retry": False,
            "training_or_oracle_permission": False,
        }
        _write_json(result_path, result)
    print(json.dumps({"case": args.case, "gate_status": result["gate_status"]}, sort_keys=True))
    return 0 if result["gate_status"] == "pass_contact_provenance_calibration_case" else 1


if __name__ == "__main__":
    raise SystemExit(main())
