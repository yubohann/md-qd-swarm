"""Run one real, camera-free HM3D exploration decision with CF2X.

This runner is intentionally target-free.  The policy-visible data path is
limited to sparse PhysX range receipts, public voxel beliefs and relay
delivery receipts.  Collision geometry and the free-volume denominator are
evaluator-side runtime authorities and are never serialized as method input.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.contracts.exploration import (  # noqa: E402
    AgentExecutionOutcome,
    ExplorationExecutionReceipt,
)
from aerocity_method.contracts.io import canonical_sha256, write_json_atomic  # noqa: E402
from aerocity_method.evaluation.hm3d_exploration_metrics import (  # noqa: E402
    ExplorationMetricSample,
    score_exploration_episode,
)
from aerocity_method.evaluation.hm3d_exploration_plan import (  # noqa: E402
    PublicExplorationExecutionPlan,
    PublicTeamCandidatePlan,
    select_public_candidate,
)
from aerocity_method.runtime.communication import (  # noqa: E402
    RelayMessage,
    RelayMessageQueue,
    build_range_los_relay_graph,
)
from aerocity_method.runtime.hm3d_belief import (  # noqa: E402
    PublicRangeRayReceipt,
    SparseVoxelBelief,
)

DRONE_USD = ROOT.parents[1] / "assets" / "new" / "cf2x.usd"
HOVER_THRUST_PER_ROTOR_N = 0.06935
MAX_THRUST_PER_ROTOR_N = 0.18
CONTACT_HARD_FAIL_N = 0.01
MINIMUM_STATIC_CLEARANCE_M = 0.30
PLANNED_STATIC_CLEARANCE_M = 0.45
ROTOR_RADIUS_M = 0.0225
AIR_DENSITY_KG_M3 = 1.225
THRUSTER_NAMES = ("m1_prop", "m2_prop", "m3_prop", "m4_prop")
RANGE_MAX_M = 20.0
RANGE_MIN_HIT_M = 1.0e-3
RANGE_UPDATE_HZ = 10.0
RUNNER_VERSION = "hm3d-p07-camera-free-cf2x-exploration-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _point(value: object, label: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{label} must contain three coordinates")
    point = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in point):
        raise ValueError(f"{label} must be finite")
    return point  # type: ignore[return-value]


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite P07 evidence: {path}")
    write_json_atomic(path, payload)


def _load_plan(path: Path, scene_id: str, episode_id: str) -> PublicExplorationExecutionPlan:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("public plan must contain an object")
    core_fields = {
        "schema_version",
        "plan_id",
        "scene_id",
        "episode_id",
        "decision_duration_s",
        "candidates",
    }
    if not core_fields.issubset(payload):
        raise ValueError("public plan is missing core fields")
    plan = PublicExplorationExecutionPlan.from_dict(
        {key: payload[key] for key in core_fields}
    )
    recorded_digest = payload.get("plan_sha256")
    if recorded_digest is not None and recorded_digest != plan.digest:
        raise ValueError("public plan digest does not match its core fields")
    if plan.scene_id != scene_id or plan.episode_id != episode_id:
        raise ValueError("public plan scene or episode does not match command")
    if payload.get("formal_result") is True:
        raise ValueError("a public plan cannot claim a formal result")
    return plan


def _load_free_volume(path: Path) -> tuple[float, tuple[float, float, float]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    flight_space = payload.get("flight_space") if isinstance(payload, dict) else None
    if not isinstance(flight_space, dict):
        raise ValueError("flight-space audit has no flight_space object")
    volume = float(flight_space["free_flight_volume_m3"])
    origin = _point(flight_space["origin_center_m"], "flight_space.origin_center_m")
    if not math.isfinite(volume) or volume <= 0.0:
        raise ValueError("free-flight volume denominator must be positive")
    return volume, origin


def _load_collision_mesh(usd_path: Path) -> Any:
    import numpy as np
    import trimesh
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"unable to open collision USD: {usd_path}")
    cache = UsdGeom.XformCache()
    vertices: list[Any] = []
    faces: list[Any] = []
    offset = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points):
            raise ValueError(f"collision mesh has no points: {prim.GetPath()}")
        if not len(counts) or not np.all(counts == 3) or len(indices) != int(counts.sum()):
            raise ValueError(f"collision mesh is not triangulated: {prim.GetPath()}")
        transform = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        world = (np.column_stack((points, np.ones(len(points)))) @ transform)[:, :3]
        vertices.append(world)
        faces.append(indices.reshape((-1, 3)) + offset)
        offset += len(points)
    if not vertices:
        raise ValueError("collision USD contains no mesh")
    return trimesh.Trimesh(
        vertices=np.concatenate(vertices, axis=0),
        faces=np.concatenate(faces, axis=0),
        process=False,
    )


def _mesh_distances(mesh: Any, points: tuple[tuple[float, float, float], ...]) -> tuple[float, ...]:
    import numpy as np
    import trimesh

    _, distances, _ = trimesh.proximity.closest_point(mesh, np.asarray(points, dtype=np.float64))
    values = tuple(float(value) for value in distances)
    if not all(math.isfinite(value) for value in values):
        raise RuntimeError("static-mesh distance query returned a non-finite value")
    return values


def _densify(path: tuple[tuple[float, float, float], ...], step_m: float = 0.15) -> tuple[tuple[float, float, float], ...]:
    points = [path[0]]
    for left, right in zip(path[:-1], path[1:], strict=True):
        count = max(1, math.ceil(math.dist(left, right) / step_m))
        points.extend(
            tuple(left[axis] + (right[axis] - left[axis]) * index / count for axis in range(3))
            for index in range(1, count + 1)
        )
    return tuple(points)


def _check_routes(mesh: Any, candidate: PublicTeamCandidatePlan) -> dict[str, object]:
    per_agent: dict[str, dict[str, object]] = {}
    minimum = math.inf
    for route in candidate.routes:
        samples = _densify(route.route_m)
        distances = _mesh_distances(mesh, samples)
        route_minimum = min(distances)
        minimum = min(minimum, route_minimum)
        per_agent[route.agent_id] = {
            "route_length_m": route.path_length_m,
            "sample_count": len(samples),
            "minimum_static_mesh_clearance_m": route_minimum,
            "required_planned_clearance_m": PLANNED_STATIC_CLEARANCE_M,
            "admitted": route_minimum + 1.0e-12 >= PLANNED_STATIC_CLEARANCE_M,
        }
    return {
        "method": "exact_static_mesh_route_prefilter_v1",
        "minimum_static_mesh_clearance_m": minimum,
        "required_planned_clearance_m": PLANNED_STATIC_CLEARANCE_M,
        "minimum_execution_clearance_m": MINIMUM_STATIC_CLEARANCE_M,
        "admitted": all(row["admitted"] for row in per_agent.values()),
        "per_agent": per_agent,
    }


def _euler_xyz(quaternion: Any) -> tuple[Any, Any, Any]:
    import torch

    normalized = quaternion / torch.clamp(torch.linalg.norm(quaternion, dim=1, keepdim=True), min=1.0e-8)
    w, x, y, z = normalized.unbind(dim=1)
    roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = torch.asin(torch.clamp(2.0 * (w * y - z * x), min=-1.0, max=1.0))
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def _largest_scale(baseline: Any, delta: Any) -> Any:
    import torch

    limits = torch.full_like(delta, float("inf"))
    limits = torch.where(delta > 1.0e-8, (MAX_THRUST_PER_ROTOR_N - baseline) / delta, limits)
    limits = torch.where(delta < -1.0e-8, baseline / (-delta), limits)
    return torch.clamp(torch.amin(limits, dim=1, keepdim=True), min=0.0, max=1.0)


def _bounded_thrust(robot: Any, targets: Any) -> Any:
    import torch

    position = robot.data.root_pos_w
    velocity = robot.data.root_lin_vel_w
    roll, pitch, yaw = _euler_xyz(robot.data.root_quat_w)
    angular_velocity = robot.data.root_ang_vel_b
    error = targets[:, :2] - position[:, :2]
    distance = torch.linalg.norm(error, dim=1, keepdim=True)
    direction = error / torch.clamp(distance, min=1.0e-6)
    desired_xy = direction * torch.clamp(0.40 * distance, min=0.0, max=2.0)
    desired_z = torch.clamp(targets[:, 2] - position[:, 2], min=-1.2, max=1.2)
    desired_velocity = torch.cat((desired_xy, desired_z.reshape(-1, 1)), dim=1)
    speed = torch.linalg.norm(desired_velocity, dim=1, keepdim=True)
    desired_velocity = desired_velocity * torch.clamp(2.0 / torch.clamp(speed, min=1.0e-6), max=1.0)
    desired_acc_xy = 1.2 * (desired_velocity[:, :2] - velocity[:, :2])
    cosine, sine = torch.cos(yaw), torch.sin(yaw)
    desired_pitch = torch.clamp((cosine * desired_acc_xy[:, 0] + sine * desired_acc_xy[:, 1]) / 9.81, -0.25, 0.25)
    desired_roll = torch.clamp(-(-sine * desired_acc_xy[:, 0] + cosine * desired_acc_xy[:, 1]) / 9.81, -0.25, 0.25)
    wrench = torch.zeros((int(robot.num_instances), 4), device=robot.device)
    wrench[:, 0] = torch.clamp(
        HOVER_THRUST_PER_ROTOR_N * float(robot.num_thrusters)
        + 0.20 * (desired_velocity[:, 2] - velocity[:, 2]),
        min=0.0,
        max=MAX_THRUST_PER_ROTOR_N * float(robot.num_thrusters),
    )
    wrench[:, 1] = 0.017 * (desired_roll - roll) - 0.0065 * angular_velocity[:, 0]
    wrench[:, 2] = 0.017 * (desired_pitch - pitch) - 0.0065 * angular_velocity[:, 1]
    allocation = robot.allocation_matrix[[2, 3, 4, 5], :].to(device=robot.device)
    collective_wrench = torch.zeros_like(wrench)
    collective_wrench[:, 0] = wrench[:, 0]
    collective = torch.linalg.solve(allocation, collective_wrench.T).T
    # Solve the full wrench first, then scale attitude components so no rotor
    # can exceed the frozen CF2X actuator bound.
    full = torch.linalg.solve(allocation, wrench.T).T
    delta = full - collective
    thrust = collective + _largest_scale(collective, delta) * delta
    if not bool(torch.isfinite(thrust).all().item()):
        raise RuntimeError("CF2X thrust allocator returned a non-finite command")
    return torch.clamp(thrust, min=0.0, max=MAX_THRUST_PER_ROTOR_N)


def _energy_increment(thrust_row: list[float], dt_s: float) -> float:
    area = math.pi * ROTOR_RADIUS_M**2
    denominator = math.sqrt(2.0 * AIR_DENSITY_KG_M3 * area)
    return sum(max(0.0, value) ** 1.5 / denominator * dt_s for value in thrust_row)


def _multirotor_cfg(robot_asset: Path, dt_s: float) -> Any:
    import isaaclab.sim as sim_utils
    from isaaclab_contrib.actuators import ThrusterCfg
    from isaaclab_contrib.assets import MultirotorCfg

    arm, yaw_ratio = 0.046, 0.006
    allocation = [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        [-arm, arm, arm, -arm],
        [-arm, -arm, arm, arm],
        [yaw_ratio, -yaw_ratio, yaw_ratio, -yaw_ratio],
    ]
    return MultirotorCfg(
        prim_path="/World/P07Agents/Env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(robot_asset),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                linear_damping=0.02,
                angular_damping=0.02,
                max_linear_velocity=6.0,
                max_angular_velocity=12.0,
                max_depenetration_velocity=1.0,
                enable_gyroscopic_forces=True,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=2,
            ),
            copy_from_source=False,
        ),
        init_state=MultirotorCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
            lin_vel=(0.0, 0.0, 0.0),
            ang_vel=(0.0, 0.0, 0.0),
            rps={name: 0.0 for name in THRUSTER_NAMES},
        ),
        actuators={
            "thrusters": ThrusterCfg(
                dt=dt_s,
                thrust_range=(0.0, MAX_THRUST_PER_ROTOR_N),
                max_thrust_rate=100000.0,
                thrust_const_range=(1.0e-6, 1.0e-6),
                tau_inc_range=(0.04, 0.06),
                tau_dec_range=(0.02, 0.03),
                torque_to_thrust_ratio=yaw_ratio,
                thruster_names_expr=list(THRUSTER_NAMES),
            )
        },
        allocation_matrix=allocation,
        rotor_directions=[1, -1, 1, -1],
    )


def _line_of_sight(scene_query: Any, left: tuple[float, float, float], right: tuple[float, float, float]) -> bool:
    distance = math.dist(left, right)
    if distance <= 1.0e-9:
        return False
    direction = tuple((right[index] - left[index]) / distance for index in range(3))
    hit = scene_query.raycast_closest(left, direction, max(1.0e-6, distance - 0.05))
    return not bool(hit.get("hit"))


def _range_update(
    scene_query: Any,
    beliefs: list[SparseVoxelBelief],
    positions: list[tuple[float, float, float]],
    timestamp_s: float,
    episode_id: str,
    observation_counter: list[int],
) -> tuple[tuple[str, ...], int, int]:
    directions = ((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0))
    ids: list[str] = []
    free_before = sum(belief.observed_free_count for belief in beliefs)
    occupied_before = sum(belief.observed_occupied_count for belief in beliefs)
    for agent_index, (belief, position) in enumerate(zip(beliefs, positions, strict=True)):
        for direction_index, direction in enumerate(directions):
            hit = scene_query.raycast_closest(position, direction, RANGE_MAX_M)
            hit_occupied = bool(hit.get("hit"))
            raw_distance = float(hit.get("distance", RANGE_MAX_M)) if hit_occupied else RANGE_MAX_M
            if not math.isfinite(raw_distance) or raw_distance < 0.0:
                raise RuntimeError("PhysX range query returned an invalid distance")
            distance = max(RANGE_MIN_HIT_M, min(RANGE_MAX_M, raw_distance))
            endpoint = tuple(position[index] + direction[index] * distance for index in range(3))
            source_id = (
                f"{episode_id}-range-{agent_index}-"
                f"{observation_counter[agent_index]:05d}-{direction_index}"
            )
            belief.integrate_ray(
                PublicRangeRayReceipt(
                    source_id,
                    f"uav{agent_index}",
                    timestamp_s,
                    position,
                    endpoint,
                    hit_occupied,
                )
            )
            ids.append(source_id)
        observation_counter[agent_index] += 1
    free_after = sum(belief.observed_free_count for belief in beliefs)
    occupied_after = sum(belief.observed_occupied_count for belief in beliefs)
    return tuple(ids), max(0, free_after - free_before), max(0, occupied_after - occupied_before)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--episode-id", required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--collision-usd", type=Path, required=True)
    parser.add_argument("--flight-space-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strategy", choices=("random_public_candidate", "auction_cost_utility", "fixed_altitude"), required=True)
    parser.add_argument("--cf2x-usd", type=Path, default=DRONE_USD)
    parser.add_argument("--physics-dt-s", type=float, default=1.0 / 120.0)
    parser.add_argument("--arrival-tolerance-m", type=float, default=0.10)
    parser.add_argument("--range-resolution-m", type=float, default=0.25)
    parser.add_argument("--communication-range-m", type=float, default=10.0)
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


def main(args: argparse.Namespace, simulation_app: Any) -> int:
    import omni.physx
    import omni.usd
    import torch
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab_contrib.assets import Multirotor
    from pxr import Gf, UsdGeom

    if args.physics_dt_s <= 0.0 or args.arrival_tolerance_m <= 0.0 or args.range_resolution_m <= 0.0:
        raise ValueError("physics dt, arrival tolerance and range resolution must be positive")
    plan = _load_plan(args.plan.expanduser().resolve(), args.scene_id, args.episode_id)
    selected, selection = select_public_candidate(plan, args.strategy)
    true_volume_m3, belief_origin = _load_free_volume(args.flight_space_audit.expanduser().resolve())
    mesh = _load_collision_mesh(args.collision_usd.expanduser().resolve())
    route_audit = _check_routes(mesh, selected)
    if route_audit["admitted"] is not True:
        _write_new(
            args.output.expanduser().resolve(),
            {
                "schema_version": "hm3d-p07-camera-free-exploration-execution-v1",
                "status": "P07_ROUTE_PREFLIGHT_FAILED",
                "synthetic": False,
                "formal_result": False,
                "scene_id": args.scene_id,
                "episode_id": args.episode_id,
                "strategy": args.strategy,
                "public_plan_sha256": plan.digest,
                "selected_candidate_sha256": selected.digest,
                "route_admission": route_audit,
                "failure_denominator_complete": True,
                "failure_code": "STATIC_ROUTE_CLEARANCE_BELOW_PLANNED_MARGIN",
            },
        )
        print(json.dumps({"status": "P07_ROUTE_PREFLIGHT_FAILED", "output": str(args.output.resolve()), "route_admission": route_audit}, sort_keys=True))
        return 2

    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    collision_root = UsdGeom.Xform.Define(stage, "/World/HM3DCollision")
    collision_root.GetPrim().GetReferences().AddReference(str(args.collision_usd.expanduser().resolve()))
    starts = plan.initial_positions_m
    for index, position in enumerate(starts):
        environment = UsdGeom.Xform.Define(stage, f"/World/P07Agents/Env_{index}")
        environment.AddTranslateOp().Set(Gf.Vec3d(*position))
    for _ in range(12):
        simulation_app.update()
    sim = SimulationContext(SimulationCfg(dt=args.physics_dt_s, device=args.device, enable_scene_query_support=True))
    scene_query = omni.physx.get_physx_scene_query_interface()
    robot = Multirotor(_multirotor_cfg(args.cf2x_usd.expanduser().resolve(), args.physics_dt_s))
    contact = ContactSensor(
        ContactSensorCfg(
            prim_path="/World/P07Agents/Env_.*/Robot/.*",
            track_pose=False,
            track_air_time=True,
            force_threshold=CONTACT_HARD_FAIL_N,
            history_length=1,
            debug_vis=False,
        )
    )
    sim.reset()
    robot.update(float(sim.cfg.dt))
    contact.update(float(sim.cfg.dt), force_recompute=True)
    root_pose = torch.tensor([[*position, 1.0, 0.0, 0.0, 0.0] for position in starts], device=robot.device, dtype=torch.float32)
    robot.reset()
    robot.write_root_pose_to_sim(root_pose)
    robot.write_root_velocity_to_sim(torch.zeros((len(starts), 6), device=robot.device))
    robot.write_data_to_sim()
    sim.forward()
    robot.update(float(sim.cfg.dt))
    contact.update(float(sim.cfg.dt), force_recompute=True)

    routes = {route.agent_id: route.route_m for route in selected.routes}
    traces = [[route[0]] for route in (routes[f"uav{index}"] for index in range(len(starts)))]
    energies = [0.0 for _ in starts]
    collision_flags = [False for _ in starts]
    oob_flags = [False for _ in starts]
    aborted = [False for _ in starts]
    reached = [1 for _ in starts]
    frame_counter = [0 for _ in starts]
    beliefs = [SparseVoxelBelief(args.scene_id, f"uav{index}", args.range_resolution_m, origin_m=belief_origin) for index in range(len(starts))]
    global_belief = SparseVoxelBelief(args.scene_id, "team", args.range_resolution_m, origin_m=belief_origin)
    observation_ids: list[str] = []
    metric_samples = [ExplorationMetricSample(0.0, 0.0, true_volume_m3, 0.0)]
    queue = RelayMessageQueue(tuple(f"uav{index}" for index in range(len(starts))), 0.05, 0.02, 0.0)
    last_range_s = -1.0 / RANGE_UPDATE_HZ
    start_wall = time.perf_counter()
    max_steps = max(1, math.ceil(plan.decision_duration_s / args.physics_dt_s))
    for step in range(1, max_steps + 1):
        positions = [tuple(float(value) for value in row) for row in robot.data.root_pos_w.detach().cpu().tolist()]
        targets = []
        for index in range(len(starts)):
            path = routes[f"uav{index}"]
            if aborted[index] or reached[index] >= len(path):
                targets.append(path[-1])
            else:
                targets.append(path[reached[index]])
        thrust = _bounded_thrust(robot, torch.tensor(targets, device=robot.device, dtype=torch.float32))
        robot.set_thrust_target(thrust)
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(float(sim.cfg.dt))
        contact.update(float(sim.cfg.dt), force_recompute=True)
        timestamp = step * args.physics_dt_s
        positions = [tuple(float(value) for value in row) for row in robot.data.root_pos_w.detach().cpu().tolist()]
        contact_forces = torch.linalg.norm(contact.data.net_forces_w, dim=-1).max(dim=1).values
        thrust_rows = thrust.detach().cpu().tolist()
        for index, position in enumerate(positions):
            traces[index].append(position)
            energies[index] += _energy_increment(thrust_rows[index], args.physics_dt_s)
            collision = float(contact_forces[index].item()) > CONTACT_HARD_FAIL_N
            out_of_bounds = any(abs(position[axis]) > 10000.0 for axis in range(3))
            collision_flags[index] |= collision
            oob_flags[index] |= out_of_bounds
            if collision or out_of_bounds:
                aborted[index] = True
            if not aborted[index] and reached[index] < len(routes[f"uav{index}"]) and math.dist(position, routes[f"uav{index}"][reached[index]]) <= args.arrival_tolerance_m and float(torch.linalg.norm(robot.data.root_lin_vel_w[index]).item()) <= 0.30:
                reached[index] += 1
        if timestamp - last_range_s + 1.0e-12 >= 1.0 / RANGE_UPDATE_HZ:
            ids, _, _ = _range_update(scene_query, beliefs, positions, timestamp, args.episode_id, frame_counter)
            observation_ids.extend(ids)
            for belief in beliefs:
                global_belief.merge_public(belief)
            for observation_id in ids:
                sender_number = observation_id.split("-range-", 1)[1].split("-", 1)[0]
                queue.publish(RelayMessage(
                    message_id=f"map-{observation_id}",
                    sender_id=f"uav{int(sender_number)}",
                    source_timestamp_s=timestamp,
                    payload_digest=canonical_sha256({"observation_id": observation_id}),
                    time_to_live_s=0.5,
                ))
            graph = build_range_los_relay_graph(
                positions,
                maximum_range_m=args.communication_range_m,
                line_of_sight_clear=lambda left, right: _line_of_sight(scene_query, left, right),
            )
            queue.advance(timestamp_s=timestamp, graph=graph)
            free_volume = global_belief.observed_free_count * args.range_resolution_m**3
            metric_samples.append(ExplorationMetricSample(timestamp, min(true_volume_m3, free_volume), true_volume_m3, free_volume))
            last_range_s = timestamp
        if all(aborted[index] or reached[index] >= len(routes[f"uav{index}"]) for index in range(len(starts))):
            break
    queue.finalize_episode(timestamp_s=min(plan.decision_duration_s, max_steps * args.physics_dt_s))
    end_timestamp = min(plan.decision_duration_s, max_steps * args.physics_dt_s)
    if metric_samples[-1].timestamp_s < end_timestamp:
        free_volume = global_belief.observed_free_count * args.range_resolution_m**3
        metric_samples.append(ExplorationMetricSample(end_timestamp, min(true_volume_m3, free_volume), true_volume_m3, free_volume))
    report = score_exploration_episode(
        episode_id=args.episode_id,
        samples=tuple(metric_samples),
        horizon_s=plan.decision_duration_s,
        collision_count=sum(collision_flags),
        energy_j=sum(energies),
        delivered_messages=sum(row.status == "DELIVERED" for row in queue.outcomes),
        attempted_messages=len(queue.outcomes) + queue.pending_recipient_count,
    )
    receipt = ExplorationExecutionReceipt(
        receipt_id=f"{args.episode_id}-receipt-{uuid.uuid4().hex}",
        episode_id=args.episode_id,
        decision_id=f"{args.episode_id}-decision-0",
        candidate_sha256=selected.digest,
        started_timestamp_s=0.0,
        ended_timestamp_s=max(end_timestamp, args.physics_dt_s),
        agent_outcomes=tuple(
            AgentExecutionOutcome(
                agent_id=f"uav{index}",
                applied_trajectory_m=tuple(traces[index]),
                distance_m=sum(math.dist(left, right) for left, right in zip(traces[index][:-1], traces[index][1:], strict=True)),
                energy_j=energies[index],
                collision_count=int(collision_flags[index]),
                guard_interventions=0,
                aborted=aborted[index],
            )
            for index in range(len(starts))
        ),
        observation_ids=tuple(observation_ids),
        delivered_message_ids=tuple(row.message_id for row in queue.outcomes if row.status == "DELIVERED"),
        observed_free_delta=global_belief.observed_free_count,
        observed_occupied_delta=global_belief.observed_occupied_count,
        realised_descriptor=(
            min(1.0, global_belief.observed_free_count * args.range_resolution_m**3 / true_volume_m3),
            sum(1 for value in collision_flags if value) / len(starts),
            len(set(round(position[2] / max(args.range_resolution_m, 1.0), 3) for position in positions)) / max(1, len(starts)),
        ),
        unrecoverable_failure=any(collision_flags) or any(oob_flags),
    )
    payload = {
        "schema_version": "hm3d-p07-camera-free-exploration-execution-v1",
        "status": "P07_EXPLORATION_EXECUTION_COMPLETE",
        "synthetic": False,
        "formal_result": False,
        "scene_id": args.scene_id,
        "episode_id": args.episode_id,
        "strategy": args.strategy,
        "sensor_profile": {
            "mode": "sparse_range_3d",
            "rgb_enabled": False,
            "depth_enabled": False,
            "range_enabled": True,
            "update_hz": RANGE_UPDATE_HZ,
            "source_observation_id": True,
        },
        "public_plan_sha256": plan.digest,
        "selected_candidate_sha256": selected.digest,
        "selection": selection,
        "collision_usd_sha256": _sha256(args.collision_usd.expanduser().resolve()),
        "cf2x_usd_sha256": _sha256(args.cf2x_usd.expanduser().resolve()),
        "flight_space_audit_sha256": _sha256(args.flight_space_audit.expanduser().resolve()),
        "route_admission": route_audit,
        "metric_report": report.to_dict(),
        "execution_receipt": receipt.to_dict(),
        "communication": {
            "outcome_count": len(queue.outcomes),
            "delivered_count": sum(row.status == "DELIVERED" for row in queue.outcomes),
            "expired_count": sum(row.status == "EXPIRED" for row in queue.outcomes),
            "dropped_count": sum(row.status == "DROPPED" for row in queue.outcomes),
        },
        "runtime": {
            "runner_version": RUNNER_VERSION,
            "physics_dt_s": args.physics_dt_s,
            "physics_steps": len(traces[0]) - 1,
            "wall_clock_s": time.perf_counter() - start_wall,
            "failure_denominator_complete": True,
            "unmanned_camera_render_count": 0,
        },
    }
    payload["runtime_record_sha256"] = canonical_sha256(payload)
    _write_new(args.output.expanduser().resolve(), payload)
    print(json.dumps({"status": payload["status"], "output": str(args.output.resolve()), "auc": report.explored_free_flight_volume_auc_time}, sort_keys=True))
    return 0


def _entrypoint() -> int:
    args = parse_args()
    for path in (args.plan, args.collision_usd, args.flight_space_audit, args.cf2x_usd):
        if not path.expanduser().resolve().is_file():
            raise FileNotFoundError(path)
    if args.output.expanduser().resolve().exists():
        raise FileExistsError(args.output)
    try:
        app = AppLauncher(args)
        code = main(args, app.app)
    except Exception as exc:
        output = args.output.expanduser().resolve()
        if not output.exists():
            _write_new(
                output,
                {
                    "schema_version": "hm3d-p07-camera-free-exploration-execution-v1",
                    "status": "P07_RUNTIME_FAILED",
                    "synthetic": False,
                    "formal_result": False,
                    "scene_id": args.scene_id,
                    "episode_id": args.episode_id,
                    "strategy": args.strategy,
                    "failure_code": "ISAAC_RUNTIME_EXCEPTION",
                    "failure_type": type(exc).__name__,
                    "failure_message": str(exc),
                    "failure_denominator_complete": True,
                    "sensor_profile": {
                        "mode": "sparse_range_3d",
                        "rgb_enabled": False,
                        "depth_enabled": False,
                        "range_enabled": True,
                    },
                    "runtime": {
                        "runner_version": RUNNER_VERSION,
                        "unmanned_camera_render_count": 0,
                    },
                },
            )
        raise
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    raise SystemExit(_entrypoint())
