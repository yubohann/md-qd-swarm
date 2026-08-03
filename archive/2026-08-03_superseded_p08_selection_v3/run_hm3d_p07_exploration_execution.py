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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.adapters.hm3d_baselines import (  # noqa: E402
    candidate_intent_from_public_paths,
)
from aerocity_method.adapters.hm3d_execution import (  # noqa: E402
    FragmentExecutionSample,
    HM3DExecutionLedger,
    execute_hm3d_manifest,
)
from aerocity_method.contracts.exploration import (  # noqa: E402
    AgentExecutionOutcome,
    ExplorationExecutionReceipt,
)
from aerocity_method.contracts.io import canonical_sha256, write_json_atomic  # noqa: E402
from aerocity_method.contracts.models import (  # noqa: E402
    CandidateFragmentManifest,
    FragmentInstance,
    FragmentTypeSignature,
    PublicMethodContext,
)
from aerocity_method.evaluation.hm3d_asset_provenance import (  # noqa: E402
    build_hm3d_asset_provenance,
)
from aerocity_method.evaluation.hm3d_exploration_metrics import (  # noqa: E402
    ExplorationMetricSample,
    score_exploration_episode,
)
from aerocity_method.evaluation.hm3d_exploration_plan import (  # noqa: E402
    PublicExplorationExecutionPlan,
    PublicTeamCandidatePlan,
    select_public_candidate,
)
from aerocity_method.evaluation.hm3d_p08_qd_selection import (  # noqa: E402
    P08QDSelectionArtifact,
    selection_artifact_from_dict,
)
from aerocity_method.evaluation.hm3d_safety import (  # noqa: E402
    required_segment_sample_clearance_m,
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
from aerocity_method.runtime.hm3d_realised_qd import (  # noqa: E402
    public_free_footprint_from_range_receipts,
    realised_descriptor_from_public_receipts,
)
from aerocity_method.runtime.tokens import authorize_manifest  # noqa: E402

DRONE_USD = ROOT.parents[1] / "assets" / "new" / "cf2x.usd"
HOVER_THRUST_PER_ROTOR_N = 0.06935
MAX_THRUST_PER_ROTOR_N = 0.18
CONTACT_HARD_FAIL_N = 0.01
MINIMUM_STATIC_CLEARANCE_M = 0.30
PLANNED_STATIC_CLEARANCE_M = 0.45
ROUTE_PREFLIGHT_SAMPLE_SPACING_M = 0.15
HORIZONTAL_APPROACH_SPEED_GAIN_MPS_PER_M = 0.40
MAX_DESIRED_SPEED_MPS = 2.0
WAYPOINT_SETTLE_SPEED_MPS = 0.30
TRACKING_CLEARANCE_MARGIN_M = 0.15
ROTOR_RADIUS_M = 0.0225
AIR_DENSITY_KG_M3 = 1.225
THRUSTER_NAMES = ("m1_prop", "m2_prop", "m3_prop", "m4_prop")
RANGE_MAX_M = 20.0
RANGE_MIN_HIT_M = 1.0e-3
RANGE_UPDATE_HZ = 10.0
RUNNER_VERSION = "hm3d-p07-camera-free-cf2x-exploration-v3"


@dataclass(frozen=True, slots=True)
class _LiveFragmentBackend:
    """Capture fragment receipts from the same live PhysX execution trace."""

    traces: dict[str, tuple[tuple[float, float, float], ...]]
    energies: dict[str, float]
    clearances: dict[str, float]
    collisions: dict[str, bool]
    out_of_bounds: dict[str, bool]
    backend_id: str = "isaac-physx-cf2x-live-fragment-capture"
    evidence_class: str = "real_isaac_physx_cf2x"

    def execute_manifest(self, manifest: CandidateFragmentManifest, token: Any) -> tuple[FragmentExecutionSample, ...]:
        del token
        samples = []
        for fragment in manifest.fragments:
            trace = self.traces[fragment.agent_id]
            collision = self.collisions[fragment.agent_id]
            out_of_bounds = self.out_of_bounds[fragment.agent_id]
            samples.append(
                FragmentExecutionSample(
                    planned_fragment_hash=fragment.digest,
                    executed=True,
                    actual_start_s=fragment.planned_start,
                    actual_end_s=fragment.planned_end,
                    command_path_m=fragment.path,
                    actual_path_m=trace,
                    execution_trace_hash=canonical_sha256(
                        {"agent_id": fragment.agent_id, "trace": trace}
                    ),
                    collision=collision,
                    out_of_bounds=out_of_bounds,
                    minimum_clearance_m=self.clearances[fragment.agent_id],
                    energy_used_j=self.energies[fragment.agent_id],
                    # The P07 loop does not retain a per-physics-step link
                    # certificate.  Keep the replay label conservative.
                    communication_connected_at_every_executed_step=False,
                    failure_reason=("collision" if collision else "out_of_bounds" if out_of_bounds else ""),
                )
            )
        return tuple(samples)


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


def _minimum_mesh_distance_chunked(
    mesh: Any,
    points: list[tuple[float, float, float]],
    *,
    chunk_size: int = 32,
) -> float:
    """Bound mesh-query memory without changing the audited trace samples."""

    if chunk_size < 1:
        raise ValueError("mesh-query chunk size must be positive")
    if not points:
        raise ValueError("actual CF2X trace has no physics samples")
    minimum = math.inf
    for start in range(0, len(points), chunk_size):
        minimum = min(
            minimum,
            min(_mesh_distances(mesh, tuple(points[start : start + chunk_size]))),
        )
    return minimum


def _densify(
    path: tuple[tuple[float, float, float], ...],
    step_m: float = ROUTE_PREFLIGHT_SAMPLE_SPACING_M,
) -> tuple[tuple[float, float, float], ...]:
    points = [path[0]]
    for left, right in zip(path[:-1], path[1:], strict=True):
        count = max(1, math.ceil(math.dist(left, right) / step_m))
        points.extend(
            tuple(left[axis] + (right[axis] - left[axis]) * index / count for axis in range(3))
            for index in range(1, count + 1)
        )
    return tuple(points)


def _check_routes(mesh: Any, candidate: PublicTeamCandidatePlan) -> dict[str, object]:
    sample_clearance = required_segment_sample_clearance_m(
        PLANNED_STATIC_CLEARANCE_M,
        ROUTE_PREFLIGHT_SAMPLE_SPACING_M,
    )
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
            "required_sample_clearance_m": sample_clearance,
            "sample_spacing_m": ROUTE_PREFLIGHT_SAMPLE_SPACING_M,
            "admitted": route_minimum + 1.0e-12 >= sample_clearance,
        }
    return {
        "method": "exact_static_mesh_route_prefilter_v1",
        "minimum_static_mesh_clearance_m": minimum,
        "required_planned_clearance_m": PLANNED_STATIC_CLEARANCE_M,
        "required_sample_clearance_m": sample_clearance,
        "sample_spacing_m": ROUTE_PREFLIGHT_SAMPLE_SPACING_M,
        "minimum_execution_clearance_m": MINIMUM_STATIC_CLEARANCE_M,
        "admitted": all(row["admitted"] for row in per_agent.values()),
        "per_agent": per_agent,
    }


def _check_actual_trace_clearance(
    mesh: Any,
    traces: list[list[tuple[float, float, float]]],
) -> dict[str, object]:
    """Audit every recorded physics root pose against the collision mesh.

    At the frozen 120 Hz integration rate and 6 m/s velocity limit, adjacent
    root samples are at most 0.05 m apart.  This is therefore tighter than the
    route preflight sampling spacing.  The result is execution evidence, not a
    planner feature and not an archive descriptor.
    """

    per_agent: dict[str, dict[str, object]] = {}
    minimum = math.inf
    for index, trace in enumerate(traces):
        if len(trace) < 2:
            raise ValueError("actual CF2X trace has too few physics samples")
        trace_minimum = _minimum_mesh_distance_chunked(mesh, trace)
        minimum = min(minimum, trace_minimum)
        per_agent[f"uav{index}"] = {
            "physics_trace_sample_count": len(trace),
            "minimum_static_mesh_clearance_m": trace_minimum,
            "static_clearance_contract_required_m": MINIMUM_STATIC_CLEARANCE_M,
            "static_clearance_contract_violation": (
                trace_minimum + 1.0e-12 < MINIMUM_STATIC_CLEARANCE_M
            ),
        }
    return {
        "method": "physics_step_exact_static_mesh_trace_v1",
        "scope": "actual_cf2x_root_pose_trace",
        "minimum_static_mesh_clearance_m": minimum,
        "static_clearance_contract_required_m": MINIMUM_STATIC_CLEARANCE_M,
        "static_clearance_contract_passed": all(
            row["static_clearance_contract_violation"] is False
            for row in per_agent.values()
        ),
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
    desired_xy = direction * torch.clamp(
        HORIZONTAL_APPROACH_SPEED_GAIN_MPS_PER_M * distance,
        min=0.0,
        max=MAX_DESIRED_SPEED_MPS,
    )
    desired_z = torch.clamp(targets[:, 2] - position[:, 2], min=-1.2, max=1.2)
    desired_velocity = torch.cat((desired_xy, desired_z.reshape(-1, 1)), dim=1)
    speed = torch.linalg.norm(desired_velocity, dim=1, keepdim=True)
    desired_velocity = desired_velocity * torch.clamp(
        MAX_DESIRED_SPEED_MPS / torch.clamp(speed, min=1.0e-6), max=1.0
    )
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
) -> tuple[tuple[str, ...], int, int, tuple[PublicRangeRayReceipt, ...]]:
    directions = ((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0))
    ids: list[str] = []
    receipts: list[PublicRangeRayReceipt] = []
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
            receipt = PublicRangeRayReceipt(
                source_id,
                f"uav{agent_index}",
                timestamp_s,
                position,
                endpoint,
                hit_occupied,
            )
            belief.integrate_ray(receipt)
            ids.append(source_id)
            receipts.append(receipt)
        observation_counter[agent_index] += 1
    free_after = sum(belief.observed_free_count for belief in beliefs)
    occupied_after = sum(belief.observed_occupied_count for belief in beliefs)
    return (
        tuple(ids),
        max(0, free_after - free_before),
        max(0, occupied_after - occupied_before),
        tuple(receipts),
    )


def _capture_live_fragment_ledger(
    plan: PublicExplorationExecutionPlan,
    selected: PublicTeamCandidatePlan,
    receipt: ExplorationExecutionReceipt,
    traces: list[list[tuple[float, float, float]]],
    energies: list[float],
    collision_flags: list[bool],
    oob_flags: list[bool],
    trace_audit: dict[str, object],
) -> HM3DExecutionLedger:
    """Bind the already-running CF2X traces to authorized transit fragments."""

    decision_id = receipt.decision_id
    context = PublicMethodContext(
        context_id=f"{plan.episode_id}-public-context",
        episode_id=plan.episode_id,
        decision_id=decision_id,
        agent_features=tuple(
            (route.agent_id, tuple(float(value) for value in route.route_m[0]))
            for route in selected.routes
        ),
        public_features=(
            ("sensor_profile", "sparse_range_3d"),
            ("decision_duration_s", plan.decision_duration_s),
        ),
        budget=(("planner_calls_remaining", 1.0),),
    )
    fragments = tuple(
        FragmentInstance(
            instance_fragment_id=f"{plan.episode_id}-{route.agent_id}-transit",
            type_signature=FragmentTypeSignature(
                "transit",
                (("mode", "geometry-search"), ("sensor_profile", "sparse_range_3d")),
            ),
            episode_id=plan.episode_id,
            decision_id=decision_id,
            agent_id=route.agent_id,
            planned_start=0.0,
            planned_end=plan.decision_duration_s,
            path=route.route_m,
            pose_mode="transit",
            context_bucket="hm3d-sparse-range",
        )
        for route in selected.routes
    )
    manifest = CandidateFragmentManifest(
        candidate_id=f"{selected.candidate_id}-live-fragments",
        context_hash=context.digest,
        fragments=fragments,
        planned_descriptor=candidate_intent_from_public_paths(
            tuple(route.route_m for route in selected.routes)
        ),
        feasible=True,
        quality_hint=selected.expected_free_gain_m3,
        cost_hint=selected.energy_hint_j,
        source="p07-live-isaac-fragment-capture",
    )
    token = authorize_manifest(
        context,
        (manifest,),
        (True,),
        0,
        token_id=f"{plan.episode_id}-fragment-token",
        issued_at=0.0,
        duration=plan.decision_duration_s,
    )
    per_agent_audit = trace_audit.get("per_agent", {})
    if not isinstance(per_agent_audit, dict):
        raise ValueError("trace audit is missing per-agent clearance evidence")
    traces_by_agent = {
        route.agent_id: tuple(traces[index])
        for index, route in enumerate(selected.routes)
    }
    energies_by_agent = {
        route.agent_id: energies[index] for index, route in enumerate(selected.routes)
    }
    collisions_by_agent = {
        route.agent_id: collision_flags[index] for index, route in enumerate(selected.routes)
    }
    oob_by_agent = {
        route.agent_id: oob_flags[index] for index, route in enumerate(selected.routes)
    }
    clearances_by_agent = {
        route.agent_id: float(per_agent_audit[route.agent_id]["minimum_static_mesh_clearance_m"])
        for route in selected.routes
        if isinstance(per_agent_audit.get(route.agent_id), dict)
    }
    if set(clearances_by_agent) != set(traces_by_agent):
        raise ValueError("trace audit and live traces cover different agents")
    backend = _LiveFragmentBackend(
        traces=traces_by_agent,
        energies=energies_by_agent,
        clearances=clearances_by_agent,
        collisions=collisions_by_agent,
        out_of_bounds=oob_by_agent,
    )
    return execute_hm3d_manifest(manifest, token, backend)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--episode-id", required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--collision-usd", type=Path, required=True)
    parser.add_argument(
        "--collision-conversion-manifest",
        type=Path,
        required=True,
        help="Immutable HM3D collision conversion manifest declaring the official asset split.",
    )
    parser.add_argument(
        "--collision-derivative-manifest",
        type=Path,
        help="Required when --collision-usd is a derived collision representation.",
    )
    parser.add_argument("--flight-space-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--strategy",
        choices=(
            "random_public_candidate",
            "auction_cost_utility",
            "fixed_altitude",
            "no_qd",
            "planned_qd",
            "realised_qd",
        ),
        required=True,
    )
    parser.add_argument(
        "--p08-selection-artifact",
        type=Path,
        help=(
            "Immutable selection artifact for no-QD/planned-QD/realised-QD P08 branches. "
            "The artifact binds the branch to a common candidate pool and train-only receipt history."
        ),
    )
    parser.add_argument("--cf2x-usd", type=Path, default=DRONE_USD)
    parser.add_argument("--physics-dt-s", type=float, default=1.0 / 120.0)
    parser.add_argument("--arrival-tolerance-m", type=float, default=0.10)
    parser.add_argument("--range-resolution-m", type=float, default=0.25)
    parser.add_argument("--communication-range-m", type=float, default=10.0)
    parser.add_argument(
        "--transit-execution-deadline-s",
        type=float,
        help=(
            "Optional physical transit deadline for a calibration-only timeout "
            "probe. Sparse-range sensing still continues to the plan horizon."
        ),
    )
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
    asset_provenance = build_hm3d_asset_provenance(
        scene_id=args.scene_id,
        collision_usd=args.collision_usd,
        collision_conversion_manifest=args.collision_conversion_manifest,
        collision_derivative_manifest=args.collision_derivative_manifest,
        flight_space_audit=args.flight_space_audit,
    )
    transit_deadline_s = (
        plan.decision_duration_s
        if args.transit_execution_deadline_s is None
        else float(args.transit_execution_deadline_s)
    )
    if not 0.0 < transit_deadline_s <= plan.decision_duration_s:
        raise ValueError("transit execution deadline must lie in (0, decision_duration_s]")
    calibration_only_timeout_probe = transit_deadline_s + 1.0e-12 < plan.decision_duration_s
    p08_artifact: P08QDSelectionArtifact | None = None
    if args.p08_selection_artifact is not None:
        artifact_payload = json.loads(
            args.p08_selection_artifact.expanduser().resolve().read_text(encoding="utf-8")
        )
        if not isinstance(artifact_payload, dict):
            raise ValueError("P08 selection artifact must contain an object")
        p08_artifact = selection_artifact_from_dict(
            artifact_payload,
            plan=plan,
            strategy=args.strategy,
        )
        selected = next(
            candidate
            for candidate in plan.candidates
            if candidate.candidate_id == p08_artifact.selected_candidate_id
        )
        selection = dict(p08_artifact.selection)
        selection["selection_artifact_sha256"] = artifact_payload["selection_artifact_sha256"]
        contract = p08_artifact.pair_contract
        if asset_provenance["asset_split"] != contract.selection_partition:
            raise ValueError(
                "P08 selection partition does not match the official HM3D split bound to runtime assets"
            )
        if (
            not math.isclose(contract.action_budget_s, plan.decision_duration_s, abs_tol=1.0e-12)
            or not math.isclose(contract.physics_dt_s, args.physics_dt_s, abs_tol=1.0e-12)
            or contract.candidate_limit != len(plan.candidates)
        ):
            raise ValueError("P08 selection artifact conflicts with the frozen execution plan")
        expected_sensor_profile = {
            "mode": "sparse_range_3d",
            "rgb_enabled": False,
            "depth_enabled": False,
            "range_enabled": True,
            "update_hz": RANGE_UPDATE_HZ,
            "source_observation_id": True,
        }
        if canonical_sha256(expected_sensor_profile) != contract.sensor_profile_sha256:
            raise ValueError("P08 selection artifact conflicts with the camera-free sensor contract")
    else:
        if args.strategy in {"no_qd", "planned_qd", "realised_qd"}:
            raise ValueError("P08 QD branches require --p08-selection-artifact")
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
    transit_completed_at_s: list[float | None] = [None for _ in starts]
    transit_timed_out = [False for _ in starts]
    hold_targets: list[tuple[float, float, float] | None] = [None for _ in starts]
    frame_counter = [0 for _ in starts]
    transit_collision_flags = [False for _ in starts]
    transit_oob_flags = [False for _ in starts]
    observation_collision_flags = [False for _ in starts]
    observation_oob_flags = [False for _ in starts]
    beliefs = [SparseVoxelBelief(args.scene_id, f"uav{index}", args.range_resolution_m, origin_m=belief_origin) for index in range(len(starts))]
    global_belief = SparseVoxelBelief(args.scene_id, "team", args.range_resolution_m, origin_m=belief_origin)
    observation_ids: list[str] = []
    range_receipts: list[PublicRangeRayReceipt] = []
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
            start_timestamp = (step - 1) * args.physics_dt_s
            if (
                not aborted[index]
                and not transit_timed_out[index]
                and reached[index] < len(path)
                and start_timestamp + 1.0e-12 >= transit_deadline_s
            ):
                transit_timed_out[index] = True
                hold_targets[index] = positions[index]
            if aborted[index] or transit_timed_out[index]:
                targets.append(hold_targets[index] or positions[index])
            elif reached[index] >= len(path):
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
            was_transit_step = (
                not transit_timed_out[index]
                and reached[index] < len(routes[f"uav{index}"])
                and timestamp <= transit_deadline_s + 1.0e-12
            )
            if was_transit_step:
                transit_collision_flags[index] |= collision
                transit_oob_flags[index] |= out_of_bounds
            else:
                observation_collision_flags[index] |= collision
                observation_oob_flags[index] |= out_of_bounds
            collision_flags[index] |= collision
            oob_flags[index] |= out_of_bounds
            if collision or out_of_bounds:
                aborted[index] = True
                hold_targets[index] = position
            if (
                not aborted[index]
                and not transit_timed_out[index]
                and reached[index] < len(routes[f"uav{index}"])
                and timestamp <= transit_deadline_s + 1.0e-12
                and math.dist(position, routes[f"uav{index}"][reached[index]])
                <= args.arrival_tolerance_m
                and float(torch.linalg.norm(robot.data.root_lin_vel_w[index]).item())
                <= WAYPOINT_SETTLE_SPEED_MPS
            ):
                reached[index] += 1
                if reached[index] == len(routes[f"uav{index}"]):
                    transit_completed_at_s[index] = timestamp
        if timestamp - last_range_s + 1.0e-12 >= 1.0 / RANGE_UPDATE_HZ:
            ids, _, _, new_receipts = _range_update(
                scene_query,
                beliefs,
                positions,
                timestamp,
                args.episode_id,
                frame_counter,
            )
            observation_ids.extend(ids)
            range_receipts.extend(new_receipts)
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
        # A completed route is a hold-at-endpoint state, not an episode end.
        # Ending here used only a fraction of the frozen physical horizon and
        # then normalized coverage by the full horizon, which made the old
        # low-AUC smoke records uninterpretable.  Continue sparse range
        # sensing and communication until the common decision budget expires.
    queue.finalize_episode(timestamp_s=min(plan.decision_duration_s, max_steps * args.physics_dt_s))
    end_timestamp = min(plan.decision_duration_s, max_steps * args.physics_dt_s)
    # The route executor has consumed its frozen physical deadline.  An
    # unfinished but otherwise safe transit is a right-censored timing sample,
    # not an unexplained runner state.  This distinction is needed to keep the
    # timing model conservative without admitting collisions as speed data.
    for index in range(len(starts)):
        if (
            transit_completed_at_s[index] is None
            and not aborted[index]
            and reached[index] < len(routes[f"uav{index}"])
        ):
            transit_timed_out[index] = True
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
    realised_qd_descriptor = realised_descriptor_from_public_receipts(
        scene_id=args.scene_id,
        agent_ids=plan.agent_ids,
        applied_paths_by_agent={
            f"uav{index}": tuple(trace) for index, trace in enumerate(traces)
        },
        range_receipts=tuple(range_receipts),
        resolution_m=args.range_resolution_m,
    )
    public_new_free_footprint = public_free_footprint_from_range_receipts(
        scene_id=args.scene_id,
        agent_ids=plan.agent_ids,
        range_receipts=tuple(range_receipts),
        resolution_m=args.range_resolution_m,
    )
    selected_intent = candidate_intent_from_public_paths(
        tuple(route.route_m for route in selected.routes)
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
        realised_descriptor=realised_qd_descriptor.values,
        unrecoverable_failure=any(collision_flags) or any(oob_flags),
    )
    trace_audit = _check_actual_trace_clearance(mesh, traces)
    fragment_ledger = _capture_live_fragment_ledger(
        plan,
        selected,
        receipt,
        traces,
        energies,
        collision_flags,
        oob_flags,
        trace_audit,
    )
    trace_per_agent = trace_audit["per_agent"]
    if not isinstance(trace_per_agent, dict):
        raise RuntimeError("actual trace audit lacks per-agent entries")
    calibration_agents: list[dict[str, object]] = []
    for index, route in enumerate(selected.routes):
        trace_row = trace_per_agent.get(route.agent_id)
        if not isinstance(trace_row, dict):
            raise RuntimeError("actual trace audit and selected routes disagree")
        completed_at = transit_completed_at_s[index]
        if completed_at is not None:
            transit_failure_reason: str | None = None
        elif transit_collision_flags[index]:
            transit_failure_reason = "collision"
        elif transit_oob_flags[index]:
            transit_failure_reason = "out_of_bounds"
        elif transit_timed_out[index]:
            transit_failure_reason = "transit_timeout"
        else:
            transit_failure_reason = "transit_not_completed"
        calibration_agents.append(
            {
                "agent_id": route.agent_id,
                "command_path_m": [list(point) for point in route.route_m],
                "transit_attempted": True,
                "transit_completed": completed_at is not None,
                "transit_completed_at_s": completed_at,
                "transit_failure_reason": transit_failure_reason,
                "transit_attempt_actual_end_s": (
                    transit_deadline_s if transit_timed_out[index] else completed_at
                ),
                "transit_collision": transit_collision_flags[index],
                "transit_out_of_bounds": transit_oob_flags[index],
                "observation_collision": observation_collision_flags[index],
                "observation_out_of_bounds": observation_oob_flags[index],
                **trace_row,
            }
        )
    payload = {
        "schema_version": "hm3d-p07-camera-free-exploration-execution-v1",
        "status": "P07_EXPLORATION_EXECUTION_COMPLETE",
        "synthetic": False,
        "formal_result": False,
        "scene_id": args.scene_id,
        "episode_id": args.episode_id,
        "strategy": args.strategy,
        "fleet_size": len(starts),
        "action_budget_s": plan.decision_duration_s,
        "execution_deadline_s": transit_deadline_s,
        "calibration_only_timeout_probe": calibration_only_timeout_probe,
        "physics_dt_s": args.physics_dt_s,
        "range_resolution_m": args.range_resolution_m,
        "arrival_tolerance_m": args.arrival_tolerance_m,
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
        # A public coordinate reference is needed to rebuild the same sparse
        # voxel belief from the persisted range receipts.  It is not an ESDF,
        # mesh, or free-volume value and is never provided to the selector as
        # a hidden planning feature.
        "public_belief_origin_m": belief_origin,
        "asset_provenance": asset_provenance,
        "collision_usd_sha256": _sha256(args.collision_usd.expanduser().resolve()),
        "cf2x_usd_sha256": _sha256(args.cf2x_usd.expanduser().resolve()),
        "flight_space_audit_sha256": _sha256(args.flight_space_audit.expanduser().resolve()),
        "route_admission": route_audit,
        "actual_trace_safety": trace_audit,
        "metric_report": report.to_dict(),
        "execution_receipt": receipt.to_dict(),
        "execution_receipt_sha256": receipt.digest,
        "public_range_ray_receipts": [row.to_dict() for row in range_receipts],
        "public_range_ray_receipts_sha256": canonical_sha256(
            [row.to_dict() for row in range_receipts]
        ),
        "realised_qd_receipt": {
            "descriptor_schema_version": realised_qd_descriptor.schema_version,
            "selected_candidate_id": selected.candidate_id,
            "selected_candidate_sha256": selected.digest,
            "public_candidate_intent": list(selected_intent),
            "descriptor": realised_qd_descriptor.to_dict(),
            "execution_receipt_sha256": receipt.digest,
            "executed": True,
            "public_new_free_voxel_keys": [
                list(key) for key in sorted(public_new_free_footprint)
            ],
            "public_new_free_footprint_sha256": canonical_sha256(
                [list(key) for key in sorted(public_new_free_footprint)]
            ),
            "range_receipt_count": len(range_receipts),
            "range_receipts_sha256": canonical_sha256(
                [row.to_dict() for row in range_receipts]
            ),
            "source": "actual_cf2x_paths_and_public_sparse_range_receipts",
        },
        "fragment_execution_ledger": fragment_ledger.to_public_dict(),
        "fragment_execution_ledger_sha256": canonical_sha256(
            fragment_ledger.to_public_dict()
        ),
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
        "engineering_debug": {
            "execution": {
                "execution_deadline_s": transit_deadline_s,
                "calibration_only_timeout_probe": calibration_only_timeout_probe,
                "controller_tracking": {
                    "horizontal_approach_speed_gain_mps_per_m": (
                        HORIZONTAL_APPROACH_SPEED_GAIN_MPS_PER_M
                    ),
                    "waypoint_settle_speed_mps": WAYPOINT_SETTLE_SPEED_MPS,
                    "tracking_clearance_margin_m": TRACKING_CLEARANCE_MARGIN_M,
                },
                "static_trace_clearance": trace_audit,
                "agents": calibration_agents,
            }
        },
    }
    if p08_artifact is not None:
        contract_fields = p08_artifact.pair_contract.to_dict()
        contract_fields.pop("schema_version")
        payload.update(contract_fields)
        payload.update(
            {
                "p07_task_validity_closed": False,
                "p08_selection_artifact_sha256": selection["selection_artifact_sha256"],
                "decisions": [{"selection": selection}],
                "realised_qd": {
                    "candidate_intent_audits": [dict(p08_artifact.candidate_intent_audit)],
                    "admissions": [
                        {
                            "feasible": not receipt.unrecoverable_failure,
                            "executed": True,
                            "candidate_id": selected.candidate_id,
                            "candidate_sha256": selected.digest,
                            "execution_receipt_sha256": receipt.digest,
                            "public_candidate_intent": list(selected_intent),
                            "descriptor": realised_qd_descriptor.to_dict(),
                            "public_new_free_voxel_keys": [
                                list(key) for key in sorted(public_new_free_footprint)
                            ],
                            "public_new_free_footprint_sha256": canonical_sha256(
                                [list(key) for key in sorted(public_new_free_footprint)]
                            ),
                            "range_receipts_sha256": canonical_sha256(
                                [row.to_dict() for row in range_receipts]
                            ),
                            "source": "actual_cf2x_paths_and_public_sparse_range_receipts",
                        }
                    ],
                    "selection_artifact_sha256": selection["selection_artifact_sha256"],
                    "selection_status": p08_artifact.status,
                    "train_history_admission": dict(p08_artifact.realised_history_admission),
                    "train_history_admission_sha256": canonical_sha256(
                        dict(p08_artifact.realised_history_admission)
                    ),
                    "train_history_source_record_sha256": list(
                        p08_artifact.history_source_record_sha256
                    ),
                },
            }
        )
    payload["runtime_record_sha256"] = canonical_sha256(payload)
    _write_new(args.output.expanduser().resolve(), payload)
    print(json.dumps({"status": payload["status"], "output": str(args.output.resolve()), "auc": report.explored_free_flight_volume_auc_time}, sort_keys=True))
    return 0


def _entrypoint() -> int:
    args = parse_args()
    required_paths = (
        args.plan,
        args.collision_usd,
        args.collision_conversion_manifest,
        args.flight_space_audit,
        args.cf2x_usd,
    )
    for path in required_paths:
        if not path.expanduser().resolve().is_file():
            raise FileNotFoundError(path)
    if (
        args.collision_derivative_manifest is not None
        and not args.collision_derivative_manifest.expanduser().resolve().is_file()
    ):
        raise FileNotFoundError(args.collision_derivative_manifest)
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
