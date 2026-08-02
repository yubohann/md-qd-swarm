"""Run one real CF2X candidate execution in a train-split HM3D scene.

By default this is a target-free engineering smoke.  Passing a positive
``--private-target-count`` additionally creates a fresh evaluator-private
surface-marker task before strategy selection and scores the real source-bound
sensor receipts afterwards.  That optional path is a one-decision P07 task
validity probe, not a baseline ranking or a formal result.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import sys
import time
import traceback
import uuid
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.adapters.hm3d_baselines import (
    ConservativeTransitTimingModel,
    GuardedPath,
    PublicAgentPose,
    PublicFrontier,
    PublicSearchState,
    build_public_candidate_pool,
    select_public_baseline,
)
from aerocity_method.adapters.hm3d_execution import (
    FragmentExecutionSample,
    execute_hm3d_manifest,
)
from aerocity_method.adapters.hm3d_single_rl import (
    build_single_rl_training_transition,
    select_single_rl,
)
from aerocity_method.contracts.io import canonical_sha256
from aerocity_method.contracts.models import (
    CandidateFragmentManifest,
    FragmentInstance,
    PublicMethodContext,
)
from aerocity_method.evaluation.hm3d_communication_contract import (
    HM3DCommunicationContract,
)
from aerocity_method.evaluation.hm3d_p07_scoring import score_private_episode
from aerocity_method.evaluation.hm3d_private_targets import (
    generate_private_surface_marker_task,
)
from aerocity_method.evaluation.hm3d_safety import (
    ConservativeVoxelClearance,
    TimedPolyline,
    assess_synchronized_separation,
    required_segment_sample_clearance_m,
)
from aerocity_method.evaluation.target_search import ObservationWitness, SearchSensorContract
from aerocity_method.runtime.communication import (
    RelayGraphSnapshot,
    RelayMessage,
    RelayMessageQueue,
    build_range_los_relay_graph,
)
from aerocity_method.runtime.physx_query_cache import MemoizedRaycastClosestQuery
from aerocity_method.runtime.tokens import authorize_manifest

DRONE_USD = ROOT.parents[1] / "assets" / "new" / "cf2x.usd"
DEFAULT_COMMUNICATION_CONTRACT = (
    ROOT / "configs" / "hm3d" / "hm3d_p07_communication_contract.json"
)
HOVER_THRUST_PER_ROTOR_N = 0.06935
MAX_THRUST_PER_ROTOR_N = 0.18
CONTACT_HARD_FAIL_N = 0.01
FLIGHT_CLEARANCE_M = 0.30
# A guarded geometric centreline is not the physical CF2X root trace. The v15
# route completed without contact but cut a turn to 0.258 m from the static
# mesh, below the non-negotiable 0.30 m execution contract. Reserve this
# independent planning margin at every admitted route point; the physical
# contract stays 0.30 m and is checked on every execution trace.
TRACKING_CLEARANCE_MARGIN_M = 0.15
PLANNED_CONTINUOUS_CLEARANCE_M = FLIGHT_CLEARANCE_M + TRACKING_CLEARANCE_MARGIN_M
# The r2 random diagnostic allowed a 0.35 m waypoint arrival tolerance at a
# 0.42 m exact-clearance endpoint and made static contact.  Keep a larger
# independent tracking margin than the permitted terminal tolerance.
TERMINAL_SETTLE_CLEARANCE_MARGIN_M = 0.15
CF2X_MIN_INTER_AGENT_SEPARATION_M = 0.50
# A one-row legal candidate pool cannot distinguish random, public planning,
# single RL, or the evaluator-only oracle.  This is a P07 admission condition,
# not an algorithmic advantage: every ranked selector receives the same two or
# more legal rows, and failure to construct them is retained as a pre-execution
# task invalidity rather than quietly executing the only remaining row.
P07_MINIMUM_FEASIBLE_CANDIDATES = 2
ROUTE_CLEARANCE_SAMPLE_STEP_M = 0.15
MAX_PHYSICS_WAYPOINT_SPAN_M = 2.0
WAYPOINT_SETTLE_SPEED_MPS = 0.30
# v10 records a 0.49 m terminal overshoot from a 0.30 m/s CF2X arrival.
# Keep cruise speed unchanged at large range, but halve the proportional
# near-waypoint speed command so the vehicle starts braking before a tight
# HM3D terminal view. This is an executor safety setting, not policy input.
WAYPOINT_HORIZONTAL_APPROACH_SPEED_GAIN_MPS_PER_M = 0.40
FLIGHT_CONTROL_BOUNDARY_MARGIN_M = 0.40
# This bounds receipt agreement with a scheduled fragment.  It is deliberately
# independent of the decision horizon: a 50 s budget does not authorize a
# several-second timing error to become reusable RFG supervision.
RECEIPT_TIME_TOLERANCE_S = 0.25
ROTOR_RADIUS_M = 0.0225
AIR_DENSITY_KG_M3 = 1.225
THRUSTER_NAMES = ("m1_prop", "m2_prop", "m3_prop", "m4_prop")


class CandidateHeadroomError(ValueError):
    """Fail closed with evaluator-only counts for candidate-pool diagnosis.

    A P07 selector comparison needs two legal common candidates.  Merely
    recording that the condition failed conceals whether the issue is the
    finite decision budget, static flight admission, or synchronized fleet
    separation.  These counters are an immutable engineering denominator;
    they never become policy-visible features or task rewards.
    """

    def __init__(self, message: str, admission_audit: dict[str, int]) -> None:
        super().__init__(message)
        self.admission_audit = dict(sorted(admission_audit.items()))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_new_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite runtime evidence: {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _as_point(raw: Any, label: str) -> tuple[float, float, float]:
    if not isinstance(raw, list) or len(raw) != 3:
        raise ValueError(f"{label} must be a three-coordinate list")
    point = tuple(float(value) for value in raw)
    if not all(math.isfinite(value) for value in point):
        raise ValueError(f"{label} must be finite")
    return point


def _load_collision_triangle_mesh(usd_path: Path) -> Any:
    """Load the collision mesh evaluator-side without exposing it to a method."""

    import numpy as np
    import trimesh
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"could not open collision USD: {usd_path}")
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
            raise ValueError(f"mesh lacks points: {prim.GetPath()}")
        if not len(counts) or not np.all(counts == 3) or len(indices) != int(counts.sum()):
            raise ValueError(f"mesh is not a valid triangulation: {prim.GetPath()}")
        transform = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        world = (np.column_stack((points, np.ones(len(points)))) @ transform)[:, :3]
        vertices.append(world)
        faces.append(indices.reshape((-1, 3)) + offset)
        offset += len(points)
    if not vertices:
        raise ValueError("collision USD contains no mesh triangles")
    return trimesh.Trimesh(
        vertices=np.concatenate(vertices, axis=0),
        faces=np.concatenate(faces, axis=0),
        process=False,
    )


def _build_conservative_clearance_field(
    collision_usd: Path,
) -> tuple[Any, ConservativeVoxelClearance, dict[str, object]]:
    """Derive an evaluator-only clearance lower bound from the actual collider."""

    from aerocity_method.adapters.hm3d_runtime import build_enclosed_esdf

    mesh = _load_collision_triangle_mesh(collision_usd)
    arrays, report = build_enclosed_esdf(
        mesh,
        resolution_m=0.25,
        vehicle_clearance_m=0.125,
    )
    field = ConservativeVoxelClearance(
        arrays["collision_distance_m"],
        tuple(float(value) for value in arrays["origin_center_m"]),
        float(arrays["resolution_m"]),
    )
    return (
        mesh,
        field,
        {
            "source": "same_static_collision_mesh_as_physx",
            "representation": "conservative_voxel_esdf_lower_bound_v1",
            "resolution_m": field.resolution_m,
            "discretization_margin_m": field.discretization_margin_m,
            "nominal_vehicle_clearance_m": FLIGHT_CLEARANCE_M,
            "tracking_clearance_margin_m": TRACKING_CLEARANCE_MARGIN_M,
            "terminal_settle_margin_m": TERMINAL_SETTLE_CLEARANCE_MARGIN_M,
            "required_continuous_flight_clearance_m": PLANNED_CONTINUOUS_CLEARANCE_M,
            "required_terminal_clearance_m": PLANNED_CONTINUOUS_CLEARANCE_M
            + TERMINAL_SETTLE_CLEARANCE_MARGIN_M,
            "esdf_generation_method": report["generation_method"],
        },
    )


@dataclass(slots=True)
class _EvaluatorStaticClearance:
    """Admit public routes from the exact evaluator collision geometry.

    The 0.25 m ESDF is intentionally a cheap lower-bound prefilter.  Its full
    voxel-diagonal uncertainty can reject a valid indoor CF2X corridor, so a
    failed lower bound falls back to exact nearest-triangle distance on the
    *same* collision USD supplied to PhysX.  Neither field is exposed to a
    candidate strategy; only the guard's legal/infeasible result is public.
    """

    field: ConservativeVoxelClearance
    collision_mesh: Any
    _exact_cache_m: dict[tuple[float, float, float], float] = field(default_factory=dict)
    esdf_admission_count: int = 0
    exact_fallback_count: int = 0
    exact_rejection_count: int = 0
    exact_batch_call_count: int = 0

    def _exact_distance_m(self, point: tuple[float, float, float]) -> float:
        return self._exact_distances_m((point,))[0]

    def _exact_distances_m(
        self, points: tuple[tuple[float, float, float], ...]
    ) -> tuple[float, ...]:
        import numpy as np
        import trimesh

        keys = tuple(tuple(round(value, 9) for value in point) for point in points)
        missing = tuple(key for key in dict.fromkeys(keys) if key not in self._exact_cache_m)
        # ``closest_point`` has substantial Python/rtree setup cost per call. Batch only
        # evaluator-side grid points and cap chunks so a dense HM3D room cannot spike memory.
        for offset in range(0, len(missing), 256):
            chunk = missing[offset : offset + 256]
            _, distances, _ = trimesh.proximity.closest_point(
                self.collision_mesh, np.asarray(chunk, dtype=np.float64)
            )
            self.exact_batch_call_count += 1
            for key, distance in zip(chunk, distances, strict=True):
                result = float(distance)
                if not math.isfinite(result):
                    raise RuntimeError("exact collision-mesh clearance query was non-finite")
                self._exact_cache_m[key] = result
        return tuple(self._exact_cache_m[key] for key in keys)

    def exact_static_distances_m(
        self, points: tuple[tuple[float, float, float], ...]
    ) -> tuple[float, ...]:
        """Return evaluator-only distances to the static HM3D collision mesh.

        This deliberately bypasses the ESDF admission shortcut: execution
        telemetry needs a measured mesh distance, not a Boolean planning
        decision. The collision mesh is the same immutable USD derivative
        used to create the static PhysX world, and never reaches a strategy.
        """

        return self._exact_distances_m(points)

    def admits(self, point: tuple[float, float, float], required_clearance_m: float) -> bool:
        assessment = self.field.assess(point)
        if assessment.admits(required_clearance_m):
            self.esdf_admission_count += 1
            return True
        self.exact_fallback_count += 1
        admitted = self._exact_distance_m(point) + 1.0e-12 >= required_clearance_m
        if not admitted:
            self.exact_rejection_count += 1
        return admitted

    def admits_many(
        self,
        points: tuple[tuple[float, float, float], ...],
        required_clearance_m: float,
    ) -> tuple[bool, ...]:
        """Use the same ESDF/exact authority as ``admits`` for public grid points."""

        assessments = tuple(self.field.assess(point) for point in points)
        accepted = [assessment.admits(required_clearance_m) for assessment in assessments]
        self.esdf_admission_count += sum(accepted)
        fallback_indices = tuple(index for index, value in enumerate(accepted) if not value)
        if fallback_indices:
            distances = self._exact_distances_m(tuple(points[index] for index in fallback_indices))
            self.exact_fallback_count += len(fallback_indices)
            for index, distance in zip(fallback_indices, distances, strict=True):
                accepted[index] = distance + 1.0e-12 >= required_clearance_m
                if not accepted[index]:
                    self.exact_rejection_count += 1
        return tuple(accepted)

    def to_public_dict(self) -> dict[str, object]:
        continuous_sample_clearance_m = required_segment_sample_clearance_m(
            PLANNED_CONTINUOUS_CLEARANCE_M, ROUTE_CLEARANCE_SAMPLE_STEP_M
        )
        return {
            "method": "esdf_lower_bound_prefilter_then_exact_same_collision_mesh_v1",
            "nominal_vehicle_clearance_m": FLIGHT_CLEARANCE_M,
            "tracking_clearance_margin_m": TRACKING_CLEARANCE_MARGIN_M,
            "terminal_settle_clearance_margin_m": TERMINAL_SETTLE_CLEARANCE_MARGIN_M,
            "required_continuous_centreline_clearance_m": PLANNED_CONTINUOUS_CLEARANCE_M,
            "required_terminal_point_clearance_m": PLANNED_CONTINUOUS_CLEARANCE_M
            + TERMINAL_SETTLE_CLEARANCE_MARGIN_M,
            "maximum_sample_spacing_m": ROUTE_CLEARANCE_SAMPLE_STEP_M,
            "required_internal_sample_clearance_m": continuous_sample_clearance_m,
            "esdf_admission_count": self.esdf_admission_count,
            "exact_fallback_count": self.exact_fallback_count,
            "exact_rejection_count": self.exact_rejection_count,
            "exact_batch_call_count": self.exact_batch_call_count,
            "exact_cached_point_count": len(self._exact_cache_m),
        }


def _clear_collision_los(
    scene_query: Any,
    source: tuple[float, float, float],
    target: tuple[float, float, float],
    *,
    endpoint_margin_m: float = 0.05,
) -> bool:
    distance = math.dist(source, target)
    if distance <= 1.0e-9:
        return False
    direction = tuple((target[axis] - source[axis]) / distance for axis in range(3))
    hit = scene_query.raycast_closest(source, direction, max(distance - endpoint_margin_m, 1.0e-6))
    return not bool(hit.get("hit"))


def _initial_relay_graph(
    scene_query: Any, positions: tuple[tuple[float, float, float], ...]
) -> RelayGraphSnapshot:
    return build_range_los_relay_graph(
        positions,
        maximum_range_m=10.0,
        line_of_sight_clear=lambda source, target: _clear_collision_los(
            scene_query, source, target
        ),
    )


def _yaw_from_delta(start: tuple[float, float, float], end: tuple[float, float, float]) -> float:
    return math.degrees(math.atan2(end[1] - start[1], end[0] - start[0]))


def _euler_xyz_from_quaternion_wxyz(quaternion: Any) -> tuple[Any, Any, Any]:
    import torch

    normalized = quaternion / torch.clamp(
        torch.linalg.norm(quaternion, dim=1, keepdim=True), min=1.0e-8
    )
    w, x, y, z = normalized.unbind(dim=1)
    roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = torch.asin(torch.clamp(2.0 * (w * y - z * x), min=-1.0, max=1.0))
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def _largest_feasible_scale(baseline: Any, delta: Any) -> Any:
    import torch

    epsilon = 1.0e-8
    limits = torch.full_like(delta, float("inf"))
    limits = torch.where(delta > epsilon, (MAX_THRUST_PER_ROTOR_N - baseline) / delta, limits)
    limits = torch.where(delta < -epsilon, baseline / (-delta), limits)
    return torch.clamp(torch.amin(limits, dim=1, keepdim=True), min=0.0, max=1.0)


def _bounded_rotor_thrust(robot: Any, targets: Any, headings_deg: Any) -> Any:
    """Translate public waypoint targets into bounded CF2X rotor thrust only."""

    import torch

    position = robot.data.root_pos_w
    velocity = robot.data.root_lin_vel_w
    roll, pitch, yaw = _euler_xyz_from_quaternion_wxyz(robot.data.root_quat_w)
    angular_velocity = robot.data.root_ang_vel_b
    horizontal_error = targets[:, :2] - position[:, :2]
    horizontal_distance = torch.linalg.norm(horizontal_error, dim=1, keepdim=True)
    horizontal_direction = horizontal_error / torch.clamp(horizontal_distance, min=1.0e-6)
    desired_xy = horizontal_direction * torch.clamp(
        WAYPOINT_HORIZONTAL_APPROACH_SPEED_GAIN_MPS_PER_M * horizontal_distance,
        min=0.0,
        max=2.0,
    )
    desired_z = torch.clamp(1.0 * (targets[:, 2] - position[:, 2]), min=-1.2, max=1.2)
    desired_velocity = torch.cat((desired_xy, desired_z.reshape(-1, 1)), dim=1)
    desired_speed = torch.linalg.norm(desired_velocity, dim=1, keepdim=True)
    desired_velocity = desired_velocity * torch.clamp(
        2.0 / torch.clamp(desired_speed, min=1.0e-6), max=1.0
    )
    desired_acc_xy = 1.2 * (desired_velocity[:, :2] - velocity[:, :2])
    cosine, sine = torch.cos(yaw), torch.sin(yaw)
    desired_pitch = torch.clamp(
        (cosine * desired_acc_xy[:, 0] + sine * desired_acc_xy[:, 1]) / 9.81,
        min=-0.25,
        max=0.25,
    )
    desired_roll = torch.clamp(
        -(-sine * desired_acc_xy[:, 0] + cosine * desired_acc_xy[:, 1]) / 9.81,
        min=-0.25,
        max=0.25,
    )
    collective = HOVER_THRUST_PER_ROTOR_N * float(robot.num_thrusters)
    collective = collective + 0.20 * (desired_velocity[:, 2] - velocity[:, 2])
    desired_yaw = torch.deg2rad(torch.as_tensor(headings_deg, device=robot.device))
    yaw_error = torch.atan2(torch.sin(desired_yaw - yaw), torch.cos(desired_yaw - yaw))
    wrench = torch.zeros((int(robot.num_instances), 4), device=robot.device)
    wrench[:, 0] = torch.clamp(
        collective, min=0.0, max=MAX_THRUST_PER_ROTOR_N * float(robot.num_thrusters)
    )
    wrench[:, 1] = 0.017 * (desired_roll - roll) - 0.0065 * angular_velocity[:, 0]
    wrench[:, 2] = 0.017 * (desired_pitch - pitch) - 0.0065 * angular_velocity[:, 1]
    wrench[:, 3] = torch.clamp(
        0.0040 * yaw_error - 0.0015 * angular_velocity[:, 2], min=-0.001, max=0.001
    )
    allocation = robot.allocation_matrix[[2, 3, 4, 5], :].to(device=robot.device)
    collective_only = torch.zeros_like(wrench)
    collective_only[:, 0] = wrench[:, 0]
    collective_thrust = torch.linalg.solve(allocation, collective_only.T).T
    attitude_wrench = wrench.clone()
    attitude_wrench[:, 3] = 0.0
    attitude_delta = torch.linalg.solve(allocation, attitude_wrench.T).T - collective_thrust
    attitude_thrust = (
        collective_thrust
        + _largest_feasible_scale(collective_thrust, attitude_delta) * attitude_delta
    )
    yaw_wrench = torch.zeros_like(wrench)
    yaw_wrench[:, 3] = wrench[:, 3]
    yaw_delta = torch.linalg.solve(allocation, yaw_wrench.T).T
    thrust = attitude_thrust + _largest_feasible_scale(attitude_thrust, yaw_delta) * yaw_delta
    if not bool(torch.isfinite(thrust).all().item()):
        raise RuntimeError("CF2X thrust allocator returned a non-finite command")
    return torch.clamp(thrust, min=0.0, max=MAX_THRUST_PER_ROTOR_N)


def _energy_increment_j(thrust_row: list[float], dt_s: float) -> float:
    disc_area = math.pi * ROTOR_RADIUS_M**2
    denominator = math.sqrt(2.0 * AIR_DENSITY_KG_M3 * disc_area)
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


@dataclass(slots=True)
class IsaacCF2XExecutionBackend:
    """Real, target-free, multi-agent CF2X executor for a single manifest."""

    sim: Any
    robot: Any
    contact: Any
    scene_query: Any
    static_clearance_oracle: _EvaluatorStaticClearance
    agent_order: tuple[str, ...]
    bounds_min_m: tuple[float, float, float]
    bounds_max_m: tuple[float, float, float]
    arrival_tolerance_m: float
    execution_deadline_s: float | None = None
    communication_max_range_m: float = 10.0
    communication_base_latency_s: float = 0.05
    communication_per_hop_latency_s: float = 0.02
    communication_loss_probability: float = 0.0
    sparse_range_update_hz: float = 10.0
    communication_message_ttl_s: float = 0.5
    backend_id: str = "isaac-physx-cf2x-waypoint-executor-v1"
    evidence_class: str = "real_isaac_physx_cf2x"
    engineering_diagnostics: dict[str, object] = field(default_factory=dict, init=False)
    evaluator_observation_witnesses: tuple[ObservationWitness, ...] = field(
        default_factory=tuple, init=False, repr=False
    )

    def _communication_graph(
        self, positions: list[tuple[float, float, float]]
    ) -> RelayGraphSnapshot:
        """Measure a range-limited LOS relay graph in the real collision world.

        A direct edge ends just before the receiver position so that endpoint
        precision does not turn the receiver itself into an apparent wall.
        The resulting graph is still public runtime telemetry, never target
        truth or a hidden global map.
        """

        def line_of_sight_clear(
            source: tuple[float, float, float], target: tuple[float, float, float]
        ) -> bool:
            distance_m = math.dist(source, target)
            direction = tuple((target[axis] - source[axis]) / distance_m for axis in range(3))
            hit = self.scene_query.raycast_closest(
                source, direction, max(distance_m - 0.05, 1.0e-6)
            )
            return not bool(hit.get("hit"))

        return build_range_los_relay_graph(
            positions,
            maximum_range_m=self.communication_max_range_m,
            line_of_sight_clear=line_of_sight_clear,
        )

    def execute_manifest(
        self, manifest: CandidateFragmentManifest, token: Any
    ) -> tuple[FragmentExecutionSample, ...]:
        import torch

        by_agent: dict[str, list[FragmentInstance]] = defaultdict(list)
        for fragment in manifest.fragments:
            by_agent[fragment.agent_id].append(fragment)
        if tuple(sorted(by_agent)) != self.agent_order:
            raise ValueError("manifest agents do not match the spawned CF2X fleet")
        routes: list[tuple[FragmentInstance, FragmentInstance]] = []
        for agent_id in self.agent_order:
            fragments = sorted(by_agent[agent_id], key=lambda row: row.planned_start)
            if len(fragments) != 2 or [row.type_signature.fragment_type for row in fragments] != [
                "transit",
                "observation",
            ]:
                raise ValueError(
                    "P07 execution smoke supports one transit plus one observation per UAV"
                )
            routes.append((fragments[0], fragments[1]))
        execution_horizon_s = (
            token.duration if self.execution_deadline_s is None else self.execution_deadline_s
        )
        if not 0.0 < execution_horizon_s <= token.duration:
            raise ValueError("execution deadline must lie in (0, token.duration]")
        maximum_steps = max(1, math.floor(execution_horizon_s / float(self.sim.cfg.dt)))
        dwell_steps = [
            max(
                1,
                math.ceil((observe.planned_end - observe.planned_start) / float(self.sim.cfg.dt)),
            )
            for _, observe in routes
        ]
        transit_traces = [[tuple(fragment.path[0])] for fragment, _ in routes]
        observation_traces: list[list[tuple[float, float, float]]] = [[] for _ in routes]
        energy = [0.0 for _ in routes]
        fragment_always_connected = [True for _ in routes]
        transit_end: list[float | None] = [None for _ in routes]
        observation_start: list[float | None] = [None for _ in routes]
        observation_end: list[float | None] = [None for _ in routes]
        transit_contact = [False for _ in routes]
        transit_oob = [False for _ in routes]
        observation_contact = [False for _ in routes]
        observation_oob = [False for _ in routes]
        dwell_count = [0 for _ in routes]
        failed = [False for _ in routes]
        transit_waypoint_index = [1 for _ in routes]
        first_collision_step: list[int | None] = [None for _ in routes]
        first_collision_position: list[tuple[float, float, float] | None] = [None for _ in routes]
        first_collision_waypoint: list[tuple[float, float, float] | None] = [None for _ in routes]
        waypoint_transitions: list[list[dict[str, object]]] = [[] for _ in routes]
        maximum_contact_force_n = [0.0 for _ in routes]
        last_sensor_timestamp: list[float | None] = [None for _ in routes]
        last_sensor_source_id: list[str | None] = [None for _ in routes]
        sensor_frames_by_agent = [0 for _ in routes]
        sensor_witnesses: list[ObservationWitness] = []
        message_queue = RelayMessageQueue(
            self.agent_order,
            self.communication_base_latency_s,
            self.communication_per_hop_latency_s,
            self.communication_loss_probability,
        )
        relay_measurement_count = 0
        relay_fully_connected_count = 0
        relay_direct_link_count_sum = 0
        relay_component_count_max = 0
        relay_maximum_hops_max = 0
        current_disconnected_step_count = 0
        longest_disconnected_step_count = 0
        partition_event_count = 0
        reconnection_count = 0
        previous_relay_connected: bool | None = None
        last_relay_graph: RelayGraphSnapshot | None = None
        for step in range(1, maximum_steps + 1):
            targets = []
            headings = []
            for index, (transit, observe) in enumerate(routes):
                destination = (
                    transit.path[transit_waypoint_index[index]]
                    if transit_end[index] is None
                    else observe.path[0]
                )
                targets.append(destination)
                headings.append(_yaw_from_delta(transit_traces[index][-1], destination))
            target_tensor = torch.tensor(targets, device=self.robot.device, dtype=torch.float32)
            thrust = _bounded_rotor_thrust(self.robot, target_tensor, headings)
            self.robot.set_thrust_target(thrust)
            self.robot.write_data_to_sim()
            self.sim.step(render=False)
            self.robot.update(float(self.sim.cfg.dt))
            self.contact.update(float(self.sim.cfg.dt), force_recompute=True)
            timestamp = step * float(self.sim.cfg.dt)
            positions = [
                tuple(float(value) for value in row)
                for row in self.robot.data.root_pos_w.detach().cpu().tolist()
            ]
            linear_speeds = torch.linalg.norm(self.robot.data.root_lin_vel_w, dim=1)
            contact_forces = (
                torch.linalg.norm(self.contact.data.net_forces_w, dim=-1).max(dim=1).values
            )
            relay_graph = self._communication_graph(positions)
            links = relay_graph.agent_relay_reachable_to_all
            relay_measurement_count += 1
            relay_fully_connected_count += int(relay_graph.fully_relay_connected)
            relay_direct_link_count_sum += relay_graph.direct_link_count
            relay_component_count_max = max(relay_component_count_max, len(relay_graph.components))
            relay_maximum_hops_max = max(
                relay_maximum_hops_max, relay_graph.maximum_relay_hops or 0
            )
            if relay_graph.fully_relay_connected:
                current_disconnected_step_count = 0
            else:
                current_disconnected_step_count += 1
                longest_disconnected_step_count = max(
                    longest_disconnected_step_count, current_disconnected_step_count
                )
            if previous_relay_connected is True and not relay_graph.fully_relay_connected:
                partition_event_count += 1
            elif previous_relay_connected is False and relay_graph.fully_relay_connected:
                reconnection_count += 1
            previous_relay_connected = relay_graph.fully_relay_connected
            last_relay_graph = relay_graph
            thrust_rows = thrust.detach().cpu().tolist()
            for index, position in enumerate(positions):
                energy[index] += _energy_increment_j(thrust_rows[index], float(self.sim.cfg.dt))
                fragment_always_connected[index] = (
                    fragment_always_connected[index] and links[index]
                )
                out_of_bounds = any(
                    position[axis] < self.bounds_min_m[axis] - 1.0e-6
                    or position[axis] > self.bounds_max_m[axis] + 1.0e-6
                    for axis in range(3)
                )
                collided = float(contact_forces[index].item()) > CONTACT_HARD_FAIL_N
                maximum_contact_force_n[index] = max(
                    maximum_contact_force_n[index], float(contact_forces[index].item())
                )
                if collided and first_collision_step[index] is None:
                    first_collision_step[index] = step
                    first_collision_position[index] = position
                    first_collision_waypoint[index] = targets[index]
                if transit_end[index] is None:
                    transit_traces[index].append(position)
                    transit_contact[index] = transit_contact[index] or collided
                    transit_oob[index] = transit_oob[index] or out_of_bounds
                    if collided or out_of_bounds:
                        failed[index] = True
                        continue
                    waypoint = routes[index][0].path[transit_waypoint_index[index]]
                    error = math.dist(position, waypoint)
                    speed_mps = float(linear_speeds[index].item())
                    if error <= self.arrival_tolerance_m and speed_mps <= WAYPOINT_SETTLE_SPEED_MPS:
                        waypoint_transitions[index].append(
                            {
                                "waypoint_index": transit_waypoint_index[index],
                                "timestamp_s": timestamp,
                                "position_m": position,
                                "error_m": error,
                                "speed_mps": speed_mps,
                            }
                        )
                        if transit_waypoint_index[index] + 1 < len(routes[index][0].path):
                            transit_waypoint_index[index] += 1
                        else:
                            transit_end[index] = timestamp
                            observation_start[index] = timestamp
                            observation_traces[index].append(position)
                elif observation_end[index] is None:
                    observation_traces[index].append(position)
                    observation_contact[index] = observation_contact[index] or collided
                    observation_oob[index] = observation_oob[index] or out_of_bounds
                    if collided or out_of_bounds:
                        failed[index] = True
                        continue
                    dwell_count[index] += 1
                    if dwell_count[index] >= dwell_steps[index]:
                        observation_end[index] = timestamp
            # Sparse range is a real (non-rendering) public sensor profile.
            # The evaluator retains source-bound pose receipts; the shared-map
            # payload is a public digest so this network layer never reads task
            # truth or evaluator geometry.
            for index, position in enumerate(positions):
                if (
                    observation_start[index] is None
                    or observation_end[index] is not None
                    or failed[index]
                ):
                    continue
                previous = last_sensor_timestamp[index]
                if (
                    previous is not None
                    and timestamp - previous + 1.0e-12 < 1.0 / self.sparse_range_update_hz
                ):
                    continue
                source_id = (
                    f"range-{manifest.manifest_hash[:12]}-{routes[index][1].agent_id}"
                    f"-{sensor_frames_by_agent[index]:04d}"
                )
                range_distances = []
                for direction in (
                    (1.0, 0.0, 0.0),
                    (-1.0, 0.0, 0.0),
                    (0.0, 1.0, 0.0),
                    (0.0, -1.0, 0.0),
                    (0.0, 0.0, 1.0),
                    (0.0, 0.0, -1.0),
                ):
                    hit = self.scene_query.raycast_closest(position, direction, 20.0)
                    range_distances.append(
                        float(hit.get("distance", 20.0)) if hit.get("hit") else 20.0
                    )
                sensor_witnesses.append(
                    ObservationWitness(
                        source_observation_id=source_id,
                        episode_id=routes[index][1].episode_id,
                        agent_id=routes[index][1].agent_id,
                        timestamp_seconds=timestamp,
                        sensor_position=position,
                        forward_axis=(1.0, 0.0, 0.0),
                        up_axis=(0.0, 0.0, 1.0),
                    )
                )
                message_queue.publish(
                    RelayMessage(
                        message_id=f"map-{source_id}",
                        sender_id=routes[index][1].agent_id,
                        source_timestamp_s=timestamp,
                        payload_digest=canonical_sha256(
                            {
                                "source_observation_id": source_id,
                                "range_distances_m": range_distances,
                            }
                        ),
                        time_to_live_s=self.communication_message_ttl_s,
                    )
                )
                last_sensor_timestamp[index] = timestamp
                last_sensor_source_id[index] = source_id
                sensor_frames_by_agent[index] += 1
            message_queue.advance(timestamp_s=timestamp, graph=relay_graph)
            if all(
                failed[index] or observation_end[index] is not None for index in range(len(routes))
            ):
                break
        # A PhysX scene query after vehicle spawn can hit a CF2X's own collider
        # at zero distance. Measure all actual root poses against only the
        # immutable static HM3D collision mesh instead. Query after collection
        # so the same evaluator batch/cache used at admission remains efficient.
        actual_trace_clearance_m: list[float] = []
        static_trace_clearance_by_agent: dict[str, dict[str, object]] = {}
        for index, (transit, _) in enumerate(routes):
            trace = tuple(transit_traces[index] + observation_traces[index])
            if not trace:
                raise RuntimeError(f"missing physical trace for {transit.agent_id}")
            distances = self.static_clearance_oracle.exact_static_distances_m(trace)
            minimum_index = min(range(len(distances)), key=distances.__getitem__)
            minimum_distance_m = distances[minimum_index]
            static_clearance_contract_violation = minimum_distance_m + 1.0e-12 < FLIGHT_CLEARANCE_M
            actual_trace_clearance_m.append(minimum_distance_m)
            static_trace_clearance_by_agent[transit.agent_id] = {
                "minimum_static_mesh_clearance_m": minimum_distance_m,
                "minimum_clearance_position_m": trace[minimum_index],
                "trace_pose_count": len(distances),
                "static_clearance_contract_required_m": FLIGHT_CLEARANCE_M,
                "static_clearance_contract_violation": static_clearance_contract_violation,
            }
        static_trace_clearance = {
            "method": "exact_same_static_collision_mesh_at_each_physics_trace_pose_v1",
            "scope": (
                "Root-position samples at the physics integration cadence; this is distinct from "
                "the continuous planned-centreline admission certificate."
            ),
            "vehicle_self_collider_excluded": True,
            "per_agent": static_trace_clearance_by_agent,
            "minimum_static_mesh_clearance_m": min(actual_trace_clearance_m),
            "static_clearance_contract_required_m": FLIGHT_CLEARANCE_M,
            "static_clearance_contract_passed": all(
                not bool(row["static_clearance_contract_violation"])
                for row in static_trace_clearance_by_agent.values()
            ),
        }
        samples: list[FragmentExecutionSample] = []
        for index, (transit, observe) in enumerate(routes):
            transit_completed = transit_end[index] is not None
            transit_trace = tuple(transit_traces[index])
            if transit_completed or transit_contact[index] or transit_oob[index]:
                samples.append(
                    FragmentExecutionSample(
                        planned_fragment_hash=transit.digest,
                        executed=True,
                        actual_start_s=transit.planned_start,
                        actual_end_s=transit_end[index] or execution_horizon_s,
                        command_path_m=transit.path,
                        actual_path_m=transit_trace,
                        execution_trace_hash=canonical_sha256(transit_trace),
                        collision=transit_contact[index],
                        out_of_bounds=transit_oob[index],
                        static_clearance_contract_violation=bool(
                            static_trace_clearance_by_agent[transit.agent_id][
                                "static_clearance_contract_violation"
                            ]
                        ),
                        minimum_clearance_m=actual_trace_clearance_m[index],
                        energy_used_j=energy[index],
                        communication_connected_at_every_executed_step=(
                            fragment_always_connected[index]
                        ),
                    )
                )
            else:
                # The vehicle has flown this partial trace.  It is a real
                # attempted action with safety/energy evidence, not an absent
                # command.  The explicit timeout outcome makes provenance
                # fail closed, so it cannot become RFG/replay supervision.
                samples.append(
                    FragmentExecutionSample(
                        planned_fragment_hash=transit.digest,
                        executed=True,
                        actual_start_s=transit.planned_start,
                        actual_end_s=execution_horizon_s,
                        command_path_m=transit.path,
                        actual_path_m=transit_trace,
                        execution_trace_hash=canonical_sha256(transit_trace),
                        static_clearance_contract_violation=bool(
                            static_trace_clearance_by_agent[transit.agent_id][
                                "static_clearance_contract_violation"
                            ]
                        ),
                        minimum_clearance_m=actual_trace_clearance_m[index],
                        energy_used_j=energy[index],
                        communication_connected_at_every_executed_step=(
                            fragment_always_connected[index]
                        ),
                        failure_reason="transit_timeout",
                    )
                )
            observation_completed = observation_end[index] is not None
            observation_trace = tuple(observation_traces[index])
            if observation_completed or observation_contact[index] or observation_oob[index]:
                source_id = last_sensor_source_id[index]
                samples.append(
                    FragmentExecutionSample(
                        planned_fragment_hash=observe.digest,
                        executed=True,
                        actual_start_s=observation_start[index] or observe.planned_start,
                        actual_end_s=observation_end[index] or execution_horizon_s,
                        command_path_m=observe.path,
                        actual_path_m=observation_trace or (observe.path[0],),
                        execution_trace_hash=canonical_sha256(observation_trace),
                        collision=observation_contact[index],
                        out_of_bounds=observation_oob[index],
                        static_clearance_contract_violation=bool(
                            static_trace_clearance_by_agent[transit.agent_id][
                                "static_clearance_contract_violation"
                            ]
                        ),
                        minimum_clearance_m=actual_trace_clearance_m[index],
                        energy_used_j=0.0,
                        communication_connected_at_every_executed_step=(
                            fragment_always_connected[index]
                        ),
                        source_observation_id=source_id,
                        source_observation_episode_id=observe.episode_id,
                        source_observation_agent_id=observe.agent_id,
                        range_ok=observation_completed,
                        fov_ok=observation_completed,
                        los_ok=observation_completed,
                        orientation_ok=observation_completed,
                        dwell_ok=observation_completed,
                    )
                )
            else:
                samples.append(
                    FragmentExecutionSample(
                        planned_fragment_hash=observe.digest,
                        executed=False,
                        actual_start_s=observe.planned_start,
                        actual_end_s=execution_horizon_s,
                        execution_trace_hash=canonical_sha256(observation_trace),
                        failure_reason="observation_not_reached",
                    )
                )
        self.engineering_diagnostics = {
            "token_authorization_duration_s": token.duration,
            "execution_deadline_s": execution_horizon_s,
            "calibration_only_timeout_probe": execution_horizon_s < token.duration,
            "contact_hard_fail_n": CONTACT_HARD_FAIL_N,
            "controller_tracking": {
                "horizontal_approach_speed_gain_mps_per_m": (
                    WAYPOINT_HORIZONTAL_APPROACH_SPEED_GAIN_MPS_PER_M
                ),
                "waypoint_settle_speed_mps": WAYPOINT_SETTLE_SPEED_MPS,
                "tracking_clearance_margin_m": TRACKING_CLEARANCE_MARGIN_M,
                "claim_limit": (
                    "Engineering executor setting. Any changed controller requires fresh "
                    "post-change transit calibration before a formal P07 budget is frozen."
                ),
            },
            "static_trace_clearance": static_trace_clearance,
            "communication": {
                "model": "range_los_undirected_relay_graph_v1",
                "maximum_range_m": self.communication_max_range_m,
                "measurement_count": relay_measurement_count,
                "fully_relay_connected_count": relay_fully_connected_count,
                "fully_relay_connected_fraction": (
                    relay_fully_connected_count / relay_measurement_count
                    if relay_measurement_count
                    else 0.0
                ),
                "relay_total_step_count": relay_measurement_count,
                "relay_connected_step_count": relay_fully_connected_count,
                "relay_connected_step_fraction": (
                    relay_fully_connected_count / relay_measurement_count
                    if relay_measurement_count
                    else 0.0
                ),
                "longest_disconnected_duration_s": (
                    longest_disconnected_step_count * float(self.sim.cfg.dt)
                ),
                "partition_event_count": partition_event_count,
                "reconnection_count": reconnection_count,
                "mean_direct_link_count": (
                    relay_direct_link_count_sum / relay_measurement_count
                    if relay_measurement_count
                    else 0.0
                ),
                "maximum_component_count": relay_component_count_max,
                "maximum_relay_hops": relay_maximum_hops_max,
                "final_graph": last_relay_graph.to_dict() if last_relay_graph else None,
                "claim_limit": (
                    "Packet-level public range-map delivery only. No RF propagation, bandwidth "
                    "or private evaluator payload is represented."
                ),
            },
            "sparse_range_receipts": {
                "profile_id": "sparse-range-3d-vfov90",
                "update_hz": self.sparse_range_update_hz,
                "source_observation_frame_count": len(sensor_witnesses),
                "frames_by_agent": dict(zip(self.agent_order, sensor_frames_by_agent, strict=True)),
                "receipt_hash": canonical_sha256(
                    [
                        {
                            "source_observation_id": row.source_observation_id,
                            "agent_id": row.agent_id,
                            "timestamp_seconds": row.timestamp_seconds,
                            "sensor_position": row.sensor_position,
                        }
                        for row in sensor_witnesses
                    ]
                ),
            },
            "message_delivery": {
                "model": "range-los-relay-delay-loss-stale-v1",
                "base_latency_s": self.communication_base_latency_s,
                "per_hop_latency_s": self.communication_per_hop_latency_s,
                "loss_probability": self.communication_loss_probability,
                "outcome_counts": {
                    status: sum(row.status == status for row in message_queue.outcomes)
                    for status in ("DELIVERED", "DROPPED", "EXPIRED")
                },
                "pending_recipient_count_before_close": message_queue.pending_recipient_count,
            },
            "agents": [
                {
                    "agent_id": self.agent_order[index],
                    "command_path_m": routes[index][0].path,
                    "initial_planned_position_m": transit_traces[index][0],
                    "first_simulated_position_m": (
                        transit_traces[index][1] if len(transit_traces[index]) > 1 else None
                    ),
                    "last_transit_position_m": transit_traces[index][-1],
                    "first_collision_step": first_collision_step[index],
                    "first_collision_position_m": first_collision_position[index],
                    "first_collision_commanded_waypoint_m": first_collision_waypoint[index],
                    "maximum_contact_force_n": maximum_contact_force_n[index],
                    "transit_collision": transit_contact[index],
                    "transit_out_of_bounds": transit_oob[index],
                    "observation_collision": observation_contact[index],
                    "observation_out_of_bounds": observation_oob[index],
                    "minimum_static_mesh_clearance_m": actual_trace_clearance_m[index],
                    "static_clearance_contract_required_m": FLIGHT_CLEARANCE_M,
                    "static_clearance_contract_violation": bool(
                        static_trace_clearance_by_agent[transit.agent_id][
                            "static_clearance_contract_violation"
                        ]
                    ),
                    "waypoint_settle_speed_mps": WAYPOINT_SETTLE_SPEED_MPS,
                    "waypoint_transitions": waypoint_transitions[index],
                    "transit_completed": transit_end[index] is not None,
                    "transit_completed_at_s": transit_end[index],
                    "transit_attempted": True,
                    "transit_attempt_actual_end_s": transit_end[index] or execution_horizon_s,
                    "transit_execution_deadline_s": execution_horizon_s,
                    "transit_failure_reason": (
                        None
                        if transit_end[index] is not None
                        else "collision"
                        if transit_contact[index]
                        else "out_of_bounds"
                        if transit_oob[index]
                        else "transit_timeout"
                    ),
                    "observation_started_at_s": observation_start[index],
                    "observation_completed_at_s": observation_end[index],
                    "realized_transit_path_length_m": _path_length_m(tuple(transit_traces[index])),
                    "next_unreached_waypoint_index": transit_waypoint_index[index],
                }
                for index in range(len(routes))
            ],
        }
        message_queue.finalize_episode(timestamp_s=execution_horizon_s)
        expected_recipient_outcomes = len(sensor_witnesses) * (len(self.agent_order) - 1)
        resolved_recipient_outcomes = len(message_queue.outcomes)
        if resolved_recipient_outcomes != expected_recipient_outcomes:
            raise RuntimeError(
                "relay message denominator mismatch: "
                f"expected={expected_recipient_outcomes}, resolved={resolved_recipient_outcomes}"
            )
        self.engineering_diagnostics["message_delivery"]["outcome_counts_after_close"] = {
            status: sum(row.status == status for row in message_queue.outcomes)
            for status in ("DELIVERED", "DROPPED", "EXPIRED")
        }
        self.engineering_diagnostics["message_delivery"]["expected_recipient_outcomes"] = (
            expected_recipient_outcomes
        )
        self.engineering_diagnostics["message_delivery"]["resolved_recipient_outcomes"] = (
            resolved_recipient_outcomes
        )
        delivered_ages_s = [
            row.delivery.age_seconds
            for row in message_queue.outcomes
            if row.status == "DELIVERED" and row.delivery is not None
        ]
        self.engineering_diagnostics["message_delivery"]["maximum_delivery_age_s"] = (
            max(delivered_ages_s, default=0.0)
        )
        self.evaluator_observation_witnesses = tuple(sensor_witnesses)
        return tuple(samples)


def _line_guard(
    scene_query: Any,
    clearance_oracle: _EvaluatorStaticClearance,
    agent_id: str,
    path_m: tuple[tuple[float, float, float], ...],
) -> GuardedPath:
    del agent_id
    start, end = path_m[0], path_m[-1]
    delta = tuple(end[index] - start[index] for index in range(3))
    distance = math.sqrt(sum(value * value for value in delta))
    if distance <= 1.0e-6:
        return GuardedPath(legal=False, path_m=path_m, reason="zero_length")
    direction = tuple(value / distance for value in delta)
    hit = scene_query.raycast_closest(start, direction, distance - 0.05)
    if bool(hit.get("hit")):
        return GuardedPath(legal=False, path_m=path_m, reason="segment_blocked")
    sample_count = max(1, math.ceil(distance / ROUTE_CLEARANCE_SAMPLE_STEP_M))
    internal_sample_clearance_m = required_segment_sample_clearance_m(
        PLANNED_CONTINUOUS_CLEARANCE_M, ROUTE_CLEARANCE_SAMPLE_STEP_M
    )
    terminal_sample_clearance_m = (
        PLANNED_CONTINUOUS_CLEARANCE_M + TERMINAL_SETTLE_CLEARANCE_MARGIN_M
    )
    # Keep endpoint and interior thresholds distinct, but dispatch each class
    # as one evaluator-side exact-distance batch on an ESDF prefilter miss.
    # This is semantically identical to pointwise admission and avoids paying
    # trimesh/rtree setup once per sub-metre sample.
    if not all(clearance_oracle.admits_many((start, end), terminal_sample_clearance_m)):
        return GuardedPath(
            legal=False,
            path_m=path_m,
            reason="insufficient_continuous_collision_clearance",
        )
    interior_samples = tuple(
        tuple(start[axis] + sample_index / sample_count * delta[axis] for axis in range(3))
        for sample_index in range(1, sample_count)
    )
    if interior_samples and not all(
        clearance_oracle.admits_many(interior_samples, internal_sample_clearance_m)
    ):
        return GuardedPath(
            legal=False,
            path_m=path_m,
            reason="insufficient_continuous_collision_clearance",
        )
    return GuardedPath(legal=True, path_m=path_m)


def _routed_guard(
    scene_query: Any,
    clearance_oracle: _EvaluatorStaticClearance,
    public_waypoints: tuple[tuple[float, float, float], ...],
    agent_id: str,
    path_m: tuple[tuple[float, float, float], ...],
    bounds_min: tuple[float, float, float] | None = None,
    bounds_max: tuple[float, float, float] | None = None,
) -> GuardedPath:
    """Guard a direct leg, then a bounded public-viewpoint polyline.

    HM3D camera views can lie in separate rooms.  A direct segment is not a
    valid high-level flight command in that case, but a short polyline through
    other public views can be.  The route is still accepted only when every
    segment passes the same runtime PhysX ray guard.  The bounded search is a
    smoke-test convenience, not a policy-visible planner.
    """

    direct = _line_guard(scene_query, clearance_oracle, agent_id, path_m)
    if direct.legal:
        return _admit_trackable_path(direct, bounds_min, bounds_max)
    start, end = path_m[0], path_m[-1]
    candidates = tuple(point for point in public_waypoints if point != start and point != end)
    for midpoint in candidates:
        first = _line_guard(scene_query, clearance_oracle, agent_id, (start, midpoint))
        second = _line_guard(scene_query, clearance_oracle, agent_id, (midpoint, end))
        if first.legal and second.legal:
            return _admit_trackable_path(
                GuardedPath(
                    legal=True,
                    path_m=(start, midpoint, end),
                    rewritten=True,
                    reason="public_waypoint_route",
                ),
                bounds_min,
                bounds_max,
            )
    for first_midpoint, second_midpoint in itertools.permutations(candidates, 2):
        first = _line_guard(scene_query, clearance_oracle, agent_id, (start, first_midpoint))
        middle = _line_guard(
            scene_query, clearance_oracle, agent_id, (first_midpoint, second_midpoint)
        )
        last = _line_guard(scene_query, clearance_oracle, agent_id, (second_midpoint, end))
        if first.legal and middle.legal and last.legal:
            return _admit_trackable_path(
                GuardedPath(
                    legal=True,
                    path_m=(start, first_midpoint, second_midpoint, end),
                    rewritten=True,
                    reason="public_waypoint_route",
                ),
                bounds_min,
                bounds_max,
            )
    if bounds_min is not None and bounds_max is not None:
        grid_route = _grid_route(
            scene_query, clearance_oracle, agent_id, start, end, bounds_min, bounds_max
        )
        if grid_route is not None:
            return _admit_trackable_path(
                GuardedPath(
                    legal=True,
                    path_m=grid_route,
                    rewritten=True,
                    reason="public_flight_grid_route",
                ),
                bounds_min,
                bounds_max,
            )
    return GuardedPath(legal=False, path_m=path_m, reason="segment_blocked")


def _axis_samples(lower: float, upper: float, step: float) -> tuple[float, ...]:
    count = max(0, math.floor((upper - lower) / step))
    return tuple(lower + step * (index + 0.5) for index in range(count))


def _point_has_clearance(
    clearance_oracle: _EvaluatorStaticClearance,
    point: tuple[float, float, float],
    clearance_m: float = PLANNED_CONTINUOUS_CLEARANCE_M,
) -> bool:
    return clearance_oracle.admits(point, clearance_m)


def _path_length_m(path_m: tuple[tuple[float, float, float], ...]) -> float:
    """Return polyline length without attaching any optimistic speed claim."""

    return sum(math.dist(start, end) for start, end in zip(path_m[:-1], path_m[1:], strict=True))


def _shortcut_guarded_polyline(
    scene_query: Any,
    clearance_oracle: _EvaluatorStaticClearance,
    agent_id: str,
    path_m: tuple[tuple[float, float, float], ...],
) -> tuple[tuple[float, float, float], ...]:
    """Remove grid turns only when the existing full clearance guard approves.

    The grid search deliberately expands a six-connected 1 m lattice, which
    creates many right-angle turns even inside a clear corridor.  Those turns
    make physical execution much slower than the high-level distance model.
    This is a conservative simplifier: every replacement segment is submitted
    to the exact same ray plus swept-clearance guard used to admit the original
    route.  It cannot tunnel through geometry or relax the CF2X envelope.
    """

    if len(path_m) <= 2:
        return path_m
    compact = [path_m[0]]
    current_index = 0
    while current_index < len(path_m) - 1:
        next_index = current_index + 1
        for candidate_index in range(len(path_m) - 1, current_index + 1, -1):
            candidate = _line_guard(
                scene_query,
                clearance_oracle,
                agent_id,
                (path_m[current_index], path_m[candidate_index]),
            )
            if candidate.legal:
                next_index = candidate_index
                break
        compact.append(path_m[next_index])
        current_index = next_index
    return tuple(compact)


def _densify_for_physics_tracking(
    path_m: tuple[tuple[float, float, float], ...],
) -> tuple[tuple[float, float, float], ...]:
    """Bound controller target separation without altering guarded geometry.

    A collision-free centreline does not prove that the current CF2X waypoint
    controller can track a long segment without cutting a corner.  The added
    points are collinear samples of already guarded segments; this neither
    forms a new shortcut nor relaxes the 0.30 m clearance condition.
    """

    if len(path_m) < 2:
        return path_m
    expanded = [path_m[0]]
    for start, end in zip(path_m[:-1], path_m[1:], strict=True):
        length = math.dist(start, end)
        segment_count = max(1, math.ceil(length / MAX_PHYSICS_WAYPOINT_SPAN_M))
        for segment_index in range(1, segment_count + 1):
            fraction = segment_index / segment_count
            expanded.append(
                tuple(start[axis] + fraction * (end[axis] - start[axis]) for axis in range(3))
            )
    return tuple(expanded)


def _with_trackable_waypoints(path: GuardedPath) -> GuardedPath:
    """Preserve a legal guard decision while making its path trackable."""

    if not path.legal:
        return path
    return GuardedPath(
        legal=True,
        path_m=_densify_for_physics_tracking(path.path_m),
        rewritten=path.rewritten,
        reason=path.reason,
    )


def _within_control_bounds(
    path_m: tuple[tuple[float, float, float], ...],
    bounds_min: tuple[float, float, float] | None,
    bounds_max: tuple[float, float, float] | None,
) -> bool:
    """Keep high-level commands away from an ESDF component's outer edge.

    The route guard protects against geometry, whereas the component bounds
    protect the flight-space admission.  A public view on the component edge
    left no room for position tolerance and momentum in the r17 smoke.  This
    is an admission constraint, not an execution-time clipping rule.
    """

    if bounds_min is None or bounds_max is None:
        return True
    return all(
        all(
            bounds_min[axis] + FLIGHT_CONTROL_BOUNDARY_MARGIN_M
            <= point[axis]
            <= bounds_max[axis] - FLIGHT_CONTROL_BOUNDARY_MARGIN_M
            for axis in range(3)
        )
        for point in path_m
    )


def _admit_trackable_path(
    path: GuardedPath,
    bounds_min: tuple[float, float, float] | None,
    bounds_max: tuple[float, float, float] | None,
) -> GuardedPath:
    """Fail closed when an otherwise clear path lacks control-boundary room."""

    trackable = _with_trackable_waypoints(path)
    if trackable.legal and not _within_control_bounds(trackable.path_m, bounds_min, bounds_max):
        return GuardedPath(
            legal=False,
            path_m=trackable.path_m,
            rewritten=trackable.rewritten,
            reason="insufficient_control_boundary_margin",
        )
    return trackable


def _grid_route(
    scene_query: Any,
    clearance_oracle: _EvaluatorStaticClearance,
    agent_id: str,
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    bounds_min: tuple[float, float, float],
    bounds_max: tuple[float, float, float],
) -> tuple[tuple[float, float, float], ...] | None:
    """Find a short collision-checked route on a public coarse flight grid."""

    import heapq

    resolution = 1.0
    axes = tuple(
        _axis_samples(bounds_min[index], bounds_max[index], resolution) for index in range(3)
    )
    if any(not axis for axis in axes):
        return None
    indexed_points = tuple(
        ((ix, iy, iz), (x, y, z))
        for ix, x in enumerate(axes[0])
        for iy, y in enumerate(axes[1])
        for iz, z in enumerate(axes[2])
    )
    point_admission = clearance_oracle.admits_many(
        tuple(point for _, point in indexed_points), PLANNED_CONTINUOUS_CLEARANCE_M
    )
    grid_points = {
        key: point
        for (key, point), admitted in zip(indexed_points, point_admission, strict=True)
        if admitted
    }
    if not grid_points:
        return None

    def visible(left: tuple[float, float, float], right: tuple[float, float, float]) -> bool:
        return _line_guard(scene_query, clearance_oracle, agent_id, (left, right)).legal

    start_candidates = sorted(
        (
            (math.dist(start, point), key, point)
            for key, point in grid_points.items()
            if math.dist(start, point) <= 2.0 and visible(start, point)
        ),
        key=lambda row: row[0],
    )
    end_candidates = {
        key
        for _, key, point in sorted(
            (
                (math.dist(end, point), key, point)
                for key, point in grid_points.items()
                if math.dist(end, point) <= 2.0 and visible(point, end)
            ),
            key=lambda row: row[0],
        )
    }
    if not start_candidates or not end_candidates:
        return None

    frontier: list[tuple[float, tuple[int, int, int]]] = []
    predecessor: dict[tuple[int, int, int], tuple[int, int, int] | None] = {}
    for _, key, _ in start_candidates[:32]:
        predecessor[key] = None
        heapq.heappush(frontier, (0.0, key))
    goal: tuple[int, int, int] | None = None
    while frontier and len(predecessor) <= 12000:
        _, current = heapq.heappop(frontier)
        if current in end_candidates:
            goal = current
            break
        for axis in range(3):
            for direction in (-1, 1):
                neighbor = list(current)
                neighbor[axis] += direction
                neighbor_key = tuple(neighbor)
                if neighbor_key not in grid_points or neighbor_key in predecessor:
                    continue
                if not visible(grid_points[current], grid_points[neighbor_key]):
                    continue
                predecessor[neighbor_key] = current
                priority = math.dist(grid_points[neighbor_key], end)
                heapq.heappush(frontier, (priority, neighbor_key))
    if goal is None:
        return None
    keys = [goal]
    while predecessor[keys[-1]] is not None:
        keys.append(predecessor[keys[-1]])  # type: ignore[arg-type]
    keys.reverse()
    dense_route = (start, *(grid_points[key] for key in keys), end)
    return _shortcut_guarded_polyline(scene_query, clearance_oracle, agent_id, dense_route)


def _select_smoke_positions(
    route_guard: Callable[[str, tuple[tuple[float, float, float], ...]], GuardedPath],
    positions: tuple[tuple[float, float, float], ...],
    fleet_size: int,
    transit_timing_model: ConservativeTransitTimingModel,
    decision_duration_s: float,
    observe_dwell_s: float,
    candidate_limit: int,
    minimum_feasible_candidates: int,
    position_order_offset: int = 0,
) -> tuple[tuple[tuple[float, float, float], ...], tuple[tuple[float, float, float], ...]]:
    """Select public views with multiple guard- and budget-feasible assignments.

    The aerial-depth audit gives valid sensor poses, not a route plan.  Using
    the first and last poses as waypoints made the old smoke fail closed on
    ordinary walls.  We search only the public pose set and ask the same
    runtime line guard and decision-time budget used by candidate construction
    to validate every start-to-frontier edge.  For a comparable P07 pilot, it
    also proves that the shared cyclic candidate pool has at least two legal
    simultaneous assignments before private targets exist.  The candidate
    builder still retains other infeasible assignments in its failure
    denominator. A
    recorded enumeration offset is available only to collect distinct,
    public-route transit calibration probes; it is not a policy feature and
    must stay at its frozen default in comparable P07 baseline episodes. This
    does not add a planner or inspect targets; it merely prevents a
    deliberately impossible engineering smoke.
    """

    if fleet_size < 1 or len(positions) < fleet_size + candidate_limit:
        raise ValueError("not enough public view positions for the requested fleet")
    if candidate_limit < fleet_size:
        raise ValueError("candidate limit must be at least fleet size")
    if minimum_feasible_candidates < 1 or minimum_feasible_candidates > candidate_limit:
        raise ValueError("invalid minimum feasible-candidate requirement")
    if decision_duration_s <= observe_dwell_s:
        raise ValueError("smoke route selector needs a positive transit-time budget")

    admission_audit: defaultdict[str, int] = defaultdict(int)

    def _admitted_leg(
        agent_id: str,
        start: tuple[float, float, float],
        frontier: tuple[float, float, float],
    ) -> GuardedPath | None:
        admission_audit["leg_attempts"] += 1
        # A guarded route cannot be shorter than its straight-line lower bound.
        # Rejecting this case before ray queries preserves the time budget and
        # avoids constructing a full flight grid for a physically impossible
        # smoke-test assignment.
        if (
            transit_timing_model.estimate_seconds((start, frontier)) + observe_dwell_s
            > decision_duration_s
        ):
            admission_audit["leg_lower_bound_budget_rejected"] += 1
            return None
        guarded = route_guard(agent_id, (start, frontier))
        travel_s = transit_timing_model.estimate_seconds(guarded.path_m)
        if not guarded.legal:
            admission_audit[f"leg_guard_rejected:{guarded.reason or 'unspecified'}"] += 1
            return None
        if travel_s + observe_dwell_s > decision_duration_s + 1.0e-9:
            admission_audit["leg_guarded_route_budget_rejected"] += 1
            return None
        admission_audit["leg_admitted"] += 1
        return guarded

    def _admitted_assignment(
        starts: tuple[tuple[float, float, float], ...],
        frontier_indices: tuple[int, ...],
    ) -> bool:
        admission_audit["joint_assignment_attempts"] += 1
        guarded_legs = tuple(
            _admitted_leg(
                f"uav{agent_index}",
                starts[agent_index],
                positions[frontier_indices[agent_index]],
            )
            for agent_index in range(fleet_size)
        )
        if any(leg is None for leg in guarded_legs):
            admission_audit["joint_assignment_leg_rejected"] += 1
            return False
        legal_legs = tuple(leg for leg in guarded_legs if leg is not None)
        synchronized = assess_synchronized_separation(
            tuple(
                TimedPolyline(
                    f"uav{agent_index}",
                    leg.path_m,
                    0.0,
                    transit_timing_model.estimate_seconds(leg.path_m),
                )
                for agent_index, leg in enumerate(legal_legs)
            ),
            minimum_separation_m=CF2X_MIN_INTER_AGENT_SEPARATION_M,
        )
        if not synchronized.admitted:
            admission_audit["joint_assignment_separation_rejected"] += 1
            return False
        admission_audit["joint_assignment_admitted"] += 1
        return True

    indices = tuple(range(len(positions)))
    normalized_offset = position_order_offset % len(indices)
    indices = indices[normalized_offset:] + indices[:normalized_offset]
    for start_indices in itertools.combinations(indices, fleet_size):
        remaining = tuple(index for index in indices if index not in start_indices)
        for frontier_indices in itertools.combinations(remaining, fleet_size):
            starts = tuple(positions[index] for index in start_indices)
            for offset in range(fleet_size):
                selected_frontier_indices = tuple(
                    frontier_indices[(offset + agent_index) % fleet_size]
                    for agent_index in range(fleet_size)
                )
                if not _admitted_assignment(starts, selected_frontier_indices):
                    continue
                admission_audit["first_assignment_admitted"] += 1
                # Candidate 0 is the admitted assignment.  Candidate 1 in the
                # shared cyclic pool shifts every destination by one frontier.
                # When the pool has room, find a new final frontier; when it is
                # exactly fleet-sized, test its cyclic wraparound.  No target,
                # evaluator score or learned policy participates in this search.
                if candidate_limit == fleet_size:
                    continuation_indices = (selected_frontier_indices[0],)
                else:
                    continuation_indices = tuple(
                        index
                        for index in remaining
                        if index not in selected_frontier_indices
                    )
                for continuation in continuation_indices:
                    admission_audit["continuation_assignment_attempts"] += 1
                    next_assignment = (
                        selected_frontier_indices[1:] + (continuation,)
                    )
                    if not _admitted_assignment(starts, next_assignment):
                        continue
                    admission_audit["continuation_assignment_admitted"] += 1
                    ordered_frontiers = selected_frontier_indices + (
                        () if candidate_limit == fleet_size else (continuation,)
                    )
                    ordered_frontiers += tuple(
                        index
                        for index in remaining
                        if index not in ordered_frontiers
                    )
                    ordered_frontiers = ordered_frontiers[:candidate_limit]
                    if len(ordered_frontiers) != candidate_limit:
                        raise RuntimeError("candidate-frontier construction lost a public position")
                    return starts, tuple(positions[index] for index in ordered_frontiers)
    raise CandidateHeadroomError(
        "no public view-position combination has the required P07 strategy headroom "
        f"(feasible>={minimum_feasible_candidates})",
        {
            "candidate_limit": candidate_limit,
            "fleet_size": fleet_size,
            "minimum_feasible_candidates": minimum_feasible_candidates,
            "public_position_count": len(positions),
            **admission_audit,
        },
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--collision-usd", type=Path, required=True)
    parser.add_argument("--camera-positions-json", type=Path, required=True)
    parser.add_argument(
        "--transit-time-model-json",
        type=Path,
        required=True,
        help="Immutable CALIBRATION_PASS artifact from calibrate_hm3d_cf2x_transit_timing.py.",
    )
    parser.add_argument(
        "--communication-contract-json",
        type=Path,
        default=DEFAULT_COMMUNICATION_CONTRACT,
        help=(
            "Public range/LOS, packet timing and admission contract. The complete "
            "payload and digest are embedded in the worker record."
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--strategy",
        choices=(
            "random",
            "frontier_3d",
            "greedy",
            "auction",
            "single_rl",
            "strong_planner",
            "evaluator_oracle",
        ),
        required=True,
    )
    parser.add_argument("--fleet-size", type=int, choices=(2, 4, 6), default=2)
    parser.add_argument(
        "--candidate-limit",
        type=int,
        default=4,
        help="Number of common public multi-UAV candidates built before any strategy ranks them.",
    )
    parser.add_argument("--action-budget-s", type=float, default=20.0)
    parser.add_argument(
        "--execution-deadline-s",
        type=float,
        default=None,
        help=(
            "Short physical deadline for a calibration-only censored transit probe. "
            "Candidate planning and the action token retain --action-budget-s; this cannot "
            "be combined with private targets or a formal comparison."
        ),
    )
    parser.add_argument(
        "--receipt-time-tolerance-s",
        type=float,
        default=RECEIPT_TIME_TOLERANCE_S,
        help="Maximum planned-versus-receipt timing error eligible for RFG replay.",
    )
    parser.add_argument("--arrival-tolerance-m", type=float, default=0.10)
    parser.add_argument("--physics-dt-s", type=float, default=1.0 / 120.0)
    parser.add_argument(
        "--smoke-position-order-offset",
        type=int,
        default=0,
        help=(
            "Public-view enumeration offset for target-free transit calibration only. "
            "Formal comparable P07 episodes keep the frozen default of zero."
        ),
    )
    parser.add_argument("--random-key", type=int, default=20260801)
    parser.add_argument(
        "--episode-id",
        default=None,
        help="Frozen public episode identifier; required for comparable private-task probes.",
    )
    parser.add_argument(
        "--context-id",
        default=None,
        help="Frozen public context identifier; required for comparable private-task probes.",
    )
    parser.add_argument(
        "--private-target-count",
        type=int,
        default=0,
        help=(
            "Positive values enable evaluator-private one-decision P07 scoring. "
            "Zero keeps the target-free engineering smoke."
        ),
    )
    parser.add_argument("--private-target-candidate-count", type=int, default=480)
    parser.add_argument("--private-target-seed", type=int, default=20260802)
    parser.add_argument(
        "--single-rl-checkpoint",
        type=Path,
        default=None,
        help=(
            "Train-split-provenanced RB-SF-SAC checkpoint required only for the archive-free "
            "single_rl weak baseline."
        ),
    )
    parser.add_argument(
        "--emit-single-rl-training-transition",
        action="store_true",
        help=(
            "Attach one train-only, receipt-backed terminal transition for the ordinary "
            "single-RL baseline trainer. Requires a real evaluator-private task, the train "
            "partition, and a non-oracle selector."
        ),
    )
    parser.add_argument("--cf2x-usd", type=Path, default=DRONE_USD)
    AppLauncher.add_app_launcher_args(parser)
    return parser


def _load_transit_timing_model(path: Path) -> ConservativeTransitTimingModel:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != "hm3d-cf2x-transit-timing-calibration-v1"
        or payload.get("status") != "CALIBRATION_PASS"
        or not isinstance(payload.get("time_model"), dict)
    ):
        raise ValueError("transit time-model evidence is not a passed calibration artifact")
    return ConservativeTransitTimingModel.from_dict(payload["time_model"])


ARGS = _parser().parse_args()
APP = AppLauncher(ARGS)
SIMULATION_APP = APP.app


def main() -> int:
    import omni.physx
    import omni.usd
    import torch
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab_contrib.assets import Multirotor
    from pxr import Gf, UsdGeom

    if (
        ARGS.action_budget_s <= 0.0
        or ARGS.arrival_tolerance_m <= 0.0
        or ARGS.physics_dt_s <= 0.0
        or ARGS.receipt_time_tolerance_s < 0.0
    ):
        raise ValueError(
            "action budget, arrival tolerance, physics step and receipt tolerance must be valid"
        )
    if ARGS.execution_deadline_s is not None and not (
        0.0 < ARGS.execution_deadline_s < ARGS.action_budget_s
    ):
        raise ValueError("calibration execution deadline must lie in (0, action budget)")
    if ARGS.arrival_tolerance_m > TERMINAL_SETTLE_CLEARANCE_MARGIN_M:
        raise ValueError("arrival tolerance cannot exceed the reserved terminal clearance margin")
    if ARGS.candidate_limit < ARGS.fleet_size:
        raise ValueError("candidate limit must be at least fleet size")
    if ARGS.private_target_count < 0 or ARGS.private_target_candidate_count < 1:
        raise ValueError("private target counts must be non-negative and positive respectively")
    if (
        ARGS.private_target_count
        and ARGS.private_target_candidate_count < ARGS.private_target_count
    ):
        raise ValueError("private target candidate count must cover target count")
    if ARGS.private_target_seed < 0:
        raise ValueError("private target seed must be non-negative")
    if ARGS.private_target_count and (not ARGS.episode_id or not ARGS.context_id):
        raise ValueError(
            "private target scoring requires explicit --episode-id and --context-id "
            "so every strategy can be bound to the same task instance"
        )
    if ARGS.strategy == "single_rl" and ARGS.single_rl_checkpoint is None:
        raise ValueError("single_rl requires a train-provenanced --single-rl-checkpoint")
    if ARGS.strategy == "evaluator_oracle" and not ARGS.private_target_count:
        raise ValueError("evaluator_oracle requires an evaluator-private target task")
    if ARGS.emit_single_rl_training_transition and (
        not ARGS.private_target_count
        or ARGS.split != "train"
        or ARGS.strategy == "evaluator_oracle"
    ):
        raise ValueError(
            "single-RL training transition requires private targets, --split train, and a "
            "non-oracle strategy"
        )
    if ARGS.execution_deadline_s is not None and ARGS.private_target_count:
        raise ValueError("calibration timeout probes cannot use evaluator-private targets")
    execution_deadline_s = ARGS.execution_deadline_s or ARGS.action_budget_s
    calibration_only_timeout_probe = ARGS.execution_deadline_s is not None
    paths = {
        "collision": ARGS.collision_usd.expanduser().resolve(),
        "poses": ARGS.camera_positions_json.expanduser().resolve(),
        "timing": ARGS.transit_time_model_json.expanduser().resolve(),
        "communication": ARGS.communication_contract_json.expanduser().resolve(),
        "cf2x": ARGS.cf2x_usd.expanduser().resolve(),
        "output": ARGS.output.expanduser().resolve(),
    }
    for name in ("collision", "poses", "timing", "communication", "cf2x"):
        if not paths[name].is_file():
            raise FileNotFoundError(f"missing {name}: {paths[name]}")
    if paths["output"].exists():
        raise FileExistsError(f"refusing to overwrite runtime evidence: {paths['output']}")
    communication_contract = HM3DCommunicationContract.from_path(paths["communication"])
    communication_network = communication_contract.network
    communication_message_policy = communication_contract.message_policy
    source = json.loads(paths["poses"].read_text(encoding="utf-8"))
    if not isinstance(source, dict) or source.get("scene_id") != ARGS.scene_id:
        raise ValueError("camera-position source does not match scene")
    public_positions = [
        _as_point(row.get("camera_position_w_m"), "camera_position_w_m")
        for row in source.get("views", [])
    ]
    if len(public_positions) < ARGS.fleet_size * 2:
        raise ValueError("execution smoke needs at least two public positions per UAV")
    transit_timing_model = _load_transit_timing_model(paths["timing"])
    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    if stage is None:
        raise RuntimeError("Isaac Sim did not create a USD stage")
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    collision_root = UsdGeom.Xform.Define(stage, "/World/HM3DCollision")
    collision_root.GetPrim().GetReferences().AddReference(str(paths["collision"]))
    UsdGeom.Xform.Define(stage, "/World/P07Agents")
    for _ in range(12):
        SIMULATION_APP.update()
    sim = SimulationContext(
        SimulationCfg(dt=ARGS.physics_dt_s, device=ARGS.device, enable_scene_query_support=True)
    )
    # PhysX only instantiates referenced static colliders on reset.  Route
    # admission before this call falsely reports every segment as blocked.
    sim.reset()
    scene_query = MemoizedRaycastClosestQuery(omni.physx.get_physx_scene_query_interface())
    safety_field_start = time.perf_counter()
    private_mesh, clearance_field, clearance_field_summary = _build_conservative_clearance_field(
        paths["collision"]
    )
    clearance_oracle = _EvaluatorStaticClearance(clearance_field, private_mesh)
    safety_field_elapsed_s = time.perf_counter() - safety_field_start
    bounds = source.get("flight_space", source).get("free_bounds_min_m")
    if not isinstance(bounds, list):
        bounds_source = json.loads(
            (paths["poses"].parent / "flight_space_esdf_audit_twosided.json").read_text(
                encoding="utf-8"
            )
        )
        flight_space = bounds_source.get("flight_space", {})
    else:
        flight_space = source.get("flight_space", {})
    bounds_min = _as_point(flight_space.get("free_bounds_min_m"), "free_bounds_min_m")
    bounds_max = _as_point(flight_space.get("free_bounds_max_m"), "free_bounds_max_m")
    print("[P07] static collision world ready; route admission begins", flush=True)
    route_admission_start = time.perf_counter()
    route_guard_cache: dict[tuple[tuple[float, float, float], ...], GuardedPath] = {}
    route_guard_cache_hits = 0

    def cached_routed_guard(
        agent_id: str, path_m: tuple[tuple[float, float, float], ...]
    ) -> GuardedPath:
        nonlocal route_guard_cache_hits
        cached = route_guard_cache.get(path_m)
        if cached is not None:
            route_guard_cache_hits += 1
            return cached
        guarded = _routed_guard(
            scene_query,
            clearance_oracle,
            tuple(public_positions),
            agent_id,
            path_m,
            bounds_min,
            bounds_max,
        )
        route_guard_cache[path_m] = guarded
        return guarded

    starts, frontiers = _select_smoke_positions(
        cached_routed_guard,
        tuple(public_positions),
        ARGS.fleet_size,
        transit_timing_model=transit_timing_model,
        decision_duration_s=ARGS.action_budget_s,
        observe_dwell_s=0.5,
        candidate_limit=ARGS.candidate_limit,
        minimum_feasible_candidates=P07_MINIMUM_FEASIBLE_CANDIDATES,
        position_order_offset=ARGS.smoke_position_order_offset,
    )
    if ARGS.candidate_limit > len(frontiers):
        raise ValueError(
            "candidate limit exceeds target-independent public frontiers: "
            f"requested={ARGS.candidate_limit}, available={len(frontiers)}"
        )
    route_admission_elapsed_s = time.perf_counter() - route_admission_start
    print(
        f"[P07] route admission complete in {route_admission_elapsed_s:.3f}s; "
        "public candidate-pool construction begins",
        flush=True,
    )
    initial_relay_graph = _initial_relay_graph(scene_query, starts)
    public_context = PublicMethodContext(
        context_id=ARGS.context_id or f"p07-smoke-{ARGS.scene_id}-{ARGS.strategy}",
        episode_id=ARGS.episode_id or f"p07-smoke-{ARGS.scene_id}-{uuid.uuid4().hex}",
        decision_id="decision0",
        agent_features=tuple((f"uav{index}", (1.0, 1.0)) for index in range(ARGS.fleet_size)),
        public_features=(("sparse_range_schedule_hz", 10.0),),
        budget=(("time_remaining_s", ARGS.action_budget_s),),
    )
    state = PublicSearchState(
        context=public_context,
        agents=tuple(
            PublicAgentPose(
                f"uav{index}",
                starts[index],
                1.0,
                sum(initial_relay_graph.adjacency[index]),
            )
            for index in range(ARGS.fleet_size)
        ),
        frontiers=tuple(
            PublicFrontier(f"frontier{index}", point, 1.0, 0.1)
            for index, point in enumerate(frontiers)
        ),
        decision_start_s=0.0,
        decision_duration_s=ARGS.action_budget_s,
        transit_timing_model=transit_timing_model,
        observe_dwell_s=0.5,
    )
    # The common planning guard is defined on the static HM3D collision world.
    # Spawned vehicles are dynamic execution bodies, not obstacles that may
    # silently alter which public candidates a method was allowed to rank.
    candidate_pool_start = time.perf_counter()
    candidate_separation_admission: dict[str, dict[str, object]] = {}

    def joint_fleet_guard(candidate: CandidateFragmentManifest) -> str | None:
        transit_routes = tuple(
            TimedPolyline(
                fragment.agent_id,
                tuple(fragment.path),
                fragment.planned_start,
                fragment.planned_end,
            )
            for fragment in candidate.fragments
            if fragment.type_signature.fragment_type == "transit"
        )
        assessment = assess_synchronized_separation(
            transit_routes,
            minimum_separation_m=CF2X_MIN_INTER_AGENT_SEPARATION_M,
        )
        candidate_separation_admission[candidate.candidate_id] = assessment.to_public_dict()
        return None if assessment.admitted else "synchronized_fleet_separation"

    pool = build_public_candidate_pool(
        state,
        cached_routed_guard,
        candidate_limit=ARGS.candidate_limit,
        joint_guard=joint_fleet_guard,
        minimum_feasible_candidates=P07_MINIMUM_FEASIBLE_CANDIDATES,
    )
    candidate_pool_elapsed_s = time.perf_counter() - candidate_pool_start
    print(
        f"[P07] candidate pool complete in {candidate_pool_elapsed_s:.3f}s; "
        "evaluator task admission begins",
        flush=True,
    )
    private_target_generation = None
    if ARGS.private_target_count:
        # A target-independent candidate pool is fixed before any strategy is
        # allowed to rank it.  These are evaluator-only reference witnesses:
        # each is attached to one already guarded public candidate endpoint,
        # while target truth stays in this process and is never serialized.
        reference_observations: list[ObservationWitness] = []
        dwell_seconds = 0.4
        reference_slot = 0
        for manifest_index, candidate in enumerate(pool):
            if not candidate.feasible:
                continue
            for fragment in candidate.fragments:
                if fragment.type_signature.fragment_type != "observation":
                    continue
                reference_agent = f"evaluator-reference-{manifest_index}-{fragment.agent_id}"
                start_s = reference_slot * (dwell_seconds + 1.0)
                position = fragment.path[0]
                for sample_index in range(5):
                    reference_observations.append(
                        ObservationWitness(
                            source_observation_id=(
                                f"reference-{manifest_index}-{fragment.agent_id}-{sample_index}"
                            ),
                            episode_id=public_context.episode_id,
                            agent_id=reference_agent,
                            timestamp_seconds=start_s + sample_index * 0.1,
                            sensor_position=position,
                            forward_axis=(1.0, 0.0, 0.0),
                            up_axis=(0.0, 0.0, 1.0),
                        )
                    )
                reference_slot += 1
        if not reference_observations:
            raise RuntimeError("no feasible public endpoint available for private task admission")
        private_sensor_contract = SearchSensorContract(
            min_range_m=0.8,
            max_range_m=8.0,
            horizontal_fov_degrees=360.0,
            vertical_fov_degrees=90.0,
            min_surface_facing_cosine=0.15,
            dwell_seconds=dwell_seconds,
            max_sample_gap_seconds=0.15,
        )

        def evaluator_los(
            source: tuple[float, float, float], target: tuple[float, float, float]
        ) -> bool:
            distance = math.dist(source, target)
            if distance <= 1.0e-9:
                return False
            direction = tuple((target[axis] - source[axis]) / distance for axis in range(3))
            hit = scene_query.raycast_closest(source, direction, distance + 0.08)
            return bool(
                hit.get("hit")
                and str(hit.get("rigidBody", "")).startswith("/World/HM3DCollision/")
                and abs(float(hit.get("distance", math.inf)) - distance) <= 0.08
            )

        private_task_recipe = {
            "scene_id": ARGS.scene_id,
            "episode_id": public_context.episode_id,
            "target_seed": ARGS.private_target_seed,
            "target_count": ARGS.private_target_count,
            "surface_candidate_count": ARGS.private_target_candidate_count,
            "sensor_contract": private_sensor_contract.to_method_contract(),
        }
        private_target_generation = generate_private_surface_marker_task(
            scene_id=ARGS.scene_id,
            episode_id=public_context.episode_id,
            task_instance_id=f"p07-private-{canonical_sha256(private_task_recipe)[:20]}",
            mesh=private_mesh,
            sensor_contract=private_sensor_contract,
            reference_observations=tuple(reference_observations),
            line_of_sight=evaluator_los,
            target_count=ARGS.private_target_count,
            surface_candidate_count=ARGS.private_target_candidate_count,
            seed=ARGS.private_target_seed,
        )
    print("CF2X execution begins", flush=True)
    for index, position in enumerate(starts):
        environment = UsdGeom.Xform.Define(stage, f"/World/P07Agents/Env_{index}")
        environment.AddTranslateOp().Set(Gf.Vec3d(*position))
    robot = Multirotor(_multirotor_cfg(paths["cf2x"], ARGS.physics_dt_s))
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
    # Multirotor discovers its device and PhysX handles on the first reset.
    # Keep this initialization before allocating the reset pose tensor; every
    # subsequent candidate rollout performs its own clean reset below.
    sim.reset()
    robot.update(float(sim.cfg.dt))
    root_pose = torch.tensor(
        [[*position, 1.0, 0.0, 0.0, 0.0] for position in starts],
        device=robot.device,
        dtype=torch.float32,
    )

    def execute_from_common_reset(
        candidate: CandidateFragmentManifest,
    ) -> tuple[IsaacCF2XExecutionBackend, Any, Any | None]:
        """Execute one candidate from the frozen physical initial state."""

        candidate_index = tuple(row.manifest_hash for row in pool).index(candidate.manifest_hash)
        token = authorize_manifest(
            public_context,
            pool,
            tuple(row.feasible for row in pool),
            candidate_index,
            token_id=f"p07-token-{uuid.uuid4().hex}",
            issued_at=0.0,
            duration=ARGS.action_budget_s,
        )
        sim.reset()
        robot.update(float(sim.cfg.dt))
        robot.reset()
        robot.write_root_pose_to_sim(root_pose)
        robot.write_root_velocity_to_sim(
            torch.zeros((ARGS.fleet_size, 6), device=robot.device)
        )
        robot.set_thrust_target(
            torch.full(
                (ARGS.fleet_size, int(robot.num_thrusters)),
                HOVER_THRUST_PER_ROTOR_N,
                device=robot.device,
            )
        )
        robot.write_data_to_sim()
        sim.forward()
        robot.update(float(sim.cfg.dt))
        contact.update(float(sim.cfg.dt), force_recompute=True)
        candidate_backend = IsaacCF2XExecutionBackend(
            sim=sim,
            robot=robot,
            contact=contact,
            scene_query=scene_query,
            static_clearance_oracle=clearance_oracle,
            agent_order=tuple(f"uav{index}" for index in range(ARGS.fleet_size)),
            bounds_min_m=bounds_min,
            bounds_max_m=bounds_max,
            arrival_tolerance_m=ARGS.arrival_tolerance_m,
            execution_deadline_s=execution_deadline_s,
            communication_max_range_m=float(communication_network["maximum_range_m"]),
            communication_base_latency_s=float(communication_network["base_latency_s"]),
            communication_per_hop_latency_s=float(
                communication_network["per_hop_latency_s"]
            ),
            communication_loss_probability=float(
                communication_network["loss_probability"]
            ),
            sparse_range_update_hz=float(communication_message_policy["update_hz"]),
            communication_message_ttl_s=float(
                communication_message_policy["time_to_live_s"]
            ),
        )
        candidate_ledger = execute_hm3d_manifest(
            candidate,
            token,
            candidate_backend,
            time_tolerance_s=ARGS.receipt_time_tolerance_s,
            command_path_tolerance_m=0.25,
        )
        candidate_score = None
        if private_target_generation is not None:
            candidate_score = score_private_episode(
                private_target_generation.task,
                candidate_backend.evaluator_observation_witnesses,
                evaluator_los,
                horizon_seconds=ARGS.action_budget_s,
            )
        return candidate_backend, candidate_ledger, candidate_score

    oracle_rollout_summary = None
    if ARGS.strategy == "single_rl":
        assert ARGS.single_rl_checkpoint is not None
        manifest, selection = select_single_rl(
            state,
            pool,
            checkpoint_path=ARGS.single_rl_checkpoint.expanduser().resolve(),
        )
        selection_payload = selection.to_dict()
        backend, ledger, private_score = execute_from_common_reset(manifest)
    elif ARGS.strategy == "evaluator_oracle":
        if private_target_generation is None:
            raise RuntimeError("evaluator_oracle requires a frozen evaluator-private task")
        counterfactuals: list[
            tuple[int, float, int, float, CandidateFragmentManifest, Any, Any]
        ] = []
        for candidate in pool:
            if not candidate.feasible:
                continue
            candidate_backend, candidate_ledger, candidate_score = execute_from_common_reset(
                candidate
            )
            assert candidate_score is not None
            execution = candidate_ledger.to_public_dict()
            completed_safely = int(
                execution["collision_count"] == 0
                and execution["out_of_bounds_count"] == 0
                and execution["failed_fragment_count"] == 0
            )
            counterfactuals.append(
                (
                    completed_safely,
                    candidate_score.confirmed_recall_auc_time,
                    candidate_score.confirmed_target_count,
                    -candidate.cost_hint,
                    candidate,
                    candidate_backend,
                    candidate_ledger,
                )
            )
        if not counterfactuals:
            raise RuntimeError("evaluator oracle has no legal public candidate")
        _, _, _, _, manifest, backend, ledger = max(
            counterfactuals,
            key=lambda row: (row[0], row[1], row[2], row[3], row[4].candidate_id),
        )
        private_score = score_private_episode(
            private_target_generation.task,
            backend.evaluator_observation_witnesses,
            evaluator_los,
            horizon_seconds=ARGS.action_budget_s,
        )
        oracle_rollout_summary = {
            "selection_mode": "counterfactual_actual_receipts_v1",
            "counterfactual_rollout_count": len(counterfactuals),
            "counterfactual_safe_completion_count": sum(row[0] for row in counterfactuals),
            "private_candidate_scores_serialized": False,
            "claim_limit": (
                "Evaluator-only upper bound selected from same-reset, actual PhysX executions. "
                "Private target geometry, unselected receipts and per-candidate scores are omitted."
            ),
        }
        selection_payload = {
            "strategy": "evaluator_oracle",
            "selected_manifest_hash": manifest.manifest_hash,
            "selected_candidate_id": manifest.candidate_id,
            "oracle_only": True,
            **oracle_rollout_summary,
        }
    else:
        manifest, selection = select_public_baseline(
            ARGS.strategy, pool, random_key=ARGS.random_key
        )
        selection_payload = selection.to_dict()
        backend, ledger, private_score = execute_from_common_reset(manifest)
    communication_audit = communication_contract.audit_worker_evidence(
        backend.engineering_diagnostics["communication"],
        backend.engineering_diagnostics["message_delivery"],
    )
    payload = {
        "schema_version": "hm3d-p07-physx-execution-smoke-v2",
        "status": "P07_EXECUTION_SMOKE_COMPLETE",
        "synthetic": False,
        "formal_result": False,
        "p07_task_validity_closed": False,
        "claim_limit": (
            "Calibration-only, target-free censored-transit evidence. It does not authorize "
            "RFG/replay, a weak-baseline ranking, QD result, RFG result, RL result or formal "
            "P07 conclusion."
            if calibration_only_timeout_probe
            else "Target-free execution wiring by default. With --private-target-count, this is "
            "one evaluator-private task-validity probe only; it is not a weak-baseline "
            "ranking, QD result, RFG result, RL result or formal P07 conclusion."
        ),
        "scene_id": ARGS.scene_id,
        "selection_partition": ARGS.split,
        "strategy": ARGS.strategy,
        # Persist the complete public context alongside its digest.  A hash
        # alone detects drift only after two worker records are assembled;
        # retaining this non-sensitive payload lets the assembler reject a
        # malformed single record and makes paired-command review auditable.
        "public_context": public_context.to_dict(),
        "public_context_hash": public_context.digest,
        "public_episode_id": public_context.episode_id,
        "fleet_size": ARGS.fleet_size,
        "candidate_limit": ARGS.candidate_limit,
        "smoke_position_order_offset": ARGS.smoke_position_order_offset,
        "action_budget_s": ARGS.action_budget_s,
        "execution_deadline_s": execution_deadline_s,
        "calibration_only_timeout_probe": calibration_only_timeout_probe,
        "receipt_time_tolerance_s": ARGS.receipt_time_tolerance_s,
        "arrival_tolerance_m": ARGS.arrival_tolerance_m,
        "physics_dt_s": ARGS.physics_dt_s,
        "communication_contract": communication_contract.to_dict(),
        "communication_contract_sha256": communication_contract.digest,
        "communication_contract_audit": communication_audit,
        "collision_usd_sha256": _sha256(paths["collision"]),
        "cf2x_usd_sha256": _sha256(paths["cf2x"]),
        "camera_position_source_sha256": _sha256(paths["poses"]),
        "transit_time_model_sha256": _sha256(paths["timing"]),
        "public_candidate_pool_hash": canonical_sha256([row.to_dict() for row in pool]),
        "public_candidate_pool_counts": {
            "total": len(pool),
            "feasible": sum(row.feasible for row in pool),
            "infeasible": sum(not row.feasible for row in pool),
            "required_minimum_feasible": P07_MINIMUM_FEASIBLE_CANDIDATES,
        },
        "engineering_debug": {
            "static_world_planning": True,
            "static_raycast_cache": {
                "physics_raycast_calls": scene_query.stats.physics_raycast_calls,
                "raycast_cache_hits": scene_query.stats.raycast_cache_hits,
                "cached_unique_rays": scene_query.stats.cached_unique_rays,
            },
            "public_route_guard_cache": {
                "hits": route_guard_cache_hits,
                "unique_paths": len(route_guard_cache),
            },
            "route_admission_elapsed_s": route_admission_elapsed_s,
            "candidate_pool_elapsed_s": candidate_pool_elapsed_s,
            "clearance_field_build_elapsed_s": safety_field_elapsed_s,
            "candidate_safety_admission": {
                "collision_envelope": clearance_field_summary,
                "static_clearance_query": clearance_oracle.to_public_dict(),
                "minimum_inter_agent_separation_m": CF2X_MIN_INTER_AGENT_SEPARATION_M,
                "synchronized_separation_by_candidate": candidate_separation_admission,
                "claim_limit": (
                    "Evaluator-side static-collision and planned-trajectory admission only. "
                    "It is not a guarantee against unmodeled disturbances or a physical result."
                ),
            },
            "transit_time_model": transit_timing_model.to_dict(),
            "initial_public_relay_graph": initial_relay_graph.to_dict(),
            "selected_transit_time_estimates_s": {
                fragment.agent_id: transit_timing_model.estimate_seconds(fragment.path)
                for fragment in manifest.fragments
                if fragment.type_signature.fragment_type == "transit"
            },
            "selected_manifest": manifest.to_dict(),
            "selected_transit_path_lengths_m": {
                fragment.agent_id: _path_length_m(fragment.path)
                for fragment in manifest.fragments
                if fragment.type_signature.fragment_type == "transit"
            },
            "execution": backend.engineering_diagnostics,
        },
        "selection": selection_payload,
        "execution": ledger.to_public_dict(),
    }
    if private_target_generation is not None and private_score is not None:
        payload["evaluator_private_task_probe"] = {
            "status": "P07_PRIVATE_EPISODE_PROBE_COMPLETE",
            "target_generation": private_target_generation.to_evaluator_aggregate(),
            "task_recipe_hash": canonical_sha256(private_task_recipe),
            "score": private_score.to_evaluator_aggregate(),
            "selection_after_task_freeze": True,
            "claim_limit": (
                "Private truth remained evaluator-side. One selected candidate and one "
                "decision horizon cannot establish a baseline ranking or close P07."
            ),
        }
    if ARGS.emit_single_rl_training_transition:
        assert private_score is not None
        payload["single_rl_training_transition"] = build_single_rl_training_transition(
            state,
            pool,
            manifest,
            scene_id=ARGS.scene_id,
            execution=payload["execution"],
            confirmed_recall_auc_time=private_score.confirmed_recall_auc_time,
            duration_s=ARGS.action_budget_s,
        )
    payload["runtime_record_sha256"] = canonical_sha256(payload)
    _write_new_json(paths["output"], payload)
    print(
        json.dumps(
            {
                "status": payload["status"],
                "output": str(paths["output"]),
                "execution": payload["execution"],
            },
            sort_keys=True,
        )
    )
    return 0


def _write_failure_evidence(error: BaseException) -> None:
    """Persist an immutable failure denominator when the isolated worker exits early."""

    output = ARGS.output.expanduser().resolve()
    if output.exists():
        return
    input_paths = {
        "collision_usd": ARGS.collision_usd.expanduser().resolve(),
        "camera_positions": ARGS.camera_positions_json.expanduser().resolve(),
        "transit_time_model": ARGS.transit_time_model_json.expanduser().resolve(),
        "communication_contract": ARGS.communication_contract_json.expanduser().resolve(),
        "cf2x_usd": ARGS.cf2x_usd.expanduser().resolve(),
    }
    failure_message = str(error)
    headroom_failure = (
        "required P07 strategy headroom" in failure_message
        or "lacks strategy headroom" in failure_message
    )
    payload: dict[str, Any] = {
        "schema_version": "hm3d-p07-physx-execution-smoke-v2",
        "status": "P07_EXECUTION_SMOKE_FAILED",
        "synthetic": False,
        "formal_result": False,
        "p07_task_validity_closed": False,
        "claim_limit": (
            "Immutable engineering failure denominator only. It is not a task score, "
            "baseline result, QD result, RFG result, RL result or P07 conclusion."
        ),
        "scene_id": ARGS.scene_id,
        "selection_partition": ARGS.split,
        "strategy": ARGS.strategy,
        "fleet_size": ARGS.fleet_size,
        "candidate_limit": ARGS.candidate_limit,
        "smoke_position_order_offset": ARGS.smoke_position_order_offset,
        "action_budget_s": ARGS.action_budget_s,
        "arrival_tolerance_m": ARGS.arrival_tolerance_m,
        "input_sha256": {
            name: _sha256(path) if path.is_file() else None for name, path in input_paths.items()
        },
        "failure": {
            "exception_type": type(error).__name__,
            "message": failure_message,
            "failure_code": (
                "P07_CANDIDATE_HEADROOM_INVALID" if headroom_failure else "P07_RUNTIME_ERROR"
            ),
        },
    }
    if isinstance(error, CandidateHeadroomError):
        payload["candidate_headroom_admission_audit"] = error.admission_audit
    payload["runtime_record_sha256"] = canonical_sha256(payload)
    _write_new_json(output, payload)


def _entrypoint() -> int:
    """Exit a completed isolated Kit worker without invoking its Windows shutdown path.

    Isaac Sim can block in ``SimulationApp.close()`` after a PhysX exception.
    That used to hide the only useful evidence, namely the originating Python
    traceback.  The runner is deliberately one-process-per-attempt and writes
    its immutable success record before returning from ``main``.  Therefore it
    follows the already-qualified H15 worker pattern: flush first and let the
    operating system reclaim the isolated Kit process.
    """

    try:
        exit_code = main()
    except BaseException as error:
        try:
            _write_failure_evidence(error)
        except BaseException:
            traceback.print_exc()
        traceback.print_exc()
        exit_code = 2
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)


if __name__ == "__main__":
    raise SystemExit(_entrypoint())
