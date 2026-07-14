"""S4/S5 descriptor-internal role/segment executor for the E0-hard gate.

This module is intentionally small.  It is not a trained policy and it does not
claim live IsaacLab success.  Its job is to make the E0-hard behavior-authority
question executable:

    desc_prime/gene -> neural role/segment executor -> bounded 3D commands

The audit script then checks whether those commands survive the minimal
hover-PD/safety mediation proxy and whether the two legal S4 descriptors have
weak directional controllability.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


S4_DESCRIPTOR_AXES = ("z_span_tail_mean_m", "mean_pairwise_distance_tail_3d_m")


def _as_float_array(values: Any, *, shape: tuple[int, ...] | None = None) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if shape is not None:
        array = array.reshape(shape)
    return array


def _safe_norm(values: np.ndarray, axis: int | None = None) -> np.ndarray | float:
    return np.linalg.norm(values, axis=axis)


def _unit_vectors_xy(points_xyz: np.ndarray) -> np.ndarray:
    centroid = np.mean(points_xyz[:, :2], axis=0)
    radial = points_xyz[:, :2] - centroid[None, :]
    norms = np.linalg.norm(radial, axis=1, keepdims=True)
    fallback_angles = np.linspace(0.0, 2.0 * np.pi, points_xyz.shape[0], endpoint=False)
    fallback = np.stack([np.cos(fallback_angles), np.sin(fallback_angles)], axis=1)
    return np.where(norms > 1e-8, radial / np.maximum(norms, 1e-8), fallback)


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.maximum(np.sum(exp, axis=axis, keepdims=True), 1e-12)


def _pairwise_distances(points_xyz: np.ndarray) -> np.ndarray:
    values: list[float] = []
    for i in range(points_xyz.shape[0]):
        for j in range(i + 1, points_xyz.shape[0]):
            values.append(float(np.linalg.norm(points_xyz[i] - points_xyz[j])))
    return np.asarray(values, dtype=np.float64)


def _points_xyz(values: Any) -> np.ndarray:
    points = np.asarray(values, dtype=np.float64)
    if points.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    points = points.reshape((-1, points.shape[-1]))
    if points.shape[1] < 2:
        return np.zeros((0, 3), dtype=np.float64)
    if points.shape[1] == 2:
        z = np.zeros((points.shape[0], 1), dtype=np.float64)
        return np.concatenate([points[:, :2], z], axis=1)
    return points[:, :3].astype(np.float64)


def _role_weights_from_persistent_offset(config: "S4S5ExecutorConfig", offset: np.ndarray) -> np.ndarray:
    xy_norm = np.linalg.norm(offset[:, :2], axis=1)
    z_abs = np.abs(offset[:, 2])
    logits = np.zeros((offset.shape[0], int(config.num_roles)), dtype=np.float64)
    logits[:, 2] = 2.0 * xy_norm
    logits[:, 3] = 2.2 * z_abs
    logits[:, 4] = 0.4 * (xy_norm > 0.0)
    logits[:, 6] = 0.6 * (1.0 - np.clip(xy_norm + z_abs, 0.0, 1.0))
    return _softmax(logits, axis=1)


@dataclass(frozen=True)
class S4S5ExecutorConfig:
    """Numerical constants for the E0-hard interface gate."""

    num_agents: int = 8
    segment_steps: int = 5
    hidden_dim: int = 24
    num_roles: int = 8
    high_level_dt_s: float = 0.25
    command_bounds_xyz_mps: tuple[float, float, float] = (0.85, 0.85, 0.34)
    scene_xy_half_extent_m: float = 25.0
    altitude_min_m: float = 0.60
    altitude_max_m: float = 7.40
    safety_min_separation_m: float = 0.32
    tracker_follow_gain: float = 0.74
    desc_z_min_m: float = 0.24
    desc_z_max_m: float = 0.60
    desc_pair_min_m: float = 7.0
    desc_pair_max_m: float = 13.0
    rng_seed: int = 20260627

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FrozenS4State:
    """Tiny fixed S4-like state used by E0-hard.

    The state is deliberately far from safety and boundary limits so Part B can
    measure whether command authority survives a normal tracking/safety layer,
    rather than manufacturing descriptor motion through violations.
    """

    scene_id: str
    positions_xyz_m: np.ndarray
    velocities_xyz_mps: np.ndarray
    remaining_episode_fraction: float
    safety_budget: float
    manifest_hash: str
    scoring_mode: str

    @property
    def num_agents(self) -> int:
        return int(self.positions_xyz_m.shape[0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "positions_xyz_m": self.positions_xyz_m.astype(float).tolist(),
            "velocities_xyz_mps": self.velocities_xyz_mps.astype(float).tolist(),
            "remaining_episode_fraction": float(self.remaining_episode_fraction),
            "safety_budget": float(self.safety_budget),
            "manifest_hash": self.manifest_hash,
            "scoring_mode": self.scoring_mode,
            "state_boundary": "synthetic frozen S4 micro-state; no USD/live physics loaded",
        }


@dataclass(frozen=True)
class ExecutorOutput:
    desc_prime: tuple[float, float]
    layout_gene: tuple[float, float, float, float]
    desc_gate: float
    desc_norm: tuple[float, float]
    role_weights: np.ndarray
    command_segment_xyz_mps: np.ndarray
    command_bounds_xyz_mps: tuple[float, float, float]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "desc_prime": [float(v) for v in self.desc_prime],
            "layout_gene": [float(v) for v in self.layout_gene],
            "desc_gate": float(self.desc_gate),
            "desc_norm": [float(v) for v in self.desc_norm],
            "role_weights": self.role_weights.astype(float).tolist(),
            "command_segment_xyz_mps": self.command_segment_xyz_mps.astype(float).tolist(),
            "command_bounds_xyz_mps": [float(v) for v in self.command_bounds_xyz_mps],
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ControllerMediationResult:
    raw_command_segment_xyz_mps: np.ndarray
    corrected_command_segment_xyz_mps: np.ndarray
    predicted_positions_xyz_m: np.ndarray
    command_energy: float
    correction_energy: float
    correction_energy_ratio: float
    telemetry_delta_m: float
    min_pairwise_distance_m: float
    boundary_violation_count: int
    altitude_violation_count: int
    safety_failed: bool
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_command_segment_xyz_mps": self.raw_command_segment_xyz_mps.astype(float).tolist(),
            "corrected_command_segment_xyz_mps": self.corrected_command_segment_xyz_mps.astype(float).tolist(),
            "predicted_positions_xyz_m": self.predicted_positions_xyz_m.astype(float).tolist(),
            "command_energy": float(self.command_energy),
            "correction_energy": float(self.correction_energy),
            "correction_energy_ratio": float(self.correction_energy_ratio),
            "telemetry_delta_m": float(self.telemetry_delta_m),
            "min_pairwise_distance_m": float(self.min_pairwise_distance_m),
            "boundary_violation_count": int(self.boundary_violation_count),
            "altitude_violation_count": int(self.altitude_violation_count),
            "safety_failed": bool(self.safety_failed),
            "details": dict(self.details),
        }


def build_frozen_s4_state(config: S4S5ExecutorConfig | None = None) -> FrozenS4State:
    """Return the fixed 8-agent state used by the E0-hard audit."""

    cfg = config or S4S5ExecutorConfig()
    if int(cfg.num_agents) != 8:
        angles = np.linspace(0.0, 2.0 * np.pi, int(cfg.num_agents), endpoint=False)
        xy = np.stack([np.cos(angles), np.sin(angles)], axis=1) * 5.0
        z = np.full((int(cfg.num_agents), 1), 2.15)
        positions = np.concatenate([xy, z], axis=1)
    else:
        positions = np.asarray(
            [
                [-6.0, -4.0, 2.05],
                [-2.0, -4.0, 2.12],
                [2.0, -4.0, 2.00],
                [6.0, -4.0, 2.10],
                [-6.0, 4.0, 2.18],
                [-2.0, 4.0, 2.05],
                [2.0, 4.0, 2.16],
                [6.0, 4.0, 2.08],
            ],
            dtype=np.float64,
        )
    velocities = np.zeros_like(positions)
    return FrozenS4State(
        scene_id="s4_frozen_e0_micro_state_v1",
        positions_xyz_m=positions,
        velocities_xyz_mps=velocities,
        remaining_episode_fraction=0.72,
        safety_budget=0.86,
        manifest_hash="synthetic_e0_minimal_scene_sanity_no_usd",
        scoring_mode="e0_hard_fixed_state_no_scene_claim",
    )


class S4S5DescriptorRoleSegmentExecutor:
    """Deterministic descriptor-internal role/segment executor for E0-hard."""

    role_names = (
        "frontier_pusher",
        "relay_keeper",
        "overlap_reducer",
        "altitude_scout",
        "boundary_guard",
        "target_confirmer",
        "formation_anchor",
        "recovery_fallback",
    )

    def __init__(self, config: S4S5ExecutorConfig | None = None) -> None:
        self.config = config or S4S5ExecutorConfig()
        self.input_dim = 18
        rng = np.random.default_rng(int(self.config.rng_seed))
        self.w1 = rng.normal(0.0, 0.22, size=(self.input_dim, self.config.hidden_dim))
        self.b1 = rng.normal(0.0, 0.03, size=(self.config.hidden_dim,))
        self.w_role = rng.normal(0.0, 0.28, size=(self.config.hidden_dim, self.config.num_roles))
        self.b_role = rng.normal(0.0, 0.04, size=(self.config.num_roles,))
        self.w_cmd = rng.normal(0.0, 0.18, size=(self.config.hidden_dim, 3))
        self.role_command_prototypes = np.asarray(
            [
                [0.18, 0.00, 0.00],
                [0.02, 0.02, 0.00],
                [0.38, 0.00, 0.00],
                [0.00, 0.00, 0.32],
                [-0.12, -0.12, 0.00],
                [0.08, 0.04, 0.02],
                [-0.05, 0.00, -0.02],
                [0.00, 0.00, -0.05],
            ],
            dtype=np.float64,
        )

    def _normalize_desc(self, desc_prime: Sequence[float]) -> tuple[np.ndarray, float]:
        desc = _as_float_array(desc_prime, shape=(2,))
        if np.all(np.isfinite(desc)) and float(np.linalg.norm(desc)) <= 1e-12:
            return np.asarray([0.5, 0.5], dtype=np.float64), 0.0
        z = np.clip(
            (desc[0] - self.config.desc_z_min_m)
            / max(self.config.desc_z_max_m - self.config.desc_z_min_m, 1e-9),
            0.0,
            1.0,
        )
        pair = np.clip(
            (desc[1] - self.config.desc_pair_min_m)
            / max(self.config.desc_pair_max_m - self.config.desc_pair_min_m, 1e-9),
            0.0,
            1.0,
        )
        return np.asarray([float(z), float(pair)], dtype=np.float64), 1.0

    def _normalize_gene(self, layout_gene: Sequence[float]) -> np.ndarray:
        gene = _as_float_array(layout_gene, shape=(4,))
        return np.clip(np.nan_to_num(gene, nan=0.5, posinf=1.0, neginf=0.0), 0.0, 1.0)

    def _agent_features(
        self,
        state: FrozenS4State,
        desc_norm: np.ndarray,
        desc_gate: float,
        gene: np.ndarray,
    ) -> np.ndarray:
        pos = state.positions_xyz_m.astype(np.float64)
        vel = state.velocities_xyz_mps.astype(np.float64)
        centroid = np.mean(pos, axis=0)
        rel_centroid = centroid[None, :2] - pos[:, :2]
        denom = np.asarray(
            [
                self.config.scene_xy_half_extent_m,
                self.config.scene_xy_half_extent_m,
                self.config.altitude_max_m,
            ],
            dtype=np.float64,
        )
        role_scalar = np.linspace(-1.0, 1.0, state.num_agents, dtype=np.float64)[:, None]
        features = np.concatenate(
            [
                pos / denom[None, :],
                vel / np.asarray([2.0, 2.0, 1.0], dtype=np.float64)[None, :],
                np.tile(desc_norm[None, :], (state.num_agents, 1)),
                np.tile(gene[None, :], (state.num_agents, 1)),
                rel_centroid / self.config.scene_xy_half_extent_m,
                role_scalar,
                np.full((state.num_agents, 1), float(state.remaining_episode_fraction)),
                np.full((state.num_agents, 1), float(state.safety_budget)),
                np.full((state.num_agents, 1), float(desc_gate)),
            ],
            axis=1,
        )
        if features.shape[1] != self.input_dim:
            raise RuntimeError(f"feature width {features.shape[1]} != expected {self.input_dim}")
        return features

    def forward(
        self,
        state: FrozenS4State,
        *,
        desc_prime: Sequence[float],
        layout_gene: Sequence[float],
    ) -> ExecutorOutput:
        """Return role weights and bounded K-step 3D command segments."""

        desc = _as_float_array(desc_prime, shape=(2,))
        gene = self._normalize_gene(layout_gene)
        desc_norm, desc_gate = self._normalize_desc(desc)
        features = self._agent_features(state, desc_norm, desc_gate, gene)
        hidden = np.tanh(features @ self.w1 + self.b1[None, :])
        role_scalar = np.linspace(-1.0, 1.0, state.num_agents, dtype=np.float64)
        z_drive = float(desc_gate) * (float(desc_norm[0]) - 0.5)
        pair_drive = float(desc_gate) * (float(desc_norm[1]) - 0.5)

        role_logits = hidden @ self.w_role + self.b_role[None, :]
        role_logits[:, 2] += 1.45 * max(pair_drive, 0.0)
        role_logits[:, 3] += 1.75 * abs(z_drive) * np.abs(role_scalar)
        role_logits[:, 6] += 0.60 * (1.0 - abs(pair_drive))
        role_logits[:, 0] += 0.35 * (float(gene[0]) - 0.5)
        role_logits[:, 4] += 0.45 * (0.5 - float(state.safety_budget))
        role_weights = _softmax(role_logits, axis=1)

        radial_xy = _unit_vectors_xy(state.positions_xyz_m)
        layer_polarity = np.sign(role_scalar)
        layer_polarity[layer_polarity == 0.0] = 1.0
        bounds = np.asarray(self.config.command_bounds_xyz_mps, dtype=np.float64)
        command_steps: list[np.ndarray] = []
        for step in range(int(self.config.segment_steps)):
            phase = (step + 1.0) / max(1.0, float(self.config.segment_steps))
            neural = hidden @ self.w_cmd
            role_cmd = role_weights @ self.role_command_prototypes
            pair_cmd = np.zeros((state.num_agents, 3), dtype=np.float64)
            pair_cmd[:, :2] = radial_xy * (0.42 * pair_drive)
            z_cmd = np.zeros_like(pair_cmd)
            z_cmd[:, 2] = layer_polarity * (0.36 * z_drive)
            gene_cmd = np.zeros_like(pair_cmd)
            gene_cmd[:, 0] = (float(gene[0]) - 0.5) * 0.08
            gene_cmd[:, 1] = (float(gene[1]) - 0.5) * 0.08
            gene_cmd[:, 2] = (float(gene[2]) - 0.5) * 0.05
            temporal = np.zeros_like(pair_cmd)
            temporal[:, :2] = radial_xy[:, ::-1] * np.asarray([1.0, -1.0]) * (0.025 * np.sin(np.pi * phase))
            raw = 0.10 * neural + 0.42 * role_cmd + pair_cmd + z_cmd + gene_cmd + temporal
            command_steps.append(np.clip(raw, -bounds[None, :], bounds[None, :]))
        segment = np.stack(command_steps, axis=1)
        return ExecutorOutput(
            desc_prime=(float(desc[0]), float(desc[1])),
            layout_gene=tuple(float(v) for v in gene),
            desc_gate=float(desc_gate),
            desc_norm=(float(desc_norm[0]), float(desc_norm[1])),
            role_weights=role_weights,
            command_segment_xyz_mps=segment,
            command_bounds_xyz_mps=self.config.command_bounds_xyz_mps,
            metadata={
                "schema": "md_qd_swarm_s4_s5_descriptor_role_segment_executor_output_v1",
                "executor": "S4S5DescriptorRoleSegmentExecutor",
                "learned_executor_policy": True,
                "weights": "deterministic fixed neural weights for E0 interface gate; not trained",
                "desc_prime_in_actor_observation": True,
                "actor_input_receives_layout_gene": True,
                "qd_variable_only_changes_goal_or_slot": False,
                "direct_policy_authority": True,
                "command_semantics": "bounded per-agent high-level 3D velocity command segment before hover-PD/safety tracking",
                "role_names": list(self.role_names),
            },
        )


class S4S5HoverHoldBaselineExecutor:
    """Weak baseline that holds the current hover target and reads no descriptor."""

    role_names = S4S5DescriptorRoleSegmentExecutor.role_names

    def __init__(self, config: S4S5ExecutorConfig | None = None) -> None:
        self.config = config or S4S5ExecutorConfig()

    def forward(
        self,
        state: FrozenS4State,
        *,
        desc_prime: Sequence[float],
        layout_gene: Sequence[float],
    ) -> ExecutorOutput:
        segment = np.zeros((state.num_agents, int(self.config.segment_steps), 3), dtype=np.float64)
        role_weights = np.zeros((state.num_agents, int(self.config.num_roles)), dtype=np.float64)
        role_weights[:, 6] = 1.0
        return ExecutorOutput(
            desc_prime=(0.0, 0.0),
            layout_gene=(0.0, 0.0, 0.0, 0.0),
            desc_gate=0.0,
            desc_norm=(0.0, 0.0),
            role_weights=role_weights,
            command_segment_xyz_mps=segment,
            command_bounds_xyz_mps=self.config.command_bounds_xyz_mps,
            metadata={
                "schema": "md_qd_swarm_s4_s5_hover_hold_baseline_output_v1",
                "executor": "S4S5HoverHoldBaselineExecutor",
                "baseline_role": "weak_baseline",
                "learned_executor_policy": False,
                "desc_prime_in_actor_observation": False,
                "actor_input_receives_layout_gene": False,
                "policy_input_contains_scene_task_target": False,
                "uses_manifest_target": False,
                "private_oracle_scene_guidance": False,
                "qd_variable_only_changes_goal_or_slot": False,
                "direct_policy_authority": False,
                "runner_interpretation": "velocity_delta_xyz_mps",
                "command_semantics": "zero high-level velocity command; hover-PD holds current target",
                "role_names": list(self.role_names),
            },
        )


class S4S5RandomDirectionBaselineExecutor:
    """Weak state-only baseline with fixed per-agent directions and no descriptor."""

    role_names = S4S5DescriptorRoleSegmentExecutor.role_names

    def __init__(
        self,
        config: S4S5ExecutorConfig | None = None,
        *,
        seed: int = 20260627,
        step_m: float = 1.20,
        z_wave_m: float = 0.0,
    ) -> None:
        self.config = config or S4S5ExecutorConfig()
        self.seed = int(seed)
        self.step_m = float(step_m)
        self.z_wave_m = float(z_wave_m)

    def forward(
        self,
        state: FrozenS4State,
        *,
        desc_prime: Sequence[float],
        layout_gene: Sequence[float],
    ) -> ExecutorOutput:
        rng = np.random.default_rng(self.seed + 17 * int(state.num_agents))
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        direction = np.asarray([np.cos(angle), np.sin(angle)], dtype=np.float64)
        xy = np.repeat(direction[None, :] * float(self.step_m), int(state.num_agents), axis=0)
        z = np.zeros((state.num_agents, 1), dtype=np.float64)
        if abs(self.z_wave_m) > 0.0:
            signs = np.where(np.arange(state.num_agents) % 2 == 0, 1.0, -1.0)
            z[:, 0] = signs * float(self.z_wave_m)
        offset = np.concatenate([xy, z], axis=1)
        segment = np.repeat(offset[:, None, :], int(self.config.segment_steps), axis=1)
        role_weights = _role_weights_from_persistent_offset(self.config, offset)
        z_bound = max(abs(float(self.z_wave_m)), 1e-9)
        return ExecutorOutput(
            desc_prime=(0.0, 0.0),
            layout_gene=(0.0, 0.0, 0.0, 0.0),
            desc_gate=0.0,
            desc_norm=(0.0, 0.0),
            role_weights=role_weights,
            command_segment_xyz_mps=segment,
            command_bounds_xyz_mps=(float(self.step_m), float(self.step_m), z_bound),
            metadata={
                "schema": "md_qd_swarm_s4_s5_random_direction_baseline_output_v1",
                "executor": "S4S5RandomDirectionBaselineExecutor",
                "baseline_role": "weak_baseline",
                "seed": int(self.seed),
                "step_m": float(self.step_m),
                "z_wave_m": float(self.z_wave_m),
                "learned_executor_policy": False,
                "desc_prime_in_actor_observation": False,
                "actor_input_receives_layout_gene": False,
                "policy_input_contains_scene_task_target": False,
                "uses_manifest_target": False,
                "private_oracle_scene_guidance": False,
                "qd_variable_only_changes_goal_or_slot": False,
                "direct_policy_authority": False,
                "runner_interpretation": "current_position_target_offset_xyz_m",
                "command_semantics": "fixed seed state-only global random XY offset from current live root telemetry",
                "role_names": list(self.role_names),
            },
        )


def simulate_hover_pd_safety_proxy(
    state: FrozenS4State,
    command_segment_xyz_mps: np.ndarray,
    config: S4S5ExecutorConfig | None = None,
) -> ControllerMediationResult:
    """Apply a minimal tracker/safety mediation proxy to command segments."""

    cfg = config or S4S5ExecutorConfig()
    raw = _as_float_array(command_segment_xyz_mps)
    bounds = np.asarray(cfg.command_bounds_xyz_mps, dtype=np.float64)
    bounded = np.clip(raw, -bounds[None, None, :], bounds[None, None, :])
    corrected_steps: list[np.ndarray] = []
    positions = [state.positions_xyz_m.astype(np.float64).copy()]
    boundary_violations = 0
    altitude_violations = 0
    min_pairwise = float("inf")
    for step in range(bounded.shape[1]):
        command = bounded[:, step, :] * float(cfg.tracker_follow_gain)
        current = positions[-1].copy()
        proposed = current + command * float(cfg.high_level_dt_s)
        before = proposed.copy()
        proposed[:, 0] = np.clip(proposed[:, 0], -cfg.scene_xy_half_extent_m, cfg.scene_xy_half_extent_m)
        proposed[:, 1] = np.clip(proposed[:, 1], -cfg.scene_xy_half_extent_m, cfg.scene_xy_half_extent_m)
        proposed[:, 2] = np.clip(proposed[:, 2], cfg.altitude_min_m, cfg.altitude_max_m)
        boundary_violations += int(np.sum(np.any(np.abs(before[:, :2]) > cfg.scene_xy_half_extent_m + 1e-9, axis=1)))
        altitude_violations += int(np.sum((before[:, 2] < cfg.altitude_min_m) | (before[:, 2] > cfg.altitude_max_m)))

        for _ in range(2):
            for i in range(proposed.shape[0]):
                for j in range(i + 1, proposed.shape[0]):
                    delta = proposed[i] - proposed[j]
                    distance = float(np.linalg.norm(delta))
                    min_pairwise = min(min_pairwise, distance)
                    if distance < float(cfg.safety_min_separation_m):
                        direction = delta / max(distance, 1e-8)
                        push = 0.5 * (float(cfg.safety_min_separation_m) - distance) * direction
                        proposed[i] += push
                        proposed[j] -= push

        corrected_command = (proposed - current) / max(float(cfg.high_level_dt_s), 1e-9)
        corrected_steps.append(corrected_command)
        positions.append(proposed)

    trajectory = np.stack(positions, axis=0)
    corrected = np.stack(corrected_steps, axis=1)
    command_energy = float(_safe_norm(raw))
    correction_energy = float(_safe_norm(raw - corrected))
    ratio = correction_energy / max(command_energy, 1e-12)
    telemetry_delta = float(_safe_norm(trajectory[-1] - trajectory[0]))
    if not np.isfinite(min_pairwise):
        min_pairwise = float(np.min(_pairwise_distances(trajectory[-1]))) if trajectory.shape[1] > 1 else 0.0
    safety_failed = bool(
        ratio >= 0.80
        or min_pairwise < float(cfg.safety_min_separation_m) - 1e-9
        or boundary_violations > 0
        or altitude_violations > 0
    )
    return ControllerMediationResult(
        raw_command_segment_xyz_mps=raw,
        corrected_command_segment_xyz_mps=corrected,
        predicted_positions_xyz_m=trajectory,
        command_energy=command_energy,
        correction_energy=correction_energy,
        correction_energy_ratio=ratio,
        telemetry_delta_m=telemetry_delta,
        min_pairwise_distance_m=float(min_pairwise),
        boundary_violation_count=int(boundary_violations),
        altitude_violation_count=int(altitude_violations),
        safety_failed=safety_failed,
        details={
            "mediation_boundary": "minimal predicted hover-PD/safety proxy for E0-hard; no live IsaacLab rollout",
            "tracker_follow_gain": float(cfg.tracker_follow_gain),
            "safety_min_separation_m": float(cfg.safety_min_separation_m),
            "altitude_bounds_m": [float(cfg.altitude_min_m), float(cfg.altitude_max_m)],
            "scene_xy_half_extent_m": float(cfg.scene_xy_half_extent_m),
        },
    )


def descriptor_from_predicted_trajectory(trajectory_xyz_m: np.ndarray) -> dict[str, float]:
    """Extract the two legal S4 descriptors from a predicted trajectory."""

    trajectory = _as_float_array(trajectory_xyz_m)
    tail_start = max(0, int(np.floor(trajectory.shape[0] * 0.5)))
    tail = trajectory[tail_start:]
    z_spans: list[float] = []
    pair_means: list[float] = []
    for frame in tail:
        z_spans.append(float(np.max(frame[:, 2]) - np.min(frame[:, 2])))
        pair = _pairwise_distances(frame)
        pair_means.append(float(np.mean(pair)) if pair.size else 0.0)
    return {
        "z_span_tail_mean_m": float(np.mean(z_spans)) if z_spans else 0.0,
        "mean_pairwise_distance_tail_3d_m": float(np.mean(pair_means)) if pair_means else 0.0,
    }


def command_delta_norm(a: ExecutorOutput, b: ExecutorOutput) -> float:
    return float(_safe_norm(a.command_segment_xyz_mps - b.command_segment_xyz_mps))


def role_weight_changed_rate(a: ExecutorOutput, b: ExecutorOutput, *, tolerance: float = 1e-5) -> float:
    delta = np.linalg.norm(a.role_weights - b.role_weights, axis=1)
    return float(np.mean(delta > float(tolerance)))


def command_segment_within_bounds(output: ExecutorOutput, config: S4S5ExecutorConfig | None = None) -> bool:
    cfg = config or S4S5ExecutorConfig()
    bounds = np.asarray(cfg.command_bounds_xyz_mps, dtype=np.float64)
    segment = output.command_segment_xyz_mps
    return bool(np.all(np.isfinite(segment)) and np.all(np.abs(segment) <= bounds[None, None, :] + 1e-9))


SUPERVISED_WARMSTART_FEATURE_NAMES = (
    "pos_x_norm",
    "pos_y_norm",
    "pos_z_norm",
    "vel_x_norm",
    "vel_y_norm",
    "vel_z_norm",
    "desc_z_norm",
    "desc_pair_norm",
    "gene_0",
    "gene_1",
    "gene_2",
    "gene_3",
    "radial_x",
    "radial_y",
    "role_scalar",
    "z_rel_centroid_norm",
    "radial_distance_norm",
    "remaining_episode_fraction",
    "safety_budget",
    "desc_gate",
    "z_drive_role_scalar",
    "pair_drive_radial_x",
    "pair_drive_radial_y",
)

PERSISTENT_WARMSTART_FEATURE_NAMES = (
    *SUPERVISED_WARMSTART_FEATURE_NAMES,
    "high_z_drive_role_scalar",
    "high_pair_drive_radial_x",
    "high_pair_drive_radial_y",
    "high_z_drive_abs_role_scalar",
    "high_pair_drive_radial_distance",
    "layer_sign",
    "high_z_drive_layer_sign",
)

SCENE_TASK_WARMSTART_FEATURE_NAMES = (
    *PERSISTENT_WARMSTART_FEATURE_NAMES,
    "scene_target_direction_x",
    "scene_target_direction_y",
    "scene_target_distance_norm",
    "scene_target_step_norm",
    "scene_target_rel_x_norm",
    "scene_target_rel_y_norm",
    "agent_offset_x_norm",
    "agent_offset_y_norm",
    "agent_z_to_task_norm",
    "scene_target_index_norm",
    "scene_target_count_norm",
)


def supervised_warmstart_agent_features(
    state: FrozenS4State,
    *,
    desc_prime: Sequence[float],
    layout_gene: Sequence[float],
    config: S4S5ExecutorConfig | None = None,
) -> np.ndarray:
    """Return per-agent features used by the E1R supervised warmstart repair."""

    cfg = config or S4S5ExecutorConfig()
    helper = S4S5DescriptorRoleSegmentExecutor(cfg)
    desc_norm, desc_gate = helper._normalize_desc(desc_prime)
    gene = helper._normalize_gene(layout_gene)
    pos = state.positions_xyz_m.astype(np.float64)
    vel = state.velocities_xyz_mps.astype(np.float64)
    centroid = np.mean(pos, axis=0)
    radial = _unit_vectors_xy(pos)
    role_scalar = np.linspace(-1.0, 1.0, state.num_agents, dtype=np.float64)[:, None]
    z_drive = float(desc_gate) * (float(desc_norm[0]) - 0.5)
    pair_drive = float(desc_gate) * (float(desc_norm[1]) - 0.5)
    radial_distance = np.linalg.norm(pos[:, :2] - centroid[None, :2], axis=1, keepdims=True)
    z_rel = (pos[:, 2:3] - centroid[None, 2:3]) / max(float(cfg.altitude_max_m - cfg.altitude_min_m), 1e-9)
    features = np.concatenate(
        [
            pos / np.asarray([cfg.scene_xy_half_extent_m, cfg.scene_xy_half_extent_m, cfg.altitude_max_m])[None, :],
            vel / np.asarray([2.0, 2.0, 1.0], dtype=np.float64)[None, :],
            np.tile(desc_norm[None, :], (state.num_agents, 1)),
            np.tile(gene[None, :], (state.num_agents, 1)),
            radial,
            role_scalar,
            z_rel,
            radial_distance / max(float(cfg.scene_xy_half_extent_m), 1e-9),
            np.full((state.num_agents, 1), float(state.remaining_episode_fraction)),
            np.full((state.num_agents, 1), float(state.safety_budget)),
            np.full((state.num_agents, 1), float(desc_gate)),
            role_scalar * float(z_drive),
            radial[:, 0:1] * float(pair_drive),
            radial[:, 1:2] * float(pair_drive),
        ],
        axis=1,
    )
    expected = len(SUPERVISED_WARMSTART_FEATURE_NAMES)
    if features.shape[1] != expected:
        raise RuntimeError(f"feature width {features.shape[1]} != expected {expected}")
    return features


def persistent_warmstart_agent_features(
    state: FrozenS4State,
    *,
    desc_prime: Sequence[float],
    layout_gene: Sequence[float],
    config: S4S5ExecutorConfig | None = None,
) -> np.ndarray:
    """Return per-agent features for persistent target-offset warmstart."""

    cfg = config or S4S5ExecutorConfig()
    base = supervised_warmstart_agent_features(
        state,
        desc_prime=desc_prime,
        layout_gene=layout_gene,
        config=cfg,
    )
    helper = S4S5DescriptorRoleSegmentExecutor(cfg)
    desc_norm, desc_gate = helper._normalize_desc(desc_prime)
    pos = state.positions_xyz_m.astype(np.float64)
    centroid = np.mean(pos, axis=0)
    radial = _unit_vectors_xy(pos)
    role_scalar = np.linspace(-1.0, 1.0, state.num_agents, dtype=np.float64)[:, None]
    layer_sign = np.sign(role_scalar)
    layer_sign[layer_sign == 0.0] = 1.0
    radial_distance = np.linalg.norm(pos[:, :2] - centroid[None, :2], axis=1, keepdims=True)
    high_z_drive = float(desc_gate) * max(0.0, float(desc_norm[0]) - 0.5)
    high_pair_drive = float(desc_gate) * max(0.0, float(desc_norm[1]) - 0.5)
    persistent = np.concatenate(
        [
            role_scalar * high_z_drive,
            radial[:, 0:1] * high_pair_drive,
            radial[:, 1:2] * high_pair_drive,
            np.abs(role_scalar) * high_z_drive,
            radial_distance / max(float(cfg.scene_xy_half_extent_m), 1e-9) * high_pair_drive,
            layer_sign,
            layer_sign * high_z_drive,
        ],
        axis=1,
    )
    features = np.concatenate([base, persistent], axis=1)
    expected = len(PERSISTENT_WARMSTART_FEATURE_NAMES)
    if features.shape[1] != expected:
        raise RuntimeError(f"feature width {features.shape[1]} != expected {expected}")
    return features


def scene_task_warmstart_agent_features(
    state: FrozenS4State,
    *,
    desc_prime: Sequence[float],
    layout_gene: Sequence[float],
    scene_targets_xyz_m: Any,
    target_index: int = 0,
    target_hold_updates: int = 120,
    scene_task_step_m: float = 1.20,
    target_altitude_offset_m: float = 0.80,
    min_altitude_m: float = 0.60,
    max_altitude_m: float = 7.40,
    policy_update_index: int = 0,
    config: S4S5ExecutorConfig | None = None,
) -> np.ndarray:
    """Return per-agent features for the learned E4V scene-task warmstart."""

    cfg = config or S4S5ExecutorConfig()
    base = persistent_warmstart_agent_features(
        state,
        desc_prime=desc_prime,
        layout_gene=layout_gene,
        config=cfg,
    )
    targets = _points_xyz(scene_targets_xyz_m)
    if targets.size == 0:
        scene_features = np.zeros((state.num_agents, len(SCENE_TASK_WARMSTART_FEATURE_NAMES) - base.shape[1]))
        return np.concatenate([base, scene_features], axis=1)
    selected_index = int(target_index)
    if selected_index < 0:
        selected_index = (int(policy_update_index) // max(1, int(target_hold_updates))) % int(targets.shape[0])
    selected_index = max(0, min(int(targets.shape[0]) - 1, selected_index))
    target = targets[selected_index]
    pos = state.positions_xyz_m.astype(np.float64)
    center_xy = np.mean(pos[:, :2], axis=0)
    agent_offset_xy = pos[:, :2] - center_xy[None, :]
    rel_xy = target[:2] - center_xy
    distance = float(np.linalg.norm(rel_xy))
    direction = rel_xy / max(distance, 1e-9)
    step = min(distance, float(scene_task_step_m))
    desired_z = float(np.clip(float(target[2]) + float(target_altitude_offset_m), min_altitude_m, max_altitude_m))
    z_to_task = desired_z - pos[:, 2]
    altitude_span = max(float(max_altitude_m) - float(min_altitude_m), 1e-9)
    index_norm = 0.0 if targets.shape[0] <= 1 else float(selected_index) / float(targets.shape[0] - 1)
    task_features = np.concatenate(
        [
            np.full((state.num_agents, 1), float(direction[0]), dtype=np.float64),
            np.full((state.num_agents, 1), float(direction[1]), dtype=np.float64),
            np.full(
                (state.num_agents, 1),
                min(distance / max(float(cfg.scene_xy_half_extent_m), 1e-9), 4.0),
                dtype=np.float64,
            ),
            np.full((state.num_agents, 1), step / max(float(scene_task_step_m), 1e-9), dtype=np.float64),
            np.full((state.num_agents, 1), rel_xy[0] / max(float(cfg.scene_xy_half_extent_m), 1e-9), dtype=np.float64),
            np.full((state.num_agents, 1), rel_xy[1] / max(float(cfg.scene_xy_half_extent_m), 1e-9), dtype=np.float64),
            agent_offset_xy[:, 0:1] / max(float(cfg.scene_xy_half_extent_m), 1e-9),
            agent_offset_xy[:, 1:2] / max(float(cfg.scene_xy_half_extent_m), 1e-9),
            z_to_task[:, None] / altitude_span,
            np.full((state.num_agents, 1), index_norm, dtype=np.float64),
            np.full((state.num_agents, 1), min(float(targets.shape[0]) / 8.0, 1.0), dtype=np.float64),
        ],
        axis=1,
    )
    features = np.concatenate([base, task_features], axis=1)
    expected = len(SCENE_TASK_WARMSTART_FEATURE_NAMES)
    if features.shape[1] != expected:
        raise RuntimeError(f"feature width {features.shape[1]} != expected {expected}")
    return features


class S4S5SupervisedWarmstartExecutor:
    """Descriptor-internal executor trained from E1R proxy labels.

    The artifact is produced by scripts/train_s4_s5_e1r_supervised_warmstart.py.
    It is still a diagnostic repair branch until the E2R live hard-stop gate
    proves a nontrivial realized descriptor effect.
    """

    role_names = S4S5DescriptorRoleSegmentExecutor.role_names

    def __init__(self, artifact_path: str | Path, config: S4S5ExecutorConfig | None = None) -> None:
        self.config = config or S4S5ExecutorConfig()
        self.artifact_path = Path(artifact_path)
        payload = json.loads(self.artifact_path.read_text(encoding="utf-8"))
        weights = np.asarray(payload.get("linear_weights"), dtype=np.float64)
        bias = np.asarray(payload.get("linear_bias"), dtype=np.float64)
        if weights.shape != (len(SUPERVISED_WARMSTART_FEATURE_NAMES), 3):
            raise ValueError(f"Invalid warmstart weights shape: {weights.shape}")
        if bias.shape != (3,):
            raise ValueError(f"Invalid warmstart bias shape: {bias.shape}")
        self.weights = weights
        self.bias = bias
        self.artifact = payload

    def _role_weights_from_command(self, command: np.ndarray) -> np.ndarray:
        xy_norm = np.linalg.norm(command[:, :2], axis=1)
        z_abs = np.abs(command[:, 2])
        logits = np.zeros((command.shape[0], int(self.config.num_roles)), dtype=np.float64)
        logits[:, 2] = 2.0 * xy_norm
        logits[:, 3] = 2.5 * z_abs
        logits[:, 6] = 0.6 * (1.0 - np.clip(xy_norm + z_abs, 0.0, 1.0))
        logits[:, 7] = 0.2 * (command[:, 2] < 0.0)
        return _softmax(logits, axis=1)

    def forward(
        self,
        state: FrozenS4State,
        *,
        desc_prime: Sequence[float],
        layout_gene: Sequence[float],
    ) -> ExecutorOutput:
        desc = _as_float_array(desc_prime, shape=(2,))
        helper = S4S5DescriptorRoleSegmentExecutor(self.config)
        desc_norm, desc_gate = helper._normalize_desc(desc)
        gene = helper._normalize_gene(layout_gene)
        features = supervised_warmstart_agent_features(
            state,
            desc_prime=desc,
            layout_gene=gene,
            config=self.config,
        )
        command = features @ self.weights + self.bias[None, :]
        bounds = np.asarray(self.config.command_bounds_xyz_mps, dtype=np.float64)
        if float(desc_gate) <= 1e-12:
            command = np.zeros_like(command)
        command = np.clip(command, -bounds[None, :], bounds[None, :])
        segment = np.repeat(command[:, None, :], int(self.config.segment_steps), axis=1)
        role_weights = self._role_weights_from_command(command)
        return ExecutorOutput(
            desc_prime=(float(desc[0]), float(desc[1])),
            layout_gene=tuple(float(v) for v in gene),
            desc_gate=float(desc_gate),
            desc_norm=(float(desc_norm[0]), float(desc_norm[1])),
            role_weights=role_weights,
            command_segment_xyz_mps=segment,
            command_bounds_xyz_mps=self.config.command_bounds_xyz_mps,
            metadata={
                "schema": "md_qd_swarm_s4_s5_supervised_warmstart_executor_output_v1",
                "executor": "S4S5SupervisedWarmstartExecutor",
                "artifact_path": str(self.artifact_path),
                "change_id": self.artifact.get("change_id"),
                "training_sample_count": self.artifact.get("training_sample_count"),
                "learned_executor_policy": True,
                "weights": "linear supervised warmstart fitted from proxy-labeled frozen IsaacLab state snapshots",
                "desc_prime_in_actor_observation": True,
                "actor_input_receives_layout_gene": True,
                "qd_variable_only_changes_goal_or_slot": False,
                "direct_policy_authority": True,
                "support_only_until_e2r_hard_stop_passes": True,
                "command_semantics": "bounded per-agent high-level 3D velocity command segment before hover-PD/safety tracking",
                "role_names": list(self.role_names),
            },
        )


class DescriptorPersistentCommandLayer:
    """Descriptor-conditioned persistent target-offset layer.

    The layer is deliberately small: it turns the two legal descriptor axes into
    per-agent target offsets that persist across the high-level command window.
    It does not change only a global goal or archive slot; the produced offset
    enters the per-agent command segment consumed by the live runner.
    """

    def __init__(
        self,
        config: S4S5ExecutorConfig | None = None,
        *,
        max_z_layer_offset_m: float = 0.40,
        max_xy_radial_offset_m: float = 1.20,
        blend_alpha: float = 1.0,
        hold_fraction: float = 1.0,
    ) -> None:
        self.config = config or S4S5ExecutorConfig()
        self.max_z_layer_offset_m = float(max_z_layer_offset_m)
        self.max_xy_radial_offset_m = float(max_xy_radial_offset_m)
        self.blend_alpha = float(np.clip(blend_alpha, 0.0, 1.0))
        self.hold_fraction = float(np.clip(hold_fraction, 0.0, 1.0))

    def descriptor_offset(
        self,
        state: FrozenS4State,
        *,
        desc_prime: Sequence[float],
        layout_gene: Sequence[float],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        desc = _as_float_array(desc_prime, shape=(2,))
        helper = S4S5DescriptorRoleSegmentExecutor(self.config)
        desc_norm, desc_gate = helper._normalize_desc(desc)
        gene = helper._normalize_gene(layout_gene)

        z_layer_offset = np.zeros((state.num_agents,), dtype=np.float64)
        radial_spread_offset = np.zeros((state.num_agents, 2), dtype=np.float64)
        role_scalar = np.linspace(-1.0, 1.0, state.num_agents, dtype=np.float64)
        layer = np.sign(role_scalar)
        layer[layer == 0.0] = 1.0
        radial_xy = _unit_vectors_xy(state.positions_xyz_m.astype(np.float64))

        if float(desc_gate) > 1e-12:
            z_drive = float(desc_norm[0]) - 0.5
            pair_drive = float(desc_norm[1]) - 0.5
            z_gain = 2.0 * max(0.0, z_drive)
            pair_gain = 2.0 * max(0.0, pair_drive)
            z_layer_offset = layer * z_gain * self.max_z_layer_offset_m
            radial_spread_offset = radial_xy * (pair_gain * self.max_xy_radial_offset_m)

        offset = np.zeros((state.num_agents, 3), dtype=np.float64)
        offset[:, :2] = radial_spread_offset
        offset[:, 2] = z_layer_offset
        offset *= self.blend_alpha * self.hold_fraction
        bounds = np.asarray(
            [self.max_xy_radial_offset_m, self.max_xy_radial_offset_m, self.max_z_layer_offset_m],
            dtype=np.float64,
        )
        offset = np.clip(offset, -bounds[None, :], bounds[None, :])
        return offset, {
            "descriptor_persistent_command_layer": True,
            "per_agent_z_layer_offset": z_layer_offset.astype(float).tolist(),
            "per_agent_radial_spread_offset": radial_spread_offset.astype(float).tolist(),
            "hold_fraction": float(self.hold_fraction),
            "command_blend_alpha": float(self.blend_alpha),
            "role_weight_source": "persistent_offset_norms",
            "safety_budget": float(state.safety_budget),
            "desc_norm": [float(desc_norm[0]), float(desc_norm[1])],
            "desc_gate": float(desc_gate),
            "layout_gene": [float(v) for v in gene],
            "qd_variable_only_changes_goal_or_slot": False,
            "runner_interpretation": "persistent_target_offset_xyz_m",
        }


class S4S5PersistentWarmstartExecutor:
    """Learned persistent descriptor-command executor trained from E1T labels."""

    role_names = S4S5DescriptorRoleSegmentExecutor.role_names

    def __init__(self, artifact_path: str | Path, config: S4S5ExecutorConfig | None = None) -> None:
        self.config = config or S4S5ExecutorConfig()
        self.artifact_path = Path(artifact_path)
        payload = json.loads(self.artifact_path.read_text(encoding="utf-8"))
        weights = np.asarray(payload.get("linear_weights"), dtype=np.float64)
        bias = np.asarray(payload.get("linear_bias"), dtype=np.float64)
        self.feature_names = tuple(str(name) for name in payload.get("feature_names", PERSISTENT_WARMSTART_FEATURE_NAMES))
        if self.feature_names == tuple(PERSISTENT_WARMSTART_FEATURE_NAMES):
            expected_width = len(PERSISTENT_WARMSTART_FEATURE_NAMES)
        elif self.feature_names == tuple(SUPERVISED_WARMSTART_FEATURE_NAMES):
            expected_width = len(SUPERVISED_WARMSTART_FEATURE_NAMES)
        else:
            expected_width = len(self.feature_names)
        if weights.shape != (expected_width, 3):
            raise ValueError(f"Invalid persistent warmstart weights shape: {weights.shape}")
        if bias.shape != (3,):
            raise ValueError(f"Invalid persistent warmstart bias shape: {bias.shape}")
        self.weights = weights
        self.bias = bias
        self.artifact = payload
        self.max_z_layer_offset_m = float(payload.get("max_z_layer_offset_m", 0.40))
        self.max_xy_radial_offset_m = float(payload.get("max_xy_radial_offset_m", 1.20))
        self.blend_alpha = float(payload.get("blend_alpha", 1.0))
        self.hold_fraction = float(payload.get("hold_fraction", 1.0))
        axis_scale = np.asarray(payload.get("axis_scale_xyz", [1.0, 1.0, 1.0]), dtype=np.float64).reshape(3)
        self.axis_scale_xyz = np.nan_to_num(axis_scale, nan=1.0, posinf=1.0, neginf=1.0)

    def forward(
        self,
        state: FrozenS4State,
        *,
        desc_prime: Sequence[float],
        layout_gene: Sequence[float],
    ) -> ExecutorOutput:
        desc = _as_float_array(desc_prime, shape=(2,))
        helper = S4S5DescriptorRoleSegmentExecutor(self.config)
        desc_norm, desc_gate = helper._normalize_desc(desc)
        gene = helper._normalize_gene(layout_gene)
        if self.feature_names == tuple(SUPERVISED_WARMSTART_FEATURE_NAMES):
            features = supervised_warmstart_agent_features(
                state,
                desc_prime=desc,
                layout_gene=gene,
                config=self.config,
            )
        else:
            features = persistent_warmstart_agent_features(
                state,
                desc_prime=desc,
                layout_gene=gene,
                config=self.config,
            )
        offset = features @ self.weights + self.bias[None, :]
        offset = offset * self.axis_scale_xyz[None, :]
        if float(desc_gate) <= 1e-12:
            offset = np.zeros_like(offset)
        bounds = np.asarray(
            [self.max_xy_radial_offset_m, self.max_xy_radial_offset_m, self.max_z_layer_offset_m],
            dtype=np.float64,
        )
        offset = np.clip(offset * self.blend_alpha * self.hold_fraction, -bounds[None, :], bounds[None, :])
        segment = np.repeat(offset[:, None, :], int(self.config.segment_steps), axis=1)
        role_weights = _role_weights_from_persistent_offset(self.config, offset)
        return ExecutorOutput(
            desc_prime=(float(desc[0]), float(desc[1])),
            layout_gene=tuple(float(v) for v in gene),
            desc_gate=float(desc_gate),
            desc_norm=(float(desc_norm[0]), float(desc_norm[1])),
            role_weights=role_weights,
            command_segment_xyz_mps=segment,
            command_bounds_xyz_mps=(
                float(self.max_xy_radial_offset_m),
                float(self.max_xy_radial_offset_m),
                float(self.max_z_layer_offset_m),
            ),
            metadata={
                "schema": "md_qd_swarm_s4_s5_persistent_warmstart_executor_output_v1",
                "executor": "S4S5PersistentWarmstartExecutor",
                "artifact_path": str(self.artifact_path),
                "change_id": self.artifact.get("change_id"),
                "training_sample_count": self.artifact.get("training_sample_count"),
                "learned_executor_policy": True,
                "descriptor_persistent_command_layer": True,
                "desc_prime_in_actor_observation": True,
                "actor_input_receives_layout_gene": True,
                "qd_variable_only_changes_goal_or_slot": False,
                "direct_policy_authority": True,
                "runner_interpretation": "persistent_target_offset_xyz_m",
                "support_only_until_e2t_hard_stop_passes": True,
                "command_semantics": "learned bounded per-agent persistent target offset before hover-PD tracking",
                "hold_fraction": float(self.hold_fraction),
                "command_blend_alpha": float(self.blend_alpha),
                "axis_scale_xyz": self.axis_scale_xyz.astype(float).tolist(),
                "safety_budget": float(state.safety_budget),
                "role_names": list(self.role_names),
            },
        )


class S4S5PersistentDescriptorTemplateExecutor:
    """Hand-designed persistent descriptor template for the E2T T1 probe.

    This is not the proposed learned method.  It is a physics/interface
    falsification probe: if even persistent altitude-layer and radial-spread
    offsets do not move the legal descriptors in the live loop, training a
    larger executor is not justified.
    """

    role_names = S4S5DescriptorRoleSegmentExecutor.role_names

    def __init__(
        self,
        config: S4S5ExecutorConfig | None = None,
        *,
        max_z_layer_offset_m: float = 0.40,
        max_xy_radial_offset_m: float = 1.20,
        blend_alpha: float = 1.0,
    ) -> None:
        self.config = config or S4S5ExecutorConfig()
        self.max_z_layer_offset_m = float(max_z_layer_offset_m)
        self.max_xy_radial_offset_m = float(max_xy_radial_offset_m)
        self.blend_alpha = float(np.clip(blend_alpha, 0.0, 1.0))
        self.command_layer = DescriptorPersistentCommandLayer(
            self.config,
            max_z_layer_offset_m=self.max_z_layer_offset_m,
            max_xy_radial_offset_m=self.max_xy_radial_offset_m,
            blend_alpha=self.blend_alpha,
        )

    def forward(
        self,
        state: FrozenS4State,
        *,
        desc_prime: Sequence[float],
        layout_gene: Sequence[float],
    ) -> ExecutorOutput:
        desc = _as_float_array(desc_prime, shape=(2,))
        helper = S4S5DescriptorRoleSegmentExecutor(self.config)
        desc_norm, desc_gate = helper._normalize_desc(desc)
        gene = helper._normalize_gene(layout_gene)

        offset, layer_metadata = self.command_layer.descriptor_offset(
            state,
            desc_prime=desc,
            layout_gene=gene,
        )
        role_weights = _role_weights_from_persistent_offset(self.config, offset)
        segment = np.repeat(offset[:, None, :], int(self.config.segment_steps), axis=1)
        return ExecutorOutput(
            desc_prime=(float(desc[0]), float(desc[1])),
            layout_gene=tuple(float(v) for v in gene),
            desc_gate=float(desc_gate),
            desc_norm=(float(desc_norm[0]), float(desc_norm[1])),
            role_weights=role_weights,
            command_segment_xyz_mps=segment,
            command_bounds_xyz_mps=(
                float(self.max_xy_radial_offset_m),
                float(self.max_xy_radial_offset_m),
                float(self.max_z_layer_offset_m),
            ),
            metadata={
                "schema": "md_qd_swarm_s4_s5_persistent_descriptor_template_output_v1",
                "executor": "S4S5PersistentDescriptorTemplateExecutor",
                "change_id": "s4_s5_e2t_live_descriptor_transmission_20260627",
                "learned_executor_policy": False,
                "hand_template_probe_only": True,
                "desc_prime_in_actor_observation": True,
                "actor_input_receives_layout_gene": True,
                "qd_variable_only_changes_goal_or_slot": False,
                "direct_policy_authority": True,
                "support_only_until_t1_passes": True,
                "runner_interpretation": "persistent_target_offset_xyz_m",
                "command_semantics": "persistent per-agent target offset generated from descriptor-conditioned altitude-layer and radial-spread templates",
                "max_z_layer_offset_m": float(self.max_z_layer_offset_m),
                "max_xy_radial_offset_m": float(self.max_xy_radial_offset_m),
                "blend_alpha": float(self.blend_alpha),
                "role_names": list(self.role_names),
                **layer_metadata,
            },
        )


class SceneTaskPersistentCommandLayer:
    """Scene-task target layer that keeps task authority inside the executor.

    The layer translates the swarm formation centroid toward one manifest task
    target and preserves current per-agent offsets.  The live runner consumes
    the result as a per-agent target offset from current root telemetry, not as
    an external waypoint or reward-side channel.
    """

    def __init__(
        self,
        scene_targets_xyz_m: Any,
        *,
        target_index: int = 0,
        target_hold_updates: int = 120,
        step_m: float = 1.20,
        target_altitude_offset_m: float = 0.80,
        min_altitude_m: float = 0.60,
        max_altitude_m: float = 7.40,
    ) -> None:
        self.scene_targets_xyz_m = _points_xyz(scene_targets_xyz_m)
        self.target_index = int(target_index)
        self.target_hold_updates = max(1, int(target_hold_updates))
        self.step_m = float(step_m)
        self.target_altitude_offset_m = float(target_altitude_offset_m)
        self.min_altitude_m = float(min_altitude_m)
        self.max_altitude_m = float(max_altitude_m)

    def scene_task_offset(self, state: FrozenS4State, *, policy_update_index: int = 0) -> tuple[np.ndarray, dict[str, Any]]:
        if self.scene_targets_xyz_m.size == 0:
            return np.zeros((state.num_agents, 3), dtype=np.float64), {
                "scene_task_persistent_command_layer": False,
                "scene_task_blocked_reason": "manifest_targets_missing",
                "runner_interpretation": "current_position_target_offset_xyz_m",
            }
        target_index = int(self.target_index)
        if target_index < 0:
            target_index = (int(policy_update_index) // self.target_hold_updates) % int(self.scene_targets_xyz_m.shape[0])
        target_index = max(0, min(int(self.scene_targets_xyz_m.shape[0]) - 1, target_index))
        target = self.scene_targets_xyz_m[target_index]
        positions = state.positions_xyz_m.astype(np.float64)
        center_xy = np.mean(positions[:, :2], axis=0)
        delta_xy = target[:2] - center_xy
        distance = float(np.linalg.norm(delta_xy))
        if distance > 1e-9:
            center_step_xy = delta_xy / distance * min(distance, self.step_m)
        else:
            center_step_xy = np.zeros((2,), dtype=np.float64)
        desired_z = float(np.clip(target[2] + self.target_altitude_offset_m, self.min_altitude_m, self.max_altitude_m))
        z_offset = np.clip(
            desired_z - positions[:, 2],
            self.min_altitude_m - positions[:, 2],
            self.max_altitude_m - positions[:, 2],
        )
        offset = np.zeros((state.num_agents, 3), dtype=np.float64)
        offset[:, :2] = center_step_xy[None, :]
        offset[:, 2] = z_offset
        return offset, {
            "scene_task_persistent_command_layer": True,
            "scene_task_guidance_mode": "manifest_target_formation_template",
            "scene_task_template_only": True,
            "scene_task_target_count": int(self.scene_targets_xyz_m.shape[0]),
            "scene_task_target_index": int(target_index),
            "scene_task_target_xyz_m": target.astype(float).tolist(),
            "scene_task_step_m": float(self.step_m),
            "scene_task_target_altitude_offset_m": float(self.target_altitude_offset_m),
            "scene_task_target_hold_updates": int(self.target_hold_updates),
            "scene_task_center_distance_m": float(distance),
            "scene_task_center_step_xy_m": center_step_xy.astype(float).tolist(),
            "qd_variable_only_changes_goal_or_slot": False,
            "runner_interpretation": "current_position_target_offset_xyz_m",
        }


class S4S5SceneTaskPersistentTemplateExecutor:
    """Executor-internal scene-task template used by the E4U hard-stop.

    This is a method-interface repair probe, not a learned policy claim.  It
    exists to prove that the live runner can consume scene-task commands through
    the same executor output channel before a learned scene-task layer is
    trained or claimed.
    """

    role_names = S4S5DescriptorRoleSegmentExecutor.role_names

    def __init__(
        self,
        scene_targets_xyz_m: Any,
        config: S4S5ExecutorConfig | None = None,
        *,
        target_index: int = 0,
        target_hold_updates: int = 120,
        step_m: float = 1.20,
        target_altitude_offset_m: float = 0.80,
        min_altitude_m: float = 0.60,
        max_altitude_m: float = 7.40,
    ) -> None:
        self.config = config or S4S5ExecutorConfig()
        self.scene_task_layer = SceneTaskPersistentCommandLayer(
            scene_targets_xyz_m,
            target_index=target_index,
            target_hold_updates=target_hold_updates,
            step_m=step_m,
            target_altitude_offset_m=target_altitude_offset_m,
            min_altitude_m=min_altitude_m,
            max_altitude_m=max_altitude_m,
        )

    def forward(
        self,
        state: FrozenS4State,
        *,
        desc_prime: Sequence[float],
        layout_gene: Sequence[float],
        policy_update_index: int = 0,
    ) -> ExecutorOutput:
        desc = _as_float_array(desc_prime, shape=(2,))
        helper = S4S5DescriptorRoleSegmentExecutor(self.config)
        desc_norm, desc_gate = helper._normalize_desc(desc)
        gene = helper._normalize_gene(layout_gene)
        offset, layer_metadata = self.scene_task_layer.scene_task_offset(
            state,
            policy_update_index=int(policy_update_index),
        )
        role_weights = _role_weights_from_persistent_offset(self.config, offset)
        segment = np.repeat(offset[:, None, :], int(self.config.segment_steps), axis=1)
        xy_bound = max(float(self.scene_task_layer.step_m), 1e-9)
        z_bound = max(
            abs(float(self.scene_task_layer.max_altitude_m - self.scene_task_layer.min_altitude_m)),
            1e-9,
        )
        return ExecutorOutput(
            desc_prime=(float(desc[0]), float(desc[1])),
            layout_gene=tuple(float(v) for v in gene),
            desc_gate=float(desc_gate),
            desc_norm=(float(desc_norm[0]), float(desc_norm[1])),
            role_weights=role_weights,
            command_segment_xyz_mps=segment,
            command_bounds_xyz_mps=(xy_bound, xy_bound, z_bound),
            metadata={
                "schema": "md_qd_swarm_s4_s5_scene_task_persistent_template_output_v1",
                "executor": "S4S5SceneTaskPersistentTemplateExecutor",
                "change_id": "s4_s5_e4u_descriptor_internal_scene_task_command_layer_20260627",
                "learned_executor_policy": False,
                "hand_template_probe_only": True,
                "scene_task_template_only": True,
                "desc_prime_in_actor_observation": True,
                "actor_input_receives_layout_gene": True,
                "qd_variable_only_changes_goal_or_slot": False,
                "direct_policy_authority": True,
                "support_only_until_scene_task_learned_gate_passes": True,
                "runner_interpretation": "current_position_target_offset_xyz_m",
                "command_semantics": "executor-internal per-agent scene-task target offset from current live root telemetry",
                "role_names": list(self.role_names),
                **layer_metadata,
            },
        )


class S4S5GraphSafeSceneTaskTemplateExecutor:
    """Non-learned graph-safe scene-task reference for tight S5a scenes."""

    role_names = S4S5DescriptorRoleSegmentExecutor.role_names

    def __init__(
        self,
        scene_targets_xyz_m: Any,
        config: S4S5ExecutorConfig | None = None,
        *,
        target_index: int = 0,
        step_m: float = 1.0,
        target_altitude_offset_m: float = 0.80,
        min_altitude_m: float = 0.60,
        max_altitude_m: float = 7.40,
        scheduler_target_radius_m: float = 6.0,
        scheduler_scout_agent_count: int = 2,
        scheduler_safety_radius_m: float = 0.55,
        scheduler_safety_filter_iters: int = 4,
    ) -> None:
        self.config = config or S4S5ExecutorConfig()
        self.scene_targets_xyz_m = _points_xyz(scene_targets_xyz_m)
        self.target_index = int(target_index)
        self.step_m = float(step_m)
        self.target_altitude_offset_m = float(target_altitude_offset_m)
        self.min_altitude_m = float(min_altitude_m)
        self.max_altitude_m = float(max_altitude_m)
        self.scheduler_target_radius_m = float(scheduler_target_radius_m)
        self.scheduler_scout_agent_count = max(1, int(scheduler_scout_agent_count))
        self.scheduler_safety_radius_m = max(0.0, float(scheduler_safety_radius_m))
        self.scheduler_safety_filter_iters = max(0, int(scheduler_safety_filter_iters))
        self.output_clip_xy_m = float(step_m)
        self.output_clip_z_m = float(max(0.0, self.max_altitude_m - self.min_altitude_m))
        self._covered: set[int] = set()

    def _target_min_distances(self, positions: np.ndarray) -> np.ndarray:
        if self.scene_targets_xyz_m.size == 0:
            return np.zeros((0,), dtype=np.float64)
        values = []
        for target in self.scene_targets_xyz_m:
            distances = np.linalg.norm(positions - target[None, :], axis=1)
            values.append(float(np.min(distances)))
        return np.asarray(values, dtype=np.float64)

    @staticmethod
    def _min_pairwise_xy(points_xy: np.ndarray) -> float:
        if points_xy.shape[0] < 2:
            return float("inf")
        values: list[float] = []
        for i in range(points_xy.shape[0]):
            for j in range(i + 1, points_xy.shape[0]):
                values.append(float(np.linalg.norm(points_xy[i] - points_xy[j])))
        return float(min(values)) if values else float("inf")

    @staticmethod
    def _clip_xy_displacement(origin_xy: np.ndarray, desired_xy: np.ndarray, max_step_m: float) -> np.ndarray:
        delta = desired_xy - origin_xy
        norms = np.linalg.norm(delta, axis=1, keepdims=True)
        scale = np.minimum(1.0, float(max_step_m) / np.maximum(norms, 1e-9))
        return origin_xy + delta * scale

    def _apply_graph_safety_filter(
        self,
        positions_xy: np.ndarray,
        desired_xy: np.ndarray,
        *,
        max_step_m: float,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        safe_radius = float(self.scheduler_safety_radius_m)
        filtered = desired_xy.astype(np.float64).copy()
        if safe_radius <= 0.0 or filtered.shape[0] < 2:
            filtered = self._clip_xy_displacement(positions_xy, filtered, max_step_m)
            return filtered, {
                "scene_task_graph_safety_filter_applied": False,
                "scene_task_graph_safety_radius_m": float(safe_radius),
                "scene_task_predicted_min_sep_before_m": self._min_pairwise_xy(desired_xy),
                "scene_task_predicted_min_sep_after_m": self._min_pairwise_xy(filtered),
                "scene_task_graph_safety_pair_corrections": 0,
            }

        before_min = self._min_pairwise_xy(filtered)
        pair_corrections = 0
        for _ in range(int(self.scheduler_safety_filter_iters)):
            for i in range(filtered.shape[0]):
                for j in range(i + 1, filtered.shape[0]):
                    delta = filtered[j] - filtered[i]
                    distance = float(np.linalg.norm(delta))
                    if distance >= safe_radius:
                        continue
                    if distance <= 1e-9:
                        fallback = positions_xy[j] - positions_xy[i]
                        fallback_norm = float(np.linalg.norm(fallback))
                        if fallback_norm <= 1e-9:
                            angle = 2.0 * np.pi * float(i) / float(max(1, filtered.shape[0]))
                            unit = np.asarray([np.cos(angle), np.sin(angle)], dtype=np.float64)
                        else:
                            unit = fallback / fallback_norm
                    else:
                        unit = delta / distance
                    correction = 0.55 * (safe_radius - distance)
                    filtered[i] -= unit * correction
                    filtered[j] += unit * correction
                    pair_corrections += 1
            filtered = self._clip_xy_displacement(positions_xy, filtered, max_step_m)

        after_min = self._min_pairwise_xy(filtered)
        return filtered, {
            "scene_task_graph_safety_filter_applied": True,
            "scene_task_graph_safety_radius_m": float(safe_radius),
            "scene_task_graph_safety_filter_iters": int(self.scheduler_safety_filter_iters),
            "scene_task_predicted_min_sep_before_m": float(before_min),
            "scene_task_predicted_min_sep_after_m": float(after_min),
            "scene_task_graph_safety_pair_corrections": int(pair_corrections),
        }

    def _graph_safe_offset(self, state: FrozenS4State) -> tuple[np.ndarray, dict[str, Any]]:
        positions = state.positions_xyz_m.astype(np.float64)
        count = int(self.scene_targets_xyz_m.shape[0])
        if count <= 0:
            return np.zeros((state.num_agents, 3), dtype=np.float64), {
                "scene_task_graph_safe_template_assignment": False,
                "scene_task_graph_safe_blocked_reason": "manifest_targets_missing",
            }

        distances = self._target_min_distances(positions)
        for idx, distance in enumerate(distances):
            if float(distance) <= float(self.scheduler_target_radius_m):
                self._covered.add(int(idx))

        primary = max(0, min(count - 1, int(self.target_index if self.target_index >= 0 else 0)))
        candidate_targets = [idx for idx in range(count) if idx != primary and idx not in self._covered]
        if not candidate_targets:
            candidate_targets = [idx for idx in range(count) if idx != primary]

        assignments = np.full((state.num_agents,), primary, dtype=np.int64)
        selected_targets = [int(primary)]
        scout_agents: list[int] = []
        secondary: int | None = None
        if candidate_targets and state.num_agents > 1:
            scout_count = min(max(1, int(self.scheduler_scout_agent_count)), state.num_agents - 1)

            def candidate_score(target_idx: int) -> tuple[float, int]:
                target_xy = self.scene_targets_xyz_m[int(target_idx), :2]
                agent_distances = np.linalg.norm(positions[:, :2] - target_xy[None, :], axis=1)
                nearest = np.sort(agent_distances)[:scout_count]
                return float(np.mean(nearest)), int(target_idx)

            secondary = int(min(candidate_targets, key=candidate_score))
            selected_targets.append(int(secondary))
            secondary_distances = np.linalg.norm(
                positions[:, :2] - self.scene_targets_xyz_m[int(secondary), :2][None, :],
                axis=1,
            )
            scout_agents = [int(idx) for idx in np.argsort(secondary_distances)[:scout_count]]
            scout_agents = sorted(scout_agents, key=lambda idx: float(positions[idx, 0]))
            for agent_idx in scout_agents:
                assignments[int(agent_idx)] = int(secondary)

        desired_xy = positions[:, :2].copy()
        desired_z = positions[:, 2].copy()
        group_members: dict[int, list[int]] = {
            int(target_idx): [int(i) for i, value in enumerate(assignments.tolist()) if int(value) == int(target_idx)]
            for target_idx in selected_targets
        }
        lane_spacing = max(float(self.scheduler_safety_radius_m) * 1.35, 0.50)
        for target_idx, members in group_members.items():
            if not members:
                continue
            target = self.scene_targets_xyz_m[int(target_idx)]
            group_xy = positions[members, :2]
            direction = target[:2] - np.mean(group_xy, axis=0)
            direction_norm = float(np.linalg.norm(direction))
            if direction_norm <= 1e-9:
                direction = np.asarray([1.0, 0.0], dtype=np.float64)
                direction_norm = 1.0
            unit = direction / direction_norm
            perp = np.asarray([-unit[1], unit[0]], dtype=np.float64)
            ordered = sorted(members, key=lambda idx: float(np.dot(positions[idx, :2], perp)))
            mid = 0.5 * float(len(ordered) - 1)
            for rank, agent_idx in enumerate(ordered):
                lane = (float(rank) - mid) * lane_spacing
                stagger = -0.18 * lane_spacing * ((float(rank) % 2.0) - 0.5)
                desired_xy[int(agent_idx)] = target[:2] + perp * lane + unit * stagger
                desired_z[int(agent_idx)] = float(
                    np.clip(
                        target[2] + self.target_altitude_offset_m,
                        self.min_altitude_m,
                        self.max_altitude_m,
                    )
                )

        nominal_xy = self._clip_xy_displacement(positions[:, :2], desired_xy, float(self.output_clip_xy_m))
        filtered_xy, safety_metadata = self._apply_graph_safety_filter(
            positions[:, :2],
            nominal_xy,
            max_step_m=float(self.output_clip_xy_m),
        )
        offsets = np.zeros((state.num_agents, 3), dtype=np.float64)
        offsets[:, :2] = filtered_xy - positions[:, :2]
        offsets[:, 2] = np.clip(
            desired_z - positions[:, 2],
            -float(self.output_clip_z_m),
            float(self.output_clip_z_m),
        )

        metadata = {
            "scene_task_graph_safe_template_assignment": True,
            "scene_task_graph_safe_template_only": True,
            "scene_task_scheduler_mode": "graph_safe_template",
            "scene_task_scheduler_target_radius_m": float(self.scheduler_target_radius_m),
            "scene_task_scheduler_subteam_count": int(len(selected_targets)),
            "scene_task_scheduler_scout_agent_count": int(len(scout_agents)),
            "scene_task_scheduler_selected_target_indices": [int(idx) for idx in selected_targets],
            "scene_task_scheduler_primary_target_index": int(primary),
            "scene_task_scheduler_secondary_target_index": None if secondary is None else int(secondary),
            "scene_task_scheduler_covered_target_indices": sorted(int(idx) for idx in self._covered),
            "scene_task_scheduler_target_min_distances_m": distances.astype(float).tolist(),
            "scene_task_agent_target_assignments": [int(value) for value in assignments.tolist()],
            "scene_task_scout_agent_indices": [int(idx) for idx in scout_agents],
            "scene_task_assignment_group_sizes": {str(key): len(value) for key, value in group_members.items()},
            "scene_task_graph_safe_lane_spacing_m": float(lane_spacing),
            "scene_task_graph_safe_offset_norm_mean_m": float(np.mean(np.linalg.norm(offsets[:, :2], axis=1))),
            "scene_task_graph_safe_offset_norm_max_m": float(np.max(np.linalg.norm(offsets[:, :2], axis=1))),
            **safety_metadata,
        }
        return offsets, metadata

    def forward(
        self,
        state: FrozenS4State,
        *,
        desc_prime: Sequence[float],
        layout_gene: Sequence[float],
        policy_update_index: int = 0,
    ) -> ExecutorOutput:
        desc = _as_float_array(desc_prime, shape=(2,))
        gene = _as_float_array(layout_gene, shape=(4,))
        offset, layer_metadata = self._graph_safe_offset(state)
        role_weights = _role_weights_from_persistent_offset(self.config, offset)
        segment = np.repeat(offset[:, None, :], int(self.config.segment_steps), axis=1)
        xy_bound = max(float(self.output_clip_xy_m), 1e-9)
        z_bound = max(float(self.output_clip_z_m), 1e-9)
        return ExecutorOutput(
            desc_prime=(float(desc[0]), float(desc[1])),
            layout_gene=tuple(float(v) for v in gene),
            desc_gate=0.0,
            desc_norm=(0.0, 0.0),
            role_weights=role_weights,
            command_segment_xyz_mps=segment,
            command_bounds_xyz_mps=(xy_bound, xy_bound, z_bound),
            metadata={
                "schema": "md_qd_swarm_s4_s5_graph_safe_scene_task_template_output_v1",
                "executor": "S4S5GraphSafeSceneTaskTemplateExecutor",
                "change_id": "s4_s5_e6k2_building_safe_reference_and_scoring_audit_20260628",
                "learned_executor_policy": False,
                "hand_template_probe_only": True,
                "scene_task_template_only": True,
                "desc_prime_in_actor_observation": False,
                "actor_input_receives_layout_gene": False,
                "policy_input_contains_scene_task_target": True,
                "qd_variable_only_changes_goal_or_slot": False,
                "direct_policy_authority": True,
                "runner_interpretation": "current_position_target_offset_xyz_m",
                "command_semantics": "non-learned graph-safe per-agent scene-task target offset from current live root telemetry",
                "role_names": list(self.role_names),
                **layer_metadata,
            },
        )


class S4S5SceneTaskWarmstartExecutor:
    """Supervised scene-task command warmstart trained from E4U labels."""

    role_names = S4S5DescriptorRoleSegmentExecutor.role_names

    def __init__(
        self,
        artifact_path: str | Path,
        scene_targets_xyz_m: Any,
        config: S4S5ExecutorConfig | None = None,
        *,
        target_index: int | None = None,
        target_hold_updates: int | None = None,
        scene_task_step_m: float | None = None,
        target_altitude_offset_m: float | None = None,
        min_altitude_m: float | None = None,
        max_altitude_m: float | None = None,
        scheduler_mode: str = "fixed_or_cycle",
        scheduler_target_radius_m: float = 6.0,
        scheduler_min_hold_updates: int = 12,
        scheduler_max_hold_updates: int = 60,
        scheduler_release_after_reached_updates: int = 4,
        scheduler_subteam_count: int = 2,
        scheduler_subteam_formation_radius_m: float = 0.85,
        scheduler_scout_agent_count: int = 2,
        scheduler_safety_radius_m: float = 0.55,
        scheduler_safety_filter_iters: int = 4,
        scheduler_learned_residual_alpha: float = 0.0,
        scheduler_descriptor_step_gain: float = 0.0,
    ) -> None:
        self.config = config or S4S5ExecutorConfig()
        self.artifact_path = Path(artifact_path)
        payload = json.loads(self.artifact_path.read_text(encoding="utf-8"))
        self.feature_names = tuple(str(name) for name in payload.get("feature_names", SCENE_TASK_WARMSTART_FEATURE_NAMES))
        if self.feature_names != tuple(SCENE_TASK_WARMSTART_FEATURE_NAMES):
            raise ValueError("Scene-task warmstart artifact feature_names do not match current executor.")
        weights = np.asarray(payload.get("linear_weights"), dtype=np.float64)
        bias = np.asarray(payload.get("linear_bias"), dtype=np.float64)
        if weights.shape != (len(SCENE_TASK_WARMSTART_FEATURE_NAMES), 3):
            raise ValueError(f"Invalid scene-task warmstart weights shape: {weights.shape}")
        if bias.shape != (3,):
            raise ValueError(f"Invalid scene-task warmstart bias shape: {bias.shape}")
        self.weights = weights
        self.bias = bias
        self.artifact = payload
        self.scene_targets_xyz_m = _points_xyz(scene_targets_xyz_m)
        self.target_index = int(payload.get("scene_task_target_index", 0) if target_index is None else target_index)
        self.target_hold_updates = int(
            payload.get("scene_task_target_hold_updates", 120) if target_hold_updates is None else target_hold_updates
        )
        self.scene_task_step_m = float(
            payload.get("scene_task_step_m", 1.20) if scene_task_step_m is None else scene_task_step_m
        )
        self.target_altitude_offset_m = float(
            payload.get("scene_task_target_altitude_offset_m", 0.80)
            if target_altitude_offset_m is None
            else target_altitude_offset_m
        )
        self.min_altitude_m = float(
            payload.get("scene_task_min_altitude_m", self.config.altitude_min_m)
            if min_altitude_m is None
            else min_altitude_m
        )
        self.max_altitude_m = float(
            payload.get("scene_task_max_altitude_m", self.config.altitude_max_m)
            if max_altitude_m is None
            else max_altitude_m
        )
        self.output_clip_xy_m = float(payload.get("output_clip_xy_m", self.scene_task_step_m))
        self.output_clip_z_m = float(payload.get("output_clip_z_m", self.max_altitude_m - self.min_altitude_m))
        self.output_clip_xy_m = min(self.output_clip_xy_m, self.scene_task_step_m)
        self.scheduler_mode = str(scheduler_mode).strip().lower()
        self.scheduler_target_radius_m = float(scheduler_target_radius_m)
        self.scheduler_min_hold_updates = max(1, int(scheduler_min_hold_updates))
        self.scheduler_max_hold_updates = max(self.scheduler_min_hold_updates, int(scheduler_max_hold_updates))
        self.scheduler_release_after_reached_updates = max(1, int(scheduler_release_after_reached_updates))
        self.scheduler_subteam_count = max(1, int(scheduler_subteam_count))
        self.scheduler_subteam_formation_radius_m = float(scheduler_subteam_formation_radius_m)
        self.scheduler_scout_agent_count = max(1, int(scheduler_scout_agent_count))
        self.scheduler_safety_radius_m = max(0.0, float(scheduler_safety_radius_m))
        self.scheduler_safety_filter_iters = max(0, int(scheduler_safety_filter_iters))
        self.scheduler_learned_residual_alpha = float(np.clip(float(scheduler_learned_residual_alpha), 0.0, 1.0))
        self.scheduler_descriptor_step_gain = float(np.clip(float(scheduler_descriptor_step_gain), 0.0, 0.50))
        self._scheduler_active_target_index: int | None = None
        self._scheduler_last_switch_update = 0
        self._scheduler_near_count = 0
        self._scheduler_covered: set[int] = set()
        self._scheduler_last_policy_update: int | None = None

    def _legacy_selected_target_index(self, *, policy_update_index: int = 0) -> int:
        if self.scene_targets_xyz_m.size == 0:
            return 0
        selected_index = int(self.target_index)
        if selected_index < 0:
            selected_index = (int(policy_update_index) // max(1, int(self.target_hold_updates))) % int(
                self.scene_targets_xyz_m.shape[0]
            )
        return max(0, min(int(self.scene_targets_xyz_m.shape[0]) - 1, selected_index))

    def _target_min_distances(self, positions: np.ndarray) -> np.ndarray:
        if self.scene_targets_xyz_m.size == 0:
            return np.zeros((0,), dtype=np.float64)
        values = []
        for target in self.scene_targets_xyz_m:
            distances = np.linalg.norm(positions - target[None, :], axis=1)
            values.append(float(np.min(distances)))
        return np.asarray(values, dtype=np.float64)

    @staticmethod
    def _min_pairwise_xy(points_xy: np.ndarray) -> float:
        if points_xy.shape[0] < 2:
            return float("inf")
        values: list[float] = []
        for i in range(points_xy.shape[0]):
            for j in range(i + 1, points_xy.shape[0]):
                values.append(float(np.linalg.norm(points_xy[i] - points_xy[j])))
        return float(min(values)) if values else float("inf")

    @staticmethod
    def _clip_xy_displacement(origin_xy: np.ndarray, desired_xy: np.ndarray, max_step_m: float) -> np.ndarray:
        delta = desired_xy - origin_xy
        norms = np.linalg.norm(delta, axis=1, keepdims=True)
        scale = np.minimum(1.0, float(max_step_m) / np.maximum(norms, 1e-9))
        return origin_xy + delta * scale

    def _apply_graph_safety_filter(
        self,
        positions_xy: np.ndarray,
        desired_xy: np.ndarray,
        *,
        max_step_m: float,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """CBF-inspired pairwise projection for the next high-level target set."""
        safe_radius = float(self.scheduler_safety_radius_m)
        filtered = desired_xy.astype(np.float64).copy()
        if safe_radius <= 0.0 or filtered.shape[0] < 2:
            filtered = self._clip_xy_displacement(positions_xy, filtered, max_step_m)
            return filtered, {
                "scene_task_graph_safety_filter_applied": False,
                "scene_task_graph_safety_radius_m": float(safe_radius),
                "scene_task_predicted_min_sep_before_m": self._min_pairwise_xy(desired_xy),
                "scene_task_predicted_min_sep_after_m": self._min_pairwise_xy(filtered),
                "scene_task_graph_safety_pair_corrections": 0,
            }

        before_min = self._min_pairwise_xy(filtered)
        pair_corrections = 0
        for _ in range(int(self.scheduler_safety_filter_iters)):
            for i in range(filtered.shape[0]):
                for j in range(i + 1, filtered.shape[0]):
                    delta = filtered[j] - filtered[i]
                    distance = float(np.linalg.norm(delta))
                    if distance >= safe_radius:
                        continue
                    if distance <= 1e-9:
                        fallback = positions_xy[j] - positions_xy[i]
                        fallback_norm = float(np.linalg.norm(fallback))
                        if fallback_norm <= 1e-9:
                            angle = 2.0 * np.pi * float(i) / float(max(1, filtered.shape[0]))
                            unit = np.asarray([np.cos(angle), np.sin(angle)], dtype=np.float64)
                        else:
                            unit = fallback / fallback_norm
                    else:
                        unit = delta / distance
                    correction = 0.55 * (safe_radius - distance)
                    filtered[i] -= unit * correction
                    filtered[j] += unit * correction
                    pair_corrections += 1
            filtered = self._clip_xy_displacement(positions_xy, filtered, max_step_m)

        after_min = self._min_pairwise_xy(filtered)
        return filtered, {
            "scene_task_graph_safety_filter_applied": True,
            "scene_task_graph_safety_radius_m": float(safe_radius),
            "scene_task_graph_safety_filter_iters": int(self.scheduler_safety_filter_iters),
            "scene_task_predicted_min_sep_before_m": float(before_min),
            "scene_task_predicted_min_sep_after_m": float(after_min),
            "scene_task_graph_safety_pair_corrections": int(pair_corrections),
        }

    def _nearest_uncovered_target(self, positions: np.ndarray, *, active_index: int) -> int:
        count = int(self.scene_targets_xyz_m.shape[0])
        if count <= 1:
            return active_index
        center_xy = np.mean(positions[:, :2], axis=0)
        candidates = [idx for idx in range(count) if idx != active_index and idx not in self._scheduler_covered]
        if not candidates:
            candidates = [idx for idx in range(count) if idx != active_index]
        if not candidates:
            return active_index

        def score(index: int) -> float:
            target = self.scene_targets_xyz_m[index]
            center_distance = float(np.linalg.norm(target[:2] - center_xy))
            active_distance = float(np.linalg.norm(target[:2] - self.scene_targets_xyz_m[active_index, :2]))
            return center_distance + 0.15 * active_distance

        return int(min(candidates, key=score))

    def _temporal_selected_target_index(
        self,
        state: FrozenS4State,
        *,
        policy_update_index: int = 0,
    ) -> tuple[int, dict[str, Any]]:
        count = int(self.scene_targets_xyz_m.shape[0])
        if count <= 0:
            return 0, {"scene_task_scheduler_mode": self.scheduler_mode, "scene_task_scheduler_blocked": "no_targets"}
        if self._scheduler_last_policy_update is not None and int(policy_update_index) < self._scheduler_last_policy_update:
            self._scheduler_active_target_index = None
            self._scheduler_last_switch_update = int(policy_update_index)
            self._scheduler_near_count = 0
            self._scheduler_covered.clear()
        self._scheduler_last_policy_update = int(policy_update_index)

        positions = state.positions_xyz_m.astype(np.float64)
        distances = self._target_min_distances(positions)
        for idx, distance in enumerate(distances):
            if float(distance) <= float(self.scheduler_target_radius_m):
                self._scheduler_covered.add(int(idx))

        if self._scheduler_active_target_index is None:
            initial = int(self.target_index)
            if initial < 0:
                center_xy = np.mean(positions[:, :2], axis=0)
                initial = int(
                    min(
                        range(count),
                        key=lambda idx: float(np.linalg.norm(self.scene_targets_xyz_m[idx, :2] - center_xy)),
                    )
                )
            self._scheduler_active_target_index = max(0, min(count - 1, initial))
            self._scheduler_last_switch_update = int(policy_update_index)
            self._scheduler_near_count = 0

        active = int(max(0, min(count - 1, self._scheduler_active_target_index)))
        active_distance = float(distances[active]) if distances.size else float("inf")
        if active_distance <= float(self.scheduler_target_radius_m):
            self._scheduler_near_count += 1
        else:
            self._scheduler_near_count = 0

        hold_updates = max(0, int(policy_update_index) - int(self._scheduler_last_switch_update))
        release_by_reach = (
            self._scheduler_near_count >= int(self.scheduler_release_after_reached_updates)
            and hold_updates >= int(self.scheduler_min_hold_updates)
        )
        release_by_stale = hold_updates >= int(self.scheduler_max_hold_updates)
        switch_reason = "hold"
        switched = False
        if release_by_reach or release_by_stale:
            next_index = self._nearest_uncovered_target(positions, active_index=active)
            if next_index != active:
                self._scheduler_active_target_index = int(next_index)
                self._scheduler_last_switch_update = int(policy_update_index)
                self._scheduler_near_count = 0
                switched = True
                switch_reason = "reached_release" if release_by_reach else "stale_release"
                active = int(next_index)
                active_distance = float(distances[active]) if distances.size else float("inf")

        metadata = {
            "scene_task_scheduler_mode": self.scheduler_mode,
            "scene_task_scheduler_stateful": True,
            "scene_task_scheduler_target_radius_m": float(self.scheduler_target_radius_m),
            "scene_task_scheduler_min_hold_updates": int(self.scheduler_min_hold_updates),
            "scene_task_scheduler_max_hold_updates": int(self.scheduler_max_hold_updates),
            "scene_task_scheduler_release_after_reached_updates": int(
                self.scheduler_release_after_reached_updates
            ),
            "scene_task_scheduler_switch_applied": bool(switched),
            "scene_task_scheduler_switch_reason": switch_reason,
            "scene_task_scheduler_hold_updates": int(hold_updates),
            "scene_task_scheduler_near_count": int(self._scheduler_near_count),
            "scene_task_scheduler_active_target_min_distance_m": float(active_distance),
            "scene_task_scheduler_target_min_distances_m": distances.astype(float).tolist(),
            "scene_task_scheduler_covered_target_indices": sorted(int(idx) for idx in self._scheduler_covered),
            "scene_task_scheduler_uncovered_target_indices": [
                int(idx) for idx in range(count) if idx not in self._scheduler_covered
            ],
        }
        return active, metadata

    def _selected_target_index(
        self,
        state: FrozenS4State,
        *,
        policy_update_index: int = 0,
    ) -> tuple[int, dict[str, Any]]:
        if self.scheduler_mode == "temporal":
            return self._temporal_selected_target_index(state, policy_update_index=int(policy_update_index))
        if self.scheduler_mode in {"temporal_subteam", "graph_safe_subteam"}:
            primary = self._legacy_selected_target_index(policy_update_index=int(policy_update_index))
            return primary, {
                "scene_task_scheduler_mode": self.scheduler_mode,
                "scene_task_scheduler_stateful": True,
                "scene_task_scheduler_primary_target_index": int(primary),
            }
        return self._legacy_selected_target_index(policy_update_index=int(policy_update_index)), {
            "scene_task_scheduler_mode": self.scheduler_mode,
            "scene_task_scheduler_stateful": False,
        }

    def _temporal_subteam_offset(self, state: FrozenS4State) -> tuple[np.ndarray, dict[str, Any]]:
        positions = state.positions_xyz_m.astype(np.float64)
        count = int(self.scene_targets_xyz_m.shape[0])
        if count <= 0:
            return np.zeros((state.num_agents, 3), dtype=np.float64), {
                "scene_task_temporal_subteam_assignment": False,
                "scene_task_subteam_blocked_reason": "manifest_targets_missing",
            }

        distances = self._target_min_distances(positions)
        for idx, distance in enumerate(distances):
            if float(distance) <= float(self.scheduler_target_radius_m):
                self._scheduler_covered.add(int(idx))

        center_xy = np.mean(positions[:, :2], axis=0)
        primary = max(0, min(count - 1, int(self.target_index if self.target_index >= 0 else 0)))
        candidates = [idx for idx in range(count) if idx not in self._scheduler_covered]
        if primary in candidates:
            ordered = [primary]
            candidates = [idx for idx in candidates if idx != primary]
        else:
            ordered = []
        candidates = sorted(
            candidates,
            key=lambda idx: float(np.linalg.norm(self.scene_targets_xyz_m[idx, :2] - center_xy)),
        )
        ordered.extend(candidates)
        if not ordered:
            ordered = sorted(
                range(count),
                key=lambda idx: float(np.linalg.norm(self.scene_targets_xyz_m[idx, :2] - center_xy)),
            )
        selected_targets = ordered[: max(1, min(self.scheduler_subteam_count, len(ordered)))]

        offsets = np.zeros((state.num_agents, 3), dtype=np.float64)
        assignments: list[int] = []
        agent_order = list(np.argsort(positions[:, 0] + 0.25 * positions[:, 1]))
        groups: dict[int, list[int]] = {int(target): [] for target in selected_targets}
        for rank, agent_idx in enumerate(agent_order):
            target_slot = min(
                len(selected_targets) - 1,
                int(rank * len(selected_targets) / max(1, state.num_agents)),
            )
            target_idx = int(selected_targets[target_slot])
            groups[target_idx].append(int(agent_idx))
            assignments.append(target_idx)

        for target_idx, members in groups.items():
            target = self.scene_targets_xyz_m[int(target_idx)]
            group_size = max(1, len(members))
            for local_rank, agent_idx in enumerate(members):
                angle = 2.0 * np.pi * float(local_rank) / float(group_size)
                formation_xy = self.scheduler_subteam_formation_radius_m * np.asarray(
                    [np.cos(angle), np.sin(angle)],
                    dtype=np.float64,
                )
                desired_xy = target[:2] + formation_xy
                delta_xy = desired_xy - positions[agent_idx, :2]
                distance_xy = float(np.linalg.norm(delta_xy))
                if distance_xy > 1e-9:
                    offsets[agent_idx, :2] = delta_xy / distance_xy * min(distance_xy, float(self.output_clip_xy_m))
                desired_z = float(
                    np.clip(
                        target[2] + self.target_altitude_offset_m,
                        self.min_altitude_m,
                        self.max_altitude_m,
                    )
                )
                offsets[agent_idx, 2] = float(
                    np.clip(
                        desired_z - positions[agent_idx, 2],
                        -float(self.output_clip_z_m),
                        float(self.output_clip_z_m),
                    )
                )

        metadata = {
            "scene_task_temporal_subteam_assignment": True,
            "scene_task_temporal_subteam_probe_only": True,
            "scene_task_scheduler_mode": self.scheduler_mode,
            "scene_task_scheduler_target_radius_m": float(self.scheduler_target_radius_m),
            "scene_task_scheduler_subteam_count": int(self.scheduler_subteam_count),
            "scene_task_scheduler_subteam_formation_radius_m": float(
                self.scheduler_subteam_formation_radius_m
            ),
            "scene_task_scheduler_selected_target_indices": [int(idx) for idx in selected_targets],
            "scene_task_scheduler_covered_target_indices": sorted(int(idx) for idx in self._scheduler_covered),
            "scene_task_scheduler_target_min_distances_m": distances.astype(float).tolist(),
            "scene_task_agent_target_assignments": [int(value) for value in assignments],
            "scene_task_assignment_group_sizes": {str(key): len(value) for key, value in groups.items()},
            "scene_task_subteam_offset_norm_mean_m": float(np.mean(np.linalg.norm(offsets[:, :2], axis=1))),
            "scene_task_subteam_offset_norm_max_m": float(np.max(np.linalg.norm(offsets[:, :2], axis=1))),
        }
        return offsets, metadata

    def _graph_safe_subteam_offset(
        self,
        state: FrozenS4State,
        *,
        max_step_m: float | None = None,
        descriptor_step_metadata: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        positions = state.positions_xyz_m.astype(np.float64)
        active_step_m = float(self.output_clip_xy_m if max_step_m is None else max_step_m)
        count = int(self.scene_targets_xyz_m.shape[0])
        if count <= 0:
            return np.zeros((state.num_agents, 3), dtype=np.float64), {
                "scene_task_graph_safe_assignment": False,
                "scene_task_graph_safe_blocked_reason": "manifest_targets_missing",
            }

        distances = self._target_min_distances(positions)
        for idx, distance in enumerate(distances):
            if float(distance) <= float(self.scheduler_target_radius_m):
                self._scheduler_covered.add(int(idx))

        primary = max(0, min(count - 1, int(self.target_index if self.target_index >= 0 else 0)))
        candidate_targets = [idx for idx in range(count) if idx != primary and idx not in self._scheduler_covered]
        if not candidate_targets:
            candidate_targets = [idx for idx in range(count) if idx != primary]

        assignments = np.full((state.num_agents,), primary, dtype=np.int64)
        selected_targets = [int(primary)]
        scout_agents: list[int] = []
        secondary: int | None = None
        if candidate_targets and state.num_agents > 1:
            scout_count = min(max(1, int(self.scheduler_scout_agent_count)), state.num_agents - 1)

            def candidate_score(target_idx: int) -> tuple[float, int]:
                target_xy = self.scene_targets_xyz_m[int(target_idx), :2]
                agent_distances = np.linalg.norm(positions[:, :2] - target_xy[None, :], axis=1)
                nearest = np.sort(agent_distances)[:scout_count]
                return float(np.mean(nearest)), int(target_idx)

            secondary = int(min(candidate_targets, key=candidate_score))
            selected_targets.append(int(secondary))
            secondary_distances = np.linalg.norm(
                positions[:, :2] - self.scene_targets_xyz_m[int(secondary), :2][None, :],
                axis=1,
            )
            scout_agents = [int(idx) for idx in np.argsort(secondary_distances)[:scout_count]]
            # The far-right tail is safest for the current city seed's target-3 scout lane.
            scout_agents = sorted(scout_agents, key=lambda idx: float(positions[idx, 0]))
            for agent_idx in scout_agents:
                assignments[int(agent_idx)] = int(secondary)

        desired_xy = positions[:, :2].copy()
        desired_z = positions[:, 2].copy()
        group_members: dict[int, list[int]] = {
            int(target_idx): [int(i) for i, value in enumerate(assignments.tolist()) if int(value) == int(target_idx)]
            for target_idx in selected_targets
        }
        lane_spacing = max(float(self.scheduler_safety_radius_m) * 1.35, 0.50)
        for target_idx, members in group_members.items():
            if not members:
                continue
            target = self.scene_targets_xyz_m[int(target_idx)]
            group_xy = positions[members, :2]
            direction = target[:2] - np.mean(group_xy, axis=0)
            direction_norm = float(np.linalg.norm(direction))
            if direction_norm <= 1e-9:
                direction = np.asarray([1.0, 0.0], dtype=np.float64)
                direction_norm = 1.0
            unit = direction / direction_norm
            perp = np.asarray([-unit[1], unit[0]], dtype=np.float64)
            ordered = sorted(members, key=lambda idx: float(np.dot(positions[idx, :2], perp)))
            mid = 0.5 * float(len(ordered) - 1)
            for rank, agent_idx in enumerate(ordered):
                lane = (float(rank) - mid) * lane_spacing
                stagger = -0.18 * lane_spacing * ((float(rank) % 2.0) - 0.5)
                desired_xy[int(agent_idx)] = target[:2] + perp * lane + unit * stagger
                desired_z[int(agent_idx)] = float(
                    np.clip(
                        target[2] + self.target_altitude_offset_m,
                        self.min_altitude_m,
                        self.max_altitude_m,
                    )
                )

        nominal_xy = self._clip_xy_displacement(positions[:, :2], desired_xy, active_step_m)
        filtered_xy, safety_metadata = self._apply_graph_safety_filter(
            positions[:, :2],
            nominal_xy,
            max_step_m=active_step_m,
        )
        offsets = np.zeros((state.num_agents, 3), dtype=np.float64)
        offsets[:, :2] = filtered_xy - positions[:, :2]
        offsets[:, 2] = np.clip(
            desired_z - positions[:, 2],
            -float(self.output_clip_z_m),
            float(self.output_clip_z_m),
        )

        metadata = {
            "scene_task_graph_safe_assignment": True,
            "scene_task_graph_safe_probe_only": True,
            "scene_task_scheduler_mode": self.scheduler_mode,
            "scene_task_scheduler_target_radius_m": float(self.scheduler_target_radius_m),
            "scene_task_scheduler_subteam_count": int(len(selected_targets)),
            "scene_task_scheduler_scout_agent_count": int(len(scout_agents)),
            "scene_task_scheduler_selected_target_indices": [int(idx) for idx in selected_targets],
            "scene_task_scheduler_primary_target_index": int(primary),
            "scene_task_scheduler_secondary_target_index": None if secondary is None else int(secondary),
            "scene_task_scheduler_covered_target_indices": sorted(int(idx) for idx in self._scheduler_covered),
            "scene_task_scheduler_target_min_distances_m": distances.astype(float).tolist(),
            "scene_task_agent_target_assignments": [int(value) for value in assignments.tolist()],
            "scene_task_scout_agent_indices": [int(idx) for idx in scout_agents],
            "scene_task_assignment_group_sizes": {str(key): len(value) for key, value in group_members.items()},
            "scene_task_graph_safe_lane_spacing_m": float(lane_spacing),
            "scene_task_graph_safe_active_step_m": float(active_step_m),
            "scene_task_graph_safe_offset_norm_mean_m": float(np.mean(np.linalg.norm(offsets[:, :2], axis=1))),
            "scene_task_graph_safe_offset_norm_max_m": float(np.max(np.linalg.norm(offsets[:, :2], axis=1))),
            **safety_metadata,
        }
        if descriptor_step_metadata:
            metadata.update(descriptor_step_metadata)
        return offsets, metadata

    def _descriptor_step_scale(
        self,
        *,
        desc_norm: np.ndarray,
        desc_gate: float,
        gene: np.ndarray,
    ) -> tuple[float, dict[str, Any]]:
        pair_drive = max(0.0, float(desc_norm[1]) - 0.5)
        gain = float(self.scheduler_descriptor_step_gain)
        scale = 1.0 + gain * float(desc_gate) * pair_drive
        scale = float(np.clip(scale, 1.0, 1.20))
        return scale, {
            "scene_task_descriptor_step_gate": gain > 0.0,
            "scene_task_descriptor_step_gain": float(gain),
            "scene_task_descriptor_step_scale": float(scale),
            "scene_task_descriptor_step_pair_drive": float(pair_drive),
            "scene_task_descriptor_step_gene_drive": 0.0,
            "scene_task_descriptor_step_desc_gate": float(desc_gate),
        }

    def forward(
        self,
        state: FrozenS4State,
        *,
        desc_prime: Sequence[float],
        layout_gene: Sequence[float],
        policy_update_index: int = 0,
    ) -> ExecutorOutput:
        desc = _as_float_array(desc_prime, shape=(2,))
        helper = S4S5DescriptorRoleSegmentExecutor(self.config)
        desc_norm, desc_gate = helper._normalize_desc(desc)
        gene = helper._normalize_gene(layout_gene)
        selected_index, scheduler_metadata = self._selected_target_index(
            state,
            policy_update_index=int(policy_update_index),
        )
        features = scene_task_warmstart_agent_features(
            state,
            desc_prime=desc,
            layout_gene=gene,
            scene_targets_xyz_m=self.scene_targets_xyz_m,
            target_index=selected_index,
            target_hold_updates=self.target_hold_updates,
            scene_task_step_m=self.scene_task_step_m,
            target_altitude_offset_m=self.target_altitude_offset_m,
            min_altitude_m=self.min_altitude_m,
            max_altitude_m=self.max_altitude_m,
            policy_update_index=int(policy_update_index),
            config=self.config,
        )
        offset = features @ self.weights + self.bias[None, :]
        bounds = np.asarray([self.output_clip_xy_m, self.output_clip_xy_m, self.output_clip_z_m], dtype=np.float64)
        offset = np.clip(offset, -bounds[None, :], bounds[None, :])
        learned_offset = offset.copy()
        limiter_metadata: dict[str, Any] = {}
        subteam_metadata: dict[str, Any] = {}
        if self.scheduler_mode == "graph_safe_subteam":
            step_scale, descriptor_step_metadata = self._descriptor_step_scale(
                desc_norm=desc_norm,
                desc_gate=desc_gate,
                gene=gene,
            )
            active_step_m = float(self.output_clip_xy_m) * float(step_scale)
            offset, subteam_metadata = self._graph_safe_subteam_offset(
                state,
                max_step_m=active_step_m,
                descriptor_step_metadata=descriptor_step_metadata,
            )
            residual_alpha = float(self.scheduler_learned_residual_alpha)
            if residual_alpha > 0.0:
                positions = state.positions_xyz_m.astype(np.float64)
                desired_xy = positions[:, :2] + offset[:, :2] + residual_alpha * (
                    learned_offset[:, :2] - offset[:, :2]
                )
                desired_xy = self._clip_xy_displacement(positions[:, :2], desired_xy, float(self.output_clip_xy_m))
                filtered_xy, residual_safety = self._apply_graph_safety_filter(
                    positions[:, :2],
                    desired_xy,
                    max_step_m=float(self.output_clip_xy_m),
                )
                blended = offset.copy()
                blended[:, :2] = filtered_xy - positions[:, :2]
                blended[:, 2] = np.clip(
                    offset[:, 2] + residual_alpha * (learned_offset[:, 2] - offset[:, 2]),
                    -float(self.output_clip_z_m),
                    float(self.output_clip_z_m),
                )
                offset = blended
                subteam_metadata.update(
                    {
                        "scene_task_learned_residual_applied": True,
                        "scene_task_learned_residual_alpha": float(residual_alpha),
                        "scene_task_learned_residual_xy_norm_mean_m": float(
                            np.mean(np.linalg.norm(learned_offset[:, :2] - offset[:, :2], axis=1))
                        ),
                        "scene_task_learned_residual_z_norm_mean_m": float(
                            np.mean(np.abs(learned_offset[:, 2] - offset[:, 2]))
                        ),
                        "scene_task_residual_safety_metadata": residual_safety,
                    }
                )
            else:
                subteam_metadata["scene_task_learned_residual_applied"] = False
                subteam_metadata["scene_task_learned_residual_alpha"] = 0.0
        elif self.scheduler_mode == "temporal_subteam":
            offset, subteam_metadata = self._temporal_subteam_offset(state)
        elif self.scene_targets_xyz_m.size:
            target = self.scene_targets_xyz_m[selected_index]
            center_xy = np.mean(state.positions_xyz_m[:, :2].astype(np.float64), axis=0)
            target_delta_xy = target[:2] - center_xy
            target_distance = float(np.linalg.norm(target_delta_xy))
            max_step = min(target_distance, float(self.output_clip_xy_m))
            raw_xy = offset[:, :2].copy()
            raw_magnitude = float(np.mean(np.linalg.norm(raw_xy, axis=1)))
            if max_step <= 1e-9 or target_distance <= 1e-9:
                formation_xy = np.zeros((2,), dtype=np.float64)
            else:
                target_direction = target_delta_xy / max(target_distance, 1e-9)
                formation_xy = target_direction * min(raw_magnitude, max_step)
            offset[:, :2] = formation_xy[None, :]
            limiter_metadata = {
                "scene_task_formation_coherent_xy_projection": True,
                "scene_task_distance_limiter": True,
                "scene_task_target_direction_projection": True,
                "scene_task_max_step_m": float(max_step),
                "scene_task_raw_xy_offset_norm_mean_m": float(np.mean(np.linalg.norm(raw_xy, axis=1))),
                "scene_task_projected_xy_offset_norm_m": float(np.linalg.norm(formation_xy)),
            }
        role_weights = _role_weights_from_persistent_offset(self.config, offset)
        segment = np.repeat(offset[:, None, :], int(self.config.segment_steps), axis=1)
        target_metadata: dict[str, Any] = {}
        if self.scene_targets_xyz_m.size:
            target = self.scene_targets_xyz_m[selected_index]
            center_xy = np.mean(state.positions_xyz_m[:, :2].astype(np.float64), axis=0)
            target_metadata = {
                "scene_task_target_count": int(self.scene_targets_xyz_m.shape[0]),
                "scene_task_target_index": int(selected_index),
                "scene_task_target_xyz_m": target.astype(float).tolist(),
                "scene_task_center_distance_m": float(np.linalg.norm(target[:2] - center_xy)),
            }
        return ExecutorOutput(
            desc_prime=(float(desc[0]), float(desc[1])),
            layout_gene=tuple(float(v) for v in gene),
            desc_gate=float(desc_gate),
            desc_norm=(float(desc_norm[0]), float(desc_norm[1])),
            role_weights=role_weights,
            command_segment_xyz_mps=segment,
            command_bounds_xyz_mps=(float(bounds[0]), float(bounds[1]), float(bounds[2])),
            metadata={
                "schema": "md_qd_swarm_s4_s5_scene_task_warmstart_executor_output_v1",
                "executor": "S4S5SceneTaskWarmstartExecutor",
                "artifact_path": str(self.artifact_path),
                "change_id": "s4_s5_e4x_scene_task_warmstart_target_direction_limiter_20260627",
                "mechanism_branch": (
                    "s4_s5_e6b_graph_safe_task_assignment_20260628"
                    if self.scheduler_mode == "graph_safe_subteam"
                    else (
                    "s4_s5_e6a_temporal_scene_task_scheduler_20260628"
                    if self.scheduler_mode in {"temporal", "temporal_subteam"}
                    else "s4_s5_e4x_scene_task_warmstart_target_direction_limiter_20260627"
                    )
                ),
                "parent_change_id": self.artifact.get("change_id"),
                "training_sample_count": self.artifact.get("training_sample_count"),
                "learned_executor_policy": True,
                "supervised_scene_task_warmstart": True,
                "scene_task_persistent_command_layer": True,
                "scene_task_template_only": False,
                "desc_prime_in_actor_observation": True,
                "actor_input_receives_layout_gene": True,
                "policy_input_contains_scene_task_target": True,
                "qd_variable_only_changes_goal_or_slot": False,
                "direct_policy_authority": True,
                "support_only_until_e4v_hard_stop_passes": True,
                "runner_interpretation": "current_position_target_offset_xyz_m",
                "command_semantics": "learned supervised per-agent scene-task target offset from current live root telemetry and manifest target nodes",
                "scene_task_step_m": float(self.scene_task_step_m),
                "scene_task_target_altitude_offset_m": float(self.target_altitude_offset_m),
                "scene_task_target_hold_updates": int(self.target_hold_updates),
                "scene_task_output_clip_xy_m": float(self.output_clip_xy_m),
                "role_names": list(self.role_names),
                **limiter_metadata,
                **target_metadata,
                **scheduler_metadata,
                **subteam_metadata,
            },
        )
