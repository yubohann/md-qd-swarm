"""Smoke-test the local cf2x USD as an IsaacLab Multirotor asset.

This is a rotor/thruster-actuation wiring check, not a learned quadrotor
controller. It verifies that the cf2x articulation can be spawned through
IsaacLab's contrib Multirotor class, that four propeller bodies are matched as
thrusters, and that a thrust target produces nonzero actuator/wrench buffers
while the simulator steps.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any
import os

from isaaclab.app import AppLauncher


def _app_headless_from_env() -> bool:
    raw = os.environ.get("ISAACLAB_HEADLESS", os.environ.get("HEADLESS", "1"))
    return str(raw).strip().lower() not in {"0", "false", "no", "off"}


def _app_enable_cameras_from_env_or_argv() -> bool:
    raw = os.environ.get("ENABLE_CAMERAS", "")
    if str(raw).strip().lower() in {"1", "true", "yes", "on"}:
        return True
    return any(
        arg in {
            "--enable-city-rescue-rgbd-camera",
            "--enable-city-rescue-semantic-camera",
        }
        for arg in sys.argv[1:]
    )


simulation_app = AppLauncher(headless=_app_headless_from_env(), enable_cameras=_app_enable_cameras_from_env_or_argv()).app


import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
import numpy as np
from isaaclab_contrib.actuators import ThrusterCfg
from isaaclab_contrib.assets import Multirotor, MultirotorCfg

from envs.mission_spec import MissionSpec
from envs.public_adapters.simple_swarm_env import SimpleSwarmEnv
from mdqd.io import load_structured_config, read_json, write_json


THRUSTER_NAMES = ["m1_prop", "m2_prop", "m3_prop", "m4_prop"]
TRACKER_LABEL_COLUMNS = [
    "target_thrust_m1_n",
    "target_thrust_m2_n",
    "target_thrust_m3_n",
    "target_thrust_m4_n",
    "wrench_fx_n",
    "wrench_fy_n",
    "wrench_fz_n",
    "wrench_tx_nm",
    "wrench_ty_nm",
    "wrench_tz_nm",
]


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_cf2x_path() -> Path:
    return project_root().parents[1] / "assets" / "new" / "cf2x.usd"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drone-usd", default=str(default_cf2x_path()))
    parser.add_argument("--output-dir", default="results/isaaclab_multirotor_cf2x_smoke")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--target-thrust", type=float, default=0.085)
    parser.add_argument(
        "--target-thrusts",
        type=float,
        nargs="*",
        default=None,
        help="Optional per-instance constant thrust targets. When set, the smoke spawns one cf2x per value.",
    )
    parser.add_argument("--initial-height", type=float, default=1.0)
    parser.add_argument("--env-spacing-x", type=float, default=2.0)
    parser.add_argument("--env-spacing-y", type=float, default=0.0)
    parser.add_argument(
        "--control-mode",
        choices=["constant", "hover_pd", "learned_tracker_guarded"],
        default="constant",
    )
    parser.add_argument("--hover-height", type=float, default=None)
    parser.add_argument("--altitude-kp", type=float, default=0.12)
    parser.add_argument("--altitude-kd", type=float, default=0.08)
    parser.add_argument("--attitude-kp", type=float, default=0.015)
    parser.add_argument("--attitude-kd", type=float, default=0.006)
    parser.add_argument("--yaw-rate-kd", type=float, default=0.0015)
    parser.add_argument("--lateral-kp", type=float, default=0.0)
    parser.add_argument("--lateral-kd", type=float, default=0.0)
    parser.add_argument("--max-tilt-rad", type=float, default=0.12)
    parser.add_argument("--target-xy-offset", type=float, nargs=2, default=(0.0, 0.0))
    parser.add_argument("--waypoint-start-step", type=int, default=0)
    parser.add_argument("--waypoint-ramp-steps", type=int, default=1)
    parser.add_argument(
        "--waypoint-trajectory-json",
        default=None,
        help="Optional policy replay trajectory JSON. Targets become scaled per-agent xy offsets from the first frame.",
    )
    parser.add_argument(
        "--policy-checkpoint",
        default=None,
        help="Optional high-level policy checkpoint. The script runs an online SimpleSwarmEnv rollout and bridges that trajectory to cf2x waypoint commands.",
    )
    parser.add_argument(
        "--policy-mission",
        default="configs/missions/rescue_search_3d.yaml",
        help="Mission config used with --policy-checkpoint for online high-level rollout.",
    )
    parser.add_argument("--policy-rollout-seed", type=int, default=1701)
    parser.add_argument("--policy-rollout-horizon", type=int, default=None)
    parser.add_argument(
        "--generated-trajectory-output",
        default=None,
        help="Optional path for the generated online high-level policy trajectory JSON. Defaults inside --output-dir.",
    )
    parser.add_argument(
        "--trajectory-agent-indices",
        type=int,
        nargs="*",
        default=None,
        help="Agent indices to map onto spawned cf2x instances. Defaults to the first N agents.",
    )
    parser.add_argument("--trajectory-scale", type=float, default=1.0)
    parser.add_argument("--trajectory-steps-per-frame", type=int, default=20)
    parser.add_argument(
        "--telemetry-stride",
        type=int,
        default=0,
        help="Optional sample stride for low-level tracker telemetry. Disabled when <= 0.",
    )
    parser.add_argument(
        "--telemetry-early-steps",
        type=int,
        default=0,
        help="Optional startup window with denser tracker telemetry samples. Disabled when <= 0.",
    )
    parser.add_argument(
        "--telemetry-early-stride",
        type=int,
        default=1,
        help="Sample stride inside --telemetry-early-steps.",
    )
    parser.add_argument(
        "--telemetry-output",
        default=None,
        help="Optional telemetry JSON path. Defaults to cf2x_tracking_telemetry.json inside --output-dir.",
    )
    parser.add_argument(
        "--tracker-imitation-model",
        default=None,
        help="Optional Patch74-style supervised tracker model. Runs online shadow inference by default; with learned_tracker_guarded it may command only when the guard passes.",
    )
    parser.add_argument(
        "--tracker-guard-warmup-steps",
        type=int,
        default=80,
        help="Initial simulator steps that always use hover_pd before learned_tracker_guarded can command.",
    )
    parser.add_argument(
        "--tracker-guard-max-thrust-delta-n",
        type=float,
        default=0.012,
        help="Maximum per-env absolute per-rotor difference from hover_pd for blended learned_tracker_guarded commands.",
    )
    parser.add_argument(
        "--tracker-guard-blend-alpha",
        type=float,
        default=1.0,
        help="Blend factor for guarded learned commands: target=(1-alpha)*hover_pd+alpha*model, clipped to [0, 1].",
    )
    parser.add_argument(
        "--tracker-guard-max-xy-target-error-m",
        type=float,
        default=1.0e9,
        help="Fallback to hover_pd when current xy target error exceeds this threshold.",
    )
    parser.add_argument(
        "--tracker-guard-max-z-error-m",
        type=float,
        default=1.0e9,
        help="Fallback to hover_pd when current absolute z error exceeds this threshold.",
    )
    parser.add_argument(
        "--tracker-guard-min-root-pairwise-xy-m",
        type=float,
        default=0.0,
        help="Fallback to hover_pd when the current minimum root xy separation is below this threshold.",
    )
    parser.add_argument(
        "--tracker-guard-max-roll-pitch-rad",
        type=float,
        default=1.0e9,
        help="Fallback to hover_pd when current absolute roll/pitch exceeds this threshold.",
    )
    parser.add_argument(
        "--tracker-guard-preserve-collective",
        action="store_true",
        help="Remove the learned residual's per-env mean thrust before blending, preserving hover_pd collective thrust.",
    )
    parser.add_argument("--export-usd", action="store_true", default=True)
    parser.add_argument(
        "--cleanup-sim",
        action="store_true",
        help="Try SimulationContext stop/clear cleanup before process exit. Disabled by default because it can hang in batch smoke runs.",
    )
    return parser


def _resolve_path(path: str) -> Path:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = project_root() / resolved
    return resolved.resolve()


def _safe_tensor(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def _env_mean_tensor(value: torch.Tensor | None) -> list[float] | None:
    if value is None:
        return None
    tensor = value.detach().float()
    if tensor.ndim <= 1:
        return [float(item) for item in tensor.cpu().tolist()]
    dims = tuple(range(1, tensor.ndim))
    return [float(item) for item in tensor.mean(dim=dims).cpu().tolist()]


def _summarize_cf2x_usd(usd_path: Path) -> dict[str, Any]:
    from pxr import Usd

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        return {"ok": False, "error": "Usd.Stage.Open returned None"}
    prims = list(stage.Traverse())
    rows: list[dict[str, Any]] = []
    for prim in prims:
        path = str(prim.GetPath())
        low = path.lower()
        schemas = list(prim.GetAppliedSchemas())
        if any(token in low for token in ["crazyflie", "body", "m1_prop", "m2_prop", "m3_prop", "m4_prop"]) or schemas:
            rows.append(
                {
                    "path": path,
                    "type": prim.GetTypeName(),
                    "schemas": schemas,
                }
            )
    return {
        "ok": True,
        "default_prim": str(stage.GetDefaultPrim().GetPath()) if stage.GetDefaultPrim() else None,
        "prim_count": len(prims),
        "interesting": rows,
    }


def _cf2x_multirotor_cfg(usd_path: Path, *, dt: float, initial_height: float) -> MultirotorCfg:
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
    return MultirotorCfg(
        prim_path="/World/Env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(usd_path),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                linear_damping=0.02,
                angular_damping=0.02,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=1,
            ),
        ),
        init_state=MultirotorCfg.InitialStateCfg(
            pos=(0.0, 0.0, float(initial_height)),
            rot=(1.0, 0.0, 0.0, 0.0),
            lin_vel=(0.0, 0.0, 0.0),
            ang_vel=(0.0, 0.0, 0.0),
            rps={name: 0.0 for name in THRUSTER_NAMES},
        ),
        actuators={
            "thrusters": ThrusterCfg(
                dt=float(dt),
                thrust_range=(0.0, 0.18),
                max_thrust_rate=100000.0,
                thrust_const_range=(1.0e-6, 1.0e-6),
                tau_inc_range=(0.04, 0.06),
                tau_dec_range=(0.02, 0.03),
                torque_to_thrust_ratio=yaw_ratio,
                thruster_names_expr=THRUSTER_NAMES,
            )
        },
        allocation_matrix=allocation_matrix,
        rotor_directions=[1, -1, 1, -1],
    )


def _export_stage(output_dir: Path) -> tuple[bool, str | None]:
    if not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=True)
    usd_path = output_dir / "cf2x_multirotor_smoke_scene.usda"
    try:
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        if stage is None:
            return False, None
        return bool(stage.GetRootLayer().Export(str(usd_path))), str(usd_path)
    except Exception:
        return False, None


def _create_xform(prim_path: str, translation: tuple[float, float, float]) -> None:
    import omni.usd
    from pxr import Gf, UsdGeom

    stage = omni.usd.get_context().get_stage()
    xform = UsdGeom.Xform.Define(stage, prim_path)
    xform.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in translation]))


def _new_stage() -> None:
    import omni.usd

    omni.usd.get_context().new_stage()


def _load_waypoint_trajectory(
    trajectory_path: Path,
    *,
    expected_instances: int,
    agent_indices: list[int] | None,
    scale: float,
    device: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    payload = json.loads(trajectory_path.read_text(encoding="utf-8"))
    raw = torch.tensor(payload["trajectory"], device=device, dtype=torch.float32)
    if raw.ndim != 3 or raw.shape[2] < 2:
        raise ValueError(f"Expected trajectory shape [frames, agents, xy...], got {tuple(raw.shape)}.")
    if raw.shape[0] < 2:
        raise ValueError("Trajectory bridge requires at least two frames.")
    selected_agents = list(agent_indices) if agent_indices else list(range(expected_instances))
    if len(selected_agents) != expected_instances:
        raise ValueError(
            f"Expected {expected_instances} trajectory agent indices, got {len(selected_agents)}."
        )
    if min(selected_agents) < 0 or max(selected_agents) >= int(raw.shape[1]):
        raise ValueError(f"Trajectory agent indices {selected_agents} out of range for {raw.shape[1]} agents.")
    selected_xy = raw[:, selected_agents, :2]
    offsets = (selected_xy - selected_xy[0:1]) * float(scale)
    summary = {
        "source": str(trajectory_path),
        "source_frames": int(raw.shape[0]),
        "source_agents": int(raw.shape[1]),
        "selected_agent_indices": selected_agents,
        "trajectory_scale": float(scale),
        "source_initial_xy": selected_xy[0].detach().cpu().tolist(),
        "source_final_xy": selected_xy[-1].detach().cpu().tolist(),
        "scaled_final_offsets_m": offsets[-1].detach().cpu().tolist(),
    }
    return offsets, summary


def _augment_np(obs: np.ndarray) -> np.ndarray:
    return np.concatenate([obs, np.ones((obs.shape[0], 1), dtype=float)], axis=1)


def _policy_from_checkpoint(checkpoint: dict[str, Any]):
    if "weights" not in checkpoint:
        raise ValueError("Only checkpoints with a `weights` matrix are supported for cf2x online policy commands.")
    weights = np.asarray(checkpoint["weights"], dtype=float)
    alpha = max(0.05, min(1.0, float(checkpoint.get("policy_smoothing_alpha", 1.0))))
    previous: np.ndarray | None = None

    def policy(obs: np.ndarray) -> np.ndarray:
        nonlocal previous
        raw = np.clip(_augment_np(obs) @ weights, -1.0, 1.0)
        if alpha >= 0.999:
            previous = raw.copy()
            return raw
        if previous is None or previous.shape != raw.shape:
            previous = np.zeros_like(raw)
        action = np.clip(alpha * raw + (1.0 - alpha) * previous, -1.0, 1.0)
        previous = action.copy()
        return action

    return str(checkpoint.get("learner_name", checkpoint.get("schema", "unknown"))), float(alpha), policy


class _TrackerMLP(torch.nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def _load_tracker_imitation_model(path: Path, *, device: str) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = _TrackerMLP(
        int(checkpoint["input_dim"]),
        int(checkpoint["output_dim"]),
        int(checkpoint.get("hidden_dim", 96)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return {
        "path": str(path),
        "model": model,
        "feature_mean": checkpoint["feature_mean"].to(device=device, dtype=torch.float32),
        "feature_std": checkpoint["feature_std"].to(device=device, dtype=torch.float32),
        "label_mean": checkpoint["label_mean"].to(device=device, dtype=torch.float32),
        "label_std": checkpoint["label_std"].to(device=device, dtype=torch.float32),
        "input_dim": int(checkpoint["input_dim"]),
        "output_dim": int(checkpoint["output_dim"]),
        "hidden_dim": int(checkpoint.get("hidden_dim", 96)),
    }


def _mission_id_for_tracker(args: argparse.Namespace, generated_policy_trajectory: dict[str, Any] | None) -> int:
    mission_text = " ".join(
        str(value)
        for value in [
            getattr(args, "policy_mission", ""),
            generated_policy_trajectory.get("mission_id") if generated_policy_trajectory else "",
        ]
    ).lower()
    if "formation" in mission_text:
        return 1
    if "rescue" in mission_text:
        return 0
    return -1


def _tracker_features(
    robot: Multirotor,
    *,
    mission_id: int,
    target_xy_w: torch.Tensor,
    xy_target_error: torch.Tensor,
    z_error: torch.Tensor,
    euler_xyz: torch.Tensor,
    pairwise_xy: torch.Tensor,
    target_pairwise_xy: torch.Tensor,
) -> torch.Tensor:
    root_state = robot.data.root_state_w
    root_pos = robot.data.root_pos_w
    root_vel = root_state[:, 7:13]
    root_pairwise_min = float(pairwise_xy.min().detach().cpu()) if pairwise_xy.numel() else 0.0
    target_pairwise_min = float(target_pairwise_xy.min().detach().cpu()) if target_pairwise_xy.numel() else 0.0
    mission_column = torch.full(
        (robot.num_instances, 1), float(mission_id), device=robot.device, dtype=torch.float32
    )
    pair_columns = torch.tensor(
        [root_pairwise_min, target_pairwise_min], device=robot.device, dtype=torch.float32
    ).view(1, 2).repeat(robot.num_instances, 1)
    return torch.cat(
        [
            mission_column,
            target_xy_w - root_pos[:, :2],
            xy_target_error.view(-1, 1),
            z_error.view(-1, 1),
            root_pos[:, 2:3],
            root_vel,
            euler_xyz,
            pair_columns,
        ],
        dim=1,
    )


def _tracker_true_labels(robot: Multirotor) -> torch.Tensor | None:
    if not hasattr(robot, "_internal_wrench_target_sim"):
        return None
    wrench = robot._internal_wrench_target_sim
    if wrench is None:
        return None
    return torch.cat([robot.data.thrust_target, wrench], dim=1).detach()


def _tracker_predict(tracker: dict[str, Any], features: torch.Tensor) -> torch.Tensor:
    model: _TrackerMLP = tracker["model"]
    norm_features = (features - tracker["feature_mean"]) / tracker["feature_std"]
    with torch.no_grad():
        pred_norm = model(norm_features)
    return pred_norm * tracker["label_std"] + tracker["label_mean"]


def _new_tracker_shadow_stats() -> dict[str, Any]:
    return {
        "count": 0,
        "sum_abs": torch.zeros(len(TRACKER_LABEL_COLUMNS), dtype=torch.float64),
        "max_abs": torch.zeros(len(TRACKER_LABEL_COLUMNS), dtype=torch.float64),
        "worst": None,
    }


def _update_tracker_shadow_stats(
    stats: dict[str, Any],
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    step_idx: int,
) -> torch.Tensor:
    abs_error = (pred - target).abs().detach().cpu().double()
    stats["count"] += int(abs_error.shape[0])
    stats["sum_abs"] += abs_error.sum(dim=0)
    stats["max_abs"] = torch.maximum(stats["max_abs"], abs_error.max(dim=0).values)
    flat_index = int(torch.argmax(abs_error).item())
    env_index = flat_index // abs_error.shape[1]
    label_index = flat_index % abs_error.shape[1]
    candidate = {
        "step": int(step_idx),
        "env_index": int(env_index),
        "label": TRACKER_LABEL_COLUMNS[label_index],
        "target": float(target.detach().cpu()[env_index, label_index].item()),
        "prediction": float(pred.detach().cpu()[env_index, label_index].item()),
        "abs_error": float(abs_error[env_index, label_index].item()),
    }
    if stats["worst"] is None or candidate["abs_error"] > float(stats["worst"]["abs_error"]):
        stats["worst"] = candidate
    return abs_error.float()


def _finalize_tracker_shadow_stats(stats: dict[str, Any], *, model_path: str) -> dict[str, Any]:
    count = max(1, int(stats["count"]))
    mae = stats["sum_abs"] / float(count)
    max_abs = stats["max_abs"]
    per_label_mae = {
        label: float(mae[idx].item()) for idx, label in enumerate(TRACKER_LABEL_COLUMNS)
    }
    per_label_max = {
        label: float(max_abs[idx].item()) for idx, label in enumerate(TRACKER_LABEL_COLUMNS)
    }
    thrust_mae = float(mae[:4].mean().item())
    wrench_mae = float(mae[4:].mean().item())
    return {
        "mode": "shadow",
        "model": model_path,
        "sample_count": int(stats["count"]),
        "overall_mae": float(mae.mean().item()),
        "thrust_mae_n": thrust_mae,
        "wrench_mae": wrench_mae,
        "per_label_mae": per_label_mae,
        "per_label_max_abs_error": per_label_max,
        "worst_label_error": stats["worst"],
        "limits": [
            "The learned tracker model runs online shadow inference only.",
            "hover_pd remains the controller in this run; the model does not command the cf2x assets.",
        ],
    }


def _new_tracker_guard_stats() -> dict[str, Any]:
    return {
        "env_step_count": 0,
        "model_commanded_env_steps": 0,
        "fallback_env_steps": 0,
        "warmup_fallback_env_steps": 0,
        "delta_fallback_env_steps": 0,
        "nonfinite_fallback_env_steps": 0,
        "state_fallback_env_steps": 0,
        "xy_error_fallback_env_steps": 0,
        "z_error_fallback_env_steps": 0,
        "separation_fallback_env_steps": 0,
        "attitude_fallback_env_steps": 0,
        "max_thrust_delta_n": 0.0,
        "max_raw_thrust_delta_n": 0.0,
        "worst_thrust_delta": None,
        "worst_raw_thrust_delta": None,
    }


def _update_tracker_guard_stats(
    stats: dict[str, Any],
    *,
    safe_mask: torch.Tensor,
    finite_mask: torch.Tensor,
    delta_mask: torch.Tensor,
    xy_mask: torch.Tensor,
    z_mask: torch.Tensor,
    separation_mask: torch.Tensor,
    attitude_mask: torch.Tensor,
    thrust_delta: torch.Tensor,
    raw_thrust_delta: torch.Tensor,
    step_idx: int,
    warmup_steps: int,
) -> list[str]:
    safe_cpu = safe_mask.detach().cpu().bool()
    finite_cpu = finite_mask.detach().cpu().bool()
    delta_mask_cpu = delta_mask.detach().cpu().bool()
    xy_mask_cpu = xy_mask.detach().cpu().bool()
    z_mask_cpu = z_mask.detach().cpu().bool()
    separation_mask_cpu = separation_mask.detach().cpu().bool()
    attitude_mask_cpu = attitude_mask.detach().cpu().bool()
    delta_cpu = thrust_delta.detach().cpu().float()
    raw_delta_cpu = raw_thrust_delta.detach().cpu().float()
    count = int(safe_cpu.numel())
    safe_count = int(safe_cpu.sum().item())
    warmup_blocked = int(step_idx) < int(warmup_steps)
    stats["env_step_count"] += count
    stats["model_commanded_env_steps"] += safe_count
    stats["fallback_env_steps"] += count - safe_count
    if warmup_blocked:
        stats["warmup_fallback_env_steps"] += count - safe_count
    warmup_cpu = torch.full((count,), not warmup_blocked, dtype=torch.bool)
    after_warmup_cpu = warmup_cpu
    nonfinite_fallback_mask = after_warmup_cpu & (~finite_cpu)
    delta_fallback_mask = after_warmup_cpu & finite_cpu & (~delta_mask_cpu)
    state_ready_mask = after_warmup_cpu & finite_cpu & delta_mask_cpu
    xy_fallback_mask = state_ready_mask & (~xy_mask_cpu)
    z_fallback_mask = state_ready_mask & xy_mask_cpu & (~z_mask_cpu)
    separation_fallback_mask = state_ready_mask & xy_mask_cpu & z_mask_cpu & (~separation_mask_cpu)
    attitude_fallback_mask = (
        state_ready_mask & xy_mask_cpu & z_mask_cpu & separation_mask_cpu & (~attitude_mask_cpu)
    )
    state_fallback_mask = state_ready_mask & (
        (~xy_mask_cpu) | (~z_mask_cpu) | (~separation_mask_cpu) | (~attitude_mask_cpu)
    )
    stats["nonfinite_fallback_env_steps"] += int(nonfinite_fallback_mask.sum().item())
    if not warmup_blocked:
        stats["delta_fallback_env_steps"] += int(delta_fallback_mask.sum().item())
        stats["state_fallback_env_steps"] += int(state_fallback_mask.sum().item())
        stats["xy_error_fallback_env_steps"] += int(xy_fallback_mask.sum().item())
        stats["z_error_fallback_env_steps"] += int(z_fallback_mask.sum().item())
        stats["separation_fallback_env_steps"] += int(separation_fallback_mask.sum().item())
        stats["attitude_fallback_env_steps"] += int(attitude_fallback_mask.sum().item())
    if count:
        max_value = float(delta_cpu.max().item())
        if max_value > float(stats["max_thrust_delta_n"]):
            env_index = int(torch.argmax(delta_cpu).item())
            stats["max_thrust_delta_n"] = max_value
            stats["worst_thrust_delta"] = {
                "step": int(step_idx),
                "env_index": env_index,
                "abs_thrust_delta_n": max_value,
                "safe": bool(safe_cpu[env_index].item()),
            }
        raw_max_value = float(raw_delta_cpu.max().item())
        if raw_max_value > float(stats["max_raw_thrust_delta_n"]):
            env_index = int(torch.argmax(raw_delta_cpu).item())
            stats["max_raw_thrust_delta_n"] = raw_max_value
            stats["worst_raw_thrust_delta"] = {
                "step": int(step_idx),
                "env_index": env_index,
                "raw_abs_thrust_delta_n": raw_max_value,
                "safe": bool(safe_cpu[env_index].item()),
            }
    reasons: list[str] = []
    for env_idx in range(count):
        if bool(safe_cpu[env_idx].item()):
            reasons.append("model")
        elif warmup_blocked:
            reasons.append("warmup_fallback")
        elif not bool(finite_cpu[env_idx].item()):
            reasons.append("nonfinite_fallback")
        elif not bool(delta_mask_cpu[env_idx].item()):
            reasons.append("delta_fallback")
        elif not bool(xy_mask_cpu[env_idx].item()):
            reasons.append("xy_error_fallback")
        elif not bool(z_mask_cpu[env_idx].item()):
            reasons.append("z_error_fallback")
        elif not bool(separation_mask_cpu[env_idx].item()):
            reasons.append("separation_fallback")
        elif not bool(attitude_mask_cpu[env_idx].item()):
            reasons.append("attitude_fallback")
        else:
            reasons.append("state_fallback")
    return reasons


def _finalize_tracker_guard_stats(
    stats: dict[str, Any],
    *,
    model_path: str,
    warmup_steps: int,
    max_thrust_delta_n: float,
    blend_alpha: float,
    max_xy_target_error_m: float,
    max_z_error_m: float,
    min_root_pairwise_xy_m: float,
    max_roll_pitch_rad: float,
    preserve_collective: bool,
) -> dict[str, Any]:
    count = max(1, int(stats["env_step_count"]))
    commanded = int(stats["model_commanded_env_steps"])
    fallback = int(stats["fallback_env_steps"])
    return {
        "mode": "learned_tracker_guarded",
        "model": model_path,
        "env_step_count": int(stats["env_step_count"]),
        "model_commanded_env_steps": commanded,
        "fallback_env_steps": fallback,
        "model_commanded_fraction": float(commanded / count),
        "fallback_fraction": float(fallback / count),
        "warmup_fallback_env_steps": int(stats["warmup_fallback_env_steps"]),
        "delta_fallback_env_steps": int(stats["delta_fallback_env_steps"]),
        "nonfinite_fallback_env_steps": int(stats["nonfinite_fallback_env_steps"]),
        "state_fallback_env_steps": int(stats["state_fallback_env_steps"]),
        "xy_error_fallback_env_steps": int(stats["xy_error_fallback_env_steps"]),
        "z_error_fallback_env_steps": int(stats["z_error_fallback_env_steps"]),
        "separation_fallback_env_steps": int(stats["separation_fallback_env_steps"]),
        "attitude_fallback_env_steps": int(stats["attitude_fallback_env_steps"]),
        "warmup_steps": int(warmup_steps),
        "max_allowed_thrust_delta_n": float(max_thrust_delta_n),
        "blend_alpha": float(blend_alpha),
        "max_xy_target_error_m": float(max_xy_target_error_m),
        "max_z_error_m": float(max_z_error_m),
        "min_root_pairwise_xy_m": float(min_root_pairwise_xy_m),
        "max_roll_pitch_rad": float(max_roll_pitch_rad),
        "preserve_collective": bool(preserve_collective),
        "max_observed_thrust_delta_n": float(stats["max_thrust_delta_n"]),
        "max_raw_thrust_delta_n": float(stats["max_raw_thrust_delta_n"]),
        "worst_thrust_delta": stats["worst_thrust_delta"],
        "worst_raw_thrust_delta": stats["worst_raw_thrust_delta"],
        "limits": [
            "The learned tracker commands only when the per-env safety gate and state envelope pass.",
            "hover_pd remains the fallback controller for warmup, nonfinite predictions, large blended thrust deltas, and state-envelope violations.",
        ],
    }


def _generate_policy_trajectory(
    *,
    checkpoint_path: Path,
    mission_path: Path,
    seed: int,
    horizon: int | None,
    output_path: Path,
) -> dict[str, Any]:
    mission = MissionSpec.from_dict(load_structured_config(mission_path))
    checkpoint = read_json(checkpoint_path)
    learner_name, smoothing_alpha, policy = _policy_from_checkpoint(checkpoint)
    env = SimpleSwarmEnv(mission, seed=int(seed), horizon=horizon)
    obs = env.reset()
    total_reward = 0.0
    done = False
    while not done:
        actions = policy(obs)
        obs, reward, done, _info = env.step(actions)
        total_reward += float(reward)
    metrics = env.metrics()
    metrics["episode_return"] = float(total_reward / max(1, env.t))
    payload = {
        "schema": "md_qd_swarm_cf2x_online_policy_trajectory_v1",
        "source": "online_checkpoint_rollout",
        "mission_id": mission.mission_id,
        "mission_path": str(mission_path),
        "checkpoint": str(checkpoint_path),
        "learner_name": learner_name,
        "policy_smoothing_alpha": smoothing_alpha,
        "seed": int(seed),
        "horizon": int(horizon or mission.time_limit),
        "steps": int(env.t),
        "agents": int(env.n_agents),
        "metrics": metrics,
        "trajectory": env.trajectory,
        "limitation": "Online high-level SimpleSwarmEnv policy rollout used as cf2x waypoint commands; low-level rotor tracking remains hand-coded.",
    }
    write_json(output_path, payload)
    return payload


def _pair_labels(count: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(count) for j in range(i + 1, count)]


def _pairwise_xy(points_xy: torch.Tensor) -> torch.Tensor:
    if int(points_xy.shape[0]) < 2:
        return torch.empty((0,), device=points_xy.device, dtype=points_xy.dtype)
    return torch.pdist(points_xy, p=2)


def _summarize_pairwise_xy(samples: list[torch.Tensor], *, count: int) -> dict[str, Any]:
    pairs = _pair_labels(count)
    if not samples or not pairs:
        return {
            "pair_count": 0,
            "min_xy_m": None,
            "final_min_xy_m": None,
            "final_mean_xy_m": None,
            "final_pairwise_xy_m": [],
            "min_pairwise_xy_m": [],
        }
    stack = torch.stack(samples, dim=0)
    final = stack[-1]
    mins = stack.min(dim=0).values
    global_min = stack.min()
    step_mins = stack.min(dim=1).values
    min_step = int(torch.argmin(step_mins).item())
    return {
        "pair_count": len(pairs),
        "min_xy_m": float(global_min),
        "min_xy_step": min_step,
        "final_min_xy_m": float(final.min()),
        "final_mean_xy_m": float(final.mean()),
        "final_max_xy_m": float(final.max()),
        "final_pairwise_xy_m": [
            {"pair": [i, j], "distance_m": float(final[idx])}
            for idx, (i, j) in enumerate(pairs)
        ],
        "min_pairwise_xy_m": [
            {"pair": [i, j], "distance_m": float(mins[idx])}
            for idx, (i, j) in enumerate(pairs)
        ],
    }


def _make_sim(device: str, dt: float):
    sim_cfg = sim_utils.SimulationCfg(dt=float(dt))
    sim_cfg.gravity = (0.0, 0.0, -9.81)
    sim_cfg.device = str(device)
    return sim_utils.SimulationContext(sim_cfg)


def _euler_xyz(robot: Multirotor) -> torch.Tensor:
    roll, pitch, yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w)
    return torch.stack((roll, pitch, yaw), dim=-1)


def _hover_pd_target(
    robot: Multirotor,
    base_thrusts: torch.Tensor,
    *,
    hover_height: float | torch.Tensor,
    target_xy_w: torch.Tensor,
    altitude_kp: float,
    altitude_kd: float,
    attitude_kp: float,
    attitude_kd: float,
    yaw_rate_kd: float,
    desired_yaw_w: torch.Tensor | None = None,
    yaw_kp: float = 0.0,
    lateral_kp: float,
    lateral_kd: float,
    max_tilt_rad: float,
) -> torch.Tensor:
    pos_z = robot.data.root_pos_w[:, 2]
    lin_vel_z = robot.data.root_lin_vel_w[:, 2]
    pos_xy = robot.data.root_pos_w[:, :2]
    lin_vel_xy = robot.data.root_lin_vel_w[:, :2]
    euler = _euler_xyz(robot)
    ang_vel_b = robot.data.root_ang_vel_b
    base_collective = base_thrusts * float(robot.num_thrusters)
    if isinstance(hover_height, torch.Tensor):
        target_z = hover_height.to(device=robot.device, dtype=pos_z.dtype).reshape(-1)
    else:
        target_z = torch.full_like(pos_z, float(hover_height))
    collective = base_collective + float(altitude_kp) * (target_z - pos_z) - float(altitude_kd) * lin_vel_z
    collective = torch.clamp(collective, min=0.0, max=0.18 * float(robot.num_thrusters))
    desired_acc_xy = float(lateral_kp) * (target_xy_w - pos_xy) - float(lateral_kd) * lin_vel_xy
    desired_tilt = torch.clamp(desired_acc_xy / 9.81, min=-float(max_tilt_rad), max=float(max_tilt_rad))
    desired_pitch = desired_tilt[:, 0]
    desired_roll = -desired_tilt[:, 1]
    desired_wrench = torch.zeros((robot.num_instances, 6), device=robot.device, dtype=torch.float32)
    desired_wrench[:, 2] = collective
    desired_wrench[:, 3] = float(attitude_kp) * (desired_roll - euler[:, 0]) - float(attitude_kd) * ang_vel_b[:, 0]
    desired_wrench[:, 4] = float(attitude_kp) * (desired_pitch - euler[:, 1]) - float(attitude_kd) * ang_vel_b[:, 1]
    yaw_wrench = -float(yaw_rate_kd) * ang_vel_b[:, 2]
    if desired_yaw_w is not None:
        desired_yaw = desired_yaw_w.to(device=robot.device, dtype=euler.dtype).reshape(-1)
        if desired_yaw.numel() != robot.num_instances:
            raise ValueError("desired_yaw_w must contain one yaw target per robot")
        yaw_error = torch.atan2(torch.sin(desired_yaw - euler[:, 2]), torch.cos(desired_yaw - euler[:, 2]))
        yaw_wrench = float(yaw_kp) * yaw_error + yaw_wrench
    desired_wrench[:, 5] = yaw_wrench
    allocator = torch.linalg.pinv(robot.allocation_matrix)
    target = (allocator @ desired_wrench.T).T
    return torch.clamp(target, min=0.0, max=0.18)


def run_smoke(args: argparse.Namespace) -> dict[str, Any]:
    root = project_root()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    usd_path = _resolve_path(args.drone_usd)
    report: dict[str, Any] = {
        "schema": "md_qd_swarm_cf2x_multirotor_smoke_v1",
        "ok": False,
        "status": "not_started",
        "drone_usd": str(usd_path),
        "rotor_level_articulation_attempted": True,
        "rotor_level_training": False,
        "learned_controller": False,
        "limitations": [
            "This smoke only checks asset spawning and thrust actuator wiring.",
            "It is not policy inference or a trained rotor-level task.",
        ],
    }
    try:
        if not usd_path.exists():
            raise FileNotFoundError(f"Missing cf2x USD: {usd_path}")
        target_values = (
            [float(value) for value in args.target_thrusts]
            if args.target_thrusts
            else [float(args.target_thrust)]
        )
        if not target_values:
            raise ValueError("At least one target thrust is required.")
        report["usd_introspection"] = _summarize_cf2x_usd(usd_path)
        cfg = _cf2x_multirotor_cfg(usd_path, dt=float(args.dt), initial_height=float(args.initial_height))
        _new_stage()
        sim = _make_sim(str(args.device), float(args.dt))
        cleanup_status: dict[str, Any] = {"attempted": bool(args.cleanup_sim)}
        try:
            for env_idx in range(len(target_values)):
                _create_xform(
                    f"/World/Env_{env_idx}",
                    (float(args.env_spacing_x) * env_idx, float(args.env_spacing_y) * env_idx, 0.0),
                )
            robot = Multirotor(cfg)
            sim.reset()
            robot.update(sim.cfg.dt)
            initialized = bool(getattr(robot, "is_initialized", False))
            if int(robot.num_instances) != len(target_values):
                raise RuntimeError(
                    f"Expected {len(target_values)} multirotor instances, got {robot.num_instances}."
                )
            initial_root = robot.data.root_pos_w.clone()
            target = torch.tensor(target_values, device=robot.device, dtype=torch.float32).view(-1, 1)
            target = target.repeat(1, robot.num_thrusters)
            robot.set_thrust_target(target)
            thrust_target_set = bool(torch.allclose(robot.data.thrust_target, target, atol=1e-6))
            applied_samples: list[float] = []
            applied_samples_by_env: list[torch.Tensor] = []
            wrench_samples: list[list[float]] = []
            euler_samples: list[torch.Tensor] = []
            xy_drift_samples: list[torch.Tensor] = []
            xy_target_error_samples: list[torch.Tensor] = []
            z_error_samples: list[torch.Tensor] = []
            pairwise_xy_samples: list[torch.Tensor] = []
            target_pairwise_xy_samples: list[torch.Tensor] = []
            base_thrusts = torch.tensor(target_values, device=robot.device, dtype=torch.float32)
            hover_height = float(args.hover_height) if args.hover_height is not None else float(args.initial_height)
            base_target_xy_w = initial_root[:, :2].clone()
            target_xy_offset = torch.tensor(args.target_xy_offset, device=robot.device, dtype=torch.float32)
            target_xy_w = base_target_xy_w.clone()
            step_count = max(1, int(args.steps))
            waypoint_start_step = max(0, int(args.waypoint_start_step))
            waypoint_ramp_steps = max(1, int(args.waypoint_ramp_steps))
            trajectory_steps_per_frame = max(1, int(args.trajectory_steps_per_frame))
            waypoint_offsets: torch.Tensor | None = None
            trajectory_bridge: dict[str, Any] | None = None
            generated_policy_trajectory: dict[str, Any] | None = None
            waypoint_trajectory_json = args.waypoint_trajectory_json
            if args.policy_checkpoint:
                checkpoint_path = _resolve_path(args.policy_checkpoint)
                mission_path = _resolve_path(args.policy_mission)
                generated_path = (
                    _resolve_path(args.generated_trajectory_output)
                    if args.generated_trajectory_output
                    else output_dir / "cf2x_online_policy_trajectory.json"
                )
                generated_policy_trajectory = _generate_policy_trajectory(
                    checkpoint_path=checkpoint_path,
                    mission_path=mission_path,
                    seed=int(args.policy_rollout_seed),
                    horizon=args.policy_rollout_horizon,
                    output_path=generated_path,
                )
                waypoint_trajectory_json = str(generated_path)
            if waypoint_trajectory_json:
                trajectory_path = _resolve_path(waypoint_trajectory_json)
                waypoint_offsets, trajectory_bridge = _load_waypoint_trajectory(
                    trajectory_path,
                    expected_instances=len(target_values),
                    agent_indices=args.trajectory_agent_indices,
                    scale=float(args.trajectory_scale),
                    device=str(robot.device),
                )
                trajectory_bridge["trajectory_steps_per_frame"] = trajectory_steps_per_frame
                if generated_policy_trajectory is not None:
                    trajectory_bridge["source_kind"] = "online_checkpoint_rollout"
                    trajectory_bridge["online_policy"] = {
                        "schema": generated_policy_trajectory.get("schema"),
                        "mission_id": generated_policy_trajectory.get("mission_id"),
                        "mission_path": generated_policy_trajectory.get("mission_path"),
                        "checkpoint": generated_policy_trajectory.get("checkpoint"),
                        "learner_name": generated_policy_trajectory.get("learner_name"),
                        "policy_smoothing_alpha": generated_policy_trajectory.get("policy_smoothing_alpha"),
                        "seed": generated_policy_trajectory.get("seed"),
                        "horizon": generated_policy_trajectory.get("horizon"),
                        "steps": generated_policy_trajectory.get("steps"),
                        "agents": generated_policy_trajectory.get("agents"),
                        "metrics": generated_policy_trajectory.get("metrics"),
                        "generated_trajectory_json": str(trajectory_path),
                    }
            telemetry_stride = max(0, int(args.telemetry_stride))
            telemetry_early_steps = max(0, int(args.telemetry_early_steps))
            telemetry_early_stride = max(1, int(args.telemetry_early_stride))
            tracker_imitation: dict[str, Any] | None = None
            tracker_shadow_stats: dict[str, Any] | None = None
            tracker_guard_stats: dict[str, Any] | None = None
            tracker_mission_id = -1
            if args.tracker_imitation_model:
                tracker_path = _resolve_path(args.tracker_imitation_model)
                tracker_imitation = _load_tracker_imitation_model(tracker_path, device=str(robot.device))
                tracker_shadow_stats = _new_tracker_shadow_stats()
                tracker_mission_id = _mission_id_for_tracker(args, generated_policy_trajectory)
                if args.control_mode == "learned_tracker_guarded":
                    tracker_guard_stats = _new_tracker_guard_stats()
            if args.control_mode == "learned_tracker_guarded" and tracker_imitation is None:
                raise ValueError("--control-mode learned_tracker_guarded requires --tracker-imitation-model.")
            tracker_guard_warmup_steps = max(0, int(args.tracker_guard_warmup_steps))
            tracker_guard_max_thrust_delta = max(0.0, float(args.tracker_guard_max_thrust_delta_n))
            tracker_guard_blend_alpha = min(1.0, max(0.0, float(args.tracker_guard_blend_alpha)))
            tracker_guard_max_xy_target_error = max(0.0, float(args.tracker_guard_max_xy_target_error_m))
            tracker_guard_max_z_error = max(0.0, float(args.tracker_guard_max_z_error_m))
            tracker_guard_min_root_pairwise_xy = max(0.0, float(args.tracker_guard_min_root_pairwise_xy_m))
            tracker_guard_max_roll_pitch = max(0.0, float(args.tracker_guard_max_roll_pitch_rad))
            tracker_guard_preserve_collective = bool(args.tracker_guard_preserve_collective)
            telemetry_records: list[dict[str, Any]] = []
            for step_idx in range(step_count):
                tracker_guard_prediction: torch.Tensor | None = None
                tracker_guard_raw_abs_thrust_delta: torch.Tensor | None = None
                tracker_guard_abs_thrust_delta: torch.Tensor | None = None
                tracker_guard_safe_mask: torch.Tensor | None = None
                tracker_guard_state_safe_mask: torch.Tensor | None = None
                tracker_guard_target: torch.Tensor | None = None
                tracker_guard_reasons: list[str] | None = None
                if waypoint_offsets is not None:
                    if step_idx < waypoint_start_step:
                        target_offset = torch.zeros_like(waypoint_offsets[0])
                    else:
                        source_pos = float(step_idx - waypoint_start_step) / float(trajectory_steps_per_frame)
                        lo_idx = min(int(source_pos), int(waypoint_offsets.shape[0]) - 1)
                        hi_idx = min(lo_idx + 1, int(waypoint_offsets.shape[0]) - 1)
                        alpha = float(source_pos - lo_idx) if hi_idx != lo_idx else 0.0
                        target_offset = (1.0 - alpha) * waypoint_offsets[lo_idx] + alpha * waypoint_offsets[hi_idx]
                    target_xy_w = base_target_xy_w + target_offset
                else:
                    if step_idx < waypoint_start_step:
                        waypoint_alpha = 0.0
                    else:
                        waypoint_alpha = min(1.0, float(step_idx - waypoint_start_step + 1) / float(waypoint_ramp_steps))
                    target_xy_w = base_target_xy_w + waypoint_alpha * target_xy_offset.view(1, 2)
                if args.control_mode in {"hover_pd", "learned_tracker_guarded"}:
                    hover_target = _hover_pd_target(
                        robot,
                        base_thrusts,
                        hover_height=hover_height,
                        target_xy_w=target_xy_w,
                        altitude_kp=float(args.altitude_kp),
                        altitude_kd=float(args.altitude_kd),
                        attitude_kp=float(args.attitude_kp),
                        attitude_kd=float(args.attitude_kd),
                        yaw_rate_kd=float(args.yaw_rate_kd),
                        lateral_kp=float(args.lateral_kp),
                        lateral_kd=float(args.lateral_kd),
                        max_tilt_rad=float(args.max_tilt_rad),
                    )
                    target = hover_target
                    if args.control_mode == "learned_tracker_guarded":
                        assert tracker_imitation is not None
                        guard_euler_xyz = _euler_xyz(robot)
                        guard_xy_target_error = torch.linalg.norm(
                            robot.data.root_pos_w[:, :2] - target_xy_w,
                            dim=1,
                        )
                        guard_z_error = (robot.data.root_pos_w[:, 2] - hover_height).abs()
                        guard_pairwise_xy = _pairwise_xy(robot.data.root_pos_w[:, :2])
                        guard_target_pairwise_xy = _pairwise_xy(target_xy_w)
                        guard_features = _tracker_features(
                            robot,
                            mission_id=tracker_mission_id,
                            target_xy_w=target_xy_w,
                            xy_target_error=guard_xy_target_error,
                            z_error=guard_z_error,
                            euler_xyz=guard_euler_xyz,
                            pairwise_xy=guard_pairwise_xy,
                            target_pairwise_xy=guard_target_pairwise_xy,
                        )
                        tracker_guard_prediction = _tracker_predict(tracker_imitation, guard_features)
                        predicted_thrust = torch.clamp(
                            tracker_guard_prediction[:, : robot.num_thrusters],
                            min=0.0,
                            max=0.18,
                        )
                        learned_residual = predicted_thrust - hover_target
                        if tracker_guard_preserve_collective:
                            learned_residual = learned_residual - learned_residual.mean(dim=1, keepdim=True)
                        blended_thrust = torch.clamp(
                            hover_target + tracker_guard_blend_alpha * learned_residual,
                            min=0.0,
                            max=0.18,
                        )
                        tracker_guard_raw_abs_thrust_delta = (
                            predicted_thrust - hover_target
                        ).abs().max(dim=1).values
                        tracker_guard_abs_thrust_delta = (blended_thrust - hover_target).abs().max(dim=1).values
                        finite_mask = torch.isfinite(predicted_thrust).all(dim=1) & torch.isfinite(
                            blended_thrust
                        ).all(dim=1)
                        warmup_mask = torch.full(
                            (robot.num_instances,),
                            step_idx >= tracker_guard_warmup_steps,
                            device=robot.device,
                            dtype=torch.bool,
                        )
                        delta_mask = tracker_guard_abs_thrust_delta <= tracker_guard_max_thrust_delta
                        xy_mask = guard_xy_target_error <= tracker_guard_max_xy_target_error
                        z_mask = guard_z_error <= tracker_guard_max_z_error
                        max_abs_roll_pitch = guard_euler_xyz[:, :2].abs().max(dim=1).values
                        attitude_mask = max_abs_roll_pitch <= tracker_guard_max_roll_pitch
                        if guard_pairwise_xy.numel():
                            separation_ok = bool(
                                (guard_pairwise_xy.min() >= tracker_guard_min_root_pairwise_xy)
                                .detach()
                                .cpu()
                                .item()
                            )
                        else:
                            separation_ok = True
                        separation_mask = torch.full(
                            (robot.num_instances,),
                            separation_ok,
                            device=robot.device,
                            dtype=torch.bool,
                        )
                        tracker_guard_state_safe_mask = xy_mask & z_mask & separation_mask & attitude_mask
                        tracker_guard_safe_mask = (
                            finite_mask & warmup_mask & delta_mask & tracker_guard_state_safe_mask
                        )
                        target = torch.where(tracker_guard_safe_mask.view(-1, 1), blended_thrust, hover_target)
                        tracker_guard_target = target
                        if tracker_guard_stats is not None:
                            tracker_guard_reasons = _update_tracker_guard_stats(
                                tracker_guard_stats,
                                safe_mask=tracker_guard_safe_mask,
                                finite_mask=finite_mask,
                                delta_mask=delta_mask,
                                xy_mask=xy_mask,
                                z_mask=z_mask,
                                separation_mask=separation_mask,
                                attitude_mask=attitude_mask,
                                thrust_delta=tracker_guard_abs_thrust_delta,
                                raw_thrust_delta=tracker_guard_raw_abs_thrust_delta,
                                step_idx=step_idx,
                                warmup_steps=tracker_guard_warmup_steps,
                            )
                    robot.set_thrust_target(target)
                robot.write_data_to_sim()
                sim.step(render=False)
                robot.update(sim.cfg.dt)
                euler_xyz = _euler_xyz(robot)
                xy_drift = torch.linalg.norm((robot.data.root_pos_w - initial_root)[:, :2], dim=1)
                xy_target_error = torch.linalg.norm(robot.data.root_pos_w[:, :2] - target_xy_w, dim=1)
                z_error = (robot.data.root_pos_w[:, 2] - hover_height).abs()
                pairwise_xy = _pairwise_xy(robot.data.root_pos_w[:, :2])
                target_pairwise_xy = _pairwise_xy(target_xy_w)
                tracker_prediction: torch.Tensor | None = None
                tracker_abs_error: torch.Tensor | None = None
                if tracker_imitation is not None and tracker_shadow_stats is not None:
                    tracker_target = _tracker_true_labels(robot)
                    if tracker_target is not None:
                        tracker_features = _tracker_features(
                            robot,
                            mission_id=tracker_mission_id,
                            target_xy_w=target_xy_w,
                            xy_target_error=xy_target_error,
                            z_error=z_error,
                            euler_xyz=euler_xyz,
                            pairwise_xy=pairwise_xy,
                            target_pairwise_xy=target_pairwise_xy,
                        )
                        tracker_prediction = _tracker_predict(tracker_imitation, tracker_features)
                        tracker_abs_error = _update_tracker_shadow_stats(
                            tracker_shadow_stats,
                            tracker_prediction,
                            tracker_target,
                            step_idx=step_idx,
                        )
                euler_samples.append(euler_xyz.detach().cpu().clone())
                xy_drift_samples.append(xy_drift.detach().cpu())
                xy_target_error_samples.append(xy_target_error.detach().cpu())
                z_error_samples.append(z_error.detach().cpu())
                pairwise_xy_samples.append(pairwise_xy.detach().cpu())
                target_pairwise_xy_samples.append(target_pairwise_xy.detach().cpu())
                stride_sample = telemetry_stride > 0 and (
                    step_idx % telemetry_stride == 0 or step_idx == step_count - 1
                )
                early_sample = telemetry_early_steps > 0 and (
                    step_idx < telemetry_early_steps and step_idx % telemetry_early_stride == 0
                )
                if stride_sample or early_sample:
                    root_state = robot.data.root_state_w.detach().cpu()
                    sample_reasons: list[str] = []
                    if early_sample:
                        sample_reasons.append("early")
                    if telemetry_stride > 0 and step_idx % telemetry_stride == 0:
                        sample_reasons.append("stride")
                    if step_idx == step_count - 1:
                        sample_reasons.append("final")
                    telemetry_records.append(
                        {
                            "step": int(step_idx),
                            "sample_reasons": sample_reasons,
                            "sim_time_s": float((step_idx + 1) * float(args.dt)),
                            "target_xy_w": target_xy_w.detach().cpu().tolist(),
                            "root_pos_w": robot.data.root_pos_w.detach().cpu().tolist(),
                            "root_velocity_w": root_state[:, 7:13].tolist(),
                            "euler_xyz_rad": euler_xyz.detach().cpu().tolist(),
                            "xy_target_error_m": xy_target_error.detach().cpu().tolist(),
                            "z_error_m": z_error.detach().cpu().tolist(),
                            "root_pairwise_min_xy_m": float(pairwise_xy.min().detach().cpu())
                            if pairwise_xy.numel()
                            else None,
                            "target_pairwise_min_xy_m": float(target_pairwise_xy.min().detach().cpu())
                            if target_pairwise_xy.numel()
                            else None,
                            "thrust_target_mean_by_env_n": _env_mean_tensor(robot.data.thrust_target),
                            "applied_thrust_mean_by_env_n": _env_mean_tensor(robot.data.applied_thrust),
                            "thrust_target_by_env_n": _safe_tensor(robot.data.thrust_target),
                            "applied_thrust_by_env_n": _safe_tensor(robot.data.applied_thrust)
                            if robot.data.applied_thrust is not None
                            else None,
                            "wrench_target_body_frame": _safe_tensor(robot._internal_wrench_target_sim)
                            if hasattr(robot, "_internal_wrench_target_sim")
                            else None,
                            "tracker_imitation_prediction_by_env": _safe_tensor(tracker_prediction)
                            if tracker_prediction is not None
                            else None,
                            "tracker_imitation_abs_error_by_env": _safe_tensor(tracker_abs_error)
                            if tracker_abs_error is not None
                            else None,
                            "tracker_guarded_prediction_by_env": _safe_tensor(tracker_guard_prediction)
                            if tracker_guard_prediction is not None
                            else None,
                            "tracker_guarded_raw_abs_thrust_delta_by_env_n": _safe_tensor(
                                tracker_guard_raw_abs_thrust_delta
                            )
                            if tracker_guard_raw_abs_thrust_delta is not None
                            else None,
                            "tracker_guarded_abs_thrust_delta_by_env_n": _safe_tensor(
                                tracker_guard_abs_thrust_delta
                            )
                            if tracker_guard_abs_thrust_delta is not None
                            else None,
                            "tracker_guarded_safe_by_env": _safe_tensor(tracker_guard_safe_mask)
                            if tracker_guard_safe_mask is not None
                            else None,
                            "tracker_guarded_state_safe_by_env": _safe_tensor(tracker_guard_state_safe_mask)
                            if tracker_guard_state_safe_mask is not None
                            else None,
                            "tracker_guarded_target_by_env_n": _safe_tensor(tracker_guard_target)
                            if tracker_guard_target is not None
                            else None,
                            "tracker_guarded_reason_by_env": tracker_guard_reasons,
                        }
                    )
                if robot.data.applied_thrust is not None:
                    applied_samples.append(float(robot.data.applied_thrust.mean().detach().cpu()))
                    applied_samples_by_env.append(robot.data.applied_thrust.detach().cpu().clone())
                if hasattr(robot, "_internal_wrench_target_sim"):
                    wrench_samples.append(_safe_tensor(robot._internal_wrench_target_sim[0]))
            final_root = robot.data.root_pos_w.clone()
            final_vel = robot.data.root_state_w[:, 7:13].clone()
            delta = final_root - initial_root
            export_ok, exported_usd = _export_stage(output_dir) if bool(args.export_usd) else (False, None)
            mean_applied = float(sum(applied_samples) / max(1, len(applied_samples))) if applied_samples else 0.0
            if applied_samples_by_env:
                applied_stack = torch.stack(applied_samples_by_env, dim=0)
                mean_applied_by_env = applied_stack.mean(dim=(0, 2)).tolist()
            else:
                mean_applied_by_env = [0.0 for _ in target_values]
            last_wrench = wrench_samples[-1] if wrench_samples else None
            per_instance = []
            initial_cpu = initial_root.detach().cpu()
            final_cpu = final_root.detach().cpu()
            delta_cpu = delta.detach().cpu()
            final_vel_cpu = final_vel.detach().cpu()
            if euler_samples:
                euler_stack = torch.stack(euler_samples, dim=0)
                max_abs_roll_pitch = torch.max(torch.abs(euler_stack[:, :, :2]), dim=0).values.max(dim=1).values
                final_euler_xyz = euler_stack[-1]
            else:
                max_abs_roll_pitch = torch.zeros(len(target_values))
                final_euler_xyz = torch.zeros(len(target_values), 3)
            max_xy_drift = torch.stack(xy_drift_samples, dim=0).max(dim=0).values if xy_drift_samples else torch.zeros(len(target_values))
            max_xy_target_error = (
                torch.stack(xy_target_error_samples, dim=0).max(dim=0).values
                if xy_target_error_samples
                else torch.zeros(len(target_values))
            )
            final_xy_target_error = torch.linalg.norm(final_root[:, :2] - target_xy_w, dim=1).detach().cpu()
            final_target_xy_cpu = target_xy_w.detach().cpu()
            if trajectory_bridge is not None:
                trajectory_bridge["final_target_xy_w"] = final_target_xy_cpu.tolist()
                trajectory_bridge["final_target_offsets_m"] = (final_target_xy_cpu - initial_cpu[:, :2]).tolist()
            max_abs_z_error = torch.stack(z_error_samples, dim=0).max(dim=0).values if z_error_samples else torch.zeros(len(target_values))
            pairwise_separation = {
                "env_spacing_x_m": float(args.env_spacing_x),
                "env_spacing_y_m": float(args.env_spacing_y),
                "root_xy": _summarize_pairwise_xy(pairwise_xy_samples, count=len(target_values)),
                "target_xy": _summarize_pairwise_xy(target_pairwise_xy_samples, count=len(target_values)),
            }
            tracker_shadow_summary = None
            if tracker_imitation is not None and tracker_shadow_stats is not None:
                tracker_shadow_summary = _finalize_tracker_shadow_stats(
                    tracker_shadow_stats,
                    model_path=str(tracker_imitation["path"]),
                )
            tracker_guard_summary = None
            if tracker_imitation is not None and tracker_guard_stats is not None:
                tracker_guard_summary = _finalize_tracker_guard_stats(
                    tracker_guard_stats,
                    model_path=str(tracker_imitation["path"]),
                    warmup_steps=tracker_guard_warmup_steps,
                    max_thrust_delta_n=tracker_guard_max_thrust_delta,
                    blend_alpha=tracker_guard_blend_alpha,
                    max_xy_target_error_m=tracker_guard_max_xy_target_error,
                    max_z_error_m=tracker_guard_max_z_error,
                    min_root_pairwise_xy_m=tracker_guard_min_root_pairwise_xy,
                    max_roll_pitch_rad=tracker_guard_max_roll_pitch,
                    preserve_collective=tracker_guard_preserve_collective,
                )
            telemetry_info = None
            if telemetry_records:
                telemetry_path = (
                    _resolve_path(str(args.telemetry_output))
                    if args.telemetry_output
                    else output_dir / "cf2x_tracking_telemetry.json"
                )
                telemetry_xy_values = [
                    float(value)
                    for record in telemetry_records
                    for value in record.get("xy_target_error_m", [])
                ]
                telemetry_z_values = [
                    abs(float(value))
                    for record in telemetry_records
                    for value in record.get("z_error_m", [])
                ]
                telemetry_root_sep = [
                    float(record["root_pairwise_min_xy_m"])
                    for record in telemetry_records
                    if record.get("root_pairwise_min_xy_m") is not None
                ]
                telemetry_payload = {
                    "schema": "md_qd_swarm_cf2x_tracker_telemetry_v1",
                    "source_report": str(output_dir / "cf2x_multirotor_smoke_report.json"),
                    "sample_stride": telemetry_stride,
                    "early_sample_steps": telemetry_early_steps,
                    "early_sample_stride": telemetry_early_stride,
                    "tracker_imitation_model": str(tracker_imitation["path"])
                    if tracker_imitation is not None
                    else None,
                    "tracker_label_columns": TRACKER_LABEL_COLUMNS
                    if tracker_imitation is not None
                    else None,
                    "tracker_imitation_shadow": tracker_shadow_summary,
                    "tracker_guarded_control": tracker_guard_summary,
                    "sample_count": len(telemetry_records),
                    "records": telemetry_records,
                    "summary": {
                        "max_sampled_xy_target_error_m": max(telemetry_xy_values)
                        if telemetry_xy_values
                        else 0.0,
                        "mean_sampled_xy_target_error_m": sum(telemetry_xy_values)
                        / max(1, len(telemetry_xy_values)),
                        "max_sampled_abs_z_error_m": max(telemetry_z_values)
                        if telemetry_z_values
                        else 0.0,
                        "min_sampled_root_pairwise_xy_m": min(telemetry_root_sep)
                        if telemetry_root_sep
                        else None,
                    },
                }
                write_json(telemetry_path, telemetry_payload)
                telemetry_info = {
                    "path": str(telemetry_path),
                    "sample_stride": telemetry_stride,
                    "sample_count": len(telemetry_records),
                    **telemetry_payload["summary"],
                }
            for env_idx, value in enumerate(target_values):
                per_instance.append(
                    {
                        "env_index": env_idx,
                        "target_thrust_n": value,
                        "mean_applied_thrust_n": float(mean_applied_by_env[env_idx]),
                        "initial_root_pos_w": initial_cpu[env_idx].tolist(),
                        "final_root_pos_w": final_cpu[env_idx].tolist(),
                        "delta_root_pos_w": delta_cpu[env_idx].tolist(),
                        "root_position_changed_m": float(torch.linalg.norm(delta_cpu[env_idx])),
                        "vertical_delta_m": float(delta_cpu[env_idx, 2]),
                        "horizontal_drift_m": float(torch.linalg.norm(delta_cpu[env_idx, :2])),
                        "max_horizontal_drift_m": float(max_xy_drift[env_idx]),
                        "final_target_xy_w": final_target_xy_cpu[env_idx].tolist(),
                        "final_xy_target_error_m": float(final_xy_target_error[env_idx]),
                        "max_xy_target_error_m": float(max_xy_target_error[env_idx]),
                        "max_abs_z_error_m": float(max_abs_z_error[env_idx]),
                        "max_abs_roll_pitch_rad": float(max_abs_roll_pitch[env_idx]),
                        "final_euler_xyz_rad": final_euler_xyz[env_idx].tolist(),
                        "final_root_velocity_w": final_vel_cpu[env_idx].tolist(),
                    }
                )
            best_vertical = min(per_instance, key=lambda row: abs(float(row["vertical_delta_m"])))
            best_hover_like = min(
                per_instance,
                key=lambda row: abs(float(row["vertical_delta_m"]))
                + 0.25 * float(row["horizontal_drift_m"])
                + 0.2 * float(row["max_abs_roll_pitch_rad"]),
            )
            report.update(
                {
                    "ok": bool(initialized and robot.num_thrusters == 4 and thrust_target_set and mean_applied > 0.0),
                    "status": "multirotor_thruster_smoke_complete",
                    "limitations": [
                        "This smoke verifies cf2x Multirotor actuator wiring and command tracking in IsaacLab.",
                        "High-level policy commands, when present, are waypoint references rather than learned rotor-level task control.",
                        "learned_tracker_guarded uses a supervised imitation model with per-env hover_pd fallback; it is not rotor-level task training.",
                    ],
                    "multirotor_asset_loaded": True,
                    "multirotor_initialized": initialized,
                    "num_instances": int(robot.num_instances),
                    "num_bodies": int(robot.num_bodies),
                    "num_thrusters": int(robot.num_thrusters),
                    "thruster_names": list(robot.thruster_names),
                    "allocation_matrix_present": cfg.allocation_matrix is not None,
                    "allocation_matrix": cfg.allocation_matrix,
                    "thrust_target_set": thrust_target_set,
                    "control_mode": str(args.control_mode),
                    "controller": {
                        "hover_height": hover_height,
                        "altitude_kp": float(args.altitude_kp),
                        "altitude_kd": float(args.altitude_kd),
                        "attitude_kp": float(args.attitude_kp),
                        "attitude_kd": float(args.attitude_kd),
                        "yaw_rate_kd": float(args.yaw_rate_kd),
                        "lateral_kp": float(args.lateral_kp),
                        "lateral_kd": float(args.lateral_kd),
                        "max_tilt_rad": float(args.max_tilt_rad),
                        "target_xy_offset_m": [float(value) for value in args.target_xy_offset],
                        "waypoint_start_step": int(args.waypoint_start_step),
                        "waypoint_ramp_steps": int(args.waypoint_ramp_steps),
                        "waypoint_trajectory_json": str(args.waypoint_trajectory_json)
                        if args.waypoint_trajectory_json
                        else None,
                        "policy_checkpoint": str(args.policy_checkpoint) if args.policy_checkpoint else None,
                        "policy_mission": str(args.policy_mission) if args.policy_checkpoint else None,
                        "policy_rollout_seed": int(args.policy_rollout_seed)
                        if args.policy_checkpoint
                        else None,
                        "policy_rollout_horizon": int(args.policy_rollout_horizon)
                        if args.policy_checkpoint and args.policy_rollout_horizon is not None
                        else None,
                        "generated_trajectory_output": str(args.generated_trajectory_output)
                        if args.generated_trajectory_output
                        else None,
                        "trajectory_agent_indices": list(args.trajectory_agent_indices)
                        if args.trajectory_agent_indices
                        else None,
                        "trajectory_scale": float(args.trajectory_scale),
                        "trajectory_steps_per_frame": int(args.trajectory_steps_per_frame),
                        "env_spacing_x_m": float(args.env_spacing_x),
                        "env_spacing_y_m": float(args.env_spacing_y),
                        "telemetry_stride": int(args.telemetry_stride),
                        "telemetry_early_steps": int(args.telemetry_early_steps),
                        "telemetry_early_stride": int(args.telemetry_early_stride),
                        "telemetry_output": str(args.telemetry_output)
                        if args.telemetry_output
                        else None,
                        "tracker_imitation_model": str(args.tracker_imitation_model)
                        if args.tracker_imitation_model
                        else None,
                        "tracker_guard_warmup_steps": int(args.tracker_guard_warmup_steps),
                        "tracker_guard_max_thrust_delta_n": float(args.tracker_guard_max_thrust_delta_n),
                        "tracker_guard_blend_alpha": float(args.tracker_guard_blend_alpha),
                        "tracker_guard_max_xy_target_error_m": float(args.tracker_guard_max_xy_target_error_m),
                        "tracker_guard_max_z_error_m": float(args.tracker_guard_max_z_error_m),
                        "tracker_guard_min_root_pairwise_xy_m": float(args.tracker_guard_min_root_pairwise_xy_m),
                        "tracker_guard_max_roll_pitch_rad": float(args.tracker_guard_max_roll_pitch_rad),
                        "tracker_guard_preserve_collective": bool(args.tracker_guard_preserve_collective),
                    }
                    if args.control_mode in {"hover_pd", "learned_tracker_guarded"}
                    else None,
                    "policy_trajectory_bridge": trajectory_bridge,
                    "online_policy_command_bridge": generated_policy_trajectory is not None,
                    "learned_high_level_policy_commands": generated_policy_trajectory is not None,
                    "online_policy_trajectory": generated_policy_trajectory,
                    "target_thrust_n": float(target_values[0]),
                    "target_thrusts_n": target_values,
                    "mean_applied_thrust_n": mean_applied,
                    "mean_applied_thrust_by_env_n": mean_applied_by_env,
                    "last_wrench_body_frame": last_wrench,
                    "sim_steps": int(args.steps),
                    "dt": float(args.dt),
                    "device": str(robot.device),
                    "initial_root_pos_w": _safe_tensor(initial_root),
                    "final_root_pos_w": _safe_tensor(final_root),
                    "delta_root_pos_w": _safe_tensor(delta),
                    "final_root_velocity_w": _safe_tensor(final_vel),
                    "root_position_changed_m": float(torch.linalg.norm(delta).detach().cpu()),
                    "vertical_delta_m": float(delta[0, 2].detach().cpu()) if delta.numel() >= 3 else 0.0,
                    "per_instance": per_instance,
                    "pairwise_separation": pairwise_separation,
                    "tracker_telemetry": telemetry_info,
                    "tracker_imitation_shadow": tracker_shadow_summary,
                    "tracker_guarded_control": tracker_guard_summary,
                    "learned_tracker_shadow_inference": tracker_shadow_summary is not None,
                    "learned_low_level_tracker_control": tracker_guard_summary is not None,
                    "learned_controller": tracker_guard_summary is not None,
                    "best_vertical_env": best_vertical,
                    "best_hover_like_env": best_hover_like,
                    "export_ok": export_ok,
                    "exported_usd": exported_usd,
                    "rotor_level_articulation_smoke": True,
                    "rotor_level_articulation_loaded": bool(initialized and robot.num_thrusters == 4),
                    "cleanup_status": cleanup_status,
                }
            )
        finally:
            if bool(args.cleanup_sim):
                try:
                    sim.stop()
                    cleanup_status["stop_ok"] = True
                except Exception as exc:
                    cleanup_status["stop_ok"] = False
                    cleanup_status["stop_error"] = repr(exc)
                try:
                    sim.clear_all_callbacks()
                    sim.clear_instance()
                    cleanup_status["clear_ok"] = True
                except Exception as exc:
                    cleanup_status["clear_ok"] = False
                    cleanup_status["clear_error"] = repr(exc)
    except Exception:
        report["ok"] = False
        report["status"] = "multirotor_thruster_smoke_failed"
        report["error"] = traceback.format_exc()
    write_json(output_dir / "cf2x_multirotor_smoke_report.json", report)
    print(json.dumps(report, indent=2))
    return report


def main() -> int:
    args = build_argparser().parse_args()
    report = run_smoke(args)
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        try:
            simulation_app.close(wait_for_replicator=False, skip_cleanup=True)
        except TypeError:
            simulation_app.close()
