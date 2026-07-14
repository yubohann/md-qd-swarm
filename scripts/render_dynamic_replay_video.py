"""Render an MP4 from an exported MD-QD-Swarm dynamic replay trajectory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import imageio.v2 as imageio
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Circle

from envs.mission_spec import MissionSpec
from envs.public_adapters.simple_swarm_env import SimpleSwarmEnv
from mdqd.io import load_structured_config


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_argparser() -> argparse.ArgumentParser:
    root = project_root()
    default_replay_dir = root / "results" / "isaacsim_dynamic_replay" / "continuation_gpu_long_20260619_rescue_s43"
    default_output = root / "results" / "videos" / "rescue_search_3d_lite_dynamic_replay_s43.mp4"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mission", default=str(root / "configs" / "missions" / "rescue_search_3d.yaml"))
    parser.add_argument("--replay-dir", default=str(default_replay_dir))
    parser.add_argument("--output", default=str(default_output))
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--trail", type=int, default=64, help="Number of recent frames shown as each UAV trail.")
    parser.add_argument("--dpi", type=int, default=100)
    return parser


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _first_match(directory: Path, suffix: str) -> Path:
    matches = sorted(directory.glob(f"*{suffix}"))
    if not matches:
        raise FileNotFoundError(f"No replay file matching *{suffix} under {directory}")
    return matches[0]


def _load_replay(replay_dir: Path) -> tuple[dict, np.ndarray]:
    report_path = _first_match(replay_dir, "_dynamic_replay_report.json")
    trajectory_path = _first_match(replay_dir, "_dynamic_replay_trajectory.json")
    report = _read_json(report_path)
    payload = _read_json(trajectory_path)
    trajectory = np.asarray(payload["trajectory"], dtype=float)
    if trajectory.ndim != 3:
        raise ValueError(f"Expected trajectory with shape [frames, agents, xyz], got {trajectory.shape}")
    if trajectory.shape[2] == 2:
        z = np.full((*trajectory.shape[:2], 1), 2.0, dtype=float)
        trajectory = np.concatenate([trajectory, z], axis=2)
    return report, trajectory


def _recreate_env(mission_path: Path, report: dict) -> SimpleSwarmEnv:
    mission = MissionSpec.from_dict(load_structured_config(mission_path))
    env = SimpleSwarmEnv(
        mission,
        seed=int(report.get("seed", 543)),
        horizon=int(report.get("horizon", mission.time_limit)),
    )
    # The original dynamic replay script resets once after construction.
    env.reset()
    return env


def _target_found_mask(env: SimpleSwarmEnv, positions_xy: np.ndarray) -> np.ndarray:
    if len(env.targets) == 0:
        return np.zeros((positions_xy.shape[0], 0), dtype=bool)
    found = np.zeros(len(env.targets), dtype=bool)
    history = []
    for frame in positions_xy:
        dists = np.linalg.norm(frame[:, None, :] - env.targets[None, :, :], axis=2)
        found = np.logical_or(found, np.any(dists <= env.sensor_range, axis=0))
        history.append(found.copy())
    return np.asarray(history, dtype=bool)


def _make_writer(output_path: Path, fps: int):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return imageio.get_writer(
        str(output_path),
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=16,
    )


def render_video(mission_path: Path, replay_dir: Path, output_path: Path, fps: int, trail: int, dpi: int) -> dict:
    report, trajectory = _load_replay(replay_dir)
    env = _recreate_env(mission_path, report)
    positions_xy = trajectory[:, :, :2]
    found_history = _target_found_mask(env, positions_xy)
    frame_count, agent_count, _ = trajectory.shape

    colors = plt.get_cmap("tab10")(np.arange(max(agent_count, 10)))[:, :3]
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=dpi)
    fig.patch.set_facecolor("#101419")
    ax.set_facecolor("#151b22")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-1.0, env.map_x + 1.0)
    ax.set_ylim(-1.0, env.map_y + 1.0)
    ax.grid(True, color="#2a323c", linewidth=0.55)
    ax.tick_params(colors="#b8c2cc", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#b8c2cc")

    for obstacle in env.obstacles:
        ax.add_patch(
            Circle(
                tuple(obstacle),
                env.obstacle_radius,
                facecolor="#b94a48",
                edgecolor="#ffb0a8",
                linewidth=1.0,
                alpha=0.55,
                zorder=2,
            )
        )
    for i, target in enumerate(env.targets):
        ax.add_patch(
            Circle(
                tuple(target),
                0.42,
                facecolor="#38b56d",
                edgecolor="#c9ffd9",
                linewidth=1.0,
                alpha=0.95,
                zorder=3,
            )
        )
        ax.text(
            float(target[0]) + 0.55,
            float(target[1]) + 0.55,
            f"T{i}",
            color="#d4ffe2",
            fontsize=7,
            zorder=4,
        )

    sensor_patches = []
    trail_lines = []
    for i in range(agent_count):
        sensor = Circle(
            (0.0, 0.0),
            env.sensor_range,
            facecolor=(*colors[i], 0.045),
            edgecolor=(*colors[i], 0.22),
            linewidth=0.8,
            zorder=1,
        )
        ax.add_patch(sensor)
        sensor_patches.append(sensor)
        (line,) = ax.plot([], [], color=colors[i], linewidth=2.0, alpha=0.78, zorder=5)
        trail_lines.append(line)

    initial_frame = positions_xy[0]
    uav_scatter = ax.scatter(
        initial_frame[:, 0],
        initial_frame[:, 1],
        s=95,
        c=colors[:agent_count],
        edgecolors="white",
        linewidths=0.9,
        zorder=6,
    )
    uav_labels = [
        ax.text(
            float(initial_frame[i, 0]) + 0.42,
            float(initial_frame[i, 1]) + 0.42,
            f"U{i}",
            color="white",
            fontsize=8,
            weight="bold",
            zorder=7,
        )
        for i in range(agent_count)
    ]
    status = ax.text(
        0.015,
        0.985,
        "",
        transform=ax.transAxes,
        ha="left",
        va="top",
        color="#eef5ff",
        fontsize=11,
        zorder=8,
        bbox={"facecolor": "#101419", "edgecolor": "#46515c", "alpha": 0.88, "boxstyle": "round,pad=0.35"},
    )
    ax.set_title("MD-QD-Swarm rescue_search_3d_lite dynamic replay", color="#eef5ff", fontsize=14, pad=10)
    ax.set_xlabel("x / m", color="#b8c2cc")
    ax.set_ylabel("y / m", color="#b8c2cc")

    writer = _make_writer(output_path, fps)
    try:
        for frame_idx in range(frame_count):
            frame = positions_xy[frame_idx]
            for i in range(agent_count):
                sensor_patches[i].center = tuple(frame[i])
                start = max(0, frame_idx - trail)
                trail_xy = positions_xy[start : frame_idx + 1, i, :]
                trail_lines[i].set_data(trail_xy[:, 0], trail_xy[:, 1])
                uav_labels[i].set_position((float(frame[i, 0]) + 0.42, float(frame[i, 1]) + 0.42))

            uav_scatter.set_offsets(frame)
            if len(env.targets):
                found = int(found_history[frame_idx].sum())
                coverage = found / len(env.targets)
            else:
                found = 0
                coverage = 0.0
            sim_time = frame_idx * float(report.get("dt", 0.05))
            status.set_text(
                f"frame {frame_idx:03d}/{frame_count - 1:03d}    "
                f"t={sim_time:05.2f}s    "
                f"targets {found}/{len(env.targets)}    "
                f"coverage {coverage:.2f}"
            )

            if len(env.targets):
                for patch, is_found in zip(ax.patches[len(env.obstacles) : len(env.obstacles) + len(env.targets)], found_history[frame_idx]):
                    patch.set_facecolor("#36d17f" if is_found else "#38b56d")
                    patch.set_alpha(1.0 if is_found else 0.45)

            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            writer.append_data(rgba[:, :, :3].copy())
    finally:
        writer.close()
        plt.close(fig)

    return {
        "output": str(output_path),
        "frames": int(frame_count),
        "fps": int(fps),
        "duration_sec": float(frame_count / max(1, fps)),
        "agents": int(agent_count),
        "targets": int(len(env.targets)),
        "obstacles": int(len(env.obstacles)),
    }


def main() -> int:
    args = build_argparser().parse_args()
    mission_path = Path(args.mission)
    replay_dir = Path(args.replay_dir)
    output_path = Path(args.output)
    summary = render_video(
        mission_path=mission_path,
        replay_dir=replay_dir,
        output_path=output_path,
        fps=int(args.fps),
        trail=int(args.trail),
        dpi=int(args.dpi),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
