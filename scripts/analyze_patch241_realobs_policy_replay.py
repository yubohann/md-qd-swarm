"""Patch241: replay policy actions from real cf2x telemetry observations.

Patch240 proved that Patch239 dry-run traces can be consumed by the IsaacLab
cf2x bridge.  Patch241 checks the next blocker: whether the frozen non-B1
gene executor can be called on observations reconstructed from real cf2x
telemetry.  This is an offline observation replay audit, not closed-loop
IsaacLab policy control and not formal 3D archive validation.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import torch

from mdqd.io import read_json, write_json
from scripts.run_patch235_mpe_gene_executor_axis_gate import _augment, _role_value, _subtarget_for_agent
from scripts.run_patch239_isaaclab_executor_dryrun import _action_to_velocity, _obs_stub


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BRIDGE_PAYLOADS = (
    ROOT
    / "paper_notes"
    / "patch240_isaaclab_cf2x_bridge_spf70_4scenes_2026-06-23"
    / "bridge_payloads.jsonl"
)
DEFAULT_DRYRUN_PAYLOADS = (
    ROOT / "paper_notes" / "patch239_isaaclab_executor_dryrun_2026-06-23" / "dryrun_payloads.jsonl"
)
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "patch241_realobs_policy_replay_2026-06-23"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge-payloads", default=str(DEFAULT_BRIDGE_PAYLOADS))
    parser.add_argument("--dryrun-payloads", default=str(DEFAULT_DRYRUN_PAYLOADS))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--max-payloads", type=int, default=4)
    parser.add_argument("--action-delta-pass-threshold", type=float, default=0.22)
    parser.add_argument("--velocity-delta-pass-threshold", type=float, default=0.25)
    return parser


def _rel(path: Path | str) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _point(value: Any, default: tuple[float, float, float] = (0.0, 0.0, 1.0)) -> np.ndarray:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        z = value[2] if len(value) > 2 else default[2]
        return np.asarray([float(value[0]), float(value[1]), float(z)], dtype=np.float32)
    return np.asarray(default, dtype=np.float32)


def _points(values: Any) -> list[np.ndarray]:
    if not isinstance(values, list):
        return []
    return [_point(item) for item in values]


def _load_scene_from_manifest(manifest_path: str | Path) -> dict[str, Any]:
    manifest = read_json(Path(str(manifest_path)))
    mission = manifest.get("mission_semantics") if isinstance(manifest.get("mission_semantics"), dict) else {}
    return {
        "waypoints": _points(mission.get("waypoints")),
        "targets": _points(mission.get("targets")),
    }


def _dryrun_index(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = (str(row.get("source_trace_payload")), str(row.get("scene_key")))
        indexed.setdefault(key, row)
    return indexed


def _load_weights(source_run: str) -> torch.Tensor:
    checkpoint_path = ROOT / str(source_run) / "checkpoint.json"
    checkpoint = read_json(checkpoint_path)
    return torch.as_tensor(checkpoint["weights"], dtype=torch.float32)


def _gene_values(payload: dict[str, Any]) -> np.ndarray:
    gene = payload.get("gene") if isinstance(payload.get("gene"), dict) else {}
    values = gene.get("values")
    if not isinstance(values, list) or len(values) != 4:
        raise ValueError(f"Payload {payload.get('source_trace_payload')} lacks 4D gene values.")
    return np.asarray([float(x) for x in values], dtype=np.float32)


def _trajectory_json(row: dict[str, Any]) -> dict[str, Any]:
    trajectory = row.get("trajectory") or {}
    path = Path(str(trajectory.get("path") or trajectory.get("relative_path")))
    if not path.is_absolute():
        path = ROOT / path
    return read_json(path)


def _report_json(row: dict[str, Any]) -> dict[str, Any]:
    path = Path(str(row.get("report")))
    if not path.is_absolute():
        path = ROOT / path
    return read_json(path)


def _telemetry_records(report: dict[str, Any]) -> list[dict[str, Any]]:
    info = report.get("tracker_telemetry") or {}
    path = Path(str(info.get("path")))
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        return []
    return list(read_json(path).get("records") or [])


def _frame_index(record: dict[str, Any], report: dict[str, Any], horizon: int) -> tuple[int, float]:
    controller = report.get("controller") or {}
    start = int(controller.get("waypoint_start_step") or 0)
    steps_per_frame = max(1, int(controller.get("trajectory_steps_per_frame") or 1))
    sim_step = int(record.get("step") or 0)
    source_pos = max(0.0, float(sim_step - start) / float(steps_per_frame))
    frame = min(max(0, int(round(source_pos))), max(0, horizon - 1))
    step_fraction = frame / max(1, horizon - 1)
    return frame, step_fraction


def _scene_positions_from_real(
    *,
    root_pos_w: list[list[float]],
    report: dict[str, Any],
    dryrun_payload: dict[str, Any],
) -> np.ndarray:
    initial_real = np.asarray(report.get("initial_root_pos_w") or [], dtype=np.float32)
    real = np.asarray(root_pos_w, dtype=np.float32)
    dryrun_trace = list(dryrun_payload.get("trace") or [])
    if real.ndim != 2 or real.shape[1] < 3:
        raise ValueError("Telemetry record has invalid root_pos_w shape.")
    if initial_real.shape != real.shape:
        initial_real = np.zeros_like(real)
    initial_scene = np.asarray(dryrun_trace[0]["positions_xyz"], dtype=np.float32)
    if initial_scene.shape != real.shape:
        initial_scene = np.resize(initial_scene, real.shape).astype(np.float32)
    return initial_scene + (real - initial_real)


def _policy_actions(
    *,
    positions_scene: np.ndarray,
    dryrun_payload: dict[str, Any],
    scene: dict[str, Any],
    gene: np.ndarray,
    weights: torch.Tensor,
    frame: int,
    step_fraction: float,
) -> tuple[list[list[float]], list[list[float]]]:
    agent_count = int(positions_scene.shape[0])
    waypoints = scene["waypoints"] or [positions_scene[0]]
    targets = scene["targets"] or [waypoints[-1]]
    waypoint = waypoints[min(len(waypoints) - 1, int(step_fraction * (len(waypoints) - 1)))]
    target = targets[frame % len(targets)]
    actions: list[list[float]] = []
    velocities: list[list[float]] = []
    for agent_index in range(agent_count):
        role = _role_value(agent_index, agent_count)
        obs = _obs_stub(
            position=positions_scene[agent_index],
            all_positions=positions_scene,
            waypoint=waypoint,
            target=target,
            step_fraction=step_fraction,
            role=role,
            gene=gene,
        )
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1)
        gene_tensor = torch.as_tensor(gene, dtype=torch.float32)
        subtarget = torch.as_tensor(_subtarget_for_agent(gene, agent_index, agent_count), dtype=torch.float32)
        action = torch.sigmoid(_augment(obs_tensor, gene_tensor, subtarget, role) @ weights).detach().numpy().reshape(-1)
        velocity = _action_to_velocity(action, gene)
        actions.append([float(x) for x in action.tolist()])
        velocities.append([float(x) for x in velocity.tolist()])
    return actions, velocities


def _l2(a: Any, b: Any) -> float:
    arr_a = np.asarray(a, dtype=np.float32)
    arr_b = np.asarray(b, dtype=np.float32)
    if arr_a.shape != arr_b.shape:
        return float("nan")
    return float(np.linalg.norm(arr_a - arr_b))


def _analyze_row(row: dict[str, Any], dryrun_payload: dict[str, Any]) -> dict[str, Any]:
    report = _report_json(row)
    telemetry = _telemetry_records(report)
    trajectory_payload = _trajectory_json(row)
    scene = _load_scene_from_manifest(dryrun_payload["manifest_path"])
    gene = _gene_values(dryrun_payload)
    weights = _load_weights(str(dryrun_payload["source_run"]))
    dryrun_trace = list(dryrun_payload.get("trace") or [])
    horizon = max(1, len(dryrun_trace))

    replay_records: list[dict[str, Any]] = []
    action_l2_values: list[float] = []
    velocity_l2_values: list[float] = []
    finite_count = 0
    for record in telemetry:
        if not isinstance(record.get("root_pos_w"), list):
            continue
        frame, step_fraction = _frame_index(record, report, horizon)
        positions_scene = _scene_positions_from_real(
            root_pos_w=record["root_pos_w"],
            report=report,
            dryrun_payload=dryrun_payload,
        )
        actions, velocities = _policy_actions(
            positions_scene=positions_scene,
            dryrun_payload=dryrun_payload,
            scene=scene,
            gene=gene,
            weights=weights,
            frame=frame,
            step_fraction=step_fraction,
        )
        dry = dryrun_trace[frame]
        action_l2 = _l2(actions, dry.get("actions_5d"))
        velocity_l2 = _l2(velocities, dry.get("high_level_velocity_mps"))
        finite = math.isfinite(action_l2) and math.isfinite(velocity_l2)
        finite_count += int(finite)
        if finite:
            action_l2_values.append(action_l2)
            velocity_l2_values.append(velocity_l2)
        replay_records.append(
            {
                "scene_key": row.get("scene_key"),
                "source_trace_payload": row.get("source_trace_payload"),
                "sim_step": int(record.get("step") or 0),
                "matched_dryrun_frame": frame,
                "real_observation_adapter": "cf2x_root_state_to_patch239_scene_frame_v1",
                "positions_scene_xyz": positions_scene.astype(float).tolist(),
                "actions_5d_from_real_observation": actions,
                "velocities_mps_from_real_observation": velocities,
                "dryrun_action_l2": action_l2,
                "dryrun_velocity_l2": velocity_l2,
                "finite": finite,
            }
        )
    return {
        "source_trace_payload": row.get("source_trace_payload"),
        "scene_key": row.get("scene_key"),
        "report": row.get("report"),
        "trajectory": row.get("trajectory"),
        "trajectory_schema": trajectory_payload.get("schema"),
        "telemetry_sample_count": len(telemetry),
        "real_observation_action_count": len(replay_records),
        "finite_action_count": finite_count,
        "mean_action_l2_vs_dryrun": mean(action_l2_values) if action_l2_values else None,
        "max_action_l2_vs_dryrun": max(action_l2_values) if action_l2_values else None,
        "mean_velocity_l2_vs_dryrun": mean(velocity_l2_values) if velocity_l2_values else None,
        "max_velocity_l2_vs_dryrun": max(velocity_l2_values) if velocity_l2_values else None,
        "real_isaaclab_observation_replay": bool(replay_records),
        "policy_input_contains_descriptor_target": False,
        "closed_loop_policy_control": False,
        "formal_3d_validation_ready": False,
        "records": replay_records,
    }


def _gate(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    payload_count = len(rows)
    replay_count = sum(1 for row in rows if row.get("real_isaaclab_observation_replay"))
    finite_count = sum(1 for row in rows if int(row.get("finite_action_count") or 0) > 0)
    mean_action = [
        float(row["mean_action_l2_vs_dryrun"])
        for row in rows
        if row.get("mean_action_l2_vs_dryrun") is not None
    ]
    mean_velocity = [
        float(row["mean_velocity_l2_vs_dryrun"])
        for row in rows
        if row.get("mean_velocity_l2_vs_dryrun") is not None
    ]
    action_gate = bool(mean_action) and max(mean_action) <= float(args.action_delta_pass_threshold)
    velocity_gate = bool(mean_velocity) and max(mean_velocity) <= float(args.velocity_delta_pass_threshold)
    replay_gate = payload_count > 0 and replay_count == payload_count and finite_count == payload_count
    return {
        "realobs_replay_contract_pass": bool(replay_gate and action_gate and velocity_gate),
        "formal_3d_validation_pass": False,
        "payload_count": payload_count,
        "real_isaaclab_observation_replay_payload_count": replay_count,
        "finite_action_payload_count": finite_count,
        "max_mean_action_l2_vs_dryrun": max(mean_action) if mean_action else None,
        "max_mean_velocity_l2_vs_dryrun": max(mean_velocity) if mean_velocity else None,
        "action_delta_pass_threshold": float(args.action_delta_pass_threshold),
        "velocity_delta_pass_threshold": float(args.velocity_delta_pass_threshold),
        "claim_boundary": "offline replay of policy on real cf2x telemetry observations; not live closed-loop IsaacLab policy control",
    }


def _write_markdown(output_dir: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    gate = summary["gate"]
    lines = [
        "# Patch241 Real-Observation Policy Replay",
        "",
        "Patch241 replays the frozen non-B1 gene executor on observations reconstructed from real cf2x telemetry.",
        "It is an observation-contract audit, not closed-loop policy control and not formal 3D archive validation.",
        "",
        "## Gate",
        "",
        f"- Real-observation replay contract pass: `{gate.get('realobs_replay_contract_pass')}`.",
        f"- Formal 3D validation pass: `{gate.get('formal_3d_validation_pass')}`.",
        f"- Replay payloads: `{gate.get('real_isaaclab_observation_replay_payload_count')}/{gate.get('payload_count')}`.",
        f"- Max mean action L2 vs dry-run: `{gate.get('max_mean_action_l2_vs_dryrun')}`.",
        f"- Max mean velocity L2 vs dry-run: `{gate.get('max_mean_velocity_l2_vs_dryrun')}`.",
        "",
        "## Rows",
        "",
        "| Scene | Samples | Finite | Mean action L2 | Mean velocity L2 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {scene} | {samples} | {finite} | {a} | {v} |".format(
                scene=row.get("scene_key"),
                samples=int(row.get("real_observation_action_count") or 0),
                finite=int(row.get("finite_action_count") or 0),
                a=(
                    f"{float(row['mean_action_l2_vs_dryrun']):.6f}"
                    if row.get("mean_action_l2_vs_dryrun") is not None
                    else "-"
                ),
                v=(
                    f"{float(row['mean_velocity_l2_vs_dryrun']):.6f}"
                    if row.get("mean_velocity_l2_vs_dryrun") is not None
                    else "-"
                ),
            )
        )
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "- Descriptor targets are not actor inputs.",
            "- The policy is called on real telemetry observations, but only offline after Patch240 physics replay.",
            "- The next required step is live closed-loop high-level policy control inside IsaacLab/cf2x, followed by descriptor/archive update.",
        ]
    )
    (output_dir / "patch241_realobs_policy_replay.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    bridge_rows = _iter_jsonl(Path(args.bridge_payloads))[: max(1, int(args.max_payloads))]
    dryrun_rows = _dryrun_index(_iter_jsonl(Path(args.dryrun_payloads)))
    rows: list[dict[str, Any]] = []
    record_rows: list[dict[str, Any]] = []
    for bridge_row in bridge_rows:
        key = (str(bridge_row.get("source_trace_payload")), str(bridge_row.get("scene_key")))
        if key not in dryrun_rows:
            raise KeyError(f"Missing dry-run payload for {key}.")
        row = _analyze_row(bridge_row, dryrun_rows[key])
        record_rows.extend(row.pop("records"))
        rows.append(row)

    summary = {
        "schema": "md_qd_swarm_patch241_realobs_policy_replay_summary_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "bridge_payloads": _rel(args.bridge_payloads),
        "dryrun_payloads": _rel(args.dryrun_payloads),
        "gate": _gate(rows, args),
        "claim_scope": "offline policy replay on real cf2x telemetry observations only",
    }
    write_json(output_dir / "patch241_realobs_policy_replay_summary.json", summary)
    _write_jsonl(output_dir / "realobs_policy_replay_rows.jsonl", rows)
    _write_jsonl(output_dir / "realobs_policy_replay_records.jsonl", record_rows)
    _write_markdown(output_dir, summary, rows)
    print(json.dumps(summary["gate"], indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
