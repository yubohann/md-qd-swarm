"""Build a versioned visual-safe E8g runner without mutating the frozen runner.

The frozen E8g source is historical evidence and its hash must remain stable.
This deterministic builder verifies that hash, applies a small fail-closed
presentation/safety patch, and records both source and generated hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
FROZEN_SHA256 = "c0c2bc5b5fa2eb9e7a44cc326c47a89ea44c288025f46a962b2958c251509dd5"
DEFAULT_OUTPUT = ROOT / "scripts" / "generated" / "run_s4_s5_e8g_live_cf2x_city_policy_visual_safe_v2.py"


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _replace_once(source: str, old: str, new: str, *, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"visual-safe transform {label!r} expected one match, found {count}")
    return source.replace(old, new, 1)


def build_source(source: str, *, commit_accepted_state_after_visual_guard: bool) -> str:
    source = _replace_once(
        source,
        'ROOT = Path(__file__).resolve().parents[1]\nSCRIPT_DIR = Path(__file__).resolve().parent\n',
        'ROOT = Path(__file__).resolve().parents[2]\nSCRIPT_DIR = ROOT / "scripts"\n',
        label="generated_runner_bootstrap_depth",
    )
    source = _replace_once(
        source,
        '    parser.add_argument("--min-separation-gate-m", type=float, default=0.30)\n',
        '''    parser.add_argument("--min-separation-gate-m", type=float, default=0.30)
    parser.add_argument(
        "--visual-agent-clearance-m",
        type=float,
        default=0.75,
        help="Minimum 3-D root separation permitted in a rendered state.",
    )
    parser.add_argument(
        "--visual-agent-guard-buffer-m",
        type=float,
        default=0.02,
        help="Method-neutral control buffer above the unchanged rendered-state gate.",
    )
    parser.add_argument(
        "--disable-visual-integrity-guard",
        action="store_true",
        help="Debug only; formal rows and videos require the pre-render guard.",
    )
''',
        label="parser_contract",
    )
    source = _replace_once(
        source,
        '    trajectory_guard_events: list[dict[str, Any]] = []\n',
        '''    trajectory_guard_events: list[dict[str, Any]] = []
    visual_inter_agent_guard_events: list[dict[str, Any]] = []
    visual_post_guard_violation_events: list[dict[str, Any]] = []
    rendered_min_separation_3d_values: list[float] = []
''',
        label="visual_evidence_buffers",
    )
    source = _replace_once(
        source,
        '''                sim.step(render=bool(sensor_suite.requires_render))
                robot.update(sim.cfg.dt)
                sensor_suite.update(sim.cfg.dt)
''',
        '''                # Never present the raw physics state. Guards restore rejected
                # states before the GUI or RTX sensors receive a frame.
                sim.step(render=False)
                robot.update(sim.cfg.dt)
''',
        label="defer_render_until_after_guards",
    )
    source = _replace_once(
        source,
        '''                    last_accepted_inner_root_state = robot.data.root_state_w.detach().clone()

                xy_error = torch.linalg.norm(robot.data.root_pos_w[:, :2] - current_target[:, :2], dim=1)
''',
        '''                visual_clearance_m = max(0.0, float(args.visual_agent_clearance_m))
                visual_guard_buffer_m = max(0.0, float(args.visual_agent_guard_buffer_m))
                visual_guard_effective_clearance_m = visual_clearance_m + visual_guard_buffer_m
                if not bool(args.disable_visual_integrity_guard) and visual_guard_effective_clearance_m > 0.0:
                    visual_rows = robot.data.root_state_w[:, :3].detach().cpu().tolist()
                    violating_pairs: list[tuple[int, int, float]] = []
                    restore_ids: set[int] = set()
                    for first_agent_id in range(len(visual_rows)):
                        for second_agent_id in range(first_agent_id + 1, len(visual_rows)):
                            distance_m = _distance3(visual_rows[first_agent_id], visual_rows[second_agent_id])
                            if distance_m + 1.0e-9 < visual_guard_effective_clearance_m:
                                violating_pairs.append((first_agent_id, second_agent_id, float(distance_m)))
                                restore_ids.update((first_agent_id, second_agent_id))
                    if restore_ids:
                        restored = sorted(restore_ids)
                        env_ids = torch.tensor(restored, dtype=torch.long, device=robot.device)
                        restore_pose = last_accepted_inner_root_state[env_ids, :7].clone()
                        restore_velocity = torch.zeros(
                            (len(restored), 6),
                            dtype=last_accepted_inner_root_state.dtype,
                            device=robot.device,
                        )
                        robot.write_root_pose_to_sim(restore_pose, env_ids=env_ids)
                        robot.write_root_velocity_to_sim(restore_velocity, env_ids=env_ids)
                        current_target[env_ids, :3] = restore_pose[:, :3]
                        robot.update(sim.cfg.dt)
                        visual_inter_agent_guard_events.append(
                            {
                                "policy_update_index": int(update_index),
                                "inner_step_index": int(inner_step),
                                "visual_agent_clearance_m": float(visual_clearance_m),
                                "visual_agent_guard_buffer_m": float(visual_guard_buffer_m),
                                "visual_guard_effective_clearance_m": float(visual_guard_effective_clearance_m),
                                "restored_agent_ids": restored,
                                "violating_pairs": [
                                    {
                                        "first_agent_id": int(first_id),
                                        "second_agent_id": int(second_id),
                                        "pre_guard_root_distance_3d_m": float(distance_m),
                                    }
                                    for first_id, second_id, distance_m in violating_pairs
                                ],
                            }
                        )

                accepted_state = robot.data.root_state_w.detach().clone()
                accepted_rows = accepted_state[:, :3].detach().cpu().tolist()
                post_guard_pairs: list[dict[str, Any]] = []
                post_guard_min_m: float | None = None
                for first_agent_id in range(len(accepted_rows)):
                    for second_agent_id in range(first_agent_id + 1, len(accepted_rows)):
                        distance_m = _distance3(accepted_rows[first_agent_id], accepted_rows[second_agent_id])
                        post_guard_min_m = float(distance_m) if post_guard_min_m is None else min(post_guard_min_m, float(distance_m))
                        if distance_m + 1.0e-9 < visual_clearance_m:
                            post_guard_pairs.append(
                                {
                                    "first_agent_id": int(first_agent_id),
                                    "second_agent_id": int(second_agent_id),
                                    "post_guard_root_distance_3d_m": float(distance_m),
                                }
                            )
                if post_guard_min_m is not None:
                    rendered_min_separation_3d_values.append(float(post_guard_min_m))
                if post_guard_pairs:
                    violation = {
                        "policy_update_index": int(update_index),
                        "inner_step_index": int(inner_step),
                        "visual_agent_clearance_m": float(visual_clearance_m),
                        "violating_pairs": post_guard_pairs,
                    }
                    visual_post_guard_violation_events.append(violation)
                    if not bool(args.disable_visual_integrity_guard):
                        raise RuntimeError(
                            "visual_integrity_guard_failed_before_render: "
                            + json.dumps(violation, sort_keys=True)
                        )
                last_accepted_inner_root_state = accepted_state
                if bool(sim.has_gui()) or bool(sensor_suite.requires_render):
                    sim.render()
                sensor_suite.update(sim.cfg.dt)

                xy_error = torch.linalg.norm(robot.data.root_pos_w[:, :2] - current_target[:, :2], dim=1)
''',
        label="pre_render_visual_guard",
    )
    if not commit_accepted_state_after_visual_guard:
        # Preserve the historical v2 shell exactly.  The v3 amendment instead
        # commits a restore point only after the effective-clearance check.
        source = _replace_once(
            source,
            "                visual_clearance_m = max(0.0, float(args.visual_agent_clearance_m))\n",
            "                    last_accepted_inner_root_state = robot.data.root_state_w.detach().clone()\n\n"
            "                visual_clearance_m = max(0.0, float(args.visual_agent_clearance_m))\n",
            label="v2_commit_before_visual_guard",
        )
    source = _replace_once(
        source,
        '''            "min_separation_ge_gate": bool(min_separation_3d_values)
            and min(min_separation_3d_values) >= float(args.min_separation_gate_m),
''',
        '''            "min_separation_ge_gate": bool(min_separation_3d_values)
            and min(min_separation_3d_values) >= float(args.min_separation_gate_m),
            "visual_integrity_guard_enabled": not bool(args.disable_visual_integrity_guard),
            "rendered_min_separation_ge_visual_gate": bool(rendered_min_separation_3d_values)
            and min(rendered_min_separation_3d_values) + 1.0e-9 >= float(args.visual_agent_clearance_m),
            "visual_post_guard_violation_count_zero": len(visual_post_guard_violation_events) == 0,
''',
        label="visual_gate_checks",
    )
    source = _replace_once(
        source,
        '                "inter_agent_deconfliction_passes": int(args.inter_agent_deconfliction_passes),\n',
        '''                "inter_agent_deconfliction_passes": int(args.inter_agent_deconfliction_passes),
                "visual_agent_clearance_m": float(args.visual_agent_clearance_m),
                "visual_agent_guard_buffer_m": float(args.visual_agent_guard_buffer_m),
                "visual_guard_effective_clearance_m": float(args.visual_agent_clearance_m)
                + max(0.0, float(args.visual_agent_guard_buffer_m)),
                "visual_integrity_guard_enabled": not bool(args.disable_visual_integrity_guard),
                "visual_integrity_render_after_guard": True,
                "visual_integrity_claim_scope": "method-neutral presentation/safety shell; not QD/RL reward or novelty",
''',
        label="visual_contract_report",
    )
    source = _replace_once(
        source,
        '                "root_pairwise_min_3d_m": _range(min_separation_3d_values),\n',
        '''                "root_pairwise_min_3d_m": _range(min_separation_3d_values),
                "rendered_root_pairwise_min_3d_m": _range(rendered_min_separation_3d_values),
                "visual_inter_agent_guard_intervention_count": int(len(visual_inter_agent_guard_events)),
                "visual_inter_agent_guard_events_first": visual_inter_agent_guard_events[:16],
                "visual_post_guard_violation_count": int(len(visual_post_guard_violation_events)),
                "visual_post_guard_violation_events_first": visual_post_guard_violation_events[:8],
''',
        label="visual_evidence_report",
    )
    source = _replace_once(
        source,
        '''            "safety_failure": bool(
                trajectory_segment_collision_events
                or out_of_bounds_count > 0
''',
        '''            "safety_failure": bool(
                trajectory_segment_collision_events
                or visual_post_guard_violation_events
                or out_of_bounds_count > 0
''',
        label="quality_safety_rejection",
    )
    return source


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--metadata-output", default="")
    parser.add_argument(
        "--commit-accepted-state-after-visual-guard",
        action="store_true",
        help=(
            "Build the v3 execution-only amendment: a state becomes a future "
            "restore point only after the effective visual-clearance guard."
        ),
    )
    args = parser.parse_args()

    frozen_bytes = FROZEN.read_bytes()
    frozen_hash = _sha256_bytes(frozen_bytes)
    if frozen_hash != FROZEN_SHA256:
        raise RuntimeError(
            f"frozen E8g hash mismatch: expected {FROZEN_SHA256}, observed {frozen_hash}"
        )
    commit_after_guard = bool(args.commit_accepted_state_after_visual_guard)
    generated = build_source(
        frozen_bytes.decode("utf-8"),
        commit_accepted_state_after_visual_guard=commit_after_guard,
    )
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(generated, encoding="utf-8")
    generated_hash = _sha256_bytes(output.read_bytes())
    metadata = {
        "schema": (
            "md_qd_swarm_t32_visual_safe_runner_build_v3"
            if commit_after_guard
            else "md_qd_swarm_t32_visual_safe_runner_build_v2"
        ),
        "frozen_source": str(FROZEN),
        "frozen_source_sha256": frozen_hash,
        "frozen_source_unchanged": _sha256_bytes(FROZEN.read_bytes()) == FROZEN_SHA256,
        "generated_runner": str(output),
        "generated_runner_sha256": generated_hash,
        "visual_agent_clearance_default_m": 0.75,
        "visual_agent_guard_buffer_default_m": 0.02,
        "visual_guard_effective_clearance_default_m": 0.77,
        "visual_guard_state_commit_after_effective_clearance": commit_after_guard,
        "render_contract": "physics_step_then_guards_then_render",
        "method_neutral": True,
    }
    metadata_output = (
        Path(args.metadata_output).resolve()
        if args.metadata_output
        else output.with_suffix(".build.json")
    )
    metadata_output.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
