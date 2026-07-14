"""Run an isolated eight-aircraft hover-control micro before C3 discovery."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.t32_phase0_controller_bridge import (  # noqa: E402
    LEGACY_HOVER_PD,
    LOW_LEVEL_CONTROLLER_CHOICES,
)


RUNNER = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
CONTROLLER_BRIDGE = ROOT / "scripts" / "t32_phase0_controller_bridge.py"
SCHEMA = "md_qd_swarm_t32_e8g_hover_control_micro_v1"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ValueError(f"refusing to overwrite existing hover-control artifact: {path}")
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        temporary = Path(handle.name)
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _command(args: argparse.Namespace, output: Path) -> list[str]:
    command = [
        str(args.isaac_python),
        str(Path(args.runner).resolve()),
        "--live-method", str(getattr(args, "live_method", "hover_no_search")),
        "--public-manifest", str(Path(args.public_manifest).resolve()),
        "--hidden-manifest", str(Path(args.hidden_manifest).resolve()),
        "--e8g-gate", str(Path(args.e8g_gate).resolve()),
        "--output-dir", str(output),
        "--smoke-seed", str(int(args.seed)),
        "--policy-updates", str(int(args.policy_updates)),
        "--steps-per-update", str(int(args.steps_per_update)),
        "--settle-steps", str(int(args.settle_steps)),
        "--telemetry-stride-updates", "1",
        "--low-level-controller", str(args.low_level_controller),
    ]
    if bool(args.reset_public_start_pose_after_sim_reset):
        command.append("--reset-public-start-pose-after-sim-reset")
    if bool(args.disable_static_presentation_drone_collisions):
        command.append("--disable-static-presentation-drone-collisions")
    return command


def _evaluate_gate(
    gate: dict[str, Any],
    returncode: int,
    expected_updates: int,
    reset_requested: bool,
    expected_controller: str,
    presentation_collision_isolation_requested: bool,
) -> dict[str, bool]:
    checks = dict(gate.get("gate_checks") or {})
    final_root = list(gate.get("final_root_pos_w") or [])
    final_z = [float(row[2]) for row in final_root if isinstance(row, list) and len(row) >= 3]
    presentation = dict(gate.get("presentation_drone_collision_isolation") or {})
    return {
        "runner_returncode_zero": int(returncode) == 0,
        "runner_has_no_error": not str(gate.get("error") or "").strip() and not str(gate.get("traceback") or "").strip(),
        "eight_agents": bool(checks.get("agent_count_is_8")),
        "full_micro_loop_completed": int(gate.get("policy_update_count", -1)) == int(expected_updates),
        "safety_volume_clean": bool(checks.get("out_of_bounds_count_zero")),
        "contact_gate_clean": bool(checks.get("contact_hard_fail_false")),
        "trajectory_guard_enabled": bool(checks.get("trajectory_guard_enabled")),
        "trajectory_segments_clean": bool(checks.get("trajectory_segment_collision_count_zero")),
        "all_final_roots_recorded": len(final_z) == 8,
        "all_final_roots_above_volume_floor": bool(final_z) and min(final_z) >= 0.5,
        "candidate_actions_not_executed": int(gate.get("candidate_action_decision_report_count", 0) or 0) == 0,
        "reset_lifecycle_flag_matches_request": bool(
            gate.get("public_start_pose_reset_after_sim_reset_applied", False)
        ) == bool(reset_requested),
        "low_level_controller_requested_matches": str(
            gate.get("low_level_controller_requested") or ""
        ) == str(expected_controller),
        "low_level_controller_applied_matches": str(
            gate.get("low_level_controller_applied") or ""
        ) == str(expected_controller),
        "low_level_controller_request_applied_match": bool(
            gate.get("low_level_controller_request_applied_match", False)
        ),
        "presentation_collision_isolation_matches_request": bool(
            presentation.get("requested", False)
        ) == bool(presentation_collision_isolation_requested)
        and bool(presentation.get("applied", False))
        == bool(presentation_collision_isolation_requested),
        "presentation_collision_isolation_is_exact": bool(
            not presentation_collision_isolation_requested
            or (
                int(presentation.get("presentation_drone_count", 0)) == 8
                and int(presentation.get("collision_path_count", 0)) == 8
                and not presentation.get("layout_collision_proxy_paths_modified")
                and presentation.get("source_usd_modified") is False
            )
        ),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output_dir).resolve()
    artifact_path = output / "hover_control_micro_result.json"
    command = _command(args, output)
    controller_index = command.index("--low-level-controller") if "--low-level-controller" in command else -1
    if controller_index < 0 or command[controller_index + 1] != str(args.low_level_controller):
        raise RuntimeError("hover-control command lost the requested low-level controller")
    if bool(args.reset_public_start_pose_after_sim_reset) and "--reset-public-start-pose-after-sim-reset" not in command:
        raise RuntimeError("hover-control command lost the requested reset lifecycle flag")
    if bool(args.disable_static_presentation_drone_collisions) and "--disable-static-presentation-drone-collisions" not in command:
        raise RuntimeError("hover-control command lost the requested presentation collision isolation flag")
    plan = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "command_only" if bool(args.command_only) else "execute",
        "isaac_started": False,
        "command": command,
        "inputs": {
            "public_manifest": {"path": str(Path(args.public_manifest).resolve()), "sha256": _sha(Path(args.public_manifest).resolve())},
            "hidden_manifest": {"path": str(Path(args.hidden_manifest).resolve()), "sha256": _sha(Path(args.hidden_manifest).resolve())},
            "e8g_gate": {"path": str(Path(args.e8g_gate).resolve()), "sha256": _sha(Path(args.e8g_gate).resolve())},
        },
        "source_hashes": {
            "runner": _sha(Path(args.runner).resolve()),
            "wrapper": _sha(Path(__file__).resolve()),
            "controller_bridge": _sha(CONTROLLER_BRIDGE),
        },
        "seed": int(args.seed),
        "policy_updates": int(args.policy_updates),
        "steps_per_update": int(args.steps_per_update),
        "settle_steps": int(args.settle_steps),
        "reset_public_start_pose_after_sim_reset": bool(args.reset_public_start_pose_after_sim_reset),
        "disable_static_presentation_drone_collisions": bool(
            args.disable_static_presentation_drone_collisions
        ),
        "low_level_controller": str(args.low_level_controller),
        "claim_boundary": "Control/physics diagnostic only; no CandidateSet, return label, RL, QD, or scientific result.",
    }
    if bool(args.command_only):
        _write_new(output / "hover_control_micro_command.json", plan)
        return {**plan, "gate_status": "pass_hover_control_micro_command_only"}
    output.mkdir(parents=True, exist_ok=False)
    completed = subprocess.run(command, cwd=ROOT)
    gate_path = output / "gate_decision.json"
    gate = json.loads(gate_path.read_text(encoding="utf-8-sig")) if gate_path.is_file() else {}
    checks = _evaluate_gate(
        gate,
        int(completed.returncode),
        int(args.policy_updates),
        bool(args.reset_public_start_pose_after_sim_reset),
        str(args.low_level_controller),
        bool(args.disable_static_presentation_drone_collisions),
    )
    passed = all(checks.values())
    result = {
        **plan,
        "isaac_started": True,
        "execution_returncode": int(completed.returncode),
        "e8g_gate": {"path": str(gate_path), "sha256": _sha(gate_path) if gate_path.is_file() else ""},
        "runner_gate_status": str(gate.get("gate_status") or ""),
        "checks": checks,
        "final_root_pos_w": list(gate.get("final_root_pos_w") or []),
        "contact_force_max_n": gate.get("contact_force_max_n"),
        "out_of_bounds_count": gate.get("out_of_bounds_count"),
        "gate_status": "pass_hover_control_micro" if passed else "fail_hover_control_micro",
    }
    _write_new(artifact_path, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-manifest", required=True)
    parser.add_argument("--hidden-manifest", required=True)
    parser.add_argument("--e8g-gate", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--policy-updates", type=int, default=20)
    parser.add_argument("--steps-per-update", type=int, default=80)
    parser.add_argument("--settle-steps", type=int, default=80)
    parser.add_argument("--reset-public-start-pose-after-sim-reset", action="store_true")
    parser.add_argument("--disable-static-presentation-drone-collisions", action="store_true")
    parser.add_argument(
        "--low-level-controller",
        choices=LOW_LEVEL_CONTROLLER_CHOICES,
        default=LEGACY_HOVER_PD,
    )
    parser.add_argument("--isaac-python", default=sys.executable)
    parser.add_argument("--runner", default=RUNNER, type=Path)
    parser.add_argument("--command-only", action="store_true")
    args = parser.parse_args()
    result = run(args)
    print(json.dumps({"gate_status": result["gate_status"], "output": str(Path(args.output_dir).resolve())}, indent=2))
    return 0 if str(result["gate_status"]).startswith("pass_") else 1


if __name__ == "__main__":
    raise SystemExit(main())
