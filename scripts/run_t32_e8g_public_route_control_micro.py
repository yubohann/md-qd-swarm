"""Run a bounded public-route control micro without CandidateSet or forced actions."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_t32_e8g_hover_control_micro import (  # noqa: E402
    CONTROLLER_BRIDGE,
    RUNNER,
    _command,
    _sha,
    _write_new,
)
from scripts.t32_phase0_controller_bridge import (  # noqa: E402
    LOW_LEVEL_CONTROLLER_CHOICES,
    PHASE0_VELOCITY_LIMITED_POSITION_PD_V2,
)


SCHEMA = "md_qd_swarm_t32_e8g_public_route_control_micro_v1"


def _route_command(args: argparse.Namespace, output: Path) -> list[str]:
    command = _command(args, output)
    command.extend(
        [
            "--enable-public-cell-route-planner",
            "--enable-distance-aware-public-route-timeout",
            "--matrix-row-mode",
        ]
    )
    return command


def _evaluate(gate: dict[str, Any], returncode: int, args: argparse.Namespace) -> dict[str, bool]:
    gate_checks = dict(gate.get("gate_checks") or {})
    presentation = dict(gate.get("presentation_drone_collision_isolation") or {})
    movement = dict(gate.get("root_movement_m") or {})
    route_sequences = dict((gate.get("trajectory_diversity_report") or {}).get("route_sequences_by_agent") or {})
    nonempty_routes = [sequence for sequence in route_sequences.values() if list(sequence or [])]
    return {
        "runner_returncode_zero": int(returncode) == 0,
        "runner_has_no_error": not str(gate.get("error") or "").strip()
        and not str(gate.get("traceback") or "").strip(),
        "eight_agents": int(gate.get("spawned_cf2x_count", 0)) == 8,
        "full_micro_loop_completed": int(gate.get("policy_update_count", -1)) == int(args.policy_updates),
        "controller_requested_matches": str(gate.get("low_level_controller_requested") or "")
        == str(args.low_level_controller),
        "controller_applied_matches": str(gate.get("low_level_controller_applied") or "")
        == str(args.low_level_controller),
        "presentation_collision_isolation_exact": bool(presentation.get("applied"))
        and int(presentation.get("presentation_drone_count", 0)) == 8
        and int(presentation.get("collision_path_count", 0)) == 8
        and not presentation.get("layout_collision_proxy_paths_modified")
        and presentation.get("source_usd_modified") is False,
        "public_route_planner_enabled": bool(gate.get("public_cell_route_planner_enabled")),
        "route_planning_event_recorded": int(gate.get("route_planning_event_count", 0)) > 0,
        "all_agents_have_public_route_sequence": len(nonempty_routes) == 8,
        "root_movement_nontrivial": float(movement.get("max", 0.0) or 0.0) >= 0.20,
        "out_of_bounds_zero": int(gate.get("out_of_bounds_count", -1)) == 0,
        "contact_gate_clean": float(gate.get("contact_force_max_n", 999.0) or 0.0)
        <= float(args.contact_force_hard_fail_n),
        "trajectory_segments_clean": bool(gate_checks.get("trajectory_segment_collision_count_zero")),
        "candidate_actions_not_executed": int(gate.get("candidate_action_decision_report_count", 0) or 0) == 0,
        "hidden_policy_leak_false": not bool(gate.get("policy_receives_hidden_target_coordinates")),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output_dir).resolve()
    command = _route_command(args, output)
    required = {
        "--low-level-controller": str(args.low_level_controller),
        "--live-method": str(args.live_method),
    }
    for flag, expected in required.items():
        if flag not in command or command[command.index(flag) + 1] != expected:
            raise RuntimeError(f"public-route command binding failed for {flag}")
    for flag in (
        "--disable-static-presentation-drone-collisions",
        "--enable-public-cell-route-planner",
        "--enable-distance-aware-public-route-timeout",
    ):
        if flag not in command:
            raise RuntimeError(f"public-route command lost required flag: {flag}")

    plan = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "command_only" if args.command_only else "execute",
        "isaac_started": False,
        "command": command,
        "seed": int(args.seed),
        "live_method": str(args.live_method),
        "policy_updates": int(args.policy_updates),
        "steps_per_update": int(args.steps_per_update),
        "settle_steps": int(args.settle_steps),
        "forced_action_count": 0,
        "candidate_set_enabled": False,
        "inputs": {
            "public_manifest": {"path": str(Path(args.public_manifest).resolve()), "sha256": _sha(Path(args.public_manifest).resolve())},
            "hidden_manifest": {"path": str(Path(args.hidden_manifest).resolve()), "sha256": _sha(Path(args.hidden_manifest).resolve())},
            "e8g_gate": {"path": str(Path(args.e8g_gate).resolve()), "sha256": _sha(Path(args.e8g_gate).resolve())},
        },
        "source_hashes": {
            "runner": _sha(Path(args.runner).resolve()),
            "hover_command_builder": _sha(ROOT / "scripts" / "run_t32_e8g_hover_control_micro.py"),
            "controller_bridge": _sha(CONTROLLER_BRIDGE),
            "wrapper": _sha(Path(__file__).resolve()),
        },
        "claim_boundary": "Public-route control/physics diagnostic only; no CandidateSet, return label, baseline result, RL, QD, or scientific result.",
    }
    if args.command_only:
        _write_new(output / "public_route_control_micro_command.json", plan)
        return {**plan, "gate_status": "pass_public_route_control_micro_command_only"}

    output.mkdir(parents=True, exist_ok=False)
    completed = subprocess.run(command, cwd=ROOT)
    gate_path = output / "gate_decision.json"
    gate = json.loads(gate_path.read_text(encoding="utf-8-sig")) if gate_path.is_file() else {}
    checks = _evaluate(gate, int(completed.returncode), args)
    result = {
        **plan,
        "isaac_started": True,
        "execution_returncode": int(completed.returncode),
        "runner_gate_status": str(gate.get("gate_status") or ""),
        "runner_gate": {"path": str(gate_path), "sha256": _sha(gate_path) if gate_path.is_file() else ""},
        "checks": checks,
        "root_movement_m": gate.get("root_movement_m"),
        "contact_force_max_n": gate.get("contact_force_max_n"),
        "out_of_bounds_count": gate.get("out_of_bounds_count"),
        "route_planning_event_count": gate.get("route_planning_event_count"),
        "route_sequences_by_agent": (gate.get("trajectory_diversity_report") or {}).get("route_sequences_by_agent"),
        "gate_status": "pass_public_route_control_micro" if all(checks.values()) else "fail_public_route_control_micro",
    }
    _write_new(output / "public_route_control_micro_result.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-manifest", required=True)
    parser.add_argument("--hidden-manifest", required=True)
    parser.add_argument("--e8g-gate", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--live-method", choices=["nearest_frontier_baseline"], default="nearest_frontier_baseline")
    parser.add_argument("--policy-updates", type=int, default=20)
    parser.add_argument("--steps-per-update", type=int, default=80)
    parser.add_argument("--settle-steps", type=int, default=80)
    parser.add_argument("--low-level-controller", choices=LOW_LEVEL_CONTROLLER_CHOICES, default=PHASE0_VELOCITY_LIMITED_POSITION_PD_V2)
    parser.add_argument("--contact-force-hard-fail-n", type=float, default=0.20)
    parser.add_argument("--reset-public-start-pose-after-sim-reset", action="store_true", default=True)
    parser.add_argument("--disable-static-presentation-drone-collisions", action="store_true", default=True)
    parser.add_argument("--isaac-python", default=sys.executable)
    parser.add_argument("--runner", default=RUNNER, type=Path)
    parser.add_argument("--command-only", action="store_true")
    args = parser.parse_args()
    result = run(args)
    print(json.dumps({"gate_status": result["gate_status"], "output": str(Path(args.output_dir).resolve())}, indent=2))
    return 0 if str(result["gate_status"]).startswith("pass_") else 1


if __name__ == "__main__":
    raise SystemExit(main())
