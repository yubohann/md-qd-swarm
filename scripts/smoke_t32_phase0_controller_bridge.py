"""CPU-only parity and binding smoke for the E8g Phase-0 controller bridge."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RUNNER = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
WRAPPER = ROOT / "scripts" / "run_t32_e8g_hover_control_micro.py"
PHASE0 = ROOT / "scripts" / "run_t32_rivermark_layout_live_flight_guard.py"
BRIDGE = ROOT / "scripts" / "t32_phase0_controller_bridge.py"
DEFAULT_OUTPUT = (
    ROOT
    / "paper_notes"
    / "t32_c3_r9_control_coverage_repair_20260713"
    / "phase0_controller_bridge_smoke_v1.json"
)

from scripts.run_t32_rivermark_layout_live_flight_guard import _pd_thrust  # noqa: E402
from scripts.t32_phase0_controller_bridge import (  # noqa: E402
    LEGACY_HOVER_PD,
    LOW_LEVEL_CONTROLLER_CHOICES,
    PHASE0_BASE_THRUST_PER_ROTOR_N,
    PHASE0_VELOCITY_LIMITED_POSITION_PD_V2,
    phase0_velocity_limited_position_pd_v2,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ValueError(f"refusing to overwrite controller smoke artifact: {path}")
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        temporary = Path(handle.name)
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


class _MathUtils:
    @staticmethod
    def euler_xyz_from_quat(quaternion: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        count = int(quaternion.shape[0])
        return (
            torch.tensor([0.03, -0.02, 0.01][:count], dtype=torch.float32),
            torch.tensor([-0.01, 0.04, -0.03][:count], dtype=torch.float32),
            torch.zeros(count, dtype=torch.float32),
        )


def _mock_robot() -> Any:
    allocation = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [-0.046, 0.046, 0.046, -0.046],
            [-0.046, -0.046, 0.046, 0.046],
            [0.006, -0.006, 0.006, -0.006],
        ],
        dtype=torch.float32,
    )
    data = SimpleNamespace(
        root_pos_w=torch.tensor([[0.0, 0.0, 2.2], [1.0, -1.0, 2.0], [-2.0, 1.5, 2.5]]),
        root_lin_vel_w=torch.tensor([[0.1, -0.1, -0.2], [0.0, 0.2, 0.1], [-0.2, 0.0, 0.0]]),
        root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3),
        root_ang_vel_b=torch.tensor([[0.01, -0.02, 0.03], [0.0, 0.01, -0.01], [-0.02, 0.0, 0.02]]),
    )
    return SimpleNamespace(
        data=data,
        num_instances=3,
        num_thrusters=4,
        allocation_matrix=allocation,
        device=torch.device("cpu"),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    robot = _mock_robot()
    target = torch.tensor([[2.0, 1.0, 3.0], [-1.0, 2.0, 2.4], [0.0, -2.0, 2.1]])
    base = torch.full((3,), PHASE0_BASE_THRUST_PER_ROTOR_N, dtype=torch.float32)
    direct = _pd_thrust(
        robot,
        target,
        base,
        torch,
        _MathUtils,
        horizontal_max_speed_m_s=4.50,
        horizontal_position_to_velocity_gain=0.35,
        horizontal_velocity_gain=1.80,
        max_tilt_rad=0.23,
    )
    bridged = phase0_velocity_limited_position_pd_v2(robot, target, torch, _MathUtils)

    runner_source = RUNNER.read_text(encoding="utf-8")
    wrapper_source = WRAPPER.read_text(encoding="utf-8")
    checks = {
        "exact_phase0_output_parity": bool(torch.equal(direct, bridged)),
        "output_shape_is_agent_by_four_rotors": list(bridged.shape) == [3, 4],
        "output_finite": bool(torch.isfinite(bridged).all().item()),
        "output_within_thruster_bounds": bool(((bridged >= 0.0) & (bridged <= 0.18)).all().item()),
        "legacy_is_first_and_default_choice": LOW_LEVEL_CONTROLLER_CHOICES[0] == LEGACY_HOVER_PD,
        "phase0_choice_is_explicit": PHASE0_VELOCITY_LIMITED_POSITION_PD_V2 in LOW_LEVEL_CONTROLLER_CHOICES,
        "unknown_controller_not_allowed": "unknown" not in LOW_LEVEL_CONTROLLER_CHOICES,
        "runner_default_remains_legacy": "default=LEGACY_HOVER_PD" in runner_source,
        "runner_calls_shared_bridge": "phase0_velocity_limited_position_pd_v2(" in runner_source,
        "runner_records_requested_and_applied": all(
            token in runner_source
            for token in (
                '"low_level_controller_requested"',
                '"low_level_controller_applied"',
                '"low_level_controller_request_applied_match"',
            )
        ),
        "wrapper_binds_controller_argument": '"--low-level-controller", str(args.low_level_controller)' in wrapper_source,
        "wrapper_checks_applied_controller": '"low_level_controller_applied_matches"' in wrapper_source,
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"controller bridge smoke failed: {failed}")

    payload = {
        "schema": "md_qd_swarm_t32_phase0_controller_bridge_smoke_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass",
        "cpu_only": True,
        "isaac_started": False,
        "checks": checks,
        "controller_choices": list(LOW_LEVEL_CONTROLLER_CHOICES),
        "output_shape": list(bridged.shape),
        "output_min_n": float(bridged.min().item()),
        "output_max_n": float(bridged.max().item()),
        "source_hashes": {
            "phase0": _sha(PHASE0),
            "bridge": _sha(BRIDGE),
            "runner": _sha(RUNNER),
            "wrapper": _sha(WRAPPER),
            "smoke": _sha(Path(__file__).resolve()),
        },
        "claim_boundary": "Controller math/binding evidence only; no Isaac physics, C3, RL, QD, or scientific result.",
    }
    _write_new(args.output.resolve(), payload)
    print(json.dumps({"gate_status": "pass", "output": str(args.output.resolve())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
