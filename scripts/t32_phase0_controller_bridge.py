"""Explicit bridge to the accepted Phase-0 deterministic position controller."""

from __future__ import annotations

from typing import Any

from scripts.run_t32_rivermark_layout_live_flight_guard import _pd_thrust


LEGACY_HOVER_PD = "legacy_hover_pd"
PHASE0_VELOCITY_LIMITED_POSITION_PD_V2 = "phase0_velocity_limited_position_pd_v2"
LOW_LEVEL_CONTROLLER_CHOICES = (
    LEGACY_HOVER_PD,
    PHASE0_VELOCITY_LIMITED_POSITION_PD_V2,
)

PHASE0_BASE_THRUST_PER_ROTOR_N = 0.06935
PHASE0_HORIZONTAL_MAX_SPEED_M_S = 4.50
PHASE0_HORIZONTAL_POSITION_TO_VELOCITY_GAIN = 0.35
PHASE0_HORIZONTAL_VELOCITY_GAIN = 1.80
PHASE0_MAX_TILT_RAD = 0.23


def phase0_velocity_limited_position_pd_v2(
    robot: Any,
    target: Any,
    torch_module: Any,
    math_utils: Any,
    *,
    base_thrust_per_rotor_n: float = PHASE0_BASE_THRUST_PER_ROTOR_N,
    horizontal_max_speed_m_s: float = PHASE0_HORIZONTAL_MAX_SPEED_M_S,
    horizontal_position_to_velocity_gain: float = PHASE0_HORIZONTAL_POSITION_TO_VELOCITY_GAIN,
    horizontal_velocity_gain: float = PHASE0_HORIZONTAL_VELOCITY_GAIN,
    max_tilt_rad: float = PHASE0_MAX_TILT_RAD,
) -> Any:
    """Call the Phase-0 implementation directly so its control law cannot drift."""

    base_thrust = torch_module.full(
        (int(robot.num_instances),),
        float(base_thrust_per_rotor_n),
        device=robot.device,
        dtype=torch_module.float32,
    )
    return _pd_thrust(
        robot,
        target,
        base_thrust,
        torch_module,
        math_utils,
        horizontal_max_speed_m_s=float(horizontal_max_speed_m_s),
        horizontal_position_to_velocity_gain=float(horizontal_position_to_velocity_gain),
        horizontal_velocity_gain=float(horizontal_velocity_gain),
        max_tilt_rad=float(max_tilt_rad),
    )
