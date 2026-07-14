"""Fail-closed visual-integrity gate for T32 IsaacLab rows and videos.

This gate is deliberately method-neutral.  It only verifies that the accepted
trajectory is safe to present: finite poses, adequate inter-agent separation,
no accepted city-geometry penetration, and the runtime pre-render guards were
enabled.  It is not an RL reward, a QD descriptor, or evidence of algorithmic
quality.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


DEFAULT_MIN_SEPARATION_M = 0.75


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _range_min(value: Any) -> float | None:
    if not isinstance(value, dict):
        return None
    raw = value.get("min")
    if raw is None:
        return None
    number = float(raw)
    return number if math.isfinite(number) else None


def trajectory_separation_audit(
    positions: Any,
    *,
    min_separation_m: float = DEFAULT_MIN_SEPARATION_M,
) -> dict[str, Any]:
    """Audit an in-memory [frames, agents, xyz] trajectory without Isaac imports."""

    try:
        import numpy as np

        array = np.asarray(positions, dtype=float)
        shape = [int(value) for value in array.shape]
        shape_ok = bool(array.ndim == 3 and array.shape[0] > 0 and array.shape[1] > 1 and array.shape[2] >= 3)
        finite = bool(shape_ok and np.isfinite(array[:, :, :3]).all())
        min_distance: float | None = None
        min_record: dict[str, Any] | None = None
        violation_count = 0
        if finite:
            for frame_index, frame in enumerate(array[:, :, :3]):
                for first_agent_id in range(frame.shape[0]):
                    for second_agent_id in range(first_agent_id + 1, frame.shape[0]):
                        distance = float(np.linalg.norm(frame[first_agent_id] - frame[second_agent_id]))
                        if min_distance is None or distance < min_distance:
                            min_distance = distance
                            min_record = {
                                "frame_index": int(frame_index),
                                "first_agent_id": int(first_agent_id),
                                "second_agent_id": int(second_agent_id),
                                "distance_3d_m": float(distance),
                            }
                        if distance + 1.0e-9 < float(min_separation_m):
                            violation_count += 1
        return {
            "shape": shape,
            "shape_ok": shape_ok,
            "all_positions_finite": finite,
            "required_min_separation_m": float(min_separation_m),
            "observed_min_separation_3d_m": min_distance,
            "observed_min_separation_record": min_record,
            "separation_violation_count": int(violation_count),
            "sampled_trajectory_separation_pass": bool(
                finite
                and min_distance is not None
                and min_distance + 1.0e-9 >= float(min_separation_m)
                and violation_count == 0
            ),
        }
    except Exception as exc:
        return {
            "shape": None,
            "shape_ok": False,
            "all_positions_finite": False,
            "required_min_separation_m": float(min_separation_m),
            "observed_min_separation_3d_m": None,
            "observed_min_separation_record": None,
            "separation_violation_count": None,
            "sampled_trajectory_separation_pass": False,
            "audit_error": repr(exc),
        }


def evaluate_visual_integrity(
    row_dir: Path,
    *,
    min_separation_m: float = DEFAULT_MIN_SEPARATION_M,
    contact_gate_override_pass: bool | None = None,
    contact_gate_override_source: str | None = None,
) -> dict[str, Any]:
    row_dir = Path(row_dir).resolve()
    gate_path = row_dir / "gate_decision.json"
    telemetry_path = row_dir / "live_cf2x_city_policy_telemetry.json"
    missing = [str(path) for path in (gate_path, telemetry_path) if not path.is_file()]
    if missing:
        return {
            "schema": "md_qd_swarm_t32_visual_integrity_gate_v1",
            "gate_status": "blocked_missing_visual_evidence",
            "video_export_allowed": False,
            "row_dir": str(row_dir),
            "missing_files": missing,
        }

    gate = _read_json(gate_path)
    telemetry = _read_json(telemetry_path)
    records = sorted(
        [item for item in telemetry.get("records") or [] if isinstance(item, dict)],
        key=lambda item: int(item.get("policy_update_index", 0)),
    )
    positions = [item.get("root_pos_w") for item in records]
    sampled = trajectory_separation_audit(
        positions,
        min_separation_m=float(min_separation_m),
    )
    source_min = _range_min(gate.get("rendered_root_pairwise_min_3d_m"))
    if source_min is None:
        source_min = _range_min(gate.get("root_pairwise_min_3d_m"))

    gate_checks = gate.get("gate_checks") if isinstance(gate.get("gate_checks"), dict) else {}
    checks = {
        "source_row_completed_without_error": not bool(gate.get("error"))
        and str(gate.get("gate_status") or "") not in {"", "fail"},
        "trajectory_guard_enabled": bool(gate.get("trajectory_guard_enabled")),
        "visual_integrity_guard_enabled": bool(gate.get("visual_integrity_guard_enabled")),
        "render_after_guard_contract_present": bool(gate.get("visual_integrity_render_after_guard")),
        "accepted_city_geometry_penetration_count_zero": int(
            gate.get("trajectory_segment_collision_count") or 0
        )
        == 0,
        "post_guard_visual_violation_count_zero": int(
            gate.get("visual_post_guard_violation_count") or 0
        )
        == 0,
        "out_of_bounds_count_zero": int(gate.get("out_of_bounds_count") or 0) == 0,
        "source_all_step_min_separation_available": source_min is not None,
        "source_all_step_min_separation_ge_gate": source_min is not None
        and source_min + 1.0e-9 >= float(min_separation_m),
        "sampled_trajectory_positions_finite": bool(sampled.get("all_positions_finite")),
        "sampled_trajectory_separation_ge_gate": bool(
            sampled.get("sampled_trajectory_separation_pass")
        ),
        "source_contact_gate_not_failed": bool(
            gate_checks.get("contact_hard_fail_false", False)
            if contact_gate_override_pass is None
            else contact_gate_override_pass
        ),
    }
    allowed = all(checks.values())
    return {
        "schema": "md_qd_swarm_t32_visual_integrity_gate_v1",
        "gate_status": "pass_visual_integrity" if allowed else "blocked_visual_integrity",
        "video_export_allowed": bool(allowed),
        "row_dir": str(row_dir),
        "source_gate": str(gate_path),
        "source_telemetry": str(telemetry_path),
        "required_min_separation_m": float(min_separation_m),
        "source_all_step_min_separation_3d_m": source_min,
        "checks": checks,
        "sampled_trajectory_audit": sampled,
        "visual_guard_intervention_count": int(
            gate.get("visual_inter_agent_guard_intervention_count") or 0
        ),
        "contact_gate_source": (
            "source_gate_contact_hard_fail_false"
            if contact_gate_override_pass is None
            else str(contact_gate_override_source or "explicit_external_contact_gate_override")
        ),
        "claim_boundary": [
            "This gate controls visualization/paper-video eligibility only.",
            "The guard is shared by every method and baseline and is excluded from rewards and novelty claims.",
            "A blocked row is an execution/safety failure, not evidence that an algorithm is worse.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row-dir", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--min-separation-m", type=float, default=DEFAULT_MIN_SEPARATION_M)
    args = parser.parse_args()

    row_dir = Path(args.row_dir).resolve()
    output = Path(args.output).resolve() if args.output else row_dir / "visual_integrity_gate.json"
    payload = evaluate_visual_integrity(
        row_dir,
        min_separation_m=float(args.min_separation_m),
    )
    _write_json(output, payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if bool(payload.get("video_export_allowed")) else 2


if __name__ == "__main__":
    raise SystemExit(main())
