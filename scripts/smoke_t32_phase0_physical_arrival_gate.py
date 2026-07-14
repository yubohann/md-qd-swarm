#!/usr/bin/env python3
"""CPU-only positive/negative smoke for velocity-aware waypoint arrival."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import finalize_t32_rivermark_layout_physical_execution as finalizer


def case(speed: float, report_reached: bool) -> tuple[list[bool], list[str]]:
    route = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    records = [
        {
            "physics_step": index,
            "segment_index": 0,
            "segment_step": index,
            "root_pos_w": [0.5, 0.0, 0.0],
            "root_lin_vel_w": [speed, 0.0, 0.0],
            "distance_to_waypoint_m": 0.5,
            "min_proxy_clearance_m": 2.0,
            "aggregate_contact_force_n": 0.0,
            "route_waypoint_xyz_m": route[1],
        }
        for index in range(20)
    ]
    trace = {
        "schema": finalizer.TRACE_SCHEMA,
        "job_id": "synthetic",
        "layout_id": "Lx",
        "geometry_owner": "Gx",
        "base_seed": 1,
        "route_waypoints_m": route,
        "trace_stride": 1,
        "steps_recorded": len(records),
        "steps_simulated": len(records),
        "records": records,
    }
    checkpoint = {
        "job_id": "synthetic",
        "layout_id": "Lx",
        "geometry_owner": "Gx",
        "base_seed": 1,
        "representative_route": {"waypoints_m": route},
        "segments": [{"segment_index": 0, "waypoint_xyz_m": route[1], "physics_steps": 20, "reached": report_reached}],
    }
    template = {
        "run_config": {
            "max_steps_per_segment": 3000,
            "waypoint_stable_steps": 20,
            "waypoint_tolerance_m": 1.0,
            "waypoint_max_speed_m_s": 1.0,
        }
    }
    errors: list[str] = []
    _observed, _segments, reached = finalizer._validate_trace(trace, checkpoint, template, errors)
    return reached, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    low_reached, low_errors = case(0.5, True)
    high_reached, high_errors = case(8.0, True)
    passed = low_reached == [True] and not low_errors and high_reached == [False] and any(
        "reached flag is not reproducible" in error for error in high_errors
    )
    result = {
        "schema": "md_qd_swarm_t32_phase0_physical_arrival_gate_smoke_v1",
        "low_speed_positive": {"reached": low_reached, "errors": low_errors},
        "high_speed_negative": {"reached": high_reached, "errors": high_errors},
        "gate_status": "pass_phase0_physical_arrival_gate_smoke" if passed else "fail_phase0_physical_arrival_gate_smoke",
        "claim_boundary": "Synthetic CPU trace validation only; no Isaac physics or scene evidence.",
    }
    args.output.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.output.resolve().write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"gate_status": result["gate_status"], "output": str(args.output.resolve())}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
