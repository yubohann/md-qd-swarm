"""Build one evaluator-certified, non-QD sparse-range bootstrap decision.

This utility exists only because no old P07 record contains raw range receipts
that can legally seed the new public-frontier emitter.  It selects short route
segments from an engineering-preview sheet, re-certifies each segment against
the current collision mesh and fleet-separation contract, and labels the
result as bootstrap-only.  It never forms a QD candidate pool or a result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from aerocity_method.evaluation.hm3d_exploration_plan import (  # noqa: E402
    PublicExplorationExecutionPlan,
    PublicRoutePlan,
    PublicTeamCandidatePlan,
)
from aerocity_method.evaluation.hm3d_safety import (  # noqa: E402
    TimedPolyline,
    assess_synchronized_separation,
    required_segment_sample_clearance_m,
)
from scripts.compile_hm3d_qd_public_plan import (  # noqa: E402
    MINIMUM_INTER_AGENT_SEPARATION_M,
    PLANNED_STATIC_CLEARANCE_M,
    ROUTE_SAMPLE_SPACING_M,
    _densify,
    _load_collision_mesh,
)


def _write_new(path: Path, payload: dict[str, object]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite immutable bootstrap plan: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _path_length(path: Sequence[tuple[float, float, float]]) -> float:
    return sum(math.dist(left, right) for left, right in zip(path[:-1], path[1:], strict=True))


def _remove_adjacent_duplicates(
    path: Sequence[tuple[float, float, float]],
) -> tuple[tuple[float, float, float], ...]:
    rows: list[tuple[float, float, float]] = []
    for point in path:
        if not rows or math.dist(rows[-1], point) > 1.0e-9:
            rows.append(point)
    return tuple(rows)


def _project_fixed_altitude(
    path: Sequence[tuple[float, float, float]],
) -> tuple[tuple[float, float, float], ...]:
    altitude = path[0][2]
    projected = _remove_adjacent_duplicates(
        tuple((point[0], point[1], altitude) for point in path)
    )
    if len(projected) < 2:
        raise ValueError("fixed-height bootstrap projection has no horizontal movement")
    return projected


def _minimum_mesh_clearance(mesh: Any, path: Sequence[tuple[float, float, float]]) -> float:
    import numpy as np
    import trimesh

    samples = _densify(tuple(path))
    _, distances, _ = trimesh.proximity.closest_point(mesh, np.asarray(samples, dtype=np.float64))
    value = min(float(distance) for distance in distances)
    if not math.isfinite(value):
        raise RuntimeError("bootstrap route clearance query returned a non-finite distance")
    return value


def _select_routes(
    source: dict[str, Any], mesh: Any, *, agent_count: int, decision_duration_s: float
) -> tuple[tuple[tuple[float, float, float], ...], ...]:
    routes = source.get("routes_w_m")
    if not isinstance(routes, list) or not routes:
        raise ValueError("preview route sheet lacks routes_w_m")
    sample_clearance = required_segment_sample_clearance_m(
        PLANNED_STATIC_CLEARANCE_M, ROUTE_SAMPLE_SPACING_M
    )
    candidates: list[tuple[tuple[float, float, float], ...]] = []
    # Keep segments short enough that the source runner can hold and sense for
    # most of the 15 s bootstrap window.  Segment endpoints are not targets.
    for raw_route in routes:
        if not isinstance(raw_route, list):
            continue
        route = tuple(tuple(float(value) for value in point) for point in raw_route)
        for start in range(0, max(0, len(route) - 5), 3):
            segment = route[start : start + 6]
            if len(segment) < 2 or _path_length(segment) < 0.75:
                continue
            if _minimum_mesh_clearance(mesh, segment) + 1.0e-12 < sample_clearance:
                continue
            try:
                projected = _project_fixed_altitude(segment)
            except ValueError:
                continue
            if _minimum_mesh_clearance(mesh, projected) + 1.0e-12 < sample_clearance:
                continue
            candidates.append(segment)
    if len(candidates) < agent_count:
        raise ValueError("preview sheet has too few route segments under the current clearance contract")
    selected: list[tuple[tuple[float, float, float], ...]] = []
    for candidate in candidates:
        if any(math.dist(candidate[0], other[0]) < MINIMUM_INTER_AGENT_SEPARATION_M for other in selected):
            continue
        trial = selected + [candidate]
        timed = tuple(
            TimedPolyline(f"uav{index}", route, 0.0, decision_duration_s)
            for index, route in enumerate(trial)
        )
        if len(timed) > 1 and not assess_synchronized_separation(
            timed, minimum_separation_m=MINIMUM_INTER_AGENT_SEPARATION_M
        ).admitted:
            continue
        selected.append(candidate)
        if len(selected) == agent_count:
            return tuple(selected)
    raise ValueError("preview sheet has no safety-admitted multi-UAV bootstrap route set")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-routes", type=Path, required=True)
    parser.add_argument("--collision-usd", type=Path, required=True)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--episode-id", required=True)
    parser.add_argument("--plan-id", required=True)
    parser.add_argument("--decision-duration-s", type=float, default=15.0)
    parser.add_argument("--agent-count", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.decision_duration_s <= 0.0 or args.agent_count < 2:
        raise ValueError("bootstrap duration must be positive and agent count must be at least two")
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    preview_path = args.preview_routes.expanduser().resolve()
    collision_path = args.collision_usd.expanduser().resolve()
    preview = json.loads(preview_path.read_text(encoding="utf-8"))
    if not isinstance(preview, dict) or preview.get("formal_route_admission") is not False:
        raise ValueError("bootstrap source must be an engineering preview route sheet")
    routes = _select_routes(
        preview,
        _load_collision_mesh(collision_path),
        agent_count=args.agent_count,
        decision_duration_s=args.decision_duration_s,
    )
    free = PublicTeamCandidatePlan(
        "evaluator-certified-sensor-bootstrap",
        tuple(
            PublicRoutePlan(
                f"uav{index}",
                route,
                expected_free_gain_m3=_path_length(route),
                energy_hint_j=max(1.0, _path_length(route)),
            )
            for index, route in enumerate(routes)
        ),
    )
    fixed = PublicTeamCandidatePlan(
        "evaluator-certified-sensor-bootstrap-fixed-altitude-control",
        tuple(
            PublicRoutePlan(
                route.agent_id,
                _project_fixed_altitude(route.route_m),
                route.expected_free_gain_m3,
                route.energy_hint_j,
            )
            for route in free.routes
        ),
        fixed_altitude_control=True,
    )
    plan = PublicExplorationExecutionPlan(
        args.plan_id,
        args.scene_id,
        args.episode_id,
        args.decision_duration_s,
        (free, fixed),
    )
    payload = {
        **plan.to_dict(),
        "plan_sha256": plan.digest,
        "bootstrap_only": True,
        "synthetic": False,
        "formal_result": False,
        "source_preview_route_sheet_sha256": hashlib.sha256(preview_path.read_bytes()).hexdigest(),
        "collision_usd_sha256": hashlib.sha256(collision_path.read_bytes()).hexdigest(),
        "planned_static_clearance_m": PLANNED_STATIC_CLEARANCE_M,
        "continuous_route_sample_spacing_m": ROUTE_SAMPLE_SPACING_M,
        "minimum_inter_agent_separation_m": MINIMUM_INTER_AGENT_SEPARATION_M,
        "claim_limit": "Evaluator-certified sensor bootstrap only; not a baseline, QD candidate pool, or result.",
    }
    _write_new(output, payload)
    print(json.dumps({"status": "SENSOR_BOOTSTRAP_PLAN_COMPILED", "output": str(output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
