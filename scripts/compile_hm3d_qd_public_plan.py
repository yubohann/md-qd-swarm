"""Compile a receipt-grounded, safety-admitted HM3D QD action set.

This is a development-calibration bridge from one completed camera-free CF2X
execution to its next public frontier decision.  It reads the public frontier
emission and the previous execution's terminal public poses; collision geometry
is used only inside evaluator-side guards and is never serialized as a method
feature.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.adapters.hm3d_baselines import (  # noqa: E402
    ConservativeTransitTimingModel,
    GuardedPath,
    PublicAgentPose,
    PublicFrontier,
    PublicSearchState,
)
from aerocity_method.contracts.io import canonical_sha256  # noqa: E402
from aerocity_method.contracts.models import (  # noqa: E402
    CandidateFragmentManifest,
    PublicMethodContext,
)
from aerocity_method.evaluation.hm3d_qd_plan_admission import (  # noqa: E402
    compile_receipt_grounded_qd_plan,
)
from aerocity_method.evaluation.hm3d_safety import (  # noqa: E402
    TimedPolyline,
    assess_synchronized_separation,
    required_segment_sample_clearance_m,
)

PLANNED_STATIC_CLEARANCE_M = 0.45
ROUTE_SAMPLE_SPACING_M = 0.15
MINIMUM_INTER_AGENT_SEPARATION_M = 0.50
TIMING_CALIBRATION_SCHEMA_VERSION = "hm3d-cf2x-transit-timing-calibration-v1"


def _read_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object required: {path}")
    return payload


def _write_new(path: Path, payload: dict[str, object]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite immutable QD plan: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _point(value: object, label: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{label} must contain X,Y,Z")
    point = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in point):
        raise ValueError(f"{label} must be finite")
    return point  # type: ignore[return-value]


def _frontiers(emission: dict[str, Any], scene_id: str) -> tuple[PublicFrontier, ...]:
    if emission.get("schema_version") != "hm3d-public-range-frontier-emission-v1":
        raise ValueError("frontier input is not a receipt-grounded frontier emission")
    if emission.get("status") != "QD_PUBLIC_FRONTIER_EMISSION_READY":
        raise ValueError("frontier emission is not ready")
    if emission.get("synthetic") is not False or emission.get("formal_result") is not False:
        raise ValueError("frontier emission must be real and non-formal")
    if emission.get("scene_id") != scene_id:
        raise ValueError("frontier emission scene does not match command")
    section = emission.get("frontier_emission")
    rows = section.get("frontiers") if isinstance(section, dict) else None
    if not isinstance(rows, list):
        raise ValueError("frontier emission lacks frontiers")
    parsed = tuple(
        PublicFrontier(
            frontier_id=str(row["frontier_id"]),
            position_m=_point(row["position_m"], "frontier.position_m"),
            information_gain=float(row["information_gain"]),
            traversal_risk=float(row["traversal_risk"]),
            source_observation_ids=tuple(row["source_observation_ids"]),
        )
        for row in rows
        if isinstance(row, dict)
    )
    if len(parsed) != len(rows) or not parsed:
        raise ValueError("frontier emission contains an invalid frontier")
    return parsed


def _timing_model(calibration: dict[str, Any]) -> ConservativeTransitTimingModel:
    """Read only the explicit, passed timing-calibration contract.

    A plan compiler must not silently accept a hand-written speed estimate or
    an incomplete calibration record.  The calibration producer publishes its
    model as ``time_model``; keeping that name in one checked boundary avoids
    schema drift turning into an opaque ``KeyError`` during runtime admission.
    """

    if calibration.get("schema_version") != TIMING_CALIBRATION_SCHEMA_VERSION:
        raise ValueError("timing calibration schema is not supported")
    if calibration.get("status") != "CALIBRATION_PASS":
        raise ValueError("timing calibration did not pass")
    payload = calibration.get("time_model")
    if not isinstance(payload, dict):
        raise ValueError("timing calibration lacks time_model")
    return ConservativeTransitTimingModel.from_dict(payload)


def _terminal_public_agents(
    record: dict[str, Any], *, remaining_energy_fraction: float
) -> tuple[PublicAgentPose, ...]:
    if record.get("status") != "P07_EXPLORATION_EXECUTION_COMPLETE":
        raise ValueError("source execution must be a completed real P07 decision")
    profile = record.get("sensor_profile")
    if (
        not isinstance(profile, dict)
        or profile.get("mode") != "sparse_range_3d"
        or profile.get("rgb_enabled") is not False
        or profile.get("depth_enabled") is not False
    ):
        raise ValueError("source execution does not satisfy the camera-free sensor contract")
    receipt = record.get("execution_receipt")
    outcomes = receipt.get("agent_outcomes") if isinstance(receipt, dict) else None
    if not isinstance(outcomes, list) or len(outcomes) < 2:
        raise ValueError("source execution lacks a multi-UAV execution receipt")
    if not 0.0 < remaining_energy_fraction <= 1.0:
        raise ValueError("remaining energy fraction must lie in (0, 1]")
    agent_count = len(outcomes)
    parsed: list[PublicAgentPose] = []
    for row in outcomes:
        if not isinstance(row, dict):
            raise ValueError("execution agent outcome must be an object")
        trajectory = row.get("applied_trajectory_m")
        if not isinstance(trajectory, list) or not trajectory:
            raise ValueError("execution agent outcome lacks its applied trajectory")
        parsed.append(
            PublicAgentPose(
                agent_id=str(row["agent_id"]),
                position_m=_point(trajectory[-1], "agent terminal position"),
                remaining_energy_fraction=remaining_energy_fraction,
                communication_degree=agent_count - 1,
            )
        )
    if len({row.agent_id for row in parsed}) != agent_count:
        raise ValueError("execution receipt has duplicate agent IDs")
    return tuple(sorted(parsed, key=lambda row: row.agent_id))


def _load_collision_mesh(usd_path: Path) -> Any:
    import numpy as np
    import trimesh
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"unable to open collision USD: {usd_path}")
    cache = UsdGeom.XformCache()
    vertices: list[Any] = []
    faces: list[Any] = []
    offset = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points):
            raise ValueError(f"collision mesh has no points: {prim.GetPath()}")
        if not len(counts) or not np.all(counts == 3) or len(indices) != int(counts.sum()):
            raise ValueError(f"collision mesh is not triangulated: {prim.GetPath()}")
        transform = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        world = (np.column_stack((points, np.ones(len(points)))) @ transform)[:, :3]
        vertices.append(world)
        faces.append(indices.reshape((-1, 3)) + offset)
        offset += len(points)
    if not vertices:
        raise ValueError("collision USD contains no mesh")
    return trimesh.Trimesh(
        vertices=np.concatenate(vertices, axis=0),
        faces=np.concatenate(faces, axis=0),
        process=False,
    )


def _densify(
    path: Sequence[tuple[float, float, float]],
    *,
    maximum_spacing_m: float = ROUTE_SAMPLE_SPACING_M,
) -> tuple[tuple[float, float, float], ...]:
    if len(path) < 2:
        raise ValueError("route needs at least two points")
    points = [path[0]]
    for left, right in zip(path[:-1], path[1:], strict=True):
        count = max(1, math.ceil(math.dist(left, right) / maximum_spacing_m))
        points.extend(
            tuple(left[axis] + (right[axis] - left[axis]) * index / count for axis in range(3))
            for index in range(1, count + 1)
        )
    return tuple(points)


def _mesh_path_guard(mesh: Any) -> Callable[[str, tuple[tuple[float, float, float], ...]], GuardedPath]:
    import numpy as np
    import trimesh

    sample_clearance = required_segment_sample_clearance_m(
        PLANNED_STATIC_CLEARANCE_M, ROUTE_SAMPLE_SPACING_M
    )

    def guard(agent_id: str, path: tuple[tuple[float, float, float], ...]) -> GuardedPath:
        del agent_id
        samples = _densify(path)
        _, distances, _ = trimesh.proximity.closest_point(mesh, np.asarray(samples, dtype=np.float64))
        if not all(math.isfinite(float(distance)) for distance in distances):
            raise RuntimeError("static mesh distance query returned a non-finite value")
        if min(float(distance) for distance in distances) + 1.0e-12 < sample_clearance:
            return GuardedPath(False, path, reason="static_path_clearance_rejected")
        return GuardedPath(True, path)

    return guard


def _joint_separation_guard(manifest: CandidateFragmentManifest) -> str | None:
    routes = tuple(
        TimedPolyline(
            agent_id=fragment.agent_id,
            path_m=tuple(fragment.path),
            start_s=fragment.planned_start,
            end_s=fragment.planned_end,
        )
        for fragment in manifest.fragments
        if fragment.type_signature.fragment_type == "transit"
    )
    assessment = assess_synchronized_separation(
        routes,
        minimum_separation_m=MINIMUM_INTER_AGENT_SEPARATION_M,
    )
    return None if assessment.admitted else "synchronized_fleet_separation_rejected"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontier-emission", required=True, type=Path)
    parser.add_argument("--source-execution", required=True, type=Path)
    parser.add_argument("--collision-usd", required=True, type=Path)
    parser.add_argument("--timing-calibration", required=True, type=Path)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--episode-id", required=True)
    parser.add_argument("--plan-id", required=True)
    parser.add_argument("--decision-duration-s", required=True, type=float)
    parser.add_argument("--observe-dwell-s", type=float, default=1.0)
    parser.add_argument("--candidate-limit", type=int, default=8)
    parser.add_argument("--remaining-energy-fraction", type=float, default=1.0)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.decision_duration_s <= 0.0 or args.observe_dwell_s <= 0.0:
        raise ValueError("decision duration and observation dwell must be positive")
    if args.observe_dwell_s > args.decision_duration_s:
        raise ValueError("observation dwell cannot exceed decision duration")
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    emission_path = args.frontier_emission.expanduser().resolve()
    source_path = args.source_execution.expanduser().resolve()
    timing_path = args.timing_calibration.expanduser().resolve()
    collision_path = args.collision_usd.expanduser().resolve()
    emission = _read_object(emission_path)
    source_execution = _read_object(source_path)
    timing = _read_object(timing_path)
    frontiers = _frontiers(emission, args.scene_id)
    agents = _terminal_public_agents(
        source_execution,
        remaining_energy_fraction=args.remaining_energy_fraction,
    )
    if source_execution.get("scene_id") != args.scene_id:
        raise ValueError("source execution scene does not match command")
    model = _timing_model(timing)
    context = PublicMethodContext(
        context_id=f"{args.episode_id}-public-context",
        episode_id=args.episode_id,
        decision_id=f"{args.episode_id}-decision-0",
        agent_features=tuple((agent.agent_id, agent.position_m) for agent in agents),
        public_features=(
            ("frontier_count", len(frontiers)),
            ("source_range_receipt_count", int(emission["frontier_emission"]["receipt_count"])),
        ),
        budget=(("planner_calls_remaining", 1.0),),
    )
    state = PublicSearchState(
        context=context,
        agents=agents,
        frontiers=frontiers,
        decision_start_s=0.0,
        decision_duration_s=args.decision_duration_s,
        transit_timing_model=model,
        observe_dwell_s=args.observe_dwell_s,
    )
    admission = compile_receipt_grounded_qd_plan(
        state,
        _mesh_path_guard(_load_collision_mesh(collision_path)),
        scene_id=args.scene_id,
        source_frontier_emission_sha256=hashlib.sha256(emission_path.read_bytes()).hexdigest(),
        plan_id=args.plan_id,
        candidate_limit=args.candidate_limit,
        joint_guard=_joint_separation_guard,
    )
    payload = {
        **admission.to_dict(),
        "source_execution_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "timing_calibration_sha256": hashlib.sha256(timing_path.read_bytes()).hexdigest(),
        "collision_usd_sha256": hashlib.sha256(collision_path.read_bytes()).hexdigest(),
        "public_context_sha256": canonical_sha256(context.to_dict()),
        "bootstrap_or_calibration_only": True,
    }
    _write_new(output, payload)
    print(json.dumps({"status": "QD_RICH_PUBLIC_PLAN_COMPILED", "output": str(output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
