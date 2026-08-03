"""Compile a target-free public candidate plan from an immutable route receipt.

The source record is used only as a public route seed.  This compiler strips
all runtime/evaluator diagnostics and emits a common candidate set with the
same initial poses for every selector.  It never creates semantic goals.

Its ``--bootstrap-source-plan`` mode is deliberately narrower: it may only
rebind a historical public plan to a new episode ID without modifying a single
route, candidate, candidate hint, or sensor setting.  It exists so a legacy
route can collect the raw sparse-range receipts that older runners failed to
persist.  Such a plan is sensor bootstrap evidence, never QD, baseline, or
formal-task evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from aerocity_method.contracts.io import write_json_atomic
from aerocity_method.evaluation.hm3d_exploration_plan import (
    PublicExplorationExecutionPlan,
    PublicRoutePlan,
    PublicTeamCandidatePlan,
)


def _point(value: Any) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError("route point must contain three coordinates")
    point = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in point):
        raise ValueError("route point must be finite")
    return point  # type: ignore[return-value]


def _route_length(route: tuple[tuple[float, float, float], ...]) -> float:
    return sum(math.dist(left, right) for left, right in zip(route[:-1], route[1:], strict=True))


def _source_routes(payload: dict[str, Any]) -> tuple[tuple[str, tuple[tuple[float, float, float], ...]], ...]:
    if payload.get("synthetic") is not False or payload.get("formal_result") is not False:
        raise ValueError("route source must be an immutable real engineering record")
    if payload.get("evaluator_private_task_probe") is not None:
        raise ValueError("route source contains evaluator-only fields")
    execution = payload.get("engineering_debug", {}).get("execution", {})
    rows = execution.get("agents")
    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError("route source must contain at least two real agent traces")
    result = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("command_path_m"), list):
            raise ValueError("route source has an invalid public command path")
        path = tuple(_point(point) for point in row["command_path_m"])
        if len(path) < 2 or _route_length(path) <= 0.0:
            raise ValueError("route source path must move")
        result.append((str(row["agent_id"]), path))
    return tuple(sorted(result))


def compile_public_plan(
    source_payload: dict[str, Any],
    *,
    scene_id: str,
    episode_id: str,
    plan_id: str,
    decision_duration_s: float,
    prefix_points: int,
    route_source_agent_ids: tuple[str, ...] = ("uav0", "uav1"),
    route_start_indices: tuple[int, ...] = (0, 0),
    output_agent_ids: tuple[str, ...] = ("uav0", "uav1"),
) -> PublicExplorationExecutionPlan:
    if prefix_points < 2:
        raise ValueError("prefix_points must be at least two")
    source_routes = dict(_source_routes(source_payload))
    if len(route_source_agent_ids) != len(route_start_indices) or len(route_source_agent_ids) != len(output_agent_ids):
        raise ValueError("route source ids, start indices and output ids must have equal lengths")
    if len(output_agent_ids) < 2 or len(set(output_agent_ids)) != len(output_agent_ids):
        raise ValueError("at least two unique output agent ids are required")
    routes = []
    for source_agent_id, start_index, output_agent_id in zip(
        route_source_agent_ids, route_start_indices, output_agent_ids, strict=True
    ):
        if source_agent_id not in source_routes:
            raise ValueError(f"route source does not contain {source_agent_id!r}")
        if start_index < 0:
            raise ValueError("route start indices must be non-negative")
        path = source_routes[source_agent_id][start_index:]
        if len(path) < 2 or _route_length(path) <= 0.0:
            raise ValueError("each selected route suffix must contain movement")
        routes.append((output_agent_id, path))
    routes = tuple(routes)
    free_height_routes = tuple(
        PublicRoutePlan(
            agent_id,
            path[: min(prefix_points, len(path))],
            expected_free_gain_m3=max(0.25, _route_length(path[: min(prefix_points, len(path))]) * 0.75),
            energy_hint_j=max(1.0, _route_length(path[: min(prefix_points, len(path))]) * 4.0),
        )
        for agent_id, path in routes
    )
    fixed_routes = tuple(
        PublicRoutePlan(
            agent_id,
            (path[0], (path[0][0] + 0.5, path[0][1], path[0][2])),
            expected_free_gain_m3=0.5,
            energy_hint_j=2.0,
        )
        for agent_id, path in routes
    )
    plan = PublicExplorationExecutionPlan(
        plan_id=plan_id,
        scene_id=scene_id,
        episode_id=episode_id,
        decision_duration_s=decision_duration_s,
        candidates=(
            PublicTeamCandidatePlan("public-prefix", free_height_routes),
            PublicTeamCandidatePlan("fixed-altitude-control", fixed_routes, True),
        ),
    )
    if plan.initial_positions_m != tuple(path[0] for _, path in routes):
        raise AssertionError("compiled public plan changed the common initial state")
    return plan


def rebind_bootstrap_public_plan(
    source_payload: dict[str, Any],
    *,
    scene_id: str,
    episode_id: str,
    plan_id: str,
) -> PublicExplorationExecutionPlan:
    """Rebind a frozen public route sheet for one receipt-only bootstrap.

    Copying a public candidate set is normally inappropriate for a new
    comparison.  This explicit function is restricted to the pre-QD sensor
    bootstrap: it keeps all candidate data byte-for-byte equivalent at the
    object level and changes only the identity fields required by the runtime
    ledger.  The caller must label the resulting file as bootstrap-only.
    """

    core_fields = {
        "schema_version",
        "plan_id",
        "scene_id",
        "episode_id",
        "decision_duration_s",
        "candidates",
    }
    if not core_fields.issubset(source_payload):
        raise ValueError("bootstrap source plan is missing core public fields")
    source = PublicExplorationExecutionPlan.from_dict(
        {name: source_payload[name] for name in core_fields}
    )
    if source.scene_id != scene_id:
        raise ValueError("bootstrap source plan scene does not match requested scene")
    if source.episode_id == episode_id:
        raise ValueError("bootstrap episode ID must be new, not the source episode")
    if source.plan_id == plan_id:
        raise ValueError("bootstrap plan ID must be new, not the source plan ID")
    rebound = PublicExplorationExecutionPlan(
        plan_id=plan_id,
        scene_id=scene_id,
        episode_id=episode_id,
        decision_duration_s=source.decision_duration_s,
        candidates=source.candidates,
    )
    if rebound.candidates != source.candidates:
        raise AssertionError("bootstrap rebinding changed public candidates")
    return rebound


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--source-record", type=Path)
    source_group.add_argument("--bootstrap-source-plan", type=Path)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--episode-id", required=True)
    parser.add_argument("--plan-id", required=True)
    parser.add_argument("--decision-duration-s", type=float, default=15.0)
    parser.add_argument("--prefix-points", type=int, default=7)
    parser.add_argument(
        "--route-source-agent-ids",
        default="uav0,uav1",
        help="Comma-separated source trace ids; suffixes are selected from this public record.",
    )
    parser.add_argument(
        "--route-start-indices",
        default="0,0",
        help="Comma-separated source trace indices for the common initial pose.",
    )
    parser.add_argument(
        "--output-agent-ids",
        default="uav0,uav1",
        help="Comma-separated unique public agent ids for the compiled plan.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source_path = (args.source_record or args.bootstrap_source_plan).expanduser().resolve()
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if not isinstance(source, dict):
        raise ValueError("plan source must contain an object")
    if args.bootstrap_source_plan is not None:
        plan = rebind_bootstrap_public_plan(
            source,
            scene_id=args.scene_id,
            episode_id=args.episode_id,
            plan_id=args.plan_id,
        )
        source_scope = "legacy_public_plan_receipt_bootstrap_only"
    else:
        route_source_agent_ids = tuple(
            value.strip() for value in args.route_source_agent_ids.split(",") if value.strip()
        )
        output_agent_ids = tuple(
            value.strip() for value in args.output_agent_ids.split(",") if value.strip()
        )
        try:
            route_start_indices = tuple(
                int(value.strip()) for value in args.route_start_indices.split(",")
            )
        except ValueError as exc:
            raise ValueError("route-start-indices must be comma-separated integers") from exc
        plan = compile_public_plan(
            source,
            scene_id=args.scene_id,
            episode_id=args.episode_id,
            plan_id=args.plan_id,
            decision_duration_s=args.decision_duration_s,
            prefix_points=args.prefix_points,
            route_source_agent_ids=route_source_agent_ids,
            route_start_indices=route_start_indices,
            output_agent_ids=output_agent_ids,
        )
        source_scope = "public_route_seed_only"
    payload = {
        **plan.to_dict(),
        "plan_sha256": plan.digest,
        "source_record_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "source_scope": source_scope,
        "bootstrap_only": args.bootstrap_source_plan is not None,
        "formal_result": False,
    }
    write_json_atomic(args.output.expanduser().resolve(), payload)
    print(json.dumps({"status": "PUBLIC_PLAN_COMPILED", "output": str(args.output.resolve())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
