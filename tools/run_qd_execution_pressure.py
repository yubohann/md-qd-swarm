"""Stress planned versus applied-pose QD descriptor occupancy.

This is an Isaac-free falsification tool.  It replays public route geometry at
several deterministic route-completion fractions and recomputes the descriptor
from the poses that were actually retained.  It is deliberately labelled
non-formal: native controller, guard, camera timestamps, packets, N4 and N5
receipts are still required before a QD claim can be admitted.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from md_qd_swarm.cli import _nested_default_starts
from md_qd_swarm.contracts import EpisodeSpec, ScenarioSpec
from md_qd_swarm.experiment_runtime import write_json_atomic
from md_qd_swarm.runtime.candidates import CandidateGenerationBudget, generate_route_candidates
from md_qd_swarm.runtime.receipts import realized_descriptor_evidence_hash
from md_qd_swarm.runtime.richness import audit_realized_descriptor_spread
from md_qd_swarm.scene.catalogue import default_citylite_catalogue


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run-qd-execution-pressure")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-count", type=int, default=32)
    parser.add_argument("--seed-count", type=int, default=3)
    parser.add_argument(
        "--completion-fractions",
        type=float,
        nargs="+",
        default=(1.0, 0.75, 0.5, 0.25),
    )
    return parser


def _prefix(route: tuple[str, ...], fraction: float) -> tuple[str, ...]:
    if not route:
        raise ValueError("route must contain at least one waypoint")
    if fraction == 0.0:
        return ()
    return route[: max(1, math.ceil(len(route) * fraction))]


def _agent_completion_fractions(
    *,
    profile: str,
    nominal_fraction: float,
    candidate_index: int,
    routes: tuple[tuple[str, ...], ...],
    pose_map,
) -> tuple[float, ...]:
    fleet_size = len(routes)
    if profile in {"uniform", "communication-blackout"}:
        return tuple(nominal_fraction for _ in routes)
    if profile == "staggered":
        ladder = (1.0, 0.75, 0.5, 0.25)
        return tuple(
            ladder[(candidate_index + agent_index) % len(ladder)]
            for agent_index in range(fleet_size)
        )
    if profile == "single-agent-survivor":
        survivor = candidate_index % fleet_size
        return tuple(1.0 if index == survivor else 0.0 for index in range(fleet_size))
    mean_heights = tuple(
        sum(pose_map[pose_id].position.z for pose_id in route) / len(route)
        for route in routes
    )
    if profile == "low-altitude-suppressed":
        suppressed = min(range(fleet_size), key=lambda index: mean_heights[index])
    elif profile == "high-altitude-suppressed":
        suppressed = max(range(fleet_size), key=lambda index: mean_heights[index])
    else:
        raise ValueError(f"unsupported execution pressure profile {profile}")
    return tuple(0.25 if index == suppressed else nominal_fraction for index in range(fleet_size))


def _audit_condition(
    episode,
    catalogue,
    candidates,
    fraction: float,
    *,
    profile: str = "uniform",
) -> dict[str, object]:
    pose_map = {pose.pose_id: pose for pose in catalogue.legal_viewposes()}
    planned = tuple(candidate.descriptor for candidate in candidates)
    realized: list[tuple[float, float, float]] = []
    evidence_hashes: list[str] = []
    applied_waypoints = 0
    commanded_waypoints = 0
    successful_events = 0
    commanded_events = 0
    applied_fraction_vectors: set[tuple[float, ...]] = set()
    for candidate_index, candidate in enumerate(candidates):
        agent_fractions = _agent_completion_fractions(
            profile=profile,
            nominal_fraction=fraction,
            candidate_index=candidate_index,
            routes=candidate.agent_route_pose_ids,
            pose_map=pose_map,
        )
        applied_fraction_vectors.add(agent_fractions)
        applied_routes = tuple(
            _prefix(route, agent_fraction)
            for route, agent_fraction in zip(
                candidate.agent_route_pose_ids, agent_fractions, strict=True
            )
        )
        applied_waypoints += sum(len(route) for route in applied_routes)
        commanded_waypoints += sum(len(route) for route in candidate.agent_route_pose_ids)
        applied_positions = tuple(
            tuple(pose_map[pose_id].position.as_tuple() for pose_id in route)
            for route in applied_routes
        )
        successful_for_candidate = 0
        commanded_for_candidate = sum(
            len(events) for events in candidate.agent_communication_pose_ids
        )
        if profile != "communication-blackout":
            for route, events in zip(
                applied_routes, candidate.agent_communication_pose_ids, strict=True
            ):
                successful_for_candidate += sum(event in route for event in events)
        descriptor, evidence_hash = realized_descriptor_evidence_hash(
            applied_positions,
            bounds_min=catalogue.bounds_min.as_tuple(),
            bounds_max=catalogue.bounds_max.as_tuple(),
            successful_communication_events=successful_for_candidate,
            commanded_communication_events=commanded_for_candidate,
        )
        realized.append(descriptor)
        evidence_hashes.append(evidence_hash)
        successful_events += successful_for_candidate
        commanded_events += commanded_for_candidate
    spread = audit_realized_descriptor_spread(planned, tuple(realized))
    return {
        "execution_profile": profile,
        "completion_fraction": fraction,
        "candidate_count": len(candidates),
        "applied_waypoint_fraction": applied_waypoints / max(1, commanded_waypoints),
        "communication_success_fraction": successful_events / max(1, commanded_events),
        "unique_applied_descriptor_evidence_hashes": len(set(evidence_hashes)),
        "unique_agent_completion_vectors": len(applied_fraction_vectors),
        "planned_cell_count": spread.planned_cell_count,
        "realized_cell_count": spread.realized_cell_count,
        "planned_entropy": spread.planned_entropy,
        "realized_entropy": spread.realized_entropy,
        "realized_to_planned_cell_ratio": spread.realized_to_planned_cell_ratio,
        "realized_spread_gate_at_least_four_cells": spread.admitted,
        "formal": False,
        "formal_blocker": "native applied-pose, packet, N4 and N5 receipts are required",
    }


def run_pressure(
    *, candidate_count: int, seed_count: int, fractions: tuple[float, ...]
) -> dict[str, object]:
    if candidate_count < 2:
        raise ValueError("candidate_count must be at least two")
    if seed_count < 1:
        raise ValueError("seed_count must be positive")
    if not fractions or any(not 0.0 < fraction <= 1.0 for fraction in fractions):
        raise ValueError("completion fractions must be in (0, 1]")
    catalogue = default_citylite_catalogue()
    scenario = ScenarioSpec(
        catalogue.scene_id,
        catalogue.layout_hash,
        catalogue.overlay_hash,
        catalogue.content_hash,
        2026072601,
        32,
        "mixed",
        "medium",
        "balanced-3d",
        4,
        4.0,
        0.5,
    )
    rows: dict[str, list[dict[str, object]]] = {}
    for fleet_size in (1, 2, 4, 8):
        episode = EpisodeSpec.from_scenario(
            scenario,
            fleet_size=fleet_size,
            agent_start_pose_ids=_nested_default_starts(catalogue, fleet_size),
            recognition_range_m=10.0,
            camera_pitch_deg=15.0,
            time_budget_s=300.0,
            communication="delayed",
        )
        fleet_rows: list[dict[str, object]] = []
        for seed_index in range(seed_count):
            candidates = generate_route_candidates(
                episode=episode.public_spec,
                catalogue=catalogue,
                seed=2026072602 + fleet_size * 100 + seed_index,
                budget=CandidateGenerationBudget(candidate_count=candidate_count),
                qd_enabled=False,
            )
            for fraction in fractions:
                row = _audit_condition(episode.public_spec, catalogue, candidates, fraction)
                row["candidate_seed"] = 2026072602 + fleet_size * 100 + seed_index
                fleet_rows.append(row)
            for profile, fraction in (
                ("staggered", 0.75),
                ("single-agent-survivor", 1.0),
                ("low-altitude-suppressed", 0.75),
                ("high-altitude-suppressed", 0.75),
                ("communication-blackout", 1.0),
            ):
                row = _audit_condition(
                    episode.public_spec,
                    catalogue,
                    candidates,
                    fraction,
                    profile=profile,
                )
                row["candidate_seed"] = 2026072602 + fleet_size * 100 + seed_index
                fleet_rows.append(row)
        rows[str(fleet_size)] = fleet_rows
    return {
        "schema": "md-qd-swarm.qd-execution-pressure.v1",
        "formal": False,
        "formal_blocker": "CPU route replay is not native N3/N4/N5 evidence",
        "scenario_hash": scenario.scenario_hash,
        "catalogue_hash": catalogue.content_hash,
        "candidate_count": candidate_count,
        "seed_count": seed_count,
        "completion_fractions": list(fractions),
        "asymmetric_execution_profiles": [
            "staggered",
            "single-agent-survivor",
            "low-altitude-suppressed",
            "high-altitude-suppressed",
            "communication-blackout",
        ],
        "fleets": rows,
    }


def main() -> int:
    args = _parser().parse_args()
    payload = run_pressure(
        candidate_count=args.candidate_count,
        seed_count=args.seed_count,
        fractions=tuple(args.completion_fractions),
    )
    digest = write_json_atomic(args.output, payload)
    print(json.dumps({"output": str(args.output), "sha256": digest}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
