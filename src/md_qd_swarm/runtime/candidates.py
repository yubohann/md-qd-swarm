"""Target-free, fixed-budget generation of complete multi-agent route candidates."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterable
from dataclasses import dataclass

from ..contracts import MethodSpec, PublicEpisodeSpec, ViewPose
from ..method.qdr import ArchiveEntry, RouteCandidate
from ..route_cooperation import audit_route_cooperation
from ..scene.catalogue import SceneCatalogue


@dataclass(frozen=True, slots=True)
class CandidateGenerationBudget:
    candidate_count: int = 32
    minimum_waypoints_per_agent: int = 2
    maximum_waypoints_per_agent: int = 5
    archive_parent_fraction: float = 0.5
    maximum_attempt_multiplier: int = 80
    route_policy: str = "diverse"

    def __post_init__(self) -> None:
        for name in (
            "candidate_count",
            "minimum_waypoints_per_agent",
            "maximum_waypoints_per_agent",
            "maximum_attempt_multiplier",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.minimum_waypoints_per_agent > self.maximum_waypoints_per_agent:
            raise ValueError("candidate waypoint bounds are inverted")
        if not 0.0 <= float(self.archive_parent_fraction) <= 1.0:
            raise ValueError("archive_parent_fraction must be in [0, 1]")
        if self.route_policy not in {
            "diverse",
            "independent-3d-coverage",
            "cooperative-region-frontier",
            "fov-aware-region-allocation",
            "communication-rendezvous-safety",
        }:
            raise ValueError("unsupported route_policy")

    @classmethod
    def from_method(cls, method: MethodSpec) -> CandidateGenerationBudget:
        return cls(
            candidate_count=method.candidate_budget,
            archive_parent_fraction=method.archive_parent_fraction,
        )


@dataclass(frozen=True, slots=True)
class CandidateGenerationReport:
    """Auditable fixed-budget output shared by methods and comparators."""

    candidates: tuple[RouteCandidate, ...]
    attempt_count: int
    maximum_attempts: int
    seed: int
    route_policy: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "candidates", tuple(self.candidates))
        if not self.candidates:
            raise ValueError("candidate generation report cannot be empty")
        for name in ("attempt_count", "maximum_attempts", "seed"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.attempt_count > self.maximum_attempts:
            raise ValueError("candidate attempts exceed the fixed maximum")
        if not self.route_policy:
            raise ValueError("candidate report requires a route policy")

    @property
    def candidate_bundle_sha256(self) -> str:
        payload = {
            "candidate_digests": [candidate.digest() for candidate in self.candidates],
            "attempt_count": self.attempt_count,
            "maximum_attempts": self.maximum_attempts,
            "seed": self.seed,
            "route_policy": self.route_policy,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()


def _route_cost_s(
    episode: PublicEpisodeSpec,
    catalogue: SceneCatalogue,
    routes: tuple[tuple[str, ...], ...],
    headings: tuple[tuple[float, ...], ...],
) -> float:
    pose_map = {pose.pose_id: pose for pose in catalogue.legal_viewposes()}
    makespan = 0.0
    for start_id, route, route_headings in zip(
        episode.agent_start_pose_ids, routes, headings, strict=True
    ):
        current = pose_map[start_id]
        current_heading = current.heading_deg
        duration = 0.0
        for pose_id, heading in zip(route, route_headings, strict=True):
            waypoint = pose_map[pose_id]
            duration += current.position.distance(waypoint.position) / 5.0
            duration += abs((heading - current_heading + 180.0) % 360.0 - 180.0) / 90.0
            duration += 1.0
            current = waypoint
            current_heading = heading
        duration += abs(
            (pose_map[start_id].heading_deg - current_heading + 180.0) % 360.0 - 180.0
        ) / 90.0
        duration += current.position.distance(pose_map[start_id].position) / 5.0
        makespan = max(makespan, duration)
    return makespan


def _descriptor(
    catalogue: SceneCatalogue,
    routes: tuple[tuple[str, ...], ...],
    _communication_events: tuple[tuple[str, ...], ...],
) -> tuple[float, float, float]:
    pose_map = {pose.pose_id: pose for pose in catalogue.legal_viewposes()}
    commanded = [pose_map[pose_id] for route in routes for pose_id in route]
    lower = catalogue.bounds_min
    upper = catalogue.bounds_max
    spans = (
        upper.x - lower.x,
        upper.y - lower.y,
        upper.z - lower.z,
    )
    coordinates = (
        tuple(pose.position.x for pose in commanded),
        tuple(pose.position.y for pose in commanded),
        tuple(pose.position.z for pose in commanded),
    )
    minima = (lower.x, lower.y, lower.z)
    # These planned public-geometry proxies share the macro x/y/z semantics
    # with receipt-grounded applied poses.  Packet outcomes remain policy costs,
    # not an axis of spatial behavioral diversity.
    return tuple(
        sum((value - minimum) / span for value in values) / len(values)
        for values, minimum, span in zip(coordinates, minima, spans, strict=True)
    )  # type: ignore[return-value]


def _candidate_id(seed: int, index: int, routes: tuple[tuple[str, ...], ...]) -> str:
    payload = repr((seed, index, routes)).encode()
    return f"route-{index:04d}-{hashlib.sha256(payload).hexdigest()[:10]}"


def _fresh_routes(
    *,
    index: int,
    episode: PublicEpisodeSpec,
    catalogue: SceneCatalogue,
    budget: CandidateGenerationBudget,
    rng: random.Random,
) -> tuple[tuple[str, ...], ...]:
    poses = tuple(catalogue.legal_viewposes())
    starts = set(episode.agent_start_pose_ids)
    available = tuple(pose for pose in poses if pose.pose_id not in starts)
    regions = tuple(sorted({pose.region for pose in available}))
    bands = tuple(sorted({pose.altitude_band for pose in available}))
    if len(available) < episode.fleet_size * budget.minimum_waypoints_per_agent:
        raise ValueError("public ViewPose catalogue is too small for the fleet candidate budget")
    routes: list[tuple[str, ...]] = []
    globally_used: set[str] = set()
    pose_map = {pose.pose_id: pose for pose in poses}
    flight_centre = (
        (catalogue.bounds_min.x + catalogue.bounds_max.x) / 2.0,
        (catalogue.bounds_min.y + catalogue.bounds_max.y) / 2.0,
        (catalogue.bounds_min.z + catalogue.bounds_max.z) / 2.0,
    )
    for agent_index in range(episode.fleet_size):
        count_span = budget.maximum_waypoints_per_agent - budget.minimum_waypoints_per_agent + 1
        waypoint_count = budget.minimum_waypoints_per_agent + (
            index + 2 * agent_index
        ) % count_span
        start = pose_map[episode.agent_start_pose_ids[agent_index]]
        region_order = tuple(
            sorted(
                regions,
                key=lambda region: min(
                    start.position.distance(pose.position)
                    for pose in available
                    if pose.region == region
                ),
            )
        )
        if budget.route_policy == "independent-3d-coverage":
            # The lower-bound baseline gives each vehicle an independent sweep
            # anchor.  It deliberately does not use the rendezvous constraint.
            primary_region = region_order[(index + agent_index) % len(region_order)]
        elif budget.route_policy in {
            "cooperative-region-frontier",
            "fov-aware-region-allocation",
            "communication-rendezvous-safety",
        }:
            # Planned primary baseline candidates receive stable, disjoint
            # region roles. Native online allocation, communication, and safety
            # receipts are still required before any baseline is called strong.
            primary_region = region_order[agent_index % len(region_order)]
        else:
            primary_region = region_order[(index // 3 + agent_index) % len(region_order)]
        route_family = index % 4
        if budget.route_policy == "fov-aware-region-allocation":
            route_family = 3
        if route_family == 0:
            family_bands = bands[: max(1, (len(bands) + 1) // 2)]
        elif route_family == 2:
            family_bands = bands[len(bands) // 2 :]
        else:
            family_bands = bands
        preferred_bands = tuple(
            family_bands[
                (index + agent_index + step * (agent_index + 1))
                % len(family_bands)
            ]
            for step in range(waypoint_count)
        )
        route: list[str] = []
        for step, preferred_band in enumerate(preferred_bands):
            previous = start if not route else pose_map[route[-1]]
            primary_index = region_order.index(primary_region)
            secondary_region = (
                region_order[(primary_index + 1 + route_family) % len(region_order)]
                if budget.route_policy == "diverse" and route_family in (1, 3)
                else primary_region
            )
            viable = [
                pose
                for pose in available
                if pose.pose_id not in globally_used
                and pose.pose_id not in route
                and pose.altitude_band == preferred_band
                and pose.region in (primary_region, secondary_region)
                and catalogue.line_of_sight_clear(previous.position, pose.position)
            ]
            if not viable:
                viable = [
                    pose
                    for pose in available
                    if pose.pose_id not in globally_used
                    and pose.pose_id not in route
                    and catalogue.line_of_sight_clear(previous.position, pose.position)
                ]
            if not viable:
                raise ValueError("candidate generation exhausted unique public ViewPoses")
            if (
                budget.route_policy == "communication-rendezvous-safety"
                and step == waypoint_count - 1
            ):
                ranked = sorted(
                    viable,
                    key=lambda pose: (
                        (pose.position.x - flight_centre[0]) ** 2
                        + (pose.position.y - flight_centre[1]) ** 2
                        + (pose.position.z - flight_centre[2]) ** 2,
                        previous.position.distance(pose.position),
                        pose.pose_id,
                    ),
                )
            elif budget.route_policy == "fov-aware-region-allocation":
                ranked = sorted(
                    viable,
                    key=lambda pose: (
                        -sum(
                            pose.visible_from(
                                site.center,
                                episode,
                                heading_deg=pose.heading_deg,
                            )
                            for site in catalogue.support_sites
                        ),
                        previous.position.distance(pose.position),
                        pose.pose_id,
                    ),
                )
            else:
                ranked = sorted(
                    viable,
                    key=lambda pose: (
                        previous.position.distance(pose.position),
                        pose.pose_id,
                    ),
                )
            # A three-nearest-neighbour cycle produced only 25 unique routes
            # for a 32-candidate single-UAV pool.  Draw from a bounded public
            # geometry neighbourhood so the fixed seed remains reproducible
            # while route diversity is not an artefact of display IDs.
            window = min(len(ranked), 12)
            chosen = ranked[
                (rng.randrange(window) + index + agent_index + step) % window
            ]
            route.append(chosen.pose_id)
            globally_used.add(chosen.pose_id)
            previous = chosen
        # A route is a closed action chain: the return leg is part of the
        # public geometry and must be legal before it reaches N3 admission.
        if not catalogue.line_of_sight_clear(
            pose_map[route[-1]].position, start.position
        ):
            # Give the caller another deterministic proposal rather than
            # manufacturing a route that will always be rejected downstream.
            raise ValueError("public route has no clear return leg")
        routes.append(tuple(route))
    return tuple(routes)


def _mutated_routes(
    parent: ArchiveEntry,
    *,
    episode: PublicEpisodeSpec,
    catalogue: SceneCatalogue,
    rng: random.Random,
) -> tuple[tuple[str, ...], ...] | None:
    parent_routes = parent.candidate.agent_route_pose_ids
    if len(parent_routes) != episode.fleet_size:
        return None
    pose_map = {pose.pose_id: pose for pose in catalogue.legal_viewposes()}
    if any(pose_id not in pose_map for route in parent_routes for pose_id in route):
        return None
    routes = [list(route) for route in parent_routes]
    globally_used = {pose_id for route in routes for pose_id in route}
    agent_index = rng.randrange(len(routes))
    waypoint_index = rng.randrange(len(routes[agent_index]))
    original = pose_map[routes[agent_index][waypoint_index]]
    alternatives = [
        pose
        for pose in pose_map.values()
        if pose.pose_id not in globally_used
        and (pose.region != original.region or pose.altitude_band != original.altitude_band)
    ]
    if not alternatives:
        return None
    routes[agent_index][waypoint_index] = rng.choice(alternatives).pose_id
    return tuple(tuple(route) for route in routes)


def _materialize(
    *,
    seed: int,
    index: int,
    episode: PublicEpisodeSpec,
    catalogue: SceneCatalogue,
    routes: tuple[tuple[str, ...], ...],
    route_policy: str = "diverse",
) -> RouteCandidate | None:
    pose_map: dict[str, ViewPose] = {
        pose.pose_id: pose for pose in catalogue.legal_viewposes()
    }
    headings = tuple(
        tuple(pose_map[pose_id].heading_deg for pose_id in route) for route in routes
    )
    for start_id, route in zip(episode.agent_start_pose_ids, routes, strict=True):
        chain = (start_id, *route, start_id)
        if any(
            not catalogue.line_of_sight_clear(
                pose_map[first].position, pose_map[second].position
            )
            for first, second in zip(chain[:-1], chain[1:], strict=True)
            if first != second
        ):
            return None
    expected_cost_s = _route_cost_s(episode, catalogue, routes, headings)
    if expected_cost_s > episode.time_budget_s:
        return None
    cooperation = audit_route_cooperation(episode, catalogue, routes)
    if not cooperation.geometry_preflight_admitted:
        return None
    region_subtasks = tuple(
        "+".join(sorted({pose_map[pose_id].region for pose_id in route})) for route in routes
    )
    # These are planned exchange opportunities. Native packet traces, not this
    # label, decide whether communication and retasking actually occurred.
    communication_events = (
        tuple(() for _route in routes)
        if episode.fleet_size == 1 or route_policy == "independent-3d-coverage"
        else tuple((route[-1],) for route in routes)
    )
    return RouteCandidate(
        candidate_id=_candidate_id(seed, index, routes),
        expected_cost_s=expected_cost_s,
        descriptor=_descriptor(catalogue, routes, communication_events),
        agent_route_pose_ids=routes,
        agent_route_headings_deg=headings,
        agent_region_subtask_ids=region_subtasks,
        agent_communication_pose_ids=communication_events,
    )


def generate_route_candidate_batch(
    *,
    episode: PublicEpisodeSpec,
    catalogue: SceneCatalogue,
    seed: int,
    budget: CandidateGenerationBudget | None = None,
    qd_enabled: bool,
    archive_entries: Iterable[ArchiveEntry] = (),
    route_policy: str | None = None,
) -> CandidateGenerationReport:
    """Generate exactly the pre-registered candidate count and budget receipt.

    QD arms spend a fixed fraction of the same attempt/count budget mutating
    receipt-backed elites. Non-QD arms spend those slots on fresh proposals.
    Neither path receives targets, target IDs, witnesses, N2, or evaluator loss
    sets.
    """
    if budget is None:
        budget = CandidateGenerationBudget()
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("candidate seed must be a non-negative integer")
    if not isinstance(qd_enabled, bool):
        raise ValueError("qd_enabled must be boolean")
    if route_policy is not None:
        budget = CandidateGenerationBudget(
            candidate_count=budget.candidate_count,
            minimum_waypoints_per_agent=budget.minimum_waypoints_per_agent,
            maximum_waypoints_per_agent=budget.maximum_waypoints_per_agent,
            archive_parent_fraction=budget.archive_parent_fraction,
            maximum_attempt_multiplier=budget.maximum_attempt_multiplier,
            route_policy=route_policy,
        )
    parents = tuple(archive_entries)
    rng = random.Random(seed)
    desired_parent_count = (
        round(budget.candidate_count * budget.archive_parent_fraction)
        if qd_enabled and parents
        else 0
    )
    accepted: list[RouteCandidate] = []
    # QD receives archive parents as mutation material, not as reusable next
    # actions.  Pre-seeding the pool identity set prevents a fresh proposal
    # from accidentally reproducing an episode-1 parent unchanged and making
    # an alleged online update behaviorally inert.
    digests: set[str] = {parent.candidate_digest for parent in parents} if qd_enabled else set()
    attempts = 0
    maximum_attempts = budget.candidate_count * budget.maximum_attempt_multiplier
    while len(accepted) < budget.candidate_count and attempts < maximum_attempts:
        use_parent = len(accepted) < desired_parent_count and bool(parents)
        routes = (
            _mutated_routes(
                parents[attempts % len(parents)],
                episode=episode,
                catalogue=catalogue,
                rng=rng,
            )
            if use_parent
            else None
        )
        if routes is None:
            try:
                routes = _fresh_routes(
                    index=attempts,
                    episode=episode,
                    catalogue=catalogue,
                    budget=budget,
                    rng=rng,
                )
            except ValueError:
                attempts += 1
                continue
        candidate = _materialize(
            seed=seed,
            index=attempts,
            episode=episode,
            catalogue=catalogue,
            routes=routes,
            route_policy=budget.route_policy,
        )
        attempts += 1
        if candidate is None or candidate.digest() in digests:
            continue
        accepted.append(candidate)
        digests.add(candidate.digest())
    if len(accepted) != budget.candidate_count:
        raise ValueError(
            "fixed candidate budget cannot be satisfied by non-duplicated public routes"
        )
    return CandidateGenerationReport(
        tuple(accepted),
        attempts,
        maximum_attempts,
        seed,
        budget.route_policy,
    )


def generate_route_candidates(
    *,
    episode: PublicEpisodeSpec,
    catalogue: SceneCatalogue,
    seed: int,
    budget: CandidateGenerationBudget | None = None,
    qd_enabled: bool,
    archive_entries: Iterable[ArchiveEntry] = (),
    route_policy: str | None = None,
) -> tuple[RouteCandidate, ...]:
    """Compatibility wrapper returning the fixed candidate tuple."""
    return generate_route_candidate_batch(
        episode=episode,
        catalogue=catalogue,
        seed=seed,
        budget=budget,
        qd_enabled=qd_enabled,
        archive_entries=archive_entries,
        route_policy=route_policy,
    ).candidates


def generate_method_candidates(
    *,
    method: MethodSpec,
    episode: PublicEpisodeSpec,
    catalogue: SceneCatalogue,
    seed: int,
    archive_entries: Iterable[ArchiveEntry] = (),
) -> tuple[RouteCandidate, ...]:
    if method.episode_public_hash != episode.public_hash:
        raise ValueError("MethodSpec is not bound to the public episode")
    return generate_route_candidates(
        episode=episode,
        catalogue=catalogue,
        seed=seed,
        budget=CandidateGenerationBudget.from_method(method),
        qd_enabled=method.factor_arm.startswith("Q1"),
        archive_entries=archive_entries,
    )
