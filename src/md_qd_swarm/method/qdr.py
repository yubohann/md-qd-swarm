"""A CPU-testable contextual online QD+RL mechanism.

The method sees the public episode contract and physical observations only.
Target truth, reachability evidence, and evaluator loss sets stay outside this
package.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass

from ..contracts import MethodSpec, PublicEpisodeSpec, PublicScenarioSpec
from ..runtime.receipts import ActionProposal, PublicActionOutcome

ROUTE_CANDIDATE_REPRESENTATION_VERSION = "route-candidate-v1"


@dataclass(frozen=True, slots=True)
class PublicContext:
    episode_public_hash: str
    scenario_public_hash: str
    fleet_size: int
    agent_start_pose_ids: tuple[str, ...]
    recognition_range_m: float
    camera_pitch_deg: float
    camera_horizontal_fov_deg: float
    camera_vertical_fov_deg: float
    communication: str
    confirmation_frames: int
    fleet_profile: str
    communication_bandwidth_kbps: float
    communication_latency_ms: float
    communication_packet_loss_rate: float
    communication_range_m: float
    controller_version: str
    guard_version: str
    remaining_budget_s: float
    belief_entropy: float
    safety_margin: float
    map_staleness_s: float = 0.0

    def __post_init__(self) -> None:
        for name in ("remaining_budget_s", "belief_entropy", "safety_margin", "map_staleness_s"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, value)
        if self.remaining_budget_s < 0.0 or self.map_staleness_s < 0.0:
            raise ValueError("remaining budget and map staleness must be non-negative")
        if not 0.0 <= self.belief_entropy <= 1.0:
            raise ValueError("belief_entropy must be in [0, 1]")
        if not 0.0 <= self.safety_margin <= 1.0:
            raise ValueError("safety_margin must be in [0, 1]")

    @classmethod
    def from_episode(
        cls,
        episode: PublicEpisodeSpec,
        remaining_budget_s: float,
        belief_entropy: float,
        safety_margin: float,
        *,
        map_staleness_s: float = 0.0,
    ) -> PublicContext:
        return cls(
            episode_public_hash=episode.public_hash,
            scenario_public_hash=episode.scenario_public_hash,
            fleet_size=episode.fleet_size,
            agent_start_pose_ids=episode.agent_start_pose_ids,
            recognition_range_m=episode.recognition_range_m,
            camera_pitch_deg=episode.camera_pitch_deg,
            camera_horizontal_fov_deg=episode.camera_horizontal_fov_deg,
            camera_vertical_fov_deg=episode.camera_vertical_fov_deg,
            communication=episode.communication,
            confirmation_frames=episode.confirmation_frames,
            fleet_profile=episode.fleet_profile,
            communication_bandwidth_kbps=float(episode.communication_bandwidth_kbps),
            communication_latency_ms=float(episode.communication_latency_ms),
            communication_packet_loss_rate=float(episode.communication_packet_loss_rate),
            communication_range_m=float(episode.communication_range_m),
            controller_version=episode.controller_version,
            guard_version=episode.guard_version,
            remaining_budget_s=remaining_budget_s,
            belief_entropy=belief_entropy,
            safety_margin=safety_margin,
            map_staleness_s=map_staleness_s,
        )

    def validate_against(self, episode: PublicEpisodeSpec) -> None:
        expected = PublicContext.from_episode(
            episode,
            self.remaining_budget_s,
            self.belief_entropy,
            self.safety_margin,
            map_staleness_s=self.map_staleness_s,
        )
        dynamic = {"remaining_budget_s", "belief_entropy", "safety_margin", "map_staleness_s"}
        for name, value in asdict(self).items():
            if name not in dynamic and value != getattr(expected, name):
                raise ValueError(f"public context field {name} contradicts EpisodeSpec")
        if self.remaining_budget_s > episode.time_budget_s:
            raise ValueError("remaining_budget_s exceeds the episode budget")

    def digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class RouteCandidate:
    candidate_id: str
    expected_cost_s: float
    descriptor: tuple[float, float, float]
    agent_route_pose_ids: tuple[tuple[str, ...], ...]
    agent_route_headings_deg: tuple[tuple[float, ...], ...]
    representation_version: str = ROUTE_CANDIDATE_REPRESENTATION_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("candidate_id must be non-empty")
        if (
            not isinstance(self.representation_version, str)
            or not self.representation_version.strip()
        ):
            raise ValueError("representation_version must be non-empty")
        expected_cost_s = float(self.expected_cost_s)
        if not math.isfinite(expected_cost_s) or expected_cost_s < 0.0:
            raise ValueError("expected_cost_s must be finite and non-negative")
        if len(self.descriptor) != 3 or any(
            not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0
            for value in self.descriptor
        ):
            raise ValueError("descriptor must contain three finite values in [0, 1]")
        if not self.agent_route_pose_ids or any(not route for route in self.agent_route_pose_ids):
            raise ValueError("each agent requires a non-empty route")
        if len(self.agent_route_headings_deg) != len(self.agent_route_pose_ids):
            raise ValueError("each agent route requires one heading chain")
        for route, headings in zip(
            self.agent_route_pose_ids, self.agent_route_headings_deg, strict=True
        ):
            if len(headings) != len(route):
                raise ValueError("each waypoint needs one heading command")
            if any(not isinstance(pose_id, str) or not pose_id.strip() for pose_id in route):
                raise ValueError("route pose IDs must be non-empty")
            if any(not math.isfinite(float(heading)) for heading in headings):
                raise ValueError("route headings must be finite")
        object.__setattr__(self, "expected_cost_s", expected_cost_s)
        object.__setattr__(self, "descriptor", tuple(float(value) for value in self.descriptor))
        object.__setattr__(
            self,
            "agent_route_pose_ids",
            tuple(tuple(route) for route in self.agent_route_pose_ids),
        )
        object.__setattr__(
            self,
            "agent_route_headings_deg",
            tuple(
                tuple(float(heading) for heading in headings)
                for headings in self.agent_route_headings_deg
            ),
        )

    @property
    def route_pose_ids(self) -> tuple[str, ...]:
        return tuple(pose_id for route in self.agent_route_pose_ids for pose_id in route)

    def digest(self) -> str:
        """Bind learning state to route geometry, not a reusable display ID."""
        payload = {
            "representation_version": self.representation_version,
            "expected_cost_s": self.expected_cost_s,
            "descriptor": self.descriptor,
            "agent_route_pose_ids": self.agent_route_pose_ids,
            "agent_route_headings_deg": self.agent_route_headings_deg,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class RealizedDescriptor:
    confirmation_fraction: float
    frustum_exposure_fraction: float
    communication_load_fraction: float

    def as_tuple(self) -> tuple[float, float, float]:
        return (
            self.confirmation_fraction,
            self.frustum_exposure_fraction,
            self.communication_load_fraction,
        )


@dataclass(frozen=True, slots=True)
class ArchiveEntry:
    proposal: ActionProposal
    realized: RealizedDescriptor
    score: float
    candidate_digest: str
    representation_version: str


@dataclass(frozen=True, slots=True)
class _PendingSelection:
    context_cell: tuple[int, ...]
    candidate_digest: str
    representation_version: str


class ContextualOnlineQDRL:
    """Select routes and update context-bound archive/value state from receipts."""

    def __init__(
        self,
        scenario: PublicScenarioSpec,
        episode: PublicEpisodeSpec,
        method: MethodSpec,
    ) -> None:
        if not isinstance(scenario, PublicScenarioSpec) or not isinstance(
            episode, PublicEpisodeSpec
        ):
            raise TypeError("method construction requires public spec projections")
        if episode.scenario_public_hash != scenario.public_hash:
            raise ValueError("public EpisodeSpec is not bound to public ScenarioSpec")
        if not isinstance(method, MethodSpec):
            raise TypeError("method construction requires a MethodSpec")
        if method.episode_public_hash != episode.public_hash:
            raise ValueError("MethodSpec is not bound to public EpisodeSpec")
        self.scenario_public_hash = scenario.public_hash
        self.episode_public_hash = episode.public_hash
        self.method_hash = method.method_hash
        self._episode = episode
        self._target_count = scenario.target_count
        self._communication_bandwidth_kbps = float(episode.communication_bandwidth_kbps)
        self.factor_arm = method.factor_arm
        self.descriptor_bins = method.descriptor_bins
        self.context_bins = method.context_bins
        self._archive: dict[tuple[str | int, ...], ArchiveEntry] = {}
        self._value: dict[tuple[tuple[int, ...], str], float] = {}
        self._pending: dict[str, _PendingSelection] = {}
        self._step = 0

    @property
    def qd_enabled(self) -> bool:
        return self.factor_arm.startswith("Q1")

    @property
    def rl_enabled(self) -> bool:
        return self.factor_arm.endswith("R1")

    @property
    def archive(self) -> dict[tuple[str | int, ...], ArchiveEntry]:
        return dict(self._archive)

    @property
    def value_estimates(self) -> dict[tuple[tuple[int, ...], str], float]:
        return dict(self._value)

    def _cell(self, descriptor: tuple[float, float, float]) -> tuple[int, int, int]:
        indices = tuple(
            max(
                0,
                min(
                    self.descriptor_bins - 1,
                    int(max(0.0, min(0.999999, value)) * self.descriptor_bins),
                ),
            )
            for value in descriptor
        )
        return indices[0], indices[1], indices[2]

    def _context_cell(self, context: PublicContext) -> tuple[int, ...]:
        episode_budget = max(self._episode.time_budget_s, 1.0)
        return tuple(
            max(0, min(self.context_bins - 1, int(value * self.context_bins)))
            for value in (
                min(0.999999, context.remaining_budget_s / episode_budget),
                min(0.999999, context.belief_entropy),
                min(0.999999, context.safety_margin),
                min(0.999999, context.map_staleness_s / episode_budget),
            )
        )

    def select(
        self, context: PublicContext, candidates: tuple[RouteCandidate, ...]
    ) -> ActionProposal:
        context.validate_against(self._episode)
        feasible = tuple(
            item for item in candidates if item.expected_cost_s <= context.remaining_budget_s
        )
        if not feasible:
            raise ValueError("no route candidate fits the remaining budget")
        context_hash = context.digest()
        context_cell = self._context_cell(context)

        def score(item: RouteCandidate) -> float:
            baseline = -item.expected_cost_s / max(context.remaining_budget_s, 1.0)
            qd_score = 0.0
            if self.qd_enabled:
                cell = self._cell(item.descriptor)
                archive_key = (item.representation_version, *context_cell, *cell)
                qd_score = (1.0 if archive_key not in self._archive else 0.0) + 0.05 * sum(
                    item.descriptor
                )
            rl_score = (
                self._value.get((context_cell, item.digest()), 0.0)
                if self.rl_enabled
                else 0.0
            )
            return baseline + qd_score + rl_score

        ranked = sorted(feasible, key=lambda item: (score(item), item.candidate_id), reverse=True)
        selected = ranked[0]
        if len(selected.agent_route_pose_ids) != context.fleet_size:
            raise ValueError("multi-agent candidate must contain one route per fleet member")
        self._step += 1
        proposal = ActionProposal(
            action_id=f"{self._step:06d}-{selected.candidate_id}",
            episode_public_hash=self.episode_public_hash,
            method_hash=self.method_hash,
            context_hash=context_hash,
            # The runtime independently recomputes feasibility, but the method
            # may only request the budget attached to the selected candidate.
            # Giving every action the entire remaining episode made understated
            # candidate costs impossible to detect at the N3 boundary.
            action_budget_s=selected.expected_cost_s,
            descriptor=selected.descriptor,
            agent_route_pose_ids=selected.agent_route_pose_ids,
            agent_route_headings_deg=selected.agent_route_headings_deg,
        )
        self._pending[proposal.digest()] = _PendingSelection(
            context_cell,
            selected.digest(),
            selected.representation_version,
        )
        return proposal

    def update_from_outcome(
        self,
        proposal: ActionProposal,
        outcome: PublicActionOutcome,
    ) -> RealizedDescriptor:
        if proposal.episode_public_hash != self.episode_public_hash:
            raise ValueError("proposal belongs to another public episode")
        if outcome.episode_public_hash != self.episode_public_hash:
            raise ValueError("outcome belongs to another public episode")
        if proposal.method_hash != self.method_hash or outcome.method_hash != self.method_hash:
            raise ValueError("proposal or outcome belongs to another MethodSpec")
        if outcome.proposal_digest != proposal.digest():
            raise ValueError("outcome does not match the selected proposal")
        pending = self._pending.get(proposal.digest())
        if pending is None:
            raise ValueError("proposal was not selected by this method or was already updated")
        if outcome.inside_frustum_count > self._target_count:
            raise ValueError("outcome count exceeds the public scenario target count")
        confirmation_fraction = outcome.semantic_depth_confirmed_count / self._target_count
        realized = RealizedDescriptor(
            confirmation_fraction,
            min(1.0, outcome.inside_frustum_count / self._target_count),
            min(
                1.0,
                outcome.communication_bytes
                / max(
                    1.0,
                    (self._communication_bandwidth_kbps * 1000.0 / 8.0)
                    * max(outcome.elapsed_s, 1.0),
                ),
            ),
        )
        cell = self._cell(realized.as_tuple())
        archive_key = (pending.representation_version, *pending.context_cell, *cell)
        score = confirmation_fraction - 0.05 * realized.communication_load_fraction
        incumbent = self._archive.get(archive_key)
        if self.qd_enabled and (incumbent is None or score > incumbent.score):
            self._archive[archive_key] = ArchiveEntry(
                proposal,
                realized,
                score,
                pending.candidate_digest,
                pending.representation_version,
            )
        if self.rl_enabled:
            value_key = (pending.context_cell, pending.candidate_digest)
            self._value[value_key] = 0.8 * self._value.get(value_key, 0.0) + 0.2 * score
        del self._pending[proposal.digest()]
        return realized
