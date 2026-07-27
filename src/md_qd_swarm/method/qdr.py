"""A CPU-testable contextual online QD+RL mechanism.

The method sees the public episode contract and physical observations only.
Target truth, reachability evidence, and evaluator loss sets stay outside this
package.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..contracts import MethodSpec, PublicEpisodeSpec, PublicScenarioSpec
from ..public_progress import PublicSearchProgress
from ..runtime.receipts import ActionProposal, PublicActionOutcome

# Descriptor coordinates are normalized macro x/y/z trajectory locations.  The
# earlier radial/altitude/communication representation could not distinguish
# opposite horizontal expansions, so its archive cells were not valid evidence
# of spatial QD.
ROUTE_CANDIDATE_REPRESENTATION_VERSION = "route-candidate-v2"

# These are public, target-free route roles. An archive never feeds old
# temporary ViewPose IDs or target coordinates back to the current local-map
# emitter; it only emits abstract behaviour families.
ONLINE_QD_FAMILIES: tuple[str, ...] = (
    "information",
    "near",
    "far",
    "low",
    "high",
    "spatial-spread",
    "relay",
    "vertical-complement",
    "east",
    "west",
    "north",
    "south",
)


@dataclass(frozen=True, slots=True)
class RealizedArchiveFeedback:
    """A public, temporary-pose-free archive summary for the next emitter call.

    ``explore-complement`` is deliberately used for a one-off sample.  It can
    alter the candidate pool to preserve diversity, but cannot turn a lucky
    receipt into an exploit preference.  ``exploit`` requires repeated support
    and a lower-confidence quality estimate computed in the method process.
    """

    family: str
    mode: str
    quality_lcb: float
    support_count: int
    age_steps: int
    realized_descriptor: tuple[float, float, float]

    def __post_init__(self) -> None:
        if self.family not in ONLINE_QD_FAMILIES:
            raise ValueError("archive feedback family is unsupported")
        if self.mode not in {"explore-complement", "exploit"}:
            raise ValueError("archive feedback mode is unsupported")
        quality = float(self.quality_lcb)
        if not math.isfinite(quality) or not 0.0 <= quality <= 1.0:
            raise ValueError("archive feedback quality_lcb must be in [0, 1]")
        if (
            not isinstance(self.support_count, int)
            or isinstance(self.support_count, bool)
            or self.support_count < 1
        ):
            raise ValueError("archive feedback support_count must be positive")
        if (
            not isinstance(self.age_steps, int)
            or isinstance(self.age_steps, bool)
            or self.age_steps < 0
        ):
            raise ValueError("archive feedback age_steps must be non-negative")
        descriptor = tuple(float(value) for value in self.realized_descriptor)
        if len(descriptor) != 3 or any(
            not math.isfinite(value) or not 0.0 <= value <= 1.0
            for value in descriptor
        ):
            raise ValueError("archive feedback requires a normalized descriptor")
        object.__setattr__(self, "quality_lcb", quality)
        object.__setattr__(self, "realized_descriptor", descriptor)


def realized_archive_feedback_digest(
    feedback: tuple[RealizedArchiveFeedback, ...],
) -> str:
    """Content-address the public feedback that conditions an emitter."""

    payload = [asdict(item) for item in feedback]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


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
    visibility_profile: str
    minimum_rgb_contrast: float
    remaining_budget_s: float
    belief_entropy: float
    safety_margin: float
    map_staleness_s: float = 0.0
    visited_spatial_histogram: tuple[float, ...] = (0.0,) * 64
    visited_altitude_histogram: tuple[float, ...] = (0.0,) * 4
    cumulative_spatial_coverage_fraction: float = 0.0
    cumulative_vertical_coverage_fraction: float = 0.0
    cumulative_duplicate_coverage_fraction: float = 0.0
    anonymous_confirmed_track_count: int = 0
    active_fleet_fraction: float = 1.0
    horizon_fraction: float = 0.0
    elapsed_budget_fraction: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "agent_start_pose_ids", tuple(self.agent_start_pose_ids))
        progress = PublicSearchProgress(
            visited_spatial_histogram=self.visited_spatial_histogram,
            visited_altitude_histogram=self.visited_altitude_histogram,
            cumulative_spatial_coverage_fraction=self.cumulative_spatial_coverage_fraction,
            cumulative_vertical_coverage_fraction=self.cumulative_vertical_coverage_fraction,
            cumulative_duplicate_coverage_fraction=self.cumulative_duplicate_coverage_fraction,
            anonymous_confirmed_track_count=self.anonymous_confirmed_track_count,
            active_fleet_fraction=self.active_fleet_fraction,
            horizon_fraction=self.horizon_fraction,
            elapsed_budget_fraction=self.elapsed_budget_fraction,
        )
        for name, value in asdict(progress).items():
            object.__setattr__(self, name, value)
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
        search_progress: PublicSearchProgress | None = None,
    ) -> PublicContext:
        progress = search_progress or PublicSearchProgress()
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
            visibility_profile=episode.visibility_profile,
            minimum_rgb_contrast=episode.minimum_rgb_contrast,
            remaining_budget_s=remaining_budget_s,
            belief_entropy=belief_entropy,
            safety_margin=safety_margin,
            map_staleness_s=map_staleness_s,
            **asdict(progress),
        )

    def validate_against(self, episode: PublicEpisodeSpec) -> None:
        expected = PublicContext.from_episode(
            episode,
            self.remaining_budget_s,
            self.belief_entropy,
            self.safety_margin,
            map_staleness_s=self.map_staleness_s,
            search_progress=PublicSearchProgress(
                visited_spatial_histogram=self.visited_spatial_histogram,
                visited_altitude_histogram=self.visited_altitude_histogram,
                cumulative_spatial_coverage_fraction=(self.cumulative_spatial_coverage_fraction),
                cumulative_vertical_coverage_fraction=(self.cumulative_vertical_coverage_fraction),
                cumulative_duplicate_coverage_fraction=(
                    self.cumulative_duplicate_coverage_fraction
                ),
                anonymous_confirmed_track_count=self.anonymous_confirmed_track_count,
                active_fleet_fraction=self.active_fleet_fraction,
                horizon_fraction=self.horizon_fraction,
                elapsed_budget_fraction=self.elapsed_budget_fraction,
            ),
        )
        dynamic = {
            "remaining_budget_s",
            "belief_entropy",
            "safety_margin",
            "map_staleness_s",
            "visited_spatial_histogram",
            "visited_altitude_histogram",
            "cumulative_spatial_coverage_fraction",
            "cumulative_vertical_coverage_fraction",
            "cumulative_duplicate_coverage_fraction",
            "anonymous_confirmed_track_count",
            "active_fleet_fraction",
            "horizon_fraction",
            "elapsed_budget_fraction",
        }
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
    agent_region_subtask_ids: tuple[str, ...] = ()
    agent_communication_pose_ids: tuple[tuple[str, ...], ...] = ()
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
        if self.agent_region_subtask_ids:
            if len(self.agent_region_subtask_ids) != len(self.agent_route_pose_ids) or any(
                not isinstance(item, str) or not item.strip()
                for item in self.agent_region_subtask_ids
            ):
                raise ValueError("region subtasks require one non-empty ID per agent")
        if self.agent_communication_pose_ids:
            if len(self.agent_communication_pose_ids) != len(self.agent_route_pose_ids):
                raise ValueError("communication events require one chain per agent")
            for route, events in zip(
                self.agent_route_pose_ids, self.agent_communication_pose_ids, strict=True
            ):
                if any(not event or event not in route for event in events):
                    raise ValueError("communication event pose must occur on that agent route")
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
        object.__setattr__(self, "agent_region_subtask_ids", tuple(self.agent_region_subtask_ids))
        object.__setattr__(
            self,
            "agent_communication_pose_ids",
            tuple(tuple(events) for events in self.agent_communication_pose_ids),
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
            "agent_region_subtask_ids": self.agent_region_subtask_ids,
            "agent_communication_pose_ids": self.agent_communication_pose_ids,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class RealizedDescriptor:
    spatial_coverage_fraction: float
    vertical_coverage_fraction: float
    communication_load_fraction: float

    def as_tuple(self) -> tuple[float, float, float]:
        return (
            self.spatial_coverage_fraction,
            self.vertical_coverage_fraction,
            self.communication_load_fraction,
        )


@dataclass(frozen=True, slots=True)
class ArchiveEntry:
    candidate: RouteCandidate
    realized: RealizedDescriptor
    score: float
    candidate_digest: str
    representation_version: str


@dataclass(frozen=True, slots=True)
class _PendingSelection:
    context_cell: tuple[int, ...]
    candidate_digest: str
    representation_version: str
    features: tuple[float, ...]
    candidate: RouteCandidate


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
        self.method_id = method.method_id
        self.method_version = method.method_version
        self._episode = episode
        self._communication_bandwidth_kbps = float(episode.communication_bandwidth_kbps)
        self.factor_arm = method.factor_arm
        self.descriptor_bins = method.descriptor_bins
        self.context_bins = method.context_bins
        self.candidate_budget = method.candidate_budget
        self.archive_parent_fraction = method.archive_parent_fraction
        self.rl_discount = method.rl_discount
        self.rl_learning_rate = method.rl_learning_rate
        self._archive: dict[tuple[str | int, ...], ArchiveEntry] = {}
        self._value: dict[tuple[tuple[int, ...], str], float] = {}
        self._weights: dict[tuple[int, ...], list[float]] = {}
        self._visits: dict[tuple[int, ...], int] = {}
        self._pending: dict[str, _PendingSelection] = {}
        self._step = 0
        # Validation decides whether the learned selector may influence future
        # actions.  Keep the causal arm identity unchanged, but fail closed
        # when held-out validation shows that RL is harmful.
        self._rl_admitted = False
        self._rl_admission_reason = "not-yet-validated"

    @property
    def qd_enabled(self) -> bool:
        return self.factor_arm.startswith("Q1")

    @property
    def rl_enabled(self) -> bool:
        return self.factor_arm.endswith("R1")

    @property
    def rl_admitted(self) -> bool:
        """Whether RL is allowed to affect selection/update at runtime."""
        return self.rl_enabled and self._rl_admitted

    @property
    def rl_admission_reason(self) -> str:
        return self._rl_admission_reason

    def set_rl_admission(self, admitted: bool, *, reason: str) -> None:
        """Apply a held-out validation decision before the next selection.

        This is intentionally explicit: a failed validation cannot silently
        turn into a positive method claim, and disabling RL does not rewrite
        the factor arm used for the Q1R1/Q0R1 causal comparison.
        """
        if not isinstance(admitted, bool):
            raise TypeError("RL admission must be boolean")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("RL admission requires a non-empty reason")
        if self._pending:
            raise ValueError("cannot change RL admission while an action is pending")
        self._rl_admitted = admitted
        self._rl_admission_reason = reason

    @property
    def archive(self) -> dict[tuple[str | int, ...], ArchiveEntry]:
        return dict(self._archive)

    @property
    def value_estimates(self) -> dict[tuple[tuple[int, ...], str], float]:
        return dict(self._value)

    @property
    def learned_weights(self) -> dict[tuple[int, ...], tuple[float, ...]]:
        return {key: tuple(value) for key, value in self._weights.items()}

    @staticmethod
    def _features(candidate: RouteCandidate, context: PublicContext) -> tuple[float, ...]:
        cost_fraction = min(1.0, candidate.expected_cost_s / max(context.remaining_budget_s, 1.0))
        first, second, third = candidate.descriptor
        return (
            1.0,
            first,
            second,
            third,
            cost_fraction,
            first * cost_fraction,
            second * cost_fraction,
            third * cost_fraction,
        )

    def _predicted_value(self, context_cell: tuple[int, ...], features: tuple[float, ...]) -> float:
        weights = self._weights.get(context_cell)
        if weights is None:
            return 0.0
        return sum(weight * feature for weight, feature in zip(weights, features, strict=True))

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
            features = self._features(item, context)
            rl_score = 0.0
            if self.rl_admitted:
                visits = self._visits.get(context_cell, 0)
                # A newly observed context has high return variance.  Keep RL
                # advisory until it has repeated evidence, while preserving
                # the configured learning rule and the Q0R1 causal arm.
                control_scale = min(0.25, visits / 4.0)
                rl_score = control_scale * self._predicted_value(context_cell, features)
            if self.rl_admitted:
                visits = self._visits.get(context_cell, 0)
                rl_score += min(0.25, visits / 4.0) * self._value.get(
                    (context_cell, item.digest()), 0.0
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
            agent_region_subtask_ids=selected.agent_region_subtask_ids,
            agent_communication_pose_ids=selected.agent_communication_pose_ids,
        )
        self._pending[proposal.digest()] = _PendingSelection(
            context_cell,
            selected.digest(),
            selected.representation_version,
            self._features(selected, context),
            selected,
        )
        return proposal

    def update_from_outcome(
        self,
        proposal: ActionProposal,
        outcome: PublicActionOutcome,
        *,
        next_context: PublicContext | None = None,
        next_candidates: tuple[RouteCandidate, ...] = (),
        terminal: bool = True,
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
        if terminal and (next_context is not None or next_candidates):
            raise ValueError("terminal transition cannot carry a next state")
        if not terminal:
            if next_context is None or not next_candidates:
                raise ValueError("non-terminal transition requires next context and candidates")
            next_context.validate_against(self._episode)
        confirmation_yield = 1.0 - math.exp(-float(outcome.detector_new_confirmed_track_count))
        unconfirmed_fraction = (
            outcome.detector_track_count - outcome.detector_confirmed_track_count
        ) / max(outcome.detector_track_count, 1)
        realized = RealizedDescriptor(
            *outcome.realized_descriptor,
        )
        cell = self._cell(realized.as_tuple())
        archive_key = (pending.representation_version, *pending.context_cell, *cell)
        energy_fraction = min(1.0, outcome.energy_j / max(self._episode.energy_budget_j, 1.0))
        score = (
            confirmation_yield
            - 0.05 * realized.communication_load_fraction
            - 0.05 * energy_fraction
            - 0.10 * outcome.duplicate_coverage_fraction
            - 0.10 * unconfirmed_fraction
            - 0.25 * outcome.false_positive_penalty
            - 0.20 * min(1.0, float(outcome.collision_count))
            - 0.02 * min(1.0, outcome.guard_intervention_count / 10.0)
            - 0.10 * float(outcome.timed_out)
            - 0.10 * float(outcome.return_failed)
        )
        incumbent = self._archive.get(archive_key)
        if self.qd_enabled and (incumbent is None or score > incumbent.score):
            self._archive[archive_key] = ArchiveEntry(
                pending.candidate,
                realized,
                score,
                pending.candidate_digest,
                pending.representation_version,
            )
        if self.rl_enabled:
            value_key = (pending.context_cell, pending.candidate_digest)
            self._value[value_key] = (1.0 - self.rl_learning_rate) * self._value.get(
                value_key, 0.0
            ) + self.rl_learning_rate * score
            weights = self._weights.setdefault(
                pending.context_cell, [0.0 for _ in pending.features]
            )
            visits = self._visits.get(pending.context_cell, 0) + 1
            prediction = sum(
                weight * feature for weight, feature in zip(weights, pending.features, strict=True)
            )
            bootstrap = 0.0
            if not terminal:
                assert next_context is not None
                next_cell = self._context_cell(next_context)
                feasible_next = tuple(
                    item
                    for item in next_candidates
                    if item.expected_cost_s <= next_context.remaining_budget_s
                )
                if not feasible_next:
                    raise ValueError("next state has no feasible admitted candidate")
                bootstrap = max(
                    self._predicted_value(next_cell, self._features(item, next_context))
                    for item in feasible_next
                )
            td_target = score + self.rl_discount * bootstrap
            learning_rate = self.rl_learning_rate / math.sqrt(visits)
            error = max(-1.0, min(1.0, td_target - prediction))
            for index, feature in enumerate(pending.features):
                weights[index] += learning_rate * error * feature
            self._visits[pending.context_cell] = visits
        del self._pending[proposal.digest()]
        return realized

    def state_dict(self) -> dict[str, Any]:
        """Return JSON-safe state after every selected action has a receipt."""
        if self._pending:
            raise ValueError("cannot checkpoint while selected actions are pending")
        archive_rows = []
        for key, entry in sorted(self._archive.items(), key=lambda item: repr(item[0])):
            archive_rows.append(
                {
                    "key": list(key),
                    "realized": list(entry.realized.as_tuple()),
                    "score": entry.score,
                    "candidate_digest": entry.candidate_digest,
                    "representation_version": entry.representation_version,
                    "candidate": {
                        "candidate_id": entry.candidate.candidate_id,
                        "expected_cost_s": entry.candidate.expected_cost_s,
                        "descriptor": list(entry.candidate.descriptor),
                        "agent_route_pose_ids": [
                            list(route) for route in entry.candidate.agent_route_pose_ids
                        ],
                        "agent_route_headings_deg": [
                            list(headings) for headings in entry.candidate.agent_route_headings_deg
                        ],
                        "agent_region_subtask_ids": list(entry.candidate.agent_region_subtask_ids),
                        "agent_communication_pose_ids": [
                            list(events) for events in entry.candidate.agent_communication_pose_ids
                        ],
                        "representation_version": entry.candidate.representation_version,
                    },
                }
            )
        value_rows = [
            {
                "context_cell": list(context_cell),
                "candidate_digest": candidate_digest,
                "value": value,
            }
            for (context_cell, candidate_digest), value in sorted(
                self._value.items(), key=lambda item: (item[0][0], item[0][1])
            )
        ]
        weight_rows = [
            {
                "context_cell": list(context_cell),
                "weights": weights,
                "visits": self._visits.get(context_cell, 0),
            }
            for context_cell, weights in sorted(self._weights.items())
        ]
        payload: dict[str, Any] = {
            "schema": "md-qd-swarm.contextual-qdr-state",
            "method_id": self.method_id,
            "method_version": self.method_version,
            "factor_arm": self.factor_arm,
            "descriptor_bins": self.descriptor_bins,
            "context_bins": self.context_bins,
            "candidate_budget": self.candidate_budget,
            "archive_parent_fraction": self.archive_parent_fraction,
            "rl_discount": self.rl_discount,
            "rl_learning_rate": self.rl_learning_rate,
            "rl_admitted": self._rl_admitted,
            "rl_admission_reason": self._rl_admission_reason,
            "representation_version": ROUTE_CANDIDATE_REPRESENTATION_VERSION,
            "archive": archive_rows,
            "memorized_values": value_rows,
            "learned_weights": weight_rows,
            "completed_updates": self._step,
        }
        payload["state_sha256"] = hashlib.sha256(
            (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()
        ).hexdigest()
        return payload

    def load_state_dict(self, payload: Mapping[str, Any]) -> None:
        if self._pending:
            raise ValueError("cannot load state while selected actions are pending")
        raw = dict(payload)
        supplied_hash = raw.pop("state_sha256", None)
        calculated_hash = hashlib.sha256(
            (json.dumps(raw, sort_keys=True, separators=(",", ":")) + "\n").encode()
        ).hexdigest()
        if supplied_hash != calculated_hash:
            raise ValueError("QD/RL state hash mismatch")
        expected = {
            "schema": "md-qd-swarm.contextual-qdr-state",
            "method_id": self.method_id,
            "method_version": self.method_version,
            "factor_arm": self.factor_arm,
            "descriptor_bins": self.descriptor_bins,
            "context_bins": self.context_bins,
            "candidate_budget": self.candidate_budget,
            "archive_parent_fraction": self.archive_parent_fraction,
            "rl_discount": self.rl_discount,
            "rl_learning_rate": self.rl_learning_rate,
            "representation_version": ROUTE_CANDIDATE_REPRESENTATION_VERSION,
        }
        for name, value in expected.items():
            if raw.get(name) != value:
                raise ValueError(f"QD/RL state {name} is incompatible")
        admitted = raw.get("rl_admitted", False)
        reason = raw.get("rl_admission_reason", "legacy-state-fail-closed")
        if not isinstance(admitted, bool) or not isinstance(reason, str) or not reason.strip():
            raise ValueError("QD/RL state contains invalid RL admission metadata")
        archive: dict[tuple[str | int, ...], ArchiveEntry] = {}
        for row in raw.get("archive", []):
            key = tuple(row["key"])
            realized = RealizedDescriptor(*map(float, row["realized"]))
            candidate_payload = row.get("candidate")
            if not isinstance(candidate_payload, Mapping):
                raise ValueError("QD/RL archive entry is missing public candidate geometry")
            candidate = RouteCandidate(
                candidate_id=str(candidate_payload["candidate_id"]),
                expected_cost_s=float(candidate_payload["expected_cost_s"]),
                descriptor=tuple(map(float, candidate_payload["descriptor"])),
                agent_route_pose_ids=tuple(
                    tuple(map(str, route)) for route in candidate_payload["agent_route_pose_ids"]
                ),
                agent_route_headings_deg=tuple(
                    tuple(map(float, headings))
                    for headings in candidate_payload["agent_route_headings_deg"]
                ),
                agent_region_subtask_ids=tuple(
                    map(str, candidate_payload.get("agent_region_subtask_ids", ()))
                ),
                agent_communication_pose_ids=tuple(
                    tuple(map(str, events))
                    for events in candidate_payload.get("agent_communication_pose_ids", ())
                ),
                representation_version=str(candidate_payload["representation_version"]),
            )
            if candidate.digest() != str(row["candidate_digest"]):
                raise ValueError("QD/RL archive candidate digest mismatch")
            archive[key] = ArchiveEntry(
                candidate,
                realized,
                float(row["score"]),
                str(row["candidate_digest"]),
                str(row["representation_version"]),
            )
        values: dict[tuple[tuple[int, ...], str], float] = {}
        for row in raw.get("memorized_values", []):
            values[(tuple(map(int, row["context_cell"])), str(row["candidate_digest"]))] = float(
                row["value"]
            )
        weights: dict[tuple[int, ...], list[float]] = {}
        visits: dict[tuple[int, ...], int] = {}
        for row in raw.get("learned_weights", []):
            cell = tuple(map(int, row["context_cell"]))
            vector = [float(value) for value in row["weights"]]
            if len(vector) != 8 or any(not math.isfinite(value) for value in vector):
                raise ValueError("QD/RL state contains invalid learned weights")
            visit_count = row["visits"]
            if not isinstance(visit_count, int) or isinstance(visit_count, bool) or visit_count < 0:
                raise ValueError("QD/RL state contains invalid visit count")
            weights[cell] = vector
            visits[cell] = visit_count
        completed = raw.get("completed_updates", 0)
        if not isinstance(completed, int) or isinstance(completed, bool) or completed < 0:
            raise ValueError("QD/RL state contains invalid completed update count")
        self._archive = archive
        self._value = values
        self._weights = weights
        self._visits = visits
        self._step = completed
        self._rl_admitted = admitted
        self._rl_admission_reason = reason

    def save_state(self, path: str | Path) -> str:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = self.state_dict()
        temporary = destination.with_name(destination.name + ".tmp")
        temporary.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        temporary.replace(destination)
        return str(payload["state_sha256"])

    def load_state(self, path: str | Path) -> None:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("QD/RL state must be a JSON object")
        self.load_state_dict(payload)
