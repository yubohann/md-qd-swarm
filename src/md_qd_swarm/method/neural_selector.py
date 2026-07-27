"""Route-level integration of public outcomes with the RB-SF-SAC core."""

from __future__ import annotations

import hashlib
import json
import math
import random
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from ..contracts import MethodSpec, PublicEpisodeSpec
from ..runtime.receipts import ActionProposal, PublicActionOutcome
from .policy_contract import (
    CANDIDATE_FEATURE_DIM,
    CONTEXT_FEATURE_DIM,
    DEFAULT_BATCH_SIZE,
    DEFAULT_REPLAY_CAPACITY,
    FEATURE_NORMALIZER_ID,
    QD_ARCHIVE_FEATURE_DIM,
    REALIZED_BEHAVIOR_DIM,
    SAFETY_COST_DIM,
    PublicRouteFeatures,
    default_rb_sf_sac_config,
    unavailable_public_route_features,
    validate_rb_sf_sac_policy_abi,
)
from .qdr import PublicContext, RealizedArchiveFeedback, RouteCandidate
from .rb_sf_sac import RBSFSAC, RBSFSACConfig, RBSFTransition


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _replay_digest(transitions: tuple[RBSFTransition, ...]) -> str:
    payload = [asdict(transition) for transition in transitions]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


REALIZED_ARCHIVE_SCHEMA = "receipt-grounded-realized-archive-v2"
ARCHIVE_FEEDBACK_MAX_AGE_STEPS = 8
ARCHIVE_EXPLOIT_MIN_SUPPORT = 2


def encode_public_context(context: PublicContext, episode: PublicEpisodeSpec) -> tuple[float, ...]:
    context.validate_against(episode)
    visibility = tuple(
        float(context.visibility_profile == name) for name in ("clear", "haze", "smoke")
    )
    return (
        context.fleet_size / 8.0,
        min(1.0, context.recognition_range_m / 14.0),
        min(1.0, context.camera_pitch_deg / 30.0),
        min(1.0, context.camera_horizontal_fov_deg / 150.0),
        min(1.0, context.camera_vertical_fov_deg / 120.0),
        min(1.0, math.log1p(context.communication_bandwidth_kbps) / math.log1p(2048.0)),
        min(1.0, context.communication_latency_ms / 1000.0),
        context.communication_packet_loss_rate,
        min(1.0, context.communication_range_m / 60.0),
        context.confirmation_frames / 5.0,
        context.minimum_rgb_contrast,
        min(1.0, context.remaining_budget_s / max(episode.time_budget_s, 1.0)),
        context.belief_entropy,
        context.safety_margin,
        min(1.0, context.map_staleness_s / max(episode.time_budget_s, 1.0)),
        *visibility,
        *context.visited_spatial_histogram,
        *context.visited_altitude_histogram,
        context.cumulative_spatial_coverage_fraction,
        context.cumulative_vertical_coverage_fraction,
        context.cumulative_duplicate_coverage_fraction,
        min(1.0, context.anonymous_confirmed_track_count / 64.0),
        context.active_fleet_fraction,
        context.horizon_fraction,
        context.elapsed_budget_fraction,
    )


def encode_route_candidate(
    candidate: RouteCandidate,
    context: PublicContext,
    public_features: PublicRouteFeatures | None = None,
    realized_archive_features: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, ...]:
    sidecar = public_features or unavailable_public_route_features(candidate.digest())
    if sidecar.candidate_sha256 != candidate.digest():
        raise ValueError("public route features belong to another candidate")
    route_lengths = tuple(len(route) for route in candidate.agent_route_pose_ids)
    waypoint_count = sum(route_lengths)
    maximum_length = max(route_lengths)
    route_imbalance = (maximum_length - min(route_lengths)) / max(maximum_length, 1)
    heading_changes: list[float] = []
    for headings in candidate.agent_route_headings_deg:
        for first, second in zip(headings[:-1], headings[1:], strict=True):
            difference = abs((second - first + 180.0) % 360.0 - 180.0)
            heading_changes.append(difference / 180.0)
    communication_events = sum(len(events) for events in candidate.agent_communication_pose_ids)
    unique_regions = len(set(candidate.agent_region_subtask_ids))
    archive_features = tuple(float(value) for value in realized_archive_features)
    if len(archive_features) != QD_ARCHIVE_FEATURE_DIM or any(
        not math.isfinite(value) or not 0.0 <= value <= 1.0
        for value in archive_features
    ):
        raise ValueError("realized archive features must be finite fractions")
    return (
        *candidate.descriptor,
        min(1.0, candidate.expected_cost_s / max(context.remaining_budget_s, 1.0)),
        len(candidate.agent_route_pose_ids) / 8.0 * (1.0 - sidecar.hold_agent_fraction),
        min(1.0, waypoint_count / max(1.0, len(route_lengths) * 64.0)),
        route_imbalance,
        sum(heading_changes) / max(len(heading_changes), 1),
        min(1.0, communication_events / max(waypoint_count, 1)),
        unique_regions / max(len(route_lengths), 1),
        *sidecar.vector(),
        *archive_features,
    )


def public_outcome_reward(
    episode: PublicEpisodeSpec, outcome: PublicActionOutcome
) -> float:
    """Compute the target-free task reward from an evaluator-admitted public outcome."""

    confirmation_yield = 1.0 - math.exp(-outcome.detector_new_confirmed_track_count)
    unconfirmed = (outcome.detector_track_count - outcome.detector_confirmed_track_count) / max(
        outcome.detector_track_count, 1
    )
    elapsed_fraction = min(1.0, outcome.elapsed_s / max(episode.time_budget_s, 1.0))
    return (
        confirmation_yield
        - 0.05 * elapsed_fraction
        - 0.10 * unconfirmed
        - 0.05 * outcome.duplicate_coverage_fraction
        - 0.25 * outcome.false_positive_penalty
    )


def public_outcome_costs(
    episode: PublicEpisodeSpec, outcome: PublicActionOutcome
) -> tuple[float, ...]:
    """Project public safety, communication, energy and timeout costs."""

    capacity_bytes = (
        episode.communication_bandwidth_kbps * 1000.0 / 8.0 * max(outcome.elapsed_s, 1e-6)
    )
    return (
        min(1.0, float(outcome.collision_count)),
        min(1.0, outcome.guard_intervention_count / 10.0),
        min(1.0, outcome.communication_bytes / max(capacity_bytes, 1.0)),
        min(1.0, outcome.energy_j / max(episode.energy_budget_j, 1.0)),
        max(float(outcome.timed_out), float(outcome.return_failed)),
    )


@dataclass(frozen=True, slots=True)
class _PendingNeuralAction:
    context_features: tuple[float, ...]
    candidate_features: tuple[tuple[float, ...], ...]
    action_mask: tuple[bool, ...]
    action_index: int
    selected_planned_descriptor: tuple[float, float, float]
    archive_context_key: tuple[str, str, int]


@dataclass(frozen=True, slots=True)
class _RealizedArchiveEntry:
    support_count: int
    mean_quality: float
    quality_m2: float
    latest_realized_descriptor: tuple[float, float, float]
    last_updated_step: int


class ReceiptGroundedNeuralSelector:
    """Select complete joint routes and learn only from bound public outcomes."""

    def __init__(
        self,
        episode: PublicEpisodeSpec,
        method: MethodSpec,
        *,
        config: RBSFSACConfig | None = None,
        seed: int = 0,
        replay_capacity: int = DEFAULT_REPLAY_CAPACITY,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        if method.episode_public_hash != episode.public_hash:
            raise ValueError("MethodSpec is not bound to the public EpisodeSpec")
        if not method.factor_arm.endswith("R1"):
            raise ValueError("neural selector cannot be constructed for an R0 arm")
        resolved = config or default_rb_sf_sac_config()
        expected_dimensions = (
            CONTEXT_FEATURE_DIM,
            CANDIDATE_FEATURE_DIM,
            REALIZED_BEHAVIOR_DIM,
            SAFETY_COST_DIM,
        )
        actual_dimensions = (
            resolved.context_dim,
            resolved.candidate_dim,
            resolved.behavior_dim,
            resolved.cost_dim,
        )
        if actual_dimensions != expected_dimensions:
            raise ValueError("RB-SF-SAC dimensions do not match the route selector ABI")
        if replay_capacity < 1 or batch_size < 1:
            raise ValueError("replay capacity and batch size must be positive")
        self.policy_abi_sha256 = validate_rb_sf_sac_policy_abi(
            method,
            resolved,
            replay_capacity=replay_capacity,
            batch_size=batch_size,
        )
        self.episode = episode
        self.method = method
        self.core = RBSFSAC(resolved, seed=seed)
        self.replay_capacity = replay_capacity
        self.batch_size = batch_size
        self._random = random.Random(seed)
        self._replay: list[RBSFTransition] = []
        self._pending: dict[str, _PendingNeuralAction] = {}
        self._step = 0
        self._admitted = False
        self._admission_reason = "not-yet-validated"
        self._realized_archive: dict[
            tuple[tuple[str, str, int], tuple[int, int, int]], _RealizedArchiveEntry
        ] = {}

    @property
    def qd_enabled(self) -> bool:
        return self.method.factor_arm.startswith("Q1")

    @property
    def realized_archive_occupancy(self) -> int:
        return len(self._realized_archive) if self.qd_enabled else 0

    def _descriptor_cell(
        self, descriptor: tuple[float, float, float]
    ) -> tuple[int, int, int]:
        return tuple(
            min(
                self.method.descriptor_bins - 1,
                int(max(0.0, min(0.999999, value)) * self.method.descriptor_bins),
            )
            for value in descriptor
        )  # type: ignore[return-value]

    @staticmethod
    def _archive_context_key(context: PublicContext) -> tuple[str, str, int]:
        """Partition realised quality across public dynamics that can change it."""

        fleet_bin = min(3, int(max(0.0, min(0.999999, context.active_fleet_fraction)) * 4))
        return context.visibility_profile, context.communication, fleet_bin

    @staticmethod
    def _realized_family(descriptor: tuple[float, float, float]) -> str:
        """Map an applied-pose descriptor to a reusable, pose-free route role."""

        x, y, z = descriptor
        dx = x - 0.5
        dy = y - 0.5
        if max(abs(dx), abs(dy)) >= 0.18:
            if abs(dx) >= abs(dy):
                return "east" if dx > 0.0 else "west"
            return "north" if dy > 0.0 else "south"
        if z <= 1.0 / 3.0:
            return "low"
        if z >= 2.0 / 3.0:
            return "high"
        return "information"

    @staticmethod
    def _complement_family(family: str) -> str:
        complements = {
            "east": "west",
            "west": "east",
            "north": "south",
            "south": "north",
            "low": "high",
            "high": "low",
            "information": "spatial-spread",
        }
        return complements.get(family, "information")

    @staticmethod
    def _quality_lcb(entry: _RealizedArchiveEntry) -> float:
        """Conservative normalized quality; a single receipt has no confidence."""

        if entry.support_count < ARCHIVE_EXPLOIT_MIN_SUPPORT:
            return 0.0
        sample_variance = entry.quality_m2 / max(entry.support_count - 1, 1)
        standard_error = math.sqrt(max(0.0, sample_variance) / entry.support_count)
        lower_bound = entry.mean_quality - standard_error
        return max(0.0, min(1.0, (lower_bound + 1.0) / 2.0))

    @staticmethod
    def _update_archive_entry(
        incumbent: _RealizedArchiveEntry | None,
        *,
        quality: float,
        descriptor: tuple[float, float, float],
        step: int,
    ) -> _RealizedArchiveEntry:
        if incumbent is None:
            return _RealizedArchiveEntry(1, quality, 0.0, descriptor, step)
        support_count = incumbent.support_count + 1
        delta = quality - incumbent.mean_quality
        mean_quality = incumbent.mean_quality + delta / support_count
        quality_m2 = incumbent.quality_m2 + delta * (quality - mean_quality)
        return _RealizedArchiveEntry(
            support_count,
            mean_quality,
            quality_m2,
            descriptor,
            step,
        )

    def _archive_after_outcome(
        self,
        context_key: tuple[str, str, int],
        outcome: PublicActionOutcome,
        reward: float,
        *,
        step: int | None = None,
    ) -> dict[tuple[tuple[str, str, int], tuple[int, int, int]], _RealizedArchiveEntry]:
        resolved_step = self._step if step is None else step
        archive = dict(self._realized_archive)
        descriptor = tuple(float(value) for value in outcome.realized_descriptor)
        key = context_key, self._descriptor_cell(descriptor)  # type: ignore[arg-type]
        archive[key] = self._update_archive_entry(
            archive.get(key),
            quality=reward,
            descriptor=descriptor,  # type: ignore[arg-type]
            step=resolved_step,
        )
        return archive

    def _feedback_from_archive(
        self,
        archive: dict[
            tuple[tuple[str, str, int], tuple[int, int, int]], _RealizedArchiveEntry
        ],
        context_key: tuple[str, str, int],
        *,
        current_step: int | None = None,
    ) -> tuple[RealizedArchiveFeedback, ...]:
        if not self.qd_enabled:
            return ()
        resolved_step = self._step if current_step is None else current_step
        rows: list[RealizedArchiveFeedback] = []
        for (entry_context_key, cell), entry in archive.items():
            if entry_context_key != context_key:
                continue
            age_steps = max(0, resolved_step - entry.last_updated_step)
            if age_steps > ARCHIVE_FEEDBACK_MAX_AGE_STEPS:
                continue
            # The descriptor cell is the stable realised behaviour identity.
            # A last-sample coordinate is retained for audit, but never gets to
            # flip a family merely because physics/rendering jitters near a bin
            # boundary.
            family_descriptor = tuple(
                (value + 0.5) / self.method.descriptor_bins for value in cell
            )
            family = self._realized_family(family_descriptor)  # type: ignore[arg-type]
            quality_lcb = self._quality_lcb(entry)
            if entry.support_count >= ARCHIVE_EXPLOIT_MIN_SUPPORT and quality_lcb > 0.5:
                mode = "exploit"
                emitted_family = family
            else:
                mode = "explore-complement"
                emitted_family = self._complement_family(family)
            rows.append(
                RealizedArchiveFeedback(
                    family=emitted_family,
                    mode=mode,
                    quality_lcb=quality_lcb,
                    support_count=entry.support_count,
                    age_steps=age_steps,
                    realized_descriptor=entry.latest_realized_descriptor,
                )
            )
        # One best public feedback row per family avoids an archive-size-dependent
        # candidate budget and preserves a deterministic emitter contract.
        selected: dict[str, RealizedArchiveFeedback] = {}
        for row in sorted(
            rows,
            key=lambda item: (
                item.mode != "exploit",
                -item.quality_lcb,
                -item.support_count,
                item.age_steps,
                item.family,
            ),
        ):
            selected.setdefault(row.family, row)
        return tuple(
            sorted(
                selected.values(),
                key=lambda item: (
                    item.mode != "exploit",
                    -item.quality_lcb,
                    -item.support_count,
                    item.age_steps,
                    item.family,
                ),
            )
        )

    def realized_archive_feedback(
        self, context: PublicContext
    ) -> tuple[RealizedArchiveFeedback, ...]:
        """Return trusted Q1 feedback for an emitter at the current public context."""

        return self._feedback_from_archive(
            self._realized_archive,
            self._archive_context_key(context),
        )

    def preview_realized_archive_feedback(
        self,
        context: PublicContext,
        outcome: PublicActionOutcome,
    ) -> tuple[RealizedArchiveFeedback, ...]:
        """Preview receipt assimilation before the evaluator creates successor routes.

        This does not train the actor or mutate checkpoint state.  It exists so
        the public next candidate pool can be generated from the same archive
        state that the subsequent TD update will commit.
        """

        if outcome.method_hash != self.method.method_hash:
            raise ValueError("preview outcome belongs to another method")
        context_key = self._archive_context_key(context)
        if not self.qd_enabled:
            return ()
        prospective_step = self._step + 1
        return self._feedback_from_archive(
            self._archive_after_outcome(
                context_key,
                outcome,
                self._reward(outcome),
                step=prospective_step,
            ),
            context_key,
            current_step=prospective_step,
        )

    def realized_archive_features(
        self, candidate: RouteCandidate, context: PublicContext | None = None
    ) -> tuple[float, float]:
        """Return Q1-only policy inputs derived from native realised behavior."""

        if not self.qd_enabled:
            return 0.0, 0.0
        entries = tuple(self._realized_archive.items())
        if context is not None:
            context_key = self._archive_context_key(context)
            entries = tuple(
                item for item in entries if item[0][0] == context_key
            )
        if not entries:
            return 1.0, 0.0
        candidate_cell = self._descriptor_cell(candidate.descriptor)
        (_context_key, nearest_cell), entry = min(
            entries,
            key=lambda item: math.dist(candidate_cell, item[0][1]),
        )
        maximum_distance = math.sqrt(3.0) * max(self.method.descriptor_bins - 1, 1)
        novelty = min(1.0, math.dist(candidate_cell, nearest_cell) / maximum_distance)
        return novelty, self._quality_lcb(entry)

    @property
    def admitted(self) -> bool:
        return self._admitted

    def set_admission(self, admitted: bool, *, reason: str) -> None:
        if not isinstance(admitted, bool) or not isinstance(reason, str) or not reason.strip():
            raise ValueError("selector admission requires a boolean decision and non-empty reason")
        if self._pending:
            raise ValueError("cannot change admission while an action is pending")
        self._admitted = admitted
        self._admission_reason = reason

    def _action_inputs(
        self,
        context: PublicContext,
        candidates: tuple[RouteCandidate, ...],
        legal_mask: tuple[bool, ...] | None,
        candidate_public_features: tuple[PublicRouteFeatures, ...] | None,
    ) -> tuple[tuple[float, ...], tuple[tuple[float, ...], ...], tuple[bool, ...]]:
        if not candidates or len(candidates) > self.method.candidate_budget:
            raise ValueError("candidate set is empty or exceeds the frozen candidate budget")
        supplied_mask = legal_mask or (True,) * len(candidates)
        if len(supplied_mask) != len(candidates):
            raise ValueError("legal mask must align with candidates")
        mask = tuple(
            bool(allowed)
            and candidate.expected_cost_s <= context.remaining_budget_s
            and len(candidate.agent_route_pose_ids) == context.fleet_size
            for allowed, candidate in zip(supplied_mask, candidates, strict=True)
        )
        if not any(mask):
            raise ValueError("no legal candidate remains after budget and fleet masks")
        feature_rows = candidate_public_features or tuple(
            unavailable_public_route_features(candidate.digest()) for candidate in candidates
        )
        if len(feature_rows) != len(candidates):
            raise ValueError("public route features must align with candidates")
        return (
            encode_public_context(context, self.episode),
            tuple(
                encode_route_candidate(
                    item,
                    context,
                    features,
                    self.realized_archive_features(item, context),
                )
                for item, features in zip(candidates, feature_rows, strict=True)
            ),
            mask,
        )

    def action_probabilities(
        self,
        context: PublicContext,
        candidates: tuple[RouteCandidate, ...],
        *,
        legal_mask: tuple[bool, ...] | None = None,
        candidate_public_features: tuple[PublicRouteFeatures, ...] | None = None,
    ) -> tuple[float, ...]:
        """Return the complete masked policy distribution for causal diagnostics."""
        context_features, candidate_features, mask = self._action_inputs(
            context, candidates, legal_mask, candidate_public_features
        )
        return self.core.action_probabilities(context_features, candidate_features, mask)

    def propose(
        self,
        context: PublicContext,
        candidates: tuple[RouteCandidate, ...],
        *,
        legal_mask: tuple[bool, ...] | None = None,
        candidate_public_features: tuple[PublicRouteFeatures, ...] | None = None,
        deterministic: bool = False,
        training: bool = False,
    ) -> ActionProposal:
        if not self._admitted and not training:
            raise ValueError("RB-SF-SAC is not admitted for deployment selection")
        context_features, candidate_features, mask = self._action_inputs(
            context, candidates, legal_mask, candidate_public_features
        )
        action_index, _probabilities = self.core.select_action(
            context_features,
            candidate_features,
            mask,
            deterministic=deterministic,
        )
        selected = candidates[action_index]
        self._step += 1
        proposal = ActionProposal(
            action_id=f"rb-{self._step:06d}-{selected.candidate_id}",
            episode_public_hash=self.episode.public_hash,
            method_hash=self.method.method_hash,
            context_hash=context.digest(),
            action_budget_s=selected.expected_cost_s,
            descriptor=selected.descriptor,
            agent_route_pose_ids=selected.agent_route_pose_ids,
            agent_route_headings_deg=selected.agent_route_headings_deg,
            agent_region_subtask_ids=selected.agent_region_subtask_ids,
            agent_communication_pose_ids=selected.agent_communication_pose_ids,
        )
        self._pending[proposal.digest()] = _PendingNeuralAction(
            context_features,
            candidate_features,
            mask,
            action_index,
            selected.descriptor,
            self._archive_context_key(context),
        )
        return proposal

    def _reward(self, outcome: PublicActionOutcome) -> float:
        return public_outcome_reward(self.episode, outcome)

    def _costs(self, outcome: PublicActionOutcome) -> tuple[float, ...]:
        return public_outcome_costs(self.episode, outcome)

    def update_from_outcome(
        self,
        proposal: ActionProposal,
        outcome: PublicActionOutcome,
        *,
        next_context: PublicContext | None = None,
        next_candidates: tuple[RouteCandidate, ...] = (),
        next_legal_mask: tuple[bool, ...] | None = None,
        next_candidate_public_features: tuple[PublicRouteFeatures, ...] | None = None,
        terminal: bool = True,
    ) -> dict[str, float]:
        if outcome.proposal_digest != proposal.digest():
            raise ValueError("public outcome is not bound to this proposal")
        if outcome.method_hash != self.method.method_hash:
            raise ValueError("public outcome belongs to another method")
        pending = self._pending.pop(proposal.digest(), None)
        if pending is None:
            raise ValueError("proposal was not selected here or was already consumed")
        reward = self._reward(outcome)
        if self.qd_enabled:
            self._realized_archive = self._archive_after_outcome(
                pending.archive_context_key,
                outcome,
                reward,
            )
        if terminal:
            if next_context is not None or next_candidates:
                raise ValueError("terminal outcome cannot carry a next state")
            next_context_features = pending.context_features
            next_candidate_features = pending.candidate_features
            next_mask = pending.action_mask
        else:
            if next_context is None or not next_candidates:
                raise ValueError("non-terminal outcome requires a next context and candidate set")
            supplied_mask = next_legal_mask or (True,) * len(next_candidates)
            if len(supplied_mask) != len(next_candidates):
                raise ValueError("next legal mask must align with next candidates")
            next_mask = tuple(
                bool(allowed)
                and candidate.expected_cost_s <= next_context.remaining_budget_s
                and len(candidate.agent_route_pose_ids) == next_context.fleet_size
                for allowed, candidate in zip(supplied_mask, next_candidates, strict=True)
            )
            if not any(next_mask):
                raise ValueError("non-terminal next state has no legal candidate")
            next_context_features = encode_public_context(next_context, self.episode)
            feature_rows = next_candidate_public_features or tuple(
                unavailable_public_route_features(candidate.digest())
                for candidate in next_candidates
            )
            if len(feature_rows) != len(next_candidates):
                raise ValueError("next public route features must align with candidates")
            next_candidate_features = tuple(
                encode_route_candidate(
                    item,
                    next_context,
                    features,
                    self.realized_archive_features(item, next_context),
                )
                for item, features in zip(next_candidates, feature_rows, strict=True)
            )
        realized_behavior = (
            *outcome.realized_descriptor,
            1.0 - outcome.duplicate_coverage_fraction,
        )
        transition = RBSFTransition(
            context=pending.context_features,
            candidates=pending.candidate_features,
            action_mask=pending.action_mask,
            action_index=pending.action_index,
            reward=reward,
            realized_behavior=realized_behavior,
            costs=self._costs(outcome),
            duration_s=max(outcome.elapsed_s, 1e-6),
            next_context=next_context_features,
            next_candidates=next_candidate_features,
            next_action_mask=next_mask,
            terminal=terminal,
            action_token_sha256=outcome.action_token_sha256,
            receipt_sha256=outcome.receipt_sha256,
            realized_descriptor_sha256=outcome.realized_descriptor_evidence_hash,
        )
        transition.validate(self.core.config)
        self._replay.append(transition)
        if len(self._replay) > self.replay_capacity:
            del self._replay[: len(self._replay) - self.replay_capacity]
        sample_size = min(self.batch_size, len(self._replay))
        batch = tuple(self._random.sample(self._replay, sample_size))
        diagnostics = self.core.update(batch)
        diagnostics["realized_archive_occupancy"] = float(
            self.realized_archive_occupancy
        )
        return diagnostics

    def checkpoint_state(
        self,
        *,
        parent_checkpoint_sha256: str | None,
        data_manifest_sha256: str,
    ) -> dict[str, Any]:
        """Return a resumable state whose replay and parent lineage are explicit."""
        if self._pending:
            raise ValueError("cannot checkpoint while an action is pending")
        if parent_checkpoint_sha256 is not None and not _is_sha256(parent_checkpoint_sha256):
            raise ValueError("parent checkpoint must be a SHA-256 digest or None")
        if not _is_sha256(data_manifest_sha256):
            raise ValueError("data manifest must be a SHA-256 digest")
        replay = tuple(self._replay)
        archive_rows = tuple(
            {
                "context_key": context_key,
                "cell": cell,
                "support_count": entry.support_count,
                "mean_quality": entry.mean_quality,
                "quality_m2": entry.quality_m2,
                "latest_realized_descriptor": entry.latest_realized_descriptor,
                "last_updated_step": entry.last_updated_step,
            }
            for (context_key, cell), entry in sorted(self._realized_archive.items())
        )
        return {
            "kind": "receipt-grounded-neural-selector-checkpoint",
            "policy_abi_sha256": self.policy_abi_sha256,
            "source_episode_public_hash": self.episode.public_hash,
            "source_method_hash": self.method.method_hash,
            "parent_checkpoint_sha256": parent_checkpoint_sha256,
            "data_manifest_sha256": data_manifest_sha256,
            "replay_sha256": _replay_digest(replay),
            "replay": tuple(asdict(transition) for transition in replay),
            "replay_capacity": self.replay_capacity,
            "batch_size": self.batch_size,
            "step": self._step,
            "selector_random_state": self._random.getstate(),
            "normalizer": FEATURE_NORMALIZER_ID,
            "qd_enabled": self.qd_enabled,
            "realized_archive_schema": REALIZED_ARCHIVE_SCHEMA,
            "realized_archive": archive_rows,
            "realized_archive_sha256": hashlib.sha256(
                json.dumps(
                    archive_rows, sort_keys=True, separators=(",", ":")
                ).encode()
            ).hexdigest(),
            "core": self.core.state_dict(),
        }

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        parent_checkpoint_sha256: str | None,
        data_manifest_sha256: str,
    ) -> str:
        """Atomically save one immutable checkpoint and return its file digest."""
        destination = Path(path)
        if destination.exists():
            raise FileExistsError(f"checkpoint already exists: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        state = self.checkpoint_state(
            parent_checkpoint_sha256=parent_checkpoint_sha256,
            data_manifest_sha256=data_manifest_sha256,
        )
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix=f".{destination.name}.",
                suffix=".tmp",
                dir=destination.parent,
                delete=False,
            ) as handle:
                temporary_path = Path(handle.name)
            torch.save(state, temporary_path)
            temporary_path.replace(destination)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
        return hashlib.sha256(destination.read_bytes()).hexdigest()

    def load_checkpoint(
        self,
        path: str | Path,
        *,
        expected_checkpoint_sha256: str,
        expected_parent_checkpoint_sha256: str | None,
        expected_data_manifest_sha256: str,
    ) -> None:
        """Resume a trusted local checkpoint only when its complete lineage matches."""
        if self._pending:
            raise ValueError("cannot load a checkpoint while an action is pending")
        checkpoint_path = Path(path)
        if not _is_sha256(expected_checkpoint_sha256):
            raise ValueError("expected checkpoint digest must be SHA-256")
        actual_digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
        if actual_digest != expected_checkpoint_sha256:
            raise ValueError("checkpoint file digest does not match the expected lineage")
        state = torch.load(checkpoint_path, map_location=self.core.device, weights_only=True)
        if not isinstance(state, dict) or state.get("kind") != (
            "receipt-grounded-neural-selector-checkpoint"
        ):
            raise ValueError("checkpoint is not a receipt-grounded selector state")
        if state.get("policy_abi_sha256") != self.policy_abi_sha256:
            raise ValueError("checkpoint policy ABI does not match this selector")
        if not _is_sha256(str(state.get("source_episode_public_hash"))):
            raise ValueError("checkpoint source episode hash is invalid")
        if not _is_sha256(str(state.get("source_method_hash"))):
            raise ValueError("checkpoint source method hash is invalid")
        if state.get("parent_checkpoint_sha256") != expected_parent_checkpoint_sha256:
            raise ValueError("checkpoint parent lineage does not match")
        if state.get("data_manifest_sha256") != expected_data_manifest_sha256:
            raise ValueError("checkpoint data manifest does not match")
        if state.get("replay_capacity") != self.replay_capacity:
            raise ValueError("checkpoint replay capacity does not match")
        if state.get("batch_size") != self.batch_size:
            raise ValueError("checkpoint batch size does not match")
        if state.get("normalizer") != FEATURE_NORMALIZER_ID:
            raise ValueError("checkpoint feature normalizer does not match")
        if state.get("qd_enabled") is not self.qd_enabled:
            raise ValueError("checkpoint QD arm does not match")
        if state.get("realized_archive_schema") != REALIZED_ARCHIVE_SCHEMA:
            raise ValueError("checkpoint realised archive schema does not match")
        raw_archive = state.get("realized_archive")
        if not isinstance(raw_archive, (tuple, list)):
            raise ValueError("checkpoint realised archive is invalid")
        archive_digest = hashlib.sha256(
            json.dumps(raw_archive, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if state.get("realized_archive_sha256") != archive_digest:
            raise ValueError("checkpoint realised archive digest does not match")
        archive: dict[
            tuple[tuple[str, str, int], tuple[int, int, int]], _RealizedArchiveEntry
        ] = {}
        for row in raw_archive:
            context_key = tuple(row["context_key"])
            cell = tuple(int(value) for value in row["cell"])
            descriptor = tuple(float(value) for value in row["latest_realized_descriptor"])
            support_count = row["support_count"]
            mean_quality = float(row["mean_quality"])
            quality_m2 = float(row["quality_m2"])
            last_updated_step = row["last_updated_step"]
            if (
                len(context_key) != 3
                or context_key[0] not in {"clear", "haze", "smoke"}
                or not isinstance(context_key[1], str)
                or not context_key[1]
                or not isinstance(context_key[2], int)
                or isinstance(context_key[2], bool)
                or not 0 <= context_key[2] <= 3
                or len(cell) != 3
                or any(not 0 <= value < self.method.descriptor_bins for value in cell)
                or len(descriptor) != 3
                or any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in descriptor)
                or not isinstance(support_count, int)
                or isinstance(support_count, bool)
                or support_count < 1
                or not math.isfinite(mean_quality)
                or not math.isfinite(quality_m2)
                or quality_m2 < 0.0
                or not isinstance(last_updated_step, int)
                or isinstance(last_updated_step, bool)
                or last_updated_step < 0
            ):
                raise ValueError("checkpoint realised archive row is invalid")
            archive[(context_key, cell)] = _RealizedArchiveEntry(
                support_count,
                mean_quality,
                quality_m2,
                descriptor,  # type: ignore[arg-type]
                last_updated_step,
            )
        if not self.qd_enabled and archive:
            raise ValueError("Q0 checkpoint cannot contain a realised archive")
        raw_replay = state.get("replay")
        if not isinstance(raw_replay, (tuple, list)):
            raise ValueError("checkpoint replay is invalid")
        replay = tuple(RBSFTransition(**item) for item in raw_replay)
        if len(replay) > self.replay_capacity:
            raise ValueError("checkpoint replay exceeds configured capacity")
        for transition in replay:
            transition.validate(self.core.config)
        if state.get("replay_sha256") != _replay_digest(replay):
            raise ValueError("checkpoint replay digest does not match")
        step = state.get("step")
        if not isinstance(step, int) or isinstance(step, bool) or step < 0:
            raise ValueError("checkpoint selector step is invalid")
        self.core.load_state_dict(state["core"])
        self._random.setstate(state["selector_random_state"])
        self._replay = list(replay)
        self._realized_archive = archive
        self._step = step
        # Runtime admission is intentionally not portable across processes.
        self._admitted = False
        self._admission_reason = "checkpoint-loaded-requires-revalidation"
