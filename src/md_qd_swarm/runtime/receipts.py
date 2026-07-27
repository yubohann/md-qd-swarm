"""Episode-bound action authorization and physical execution receipts."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field

from ..contracts import EpisodeSpec, MethodSpec, VisibilityProfile

LIFECYCLE = (
    "selected",
    "admitted",
    "commanded",
    "guarded",
    "applied",
    "arrival",
    "dwell",
    "frames",
    "observation",
)


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _finite_non_negative(value: float, name: str) -> float:
    resolved = float(value)
    if not math.isfinite(resolved) or resolved < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return 0.0 if resolved == 0.0 else resolved


def _validate_descriptor_provenance(
    *,
    source: str,
    sample_count: int,
    evidence_hash: str,
    descriptor: tuple[float, float, float],
    label: str,
) -> None:
    """Reject receipts that silently substitute a planned/zero descriptor.

    A native action may only enter the archive when its descriptor is tied to
    at least one applied-pose sample and an evidence digest.  The explicit
    test-fixture source remains available for contract tests; the missing
    source is required to remain completely empty rather than carrying a
    plausible-looking value.
    """

    if source == "missing":
        if sample_count != 0 or evidence_hash or descriptor != (0.0, 0.0, 0.0):
            raise ValueError(f"{label} missing source cannot carry descriptor evidence")
        return
    if source == "native-applied-pose-v1":
        if sample_count <= 0 or not _is_sha256(evidence_hash):
            raise ValueError(f"{label} native descriptor requires samples and a SHA-256 digest")
        return
    if source == "test-fixture":
        if sample_count <= 0 or not _is_sha256(evidence_hash):
            raise ValueError(
                f"{label} test fixture descriptor requires samples and a SHA-256 digest"
            )
        return
    raise ValueError(f"{label} has unsupported descriptor source")


def realized_descriptor_evidence_hash(
    applied_agent_positions: Iterable[Iterable[tuple[float, float, float]]],
    *,
    bounds_min: tuple[float, float, float],
    bounds_max: tuple[float, float, float],
    successful_communication_events: int = 0,
    commanded_communication_events: int = 0,
    descriptor_agent_positions: (
        Iterable[Iterable[tuple[float, float, float]]] | None
    ) = None,
) -> tuple[tuple[float, float, float], str]:
    """Compute a public macro-x/y/z descriptor from applied poses.

    It deliberately has no target or evaluator inputs.  The digest binds the
    exact applied samples and packet outcomes used to produce the realised
    descriptor.  Communication belongs to the constrained policy/reward
    channels, rather than to a spatial-behavior coordinate.
    """
    samples_list: list[tuple[tuple[float, float, float], ...]] = []
    for agent_index, route in enumerate(applied_agent_positions):
        positions: list[tuple[float, float, float]] = []
        for sample_index, position in enumerate(route):
            if isinstance(position, (str, bytes)):
                raise ValueError(
                    f"applied pose {agent_index}:{sample_index} must contain three coordinates"
                )
            try:
                coordinates = tuple(position)
            except TypeError as exc:
                raise ValueError(
                    f"applied pose {agent_index}:{sample_index} must contain three coordinates"
                ) from exc
            if len(coordinates) != 3:
                raise ValueError(
                    f"applied pose {agent_index}:{sample_index} must contain three coordinates"
                )
            values = tuple(float(value) for value in coordinates)
            if any(not math.isfinite(value) for value in values):
                raise ValueError(f"applied pose {agent_index}:{sample_index} must be finite")
            positions.append(values)  # type: ignore[arg-type]
        if positions:
            samples_list.append(tuple(positions))
    samples = tuple(samples_list)
    full_flat = tuple(position for route in samples for position in route)
    if not full_flat:
        raise ValueError("realized descriptor requires at least one applied pose")
    descriptor_samples = samples
    if descriptor_agent_positions is not None:
        descriptor_rows: list[tuple[tuple[float, float, float], ...]] = []
        for agent_index, route in enumerate(descriptor_agent_positions):
            positions = tuple(tuple(float(value) for value in position) for position in route)
            if not positions or any(
                len(position) != 3 or any(not math.isfinite(value) for value in position)
                for position in positions
            ):
                raise ValueError(
                    f"descriptor pose route {agent_index} must contain finite 3-D samples"
                )
            descriptor_rows.append(positions)  # type: ignore[arg-type]
        descriptor_samples = tuple(descriptor_rows)
        if len(descriptor_samples) != len(samples):
            raise ValueError("descriptor pose routes must match applied agent routes")
    flat = tuple(position for route in descriptor_samples for position in route)
    if len(bounds_min) != 3 or len(bounds_max) != 3:
        raise ValueError("descriptor bounds must contain three coordinates")
    lower = tuple(float(value) for value in bounds_min)
    upper = tuple(float(value) for value in bounds_max)
    if any(not math.isfinite(value) for value in (*lower, *upper)):
        raise ValueError("descriptor bounds must be finite")
    spans = tuple(upper[index] - lower[index] for index in range(3))
    if any(span <= 0.0 for span in spans):
        raise ValueError("descriptor bounds must have positive spans")
    if any(
        position[index] < lower[index] or position[index] > upper[index]
        for position in (*full_flat, *flat)
        for index in range(3)
    ):
        raise ValueError("applied descriptor pose is outside the public flight bounds")
    for value, name in (
        (commanded_communication_events, "commanded_communication_events"),
        (successful_communication_events, "successful_communication_events"),
    ):
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{name} must be a non-negative integer")
    commanded = commanded_communication_events
    successful = successful_communication_events
    if commanded < 0 or successful < 0 or successful > commanded:
        raise ValueError("communication event counts are inconsistent")
    descriptor = tuple(
        sum((position[axis] - lower[axis]) / spans[axis] for position in flat)
        / len(flat)
        for axis in range(3)
    )
    payload = {
        "applied_agent_positions": samples,
        "descriptor_agent_positions": descriptor_samples,
        "bounds_min": lower,
        "bounds_max": upper,
        "successful_communication_events": successful,
        "commanded_communication_events": commanded,
        "descriptor": descriptor,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return descriptor, hashlib.sha256(encoded).hexdigest()


def _validate_routes(
    routes: tuple[tuple[str, ...], ...], headings: tuple[tuple[float, ...], ...]
) -> None:
    if not routes or any(not route for route in routes):
        raise ValueError("each agent requires a non-empty route")
    if len(headings) != len(routes):
        raise ValueError("each agent route requires one heading chain")
    for route, route_headings in zip(routes, headings, strict=True):
        if len(route_headings) != len(route):
            raise ValueError("each waypoint needs one heading command")
        if any(not isinstance(pose_id, str) or not pose_id.strip() for pose_id in route):
            raise ValueError("route pose IDs must be non-empty")
        if any(not math.isfinite(float(heading)) for heading in route_headings):
            raise ValueError("route headings must be finite")


def _validate_action_fields(
    action_id: str,
    method_hash: str,
    context_hash: str,
    action_budget_s: float,
    descriptor: tuple[float, float, float],
    routes: tuple[tuple[str, ...], ...],
    headings: tuple[tuple[float, ...], ...],
    region_subtask_ids: tuple[str, ...] = (),
    communication_pose_ids: tuple[tuple[str, ...], ...] = (),
) -> None:
    if not isinstance(action_id, str) or not action_id.strip():
        raise ValueError("action_id must be non-empty")
    if not _is_sha256(context_hash):
        raise ValueError("context_hash must be a lowercase SHA-256 digest")
    if not _is_sha256(method_hash):
        raise ValueError("method_hash must be a lowercase SHA-256 digest")
    _finite_non_negative(action_budget_s, "action_budget_s")
    if len(descriptor) != 3 or any(
        not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0
        for value in descriptor
    ):
        raise ValueError("descriptor must contain three finite values in [0, 1]")
    _validate_routes(routes, headings)
    if region_subtask_ids:
        if len(region_subtask_ids) != len(routes) or any(
            not isinstance(item, str) or not item.strip() for item in region_subtask_ids
        ):
            raise ValueError("region subtasks require one non-empty ID per agent")
    if communication_pose_ids:
        if len(communication_pose_ids) != len(routes):
            raise ValueError("communication events require one chain per agent")
        for route, events in zip(routes, communication_pose_ids, strict=True):
            if any(not event or event not in route for event in events):
                raise ValueError("communication event pose must occur on that agent route")


@dataclass(frozen=True, slots=True)
class ActionProposal:
    """Method output containing public geometry but no private episode identity."""

    action_id: str
    episode_public_hash: str
    method_hash: str
    context_hash: str
    action_budget_s: float
    descriptor: tuple[float, float, float]
    agent_route_pose_ids: tuple[tuple[str, ...], ...]
    agent_route_headings_deg: tuple[tuple[float, ...], ...]
    agent_region_subtask_ids: tuple[str, ...] = ()
    agent_communication_pose_ids: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self) -> None:
        if not _is_sha256(self.episode_public_hash):
            raise ValueError("episode_public_hash must be a lowercase SHA-256 digest")
        _validate_action_fields(
            self.action_id,
            self.method_hash,
            self.context_hash,
            self.action_budget_s,
            self.descriptor,
            self.agent_route_pose_ids,
            self.agent_route_headings_deg,
            self.agent_region_subtask_ids,
            self.agent_communication_pose_ids,
        )
        object.__setattr__(self, "action_budget_s", float(self.action_budget_s))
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

    def digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(payload).hexdigest()

    def behavior_digest(self) -> str:
        """Hash the commanded behavior without the selector's sequence-only action ID."""
        payload = asdict(self)
        payload.pop("action_id")
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()

    @property
    def route_commands(self) -> tuple[tuple[str, float], ...]:
        return tuple(
            (pose_id, heading)
            for route, headings in zip(
                self.agent_route_pose_ids, self.agent_route_headings_deg, strict=True
            )
            for pose_id, heading in zip(route, headings, strict=True)
        )


@dataclass(frozen=True, slots=True)
class ActionToken:
    action_id: str
    episode_hash: str
    episode_public_hash: str
    method_hash: str
    context_hash: str
    action_budget_s: float
    descriptor: tuple[float, float, float]
    agent_route_pose_ids: tuple[tuple[str, ...], ...]
    agent_route_headings_deg: tuple[tuple[float, ...], ...]
    agent_region_subtask_ids: tuple[str, ...] = ()
    agent_communication_pose_ids: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self) -> None:
        if not _is_sha256(self.episode_hash):
            raise ValueError("episode_hash must be a lowercase SHA-256 digest")
        if not _is_sha256(self.episode_public_hash):
            raise ValueError("episode_public_hash must be a lowercase SHA-256 digest")
        _validate_action_fields(
            self.action_id,
            self.method_hash,
            self.context_hash,
            self.action_budget_s,
            self.descriptor,
            self.agent_route_pose_ids,
            self.agent_route_headings_deg,
            self.agent_region_subtask_ids,
            self.agent_communication_pose_ids,
        )
        object.__setattr__(self, "action_budget_s", float(self.action_budget_s))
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

    @property
    def route_commands(self) -> tuple[tuple[str, float], ...]:
        return tuple(
            (pose_id, heading)
            for route, headings in zip(
                self.agent_route_pose_ids, self.agent_route_headings_deg, strict=True
            )
            for pose_id, heading in zip(route, headings, strict=True)
        )

    def digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(payload).hexdigest()

    def behavior_digest(self) -> str:
        """Hash the authorized behavior without the selector's sequence-only action ID."""
        payload = asdict(self)
        payload.pop("action_id")
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()


def authorize_action(
    episode: EpisodeSpec, method: MethodSpec, proposal: ActionProposal
) -> ActionToken:
    """Bind a public method proposal to the private runtime episode identity."""
    if method.episode_public_hash != episode.public_hash:
        raise ValueError("MethodSpec belongs to another public episode")
    if proposal.episode_public_hash != episode.public_hash:
        raise ValueError("action proposal belongs to another public episode")
    if proposal.method_hash != method.method_hash:
        raise ValueError("action proposal contradicts MethodSpec")
    if proposal.action_budget_s > episode.time_budget_s:
        raise ValueError("action proposal exceeds the episode time budget")
    if len(proposal.agent_route_pose_ids) != episode.fleet_size:
        raise ValueError("action proposal does not contain the full fleet route")
    if method.cooperation_requirement == "required" and episode.fleet_size > 1:
        if len(proposal.agent_region_subtask_ids) != episode.fleet_size:
            raise ValueError("cooperative action requires one region subtask per agent")
        if len(proposal.agent_communication_pose_ids) != episode.fleet_size:
            raise ValueError("cooperative action requires planned communication events")
    return ActionToken(
        proposal.action_id,
        episode.episode_hash,
        episode.public_hash,
        method.method_hash,
        proposal.context_hash,
        proposal.action_budget_s,
        proposal.descriptor,
        proposal.agent_route_pose_ids,
        proposal.agent_route_headings_deg,
        proposal.agent_region_subtask_ids,
        proposal.agent_communication_pose_ids,
    )


@dataclass(frozen=True, slots=True)
class ActionReceipt:
    episode_hash: str
    token_digest: str
    stages: tuple[str, ...]
    inside_frustum_ids: frozenset[str] = field(default_factory=frozenset)
    semantic_depth_confirmed_ids: frozenset[str] = field(default_factory=frozenset)
    elapsed_s: float = 0.0
    communication_bytes: int = 0
    communication_latency_ms: float = 0.0
    communication_packet_loss_rate: float = 0.0
    map_staleness_s: float = 0.0
    connectivity_edges: tuple[tuple[str, str], ...] = ()
    energy_j: float = 0.0
    collision_count: int = 0
    guard_intervention_count: int = 0
    false_positive_count: int = 0
    duplicate_coverage_fraction: float = 0.0
    timed_out: bool = False
    return_failed: bool = False
    realized_spatial_coverage_fraction: float = 0.0
    realized_vertical_coverage_fraction: float = 0.0
    realized_descriptor_evidence_hash: str = ""
    realized_descriptor_sample_count: int = 0
    realized_descriptor_source: str = "missing"
    realized_descriptor: tuple[float, float, float] = (0.0, 0.0, 0.0)
    visibility_profile: VisibilityProfile = "clear"
    perception_frame_count: int = 0
    rgb_frame_count: int = 0
    perception_evidence_sha256: str = ""

    def __post_init__(self) -> None:
        if not _is_sha256(self.episode_hash):
            raise ValueError("receipt episode_hash must be a lowercase SHA-256 digest")
        if not _is_sha256(self.token_digest):
            raise ValueError("receipt token_digest must be a lowercase SHA-256 digest")
        object.__setattr__(self, "stages", tuple(self.stages))
        object.__setattr__(self, "inside_frustum_ids", frozenset(self.inside_frustum_ids))
        object.__setattr__(
            self,
            "semantic_depth_confirmed_ids",
            frozenset(self.semantic_depth_confirmed_ids),
        )
        object.__setattr__(
            self,
            "connectivity_edges",
            tuple(tuple(edge) for edge in self.connectivity_edges),
        )
        if self.stages != LIFECYCLE:
            raise ValueError("receipt requires the complete lifecycle in exact order")
        if not self.semantic_depth_confirmed_ids.issubset(self.inside_frustum_ids):
            raise ValueError("semantic/depth confirmations must be inside the camera frustum")
        for name in (
            "elapsed_s",
            "communication_latency_ms",
            "communication_packet_loss_rate",
            "map_staleness_s",
            "energy_j",
            "duplicate_coverage_fraction",
            "realized_spatial_coverage_fraction",
            "realized_vertical_coverage_fraction",
        ):
            object.__setattr__(self, name, _finite_non_negative(getattr(self, name), name))
        if not isinstance(self.communication_bytes, int) or isinstance(
            self.communication_bytes, bool
        ) or self.communication_bytes < 0:
            raise ValueError("communication_bytes must be a non-negative integer")
        if not 0.0 <= self.communication_packet_loss_rate <= 1.0:
            raise ValueError("communication_packet_loss_rate must be in [0, 1]")
        if not 0.0 <= self.duplicate_coverage_fraction <= 1.0:
            raise ValueError("duplicate_coverage_fraction must be in [0, 1]")
        if not 0.0 <= self.realized_spatial_coverage_fraction <= 1.0:
            raise ValueError("realized_spatial_coverage_fraction must be in [0, 1]")
        if not 0.0 <= self.realized_vertical_coverage_fraction <= 1.0:
            raise ValueError("realized_vertical_coverage_fraction must be in [0, 1]")
        if self.realized_descriptor_evidence_hash and not _is_sha256(
            self.realized_descriptor_evidence_hash
        ):
            raise ValueError("realized_descriptor_evidence_hash must be a SHA-256 digest")
        if (
            not isinstance(self.realized_descriptor_sample_count, int)
            or isinstance(self.realized_descriptor_sample_count, bool)
            or self.realized_descriptor_sample_count < 0
        ):
            raise ValueError("realized_descriptor_sample_count must be non-negative")
        if self.realized_descriptor_source not in {
            "missing",
            "native-applied-pose-v1",
            "test-fixture",
        }:
            raise ValueError("unsupported realized descriptor source")
        if len(self.realized_descriptor) != 3 or any(
            not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0
            for value in self.realized_descriptor
        ):
            raise ValueError("realized_descriptor must contain three values in [0, 1]")
        _validate_descriptor_provenance(
            source=self.realized_descriptor_source,
            sample_count=self.realized_descriptor_sample_count,
            evidence_hash=self.realized_descriptor_evidence_hash,
            descriptor=tuple(float(value) for value in self.realized_descriptor),
            label="action receipt descriptor",
        )
        if self.visibility_profile not in ("clear", "haze", "smoke"):
            raise ValueError("receipt visibility profile must be clear, haze, or smoke")
        for name in ("perception_frame_count", "rgb_frame_count"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.rgb_frame_count > self.perception_frame_count:
            raise ValueError("RGB frame count cannot exceed perception frame count")
        if self.perception_frame_count == 0:
            if self.rgb_frame_count != 0 or self.perception_evidence_sha256:
                raise ValueError("empty perception evidence cannot carry frames or a hash")
        elif not _is_sha256(self.perception_evidence_sha256):
            raise ValueError("perception evidence must carry a SHA-256 digest")
        if self.visibility_profile != "clear" and (
            self.perception_frame_count == 0
            or self.rgb_frame_count != self.perception_frame_count
        ):
            raise ValueError("haze/smoke receipts require RGB evidence for every frame")
        for name in ("collision_count", "guard_intervention_count", "false_positive_count"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in ("timed_out", "return_failed"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean")
        if any(
            not isinstance(target_id, str) or not target_id
            for target_id in self.inside_frustum_ids
        ):
            raise ValueError("inside-frustum target IDs must be non-empty strings")
        for edge in self.connectivity_edges:
            if len(edge) != 2 or not edge[0] or not edge[1] or edge[0] == edge[1]:
                raise ValueError("connectivity edges require two distinct non-empty agent IDs")

    def is_complete(self) -> bool:
        return self.stages == LIFECYCLE

    def digest(self) -> str:
        """Hash the complete private receipt without exposing its target-ID sets."""
        payload = asdict(self)
        payload["inside_frustum_ids"] = sorted(self.inside_frustum_ids)
        payload["semantic_depth_confirmed_ids"] = sorted(
            self.semantic_depth_confirmed_ids
        )
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class PublicActionOutcome:
    """Method-safe outcome from anonymous detector tracks and public telemetry."""

    episode_public_hash: str
    method_hash: str
    proposal_digest: str
    action_token_sha256: str
    receipt_sha256: str
    detector_track_count: int
    detector_confirmed_track_count: int
    detector_new_confirmed_track_count: int
    detector_evidence_sha256: str
    false_positive_penalty: float
    elapsed_s: float
    communication_bytes: int
    communication_latency_ms: float
    communication_packet_loss_rate: float
    map_staleness_s: float
    energy_j: float = 0.0
    collision_count: int = 0
    guard_intervention_count: int = 0
    duplicate_coverage_fraction: float = 0.0
    timed_out: bool = False
    return_failed: bool = False
    realized_spatial_coverage_fraction: float = 0.0
    realized_vertical_coverage_fraction: float = 0.0
    realized_descriptor_evidence_hash: str = ""
    realized_descriptor_sample_count: int = 0
    realized_descriptor_source: str = "missing"
    realized_descriptor: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if not _is_sha256(self.episode_public_hash):
            raise ValueError("outcome episode_public_hash must be a SHA-256 digest")
        if not _is_sha256(self.method_hash):
            raise ValueError("outcome method_hash must be a SHA-256 digest")
        if not _is_sha256(self.proposal_digest):
            raise ValueError("outcome proposal_digest must be a SHA-256 digest")
        if not _is_sha256(self.action_token_sha256):
            raise ValueError("outcome action_token_sha256 must be a SHA-256 digest")
        if not _is_sha256(self.receipt_sha256):
            raise ValueError("outcome receipt_sha256 must be a SHA-256 digest")
        for name in (
            "detector_track_count",
            "detector_confirmed_track_count",
            "detector_new_confirmed_track_count",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.detector_confirmed_track_count > self.detector_track_count:
            raise ValueError("confirmed detector tracks cannot exceed observed tracks")
        if self.detector_new_confirmed_track_count > self.detector_confirmed_track_count:
            raise ValueError("new confirmed tracks cannot exceed all confirmed tracks")
        if not _is_sha256(self.detector_evidence_sha256):
            raise ValueError("detector evidence must carry a SHA-256 digest")
        for name in (
            "elapsed_s",
            "communication_latency_ms",
            "communication_packet_loss_rate",
            "map_staleness_s",
            "energy_j",
            "duplicate_coverage_fraction",
            "false_positive_penalty",
            "realized_spatial_coverage_fraction",
            "realized_vertical_coverage_fraction",
        ):
            object.__setattr__(self, name, _finite_non_negative(getattr(self, name), name))
        if not isinstance(self.communication_bytes, int) or isinstance(
            self.communication_bytes, bool
        ) or self.communication_bytes < 0:
            raise ValueError("communication_bytes must be a non-negative integer")
        if not 0.0 <= self.communication_packet_loss_rate <= 1.0:
            raise ValueError("communication_packet_loss_rate must be in [0, 1]")
        if not 0.0 <= self.duplicate_coverage_fraction <= 1.0:
            raise ValueError("duplicate_coverage_fraction must be in [0, 1]")
        if not 0.0 <= self.false_positive_penalty <= 1.0:
            raise ValueError("false_positive_penalty must be in [0, 1]")
        if not 0.0 <= self.realized_spatial_coverage_fraction <= 1.0:
            raise ValueError("realized_spatial_coverage_fraction must be in [0, 1]")
        if not 0.0 <= self.realized_vertical_coverage_fraction <= 1.0:
            raise ValueError("realized_vertical_coverage_fraction must be in [0, 1]")
        if self.realized_descriptor_evidence_hash and not _is_sha256(
            self.realized_descriptor_evidence_hash
        ):
            raise ValueError("realized_descriptor_evidence_hash must be a SHA-256 digest")
        if (
            not isinstance(self.realized_descriptor_sample_count, int)
            or isinstance(self.realized_descriptor_sample_count, bool)
            or self.realized_descriptor_sample_count < 0
        ):
            raise ValueError("realized_descriptor_sample_count must be non-negative")
        if self.realized_descriptor_source not in {
            "missing",
            "native-applied-pose-v1",
            "test-fixture",
        }:
            raise ValueError("unsupported realized descriptor source")
        if len(self.realized_descriptor) != 3 or any(
            not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0
            for value in self.realized_descriptor
        ):
            raise ValueError("realized_descriptor must contain three values in [0, 1]")
        _validate_descriptor_provenance(
            source=self.realized_descriptor_source,
            sample_count=self.realized_descriptor_sample_count,
            evidence_hash=self.realized_descriptor_evidence_hash,
            descriptor=tuple(float(value) for value in self.realized_descriptor),
            label="public outcome descriptor",
        )
        for name in ("collision_count", "guard_intervention_count"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in ("timed_out", "return_failed"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean")


def project_outcome(
    proposal: ActionProposal,
    token: ActionToken,
    receipt: ActionReceipt,
    *,
    admissible_inside_ids: frozenset[str],
    detector_track_count: int,
    detector_confirmed_track_count: int,
    detector_new_confirmed_track_count: int,
    detector_evidence_sha256: str,
) -> PublicActionOutcome:
    """Validate private evidence, then project an independent public detector result."""
    public_fields_match = (
        token.action_id == proposal.action_id
        and token.episode_public_hash == proposal.episode_public_hash
        and token.method_hash == proposal.method_hash
        and token.context_hash == proposal.context_hash
        and token.action_budget_s == proposal.action_budget_s
        and token.descriptor == proposal.descriptor
        and token.agent_route_pose_ids == proposal.agent_route_pose_ids
        and token.agent_route_headings_deg == proposal.agent_route_headings_deg
        and token.agent_region_subtask_ids == proposal.agent_region_subtask_ids
        and token.agent_communication_pose_ids == proposal.agent_communication_pose_ids
    )
    if not public_fields_match:
        raise ValueError("action token does not authorize this method proposal")
    if receipt.episode_hash != token.episode_hash or receipt.token_digest != token.digest():
        raise ValueError("physical receipt does not match the authorized action token")
    if receipt.elapsed_s > token.action_budget_s:
        raise ValueError("physical receipt exceeds the authorized action budget")
    if (
        receipt.realized_descriptor_source == "missing"
        or receipt.realized_descriptor_sample_count <= 0
    ):
        raise ValueError("physical receipt lacks applied-pose descriptor evidence")
    if not receipt.inside_frustum_ids.issubset(admissible_inside_ids):
        raise ValueError("physical frustum evidence is outside the admitted N3 opportunity set")
    return PublicActionOutcome(
        episode_public_hash=proposal.episode_public_hash,
        method_hash=proposal.method_hash,
        proposal_digest=proposal.digest(),
        action_token_sha256=token.digest(),
        receipt_sha256=receipt.digest(),
        detector_track_count=detector_track_count,
        detector_confirmed_track_count=detector_confirmed_track_count,
        detector_new_confirmed_track_count=detector_new_confirmed_track_count,
        detector_evidence_sha256=detector_evidence_sha256,
        false_positive_penalty=1.0 - math.exp(-receipt.false_positive_count),
        elapsed_s=receipt.elapsed_s,
        communication_bytes=receipt.communication_bytes,
        communication_latency_ms=receipt.communication_latency_ms,
        communication_packet_loss_rate=receipt.communication_packet_loss_rate,
        map_staleness_s=receipt.map_staleness_s,
        energy_j=receipt.energy_j,
        collision_count=receipt.collision_count,
        guard_intervention_count=receipt.guard_intervention_count,
        duplicate_coverage_fraction=receipt.duplicate_coverage_fraction,
        timed_out=receipt.timed_out,
        return_failed=receipt.return_failed,
        realized_spatial_coverage_fraction=receipt.realized_spatial_coverage_fraction,
        realized_vertical_coverage_fraction=receipt.realized_vertical_coverage_fraction,
        realized_descriptor_evidence_hash=receipt.realized_descriptor_evidence_hash,
        realized_descriptor_sample_count=receipt.realized_descriptor_sample_count,
        realized_descriptor_source=receipt.realized_descriptor_source,
        realized_descriptor=receipt.realized_descriptor,
    )


class ReceiptBuilder:
    """Build one receipt while rejecting skipped or reordered physical stages."""

    def __init__(
        self,
        token: ActionToken,
        *,
        test_only_allow_direct_ids: bool = False,
    ) -> None:
        self._token = token
        self._test_only_allow_direct_ids = bool(test_only_allow_direct_ids)
        self._stages: list[str] = []
        self._inside: frozenset[str] = frozenset()
        self._confirmed: frozenset[str] = frozenset()
        self._elapsed_s = 0.0
        self._communication_bytes = 0
        self._communication_latency_ms = 0.0
        self._communication_packet_loss_rate = 0.0
        self._map_staleness_s = 0.0
        self._connectivity_edges: tuple[tuple[str, str], ...] = ()
        self._energy_j = 0.0
        self._collision_count = 0
        self._guard_intervention_count = 0
        self._false_positive_count = 0
        self._duplicate_coverage_fraction = 0.0
        self._timed_out = False
        self._return_failed = False
        self._realized_spatial_coverage_fraction = 0.0
        self._realized_vertical_coverage_fraction = 0.0
        self._realized_descriptor_evidence_hash = ""
        self._realized_descriptor_sample_count = 0
        self._realized_descriptor_source = "missing"
        self._realized_descriptor = (0.0, 0.0, 0.0)
        self._visibility_profile: VisibilityProfile = "clear"
        self._perception_frame_count = 0
        self._rgb_frame_count = 0
        self._perception_evidence_sha256 = ""
        self._has_observation = False

    def advance(self, stage: str) -> ReceiptBuilder:
        expected = LIFECYCLE[len(self._stages)] if len(self._stages) < len(LIFECYCLE) else None
        if stage != expected:
            raise ValueError(f"expected lifecycle stage {expected!r}, got {stage!r}")
        self._stages.append(stage)
        return self

    def observe(
        self,
        inside_frustum_ids: Iterable[str],
        confirmed_ids: Iterable[str],
        elapsed_s: float,
        *,
        communication_bytes: int = 0,
        communication_latency_ms: float = 0.0,
        communication_packet_loss_rate: float = 0.0,
        map_staleness_s: float = 0.0,
        connectivity_edges: Iterable[tuple[str, str]] = (),
        energy_j: float = 0.0,
        collision_count: int = 0,
        guard_intervention_count: int = 0,
        false_positive_count: int = 0,
        duplicate_coverage_fraction: float = 0.0,
        timed_out: bool = False,
        return_failed: bool = False,
        realized_spatial_coverage_fraction: float = 0.0,
        realized_vertical_coverage_fraction: float = 0.0,
    ) -> ReceiptBuilder:
        """Inject evaluator IDs only in an explicitly marked test fixture."""
        if not self._test_only_allow_direct_ids:
            raise ValueError(
                "direct target-ID observation is test-only; use observe_perception"
            )
        return self._record_observation(
            inside_frustum_ids,
            confirmed_ids,
            elapsed_s,
            communication_bytes=communication_bytes,
            communication_latency_ms=communication_latency_ms,
            communication_packet_loss_rate=communication_packet_loss_rate,
            map_staleness_s=map_staleness_s,
            connectivity_edges=connectivity_edges,
            energy_j=energy_j,
            collision_count=collision_count,
            guard_intervention_count=guard_intervention_count,
            false_positive_count=false_positive_count,
            duplicate_coverage_fraction=duplicate_coverage_fraction,
            timed_out=timed_out,
            return_failed=return_failed,
            realized_spatial_coverage_fraction=realized_spatial_coverage_fraction,
            realized_vertical_coverage_fraction=realized_vertical_coverage_fraction,
            realized_descriptor_evidence_hash=hashlib.sha256(b"test-fixture").hexdigest(),
            realized_descriptor_sample_count=1,
            realized_descriptor_source="test-fixture",
            realized_descriptor=(0.0, 0.0, 0.0),
        )

    def _record_observation(
        self,
        inside_frustum_ids: Iterable[str],
        confirmed_ids: Iterable[str],
        elapsed_s: float,
        *,
        communication_bytes: int = 0,
        communication_latency_ms: float = 0.0,
        communication_packet_loss_rate: float = 0.0,
        map_staleness_s: float = 0.0,
        connectivity_edges: Iterable[tuple[str, str]] = (),
        energy_j: float = 0.0,
        collision_count: int = 0,
        guard_intervention_count: int = 0,
        false_positive_count: int = 0,
        duplicate_coverage_fraction: float = 0.0,
        timed_out: bool = False,
        return_failed: bool = False,
        realized_spatial_coverage_fraction: float = 0.0,
        realized_vertical_coverage_fraction: float = 0.0,
        realized_descriptor_evidence_hash: str = "",
        realized_descriptor_sample_count: int = 0,
        realized_descriptor_source: str = "missing",
        realized_descriptor: tuple[float, float, float] = (0.0, 0.0, 0.0),
        visibility_profile: VisibilityProfile = "clear",
        perception_frame_count: int = 0,
        rgb_frame_count: int = 0,
        perception_evidence_sha256: str = "",
    ) -> ReceiptBuilder:
        if tuple(self._stages) != LIFECYCLE:
            raise ValueError("observations require the complete physical lifecycle")
        if self._has_observation:
            raise ValueError("an action receipt can contain only one observation summary")
        self._inside = frozenset(str(item) for item in inside_frustum_ids)
        self._confirmed = frozenset(str(item) for item in confirmed_ids)
        self._elapsed_s = float(elapsed_s)
        self._communication_bytes = communication_bytes
        self._communication_latency_ms = float(communication_latency_ms)
        self._communication_packet_loss_rate = float(communication_packet_loss_rate)
        self._map_staleness_s = float(map_staleness_s)
        self._connectivity_edges = tuple(
            (str(left), str(right)) for left, right in connectivity_edges
        )
        self._energy_j = float(energy_j)
        self._collision_count = collision_count
        self._guard_intervention_count = guard_intervention_count
        self._false_positive_count = false_positive_count
        self._duplicate_coverage_fraction = float(duplicate_coverage_fraction)
        self._timed_out = timed_out
        self._return_failed = return_failed
        self._realized_spatial_coverage_fraction = float(realized_spatial_coverage_fraction)
        self._realized_vertical_coverage_fraction = float(realized_vertical_coverage_fraction)
        self._realized_descriptor_evidence_hash = str(realized_descriptor_evidence_hash)
        self._realized_descriptor_sample_count = realized_descriptor_sample_count
        self._realized_descriptor_source = realized_descriptor_source
        self._realized_descriptor = tuple(float(value) for value in realized_descriptor)
        self._visibility_profile = visibility_profile
        self._perception_frame_count = perception_frame_count
        self._rgb_frame_count = rgb_frame_count
        self._perception_evidence_sha256 = perception_evidence_sha256
        self._has_observation = True
        return self

    def observe_perception(
        self,
        snapshot: object,
        elapsed_s: float,
        *,
        communication_bytes: int = 0,
        communication_latency_ms: float = 0.0,
        communication_packet_loss_rate: float = 0.0,
        map_staleness_s: float = 0.0,
        connectivity_edges: Iterable[tuple[str, str]] = (),
        energy_j: float = 0.0,
        collision_count: int = 0,
        guard_intervention_count: int = 0,
        false_positive_count: int = 0,
        duplicate_coverage_fraction: float = 0.0,
        timed_out: bool = False,
        return_failed: bool = False,
        realized_spatial_coverage_fraction: float = 0.0,
        realized_vertical_coverage_fraction: float = 0.0,
        realized_descriptor_evidence_hash: str = "",
        realized_descriptor_sample_count: int = 0,
        realized_descriptor_source: str = "missing",
        realized_descriptor: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> ReceiptBuilder:
        """Attach the evaluator's measured N4/N5 snapshot without recounting IDs."""
        from .perception import ConfirmationSnapshot

        if not isinstance(snapshot, ConfirmationSnapshot):
            raise TypeError("snapshot must be a ConfirmationSnapshot")
        if snapshot.action_token_sha256 != self._token.digest():
            raise ValueError(
                "perception snapshot is not bound to the authorized action token"
            )
        return self._record_observation(
            snapshot.inside_frustum_ids,
            snapshot.confirmed_ids,
            elapsed_s,
            communication_bytes=communication_bytes,
            communication_latency_ms=communication_latency_ms,
            communication_packet_loss_rate=communication_packet_loss_rate,
            map_staleness_s=map_staleness_s,
            connectivity_edges=connectivity_edges,
            energy_j=energy_j,
            collision_count=collision_count,
            guard_intervention_count=guard_intervention_count,
            false_positive_count=false_positive_count,
            duplicate_coverage_fraction=duplicate_coverage_fraction,
            timed_out=timed_out,
            return_failed=return_failed,
            realized_spatial_coverage_fraction=realized_spatial_coverage_fraction,
            realized_vertical_coverage_fraction=realized_vertical_coverage_fraction,
            realized_descriptor_evidence_hash=realized_descriptor_evidence_hash,
            realized_descriptor_sample_count=realized_descriptor_sample_count,
            realized_descriptor_source=realized_descriptor_source,
            realized_descriptor=realized_descriptor,
            visibility_profile=snapshot.visibility_profile,
            perception_frame_count=snapshot.perception_frame_count,
            rgb_frame_count=snapshot.rgb_frame_count,
            perception_evidence_sha256=snapshot.perception_evidence_sha256,
        )

    def build(self) -> ActionReceipt:
        if tuple(self._stages) != LIFECYCLE:
            raise ValueError("cannot finalize an incomplete action receipt")
        if not self._has_observation:
            raise ValueError("cannot finalize a receipt without an observation summary")
        return ActionReceipt(
            self._token.episode_hash,
            self._token.digest(),
            tuple(self._stages),
            self._inside,
            self._confirmed,
            self._elapsed_s,
            self._communication_bytes,
            self._communication_latency_ms,
            self._communication_packet_loss_rate,
            self._map_staleness_s,
            self._connectivity_edges,
            self._energy_j,
            self._collision_count,
            self._guard_intervention_count,
            self._false_positive_count,
            self._duplicate_coverage_fraction,
            self._timed_out,
            self._return_failed,
            self._realized_spatial_coverage_fraction,
            self._realized_vertical_coverage_fraction,
            self._realized_descriptor_evidence_hash,
            self._realized_descriptor_sample_count,
            self._realized_descriptor_source,
            self._realized_descriptor,
            self._visibility_profile,
            self._perception_frame_count,
            self._rgb_frame_count,
            self._perception_evidence_sha256,
        )
