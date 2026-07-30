"""Fail-closed high-level action boundary for an isolated C2 overlay.

The pinned C2-Explorer process owns B-spline generation and execution.  This
module deliberately exposes only selection of an already-generated candidate;
it never accepts control points, knots, or a complete trajectory from the
method process.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from aerocity_method.contracts.io import (
    canonical_sha256,
    finite_number,
    read_json_object,
    require_identifier,
    require_sha256,
)
from aerocity_method.contracts.privacy import walk_public_payload

C2_OVERLAY_SCHEMA_VERSION = "c2-overlay-action-v1"
OVERLAY_TRAJECTORY_OWNER = "c2-overlay"
RECEIPT_STATUSES = frozenset({"APPLIED", "REJECTED"})


def _identifiers(values: Any, name: str) -> tuple[str, ...]:
    result = tuple(require_identifier(str(value), name) for value in tuple(values))
    if not result:
        raise ValueError(f"{name} must not be empty")
    if len(result) != len(set(result)):
        raise ValueError(f"{name} must be unique")
    return result


def _bool_mask(values: Any, name: str) -> tuple[bool, ...]:
    result = tuple(values)
    if not result or any(not isinstance(value, bool) for value in result):
        raise ValueError(f"{name} must be a non-empty boolean sequence")
    if not any(result):
        raise ValueError(f"{name} must contain at least one legal entry")
    return result


@dataclass(frozen=True, slots=True)
class DecisionSnapshot:
    """Public candidate list and state digest for one decision window."""

    snapshot_id: str
    case_id: str
    scene: str
    decision_index: int
    source_observation_ids: tuple[str, ...]
    candidate_ids: tuple[str, ...]
    legal_mask: tuple[bool, ...]
    candidate_manifest_hash: str
    public_state_hash: str
    budget_seconds: float
    trajectory_owner: str = OVERLAY_TRAJECTORY_OWNER
    schema_version: str = C2_OVERLAY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != C2_OVERLAY_SCHEMA_VERSION:
            raise ValueError("unsupported C2 overlay schema version")
        for name in ("snapshot_id", "case_id", "scene"):
            require_identifier(getattr(self, name), name)
        if not isinstance(self.decision_index, int) or isinstance(self.decision_index, bool):
            raise ValueError("decision_index must be an integer")
        if self.decision_index < 0:
            raise ValueError("decision_index must be non-negative")
        object.__setattr__(self, "source_observation_ids", _identifiers(
            self.source_observation_ids, "source_observation_ids"
        ))
        candidate_ids = _identifiers(self.candidate_ids, "candidate_ids")
        mask = _bool_mask(self.legal_mask, "legal_mask")
        if len(candidate_ids) != len(mask):
            raise ValueError("candidate_ids and legal_mask must have the same length")
        object.__setattr__(self, "candidate_ids", candidate_ids)
        object.__setattr__(self, "legal_mask", mask)
        require_sha256(self.candidate_manifest_hash, "candidate_manifest_hash")
        require_sha256(self.public_state_hash, "public_state_hash")
        budget = finite_number(self.budget_seconds, "budget_seconds")
        if budget <= 0.0:
            raise ValueError("budget_seconds must be positive")
        object.__setattr__(self, "budget_seconds", budget)
        if self.trajectory_owner != OVERLAY_TRAJECTORY_OWNER:
            raise ValueError("C2 overlay must have exactly one trajectory owner")
        walk_public_payload(self.to_dict())

    @property
    def legal_mask_hash(self) -> str:
        return canonical_sha256(self.legal_mask)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "snapshot_id": self.snapshot_id,
            "case_id": self.case_id,
            "scene": self.scene,
            "decision_index": self.decision_index,
            "source_observation_ids": self.source_observation_ids,
            "candidate_ids": self.candidate_ids,
            "legal_mask": self.legal_mask,
            "candidate_manifest_hash": self.candidate_manifest_hash,
            "public_state_hash": self.public_state_hash,
            "budget_seconds": self.budget_seconds,
            "trajectory_owner": self.trajectory_owner,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DecisionSnapshot:
        expected = {
            "schema_version", "snapshot_id", "case_id", "scene", "decision_index",
            "source_observation_ids", "candidate_ids", "legal_mask",
            "candidate_manifest_hash", "public_state_hash", "budget_seconds",
            "trajectory_owner",
        }
        if set(payload) != expected:
            raise ValueError("DecisionSnapshot fields mismatch")
        return cls(**payload)


@dataclass(frozen=True, slots=True)
class OverlayAction:
    """A bounded selector action; no trajectory geometry is representable."""

    action_id: str
    snapshot_id: str
    candidate_id: str
    candidate_manifest_hash: str
    legal_mask_hash: str
    token_id: str
    requested_at: float
    trajectory_owner: str = OVERLAY_TRAJECTORY_OWNER
    action_kind: Literal["select_existing_candidate"] = "select_existing_candidate"
    schema_version: str = C2_OVERLAY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != C2_OVERLAY_SCHEMA_VERSION:
            raise ValueError("unsupported C2 overlay schema version")
        for name in ("action_id", "snapshot_id", "candidate_id", "token_id"):
            require_identifier(getattr(self, name), name)
        require_sha256(self.candidate_manifest_hash, "candidate_manifest_hash")
        require_sha256(self.legal_mask_hash, "legal_mask_hash")
        requested_at = finite_number(self.requested_at, "requested_at")
        if requested_at < 0.0:
            raise ValueError("requested_at must be non-negative")
        object.__setattr__(self, "requested_at", requested_at)
        if self.action_kind != "select_existing_candidate":
            raise ValueError("C2 overlay only supports existing-candidate selection")
        if self.trajectory_owner != OVERLAY_TRAJECTORY_OWNER:
            raise ValueError("C2 overlay action has an invalid trajectory owner")
        walk_public_payload(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "action_id": self.action_id,
            "snapshot_id": self.snapshot_id,
            "candidate_id": self.candidate_id,
            "candidate_manifest_hash": self.candidate_manifest_hash,
            "legal_mask_hash": self.legal_mask_hash,
            "token_id": self.token_id,
            "requested_at": self.requested_at,
            "trajectory_owner": self.trajectory_owner,
            "action_kind": self.action_kind,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> OverlayAction:
        expected = {
            "schema_version", "action_id", "snapshot_id", "candidate_id",
            "candidate_manifest_hash", "legal_mask_hash", "token_id", "requested_at",
            "trajectory_owner", "action_kind",
        }
        if set(payload) != expected:
            raise ValueError("OverlayAction fields mismatch; raw trajectories are forbidden")
        return cls(**payload)

    @property
    def digest(self) -> str:
        return canonical_sha256(self.to_dict())


@dataclass(frozen=True, slots=True)
class AppliedRouteReceipt:
    """Evidence returned by the single overlay trajectory owner."""

    receipt_id: str
    snapshot_id: str
    action_id: str
    token_id: str
    candidate_id: str
    candidate_manifest_hash: str
    trajectory_id: int
    status: str
    trajectory_owner: str = OVERLAY_TRAJECTORY_OWNER
    route_digest: str | None = None
    rejection_reason: str | None = None
    schema_version: str = C2_OVERLAY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != C2_OVERLAY_SCHEMA_VERSION:
            raise ValueError("unsupported C2 overlay schema version")
        for name in (
            "receipt_id", "snapshot_id", "action_id", "token_id", "candidate_id"
        ):
            require_identifier(getattr(self, name), name)
        require_sha256(self.candidate_manifest_hash, "candidate_manifest_hash")
        if not isinstance(self.trajectory_id, int) or isinstance(self.trajectory_id, bool):
            raise ValueError("trajectory_id must be an integer")
        if self.trajectory_id < 0:
            raise ValueError("trajectory_id must be non-negative")
        if self.status not in RECEIPT_STATUSES:
            raise ValueError("unsupported applied-route receipt status")
        if self.trajectory_owner != OVERLAY_TRAJECTORY_OWNER:
            raise ValueError("receipt must identify the sole overlay trajectory owner")
        if self.route_digest is not None:
            require_sha256(self.route_digest, "route_digest")
        if self.status == "APPLIED":
            if self.route_digest is None or self.rejection_reason is not None:
                raise ValueError("applied receipt requires route digest and no rejection reason")
        elif self.rejection_reason is None:
            raise ValueError("rejected receipt requires rejection_reason")
        walk_public_payload(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "receipt_id": self.receipt_id,
            "snapshot_id": self.snapshot_id,
            "action_id": self.action_id,
            "token_id": self.token_id,
            "candidate_id": self.candidate_id,
            "candidate_manifest_hash": self.candidate_manifest_hash,
            "trajectory_id": self.trajectory_id,
            "status": self.status,
            "trajectory_owner": self.trajectory_owner,
            "route_digest": self.route_digest,
            "rejection_reason": self.rejection_reason,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> AppliedRouteReceipt:
        expected = {
            "schema_version", "receipt_id", "snapshot_id", "action_id", "token_id",
            "candidate_id", "candidate_manifest_hash", "trajectory_id", "status",
            "trajectory_owner", "route_digest", "rejection_reason",
        }
        if set(payload) != expected:
            raise ValueError("AppliedRouteReceipt fields mismatch")
        return cls(**payload)


def issue_overlay_action(
    snapshot: DecisionSnapshot,
    *,
    action_id: str,
    candidate_id: str,
    token_id: str,
    requested_at: float,
) -> OverlayAction:
    """Issue an action only for an existing legal candidate in the snapshot."""

    try:
        index = snapshot.candidate_ids.index(candidate_id)
    except ValueError as exc:
        raise ValueError("candidate_id is not present in the DecisionSnapshot") from exc
    if not snapshot.legal_mask[index]:
        raise ValueError("candidate_id is masked illegal in the DecisionSnapshot")
    return OverlayAction(
        action_id=action_id,
        snapshot_id=snapshot.snapshot_id,
        candidate_id=candidate_id,
        candidate_manifest_hash=snapshot.candidate_manifest_hash,
        legal_mask_hash=snapshot.legal_mask_hash,
        token_id=token_id,
        requested_at=requested_at,
    )


def validate_overlay_action(snapshot: DecisionSnapshot, action: OverlayAction) -> None:
    if action.snapshot_id != snapshot.snapshot_id:
        raise ValueError("overlay action snapshot binding mismatch")
    if action.candidate_manifest_hash != snapshot.candidate_manifest_hash:
        raise ValueError("overlay action candidate manifest binding mismatch")
    if action.legal_mask_hash != snapshot.legal_mask_hash:
        raise ValueError("overlay action legal mask binding mismatch")
    if action.candidate_id not in snapshot.candidate_ids:
        raise ValueError("overlay action must select an existing candidate ID")
    if not snapshot.legal_mask[snapshot.candidate_ids.index(action.candidate_id)]:
        raise ValueError("overlay action selects a masked illegal candidate")


def validate_route_receipt(
    snapshot: DecisionSnapshot,
    action: OverlayAction,
    receipt: AppliedRouteReceipt,
) -> None:
    validate_overlay_action(snapshot, action)
    bindings = {
        "snapshot": (receipt.snapshot_id, snapshot.snapshot_id),
        "action": (receipt.action_id, action.action_id),
        "token": (receipt.token_id, action.token_id),
        "candidate": (receipt.candidate_id, action.candidate_id),
        "candidate_manifest": (receipt.candidate_manifest_hash, snapshot.candidate_manifest_hash),
    }
    for label, (observed, expected) in bindings.items():
        if observed != expected:
            raise ValueError(f"route receipt {label} binding mismatch")


def load_overlay_payload(path: str) -> dict[str, Any]:
    """Load an object while rejecting private/raw trajectory fields at the edge."""

    payload = read_json_object(path)
    forbidden = {
        "knots", "pos_pts", "yaw_pts", "yaw_dt", "control_points", "trajectory_points",
        "bspline", "full_trajectory",
    }
    present = {key for key in payload if key.casefold() in forbidden}
    if present:
        raise ValueError(f"raw trajectory fields are forbidden: {sorted(present)}")
    return payload
