"""Strict text-wire codec for the isolated C2 high-level overlay.

The C++ overlay has no JSON library and therefore publishes bounded key-value
messages on ROS ``std_msgs/String`` topics.  This helper makes that transport
fail closed.  It represents candidate selection only and deliberately has no
field that could carry B-spline control points, knots, or a raw route.
"""

# ruff: noqa: B905

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

SCHEMA_VERSION = "c2-overlay-action-v1"
TRAJECTORY_OWNER = "c2-overlay"
ACTION_KIND = "select_existing_candidate"

_IDENTIFIER = re.compile(r"^[A-Za-z0-9_-]{1,160}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_NON_NEGATIVE_INTEGER = re.compile(r"^\d+$")
_CANDIDATE = re.compile(r"^([A-Za-z][A-Za-z0-9_-]{0,80})_(-?\d+)$")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256((encoded + "\n").encode("utf-8")).hexdigest()


def _require_identifier(value: str, field: str) -> str:
    if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
        raise ValueError(field + " must be an ASCII identifier")
    return value


def _require_sha256(value: str, field: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(field + " must be a lowercase SHA-256 digest")
    return value


def _parse_non_negative_float(value: str, field: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(field + " must be numeric") from exc
    if not math.isfinite(parsed) or parsed < 0.0:
        raise ValueError(field + " must be finite and non-negative")
    return parsed


def _parse_fields(
    payload: str,
    expected: Iterable[str],
    *,
    allow_empty: Iterable[str] = (),
) -> dict[str, str]:
    expected_set = set(expected)
    empty_set = set(allow_empty)
    if not isinstance(payload, str) or not payload or len(payload) > 4096:
        raise ValueError("wire payload must be non-empty and bounded")
    if _CONTROL.search(payload):
        raise ValueError("wire payload must not contain control characters")
    result: dict[str, str] = {}
    for raw in payload.split(";"):
        if raw.count("=") != 1:
            raise ValueError("wire field must contain exactly one equals sign")
        key, value = raw.split("=", 1)
        if key not in expected_set or key in result:
            raise ValueError("wire field names mismatch")
        if not value and key not in empty_set:
            raise ValueError("wire field must not be empty: " + key)
        result[key] = value
    if set(result) != expected_set:
        raise ValueError("wire field names mismatch")
    return result


def _csv_identifiers(value: str, field: str) -> tuple[str, ...]:
    parts = tuple(value.split(","))
    if not parts:
        raise ValueError(field + " must not be empty")
    for item in parts:
        _require_identifier(item, field)
    if len(parts) != len(set(parts)):
        raise ValueError(field + " must be unique")
    return parts


@dataclass(frozen=True)
class OverlaySnapshotWire:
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

    @property
    def candidate_kind(self) -> str:
        parsed = _CANDIDATE.fullmatch(self.candidate_ids[0])
        if parsed is None:  # Guarded in ``parse_snapshot``; keeps type checkers honest.
            raise ValueError("candidate ID format is invalid")
        return parsed.group(1)

    @property
    def legal_mask_hash(self) -> str:
        return _canonical_sha256(list(self.legal_mask))


def parse_snapshot(payload: str) -> OverlaySnapshotWire:
    fields = _parse_fields(
        payload,
        (
            "schema_version",
            "snapshot_id",
            "case_id",
            "scene",
            "decision_index",
            "source_observation_ids",
            "candidate_ids",
            "legal_mask",
            "candidate_manifest_hash",
            "public_state_hash",
            "budget_seconds",
            "trajectory_owner",
        ),
    )
    if fields["schema_version"] != SCHEMA_VERSION:
        raise ValueError("snapshot schema version mismatch")
    if fields["trajectory_owner"] != TRAJECTORY_OWNER:
        raise ValueError("snapshot trajectory owner mismatch")
    for field in ("snapshot_id", "case_id", "scene"):
        _require_identifier(fields[field], field)
    if _NON_NEGATIVE_INTEGER.fullmatch(fields["decision_index"]) is None:
        raise ValueError("decision_index must be a non-negative integer")
    candidates = _csv_identifiers(fields["candidate_ids"], "candidate_ids")
    parsed_candidates = tuple(_CANDIDATE.fullmatch(candidate) for candidate in candidates)
    if any(item is None for item in parsed_candidates):
        raise ValueError("candidate IDs must be kind_integer")
    candidate_kinds = {item.group(1) for item in parsed_candidates if item is not None}
    if len(candidate_kinds) != 1:
        raise ValueError("candidate IDs must have a single kind")
    raw_mask = tuple(fields["legal_mask"].split(","))
    if len(raw_mask) != len(candidates) or any(item not in {"0", "1"} for item in raw_mask):
        raise ValueError("legal_mask must align with candidate_ids using 0 or 1")
    legal_mask = tuple(item == "1" for item in raw_mask)
    if not any(legal_mask):
        raise ValueError("legal_mask must contain a legal candidate")
    manifest_hash = _require_sha256(fields["candidate_manifest_hash"], "candidate_manifest_hash")
    expected_manifest_hash = _canonical_sha256(
        {"candidate_ids": list(candidates), "candidate_kind": next(iter(candidate_kinds))}
    )
    if manifest_hash != expected_manifest_hash:
        raise ValueError("candidate_manifest_hash does not bind candidate IDs")
    return OverlaySnapshotWire(
        snapshot_id=fields["snapshot_id"],
        case_id=fields["case_id"],
        scene=fields["scene"],
        decision_index=int(fields["decision_index"]),
        source_observation_ids=_csv_identifiers(
            fields["source_observation_ids"], "source_observation_ids"
        ),
        candidate_ids=candidates,
        legal_mask=legal_mask,
        candidate_manifest_hash=manifest_hash,
        public_state_hash=_require_sha256(fields["public_state_hash"], "public_state_hash"),
        budget_seconds=_parse_non_negative_float(fields["budget_seconds"], "budget_seconds"),
    )


def encode_first_legal_action(
    snapshot: OverlaySnapshotWire, *, action_id: str, token_id: str, requested_at: float
) -> str:
    _require_identifier(action_id, "action_id")
    _require_identifier(token_id, "token_id")
    if not isinstance(requested_at, (int, float)) or isinstance(requested_at, bool):
        raise ValueError("requested_at must be numeric")
    if not math.isfinite(float(requested_at)) or float(requested_at) < 0.0:
        raise ValueError("requested_at must be finite and non-negative")
    if len(snapshot.candidate_ids) != len(snapshot.legal_mask):
        raise ValueError("candidate IDs and legal mask must align")
    candidate_id = next(
        candidate
        # Length alignment is checked above. Python 3.8 lacks ``zip(strict=...)``.
        for candidate, is_legal in zip(snapshot.candidate_ids, snapshot.legal_mask)  # noqa: B905
        if is_legal
    )
    fields = (
        ("schema_version", SCHEMA_VERSION),
        ("action_id", action_id),
        ("snapshot_id", snapshot.snapshot_id),
        ("candidate_id", candidate_id),
        ("candidate_manifest_hash", snapshot.candidate_manifest_hash),
        ("legal_mask_hash", snapshot.legal_mask_hash),
        ("token_id", token_id),
        ("requested_at", format(float(requested_at), ".9f")),
        ("trajectory_owner", TRAJECTORY_OWNER),
        ("action_kind", ACTION_KIND),
    )
    return ";".join(key + "=" + value for key, value in fields)


def parse_receipt(payload: str) -> Mapping[str, str | None]:
    fields = _parse_fields(
        payload,
        (
            "schema_version",
            "receipt_id",
            "snapshot_id",
            "action_id",
            "token_id",
            "candidate_id",
            "candidate_manifest_hash",
            "trajectory_id",
            "status",
            "trajectory_owner",
            "route_digest",
            "rejection_reason",
        ),
        allow_empty=("route_digest", "rejection_reason"),
    )
    if fields["schema_version"] != SCHEMA_VERSION:
        raise ValueError("receipt schema version mismatch")
    if fields["trajectory_owner"] != TRAJECTORY_OWNER:
        raise ValueError("receipt trajectory owner mismatch")
    for field in ("receipt_id", "snapshot_id", "action_id", "token_id", "candidate_id"):
        _require_identifier(fields[field], field)
    _require_sha256(fields["candidate_manifest_hash"], "candidate_manifest_hash")
    if _NON_NEGATIVE_INTEGER.fullmatch(fields["trajectory_id"]) is None:
        raise ValueError("trajectory_id must be a non-negative integer")
    status = fields["status"]
    if status not in {"APPLIED", "REJECTED"}:
        raise ValueError("receipt status is unsupported")
    route_digest = fields["route_digest"] or None
    rejection_reason = fields["rejection_reason"] or None
    if route_digest is not None:
        _require_sha256(route_digest, "route_digest")
    if rejection_reason is not None:
        _require_identifier(rejection_reason, "rejection_reason")
    if status == "APPLIED" and (route_digest is None or rejection_reason is not None):
        raise ValueError("applied receipt requires route digest only")
    if status == "REJECTED" and (route_digest is not None or rejection_reason is None):
        raise ValueError("rejected receipt requires rejection reason only")
    return dict(fields, route_digest=route_digest, rejection_reason=rejection_reason)


def parse_event(payload: str) -> Mapping[str, str]:
    fields = _parse_fields(
        payload,
        ("schema_version", "event_id", "snapshot_id", "reason", "trajectory_owner"),
    )
    if fields["schema_version"] != "c2-overlay-event-v1":
        raise ValueError("event schema version mismatch")
    if fields["trajectory_owner"] != TRAJECTORY_OWNER:
        raise ValueError("event trajectory owner mismatch")
    for field in ("event_id", "snapshot_id", "reason"):
        _require_identifier(fields[field], field)
    return fields
