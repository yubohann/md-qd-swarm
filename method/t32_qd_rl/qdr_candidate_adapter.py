"""Adapter from a final public eight-route artifact into the QD+RL core.

The legacy C3 ``CandidateSet`` is an action-level slate and cannot prove the
eight-agent route-chain/safety binding required by the final protocol.  This
adapter therefore rejects incomplete legacy records rather than silently
upgrading them into final QD+RL candidates.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

from .qdr_high_level_core import (
    CORE_SCHEMA,
    REAL_ROLLOUT_SOURCE,
    PublicContext,
    PublicFeatureABI,
    QDRCoreError,
    RealRolloutEvidence,
    ResourceContract,
    RouteCandidate,
)


ADAPTER_SCHEMA = "md_qd_swarm_final_public_team_route_adapter_v1"
_FORBIDDEN_TERMS = (
    "hidden",
    "target",
    "manifest",
    "seed",
    "discovery",
    "confirmation",
    "outcome",
    "return",
    "reward",
    "evaluator",
    "runtime",
    "wall_time",
    "gpu",
)


class PublicTeamRouteAdapterError(QDRCoreError):
    """Raised when a route artifact is not an exact public final-QDR input."""


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _require_sha256(value: Any, *, field_name: str) -> str:
    text = str(value)
    if len(text) != 64 or any(char not in "0123456789abcdef" for char in text.lower()):
        raise PublicTeamRouteAdapterError(f"{field_name} must be a SHA-256")
    return text


def _assert_public_tree(value: Any, *, path: str = "$") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            text = str(key).strip()
            if any(term in text.lower() for term in _FORBIDDEN_TERMS):
                raise PublicTeamRouteAdapterError(f"forbidden non-public field at {path}.{text}")
            _assert_public_tree(child, path=f"{path}.{text}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _assert_public_tree(child, path=f"{path}[{index}]")


def public_route_sha256(
    *,
    task_id: str,
    action_id: str,
    fleet_agent_route_chain_sha256s: Sequence[str],
    public_route_tokens: Sequence[str],
    safe_route_proof_sha256: str,
    public_geometry_sha256: str,
    catalogue_sha256: str,
    resource_contract_sha256: str,
    emitter_kind: str,
    parent_route_sha256: str = "",
    emission_request_sha256: str = "",
) -> str:
    """Canonical public route binding shared by builder, adapter and executor."""

    return _sha256(
        {
            "schema": ADAPTER_SCHEMA,
            "task_id": str(task_id),
            "action_id": str(action_id),
            "fleet_agent_route_chain_sha256s": list(fleet_agent_route_chain_sha256s),
            "public_route_tokens": list(public_route_tokens),
            "safe_route_proof_sha256": str(safe_route_proof_sha256),
            "public_geometry_sha256": str(public_geometry_sha256),
            "catalogue_sha256": str(catalogue_sha256),
            "resource_contract_sha256": str(resource_contract_sha256),
            "emitter_kind": str(emitter_kind),
            "parent_route_sha256": str(parent_route_sha256),
            "emission_request_sha256": str(emission_request_sha256),
        }
    )


def adapt_public_context(
    raw: Mapping[str, Any],
    *,
    feature_abi: PublicFeatureABI,
) -> PublicContext:
    _assert_public_tree(raw, path="$.public_context")
    try:
        context = PublicContext(
            context_id=str(raw["context_id"]),
            source_sha256=_require_sha256(raw["source_sha256"], field_name="context source_sha256"),
            decision_phase=int(raw["decision_phase"]),
            features={str(key): float(value) for key, value in dict(raw["features"]).items()},
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise PublicTeamRouteAdapterError("public context has malformed required fields") from exc
    feature_abi.validate_context_features(context.features)
    return context


def adapt_route_candidate(
    raw: Mapping[str, Any],
    *,
    task_id: str,
    feature_abi: PublicFeatureABI,
    resource_contract: ResourceContract,
) -> RouteCandidate:
    _assert_public_tree(raw, path="$.team_routes[]")
    try:
        action_id = str(raw["action_id"])
        chains = tuple(
            _require_sha256(value, field_name="fleet_agent_route_chain_sha256")
            for value in raw["fleet_agent_route_chain_sha256s"]
        )
        tokens = tuple(str(value) for value in raw["public_route_tokens"])
        safe_proof = _require_sha256(raw["safe_route_proof_sha256"], field_name="safe_route_proof_sha256")
        geometry = _require_sha256(raw["public_geometry_sha256"], field_name="public_geometry_sha256")
        catalogue = _require_sha256(raw["catalogue_sha256"], field_name="catalogue_sha256")
        resource_hash = _require_sha256(raw["resource_contract_sha256"], field_name="resource_contract_sha256")
        emitter_kind = str(raw.get("emitter_kind", "static_catalogue"))
        parent = str(raw.get("parent_route_sha256", ""))
        request = str(raw.get("emission_request_sha256", ""))
        descriptor = tuple(float(value) for value in raw["descriptor"])
        components = {str(key): float(value) for key, value in dict(raw["descriptor_components"]).items()}
        features = {str(key): float(value) for key, value in dict(raw["public_action_features"]).items()}
    except (KeyError, TypeError, ValueError) as exc:
        raise PublicTeamRouteAdapterError("team route artifact has malformed required fields") from exc
    if len(chains) != int(resource_contract.team_size):
        raise PublicTeamRouteAdapterError("team route artifact must bind exactly eight agent route chains")
    if len(set(chains)) != len(chains):
        raise PublicTeamRouteAdapterError("team route artifact reuses an agent route-chain hash")
    if not tokens or any(not token for token in tokens):
        raise PublicTeamRouteAdapterError("team route artifact lacks public ViewPose tokens")
    if resource_hash != resource_contract.contract_sha256:
        raise PublicTeamRouteAdapterError("team route artifact resource contract does not match QDR core")
    expected_route_sha = public_route_sha256(
        task_id=task_id,
        action_id=action_id,
        fleet_agent_route_chain_sha256s=chains,
        public_route_tokens=tokens,
        safe_route_proof_sha256=safe_proof,
        public_geometry_sha256=geometry,
        catalogue_sha256=catalogue,
        resource_contract_sha256=resource_hash,
        emitter_kind=emitter_kind,
        parent_route_sha256=parent,
        emission_request_sha256=request,
    )
    if str(raw.get("route_sha256", "")) != expected_route_sha:
        raise PublicTeamRouteAdapterError("team route SHA-256 is not bound to its public route contract")
    candidate = RouteCandidate(
        action_id=action_id,
        route_sha256=expected_route_sha,
        descriptor=descriptor,  # type: ignore[arg-type]
        descriptor_components=components,
        public_action_features=features,
        public_route_tokens=tokens,
        safe_route_proof_sha256=safe_proof,
        emitter_kind=emitter_kind,
        parent_route_sha256=parent,
        emission_request_sha256=request,
    )
    feature_abi.validate_action_features(candidate.public_action_features)
    return candidate


def adapt_public_team_route_catalogue(
    raw: Mapping[str, Any],
    *,
    feature_abi: PublicFeatureABI,
    resource_contract: ResourceContract,
) -> tuple[PublicContext, tuple[RouteCandidate, ...]]:
    """Adapt a fresh public eight-route artifact; reject legacy action slates."""

    _assert_public_tree(raw, path="$.public_team_route_artifact")
    if str(raw.get("schema", "")) != ADAPTER_SCHEMA:
        raise PublicTeamRouteAdapterError("artifact is not the final public team-route adapter schema")
    task_id = str(raw.get("task_id", "")).strip()
    if not task_id:
        raise PublicTeamRouteAdapterError("public team-route artifact lacks fresh task_id")
    context_raw = raw.get("public_context")
    route_rows = raw.get("team_routes")
    if not isinstance(context_raw, Mapping) or not isinstance(route_rows, list):
        raise PublicTeamRouteAdapterError("artifact lacks public_context or team_routes")
    context = adapt_public_context(context_raw, feature_abi=feature_abi)
    candidates = tuple(
        adapt_route_candidate(
            dict(route),
            task_id=task_id,
            feature_abi=feature_abi,
            resource_contract=resource_contract,
        )
        for route in route_rows
        if isinstance(route, Mapping)
    )
    if len(candidates) != len(route_rows) or not 12 <= len(candidates) <= 24:
        raise PublicTeamRouteAdapterError("final public route catalogue must contain 12-24 complete team routes")
    if len({candidate.action_id for candidate in candidates}) != len(candidates):
        raise PublicTeamRouteAdapterError("team route catalogue has duplicate action IDs")
    if len({candidate.route_sha256 for candidate in candidates}) != len(candidates):
        raise PublicTeamRouteAdapterError("team route catalogue has duplicate route hashes")
    return context, candidates


def adapt_real_macro_evidence(
    raw: Mapping[str, Any],
) -> RealRolloutEvidence:
    """Convert a post-execution real segment artifact into one tell payload."""

    try:
        artifact_class = str(raw["artifact_class"])
        if artifact_class != "formal_training_real":
            raise PublicTeamRouteAdapterError("macro evidence is not a formal-training real artifact")
        if str(raw["source_contract"]) != REAL_ROLLOUT_SOURCE:
            raise PublicTeamRouteAdapterError("macro evidence source contract is not final real execution")
        return RealRolloutEvidence(
            decision_id=str(raw["decision_id"]),
            decision_phase=int(raw["decision_phase"]),
            action_id=str(raw["action_id"]),
            selected_route_sha256=str(raw["selected_route_sha256"]),
            executed_route_sha256=str(raw["executed_route_sha256"]),
            route_lineage_sha256=str(raw["route_lineage_sha256"]),
            artifact_sha256=str(raw["artifact_sha256"]),
            source_contract=str(raw["source_contract"]),
            execution_segment_complete=bool(raw["execution_segment_complete"]),
            execution_valid=bool(raw["execution_valid"]),
            scientific_eligibility=bool(raw["scientific_eligibility"]),
            incremental_normalized_confirmed_auc=float(raw["incremental_normalized_confirmed_auc"]),
            realized_descriptor=tuple(float(value) for value in raw["realized_descriptor"]),  # type: ignore[arg-type]
            realized_descriptor_trace_sha256=str(raw["realized_descriptor_trace_sha256"]),
            admission_sha256=str(raw["admission_sha256"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, PublicTeamRouteAdapterError):
            raise
        raise PublicTeamRouteAdapterError("macro evidence artifact has malformed required fields") from exc
