"""Target-free N3 preflight for a fixed method candidate pool."""

from __future__ import annotations

from dataclasses import dataclass

from ..contracts import EpisodeSpec, MethodSpec
from ..evaluator.action_admission import ActionAdmission, admit_action
from ..method.qdr import PublicContext, RouteCandidate
from ..route_cooperation import RouteCooperationAudit, audit_route_cooperation
from ..scene.catalogue import SceneCatalogue
from .receipts import ActionProposal, authorize_action


@dataclass(frozen=True, slots=True)
class CandidateAdmissionRecord:
    candidate_digest: str
    admitted: bool
    cooperation: RouteCooperationAudit
    action: ActionAdmission


def admit_candidate_pool(
    *,
    episode: EpisodeSpec,
    method: MethodSpec,
    context: PublicContext,
    candidates: tuple[RouteCandidate, ...],
    catalogue: SceneCatalogue,
) -> tuple[tuple[RouteCandidate, ...], tuple[CandidateAdmissionRecord, ...]]:
    """Return only candidates that both public cooperation and action checks admit."""
    if method.episode_public_hash != episode.public_hash:
        raise ValueError("MethodSpec is not bound to EpisodeSpec")
    context.validate_against(episode.public_spec)
    if len(candidates) != method.candidate_budget:
        raise ValueError("candidate pool does not match the hash-bound method budget")
    admitted: list[RouteCandidate] = []
    records: list[CandidateAdmissionRecord] = []
    for index, candidate in enumerate(candidates):
        proposal = ActionProposal(
            action_id=f"preflight-{index:04d}",
            episode_public_hash=episode.public_hash,
            method_hash=method.method_hash,
            context_hash=context.digest(),
            action_budget_s=candidate.expected_cost_s,
            descriptor=candidate.descriptor,
            agent_route_pose_ids=candidate.agent_route_pose_ids,
            agent_route_headings_deg=candidate.agent_route_headings_deg,
            agent_region_subtask_ids=candidate.agent_region_subtask_ids,
            agent_communication_pose_ids=candidate.agent_communication_pose_ids,
        )
        token = authorize_action(episode, method, proposal)
        cooperation = audit_route_cooperation(
            episode, catalogue, candidate.agent_route_pose_ids
        )
        action = admit_action(episode, token, catalogue)
        accepted = cooperation.geometry_preflight_admitted and action.admitted
        if method.cooperation_requirement == "required" and episode.fleet_size > 1:
            accepted = accepted and action.timed_contact_graph_connected
        records.append(
            CandidateAdmissionRecord(
                candidate.digest(), accepted, cooperation, action
            )
        )
        if accepted:
            admitted.append(candidate)
    if not admitted:
        raise ValueError("no candidate survived target-free N3 preflight")
    return tuple(admitted), tuple(records)
