"""Nested N0-N5 accounting from independently bound evidence."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from ..contracts import (
    CooperationRequirement,
    EpisodeSpec,
    MethodSpec,
    ScenarioSpec,
    TargetManifest,
    VisibilityContract,
)
from ..oracle.contracts import FleetReachabilityResult
from ..route_cooperation import RouteCooperationAudit, audit_route_cooperation
from ..runtime.receipts import ActionReceipt, ActionToken
from ..scene.catalogue import SceneCatalogue
from ..taskgen.generator import generate_targets
from .action_admission import ActionAdmission, admit_action


@dataclass(frozen=True, slots=True)
class FunnelReport:
    scenario_hash: str
    episode_hash: str
    method_hash: str | None
    counts: Mapping[str, int]
    retained: Mapping[str, frozenset[str]]
    loss_sets: Mapping[str, frozenset[str]]
    n2_evidence_kind: str
    formal_n2_evidence: bool
    formal_benchmark_admission: bool
    evaluator_version: str = "n0-n5-3"
    cooperation_audit: RouteCooperationAudit | None = None
    cooperation_requirement: CooperationRequirement | None = None
    action_admission: ActionAdmission | None = None
    planned_coordination_preflight_admitted: bool | None = None
    formal_cooperation_evidence: bool = False

    def as_dict(self) -> dict:
        return {
            "scenario_hash": self.scenario_hash,
            "episode_hash": self.episode_hash,
            "method_hash": self.method_hash,
            "evaluator_version": self.evaluator_version,
            "n2_evidence_kind": self.n2_evidence_kind,
            "formal_n2_evidence": self.formal_n2_evidence,
            "formal_benchmark_admission": self.formal_benchmark_admission,
            "planned_coordination_preflight_admitted": (
                self.planned_coordination_preflight_admitted
            ),
            "formal_cooperation_evidence": self.formal_cooperation_evidence,
            "action_admission": (
                None if self.action_admission is None else self.action_admission.as_dict()
            ),
            "cooperation_audit": (
                None
                if self.cooperation_audit is None
                else {
                    **self.cooperation_audit.as_dict(),
                    "requirement": self.cooperation_requirement,
                }
            ),
            "counts": dict(self.counts),
            "retained": {key: sorted(value) for key, value in self.retained.items()},
            "loss_sets": {key: sorted(value) for key, value in self.loss_sets.items()},
        }


def _visible_targets(
    manifest: TargetManifest,
    catalogue: SceneCatalogue,
    visibility: VisibilityContract,
    pose_commands: Iterable[tuple[str, float]] | None = None,
) -> frozenset[str]:
    poses = {pose.pose_id: pose for pose in catalogue.legal_viewposes()}
    commands = None if pose_commands is None else tuple(pose_commands)
    if commands is None:
        return frozenset(
            target.target_id
            for target in manifest.targets
            if any(
                pose.visible_at_any_heading(target.position, visibility)
                and catalogue.line_of_sight_clear(pose.position, target.position)
                for pose in poses.values()
            )
        )
    selected_ids = tuple(pose_id for pose_id, _heading in commands)
    unknown = set(selected_ids) - poses.keys()
    if unknown:
        raise ValueError(f"unknown public ViewPose IDs: {sorted(unknown)}")
    return frozenset(
        target.target_id
        for target in manifest.targets
        if any(
            poses[pose_id].visible_from(
                target.position, visibility, heading_deg=heading
            )
            and catalogue.line_of_sight_clear(poses[pose_id].position, target.position)
            for pose_id, heading in commands
        )
    )


def evaluate_funnel(
    scenario: ScenarioSpec,
    episode: EpisodeSpec,
    manifest: TargetManifest,
    reachability: FleetReachabilityResult,
    catalogue: SceneCatalogue,
    *,
    method: MethodSpec | None = None,
    token: ActionToken | None = None,
    receipts: Iterable[ActionReceipt] = (),
) -> FunnelReport:
    """Project one selected multi-agent route through private target geometry."""
    if not (
        manifest.scenario_hash
        == scenario.scenario_hash
        == episode.scenario_hash
        == reachability.scenario_hash
    ):
        raise ValueError("funnel inputs do not share one ScenarioSpec hash")
    if reachability.episode_hash != episode.episode_hash:
        raise ValueError("reachability evidence belongs to another episode")
    if episode.scenario_public_hash != scenario.public_hash:
        raise ValueError("EpisodeSpec public scenario binding is inconsistent")
    for name in ("scene_id", "layout_hash", "overlay_hash"):
        if getattr(scenario, name) != getattr(catalogue, name):
            raise ValueError(f"funnel catalogue {name} does not match ScenarioSpec")
    if scenario.catalogue_hash != catalogue.content_hash:
        raise ValueError("funnel catalogue content does not match ScenarioSpec")
    expected_manifest = generate_targets(scenario, catalogue)
    if manifest.as_dict() != expected_manifest.as_dict():
        raise ValueError("manifest is not the deterministic frozen scenario output")

    n0 = manifest.ids()
    if reachability.reachable_ids | reachability.unreachable_ids != n0:
        raise ValueError("reachability evidence must partition the target manifest")
    n1 = _visible_targets(manifest, catalogue, episode.visibility)
    if not reachability.reachable_ids.issubset(n1):
        raise ValueError("reachability evidence claims targets outside N1")
    if reachability.evidence_kind in {
        "bounded-oracle-v1",
        "exact-single-agent-v1",
        "exact-two-agent-partition-v1",
    }:
        route_indices = tuple(route.agent_index for route in reachability.agent_routes)
        if route_indices != tuple(range(episode.fleet_size)):
            raise ValueError("oracle route evidence does not cover the fleet exactly once")
        route_target_ids = tuple(
            target_id for route in reachability.agent_routes for target_id in route.target_ids
        )
        if len(route_target_ids) != len(set(route_target_ids)):
            raise ValueError("bounded oracle assigns one target to multiple routes")
        if set(route_target_ids) != set(reachability.reachable_ids):
            raise ValueError("bounded oracle route evidence does not match reachable IDs")
        if not reachability.constraint_status.get("executable", False):
            raise ValueError("oracle route evidence is not executable")
        if reachability.makespan_s is None or reachability.upper_bound_s is None:
            raise ValueError("bounded oracle is missing an executable upper bound")
    n2 = reachability.reachable_ids

    receipt_list = tuple(receipts)
    if len(receipt_list) > 1:
        raise ValueError("one selected action token permits at most one physical receipt")
    if token is None:
        if receipt_list:
            raise ValueError("physical receipts require the selected action token")
        n3 = frozenset()
        cooperation = None
        action_admission = None
        planned_coordination = None
    else:
        if method is None:
            raise ValueError("selected action token requires its MethodSpec")
        if method.episode_public_hash != episode.public_hash:
            raise ValueError("MethodSpec belongs to another public episode")
        if token.episode_hash != episode.episode_hash:
            raise ValueError("selected action token belongs to another episode")
        if token.episode_public_hash != episode.public_hash:
            raise ValueError("selected action token contradicts the public episode")
        if token.method_hash != method.method_hash:
            raise ValueError("selected action token contradicts MethodSpec")
        if len(token.agent_route_pose_ids) != episode.fleet_size:
            raise ValueError("selected action token does not contain the full fleet route")
        cooperation = audit_route_cooperation(
            episode, catalogue, token.agent_route_pose_ids
        )
        action_admission = admit_action(episode, token, catalogue)
        if not action_admission.admitted:
            reasons = ", ".join(action_admission.failure_reasons) or "unknown reason"
            raise ValueError(f"selected action fails CPU preflight: {reasons}")
        planned_coordination = (
            cooperation.geometry_preflight_admitted
            and action_admission.timed_contact_graph_connected
        )
        if (
            method.cooperation_requirement == "required"
            and not cooperation.geometry_preflight_admitted
        ):
            reasons = ", ".join(cooperation.failure_reasons) or "unknown reason"
            raise ValueError(f"multi-agent route fails geometry preflight: {reasons}")
        if method.cooperation_requirement == "required" and not (
            action_admission.timed_contact_graph_connected
        ):
            raise ValueError("multi-agent route has no time-aligned contact graph")
        n3 = n2 & _visible_targets(
            manifest, catalogue, episode.visibility, token.route_commands
        )

    if receipt_list:
        receipt = receipt_list[0]
        if token is None or receipt.token_digest != token.digest():
            raise ValueError("receipt does not match the selected action token")
        if receipt.episode_hash != episode.episode_hash:
            raise ValueError("receipt belongs to another episode")
        if receipt.elapsed_s > min(episode.time_budget_s, token.action_budget_s):
            raise ValueError("receipt exceeds the authorized action budget")
        unknown_observations = (
            receipt.inside_frustum_ids | receipt.semantic_depth_confirmed_ids
        ) - n0
        if unknown_observations:
            raise ValueError("receipt contains IDs outside the private target manifest")
        if not receipt.inside_frustum_ids.issubset(n3):
            raise ValueError("physical frustum evidence contradicts N3 route geometry")
        n4 = receipt.inside_frustum_ids
        n5 = receipt.semantic_depth_confirmed_ids
    else:
        n4 = frozenset()
        n5 = frozenset()

    retained = {"N0": n0, "N1": n1, "N2": n2, "N3": n3, "N4": n4, "N5": n5}
    levels = ("N0", "N1", "N2", "N3", "N4", "N5")
    losses = {
        f"{left}->{right}": retained[left] - retained[right]
        for left, right in zip(levels[:-1], levels[1:], strict=True)
    }
    return FunnelReport(
        scenario.scenario_hash,
        episode.episode_hash,
        None if method is None else method.method_hash,
        {key: len(value) for key, value in retained.items()},
        retained,
        losses,
        reachability.evidence_kind,
        reachability.formal,
        False,
        cooperation_audit=cooperation,
        cooperation_requirement=None if method is None else method.cooperation_requirement,
        action_admission=action_admission,
        planned_coordination_preflight_admitted=planned_coordination,
    )
