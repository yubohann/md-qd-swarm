"""Core data contracts for the T32 QD+RL pipeline.

The goal is to prevent future experiments from silently changing the meaning of
"RL-on", "candidate pool", "route executed", or "QD archive".  These contracts
do not run Isaac; they define the minimum evidence that Isaac rows must write.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from typing import Any, Iterable, Mapping, Sequence

from method.t32_qd_rl.camera_viewpoint_route import validate_viewpoint_route_contract


CANDIDATE_SET_SCHEMA = "md_qd_swarm_t32_candidate_set_contract_v1"
ROUTE_EVIDENCE_SCHEMA = "md_qd_swarm_t32_route_execution_evidence_v1"
DECISION_TRACE_SCHEMA = "md_qd_swarm_t32_decision_trace_contract_v1"
F9_PUBLIC_STATE_DETECTOR_VERSION = "f9_public_state_ambiguity_pair_detector_v2"
F9_LEGACY_ARTIFACT_VERSIONS = frozenset({"f9_ambiguity_cluster_v1"})


FORBIDDEN_POLICY_KEYS = (
    "hidden_target_xyz",
    "hidden_target_coordinates",
    "target_coordinate",
    "target_coordinates",
    "evaluator_hidden_targets",
)

PUBLIC_ROUTE_CONTRACT_METADATA_KEYS = (
    "public_route_contract_schema",
    "public_only",
    "evaluator_hidden_state_used",
    "route_contract_owner_source",
    "route_executable",
    "endpoint_only_route_semantics",
    "proposal_route_cells",
    "proposal_route_hash",
    "camera_viewpoint_route_schema",
    "route_semantic_mode",
    "proposal_view_poses",
    "proposal_viewpoint_coverage_keys",
    "proposal_route_headings_deg",
    "proposal_route_heading_hash",
    "proposal_yaw_schedule_hash",
    "proposal_viewpoint_route_hash",
    "proposal_viewpoint_dwell_camera_frames",
    "viewpoint_coverage_id",
    "proposal_route_report_semantic",
    "source_sampled_route_cells",
    "route_length_m",
    "route_cost_m",
    "expected_travel_updates",
    "camera_viewpoint_dwell_camera_frames",
    "camera_viewpoint_dwell_updates",
    "camera_viewpoint_yaw_motion_deg",
    "camera_viewpoint_yaw_rotation_updates",
    "camera_frames_per_policy_update",
    "camera_yaw_rate_deg_per_policy_update",
    "counterfactual_default_route_cells",
    "counterfactual_default_action_id",
    "counterfactual_default_route_hash",
    "counterfactual_default_team_route_hash",
    "counterfactual_default_route_length_m",
    "rejoin_route_cells",
    "projected_rejoined_route_cells",
    "rejoin_route_cost_m",
    "rejoin_route_length_m",
    "candidate_unique_public_coverage_cells",
    "candidate_incremental_public_coverage_cells_u220",
    "candidate_gain_per_expected_update",
    "candidate_effective_opportunity_cost_updates",
    "candidate_regret_adjusted_gain_per_update",
    "projected_team_unique_coverage_u220",
    "counterfactual_default_team_unique_coverage_u220",
    "projected_team_unique_coverage_delta_u220",
    "projected_team_unique_coverage_u500",
    "counterfactual_default_team_unique_coverage_u500",
    "projected_team_unique_coverage_delta_u500",
    "terminal_public_coverage_non_regression",
    "candidate_team_overlap_cells",
    "counterfactual_default_team_overlap_cells",
    "candidate_team_workload_imbalance_m",
    "counterfactual_default_team_workload_imbalance_m",
    "public_route_regret_components",
    "public_route_regret",
    "proposal_generator_semantics",
    "source_name_is_legacy_abi_alias",
    "ranking_policy",
)


def hash_json(value: Any, *, length: int = 16) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[: int(length)]


def _as_float_list(values: Sequence[float], *, expected: int | None = None, field_name: str = "values") -> list[float]:
    out = [float(value) for value in values]
    if expected is not None and len(out) != int(expected):
        raise ValueError(f"{field_name} must have length {expected}, got {len(out)}")
    return out


def _assert_no_forbidden_keys(obj: Any, *, path: str = "$") -> None:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            key_text = str(key)
            key_lower = key_text.lower()
            if any(token in key_lower for token in FORBIDDEN_POLICY_KEYS):
                raise ValueError(f"Forbidden hidden-target key at {path}.{key_text}")
            _assert_no_forbidden_keys(value, path=f"{path}.{key_text}")
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            _assert_no_forbidden_keys(value, path=f"{path}[{index}]")


@dataclass(frozen=True)
class CandidateAction:
    """A public-state action proposed by heuristics or learned candidate sources."""

    action_id: str
    action_type: str
    agent_id: int
    public_cell_index: int
    public_cell_xyz: tuple[float, float, float]
    altitude_m: float
    candidate_sources: tuple[str, ...] = field(default_factory=tuple)
    # The deduplicated public action may have secondary provenance from other
    # generators.  This field records the single source chosen by the
    # source-bound builder as the primary lineage owner.  It is part of the
    # public hash so lineage cannot be repaired by renaming an output later.
    primary_source: str = ""
    heuristic_score: float = 0.0
    heuristic_default_score: float = 0.0
    heuristic_default_score_gap: float = 0.0
    heuristic_default_policy: str = ""
    rl_opportunity_candidate: bool = False
    hard_negative_candidate: bool = False
    teacher_score: float | None = None
    features: tuple[float, ...] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "CandidateAction":
        xyz = raw.get("public_cell_xyz", (0.0, 0.0, 0.0))
        sources = raw.get("candidate_sources", raw.get("actor_selected_candidate_sources", ()))
        feature = raw.get("candidate_feature", raw.get("features", ()))
        heuristic_score = float(raw.get("heuristic_score", 0.0))
        heuristic_default_score = float(raw.get("heuristic_default_score", heuristic_score))
        metadata = dict(raw.get("metadata", {}))
        # F9 is a post-build diagnostic annotation, not candidate membership or
        # an Actor feature.  Older artifacts stored the annotation at the
        # candidate top level, so preserve both layouts in metadata while the
        # hash payload below deliberately remains unchanged.
        for key, value in raw.items():
            if str(key).startswith("f9_"):
                metadata.setdefault(str(key), value)
        return cls(
            action_id=str(raw.get("action_id", "")),
            action_type=str(raw.get("action_type", "")),
            agent_id=int(raw.get("agent_id", -1)),
            public_cell_index=int(raw.get("public_cell_index", -1)),
            public_cell_xyz=tuple(_as_float_list(list(xyz)[:3], expected=3, field_name="public_cell_xyz")),
            altitude_m=float(raw.get("altitude_m", 0.0)),
            candidate_sources=tuple(str(value) for value in sources),
            primary_source=str(raw.get("primary_source", "")),
            heuristic_score=heuristic_score,
            heuristic_default_score=heuristic_default_score,
            heuristic_default_score_gap=float(raw.get("heuristic_default_score_gap", heuristic_score - heuristic_default_score)),
            heuristic_default_policy=str(raw.get("heuristic_default_policy", "")),
            rl_opportunity_candidate=bool(raw.get("rl_opportunity_candidate", False)),
            hard_negative_candidate=bool(raw.get("hard_negative_candidate", False)),
            teacher_score=None if raw.get("teacher_score") is None else float(raw.get("teacher_score", 0.0)),
            features=tuple(float(value) for value in feature),
            metadata=metadata,
        )

    def public_hash_payload(self) -> dict[str, Any]:
        payload = {
            "action_id": self.action_id,
            "action_type": self.action_type,
            "agent_id": self.agent_id,
            "public_cell_index": self.public_cell_index,
            "public_cell_xyz": list(self.public_cell_xyz),
            "altitude_m": self.altitude_m,
            "candidate_sources": list(self.candidate_sources),
            "primary_source": self.primary_source,
            "heuristic_score": self.heuristic_score,
            "heuristic_default_score": self.heuristic_default_score,
            "heuristic_default_score_gap": self.heuristic_default_score_gap,
            "heuristic_default_policy": self.heuristic_default_policy,
            "rl_opportunity_candidate": self.rl_opportunity_candidate,
            "hard_negative_candidate": self.hard_negative_candidate,
            "features": list(self.features),
        }
        route_contract = self.metadata.get("public_route_contract")
        if isinstance(route_contract, Mapping):
            public_route_contract = {
                key: route_contract[key]
                for key in PUBLIC_ROUTE_CONTRACT_METADATA_KEYS
                if key in route_contract
            }
            _assert_no_forbidden_keys(public_route_contract, path="$.public_route_contract")
            payload["public_route_contract"] = public_route_contract
        return payload

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["public_cell_xyz"] = list(self.public_cell_xyz)
        data["candidate_sources"] = list(self.candidate_sources)
        data["features"] = list(self.features)
        data["metadata"] = dict(self.metadata)
        return data


@dataclass(frozen=True)
class CandidateSet:
    """The exact action set shared by actor-off and actor-on."""

    desc_prime: tuple[float, ...]
    public_state_hash: str
    decision_context: str
    candidates: tuple[CandidateAction, ...]
    heuristic_default_action_id: str
    schema: str = CANDIDATE_SET_SCHEMA

    @classmethod
    def from_decision_row(cls, row: Mapping[str, Any]) -> "CandidateSet":
        raw_candidates = row.get("candidate_actions")
        if not isinstance(raw_candidates, list) or not raw_candidates:
            raise ValueError("candidate_actions must be a non-empty list")
        candidates = tuple(CandidateAction.from_mapping(item) for item in raw_candidates)
        heuristic_id = str(row.get("heuristic_default_action_id", ""))
        if not heuristic_id:
            index = int(row.get("heuristic_default_action_index", -1))
            if 0 <= index < len(candidates):
                heuristic_id = candidates[index].action_id
        return cls(
            desc_prime=tuple(_as_float_list(row.get("desc_prime", ()), expected=8, field_name="desc_prime")),
            public_state_hash=str(row.get("public_state_hash") or row.get("public_manifest_sha256") or ""),
            decision_context=str(row.get("decision_context", "")),
            candidates=candidates,
            heuristic_default_action_id=heuristic_id,
        )

    @property
    def candidate_set_hash(self) -> str:
        return hash_json(self.hash_payload())

    def hash_payload(self) -> dict[str, Any]:
        payload = {
            "schema": self.schema,
            "desc_prime": list(self.desc_prime),
            "public_state_hash": self.public_state_hash,
            "decision_context": self.decision_context,
            "heuristic_default_action_id": self.heuristic_default_action_id,
            "candidates": [candidate.public_hash_payload() for candidate in self.candidates],
        }
        _assert_no_forbidden_keys(payload)
        return payload

    def get_action(self, action_id: str) -> CandidateAction:
        for candidate in self.candidates:
            if candidate.action_id == action_id:
                return candidate
        raise KeyError(f"Unknown action_id: {action_id}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "desc_prime": list(self.desc_prime),
            "public_state_hash": self.public_state_hash,
            "decision_context": self.decision_context,
            "heuristic_default_action_id": self.heuristic_default_action_id,
            "candidate_set_hash": self.candidate_set_hash,
            "candidate_actions": [candidate.to_dict() for candidate in self.candidates],
        }


@dataclass(frozen=True)
class SelectorDecision:
    """The selector result.  It can be heuristic default, RL Actor, or a control."""

    selector: str
    selected_action_id: str
    candidate_set_hash: str
    actor_score: float | None = None
    decision_update_index: int | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "selector": self.selector,
            "selected_action_id": self.selected_action_id,
            "candidate_set_hash": self.candidate_set_hash,
            "actor_score": self.actor_score,
            "decision_update_index": self.decision_update_index,
            "extra": dict(self.extra),
        }


@dataclass(frozen=True)
class DecisionTraceStep:
    """One runtime high-level decision.

    Actor-off and actor-on may diverge after the first action.  Therefore the
    contract must log candidate_set_hash at every decision, not only once at
    episode start.
    """

    decision_update_index: int
    selector: str
    candidate_set_hash: str
    selected_action_id: str
    heuristic_default_action_id: str = ""
    route_hash: str = ""
    executed_route_hash: str | None = None
    public_state_hash: str = ""

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "DecisionTraceStep":
        return cls(
            decision_update_index=int(raw.get("decision_update_index", raw.get("update_index", -1))),
            selector=str(raw.get("selector", "")),
            candidate_set_hash=str(raw.get("candidate_set_hash", "")),
            selected_action_id=str(raw.get("selected_action_id", raw.get("actor_selected_action_id", ""))),
            heuristic_default_action_id=str(raw.get("heuristic_default_action_id", "")),
            route_hash=str(raw.get("route_hash", raw.get("dijkstra_path_hash", ""))),
            executed_route_hash=None
            if raw.get("executed_route_hash") is None
            else str(raw.get("executed_route_hash")),
            public_state_hash=str(raw.get("public_state_hash", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_update_index": self.decision_update_index,
            "selector": self.selector,
            "candidate_set_hash": self.candidate_set_hash,
            "selected_action_id": self.selected_action_id,
            "heuristic_default_action_id": self.heuristic_default_action_id,
            "route_hash": self.route_hash,
            "executed_route_hash": self.executed_route_hash,
            "public_state_hash": self.public_state_hash,
        }


@dataclass(frozen=True)
class RouteExecutionEvidence:
    """Evidence that the selected candidate reached the route executor."""

    selected_action_id: str
    selected_public_cell_index: int
    planner_name: str
    planner_version: str
    route_found: bool
    route_cells: tuple[int, ...]
    route_cost: float
    route_hash: str
    executed_route_hash: str | None = None
    planning_time_ms: float | None = None
    path_length_cells: int | None = None
    fallback_used: bool = False
    failure_reason: str = ""
    schema: str = ROUTE_EVIDENCE_SCHEMA

    @classmethod
    def from_route_result(
        cls,
        *,
        selected_action: CandidateAction,
        planner_name: str,
        planner_version: str,
        route_found: bool,
        route_cells: Iterable[int],
        route_cost: float,
        executed_route_hash: str | None = None,
        planning_time_ms: float | None = None,
        fallback_used: bool = False,
        failure_reason: str = "",
    ) -> "RouteExecutionEvidence":
        cells = tuple(int(value) for value in route_cells)
        route_hash = hash_json(
            {
                "selected_action_id": selected_action.action_id,
                "selected_public_cell_index": selected_action.public_cell_index,
                "planner_name": planner_name,
                "planner_version": planner_version,
                "route_found": bool(route_found),
                "route_cells": list(cells),
                "route_cost": float(route_cost),
                "planning_time_ms": None if planning_time_ms is None else float(planning_time_ms),
                "fallback_used": bool(fallback_used),
                "failure_reason": str(failure_reason),
            }
        )
        return cls(
            selected_action_id=selected_action.action_id,
            selected_public_cell_index=selected_action.public_cell_index,
            planner_name=str(planner_name),
            planner_version=str(planner_version),
            route_found=bool(route_found),
            route_cells=cells,
            route_cost=float(route_cost),
            route_hash=route_hash,
            executed_route_hash=executed_route_hash,
            planning_time_ms=None if planning_time_ms is None else float(planning_time_ms),
            path_length_cells=len(cells),
            fallback_used=bool(fallback_used),
            failure_reason=str(failure_reason),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "selected_action_id": self.selected_action_id,
            "selected_public_cell_index": self.selected_public_cell_index,
            "planner_name": self.planner_name,
            "planner_version": self.planner_version,
            "route_found": self.route_found,
            "route_cells": list(self.route_cells),
            "route_cost": self.route_cost,
            "route_hash": self.route_hash,
            "executed_route_hash": self.executed_route_hash,
            "planning_time_ms": self.planning_time_ms,
            "path_length_cells": self.path_length_cells,
            "fallback_used": self.fallback_used,
            "failure_reason": self.failure_reason,
        }


def validate_actor_route_chain(
    *,
    candidate_set: CandidateSet,
    decision: SelectorDecision,
    route: RouteExecutionEvidence,
) -> dict[str, Any]:
    """Return a gate dict proving selected action and route evidence are aligned."""

    selected = candidate_set.get_action(decision.selected_action_id)
    same_hash = decision.candidate_set_hash == candidate_set.candidate_set_hash
    same_action = selected.action_id == route.selected_action_id
    same_goal = selected.public_cell_index == route.selected_public_cell_index
    route_contains_goal = selected.public_cell_index in set(route.route_cells)
    selected_route_contract = (
        selected.metadata.get("public_route_contract")
        if isinstance(selected.metadata, Mapping)
        else {}
    )
    requires_viewpoint_route = bool(
        isinstance(selected_route_contract, Mapping)
        and selected_route_contract.get("camera_viewpoint_route_schema")
    )
    viewpoint = validate_viewpoint_route_contract(
        selected_route_contract if isinstance(selected_route_contract, Mapping) else {},
        expected_route_cells=route.route_cells,
        required=requires_viewpoint_route,
    )
    passed = bool(
        same_hash
        and same_action
        and same_goal
        and route.route_found
        and route_contains_goal
        and viewpoint["valid"]
    )
    return {
        "schema": "md_qd_swarm_t32_actor_route_chain_gate_v1",
        "passed": passed,
        "same_candidate_set_hash": same_hash,
        "same_selected_action": same_action,
        "same_selected_public_cell": same_goal,
        "route_found": bool(route.route_found),
        "route_contains_actor_selected_public_cell": route_contains_goal,
        "camera_viewpoint_route_valid": bool(viewpoint["valid"]),
        "camera_viewpoint_route_reason": str(viewpoint["reason"]),
        "camera_viewpoint_route_required": bool(requires_viewpoint_route),
        "camera_viewpoint_route": viewpoint,
        "selector": decision.selector,
        "selected_action_id": decision.selected_action_id,
        "selected_public_cell_index": selected.public_cell_index,
        "planner_name": route.planner_name,
        "planner_version": route.planner_version,
        "route_hash": route.route_hash,
        "executed_route_hash": route.executed_route_hash,
        "planning_time_ms": route.planning_time_ms,
        "path_length_cells": route.path_length_cells,
        "fallback_used": route.fallback_used,
        "failure_reason": route.failure_reason,
    }


def validate_paired_decision_traces(
    *,
    actor_off_steps: Sequence[DecisionTraceStep | Mapping[str, Any]],
    actor_on_steps: Sequence[DecisionTraceStep | Mapping[str, Any]],
    require_initial_same_candidate_set: bool = True,
    min_decisions: int = 1,
) -> dict[str, Any]:
    """Gate dynamic actor-off/on traces without assuming later states match.

    Same-candidate-pool fairness is strict for the first paired decision.  After
    actor-on changes behavior, later public states can legitimately diverge, so
    the hard requirement becomes per-decision evidence completeness.
    """

    off = [item if isinstance(item, DecisionTraceStep) else DecisionTraceStep.from_mapping(item) for item in actor_off_steps]
    on = [item if isinstance(item, DecisionTraceStep) else DecisionTraceStep.from_mapping(item) for item in actor_on_steps]
    off_sorted = sorted(off, key=lambda item: item.decision_update_index)
    on_sorted = sorted(on, key=lambda item: item.decision_update_index)
    missing_off = [item.decision_update_index for item in off_sorted if not item.candidate_set_hash]
    missing_on = [item.decision_update_index for item in on_sorted if not item.candidate_set_hash]
    initial_same = False
    if off_sorted and on_sorted:
        initial_same = off_sorted[0].candidate_set_hash == on_sorted[0].candidate_set_hash
    common_indices = sorted({item.decision_update_index for item in off_sorted} & {item.decision_update_index for item in on_sorted})
    on_by_index = {item.decision_update_index: item for item in on_sorted}
    off_by_index = {item.decision_update_index: item for item in off_sorted}
    paired_hash_differences = [
        index
        for index in common_indices
        if off_by_index[index].candidate_set_hash != on_by_index[index].candidate_set_hash
    ]
    enough_decisions = len(off_sorted) >= int(min_decisions) and len(on_sorted) >= int(min_decisions)
    passed = bool(
        enough_decisions
        and not missing_off
        and not missing_on
        and (initial_same or not require_initial_same_candidate_set)
    )
    return {
        "schema": DECISION_TRACE_SCHEMA,
        "passed": passed,
        "actor_off_decision_count": len(off_sorted),
        "actor_on_decision_count": len(on_sorted),
        "min_decisions": int(min_decisions),
        "missing_actor_off_candidate_set_hash_updates": missing_off,
        "missing_actor_on_candidate_set_hash_updates": missing_on,
        "initial_same_candidate_set_hash": initial_same,
        "common_decision_indices": common_indices,
        "paired_candidate_set_hash_difference_indices": paired_hash_differences,
        "note": "Later candidate_set_hash divergence is allowed after behavior diverges; every decision still needs its own hash.",
    }
