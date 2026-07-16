"""CPU-only regression smoke for C3 public counterfactual team-route regret."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from build_t32_candidate_action_dataset import build_live_candidate_action_pool  # noqa: E402
from method.t32_qd_rl.closed_loop_labels import (  # noqa: E402
    TopKSelectionConfig,
    build_candidate_return_label,
    choose_topk_for_closed_loop_labeling,
)
from method.t32_qd_rl.contracts import CandidateAction, CandidateSet  # noqa: E402
from method.t32_qd_rl.public_route_regret import (  # noqa: E402
    bound_candidate_public_route,
    build_public_route_contract,
)
from method.t32_qd_rl.route_candidate_selection import (  # noqa: E402
    PROPOSAL_GENERATOR_SEMANTICS,
    ROUTE_RANKING_POLICY_V3,
    candidate_identifier,
    pareto_dominance_map,
    rank_stochastic_route_candidates,
)
from run_t32_c3_candidate_discovery import (  # noqa: E402
    _assert_no_hidden_keys,
    _opportunity_diversity_audit,
)


SCHEMA = "md_qd_swarm_t32_public_route_regret_contract_smoke_v3"


def _cells() -> list[SimpleNamespace]:
    return [
        SimpleNamespace(
            index=index,
            xyz=(
                -36.0 + 12.0 * float(index % 4),
                -18.0 + 18.0 * float(index // 4),
                7.0 + 2.0 * float(index % 3),
            ),
        )
        for index in range(12)
    ]


def _distance(left: tuple[float, float, float], right: tuple[float, float, float]) -> float:
    return sum((float(left[axis]) - float(right[axis])) ** 2 for axis in range(3)) ** 0.5


def _graph(cells: list[SimpleNamespace]) -> dict[int, list[tuple[int, float, float]]]:
    graph: dict[int, list[tuple[int, float, float]]] = {int(cell.index): [] for cell in cells}
    for left, left_cell in enumerate(cells):
        for right, right_cell in enumerate(cells):
            if left == right:
                continue
            distance = _distance(left_cell.xyz, right_cell.xyz)
            if distance <= 30.0:
                graph[int(left)].append((int(right), float(distance), float(distance)))
    return graph


def _route_details(cells: list[SimpleNamespace]):
    start = (-36.0, -18.0, 9.0)

    def detail(_agent_id: int, position: int) -> dict[str, object]:
        distance = _distance(start, cells[int(position)].xyz)
        return {
            "route_cells": [int(position)],
            "route_report": {
                "route_found": True,
                "route_mode": "synthetic_direct",
                "route_goal_cell_index": int(position),
                "route_edge_count": 1,
                "route_length_m": float(distance),
                "route_cost_m": float(distance),
                "fallback_used": False,
                "failure_reason": "",
            },
        }

    return detail


def _visibility_relation(cells: list[SimpleNamespace]) -> dict[int, list[int]]:
    """Public-only range/FOV/LoS fixture relation for the ordinary pool."""
    return {
        int(left): [
            int(right)
            for right, other in enumerate(cells)
            if _distance(cells[int(left)].xyz, other.xyz) <= 8.0
        ]
        for left in range(len(cells))
    }


def _visibility_counterexample() -> dict[str, object]:
    """Show that radius-only utility over-rates an occluded/FOV detour."""
    xyz = [
        (0.0, 0.0, 5.0),   # default viewpoint
        (10.0, 0.0, 5.0),  # far detour viewpoint
        (20.0, 0.0, 15.0), # range-valid but outside +20 degree vertical FOV
        (10.0, 6.0, 5.0),  # range-valid but hidden behind a public collision box
        (0.0, 6.0, 5.0),   # nearby route with visible unique cells
    ]
    graph = {
        left: [
            (right, _distance(xyz[left], xyz[right]), _distance(xyz[left], xyz[right]))
            for right in range(len(xyz))
            if right != left
        ]
        for left in range(len(xyz))
    }
    # This relation is constructed from public viewpoints and a synthetic public
    # geometry: cell 2 is FOV-rejected from 1; cell 3 is LoS-rejected from 1.
    relation = {0: [0, 1, 4], 1: [1], 2: [2], 3: [3, 4], 4: [0, 3, 4]}

    def contract(route: list[int], relation_value: dict[int, list[int]] | None) -> dict[str, object]:
        return build_public_route_contract(
            agent_id=0,
            candidate_route_cells=route,
            candidate_route_report={
                "route_found": True,
                "route_mode": "synthetic_visibility_fixture",
                "route_length_m": _distance(xyz[0], xyz[route[0]]),
                "route_cost_m": _distance(xyz[0], xyz[route[0]]),
            },
            current_route_chains=[[0]],
            counterfactual_default_route_chains=[[0]],
            starts=[[0.0, 0.0, 5.0]],
            public_cell_xyz=xyz,
            public_route_graph=graph,
            observed_cell_positions=set(),
            sensor_radius_m=16.0,
            max_distance_per_policy_update_m=4.0,
            decision_update_index=24,
            public_visibility_relation=relation_value,
        )

    legacy_detour = contract([1], None)
    legacy_nearby = contract([4], None)
    visible_detour = contract([1], relation)
    visible_nearby = contract([4], relation)
    return {
        "legacy_detour_unique_cells": legacy_detour["candidate_unique_public_coverage_cells"],
        "legacy_nearby_unique_cells": legacy_nearby["candidate_unique_public_coverage_cells"],
        "visibility_detour_unique_cells": visible_detour["candidate_unique_public_coverage_cells"],
        "visibility_nearby_unique_cells": visible_nearby["candidate_unique_public_coverage_cells"],
        "detour_vertical_angle_deg": 45.0,
        "detour_fov_max_deg": 20.0,
        "detour_occlusion_box": {"min": [9.0, 2.0, 0.0], "max": [11.0, 4.0, 10.0]},
        "checks": {
            "radius_proxy_overrates_detour": (
                int(legacy_detour["candidate_unique_public_coverage_cells"])
                > int(legacy_nearby["candidate_unique_public_coverage_cells"])
            ),
            "visibility_utility_demotes_occluded_fov_detour": (
                int(visible_detour["candidate_unique_public_coverage_cells"])
                < int(visible_nearby["candidate_unique_public_coverage_cells"])
            ),
            "nearby_visible_candidate_remains_eligible": bool(
                visible_nearby["route_executable"]
                and int(visible_nearby["candidate_unique_public_coverage_cells"]) > 0
            ),
            "visibility_mode_is_explicit": (
                visible_detour["public_visibility_utility_mode"]
                == "public_range_vertical_fov_line_of_sight_v1"
                and bool(visible_detour["public_visibility_relation_hash"])
            ),
        },
    }


class _EndpointRanker(torch.nn.Module):
    """Force a descriptor proposal onto an existing diffusion endpoint."""

    def __init__(self, endpoint: int) -> None:
        super().__init__()
        self.endpoint = int(endpoint)

    def forward(self, _desc: torch.Tensor, cell_features: torch.Tensor) -> torch.Tensor:
        scores = torch.full(
            (1, int(cell_features.shape[0])),
            -1000.0,
            dtype=cell_features.dtype,
            device=cell_features.device,
        )
        scores[0, self.endpoint] = 1000.0
        return scores


def run() -> dict[str, object]:
    cells = _cells()
    visibility_relation = _visibility_relation(cells)
    pool = build_live_candidate_action_pool(
        layout_id="public_route_regret_smoke",
        descriptor_pool_index=0,
        desc=[0.4, 0.6, 0.7, 0.2, 0.3, 0.5, 0.8, 0.1],
        public_manifest={"layout_id": "public_route_regret_smoke"},
        public_cells=cells,
        cell_features=torch.zeros((len(cells), 10), dtype=torch.float32),
        starts=[[-36.0, -18.0, 9.0]],
        base_assignments=[0],
        volume=[-54.0, 54.0, -54.0, 54.0, 0.5, 30.0],
        info_gain=[1 + (index % 4) for index in range(len(cells))],
        cell_ranker=None,
        cell_ranker_device=None,
        candidate_top_k_per_source=3,
        descriptor_cell_ranker_top_k_per_agent=3,
        max_candidates_per_decision=64,
        allowed_agent_ids=[0],
        decision_context="runtime_retask",
        candidate_route_feasible=lambda _agent, _position: True,
        candidate_route_details=_route_details(cells),
        public_route_graph=_graph(cells),
        current_route_chains=[[0]],
        policy_update_index=24,
        max_distance_per_policy_update_m=4.0,
        sensor_radius_m=8.0,
        public_visibility_relation=visibility_relation,
    )
    actions = [CandidateAction.from_mapping(row) for row in list(pool["candidate_actions"])]
    candidate_set = CandidateSet(
        desc_prime=(0.4, 0.6, 0.7, 0.2, 0.3, 0.5, 0.8, 0.1),
        public_state_hash="public_route_regret_smoke_state",
        decision_context="runtime_retask",
        candidates=tuple(actions),
        heuristic_default_action_id=str(pool["heuristic_default_action_id"]),
    )
    diffusion = next(
        action
        for action in actions
        if "diffusion_route_proposal" in set(action.candidate_sources)
        and bool(dict(action.metadata.get("public_route_contract") or {}).get("route_executable"))
    )
    diffusion_contract = dict(diffusion.metadata["public_route_contract"])
    efficient_route = {
        "action_id": "efficient-nearby-route",
        "agent_id": 0,
        "candidate_sources": ["diffusion_route_proposal"],
        "heuristic_score": 0.4,
        "metadata": {"public_route_contract": {
            "route_contract_owner_source": "diffusion_route_proposal",
            "route_executable": True,
            "terminal_public_coverage_non_regression": True,
            "candidate_gain_per_expected_update": 0.5,
            "public_route_regret": 10.0,
            "projected_team_unique_coverage_delta_u220": 20.0,
            "route_length_m": 20.0,
        }},
    }
    high_regret_route = {
        "action_id": "dominated-high-regret-route",
        "agent_id": 0,
        "candidate_sources": ["diffusion_route_proposal"],
        "heuristic_score": 0.9,
        "metadata": {"public_route_contract": {
            "route_contract_owner_source": "diffusion_route_proposal",
            "route_executable": True,
            "terminal_public_coverage_non_regression": True,
            "candidate_gain_per_expected_update": 0.5,
            "public_route_regret": 100.0,
            "projected_team_unique_coverage_delta_u220": 20.0,
            "route_length_m": 100.0,
        }},
    }
    synthetic_routes = [high_regret_route, efficient_route]
    synthetic_dominance = pareto_dominance_map(synthetic_routes)
    synthetic_ranked = rank_stochastic_route_candidates(synthetic_routes)
    collision_pool = build_live_candidate_action_pool(
        layout_id="public_route_regret_smoke",
        descriptor_pool_index=0,
        desc=[0.4, 0.6, 0.7, 0.2, 0.3, 0.5, 0.8, 0.1],
        public_manifest={"layout_id": "public_route_regret_smoke"},
        public_cells=cells,
        cell_features=torch.zeros((len(cells), 10), dtype=torch.float32),
        starts=[[-36.0, -18.0, 9.0]],
        base_assignments=[0],
        volume=[-54.0, 54.0, -54.0, 54.0, 0.5, 30.0],
        info_gain=[1 + (index % 4) for index in range(len(cells))],
        cell_ranker=_EndpointRanker(int(diffusion.public_cell_index)),
        cell_ranker_device=torch.device("cpu"),
        candidate_top_k_per_source=3,
        descriptor_cell_ranker_top_k_per_agent=3,
        max_candidates_per_decision=64,
        allowed_agent_ids=[0],
        decision_context="runtime_retask",
        candidate_route_feasible=lambda _agent, _position: True,
        candidate_route_details=_route_details(cells),
        public_route_graph=_graph(cells),
        current_route_chains=[[0]],
        policy_update_index=24,
        max_distance_per_policy_update_m=4.0,
        sensor_radius_m=8.0,
        public_visibility_relation=visibility_relation,
    )
    collision_diffusion_candidate = next(
        row
        for row in collision_pool["candidate_actions"]
        if int(row["public_cell_list_position"])
        == int(diffusion.public_cell_index)
        and "diffusion_route_proposal" in set(row["candidate_sources"])
    )
    collision_descriptor_candidate = next(
        row
        for row in collision_pool["candidate_actions"]
        if int(row["public_cell_list_position"])
        == int(diffusion.public_cell_index)
        and "descriptor_cell_ranker_candidate" in set(row["candidate_sources"])
    )
    collision_contract = dict(
        dict(collision_diffusion_candidate.get("metadata") or {}).get("public_route_contract") or {}
    )
    selected = choose_topk_for_closed_loop_labeling(
        candidate_set.candidates,
        heuristic_default_action_id=candidate_set.heuristic_default_action_id,
        config=TopKSelectionConfig(
            k=2,
            min_opportunity_candidates=1,
            min_hard_negative_candidates=0,
            exploration_count=0,
        ),
    )
    _assert_no_hidden_keys([diffusion.to_dict()])
    default = candidate_set.get_action(candidate_set.heuristic_default_action_id)
    poisoned_diffusion = diffusion.to_dict()
    poisoned_contract = dict(
        dict(poisoned_diffusion.get("metadata") or {}).get("public_route_contract") or {}
    )
    poisoned_contract["route_contract_owner_source"] = "descriptor_cell_ranker_candidate"
    poisoned_diffusion["metadata"] = {
        **dict(poisoned_diffusion.get("metadata") or {}),
        "public_route_contract": poisoned_contract,
    }
    owner_mismatch_rejected = False
    try:
        choose_topk_for_closed_loop_labeling(
            [default, CandidateAction.from_mapping(poisoned_diffusion)],
            heuristic_default_action_id=default.action_id,
            config=TopKSelectionConfig(
                k=2,
                min_opportunity_candidates=1,
                min_hard_negative_candidates=0,
                exploration_count=0,
            ),
        )
    except ValueError:
        owner_mismatch_rejected = True
    missing_f9_rejected = False
    try:
        choose_topk_for_closed_loop_labeling(
            [default, diffusion],
            heuristic_default_action_id=default.action_id,
            config=TopKSelectionConfig(
                k=3,
                min_opportunity_candidates=1,
                min_hard_negative_candidates=1,
                exploration_count=0,
            ),
        )
    except ValueError:
        missing_f9_rejected = True
    discovery_audit = _opportunity_diversity_audit(
        [
            {"role": "heuristic_default", "action": default.to_dict()},
            {"role": "runtime_opportunity", "action": diffusion.to_dict()},
        ],
        {
            "k": 2,
            "minimum_runtime_opportunity_candidates": 1,
            "require_distinct_opportunity_public_cells": False,
            "require_distinct_opportunity_source_signatures": False,
            "require_role_exclusive_candidates": False,
            "minimum_opportunity_endpoint_distance_m": 0.0,
            "opportunity_source_groups": [],
            "require_opportunity_source_group_coverage": False,
            "opportunity_excluded_sources": [],
            "maximum_opportunity_candidate_start_distance_norm": 1.0,
            "maximum_opportunity_base_to_candidate_xy_norm": 1.0,
            "minimum_opportunity_heuristic_default_score_gap": -1.0,
        },
    )
    contract = dict(diffusion_contract)
    mutated_rows = [action.to_dict() for action in candidate_set.candidates]
    for row in mutated_rows:
        if str(row.get("action_id")) == str(diffusion.action_id):
            route_contract = dict(dict(row.get("metadata") or {}).get("public_route_contract") or {})
            route_contract["source_sampled_route_cells"] = [
                *list(route_contract.get("source_sampled_route_cells") or []),
                int(route_contract["source_sampled_route_cells"][-1]),
            ]
            row["metadata"] = {**dict(row.get("metadata") or {}), "public_route_contract": route_contract}
            break
    mutated_candidate_set = CandidateSet(
        desc_prime=candidate_set.desc_prime,
        public_state_hash=candidate_set.public_state_hash,
        decision_context=candidate_set.decision_context,
        candidates=tuple(CandidateAction.from_mapping(row) for row in mutated_rows),
        heuristic_default_action_id=candidate_set.heuristic_default_action_id,
    )
    owner_mutated_rows = [action.to_dict() for action in candidate_set.candidates]
    for row in owner_mutated_rows:
        if str(row.get("action_id")) == str(diffusion.action_id):
            route_contract = dict(dict(row.get("metadata") or {}).get("public_route_contract") or {})
            route_contract["route_contract_owner_source"] = "descriptor_cell_ranker_candidate"
            row["metadata"] = {**dict(row.get("metadata") or {}), "public_route_contract": route_contract}
            break
    owner_mutated_candidate_set = CandidateSet(
        desc_prime=candidate_set.desc_prime,
        public_state_hash=candidate_set.public_state_hash,
        decision_context=candidate_set.decision_context,
        candidates=tuple(CandidateAction.from_mapping(row) for row in owner_mutated_rows),
        heuristic_default_action_id=candidate_set.heuristic_default_action_id,
    )
    selected_goal = int(list(contract["proposal_route_cells"])[-1])
    route, route_report = bound_candidate_public_route(
        {"actor_selected_public_route_contract": contract},
        selected_agent=int(diffusion.agent_id),
        selected_goal=selected_goal,
    )
    altered_rejected = False
    try:
        bound_candidate_public_route(
            {
                "actor_selected_public_route_contract": {
                    **contract,
                    "proposal_route_cells": [int(route[0]), int(route[-1])],
                }
            },
            selected_agent=int(diffusion.agent_id),
            selected_goal=selected_goal,
        )
    except ValueError:
        altered_rejected = True
    label = build_candidate_return_label(
        candidate_set=candidate_set,
        candidate_action_id=diffusion.action_id,
        rollout_metrics={
            "confirmed@U120": 1.0,
            "confirmed@U220": 2.0,
            "confirmed@U440": 2.0,
            "confirmed@U500": 2.0,
            "AUC-confirmed@U220": 100.0,
            "route_executed": True,
            "safety_fail": False,
            "hidden_leakage": False,
            "duplicate_coverage_delta": None,
        },
        baseline_metrics={
            "confirmed@U120": 1.0,
            "confirmed@U220": 2.0,
            "confirmed@U440": 2.0,
            "confirmed@U500": 2.0,
            "AUC-confirmed@U220": 100.0,
        },
    )
    visibility_counterexample = _visibility_counterexample()
    checks = {
        "feature_abi_unchanged": int(pool["candidate_feature_dim"]) == 106,
        "candidate_set_hash_binds_route_contract": (
            bool(candidate_set.candidate_set_hash)
            and candidate_set.candidate_set_hash != mutated_candidate_set.candidate_set_hash
        ),
        "candidate_set_hash_binds_route_contract_owner": (
            candidate_set.candidate_set_hash != owner_mutated_candidate_set.candidate_set_hash
        ),
        "diffusion_route_is_executable_and_non_endpoint_only": (
            contract.get("route_executable") is True
            and contract.get("endpoint_only_route_semantics") is False
            and bool(contract.get("source_sampled_route_cells"))
        ),
        "generator_semantics_are_honest_and_hash_bound": (
            contract.get("proposal_generator_semantics") == PROPOSAL_GENERATOR_SEMANTICS
            and contract.get("source_name_is_legacy_abi_alias") is True
            and contract.get("ranking_policy") == ROUTE_RANKING_POLICY_V3
        ),
        "pareto_ranking_demotes_equal_gain_high_regret_route": (
            candidate_identifier(synthetic_ranked[0]) == "efficient-nearby-route"
            and synthetic_dominance["dominated-high-regret-route"] == ["efficient-nearby-route"]
        ),
        "diffusion_route_survives_descriptor_endpoint_collision": (
            str(collision_contract.get("route_contract_owner_source") or "")
            == "diffusion_route_proposal"
            and str(collision_diffusion_candidate.get("action_id"))
            != str(collision_descriptor_candidate.get("action_id"))
            and "diffusion_route_proposal"
            not in set(collision_descriptor_candidate.get("candidate_sources") or [])
            and collision_contract.get("proposal_route_cells") == contract.get("proposal_route_cells")
            and collision_contract.get("source_sampled_route_cells")
            == contract.get("source_sampled_route_cells")
            and str(
                dict(collision_contract.get("proposal_route_report") or {}).get("route_mode")
            )
            == "diffusion_sampled_waypoints_stitched_on_public_graph"
        ),
        "diffusion_owner_mismatch_rejected_before_selection": bool(owner_mismatch_rejected),
        "missing_required_f9_rejected_before_selection": bool(missing_f9_rejected),
        "discovery_route_contract_passes": bool(
            discovery_audit["checks"]["diffusion_public_route_contract_complete"]
        ),
        "selector_keeps_diffusion_opportunity": any(
            "diffusion_route_proposal" in set(item.candidate_sources)
            for item in selected
            if item.action_id != candidate_set.heuristic_default_action_id
        ),
        "bound_route_reused": route == list(contract["proposal_route_cells"])
        and route_report.get("candidate_set_bound_route_reused_without_replanning") is True,
        "altered_bound_route_rejected": bool(altered_rejected),
        "unknown_duplicate_coverage_is_not_zero": label.duplicate_coverage_delta is None,
        "candidate_contract_uses_public_range_fov_los_utility": (
            contract.get("public_visibility_utility_mode")
            == "public_range_vertical_fov_line_of_sight_v1"
            and bool(contract.get("public_visibility_relation_hash"))
        ),
        "synthetic_occlusion_fov_counterexample_changes_utility_order": bool(
            all(dict(visibility_counterexample["checks"]).values())
        ),
        "isaac_not_started": True,
    }
    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass_public_route_regret_contract_smoke" if all(checks.values()) else "fail_public_route_regret_contract_smoke",
        "checks": checks,
        "candidate_set_hash": candidate_set.candidate_set_hash,
        "proposal_route_hash": contract["proposal_route_hash"],
        "public_route_regret": contract["public_route_regret"],
        "visibility_counterexample": visibility_counterexample,
        "claim_boundary": "CPU-only contract smoke; it establishes no Isaac runtime, opportunity headroom, C3 training, RL, QD, or performance result.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite smoke output: {output}")
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"gate_status": result["gate_status"], "output": str(output)}, sort_keys=True))
    return 0 if result["gate_status"].startswith("pass_") else 1


if __name__ == "__main__":
    raise SystemExit(main())
