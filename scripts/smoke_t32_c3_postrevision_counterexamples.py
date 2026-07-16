"""CPU-only falsifying tests for the C3-S5 route and label contracts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for path in (ROOT, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import audit_t32_city_lite_c3_paired_cohort as auditor  # noqa: E402
import analyze_t32_c3_candidate_public_headroom as headroom_analyzer  # noqa: E402
from build_t32_candidate_action_dataset import build_live_candidate_action_pool  # noqa: E402
from method.t32_qd_rl.public_route_regret import build_public_route_contract  # noqa: E402
from method.t32_qd_rl.route_candidate_selection import rank_stochastic_route_candidates  # noqa: E402


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _same_as_default_contract() -> dict[str, Any]:
    route = [0, 1, 2]
    xyz = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)]
    graph = {
        0: [(1, 1.0, 1.0)],
        1: [(0, 1.0, 1.0), (2, 1.0, 1.0)],
        2: [(1, 1.0, 1.0)],
    }
    return build_public_route_contract(
        agent_id=0,
        candidate_route_cells=route,
        candidate_route_report={
            "route_found": True,
            "route_mode": "cpu_counterexample",
            "route_length_m": 2.0,
            "route_cost_m": 2.0,
        },
        current_route_chains=[route],
        counterfactual_default_route_chains=[route],
        starts=[xyz[0]],
        public_cell_xyz=xyz,
        public_route_graph=graph,
        observed_cell_positions=set(),
        sensor_radius_m=0.1,
        max_distance_per_policy_update_m=1.0,
        decision_update_index=0,
        public_visibility_relation={0: [0], 1: [1], 2: [2]},
    )


def _other_agent_drift_contract() -> dict[str, Any]:
    xyz = [(float(index), 0.0, 0.0) for index in range(4)]
    graph = {
        0: [(1, 1.0, 1.0)],
        1: [(0, 1.0, 1.0), (2, 1.0, 1.0)],
        2: [(1, 1.0, 1.0), (3, 1.0, 1.0)],
        3: [(2, 1.0, 1.0)],
    }
    return build_public_route_contract(
        agent_id=0,
        candidate_route_cells=[0],
        candidate_route_report={
            "route_found": True,
            "route_mode": "cpu_counterexample",
            "route_length_m": 0.0,
            "route_cost_m": 0.0,
        },
        current_route_chains=[[0], [2, 3]],
        counterfactual_default_route_chains=[[0], [1]],
        starts=[xyz[0], xyz[1]],
        public_cell_xyz=xyz,
        public_route_graph=graph,
        observed_cell_positions=set(),
        sensor_radius_m=0.1,
        max_distance_per_policy_update_m=1.0,
        decision_update_index=0,
        public_visibility_relation={index: [index] for index in range(4)},
    )


def _route_candidate(action_id: str, *, gain: float, regret: float) -> dict[str, Any]:
    return {
        "action_id": action_id,
        "agent_id": 0,
        "candidate_sources": ["diffusion_route_proposal"],
        "heuristic_score": 0.5,
        "metadata": {"public_route_contract": {
            "route_contract_owner_source": "diffusion_route_proposal",
            "route_executable": True,
            "endpoint_only_route_semantics": False,
            "evaluator_hidden_state_used": False,
            "terminal_public_coverage_non_regression": True,
            "candidate_gain_per_expected_update": gain,
            "public_route_regret": regret,
            "projected_team_unique_coverage_delta_u220": 10.0,
            "projected_team_unique_coverage_delta_u500": 0.0,
            "candidate_unique_public_coverage_cells": 10.0,
            "expected_travel_updates": 1.0,
            "route_length_m": 20.0,
        }},
    }


def _deployment_screen(work: Path) -> dict[str, Any]:
    semantic = work / "deployment_semantic.json"
    _write(semantic, {
        "candidate_decision": {
            "candidate_set": {
                "candidate_set_hash": "cpu-counterexample-candidate-set",
                "public_state_hash": "cpu-counterexample-public-state",
                "candidate_actions": [
                    _route_candidate("epsilon-higher-gain-high-regret", gain=0.150001, regret=1000.0),
                    _route_candidate("epsilon-lower-gain-low-regret", gain=0.150000, regret=1.0),
                ],
            }
        }
    })
    return headroom_analyzer.analyze(semantic_result=semantic)


def _prefix_admission_counterexample() -> dict[str, Any]:
    """Expose endpoint-only horizon collapse without starting Isaac.

    The first 20 m prefix already observes every public cell.  Longer prefixes
    therefore add no public coverage and can only add travel/rejoin regret.  A
    route-regret-aware stochastic source must retain all sampled prefixes until
    the shared public ranking has selected the deployment route.
    """

    cells = [
        SimpleNamespace(index=index, xyz=(20.0 * float(index), 0.0, 1.0))
        for index in range(5)
    ]
    graph: dict[int, list[tuple[int, float, float]]] = {}
    for index in range(len(cells)):
        edges: list[tuple[int, float, float]] = []
        if index > 0:
            edges.append((index - 1, 20.0, 20.0))
        if index + 1 < len(cells):
            edges.append((index + 1, 20.0, 20.0))
        graph[index] = edges

    def route_details(_agent_id: int, position: int) -> dict[str, Any]:
        route = list(range(int(position) + 1))
        length = 20.0 * float(position)
        return {
            "route_cells": route,
            "route_report": {
                "route_found": True,
                "route_mode": "linear_prefix_counterexample",
                "route_length_m": length,
                "route_cost_m": length,
                "fallback_used": False,
                "failure_reason": "",
            },
        }

    pool = build_live_candidate_action_pool(
        layout_id="stochastic_prefix_counterexample",
        descriptor_pool_index=0,
        desc=[1.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        public_manifest={"layout_id": "stochastic_prefix_counterexample"},
        public_cells=cells,
        cell_features=torch.zeros((len(cells), 10), dtype=torch.float32),
        starts=[[0.0, 0.0, 1.0]],
        base_assignments=[0],
        volume=[0.0, 80.0, -1.0, 1.0, 0.0, 2.0],
        info_gain=[1, 2, 3, 4, 5],
        cell_ranker=None,
        cell_ranker_device=None,
        candidate_top_k_per_source=1,
        descriptor_cell_ranker_top_k_per_agent=1,
        max_candidates_per_decision=64,
        allowed_agent_ids=[0],
        observed_cell_indices={0},
        decision_context="runtime_retask",
        candidate_route_feasible=lambda _agent, _position: True,
        candidate_route_details=route_details,
        public_route_graph=graph,
        current_route_chains=[[0]],
        policy_update_index=24,
        max_distance_per_policy_update_m=1.0,
        sensor_radius_m=0.1,
        public_visibility_relation={
            0: [0],
            1: [0, 1, 2, 3, 4],
            2: [0, 1, 2, 3, 4],
            3: [0, 1, 2, 3, 4],
            4: [0, 1, 2, 3, 4],
        },
    )
    routes = [
        action
        for action in list(pool.get("candidate_actions") or [])
        if str((action.get("metadata") or {}).get("route_contract_owner_source") or "")
        == "diffusion_route_proposal"
    ]
    ranked = rank_stochastic_route_candidates(routes)
    return {
        "emitted_endpoint_positions": sorted(
            int(action["public_cell_list_position"]) for action in routes
        ),
        "ranked_route_lengths_m": [
            float(action["metadata"]["public_route_contract"]["route_length_m"])
            for action in ranked
        ],
        "ranked_sampled_chains": [
            list(action["metadata"]["public_route_contract"].get("source_sampled_route_cells") or [])
            for action in ranked
        ],
    }


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _curve_free_admission(work: Path) -> dict[str, Any]:
    dispatch = work / "dispatch.json"
    _write(dispatch, {
        "schema": auditor.DISPATCH_SCHEMA,
        "scene_id": auditor.SCENE_ID,
        "return_contract": {
            "name": auditor.RETURN_CONTRACT,
            "primary_metric": "auc_confirmed_u220",
            "primary_horizon_updates": auditor.PRIMARY_HORIZON_UPDATES,
            "terminal_u500_policy": "hard_non_regression_only",
        },
    })
    seeds = list(range(650000001, 650000001 + auditor.MIN_COHORT_SIZE))
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        rows.extend([
            {
                "base_seed": seed,
                "role": "heuristic_default",
                "confirmed_u500": 30.0,
                "aurc_confirmed_u220": 100.0,
                "c3_return_delta_vs_default": 0.0,
                "execution_valid": True,
                "hidden_leakage": False,
            },
            {
                "base_seed": seed,
                "role": "diffusion_opportunity",
                "confirmed_u500": 30.0,
                "aurc_confirmed_u220": 101.0,
                "delta_aurc_confirmed_u220": 1.0,
                "c3_return_delta_vs_default": 0.02,
                "execution_valid": True,
                "hidden_leakage": False,
            },
        ])
    envelope = work / "curve_free_envelope.json"
    output = work / "curve_free_audit.json"
    _write(envelope, {
        "schema": auditor.FAMILY_SCREEN_SCHEMA,
        "cohort_id": "curve_free_counterexample",
        "expected_seeds": seeds,
        "families": ["diffusion_opportunity"],
        "screen_family": "diffusion_opportunity",
        "primary_delta_metric": auditor.PRIMARY_DELTA_METRIC,
        "primary_horizon_updates": auditor.PRIMARY_HORIZON_UPDATES,
        "dispatch": {"path": str(dispatch), "sha256": _sha(dispatch)},
        "rows": rows,
    })
    return auditor.audit(envelope, output, screen_family="diffusion_opportunity")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headroom", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT):
        parser.error("output must be a fresh project-local file")

    same_default = _same_as_default_contract()
    other_agent_drift = _other_agent_drift_contract()
    high_regret = _route_candidate("epsilon-higher-gain-high-regret", gain=0.150001, regret=1000.0)
    low_regret = _route_candidate("epsilon-lower-gain-low-regret", gain=0.150000, regret=1.0)
    ranked = rank_stochastic_route_candidates([high_regret, low_regret])
    prefix_admission = _prefix_admission_counterexample()
    with tempfile.TemporaryDirectory(prefix="c3-counterexample-", dir=ROOT / "debug") as temporary:
        work = Path(temporary)
        curve_free = _curve_free_admission(work)
        deployment_screen = _deployment_screen(work)

    headroom = json.loads(args.headroom.resolve().read_text(encoding="utf-8-sig"))
    extreme_positive = [
        row
        for row in list(headroom.get("ranked_stochastic_route_actions") or [])
        if row.get("screen_positive") is True and float(row.get("public_route_regret", 0.0)) >= 98.738
    ]
    checks = {
        "same_as_default_route_has_zero_incremental_gain": (
            float(same_default["projected_team_unique_coverage_delta_u220"]) == 0.0
            and float(same_default["candidate_gain_per_expected_update"]) == 0.0
        ),
        "unselected_agent_routes_cannot_create_candidate_gain": (
            float(other_agent_drift["projected_team_unique_coverage_delta_u220"]) == 0.0
            and float(other_agent_drift["candidate_gain_per_expected_update"]) == 0.0
        ),
        "epsilon_gain_cannot_overwhelm_three_orders_of_regret": (
            str(ranked[0]["action_id"]) == "epsilon-lower-gain-low-regret"
        ),
        "curve_free_rows_fail_label_admission": curve_free.get("label_collection_allowed") is False,
        "extreme_regret_routes_are_not_deployment_positive": (
            deployment_screen.get("deployment_positive_action_id")
            == "epsilon-lower-gain-low-regret"
            and all(
                row.get("deployment_positive") is not True
                for row in deployment_screen.get("ranked_stochastic_route_actions") or []
                if row.get("action_id") == "epsilon-higher-gain-high-regret"
            )
        ),
        "stochastic_prefixes_survive_until_route_regret_ranking": (
            prefix_admission["emitted_endpoint_positions"] == [1, 2, 3, 4]
            and prefix_admission["ranked_route_lengths_m"]
            and float(prefix_admission["ranked_route_lengths_m"][0]) == 20.0
            and prefix_admission["ranked_sampled_chains"][0] == [0, 1]
        ),
        "no_isaac_started": True,
    }
    payload = {
        "schema": "md_qd_swarm_t32_c3_postrevision_counterexample_smoke_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
        "gate_status": "pass_c3_postrevision_counterexample_smoke" if all(checks.values()) else "fail_c3_postrevision_counterexample_smoke",
        "observations": {
            "same_default_contract": same_default,
            "other_agent_drift_contract": other_agent_drift,
            "epsilon_tradeoff_ranked_action_ids": [str(row["action_id"]) for row in ranked],
            "curve_free_label_collection_allowed": curve_free.get("label_collection_allowed"),
            "curve_free_errors": curve_free.get("errors"),
            "synthetic_deployment_positive_action_id": deployment_screen.get(
                "deployment_positive_action_id"
            ),
            "extreme_positive_action_ids": [str(row.get("action_id")) for row in extreme_positive],
            "stochastic_prefix_admission": prefix_admission,
        },
        "claim_boundary": "CPU-only falsifying tests; no Isaac process, target coordinate, realized return, or performance claim.",
    }
    _write(output, payload)
    print(json.dumps({"gate_status": payload["gate_status"], "checks": checks}, sort_keys=True))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
