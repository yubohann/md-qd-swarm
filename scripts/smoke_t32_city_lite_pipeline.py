"""CPU smoke for City-Lite construction and fresh paired-dispatch guards."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import build_t32_city_lite_c3_dispatch as builder
import build_t32_city_lite_runtime_admission as runtime_admission
import derive_t32_rivermark_city_lite as city_lite
import run_t32_c3_candidate_discovery as discovery
import run_t32_c3_forced_return_label as forced_return
import t32_c3_dispatch_loader as loader
import t32_city_lite_legal_free_space_targets as target_geometry
from method.t32_qd_rl.contracts import CandidateAction, CandidateSet
from method.t32_qd_rl.public_route_regret import PUBLIC_ROUTE_REGRET_SCHEMA
from method.t32_qd_rl.route_candidate_selection import annotate_stochastic_route_contract


SCENE_CONTRACT = (
    ROOT
    / "isaaclab_high_fidelity_scenes"
    / "hi_fi_search_rescue_rivermark_city_lite_v1_r2"
    / "rivermark_city_lite_scene_contract_v1.json"
)
RETIRED_STAGING_ARC_SCENE_CONTRACT = (
    ROOT
    / "isaaclab_high_fidelity_scenes"
    / "hi_fi_search_rescue_rivermark_city_lite_v1"
    / "rivermark_city_lite_scene_contract_v1.json"
)
ISAAC_PYTHON = Path(r"C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe")


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ValueError(f"refusing to overwrite smoke fixture: {path}")
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _bind(path: Path) -> dict[str, Any]:
    return builder._binding(path)


def _expect_rejected(function: Callable[[], Any]) -> bool:
    try:
        function()
    except (builder.DispatchError, city_lite.CityLiteError, OSError, KeyError, TypeError, ValueError):
        return True
    return False


def _fixtures(root: Path, *, seed: int) -> dict[str, Path]:
    scene = city_lite.validate_contract(SCENE_CONTRACT)
    final_usd = Path(str(dict(dict(scene["outputs"])["final_combined_usd"])["path"]))
    geometry = runtime_admission._mission_geometry(scene)
    targets, target_audit = runtime_admission._hidden_targets(
        seed=seed,
        final_usd=final_usd,
        geometry=geometry,
        profile="G0",
    )
    target_ids = [str(row["target_id"]) for row in targets]
    admission = root / "city_lite_runtime_admission.json"
    _write(
        admission,
        {
            "schema": builder.ADMISSION_SCHEMA,
            "scene_id": builder.SCENE_ID,
            "gate_status": "pass_city_lite_runtime_admission",
            "bindings": {"scene_contract": _bind(SCENE_CONTRACT)},
            "checks": {
                "scene_load": True,
                "zero_unresolved_references": True,
                "collision": True,
                "lidar_visibility": True,
                "target_legality": True,
                "route_execution": True,
                "safety": True,
                "runtime_stability": True,
                "single_isaac_process": True,
            },
            "fixture_only": False,
            "long_rollout_started": False,
        },
    )
    public = root / "public_manifest.json"
    hidden = root / "hidden_manifest.json"
    _write(
        public,
        {
            "schema": "smoke_city_lite_public_target_manifest_v1",
            "layout_id": builder.SCENE_ID,
            "usd_path": str(final_usd),
            "base_seed": seed,
            "geometry_owner": "G0",
            "agent_count": 8,
            "drone_starts": geometry["drone_starts"],
            "formal_scoring_volume_m": geometry["formal_scoring_volume_m"],
            "flight_envelope_m": geometry["flight_envelope_m"],
            "flight_command_envelope_m": geometry["flight_command_envelope_m"],
            "target_count": 32,
            "target_ids": target_ids,
            "policy_may_load_this_file": True,
            "target_coordinates_available_to_policy": False,
            "hidden_outcome_available_to_policy": False,
            "target_generation": target_geometry.VERSION,
            "target_geometry_contract": str(dict(target_audit["profile"]).get("target_geometry_contract")),
        },
    )
    _write(
        hidden,
        {
            "schema": "smoke_city_lite_hidden_target_manifest_v1",
            "layout_id": builder.SCENE_ID,
            "base_seed": seed,
            "geometry_owner": "G0",
            "layout_hash": runtime_admission._sha256(final_usd),
            "policy_loadable": False,
            "targets": targets,
        },
    )
    target_audit_path = root / "target_geometry_audit.json"
    _write(target_audit_path, target_audit)
    target = root / "target_contract.json"
    _write(
        target,
        {
            "schema": builder.TARGET_SCHEMA,
            "scene_id": builder.SCENE_ID,
            "target_version": "city_lite_c3_opportunity_visibility_targets_v4",
            "scene_contract": _bind(SCENE_CONTRACT),
            "runtime_admission": _bind(admission),
            "pairs": [
                {
                    "base_seed": seed,
                    "scenario_cell_id": "G0T1",
                    "geometry_owner": "G0",
                    "layout_id": builder.SCENE_ID,
                    "geometry_contract": {
                        "static_usd_hash": runtime_admission._sha256(final_usd),
                        "target_geometry_contract": str(dict(target_audit["profile"]).get("target_geometry_contract")),
                        "target_coordinate_order_sha256": target_audit["target_coordinate_order_sha256"],
                        "target_geometry_audit_sha256": hashlib.sha256(
                            json.dumps(target_audit, sort_keys=True).encode("utf-8")
                        ).hexdigest(),
                    },
                    "public_manifest": _bind(public),
                    "hidden_manifest_evaluator_only": _bind(hidden),
                    "target_geometry_audit": _bind(target_audit_path),
                }
            ],
        },
    )
    seeds = root / "seed_allocation.json"
    _write(
        seeds,
        {
            "schema": builder.SEED_SCHEMA,
            "allocation_version": "city_lite_smoke_v1",
            "paired_cohort_id": "city_lite_smoke_paired_cohort_v1",
            "paired_gate_seeds": [seed + offset for offset in range(builder.MIN_PAIRED_GATE_SEEDS)],
            "train_seeds": [],
            "development_seeds": [],
            "consumed_or_historical_seeds": sorted(builder.KNOWN_HISTORICAL_SEEDS),
            "c3_protocol": dict(builder.EARLY_EFFICIENCY_PROTOCOL),
        },
    )
    runtime = root / "runtime_control.json"
    _write(runtime, builder.expected_runtime_control())
    checkpoint_paths: dict[str, Path] = {}
    for name in ("c1b", "ranker", "base_policy", "e8g_gate"):
        path = root / f"{name}.fixture"
        path.write_bytes(f"smoke-only-{name}\n".encode("ascii"))
        checkpoint_paths[name] = path
    return {
        "admission": admission,
        "public": public,
        "hidden": hidden,
        "target": target,
        "target_audit": target_audit_path,
        "seeds": seeds,
        "runtime": runtime,
        **checkpoint_paths,
    }


def _build(root: Path, fixtures: dict[str, Path], *, seed: int) -> dict[str, Any]:
    return builder.build(
        output_root=root / "dispatch",
        scene_contract_path=SCENE_CONTRACT,
        admission_path=fixtures["admission"],
        target_contract_path=fixtures["target"],
        seed_allocation_path=fixtures["seeds"],
        runtime_control_path=fixtures["runtime"],
        seed=seed,
        scenario_cell="G0T1",
        isaac_python=ISAAC_PYTHON,
        e8g_runner=builder.E8G_DEFAULT,
        descriptor_ranker=fixtures["ranker"],
        device="cuda:0",
    )


def _family_lineage_smoke() -> dict[str, bool]:
    features = [0.0] * 106
    features[86] = 0.2
    features[88] = 0.2

    def action(
        action_id: str,
        cell: int,
        sources: tuple[str, ...],
        *,
        score: float,
        opportunity: bool = False,
        hard_negative: bool = False,
        primary_source: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CandidateAction:
        return CandidateAction(
            action_id=action_id,
            action_type="search",
            agent_id=0,
            public_cell_index=cell,
            public_cell_xyz=(float(cell * 20), 0.0, 9.0),
            altitude_m=9.0,
            candidate_sources=sources,
            primary_source=str(sources[0] if primary_source is None else primary_source),
            heuristic_score=score,
            heuristic_default_score=score - 0.2,
            heuristic_default_score_gap=0.2,
            rl_opportunity_candidate=opportunity,
            hard_negative_candidate=hard_negative,
            features=tuple(features),
            metadata={} if metadata is None else metadata,
        )

    diffusion_route_contract = annotate_stochastic_route_contract({
        "public_route_contract_schema": PUBLIC_ROUTE_REGRET_SCHEMA,
        "public_only": True,
        "evaluator_hidden_state_used": False,
        "route_contract_owner_source": "diffusion_route_proposal",
        "route_executable": True,
        "endpoint_only_route_semantics": False,
        "proposal_route_cells": [0, 1],
        "proposal_route_hash": "city_lite_lineage_smoke_diffusion_route_v1",
        "proposal_route_report_semantic": {
            "route_mode": "diffusion_sampled_waypoints_stitched_on_public_graph",
            "route_hash": "city_lite_lineage_smoke_diffusion_route_v1",
        },
        "source_sampled_route_cells": [0, 1],
        "route_length_m": 20.0,
        "route_cost_m": 20.0,
        "expected_travel_updates": 5.0,
        "counterfactual_default_route_cells": [0],
        "counterfactual_default_action_id": "default",
        "counterfactual_default_route_hash": "city_lite_lineage_smoke_default_route_v1",
        "counterfactual_default_team_route_hash": "city_lite_lineage_smoke_default_team_v1",
        "counterfactual_default_route_length_m": 0.0,
        "rejoin_route_cells": [1, 0],
        "projected_rejoined_route_cells": [0, 1, 0],
        "rejoin_route_cost_m": 20.0,
        "rejoin_route_length_m": 20.0,
        "candidate_unique_public_coverage_cells": 1,
        "candidate_gain_per_expected_update": 0.2,
        "projected_team_unique_coverage_u220": 2.0,
        "counterfactual_default_team_unique_coverage_u220": 1.0,
        "projected_team_unique_coverage_delta_u220": 1.0,
        "projected_team_unique_coverage_u500": 2.0,
        "counterfactual_default_team_unique_coverage_u500": 1.0,
        "projected_team_unique_coverage_delta_u500": 1.0,
        "terminal_public_coverage_non_regression": True,
        "candidate_team_overlap_cells": 0,
        "counterfactual_default_team_overlap_cells": 0,
        "candidate_team_workload_imbalance_m": 0.0,
        "counterfactual_default_team_workload_imbalance_m": 0.0,
        "public_route_regret_components": {
            "extra_travel_updates": 0.0,
            "abandoned_unobserved_route_debt_cells": 0.0,
            "rejoin_cost_m": 20.0,
            "team_overlap_ratio": 0.0,
            "workload_imbalance_delta_m": 0.0,
        },
        "public_route_regret": 20.0,
    })

    def report(candidates: tuple[CandidateAction, ...]) -> dict[str, Any]:
        candidate_set = CandidateSet(
            desc_prime=(0.0,) * 8,
            public_state_hash="city_lite_lineage_smoke_public_state",
            decision_context="runtime_retask",
            candidates=candidates,
            heuristic_default_action_id="default",
        )
        payload = candidate_set.to_dict()
        payload.update(
            {
                "candidate_set_hash": candidate_set.candidate_set_hash,
                "t32_candidate_action_decision_context": "runtime_retask",
                "t32_candidate_action_decision_policy_update_index": 1,
            }
        )
        return payload

    ordinary = report(
        (
            action("default", 0, ("route_continuity",), score=0.9),
            action(
                "diffusion",
                1,
                ("diffusion_route_proposal", "graph_attention_candidate"),
                score=0.8,
                opportunity=True,
                primary_source="diffusion_route_proposal",
                metadata={
                    "public_cell_list_position": 1,
                    "public_route_contract": diffusion_route_contract,
                },
            ),
            action(
                "descriptor",
                2,
                ("descriptor_cell_ranker_candidate", "sector_altitude_debt"),
                score=0.7,
                opportunity=True,
                primary_source="descriptor_cell_ranker_candidate",
            ),
            action("f9", 3, ("myopic_confusable_candidate",), score=0.6, hard_negative=True),
        )
    )
    _, candidate_set, selected = discovery.select_candidate_decision([ordinary], builder.candidate_policy())
    roles = [str(row.get("role") or "") for row in selected]
    lineages = [dict(row.get("opportunity_family_lineage") or {}) for row in selected[1:3]]
    valid_result = {
        "schema": discovery.SCHEMA,
        "status": "pass_c3_candidate_discovery",
        "hidden_leakage": False,
        "route_lineage_required": True,
        "decision": {
            "public_state_hash": candidate_set.public_state_hash,
            "candidate_set_hash": candidate_set.candidate_set_hash,
            "candidate_set": candidate_set.to_dict(),
        },
        "selected_actions": selected,
        "opportunity_family_contract": {
            "schema": discovery.FAMILY_LINEAGE_SCHEMA,
            "required": True,
            "roles": ["diffusion_opportunity", "descriptor_opportunity"],
        },
    }
    validator_accepts = True
    try:
        discovery.validate_discovery_result(valid_result)
    except discovery.DiscoveryError:
        validator_accepts = False

    forced_manifest = {
        "command_plan": {
            "forced_action_order": [
                {"action_index": 0, "expected_role": "heuristic_default", "opportunity_family": None},
                {"action_index": 1, "expected_role": "diffusion_opportunity", "opportunity_family": "diffusion_opportunity"},
                {"action_index": 2, "expected_role": "descriptor_opportunity", "opportunity_family": "descriptor_opportunity"},
                {"action_index": 3, "expected_role": "f9_hard_negative", "opportunity_family": None},
            ]
        }
    }
    decision = dict(valid_result["decision"])
    forced_bindings_accept = True
    for index, row in enumerate(selected):
        try:
            forced_return._validate_selected_action_role(
                manifest=forced_manifest,
                selected_row=dict(row),
                action=dict(row["action"]),
                action_index=index,
                decision=decision,
            )
        except forced_return.ForcedReturnError:
            forced_bindings_accept = False
    forced_mismatch_rejected = False
    bad_manifest = json.loads(json.dumps(forced_manifest))
    bad_manifest["command_plan"]["forced_action_order"][1]["expected_role"] = "descriptor_opportunity"
    try:
        forced_return._validate_selected_action_role(
            manifest=bad_manifest,
            selected_row=dict(selected[1]),
            action=dict(selected[1]["action"]),
            action_index=1,
            decision=decision,
        )
    except forced_return.ForcedReturnError:
        forced_mismatch_rejected = True

    ambiguous = report(
        (
            action("default", 0, ("route_continuity",), score=0.9),
            action(
                "ambiguous",
                1,
                ("diffusion_route_proposal", "descriptor_cell_ranker_candidate"),
                score=0.85,
                opportunity=True,
                primary_source="",
            ),
            action("descriptor", 2, ("descriptor_cell_ranker_candidate",), score=0.8, opportunity=True),
            action("f9", 3, ("myopic_confusable_candidate",), score=0.6, hard_negative=True),
        )
    )
    ambiguous_rejected = False
    try:
        discovery.select_candidate_decision([ambiguous], builder.candidate_policy())
    except discovery.DiscoveryError:
        ambiguous_rejected = True

    multiple_primary = report(
        (
            action("default", 0, ("route_continuity",), score=0.9),
            action(
                "multiple-primary",
                1,
                ("diffusion_route_proposal", "descriptor_cell_ranker_candidate"),
                score=0.85,
                opportunity=True,
                primary_source="diffusion_route_proposal+descriptor_cell_ranker_candidate",
            ),
            action("descriptor", 2, ("descriptor_cell_ranker_candidate",), score=0.8, opportunity=True),
            action("f9", 3, ("myopic_confusable_candidate",), score=0.6, hard_negative=True),
        )
    )
    multiple_primary_rejected = False
    try:
        discovery.select_candidate_decision([multiple_primary], builder.candidate_policy())
    except discovery.DiscoveryError:
        multiple_primary_rejected = True

    return {
        "explicit_family_roles": roles
        == ["heuristic_default", "diffusion_opportunity", "descriptor_opportunity", "f9_hard_negative"],
        "family_lineage_candidate_set_bound": all(
            lineage.get("candidate_set_hash") == candidate_set.candidate_set_hash
            and lineage.get("public_state_hash") == candidate_set.public_state_hash
            and lineage.get("role") == role
            and lineage.get("primary_source") == selected[index + 1]["action"]["primary_source"]
            for index, (lineage, role) in enumerate(zip(lineages, roles[1:3]))
        ),
        "discovery_validator_accepts_explicit_family_roles": validator_accepts,
        "forced_runner_accepts_bound_family_roles": forced_bindings_accept,
        "forced_runner_rejects_manifest_role_mismatch": forced_mismatch_rejected,
        "secondary_sources_with_unique_primary_family_accepted": validator_accepts,
        "ambiguous_source_family_rejected": ambiguous_rejected,
        "multiple_primary_family_claim_rejected": multiple_primary_rejected,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    started_utc = datetime.now(timezone.utc).isoformat()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT.resolve()) or output.drive.upper() == "F:":
        parser.error("output must be a new project-local artifact outside F:")
    scene = city_lite.validate_contract(SCENE_CONTRACT)
    seed = max(builder.KNOWN_HISTORICAL_SEEDS) + 1000
    debug = ROOT / "debug"
    debug.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="city-lite-pipeline-smoke-", dir=debug) as temporary:
        work = Path(temporary)
        fixtures = _fixtures(work, seed=seed)
        manifest = _build(work, fixtures, seed=seed)
        lineage_checks = _family_lineage_smoke()
        dispatch = work / "dispatch" / "city_lite_c3_paired_dispatch_manifest.json"
        loader_valid = loader.validate(dispatch)

        mutated_retry = work / "mutated_retry_dispatch.json"
        retry_payload = json.loads(json.dumps(manifest))
        retry_payload["budget"]["maximum_retries_per_row"] = 1
        retry_payload["payload_sha256"] = builder._payload_sha256(retry_payload)
        _write(mutated_retry, retry_payload)

        bad_admission = work / "bad_unresolved_admission.json"
        admission_payload = json.loads(fixtures["admission"].read_text(encoding="utf-8"))
        admission_payload["checks"]["zero_unresolved_references"] = False
        admission_payload["gate_status"] = "fail_city_lite_runtime_admission"
        _write(bad_admission, admission_payload)

        fixture_admission = work / "fixture_runtime_admission.json"
        fixture_admission_payload = json.loads(fixtures["admission"].read_text(encoding="utf-8"))
        fixture_admission_payload["fixture_only"] = True
        _write(fixture_admission, fixture_admission_payload)

        bad_target_version = work / "bad_target_version.json"
        target_payload = json.loads(fixtures["target"].read_text(encoding="utf-8"))
        target_payload.pop("target_version")
        _write(bad_target_version, target_payload)

        historical_target_version = work / "historical_target_version.json"
        historical_target_payload = json.loads(fixtures["target"].read_text(encoding="utf-8"))
        historical_target_payload["target_version"] = "city_lite_resume_r14"
        _write(historical_target_version, historical_target_payload)

        overlapping_seed_allocation = work / "overlapping_seed_allocation.json"
        overlapping_seed_payload = json.loads(fixtures["seeds"].read_text(encoding="utf-8"))
        overlapping_seed_payload["train_seeds"] = [seed]
        _write(overlapping_seed_allocation, overlapping_seed_payload)

        full_city_public = work / "full_city_public.json"
        public_payload = json.loads(fixtures["public"].read_text(encoding="utf-8"))
        public_payload["layout_id"] = "RIVERMARK_CITY"
        _write(full_city_public, public_payload)
        full_city_target = work / "full_city_target.json"
        full_target_payload = json.loads(fixtures["target"].read_text(encoding="utf-8"))
        full_target_payload["pairs"][0]["public_manifest"] = _bind(full_city_public)
        _write(full_city_target, full_target_payload)

        retired_dispatch = work / "retired_dispatch.json"
        _write(retired_dispatch, {"schema": "md_qd_swarm_t32_city_u500_r14_v14_transfer_dispatch_v1"})

        clean_exit = subprocess.CompletedProcess([], 0, "", "")
        parent_completion = runtime_admission._runtime_completion_evidence(
            gate={
                "live_run_state": "payload_written_close_pending",
                "gate_status": "matrix_row_complete",
                "run_completed_at_utc": "2026-07-15T00:00:00+00:00",
                "policy_update_count": 500,
            },
            status={"live_run_state": "payload_written_close_pending"},
            completed=clean_exit,
        )
        partial_completion = runtime_admission._runtime_completion_evidence(
            gate={
                "live_run_state": "payload_written_close_pending",
                "gate_status": "matrix_row_complete",
                "run_completed_at_utc": "2026-07-15T00:00:00+00:00",
                "policy_update_count": 499,
            },
            status={"live_run_state": "payload_written_close_pending"},
            completed=clean_exit,
        )

        job = dict(manifest["jobs"][0])
        discovery_output = Path(str(job["output_dir"])).resolve()
        discovery_output.mkdir(parents=True, exist_ok=True)
        city_lite_discovery_command = discovery._command(manifest, job, discovery_output)
        physical_smoke = work / "same_contract_physical_smoke.json"
        _write(
            physical_smoke,
            {
                "schema": builder.PHYSICAL_SMOKE_SCHEMA,
                "scene_id": builder.SCENE_ID,
                "gate_status": "pass_city_lite_same_contract_physical_smoke",
                "checks": {name: True for name in sorted(builder.PHYSICAL_SMOKE_CHECKS)},
                "hidden_leakage": False,
                "resource_usage": dict(builder.PARALLEL_RESOURCE_CONTRACT),
                "same_contract": builder._physical_smoke_contract(manifest),
                "parallel_block_authorized": True,
            },
        )
        smoke_status = work / "current_status.json"
        _write(
            smoke_status,
            {
                "current_permission": {
                    "city_lite_paired_g0t1_allowed": False,
                    "city_lite_same_contract_physical_smoke_allowed": False,
                }
            },
        )
        authorization_path = discovery_output / "c3_one_action_authorization.json"
        authorization = builder.authorize_action(
            output_path=authorization_path,
            manifest_path=dispatch,
            job_id=str(job["job_id"]),
            action_kind="candidate_discovery",
            action_index=None,
            action_output=discovery_output,
            physical_smoke_path=physical_smoke,
            current_status_path=smoke_status,
        )
        authorization_wrong_runner_rejected = _expect_rejected(
            lambda: builder.validate_action_authorization(
                authorization_path,
                manifest_path=dispatch,
                manifest=manifest,
                job=job,
                action_kind="candidate_discovery",
                action_index=None,
                output_dir=discovery_output,
                entrypoint=builder.FORCED,
            )
        )
        consumption = builder.consume_action_authorization(
            authorization,
            authorization_path=authorization_path,
            output_dir=discovery_output,
        )
        authorization_reuse_rejected = _expect_rejected(
            lambda: builder.validate_action_authorization(
                authorization_path,
                manifest_path=dispatch,
                manifest=manifest,
                job=job,
                action_kind="candidate_discovery",
                action_index=None,
                output_dir=discovery_output,
                entrypoint=builder.DISCOVERY,
            )
        )

        checks = {
            "real_city_lite_static_contract_valid": scene.get("gate_status") == "pass_city_lite_static_construction",
            "real_city_lite_zero_active_unresolved": int(dict(scene.get("stage_probe") or {}).get("unresolved_diagnostic_count", -1)) == 0,
            "retired_pre_move_scene_contract_rejected": _expect_rejected(
                lambda: city_lite.validate_contract(RETIRED_STAGING_ARC_SCENE_CONTRACT)
            ),
            "current_runner_parser_abi_bound": bool(builder._runner_cli_contract()),
            "current_city_lite_c3_isaac_parser_abi_bound": bool(
                builder._city_lite_c3_runner_contract(builder.E8G_DEFAULT)
            ),
            "positive_fresh_single_job_build": manifest.get("schema") == builder.SCHEMA and len(manifest.get("jobs") or []) == 1,
            "positive_loader_accepts_new_schema": loader_valid.get("payload_sha256") == manifest.get("payload_sha256"),
            "parallelism_is_four": (
                int(dict(manifest["budget"])["maximum_parallel_isaac_processes"]) == 4
                and int(dict(manifest["budget"])["maximum_parallel_per_block"]) == 4
                and dict(dict(manifest["command_plan"])["resource_contract"])
                == builder.PARALLEL_RESOURCE_CONTRACT
            ),
            "retry_is_zero": int(dict(manifest["budget"])["maximum_retries_per_row"]) == 0,
            "all_execution_permissions_closed": all(
                value is False for key, value in dict(manifest["permissions"]).items() if key != "command_only_preflight"
            ),
            "forced_order_is_default_diffusion_descriptor_f9": [
                row["expected_role"] for row in dict(manifest["command_plan"])["forced_action_order"]
            ] == ["heuristic_default", "diffusion_opportunity", "descriptor_opportunity", "f9_hard_negative"],
            "early_efficiency_primary_and_terminal_u500_nonregression_are_frozen": (
                dict(manifest["return_contract"]).get("name") == builder.C3_RETURN_WEIGHT_CONTRACT
                and dict(manifest["return_contract"]).get("primary_metric") == "auc_confirmed_u220"
                and int(dict(manifest["return_contract"]).get("primary_horizon_updates", -1)) == 220
                and dict(manifest["return_contract"]).get("terminal_u500_policy") == "hard_non_regression_only"
                and dict(dict(manifest["command_plan"])["opportunity_gate"]).get("primary_delta")
                == "delta_aurc_confirmed_u220_vs_same_seed_default"
            ),
            "paired_evidence_releases_only_split_disjoint_fresh_collection": (
                dict(dict(manifest["command_plan"])["opportunity_gate"]).get("fresh_train_collection_release")
                == "requires_complete_execution_valid_paired_slate_but_not_paired_headroom"
                and dict(dict(manifest["command_plan"])["opportunity_gate"]).get("paired_seed_training")
                == "forbidden_paired_gate_seeds_are_non_gradient_evidence"
                and dict(dict(manifest["command_plan"])["opportunity_gate"]).get("family_headroom_gate")
                == "positive_fraction_mean_delta_and_u500_non_regression_required_for_method_promotion_not_collection_release"
                and dict(manifest["command_plan"]).get("stop_after_opportunity_family_headroom_failure") is False
            ),
            "discovery_command_is_explicit_city_lite_and_legacy_gate_free": (
                "--city-lite-c3-candidate-mode" in city_lite_discovery_command
                and "--city-lite-scene-contract" in city_lite_discovery_command
                and "--e8g-gate" not in city_lite_discovery_command
                and "--e8j-gate" not in city_lite_discovery_command
                and city_lite_discovery_command[city_lite_discovery_command.index("--device") + 1] == "cuda:0"
                and city_lite_discovery_command[
                    city_lite_discovery_command.index("--actor-command-residual-gain-m") + 1
                ]
                == "0.0"
            ),
            **lineage_checks,
            "historical_seed_rejected": _expect_rejected(lambda: builder._validate_seed_allocation(fixtures["seeds"], 2026079725)),
            "historical_r14_path_rejected": _expect_rejected(
                lambda: builder._reject_path(ROOT / "paper_notes" / "t32_city_only_c3_collection_dispatch_cityslate_20260714_r14_v14_u500_r3", "negative")
            ),
            "retired_dispatch_schema_rejected_by_current_loader": _expect_rejected(
                lambda: loader.validate(retired_dispatch)
            ),
            "full_city_layout_rejected": _expect_rejected(
                lambda: builder._validate_target_contract(
                    full_city_target,
                    scene_contract_path=SCENE_CONTRACT,
                    admission_path=fixtures["admission"],
                    seed=seed,
                    scenario_cell="G0T1",
                )
            ),
            "missing_target_version_rejected": _expect_rejected(
                lambda: builder._validate_target_contract(
                    bad_target_version,
                    scene_contract_path=SCENE_CONTRACT,
                    admission_path=fixtures["admission"],
                    seed=seed,
                    scenario_cell="G0T1",
                )
            ),
            "unresolved_runtime_admission_rejected": _expect_rejected(
                lambda: builder._validate_admission(bad_admission, SCENE_CONTRACT)
            ),
            "fixture_runtime_admission_rejected": _expect_rejected(
                lambda: builder._validate_admission(fixture_admission, SCENE_CONTRACT)
            ),
            "historical_target_version_rejected": _expect_rejected(
                lambda: builder._validate_target_contract(
                    historical_target_version,
                    scene_contract_path=SCENE_CONTRACT,
                    admission_path=fixtures["admission"],
                    seed=seed,
                    scenario_cell="G0T1",
                )
            ),
            "cross_split_seed_overlap_rejected": _expect_rejected(
                lambda: builder._validate_seed_allocation(overlapping_seed_allocation, seed)
            ),
            "retry_one_rejected_even_with_fresh_payload_hash": _expect_rejected(lambda: builder.validate(mutated_retry)),
            "runtime_parent_clean_exit_completion_accepted": parent_completion == {
                "completed": True,
                "source": "parent_subprocess_clean_exit_after_final_runner_payload",
                "runtime_end_utc": "2026-07-15T00:00:00+00:00",
            },
            "runtime_partial_completion_rejected": partial_completion == {
                "completed": False,
                "source": "no_durable_completion_evidence",
                "runtime_end_utc": None,
            },
            "consumed_admission_seeds_rejected": {
                352781178,
                365252940,
                899169874,
                763441267,
            }.issubset(runtime_admission.FORBIDDEN_RUNTIME_SEEDS),
            "one_action_authorization_binds_dispatch_physical_smoke_and_status": (
                authorization.get("dispatch_payload_sha256") == manifest.get("payload_sha256")
                and authorization.get("physical_smoke") == _bind(physical_smoke)
                and authorization.get("current_status") == _bind(smoke_status)
                and consumption.get("path") == str(discovery_output / "c3_one_action_authorization_consumed.json")
            ),
            "one_action_authorization_rejects_wrong_runner": authorization_wrong_runner_rejected,
            "one_action_authorization_is_single_use": authorization_reuse_rejected,
            "no_isaac_started": True,
        }
    payload = {
        "schema": "md_qd_swarm_t32_city_lite_pipeline_cpu_smoke_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_start_utc": started_utc,
        "runtime_end_utc": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
        "gate_status": "pass_city_lite_pipeline_cpu_smoke" if all(checks.values()) else "fail_city_lite_pipeline_cpu_smoke",
        "result": {
            "status": "pass" if all(checks.values()) else "fail",
            "check_count": len(checks),
            "isaac_started": False,
            "simulation_app_started": False,
        },
        "gate": {
            "status": "pass" if all(checks.values()) else "fail",
            "next_stage_released": False,
            "reason": "CPU-only lineage and dispatch validation cannot release a live rollout.",
        },
        "bindings": {
            "scene_contract": _bind(SCENE_CONTRACT),
            "source_files": {
                name: _bind(ROOT / "scripts" / name)
                for name in (
                    "build_t32_city_lite_c3_dispatch.py",
                    "build_t32_city_lite_runtime_admission.py",
                    "build_t32_city_lite_same_contract_physical_smoke.py",
                    "t32_city_lite_legal_free_space_targets.py",
                    "run_t32_c3_candidate_discovery.py",
                    "run_t32_c3_forced_return_label.py",
                    "t32_c3_dispatch_loader.py",
                    "audit_t32_city_lite_c3_paired_cohort.py",
                    "build_t32_city_lite_c3_paired_inputs.py",
                    "smoke_t32_c3_staged_family_execution.py",
                    "smoke_t32_city_lite_pipeline.py",
                    "smoke_t32_city_lite_same_contract_physical_smoke.py",
                )
            } | {"c3_terminal_executor": _bind(ROOT / "RUN_C3_UNTIL_TERMINAL.py")},
            "runner_parser_abi": builder._runner_cli_contract(),
        },
        "status_patch": {
            "c3_source_family_lineage": "pass_cpu_only",
            "city_lite_runtime_admission": "not_assessed_cpu_only",
            "city_lite_live_permissions_released": False,
        },
        "failure_class": None if all(checks.values()) else "source_or_contract_validation_failure",
        "permissions": {
            "runtime_admission_preflight": True,
            "runtime_admission_live": False,
            "paired_opportunity_live": False,
            "collection": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
            "validation": False,
            "sealed_final": False,
        },
        "resource_usage": {
            "isaac_processes": 0,
            "workers": 0,
            "retry": 0,
        },
        "stdout": "emitted by this smoke entrypoint",
        "stderr": "",
        "cancellation_status": "not_applicable_cpu_only",
        "isaac_started": False,
        "simulation_app_started": False,
        "long_rollout_started": False,
        "claim_boundary": "CPU-only synthetic dispatch guard smoke plus read-only validation of the real static City-Lite contract. It is not runtime scene admission, C3 evidence, validation, or blind evidence.",
    }
    _write(output, payload)
    print(json.dumps({"output": str(output), "gate_status": payload["gate_status"], "checks": checks}, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
