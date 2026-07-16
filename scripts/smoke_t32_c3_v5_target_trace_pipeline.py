"""CPU-only end-to-end smoke for the C3 V5 target-trace preflight ladder."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import build_t32_city_lite_c3_dispatch as dispatch
import build_t32_city_lite_c3_v5_paired_inputs as v5_inputs
import build_t32_city_lite_c3_paired_inputs as paired_inputs
import build_t32_city_lite_runtime_admission as admission
import build_t32_city_lite_target_free_reference_inputs as reference_inputs
import derive_t32_rivermark_city_lite as city_lite
import supervise_t32_target_free_reference as supervision
import t32_city_lite_legal_free_space_targets as target_geometry


def _canonical(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "size_bytes": path.stat().st_size}


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _fixture_reference(
    *,
    root: Path,
    seed: int,
    final_usd: Path,
    geometry: dict[str, Any],
) -> dict[str, Any]:
    directory = root / "references" / f"seed{seed}"
    public_path, hidden_path = directory / "public_manifest.json", directory / "hidden_manifest.json"
    layout_hash = hashlib.sha256(final_usd.read_bytes()).hexdigest()
    public = {
        "schema": admission.PUBLIC_SCHEMA, "layout_id": city_lite.SCENE_ID,
        "geometry_owner": "TARGET_FREE_DEFAULT_REFERENCE", "base_seed": seed,
        "layout_hash": layout_hash, "usd_path": str(final_usd), "agent_count": 8,
        "drone_starts": geometry["drone_starts"], "formal_scoring_volume_m": geometry["formal_scoring_volume_m"],
        "flight_envelope_m": geometry["flight_envelope_m"], "flight_command_envelope_m": geometry["flight_command_envelope_m"],
        "target_count": 0, "target_ids": [], "target_free_default_reference": True,
        "policy_may_load_this_file": True, "target_coordinates_available_to_policy": False,
        "hidden_outcome_available_to_policy": False,
    }
    hidden = {
        "schema": admission.HIDDEN_SCHEMA, "audit_only": True, "layout_id": city_lite.SCENE_ID,
        "geometry_owner": "TARGET_FREE_DEFAULT_REFERENCE", "base_seed": seed,
        "layout_hash": layout_hash, "policy_loadable": False, "target_free_default_reference": True, "targets": [],
    }
    _write(public_path, public)
    _write(hidden_path, hidden)
    routes = []
    for agent_id, start in enumerate(geometry["drone_starts"]):
        pose = [round(float(value), 6) for value in start[:3]]
        routes.append({"agent_id": agent_id, "policy_update_indices": list(range(500)), "root_xyz_m": [list(pose) for _ in range(500)]})
    route_payload = {"policy_update_count": 500, "agent_count": 8, "root_pose_routes": routes}
    trace = {
        "schema": target_geometry.ACTUAL_TRACE_SCHEMA, "mode": "target_free_actual_robot_root_pose_trace",
        "target_free_reference": True, "layout_id": city_lite.SCENE_ID,
        "geometry_owner": "TARGET_FREE_DEFAULT_REFERENCE", "base_seed": seed,
        "runner": _binding(target_geometry.RUNNER), "public_manifest": _binding(public_path),
        "hidden_manifest": _binding(hidden_path), "policy_update_count": 500, "agent_count": 8,
        "hidden_target_count": 0, "discovery_event_count": 0, "target_state_event_count": 0,
        "target_coordinates_emitted": False, "trace_complete": True, "root_pose_routes": routes,
        "root_pose_route_sha256": _canonical(route_payload),
    }
    run_dir = root / "runs" / f"seed{seed}" / "target_free_default_reference"
    gate_path, status_path = run_dir / "gate_decision.json", run_dir / "live_run_status.json"
    curve = {f"U{index}": 0.0 for index in range(10, 501, 10)}
    _write(gate_path, {
        "gate_status": "matrix_row_complete", "live_run_state": "process_exit_ready",
        "matrix_row_execution_ok": True, "policy_update_count": 500,
        "city_lite_execution_mode": "target_free_default_reference",
        "target_free_default_reference_mode": True,
        "hidden_manifest_loaded_by_policy": False,
        "targets_found": 0, "targets_confirmed": 0,
        "fixed_default_route_execution": {
            "authority": "fixed_public_default_bound_before_discovery",
            "candidate_action_decision_count": 0,
            "execution_complete": True,
        },
        "confirmed_return_curve": curve,
        "confirmed_return_curve_contract": {
            "curve_interval_updates": 10, "curve_horizon_updates": 500,
            "completed_policy_updates": 500, "complete_through_curve_horizon": True,
            "hidden_coordinates_consumed": False,
        },
        "target_free_default_reference_trace": trace,
        "target_free_reference_supervision": {
            "schema": supervision.SCHEMA,
            "supervisor": _binding(Path(supervision.__file__)),
            "runner": _binding(target_geometry.RUNNER),
            "expected_seed": seed, "expected_policy_updates": 500,
            "child_returncode": 0, "result": "pass",
            "finalization_owner": "parent_observed_child_exit",
            "checks": {
                "child_returncode_zero": True, "target_free_mode": True,
                "matrix_payload_complete": True, "hidden_policy_false": True,
                "target_free_event_isolation": True, "fixed_default_complete": True,
                "trace_complete": True, "target_free_curve_complete": True,
                "child_payload_was_pending": True,
            },
        },
    })
    _write(status_path, {"live_run_state": "process_exit_ready"})
    return {
        "base_seed": seed, "public_manifest": _binding(public_path),
        "hidden_manifest_evaluator_only": _binding(hidden_path),
        "expected_gate_decision": str(gate_path), "expected_status": str(status_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-contract", required=True, type=Path)
    parser.add_argument("--runtime-admission-stage", required=True, type=Path)
    parser.add_argument("--runtime-control-contract", required=True, type=Path)
    parser.add_argument("--isaac-python", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    scene_path, admission_stage, control_path, isaac_python = (
        args.scene_contract.resolve(), args.runtime_admission_stage.resolve(),
        args.runtime_control_contract.resolve(), args.isaac_python.resolve(),
    )
    scene = city_lite.validate_contract(scene_path)
    geometry = admission._mission_geometry(scene)
    final_usd = Path(str(dict(dict(scene.get("outputs") or {}).get("final_combined_usd") or {}).get("path") or "")).resolve()
    root = Path(tempfile.mkdtemp(prefix=".t32-v5-trace-pipeline-", dir=str(output.parent)))
    try:
        paired = [730000001 + index for index in range(8)]
        references = [_fixture_reference(root=root, seed=seed, final_usd=final_usd, geometry=geometry) for seed in paired]
        seed_path = root / "seed_allocation.json"
        _write(seed_path, {
            "schema": reference_inputs.SEED_SCHEMA,
            "allocation_version": "city_lite_c3_v5_target_free_reference_split_v1",
            "paired_cohort_id": "city_lite_v5_target_free_reference_cpu_fixture",
            "paired_gate_seeds": paired, "train_seeds": [], "development_seeds": [], "sealed_final_test_seeds": [],
            "consumed_or_historical_seeds": [], "split_hash_sha256": _canonical({"paired": paired}),
        })
        reference_bundle = root / "target_free_reference_bundle.json"
        _write(reference_bundle, {
            "schema": reference_inputs.SCHEMA, "scene_id": city_lite.SCENE_ID,
            "scene_contract": _binding(scene_path), "runtime_admission": _binding(admission_stage),
            "runner": _binding(target_geometry.RUNNER), "isaac_python": _binding(isaac_python),
            "supervisor": _binding(Path(supervision.__file__)),
            "runtime_device": "cuda:0",
            "seed_allocation": _binding(seed_path), "paired_cohort_id": "city_lite_v5_target_free_reference_cpu_fixture",
            "references": references,
            "execution": {"policy_updates": 500, "parallelism": 4},
        })
        output_root = root / "v5_paired_inputs"
        payload = v5_inputs.build(
            output_root=output_root, reference_bundle=reference_bundle, runtime_control_contract=control_path
        )
        target_contract_path = Path(str(dict(payload["target_adapter_contract"])["path"])).resolve()
        allocation_path = Path(str(dict(payload["seed_allocation"])["path"])).resolve()
        dispatch_root = root / "dispatch" / f"seed{paired[0]}" / "g0t1"
        dispatch_payload = dispatch.build(
            output_root=dispatch_root,
            scene_contract_path=scene_path,
            admission_path=admission_stage,
            target_contract_path=target_contract_path,
            seed_allocation_path=allocation_path,
            runtime_control_path=control_path,
            seed=paired[0], scenario_cell="G0T1", isaac_python=isaac_python,
            e8g_runner=dispatch.E8G_DEFAULT,
            descriptor_ranker=paired_inputs._checkpoint_contract()["descriptor_cell_ranker"],
            device="cuda:0",
        )
        target_contract = json.loads(target_contract_path.read_text(encoding="utf-8"))
        failed_default_gate = json.loads(
            Path(str(references[0]["expected_gate_decision"])).read_text(encoding="utf-8")
        )
        failed_default_gate["fixed_default_route_execution"]["execution_complete"] = False
        failed_default_gate_path = Path(str(references[0]["expected_gate_decision"]))
        _write(failed_default_gate_path, failed_default_gate)
        try:
            v5_inputs._reference_result(references[0], seed=int(references[0]["base_seed"]))
            incomplete_default_rejected = False
        except v5_inputs.V5InputError:
            incomplete_default_rejected = True
        desired_quota = target_geometry._quota("G0")
        synthetic_capacities = [[12 for _ in range(4)] for _ in range(4)]
        synthetic_capacities[0][2] = 0
        recovered_quota, recovered_ledger = target_geometry._feasibility_aware_quota(
            profile="G0", desired=desired_quota, capacities=synthetic_capacities
        )
        recovered_quota_repeat, recovered_ledger_repeat = target_geometry._feasibility_aware_quota(
            profile="G0", desired=desired_quota, capacities=synthetic_capacities
        )
        target_audits = [
            json.loads(Path(str(dict(row["target_geometry_audit"])["path"])).read_text(encoding="utf-8"))
            for row in target_contract.get("pairs") or []
        ]
        public_manifests = [
            json.loads(Path(str(dict(row["public_manifest"])["path"])).read_text(encoding="utf-8"))
            for row in target_contract.get("pairs") or []
        ]
        checks = {
            "v5_pairs_all_bind_actual_u500_reference": len(target_contract.get("pairs") or []) == 16
            and all("actual_default_reference_result" in row for row in target_contract.get("pairs") or []),
            "v6_targets_are_3d_random_stratified": all(
                dict(json.loads(Path(str(dict(row["target_geometry_audit"])["path"])).read_text(encoding="utf-8")).get("profile") or {}).get("target_geometry_contract", "").endswith("v6")
                for row in target_contract.get("pairs") or []
            ),
            "normal_dispatch_accepts_only_v5_trace_bound_target_contract": dispatch_payload.get("schema") == dispatch.SCHEMA,
            "every_reference_has_u10_to_u500_zero_curve": all(
                set(json.loads(Path(str(row["expected_gate_decision"])).read_text(encoding="utf-8")).get("confirmed_return_curve") or {})
                == {f"U{index}" for index in range(10, 501, 10)}
                for row in references
            ),
            "incomplete_fixed_default_reference_fails_closed": incomplete_default_rejected,
            "infeasible_bin_is_deterministically_redistributed": (
                recovered_quota[0][2] == 0
                and sum(sum(row) for row in recovered_quota) == 32
                and recovered_quota == recovered_quota_repeat
                and recovered_ledger == recovered_ledger_repeat
                and bool(recovered_ledger["redistribution"])
            ),
            "redistribution_preserves_sector_and_height_diversity": (
                all(sum(row) > 0 for row in recovered_quota)
                and all(sum(recovered_quota[sector][band] for sector in range(4)) > 0 for band in range(4))
            ),
            "generated_audits_have_complete_public_feasibility_ledger": all(
                dict(audit.get("public_feasibility_quota_allocator") or {}).get("allocator")
                == "public_feasibility_aware_quota_allocator_v1"
                and len(list(audit.get("public_feasibility_pool_by_sector_by_height_band") or [])) == 4
                and audit.get("feasibility_aware_quota_passed") is True
                for audit in target_audits
            ),
            "actual_default_exclusion_survives_quota_redistribution": all(
                int(audit.get("actual_default_trace_direct_detection_count", -1)) == 0
                and audit.get("actual_default_trace_direct_detection_exclusion_passed") is True
                for audit in target_audits
            ),
            "public_manifests_remain_target_coordinate_free": all(
                manifest.get("target_coordinates_available_to_policy") is False
                and "xyz_m" not in json.dumps(manifest, sort_keys=True)
                for manifest in public_manifests
            ),
        }
        result = "pass" if all(checks.values()) else "fail"
        summary: dict[str, Any] = {
            "schema": "md_qd_swarm_t32_c3_v5_target_trace_pipeline_smoke_v1",
            "checks": checks, "result": result, "isaac_started": False,
            "claim_boundary": "CPU-only synthetic reference-to-dispatch pipeline smoke; no physical target-free run or C3 label occurred.",
        }
    finally:
        shutil.rmtree(root, ignore_errors=True)
    _write(output, summary)
    print(json.dumps({"result": summary["result"], "checks": len(summary["checks"])}, sort_keys=True))
    return 0 if summary["result"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
