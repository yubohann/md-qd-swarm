"""CPU-only V5 target-free-default-reference contract smoke.

This catches the failure class where a multi-hour C3 cohort is launched with
targets that a real default trajectory can already see.  It uses a synthetic
but fully hash-bound, target-free U500 pose trace; no AppLauncher, Kit, Isaac,
hidden target coordinate, candidate outcome, or evaluator result is loaded.
"""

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

import build_t32_city_lite_runtime_admission as admission
import derive_t32_rivermark_city_lite as city_lite
import supervise_t32_target_free_reference as supervision
import t32_city_lite_legal_free_space_targets as targets


def _canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size_bytes": path.stat().st_size,
    }


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable smoke result: {path}")
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _expect_rejected(
    *,
    path: Path,
    seed: int,
    final_usd: Path,
    geometry: dict[str, Any],
) -> bool:
    try:
        targets.generate(
            seed=seed,
            final_usd=final_usd,
            geometry=geometry,
            profile="G0",
            actual_default_reference_result=path,
            reference_base_seed=seed,
        )
    except targets.TargetGeometryError:
        return True
    return False


def _target_free_reference_fixture(
    *,
    directory: Path,
    seed: int,
    final_usd: Path,
    geometry: dict[str, Any],
) -> tuple[Path, dict[str, Any]]:
    """Materialise one deterministic U500 reference with no target payload."""

    public_path = directory / "public_manifest.json"
    hidden_path = directory / "evaluator_hidden_manifest.json"
    public = {
        "schema": admission.PUBLIC_SCHEMA,
        "layout_id": city_lite.SCENE_ID,
        "geometry_owner": "TARGET_FREE_DEFAULT_REFERENCE",
        "base_seed": int(seed),
        "layout_hash": hashlib.sha256(final_usd.read_bytes()).hexdigest(),
        "usd_path": str(final_usd),
        "agent_count": 8,
        "drone_starts": geometry["drone_starts"],
        "formal_scoring_volume_m": geometry["formal_scoring_volume_m"],
        "flight_envelope_m": geometry["flight_envelope_m"],
        "flight_command_envelope_m": geometry["flight_command_envelope_m"],
        "target_count": 0,
        "target_ids": [],
        "target_free_default_reference": True,
        "policy_may_load_this_file": True,
        "target_coordinates_available_to_policy": False,
        "hidden_outcome_available_to_policy": False,
    }
    hidden = {
        "schema": admission.HIDDEN_SCHEMA,
        "audit_only": True,
        "base_seed": int(seed),
        "layout_id": city_lite.SCENE_ID,
        "layout_hash": public["layout_hash"],
        "policy_loadable": False,
        "target_free_default_reference": True,
        "targets": [],
    }
    _write(public_path, public)
    _write(hidden_path, hidden)
    routes = []
    for agent_id, start in enumerate(geometry["drone_starts"]):
        # A fixed root is sufficient to exercise reference validation.  The
        # real runner's source-bound trace is stricter and contains its actual
        # U0..U500 roots; this fixture deliberately has no target outcome.
        root = [round(float(value), 6) for value in start[:3]]
        routes.append(
            {
                "agent_id": agent_id,
                "policy_update_indices": list(range(500)),
                "root_xyz_m": [list(root) for _ in range(500)],
            }
        )
    route_payload = {"policy_update_count": 500, "agent_count": 8, "root_pose_routes": routes}
    trace = {
        "schema": targets.ACTUAL_TRACE_SCHEMA,
        "mode": "target_free_actual_robot_root_pose_trace",
        "target_free_reference": True,
        "layout_id": city_lite.SCENE_ID,
        "geometry_owner": "TARGET_FREE_DEFAULT_REFERENCE",
        "base_seed": int(seed),
        "runner": _binding(targets.RUNNER),
        "public_manifest": _binding(public_path),
        "hidden_manifest": _binding(hidden_path),
        "policy_update_count": 500,
        "agent_count": 8,
        "hidden_target_count": 0,
        "discovery_event_count": 0,
        "target_state_event_count": 0,
        "target_coordinates_emitted": False,
        "trace_complete": True,
        "root_pose_routes": routes,
        "root_pose_route_sha256": _canonical(route_payload),
    }
    result_path = directory / "gate_decision.json"
    curve = {f"U{index}": 0.0 for index in range(10, 501, 10)}
    _write(result_path, {
        "gate_status": "matrix_row_complete",
        "matrix_row_execution_ok": True,
        "live_run_state": "process_exit_ready",
        "city_lite_execution_mode": "target_free_default_reference",
        "target_free_default_reference_mode": True,
        "policy_update_count": 500,
        "hidden_manifest_loaded_by_policy": False,
        "targets_found": 0,
        "targets_confirmed": 0,
        "fixed_default_route_execution": {
            "execution_complete": True,
            "candidate_action_decision_count": 0,
            "authority": "fixed_public_default_bound_before_discovery",
        },
        "confirmed_return_curve": curve,
        "confirmed_return_curve_contract": {
            "curve_interval_updates": 10,
            "curve_horizon_updates": 500,
            "completed_policy_updates": 500,
            "complete_through_curve_horizon": True,
            "hidden_coordinates_consumed": False,
        },
        "target_free_default_reference_trace": trace,
        "target_free_reference_supervision": {
            "schema": supervision.SCHEMA,
            "supervisor": _binding(Path(supervision.__file__)),
            "runner": _binding(targets.RUNNER),
            "expected_seed": int(seed),
            "expected_policy_updates": 500,
            "child_returncode": 0,
            "result": "pass",
            "finalization_owner": "parent_observed_child_exit",
            "checks": {
                "child_returncode_zero": True,
                "target_free_mode": True,
                "matrix_payload_complete": True,
                "hidden_policy_false": True,
                "target_free_event_isolation": True,
                "fixed_default_complete": True,
                "trace_complete": True,
                "target_free_curve_complete": True,
                "child_payload_was_pending": True,
            },
        },
    })
    _write(directory / "live_run_status.json", {"live_run_state": "process_exit_ready"})
    return result_path, trace


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-contract", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=619203847)
    args = parser.parse_args()

    scene = city_lite.validate_contract(args.scene_contract.resolve())
    geometry = admission._mission_geometry(scene)
    final_usd = Path(
        str(dict(dict(scene.get("outputs") or {}).get("final_combined_usd") or {}).get("path") or "")
    ).resolve()
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fixture_dir = Path(tempfile.mkdtemp(prefix=".t32-target-free-reference-", dir=str(output_path.parent)))
    try:
        reference_path, trace = _target_free_reference_fixture(
            directory=fixture_dir,
            seed=int(args.seed),
            final_usd=final_usd,
            geometry=geometry,
        )
        rows, audit = targets.generate(
            seed=int(args.seed),
            final_usd=final_usd,
            geometry=geometry,
            profile="G0",
            actual_default_reference_result=reference_path,
            reference_base_seed=int(args.seed),
        )
        bad_events = json.loads(reference_path.read_text(encoding="utf-8"))
        bad_events["target_free_default_reference_trace"]["discovery_event_count"] = 1
        event_path = fixture_dir / "gate_bad_target_event.json"
        _write(event_path, bad_events)
        bad_length = json.loads(reference_path.read_text(encoding="utf-8"))
        bad_length["target_free_default_reference_trace"]["root_pose_routes"][0]["root_xyz_m"].pop()
        length_path = fixture_dir / "gate_bad_length.json"
        _write(length_path, bad_length)
        first_pose = tuple(float(value) for value in trace["root_pose_routes"][0]["root_xyz_m"][0])
        boxes, _ = targets._obstacle_boxes(final_usd=final_usd, geometry=geometry)
        safety = targets._parser_defaults()
        runner_source = targets.RUNNER.read_text(encoding="utf-8-sig")
        fixed_default_gate_start = runner_source.index('"city_lite_fixed_default_route_execution"')
        fixed_default_gate_source = runner_source[
            fixed_default_gate_start:
            runner_source.index('"city_lite_flight_envelope_respected"', fixed_default_gate_start)
        ]
        checks = {
            "v5_target_count_32": len(rows) == 32,
            "v5_actual_trace_exclusion_passes": audit.get("actual_default_trace_direct_detection_exclusion_passed") is True
            and audit.get("actual_default_trace_direct_detection_count") == 0,
            "v5_reference_is_hash_bound": targets.audit_is_current(
                audit,
                final_usd=final_usd,
                profile="G0",
                actual_default_reference_result=reference_path,
            ),
            "v5_keeps_3d_stratified_random_targets": audit.get("stratified_quota_passed") is True
            and len({tuple(row["xyz_m"]) for row in rows}) == 32,
            "target_on_actual_reference_pose_is_visible": targets._actual_trace_direct_detection_count(
                first_pose,
                route=trace["root_pose_routes"][0]["root_xyz_m"],
                boxes=boxes,
                detection_range_m=float(safety["detection_range_m"]),
                vertical_fov_min_deg=float(safety["vertical_fov_min_deg"]),
                vertical_fov_max_deg=float(safety["vertical_fov_max_deg"]),
                line_of_sight_clearance_m=float(safety["route_clearance_m"]),
            ) > 0,
            "target_event_reference_fails_closed": _expect_rejected(
                path=event_path, seed=int(args.seed), final_usd=final_usd, geometry=geometry
            ),
            "incomplete_u500_reference_fails_closed": _expect_rejected(
                path=length_path, seed=int(args.seed), final_usd=final_usd, geometry=geometry
            ),
            "reference_contains_no_hidden_target_payload": "targets" not in trace
            and trace.get("hidden_target_count") == 0
            and trace.get("target_coordinates_emitted") is False,
            "target_free_reference_uses_fixed_default_gate": (
                '"target_free_default_reference"' in fixed_default_gate_source
                and 'else int(len(candidate_action_decision_reports)) > 0' in fixed_default_gate_source
            ),
        }
        payload: dict[str, Any] = {
            "schema": "md_qd_swarm_t32_c3_target_free_reference_contract_smoke_v1",
            "scene_id": scene.get("scene_id"),
            "checks": checks,
            "result": "pass" if all(checks.values()) else "fail",
            "isaac_started": False,
            "claim_boundary": "CPU-only synthetic target-free reference contract test; it proves neither physical execution nor C3 return.",
        }
    finally:
        shutil.rmtree(fixture_dir, ignore_errors=True)
    _write(output_path, payload)
    print(json.dumps({"result": payload["result"], "checks": len(payload["checks"])}, sort_keys=True))
    return 0 if payload["result"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
