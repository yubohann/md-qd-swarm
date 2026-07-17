"""CPU-only smoke for route-feasible CandidateSet source quotas."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from build_t32_candidate_action_dataset import (  # noqa: E402
    HARD_NEGATIVE_SOURCES,
    RL_OPPORTUNITY_SOURCES,
    build_live_candidate_action_pool,
)
from method.t32_qd_rl.camera_semantic_discovery import CameraIntrinsics  # noqa: E402
from method.t32_qd_rl.camera_viewpoint_coverage import (  # noqa: E402
    PublicCameraViewpointCoverageContract,
    coverage_for_view_pose,
)


SCHEMA = "md_qd_swarm_t32_candidate_source_route_quota_smoke_v1"
DEFAULT_OUTPUT = (
    ROOT
    / "paper_notes"
    / "t32_plan19_c3_development_collection_20260712"
    / "candidate_source_route_quota_smoke_v1.json"
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _cells() -> list[SimpleNamespace]:
    result: list[SimpleNamespace] = []
    for index in range(12):
        result.append(
            SimpleNamespace(
                index=index,
                xyz=(
                    -36.0 + 12.0 * float(index % 4),
                    -18.0 + 18.0 * float(index // 4),
                    7.0 + 2.0 * float(index % 3),
                ),
            )
        )
    return result


def _pool(predicate: object, *, calibrated_camera: bool = False) -> dict[str, object]:
    cells = _cells()
    mount_offset = (0.2, -0.1, 0.05) if calibrated_camera else (0.12, 0.0, 0.04)
    optical_yaw_offset_deg = 7.0 if calibrated_camera else 0.0
    camera = PublicCameraViewpointCoverageContract(
        intrinsics=CameraIntrinsics(width=160, height=120, fx=100.0, fy=100.0, cx=80.0, cy=60.0),
        maximum_depth_m=40.0,
        calibration_sha256="c" * 64,
        source="cpu_smoke_actual_camera_calibration",
        camera_mount_offset_body_m=mount_offset,
        camera_optical_yaw_offset_deg=optical_yaw_offset_deg,
    )
    xyz = [tuple(float(value) for value in cell.xyz[:3]) for cell in cells]
    query = None
    if calibrated_camera:
        def query(pose: object) -> tuple[int, ...]:
            return coverage_for_view_pose(
                pose,
                public_cell_xyz=xyz,
                contract=camera,
                line_of_sight_clear=lambda _origin, _query: True,
            )
    return build_live_candidate_action_pool(
        layout_id="route_quota_smoke",
        descriptor_pool_index=0,
        desc=[0.4, 0.6, 0.7, 0.2, 0.3, 0.5, 0.8, 0.1],
        public_manifest={"layout_id": "route_quota_smoke"},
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
        candidate_route_feasible=predicate,
        candidate_route_details=lambda _agent, position: {
            "route_cells": [int(position)],
            "route_report": {
                "route_found": True,
                "route_mode": "cpu_smoke_direct_public_viewpoint",
                "route_length_m": 1.0,
                "route_cost_m": 1.0,
                "fallback_used": False,
                "failure_reason": "",
            },
        },
        current_route_chains=[[0]],
        max_distance_per_policy_update_m=2.0,
        public_viewpoint_visibility_query=query,
        camera_frames_per_policy_update=3,
        camera_yaw_rate_deg_per_policy_update=90.0,
        camera_mount_offset_body_m=mount_offset,
        camera_optical_yaw_offset_deg=optical_yaw_offset_deg,
    )


def run(output: Path) -> dict[str, object]:
    reachable_positions = {0, 4, 8}
    pool = _pool(lambda _agent, position: int(position) in reachable_positions)
    calibrated_pool = _pool(
        lambda _agent, position: int(position) in reachable_positions,
        calibrated_camera=True,
    )
    audit = dict(pool["candidate_source_route_feasibility_audit"])
    by_source = dict(audit["by_source"])
    by_source_agent = dict(audit["by_source_agent"])
    actions = list(pool["candidate_actions"])
    source_sets = {
        source
        for action in actions
        for source in list(action.get("candidate_sources") or [])
    }
    opportunity_sources_present = sorted(set(RL_OPPORTUNITY_SOURCES).intersection(source_sets))
    hard_negative_sources_present = sorted(set(HARD_NEGATIVE_SOURCES).intersection(source_sets))
    key = "sector_altitude_debt|agent0"
    sector_audit = dict(by_source_agent.get(key) or {})
    checks = {
        "predicate_was_bound": audit.get("route_feasibility_predicate_supplied") is True,
        "all_emitted_actions_are_route_reachable": all(
            int(action["public_cell_list_position"]) in reachable_positions for action in actions
        ),
        "source_quota_backfills_past_unreachable_ranks": bool(
            sector_audit.get("retained_position_count") == 3
            and int(sector_audit.get("route_unreachable_position_count", 0)) > 0
            and sector_audit.get("source_quota_satisfied") is True
        ),
        "opportunity_source_survives_route_filter": len(opportunity_sources_present) > 0,
        "hard_negative_source_survives_route_filter": len(hard_negative_sources_present) > 0,
        "per_source_aggregate_is_auditable": all(
            int(row.get("agent_count", 0)) == 1
            and int(row.get("retained_position_count", -1)) >= 0
            for row in by_source.values()
        ),
        "calibrated_camera_viewpoint_query_reaches_candidate_contracts": all(
            action.get("metadata", {}).get("public_route_contract", {}).get("public_visibility_utility_mode")
            == "public_camera_intrinsic_frustum_yaw_los_v1"
            for action in list(calibrated_pool.get("candidate_actions") or [])
        ),
        "calibrated_camera_extrinsics_reach_candidate_hash_contracts": all(
            action.get("metadata", {}).get("public_route_contract", {}).get(
                "camera_mount_offset_body_m"
            )
            == [0.2, -0.1, 0.05]
            and action.get("metadata", {}).get("public_route_contract", {}).get(
                "camera_optical_yaw_offset_deg"
            )
            == 7.0
            for action in list(calibrated_pool.get("candidate_actions") or [])
        ),
    }
    fail_closed_error = ""
    try:
        _pool(lambda _agent, _position: False)
    except ValueError as exc:
        fail_closed_error = str(exc)
    checks["all_unreachable_pool_fails_closed"] = "No candidate actions generated" in fail_closed_error
    passed = all(bool(value) for value in checks.values())
    payload: dict[str, object] = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass_candidate_source_route_quota_smoke" if passed else "fail_candidate_source_route_quota_smoke",
        "passed": bool(passed),
        "isaac_started": False,
        "scientific_result_generated": False,
        "checks": checks,
        "reachable_positions": sorted(reachable_positions),
        "opportunity_sources_present": opportunity_sources_present,
        "hard_negative_sources_present": hard_negative_sources_present,
        "sector_altitude_debt_audit": sector_audit,
        "route_feasibility_by_source": by_source,
        "all_unreachable_error": fail_closed_error,
        "source_hashes": {
            "candidate_builder": _sha(ROOT / "scripts" / "build_t32_candidate_action_dataset.py"),
            "smoke": _sha(Path(__file__).resolve()),
        },
        "claim_boundary": (
            "CPU-only source-quota contract smoke. It proves neither physical route reachability "
            "in Isaac nor runtime opportunity, return, RL, QD, or performance success."
        ),
    }
    _write(output.resolve(), payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run(args.output)
    print(json.dumps({"gate_status": result["gate_status"], "output": str(args.output.resolve())}, indent=2))
    return 0 if bool(result["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
