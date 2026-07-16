#!/usr/bin/env python3
"""Fail-closed stage audit for one fresh City-Lite v4 C3 discovery result."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import run_t32_c3_candidate_discovery as discovery


SCHEMA = "md_qd_swarm_t32_c3_target_v4_discovery_stage_result_v1"
CURVE_KEYS = {f"U{update}" for update in range(10, 501, 10)}


class DiscoveryStageError(ValueError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DiscoveryStageError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DiscoveryStageError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise DiscoveryStageError(f"missing required artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _verify_result_binding(binding: object) -> Path:
    row = dict(binding or {})
    path = Path(str(row.get("path") or "")).resolve()
    if not path.is_file() or str(row.get("sha256") or "") != _sha(path):
        raise DiscoveryStageError(f"stale result binding: {path}")
    return path


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def audit(*, discovery_result_path: Path) -> dict[str, Any]:
    result_path = discovery_result_path.resolve()
    result = _read(result_path)
    try:
        discovery.validate_discovery_result(result)
    except discovery.DiscoveryError as exc:
        raise DiscoveryStageError(f"current discovery validator rejected result: {exc}") from exc
    gate_path = _verify_result_binding(result.get("source_gate"))
    plan_path = _verify_result_binding(result.get("source_plan"))
    gate = _read(gate_path)
    plan = _read(plan_path)
    checks: dict[str, bool] = {}
    checks["durable_runtime_result_valid"] = (
        int(result.get("execution_returncode", -1)) == 0
        and result.get("hidden_leakage") is False
        and gate.get("gate_status") == "matrix_row_complete"
        and gate.get("matrix_row_execution_ok") is True
        and int(gate.get("policy_update_count", -1)) == 500
        and int(gate.get("planned_policy_update_count", -1)) == 500
        and int(gate.get("out_of_bounds_count", -1)) == 0
        and int(gate.get("trajectory_segment_collision_count", -1)) == 0
    )
    checks["policy_hidden_target_isolation"] = (
        gate.get("hidden_manifest_loaded_by_policy") is False
        and gate.get("policy_receives_hidden_target_coordinates") is False
        and gate.get("policy_receives_pre_detection_hidden_target_coordinates") is False
        and dict(gate.get("actual_target_sensor_tube_audit") or {}).get("target_coordinates_emitted") is False
    )
    selected = [dict(row) for row in result.get("selected_actions") or []]
    expected_roles = ["heuristic_default", "diffusion_opportunity", "descriptor_opportunity", "f9_hard_negative"]
    checks["complete_four_role_slate"] = (
        len(selected) == 4
        and [str(row.get("role") or "") for row in selected] == expected_roles
        and [int(row.get("action_index", -1)) for row in selected] == [0, 1, 2, 3]
    )
    selection = dict(result.get("opportunity_selection_audit") or {})
    selection_checks = dict(selection.get("checks") or {})
    checks["source_family_and_public_route_contract"] = (
        bool(selection_checks)
        and all(value is True for value in selection_checks.values())
        and selection.get("opportunity_family_roles") == ["diffusion_opportunity", "descriptor_opportunity"]
        and len(set(selection.get("opportunity_public_cell_indices") or [])) == 2
    )
    regret_rows = [dict(row) for row in selection.get("public_route_regret_rows") or []]
    diffusion_rows = [row for row in regret_rows if row.get("diffusion_family") is True]
    checks["diffusion_route_chain_is_bound_not_endpoint_only"] = (
        len(diffusion_rows) == 1
        and diffusion_rows[0].get("route_executable") is True
        and diffusion_rows[0].get("endpoint_only_route_semantics") is False
        and diffusion_rows[0].get("route_contract_owner_source") == "diffusion_route_proposal"
        and bool(diffusion_rows[0].get("proposal_route_hash"))
        and len(diffusion_rows[0].get("proposal_route_cells") or []) >= 2
        and diffusion_rows[0].get("evaluator_hidden_state_used") is False
    )
    curve = dict(gate.get("confirmed_return_curve") or {})
    checks["u10_to_u500_curve_complete"] = (
        set(curve) == CURVE_KEYS
        and dict(gate.get("confirmed_by_budget") or {}) == curve
        and set(dict(gate.get("confirmed_auc_by_horizon") or {})) == {"U220", "U500"}
    )
    checks["execution_plan_consumed_exact_authorization"] = (
        plan.get("command_only") is False
        and dict(plan.get("action_authorization") or {}).get("sha256")
        == _sha(result_path.parent / "c3_one_action_authorization.json")
        and (result_path.parent / "c3_one_action_authorization_consumed.json").is_file()
    )
    checks["all_checks"] = all(checks.values())
    if not checks["all_checks"]:
        failed = [name for name, passed in checks.items() if not passed]
        raise DiscoveryStageError(f"v4 discovery stage audit failed: {failed}")
    return {
        "schema": SCHEMA,
        "result": "pass_runtime_discovery",
        "gate": {
            "status": "pass_target_v4_g0t1_discovery",
            "next_stage": "build_and_authorize_same_seed_heuristic_default_only",
            "live_permission_released": False,
        },
        "checks": checks,
        "bindings": {
            "discovery_result": _binding(result_path),
            "gate_decision": _binding(gate_path),
            "execution_plan": _binding(plan_path),
            "authorization": _binding(result_path.parent / "c3_one_action_authorization.json"),
            "authorization_consumption": _binding(result_path.parent / "c3_one_action_authorization_consumed.json"),
            "source_files": {
                Path(__file__).name: _sha(Path(__file__)),
                "run_t32_c3_candidate_discovery.py": _sha(SCRIPTS / "run_t32_c3_candidate_discovery.py"),
                "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py": _sha(SCRIPTS / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"),
            },
            "seed": int(result.get("base_seed", -1)),
            "scenario_cell_id": str(result.get("scenario_cell_id") or ""),
            "candidate_set_hash": str(dict(result.get("decision") or {}).get("candidate_set_hash") or ""),
            "diffusion_route_hash": str(diffusion_rows[0].get("proposal_route_hash") or ""),
        },
        "observables": {
            "confirmed_curve": curve,
            "auc_confirmed_u220": dict(gate.get("confirmed_auc_by_horizon") or {}).get("U220"),
            "confirmed_u500": curve.get("U500"),
            "targets_found": gate.get("targets_found"),
            "targets_confirmed": gate.get("targets_confirmed"),
        },
        "resource_usage": {"isaac_processes": 1, "workers": 1, "retry": 0},
        "permissions": {
            "g0_live": False, "g1_live": False, "collection": False, "c3_training": False,
            "c4": False, "c5": False, "validation": False, "sealed_final": False,
        },
        "claim_boundary": "One fresh City-Lite G0T1 candidate discovery is valid and route-semantic-bound. It is not a default/opportunity comparison, family headroom, label set, collection, training, C4/C5, validation, sealed-final, or full-City result.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discovery-result", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite immutable stage result: {args.output}")
    try:
        payload = audit(discovery_result_path=args.discovery_result)
    except DiscoveryStageError as exc:
        raise SystemExit(str(exc)) from exc
    payload["created_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(args.output, payload)
    print(json.dumps({"schema": payload["schema"], "result": payload["result"], "gate": payload["gate"]["status"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
