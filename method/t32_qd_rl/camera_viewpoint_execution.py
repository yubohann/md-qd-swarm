"""Fail-closed execution binding for a frozen v3 fleet ViewPose plan.

This is deliberately a small, target-free bridge.  The target sampler and
the physical runner must consume the exact same public map, calibrated camera
contract, role, route chains, and yaw hashes.  Keeping that check outside the
Isaac runner makes it inexpensive to smoke-test before allocating a GPU wave.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .camera_viewpoint_coverage import PublicCameraViewpointCoverageContract
from .camera_viewpoint_plan import (
    REQUIRED_ROLES,
    ROLE_FIXED_DEFAULT,
    validate_fleet_viewpoint_plan,
)
from .camera_viewpoint_route import validate_viewpoint_route_contract


class CameraViewpointExecutionError(ValueError):
    """Raised when a runtime cannot faithfully execute a frozen v3 plan."""


def _sha256_path(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _xyz_rows(value: Sequence[Sequence[float]], *, label: str) -> list[list[float]]:
    rows: list[list[float]] = []
    for index, raw in enumerate(value):
        if len(raw) < 3:
            raise CameraViewpointExecutionError(f"{label}[{index}] lacks XYZ")
        rows.append([round(float(item), 6) for item in raw[:3]])
    return rows


def load_fleet_viewpoint_execution_plan(
    *,
    plan_path: Path,
    role: str,
    runtime_public_cell_xyz: Sequence[Sequence[float]],
    runtime_agent_start_xyz: Sequence[Sequence[float]],
    runtime_coverage_contract: PublicCameraViewpointCoverageContract,
) -> dict[str, Any]:
    """Load one role only when all planner/executor bindings are identical.

    Runtime public-cell positions must equal the plan's ordered public map.  A
    coordinate-only remap is intentionally forbidden: it could make a route
    hash refer to different cell indices after a scheduler reorder.
    """

    plan_path = Path(plan_path).resolve()
    if not plan_path.is_file():
        raise CameraViewpointExecutionError(f"missing fleet viewpoint plan: {plan_path}")
    try:
        raw = json.loads(plan_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CameraViewpointExecutionError("fleet viewpoint plan is not valid JSON") from exc
    if not isinstance(raw, Mapping):
        raise CameraViewpointExecutionError("fleet viewpoint plan must be a JSON object")
    try:
        normalized = validate_fleet_viewpoint_plan(raw)
    except (TypeError, KeyError, ValueError) as exc:
        raise CameraViewpointExecutionError("fleet viewpoint plan validation failed") from exc
    role = str(role)
    if role not in REQUIRED_ROLES:
        raise CameraViewpointExecutionError(f"unknown fleet viewpoint role: {role}")
    plan_coverage = PublicCameraViewpointCoverageContract.from_mapping(
        dict(normalized["camera_viewpoint_coverage_contract"])
    )
    if plan_coverage.contract_hash != runtime_coverage_contract.contract_hash:
        raise CameraViewpointExecutionError("fleet plan camera coverage contract differs from runtime contract")
    plan_xyz = _xyz_rows(normalized["public_cell_xyz"], label="plan.public_cell_xyz")
    runtime_xyz = _xyz_rows(runtime_public_cell_xyz, label="runtime_public_cell_xyz")
    if plan_xyz != runtime_xyz:
        raise CameraViewpointExecutionError("fleet plan public-cell ordering or geometry differs from runtime")
    plan_starts = _xyz_rows(normalized["agent_start_xyz"], label="plan.agent_start_xyz")
    runtime_starts = _xyz_rows(runtime_agent_start_xyz, label="runtime_agent_start_xyz")
    if plan_starts != runtime_starts:
        raise CameraViewpointExecutionError("fleet plan public agent starts differ from runtime")
    rows = list(dict(normalized["roles"])[role])
    if len(rows) != 8:
        raise CameraViewpointExecutionError("fleet viewpoint role must define exactly eight agents")
    contracts: list[dict[str, Any]] = []
    for expected_agent, row in enumerate(rows):
        if int(row.get("agent_id", -1)) != expected_agent:
            raise CameraViewpointExecutionError("fleet viewpoint role agent ordering drifted")
        contract = dict(row.get("public_route_contract") or {})
        checked = validate_viewpoint_route_contract(contract, required=True)
        if not bool(checked.get("valid", False)):
            raise CameraViewpointExecutionError(
                f"fleet viewpoint role route {expected_agent} invalid: {checked.get('reason')}"
            )
        contracts.append(contract)
    return {
        "active": True,
        "role": role,
        "role_hash": str(dict(normalized["role_hashes"])[role]),
        "plan": {
            "path": str(plan_path),
            "sha256": _sha256_path(plan_path),
            "fleet_viewpoint_plan_sha256": str(normalized["fleet_viewpoint_plan_sha256"]),
        },
        "coverage_contract_hash": runtime_coverage_contract.contract_hash,
        "agent_start_xyz_sha256": hashlib.sha256(
            json.dumps(plan_starts, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "route_contracts_by_agent": contracts,
        "target_coordinates_or_outcomes_consumed": False,
        "fixed_default_role": role == ROLE_FIXED_DEFAULT,
    }
