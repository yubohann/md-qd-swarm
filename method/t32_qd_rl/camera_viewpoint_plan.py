"""Frozen, public-only fleet viewpoint plans for camera-semantic C3 tasks.

This module sits between public map construction and the evaluator target
sampler.  A plan has two *named* fleet routes: ``fixed_default`` and
``off_default_survey``.  It contains no target geometry, rendered pixels,
semantic outcome, or return.  Both roles are sequences of the same v3
``ViewPose`` route contracts that the controller and candidate contracts use.

Keeping this object separate from the target sampler prevents the historical
failure mode where a sampler proved visibility from an arbitrary static yaw
that no executed action was required to realize.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

from .camera_viewpoint_route import (
    SCHEMA as VIEWPOINT_ROUTE_SCHEMA,
    build_view_poses,
    validate_viewpoint_route_contract,
    viewpoint_route_payload,
)


SCHEMA = "md_qd_swarm_t32_camera_semantic_fleet_viewpoint_plan_v1"
ROLE_FIXED_DEFAULT = "fixed_default"
ROLE_OFF_DEFAULT_SURVEY = "off_default_survey"
REQUIRED_ROLES = (ROLE_FIXED_DEFAULT, ROLE_OFF_DEFAULT_SURVEY)


class CameraViewpointPlanError(ValueError):
    """Raised when a fleet plan is not a public, executable v3 contract."""


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True)


def _sha(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _binding_payload(value: Mapping[str, Any], *, name: str) -> dict[str, Any]:
    path = str(value.get("path") or "")
    sha256 = str(value.get("sha256") or "")
    if not path or len(sha256) != 64:
        raise CameraViewpointPlanError(f"{name} must contain a path and SHA-256")
    return {"path": path, "sha256": sha256, "size_bytes": int(value.get("size_bytes", 0) or 0)}


def _forbidden_public_input(value: Any) -> bool:
    """Reject only keys that could introduce evaluator outcomes into a plan."""

    if isinstance(value, Mapping):
        for key, nested in value.items():
            lowered = str(key).lower()
            if lowered == "target_coordinates_or_outcomes_consumed" and nested is False:
                continue
            forbidden_key = any(
                token in lowered
                for token in (
                    "hidden_target",
                    "target_coordinate",
                    "target_xyz",
                    "evaluator_outcome",
                    "confirmed_result",
                    "realized_return",
                    "teacher_outcome",
                )
            )
            if forbidden_key and nested not in (False, None, []):
                return True
            if _forbidden_public_input(nested):
                return True
    elif isinstance(value, (list, tuple)):
        return any(_forbidden_public_input(item) for item in value)
    return False


def _route_rows(
    *,
    role: str,
    route_cells_by_agent: Sequence[Sequence[int]],
    public_cell_xyz: Sequence[Sequence[float]],
    agent_start_xyz: Sequence[Sequence[float]],
    dwell_camera_frames: int,
    camera_mount_offset_body_m: Sequence[float],
    camera_optical_yaw_offset_deg: float,
) -> list[dict[str, Any]]:
    if len(route_cells_by_agent) != 8 or len(agent_start_xyz) != 8:
        raise CameraViewpointPlanError("a fleet viewpoint role requires exactly eight agent routes")
    rows: list[dict[str, Any]] = []
    for agent_id, route_cells in enumerate(route_cells_by_agent):
        cells = [int(value) for value in route_cells]
        if not cells:
            raise CameraViewpointPlanError(f"{role} agent {agent_id} has an empty ViewPose route")
        poses = build_view_poses(
            route_cells=cells,
            public_cell_xyz=public_cell_xyz,
            start_xyz=agent_start_xyz[agent_id],
            dwell_camera_frames=int(dwell_camera_frames),
            camera_mount_offset_body_m=camera_mount_offset_body_m,
            camera_optical_yaw_offset_deg=float(camera_optical_yaw_offset_deg),
        )
        contract = {
            "camera_viewpoint_route_schema": VIEWPOINT_ROUTE_SCHEMA,
            "proposal_route_cells": cells,
            **viewpoint_route_payload(poses),
        }
        checked = validate_viewpoint_route_contract(contract, expected_route_cells=cells, required=True)
        if not bool(checked.get("valid", False)):
            raise CameraViewpointPlanError(f"generated {role} ViewPose route is invalid: {checked.get('reason')}")
        rows.append(
            {
                "agent_id": int(agent_id),
                "role": str(role),
                "public_route_contract": contract,
            }
        )
    return rows


def _role_hash(rows: Sequence[Mapping[str, Any]]) -> str:
    canonical = [
        {
            "agent_id": int(row["agent_id"]),
            "proposal_viewpoint_route_hash": str(
                dict(row["public_route_contract"])["proposal_viewpoint_route_hash"]
            ),
            "proposal_yaw_schedule_hash": str(
                dict(row["public_route_contract"])["proposal_yaw_schedule_hash"]
            ),
            "viewpoint_coverage_id": str(dict(row["public_route_contract"])["viewpoint_coverage_id"]),
        }
        for row in rows
    ]
    return _sha(canonical)


def build_fleet_viewpoint_plan(
    *,
    public_cell_xyz: Sequence[Sequence[float]],
    agent_start_xyz: Sequence[Sequence[float]],
    fixed_default_route_cells_by_agent: Sequence[Sequence[int]],
    off_default_survey_route_cells_by_agent: Sequence[Sequence[int]],
    dwell_camera_frames: int,
    scene_contract: Mapping[str, Any],
    runner: Mapping[str, Any],
    coverage_contract: Mapping[str, Any],
    generation: Mapping[str, Any],
    camera_mount_offset_body_m: Sequence[float] = (0.12, 0.0, 0.04),
    camera_optical_yaw_offset_deg: float = 0.0,
) -> dict[str, Any]:
    """Create a hash-bound public fleet plan from predeclared public routes."""

    if len(public_cell_xyz) < 8:
        raise CameraViewpointPlanError("public map has too few cells for a fleet plan")
    if int(dwell_camera_frames) < 1:
        raise CameraViewpointPlanError("dwell_camera_frames must be positive")
    if _forbidden_public_input(
        {
            "public_cell_xyz": list(public_cell_xyz),
            "fixed_default_route_cells_by_agent": list(fixed_default_route_cells_by_agent),
            "off_default_survey_route_cells_by_agent": list(off_default_survey_route_cells_by_agent),
            "generation": dict(generation),
        }
    ):
        raise CameraViewpointPlanError("fleet viewpoint plan input contains a forbidden evaluator token")
    fixed = _route_rows(
        role=ROLE_FIXED_DEFAULT,
        route_cells_by_agent=fixed_default_route_cells_by_agent,
        public_cell_xyz=public_cell_xyz,
        agent_start_xyz=agent_start_xyz,
        dwell_camera_frames=int(dwell_camera_frames),
        camera_mount_offset_body_m=camera_mount_offset_body_m,
        camera_optical_yaw_offset_deg=float(camera_optical_yaw_offset_deg),
    )
    survey = _route_rows(
        role=ROLE_OFF_DEFAULT_SURVEY,
        route_cells_by_agent=off_default_survey_route_cells_by_agent,
        public_cell_xyz=public_cell_xyz,
        agent_start_xyz=agent_start_xyz,
        dwell_camera_frames=int(dwell_camera_frames),
        camera_mount_offset_body_m=camera_mount_offset_body_m,
        camera_optical_yaw_offset_deg=float(camera_optical_yaw_offset_deg),
    )
    roles = {ROLE_FIXED_DEFAULT: fixed, ROLE_OFF_DEFAULT_SURVEY: survey}
    public_cells = [[round(float(value), 6) for value in row[:3]] for row in public_cell_xyz]
    starts = [[round(float(value), 6) for value in row[:3]] for row in agent_start_xyz]
    if len(starts) != 8:
        raise CameraViewpointPlanError("fleet viewpoint plan needs eight public agent starts")
    payload = {
        "schema": SCHEMA,
        "agent_count": 8,
        "public_cell_xyz": public_cells,
        "public_cell_xyz_sha256": _sha(public_cells),
        "agent_start_xyz": starts,
        "agent_start_xyz_sha256": _sha(starts),
        "dwell_camera_frames": int(dwell_camera_frames),
        "scene_contract": _binding_payload(scene_contract, name="scene_contract"),
        "runner": _binding_payload(runner, name="runner"),
        "camera_viewpoint_coverage_contract": dict(coverage_contract),
        "route_generation": dict(generation),
        "route_roles": roles,
        "role_hashes": {role: _role_hash(rows) for role, rows in roles.items()},
        "target_coordinates_or_outcomes_consumed": False,
    }
    payload["fleet_viewpoint_plan_sha256"] = _sha(payload)
    return payload


def validate_fleet_viewpoint_plan(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Fail closed and return normalized role rows for a v3 fleet plan."""

    if str(raw.get("schema") or "") != SCHEMA:
        raise CameraViewpointPlanError("wrong fleet viewpoint plan schema")
    if int(raw.get("agent_count", -1)) != 8:
        raise CameraViewpointPlanError("fleet viewpoint plan must have eight agents")
    if raw.get("target_coordinates_or_outcomes_consumed") is not False or _forbidden_public_input(raw):
        raise CameraViewpointPlanError("fleet viewpoint plan is not public-only")
    public_xyz = list(raw.get("public_cell_xyz") or [])
    if len(public_xyz) < 8:
        raise CameraViewpointPlanError("fleet viewpoint plan public map is empty")
    normalized_xyz: list[list[float]] = []
    for row in public_xyz:
        if not isinstance(row, list) or len(row) != 3:
            raise CameraViewpointPlanError("fleet viewpoint plan contains a malformed public cell")
        normalized_xyz.append([round(float(value), 6) for value in row])
    if str(raw.get("public_cell_xyz_sha256") or "") != _sha(normalized_xyz):
        raise CameraViewpointPlanError("fleet viewpoint plan public-cell hash mismatch")
    start_raw = list(raw.get("agent_start_xyz") or [])
    if len(start_raw) != 8:
        raise CameraViewpointPlanError("fleet viewpoint plan has no eight-agent start binding")
    normalized_starts: list[list[float]] = []
    for row in start_raw:
        if not isinstance(row, list) or len(row) != 3:
            raise CameraViewpointPlanError("fleet viewpoint plan contains a malformed agent start")
        normalized_starts.append([round(float(value), 6) for value in row])
    if str(raw.get("agent_start_xyz_sha256") or "") != _sha(normalized_starts):
        raise CameraViewpointPlanError("fleet viewpoint plan agent-start hash mismatch")
    roles_raw = raw.get("route_roles")
    if not isinstance(roles_raw, Mapping):
        raise CameraViewpointPlanError("fleet viewpoint plan has no route roles")
    roles: dict[str, list[dict[str, Any]]] = {}
    role_hashes = dict(raw.get("role_hashes") or {})
    for role in REQUIRED_ROLES:
        rows_raw = list(roles_raw.get(role) or [])
        if len(rows_raw) != 8:
            raise CameraViewpointPlanError(f"fleet viewpoint plan role {role} does not have eight routes")
        rows: list[dict[str, Any]] = []
        agents: set[int] = set()
        for row_raw in rows_raw:
            if not isinstance(row_raw, Mapping):
                raise CameraViewpointPlanError(f"fleet viewpoint plan role {role} has malformed row")
            agent_id = int(row_raw.get("agent_id", -1))
            contract = dict(row_raw.get("public_route_contract") or {})
            if agent_id in agents or not 0 <= agent_id < 8 or str(row_raw.get("role") or "") != role:
                raise CameraViewpointPlanError(f"fleet viewpoint plan role {role} has invalid agent identity")
            agents.add(agent_id)
            if str(contract.get("camera_viewpoint_route_schema") or "") != VIEWPOINT_ROUTE_SCHEMA:
                raise CameraViewpointPlanError(f"fleet viewpoint plan role {role} lacks v3 route schema")
            checked = validate_viewpoint_route_contract(contract, required=True)
            if not bool(checked.get("valid", False)):
                raise CameraViewpointPlanError(
                    f"fleet viewpoint plan role {role} route {agent_id} invalid: {checked.get('reason')}"
                )
            rows.append({"agent_id": agent_id, "role": role, "public_route_contract": contract})
        rows.sort(key=lambda row: int(row["agent_id"]))
        if agents != set(range(8)) or str(role_hashes.get(role) or "") != _role_hash(rows):
            raise CameraViewpointPlanError(f"fleet viewpoint plan role {role} hash mismatch")
        roles[role] = rows
    unsigned = dict(raw)
    supplied_hash = str(unsigned.pop("fleet_viewpoint_plan_sha256", "") or "")
    if supplied_hash != _sha(unsigned):
        raise CameraViewpointPlanError("fleet viewpoint plan hash mismatch")
    return {
        "public_cell_xyz": normalized_xyz,
        "agent_start_xyz": normalized_starts,
        "roles": roles,
        "role_hashes": {role: str(role_hashes[role]) for role in REQUIRED_ROLES},
        "fleet_viewpoint_plan_sha256": supplied_hash,
        "camera_viewpoint_coverage_contract": dict(raw.get("camera_viewpoint_coverage_contract") or {}),
    }
