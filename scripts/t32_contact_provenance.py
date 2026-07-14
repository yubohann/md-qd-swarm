"""Diagnostic-only per-physics-step contact provenance for T32 live runs.

The normal city ContactSensor observes every cf2x collision body and exposes
only aggregate normal force.  This module deliberately keeps that signal, but
also supports a second, single-body filtered sensor so a diagnostic run can
record force-matrix slots and IsaacLab's average contact point when available.

It is not an oracle retry, does not alter the 0.20 N safety rule, and refuses
to write beneath the frozen C2b source-artifact tree.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
FROZEN_C2B_INPUT_ROOT = ROOT / "paper_notes" / "t32_c2b_preflight_20260711"
SCHEMA = "md_qd_swarm_t32_contact_provenance_v1"
HARD_CONTACT_THRESHOLD_N = 0.20


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def assert_diagnostic_output_path(path: Path) -> Path:
    """Reject a diagnostic output that could mutate frozen C2b provenance."""

    resolved = path.resolve()
    if _is_relative_to(resolved, FROZEN_C2B_INPUT_ROOT):
        raise ValueError(
            "Contact provenance is diagnostic-only and may not write inside the frozen "
            f"C2b input tree: {FROZEN_C2B_INPUT_ROOT}"
        )
    return resolved


def _to_python(value: Any) -> Any:
    """Convert tensors or nested tensor-like values without importing torch."""

    if value is None:
        return None
    detached = value
    for attr in ("detach", "cpu"):
        method = getattr(detached, attr, None)
        if callable(method):
            detached = method()
    to_list = getattr(detached, "tolist", None)
    if callable(to_list):
        return to_list()
    if isinstance(detached, tuple):
        return [_to_python(item) for item in detached]
    if isinstance(detached, list):
        return [_to_python(item) for item in detached]
    return detached


def _shape(value: Any) -> list[int] | None:
    value = _to_python(value)
    if not isinstance(value, list):
        return [] if value is not None else None
    dimensions: list[int] = []
    current: Any = value
    while isinstance(current, list):
        dimensions.append(len(current))
        current = current[0] if current else None
    return dimensions


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _vector3(value: Any) -> list[float] | None:
    values = _to_python(value)
    if not isinstance(values, list) or len(values) < 3:
        return None
    result = [_finite_float(item) for item in values[:3]]
    return [float(item) for item in result] if all(item is not None for item in result) else None


def _norm3(value: Any) -> float | None:
    vector = _vector3(value)
    return None if vector is None else math.sqrt(sum(item * item for item in vector))


def _item_at(value: Any, *indices: int) -> Any:
    current = _to_python(value)
    try:
        for index in indices:
            current = current[index]
        return current
    except (IndexError, TypeError):
        return None


def _point_aabb_distance(point: list[float], box: dict[str, Any]) -> float | None:
    minimum = _vector3(box.get("min"))
    maximum = _vector3(box.get("max"))
    if minimum is None or maximum is None:
        return None
    delta = [max(minimum[index] - point[index], 0.0, point[index] - maximum[index]) for index in range(3)]
    return math.sqrt(sum(item * item for item in delta))


def _segment_aabb_distance(start: list[float], end: list[float], box: dict[str, Any], *, samples: int = 7) -> float | None:
    values: list[float] = []
    for index in range(max(2, int(samples))):
        alpha = float(index) / float(max(1, int(samples) - 1))
        point = [start[axis] + (end[axis] - start[axis]) * alpha for axis in range(3)]
        distance = _point_aabb_distance(point, box)
        if distance is not None:
            values.append(distance)
    return min(values) if values else None


def _compact_box(box: dict[str, Any], *, distance_m: float | None, segment_distance_m: float | None) -> dict[str, Any]:
    return {
        "path": str(box.get("path") or ""),
        "geometry_class": box.get("geometry_class"),
        "classification_reason": box.get("classification_reason"),
        "min": _vector3(box.get("min")),
        "max": _vector3(box.get("max")),
        "point_distance_m": distance_m,
        "pre_guard_segment_distance_m": segment_distance_m,
    }


def _nearest_geometry(
    *, point: list[float] | None, segment_start: list[float] | None, segment_end: list[float] | None,
    boxes: Iterable[dict[str, Any]], limit: int,
) -> list[dict[str, Any]]:
    if point is None:
        return []
    rows: list[dict[str, Any]] = []
    for box in boxes:
        distance = _point_aabb_distance(point, box)
        if distance is None:
            continue
        segment_distance = (
            _segment_aabb_distance(segment_start, segment_end, box)
            if segment_start is not None and segment_end is not None
            else None
        )
        rows.append(_compact_box(box, distance_m=distance, segment_distance_m=segment_distance))
    rows.sort(key=lambda item: float(item.get("point_distance_m") or math.inf))
    return rows[: max(0, int(limit))]


def _sensor_body_paths(sensor: Any) -> tuple[list[str], list[str]]:
    body_names: list[str] = []
    body_paths: list[str] = []
    try:
        body_names = [str(value) for value in list(getattr(sensor, "body_names"))]
    except Exception:
        pass
    try:
        view = getattr(sensor, "body_physx_view")
        body_paths = [str(value) for value in list(getattr(view, "prim_paths"))]
    except Exception:
        pass
    return body_names, body_paths


def _sensor_fields(sensor: Any) -> dict[str, Any]:
    try:
        data = sensor.data
    except Exception as exc:
        return {"sensor_read_error": repr(exc)}
    fields = {
        "net_forces_w": getattr(data, "net_forces_w", None),
        "force_matrix_w": getattr(data, "force_matrix_w", None),
        "contact_pos_w": getattr(data, "contact_pos_w", None),
        "friction_forces_w": getattr(data, "friction_forces_w", None),
        "pos_w": getattr(data, "pos_w", None),
    }
    return {
        key: _to_python(value)
        for key, value in fields.items()
    }


class ContactProvenanceCollector:
    """Collect complete inner-step diagnostic provenance without changing control."""

    def __init__(
        self,
        *,
        output_path: Path,
        study_id: str,
        case_id: str,
        dt: float,
        steps_per_update: int,
        u24_anchor_update: int,
        hard_contact_threshold_n: float,
        record_force_min_n: float = 0.0,
        max_nearest_geometry: int = 3,
    ) -> None:
        if not math.isclose(float(hard_contact_threshold_n), HARD_CONTACT_THRESHOLD_N, abs_tol=1.0e-12):
            raise ValueError(
                "T32 contact provenance must preserve the frozen 0.20 N hard-contact threshold; "
                f"received {hard_contact_threshold_n!r}"
            )
        if int(steps_per_update) < 1:
            raise ValueError("steps_per_update must be at least one")
        if float(dt) <= 0.0:
            raise ValueError("dt must be positive")
        if float(record_force_min_n) < 0.0:
            raise ValueError("record_force_min_n cannot be negative")
        self.output_path = assert_diagnostic_output_path(Path(output_path))
        self.study_id = str(study_id)
        self.case_id = str(case_id)
        self.dt = float(dt)
        self.steps_per_update = int(steps_per_update)
        self.u24_anchor_update = int(u24_anchor_update)
        self.record_force_min_n = float(record_force_min_n)
        self.max_nearest_geometry = max(0, int(max_nearest_geometry))
        self.records: list[dict[str, Any]] = []
        self.max_observed_contact_force_n = 0.0
        self.first_hard_contact: dict[str, Any] | None = None
        self.sensor_capabilities: dict[str, Any] = {}
        self._finalized = False

    def _pair_rows(
        self,
        *,
        sensor: Any,
        sensor_role: str,
        counterpart_scope: str,
        configured_filter_patterns: list[str],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        fields = _sensor_fields(sensor)
        if "sensor_read_error" in fields:
            return [], fields
        matrix = fields.get("force_matrix_w")
        net = fields.get("net_forces_w")
        points = fields.get("contact_pos_w")
        friction = fields.get("friction_forces_w")
        body_names, body_paths = _sensor_body_paths(sensor)
        shape_matrix = _shape(matrix)
        shape_net = _shape(net)
        shape_points = _shape(points)
        info = {
            "sensor_role": str(sensor_role),
            "counterpart_scope": str(counterpart_scope),
            "configured_filter_patterns": [str(value) for value in configured_filter_patterns],
            "body_names": body_names,
            "body_physx_paths": body_paths,
            "net_forces_w_shape": shape_net,
            "force_matrix_w_shape": shape_matrix,
            "contact_pos_w_shape": shape_points,
            "friction_forces_w_shape": _shape(friction),
            "per_pair_force_available": bool(matrix is not None),
            "average_contact_point_available": bool(points is not None),
            "friction_force_available": bool(friction is not None),
            "counterpart_identity_status": (
                "filter_slot_only" if matrix is not None else "unavailable_unfiltered_aggregate"
            ),
        }
        rows: list[dict[str, Any]] = []
        if isinstance(matrix, list) and len(shape_matrix or []) == 4:
            env_count, body_count, filter_count = shape_matrix[:3]
            for env_index in range(env_count):
                for body_index in range(body_count):
                    path_index = env_index * body_count + body_index
                    body_prim = body_paths[path_index] if path_index < len(body_paths) else None
                    for filter_index in range(filter_count):
                        force = _vector3(_item_at(matrix, env_index, body_index, filter_index))
                        force_norm = _norm3(force)
                        if force_norm is None or force_norm <= self.record_force_min_n:
                            continue
                        contact_point = _vector3(_item_at(points, env_index, body_index, filter_index))
                        friction_force = _vector3(_item_at(friction, env_index, body_index, filter_index))
                        rows.append(
                            {
                                "sensor_role": str(sensor_role),
                                "environment_index": int(env_index),
                                "body_index": int(body_index),
                                "body_name": body_names[body_index] if body_index < len(body_names) else None,
                                "body_prim": body_prim,
                                "counterpart_scope": str(counterpart_scope),
                                "counterpart_filter_index": int(filter_index),
                                "counterpart_prim": None,
                                "counterpart_identity_status": "filter_slot_only",
                                "configured_filter_patterns": [str(value) for value in configured_filter_patterns],
                                "normal_force_w": force,
                                "normal_force_n": float(force_norm),
                                "average_contact_point_w": contact_point,
                                "friction_force_w": friction_force,
                            }
                        )
        elif isinstance(net, list) and len(shape_net or []) == 3:
            env_count, body_count = shape_net[:2]
            for env_index in range(env_count):
                for body_index in range(body_count):
                    force = _vector3(_item_at(net, env_index, body_index))
                    force_norm = _norm3(force)
                    if force_norm is None or force_norm <= self.record_force_min_n:
                        continue
                    path_index = env_index * body_count + body_index
                    rows.append(
                        {
                            "sensor_role": str(sensor_role),
                            "environment_index": int(env_index),
                            "body_index": int(body_index),
                            "body_name": body_names[body_index] if body_index < len(body_names) else None,
                            "body_prim": body_paths[path_index] if path_index < len(body_paths) else None,
                            "counterpart_scope": "unfiltered_aggregate",
                            "counterpart_filter_index": None,
                            "counterpart_prim": None,
                            "counterpart_identity_status": "unavailable_unfiltered_aggregate",
                            "configured_filter_patterns": [],
                            "normal_force_w": force,
                            "normal_force_n": float(force_norm),
                            "average_contact_point_w": None,
                            "friction_force_w": None,
                        }
                    )
        return rows, info

    def record_inner_step(
        self,
        *,
        policy_update_index: int,
        inner_step_index: int,
        root_state_before: Any,
        root_state_pre_guard: Any,
        root_state_final: Any,
        trajectory_blocking_boxes: Iterable[dict[str, Any]],
        trajectory_guard_events: Iterable[dict[str, Any]],
        trajectory_guard_enabled: bool,
        trajectory_guard_clearance_m: float,
        sensors: Iterable[dict[str, Any]],
    ) -> None:
        """Record exactly one post-physics inner step.

        ``root_state_pre_guard`` captures the raw PhysX response.  ``root_state_final``
        captures the state actually handed to the next controller iteration after
        a possible guard restoration, so a guard cannot hide a contact precursor.
        """

        if self._finalized:
            raise RuntimeError("Cannot append to a finalized contact provenance collector")
        pre = _to_python(root_state_before)
        raw = _to_python(root_state_pre_guard)
        final = _to_python(root_state_final)
        if not isinstance(final, list):
            raise ValueError("root_state_final must be a batch of root-state rows")
        global_inner_step = int(policy_update_index) * self.steps_per_update + int(inner_step_index) + 1
        sim_time_s = float(global_inner_step * self.dt)
        u24_time_s = float(self.u24_anchor_update * self.steps_per_update * self.dt)
        events = [dict(event) for event in trajectory_guard_events]
        sensor_rows: list[dict[str, Any]] = []
        for sensor_spec in sensors:
            sensor = sensor_spec.get("sensor")
            if sensor is None:
                continue
            role = str(sensor_spec.get("sensor_role") or "unnamed_sensor")
            pair_rows, capability = self._pair_rows(
                sensor=sensor,
                sensor_role=role,
                counterpart_scope=str(sensor_spec.get("counterpart_scope") or "unknown"),
                configured_filter_patterns=[str(value) for value in list(sensor_spec.get("configured_filter_patterns") or [])],
            )
            self.sensor_capabilities[role] = capability
            sensor_rows.extend(pair_rows)
        max_pair_force = max((float(row["normal_force_n"]) for row in sensor_rows), default=0.0)
        self.max_observed_contact_force_n = max(self.max_observed_contact_force_n, max_pair_force)
        agent_rows: list[dict[str, Any]] = []
        boxes = list(trajectory_blocking_boxes)
        for agent_id, final_state in enumerate(final):
            final_pos = _vector3(final_state)
            raw_pos = _vector3(_item_at(raw, agent_id))
            before_pos = _vector3(_item_at(pre, agent_id))
            final_velocity = _vector3(final_state[7:10]) if isinstance(final_state, list) else None
            raw_velocity = (
                _vector3(_item_at(raw, agent_id)[7:10])
                if isinstance(_item_at(raw, agent_id), list)
                else None
            )
            relevant_events = [event for event in events if int(event.get("agent_id", -1)) == agent_id]
            nearest = _nearest_geometry(
                point=raw_pos or final_pos,
                segment_start=before_pos,
                segment_end=raw_pos or final_pos,
                boxes=boxes,
                limit=self.max_nearest_geometry,
            )
            agent_rows.append(
                {
                    "agent_id": int(agent_id),
                    "environment_prim": f"/World/Env_{agent_id}",
                    "root_pos_before_w": before_pos,
                    "root_pos_pre_guard_w": raw_pos,
                    "root_pos_final_w": final_pos,
                    "root_linear_velocity_pre_guard_w": raw_velocity,
                    "root_linear_velocity_final_w": final_velocity,
                    "trajectory_guard": {
                        "enabled": bool(trajectory_guard_enabled),
                        "intervened": bool(relevant_events),
                        "clearance_m": float(trajectory_guard_clearance_m),
                        "events": relevant_events,
                        "nearest_collision_geometry": nearest,
                        "geometry_distance_is_motion_box_proxy": True,
                    },
                }
            )
        record = {
            "policy_update_index": int(policy_update_index),
            "inner_step_index": int(inner_step_index),
            "global_inner_step": int(global_inner_step),
            "sim_time_s": sim_time_s,
            "u24_anchor_update": int(self.u24_anchor_update),
            "u24_time_s": u24_time_s,
            "time_relative_to_u24_s": float(sim_time_s - u24_time_s),
            "policy_updates_relative_to_u24": int(policy_update_index) - int(self.u24_anchor_update),
            "agent_states": agent_rows,
            "contact_pairs": sensor_rows,
            "max_recorded_contact_force_n": float(max_pair_force),
        }
        if self.first_hard_contact is None and max_pair_force > HARD_CONTACT_THRESHOLD_N:
            self.first_hard_contact = {
                "policy_update_index": int(policy_update_index),
                "inner_step_index": int(inner_step_index),
                "global_inner_step": int(global_inner_step),
                "sim_time_s": sim_time_s,
                "time_relative_to_u24_s": float(sim_time_s - u24_time_s),
                "max_recorded_contact_force_n": float(max_pair_force),
                "contact_pairs_over_threshold": [
                    row for row in sensor_rows if float(row["normal_force_n"]) > HARD_CONTACT_THRESHOLD_N
                ],
            }
        self.records.append(record)

    def finalize(self, *, extra_metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._finalized:
            raise RuntimeError("Contact provenance collector is already finalized")
        self._finalized = True
        payload = {
            "schema": SCHEMA,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "collector_path": str(Path(__file__).resolve()),
            "collector_sha256": _sha256(Path(__file__).resolve()),
            "study_id": self.study_id,
            "case_id": self.case_id,
            "diagnostic_only": True,
            "c2b_retry": False,
            "frozen_c2b_input_root": str(FROZEN_C2B_INPUT_ROOT),
            "hard_contact_threshold_n": HARD_CONTACT_THRESHOLD_N,
            "threshold_changed": False,
            "recording_contract": {
                "every_inner_physics_step": True,
                "record_force_min_n": self.record_force_min_n,
                "u24_anchor_update": self.u24_anchor_update,
                "dt_s": self.dt,
                "steps_per_update": self.steps_per_update,
            },
            "sensor_capabilities": self.sensor_capabilities,
            "record_count": len(self.records),
            "max_recorded_contact_force_n": float(self.max_observed_contact_force_n),
            "first_hard_contact": self.first_hard_contact,
            "api_limitations": [
                "net_forces_w and force_matrix_w are normal-force signals, not total contact force.",
                "contact_pos_w is an average contact location per body/filter slot, not every raw contact point.",
                "A force_matrix_w index identifies a PhysX filter slot. It is not an exact counterpart prim unless a future API exposes a stable slot-to-prim map.",
                "Nearest motion-box geometry is an independently computed collision proxy; it must not be reported as the PhysX counterpart.",
                "This artifact diagnoses sensor/geometry/control semantics only and cannot repair, replace, or reinterpret frozen C2b evidence.",
            ],
            "records": self.records,
            "extra_metadata": dict(extra_metadata or {}),
        }
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return {
            "schema": SCHEMA,
            "path": str(self.output_path),
            "sha256": _sha256(self.output_path),
            "record_count": len(self.records),
            "max_recorded_contact_force_n": float(self.max_observed_contact_force_n),
            "first_hard_contact": self.first_hard_contact,
            "diagnostic_only": True,
        }
