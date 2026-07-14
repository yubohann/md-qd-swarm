"""Audit the three-case diagnostic ContactSensor provenance calibration.

This gate validates sensor polarity and preservation of the frozen E8g runner.
It never retries or rehabilitates C2b and never grants training permission.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_ROOT = ROOT / "paper_notes" / "t32_contact_provenance_calibration_20260711"
DEFAULT_OUTPUT = DEFAULT_INPUT_ROOT / "contact_provenance_calibration_summary.json"
REGISTRY = ROOT / "T32_SPLIT_PLANS_2026-07-07" / "EXPERIMENT_REGISTRY.yaml"
CORE_RUNNER = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
THRESHOLD_N = 0.20
CASES = ("empty_hover", "known_safe_near_pass", "known_collision")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _case_row(input_root: Path, case_id: str) -> dict[str, Any]:
    path = input_root / case_id / "calibration_result.json"
    errors: list[str] = []
    if not path.is_file():
        return {"case": case_id, "path": str(path), "errors": ["missing_result"]}
    try:
        payload = _load(path)
    except Exception as exc:
        return {"case": case_id, "path": str(path), "errors": [f"unreadable:{exc!r}"]}

    checks = dict(payload.get("checks") or {})
    observed = dict(payload.get("observed") or {})
    plan = dict(payload.get("plan") or {})
    case_plan = dict(plan.get("case") or {})
    if str(payload.get("schema")) != "md_qd_swarm_t32_contact_provenance_calibration_case_result_v1":
        errors.append("schema_mismatch")
    if str(payload.get("gate_status")) != "pass_contact_provenance_calibration_case":
        errors.append("case_gate_not_pass")
    if payload.get("diagnostic_only") is not True or payload.get("c2b_retry") is not False:
        errors.append("diagnostic_boundary_failure")
    if payload.get("training_or_oracle_permission") is not False:
        errors.append("unexpected_training_or_oracle_permission")
    if str(case_plan.get("case")) != case_id:
        errors.append("case_id_mismatch")
    if not math.isclose(float(plan.get("hard_contact_threshold_n", -1.0)), THRESHOLD_N, abs_tol=1e-12):
        errors.append("threshold_changed")
    for field in (
        "diagnostic_only",
        "c2b_retry_false",
        "threshold_is_exactly_0_20_n",
        "all_inner_physics_steps_recorded",
        "filtered_force_matrix_available",
        "average_contact_point_available",
        "generated_counterpart_filter_bound",
        "expected_contact_polarity",
    ):
        if checks.get(field) is not True:
            errors.append(f"check_not_true:{field}")

    hard_contact = bool(observed.get("hard_contact"))
    max_force = float(observed.get("max_recorded_contact_force_n") or 0.0)
    if case_id in {"empty_hover", "known_safe_near_pass"}:
        if hard_contact or max_force > THRESHOLD_N:
            errors.append("safe_control_exceeded_hard_contact_threshold")
    else:
        if not hard_contact or max_force <= THRESHOLD_N:
            errors.append("known_collision_did_not_exceed_threshold")
    if case_id == "empty_hover" and checks.get("empty_hover_far_from_filter_geometry") is not True:
        errors.append("empty_hover_geometry_control_failed")
    if case_id == "known_safe_near_pass" and checks.get("safe_pass_has_geometry_clearance") is not True:
        errors.append("safe_pass_geometry_control_failed")

    return {
        "case": case_id,
        "path": str(path),
        "sha256": _sha256(path),
        "hard_contact": hard_contact,
        "max_recorded_contact_force_n": max_force,
        "min_root_to_obstacle_aabb_distance_m": observed.get("min_root_to_obstacle_aabb_distance_m"),
        "errors": errors,
    }


def audit(input_root: Path, output: Path) -> dict[str, Any]:
    rows = [_case_row(input_root, case_id) for case_id in CASES]
    errors = [f"{row['case']}:{error}" for row in rows for error in row.get("errors") or []]
    registry = _load(REGISTRY)
    expected_core_hash = str(
        ((registry.get("frozen_code") or {}).get("runtime_live_runner") or {}).get("sha256") or ""
    ).lower()
    observed_core_hash = _sha256(CORE_RUNNER).lower()
    if not expected_core_hash or observed_core_hash != expected_core_hash:
        errors.append("frozen_core_runtime_runner_hash_changed")
    passed = not errors
    payload = {
        "schema": "md_qd_swarm_t32_contact_provenance_calibration_suite_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_root": str(input_root),
        "hard_contact_threshold_n": THRESHOLD_N,
        "core_runtime_runner": {
            "path": str(CORE_RUNNER),
            "sha256": observed_core_hash,
            "registry_sha256": expected_core_hash,
            "preserved": observed_core_hash == expected_core_hash,
        },
        "cases": rows,
        "errors": errors,
        "passed": passed,
        "gate_status": (
            "pass_contact_provenance_calibration_suite"
            if passed
            else "fail_contact_provenance_calibration_suite"
        ),
        "scientific_interpretation": (
            "Simple safe controls do not trigger the 0.20 N rule while a known collision does. "
            "Generic sensor-noise polarity is less likely; exact frozen-C2b body/counterpart remains unresolved."
        ),
        "diagnostic_only": True,
        "c2b_retry": False,
        "c2b_gate_changed": False,
        "training_or_oracle_permission": False,
        "next_action": (
            "Use a separately versioned diagnostic replay to identify the exact body/counterpart in the two frozen failing seed blocks."
        ),
    }
    _write(output, payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", default=str(DEFAULT_INPUT_ROOT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    result = audit(Path(args.input_root).resolve(), Path(args.output).resolve())
    print(json.dumps({"gate_status": result["gate_status"], "errors": result["errors"]}, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
