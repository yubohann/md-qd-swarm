"""Audit the diagnostic-only C2b exact-contact replay artifacts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for _path in (ROOT, SCRIPT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

DEFAULT_ROOT = ROOT / "paper_notes" / "t32_c2b_contact_exact_diagnostic_20260711"
DEFAULT_SUMMARY = DEFAULT_ROOT / "diagnostic_summary.json"
FROZEN_E8G = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
FROZEN_E8G_SHA256 = "c0c2bc5b5fa2eb9e7a44cc326c47a89ea44c288025f46a962b2958c251509dd5"
HARD_CONTACT_THRESHOLD_N = 0.20


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write(path: Path, payload: dict[str, Any]) -> None:
    from scripts.t32_contact_provenance import assert_diagnostic_output_path

    resolved = assert_diagnostic_output_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _first_hard_checks(payload: dict[str, Any]) -> dict[str, bool]:
    hard = payload.get("first_hard_contact")
    if not isinstance(hard, dict):
        return {
            "first_hard_contact_present": False,
            "aggregate_force_strictly_over_0_20_n": False,
            "exact_actor_and_collider_paths_present": False,
            "contact_point_and_impulse_present": False,
            "pose_velocity_and_guard_distance_present": False,
        }
    events = [dict(item) for item in list(hard.get("physx_contact_events") or [])]
    exact_events = [
        item for item in events if bool(item.get("exact_actor_and_collider_paths_from_physx_header"))
    ]
    points = [dict(point) for item in exact_events for point in list(item.get("contact_points") or [])]
    agents = [dict(item) for item in list(hard.get("agent_states") or [])]
    lineage_ok = bool(agents) and all(
        isinstance(item.get("root_pose_pre_guard_w"), list)
        and isinstance(item.get("root_linear_velocity_pre_guard_w"), list)
        and isinstance(item.get("nearest_collision_geometry"), list)
        for item in agents
    )
    guard = dict(hard.get("trajectory_guard") or {})
    return {
        "first_hard_contact_present": True,
        "aggregate_force_strictly_over_0_20_n": float(hard.get("aggregate_max_net_force_n") or 0.0)
        > HARD_CONTACT_THRESHOLD_N,
        "exact_actor_and_collider_paths_present": bool(exact_events),
        "contact_point_and_impulse_present": bool(points)
        and any(
            isinstance(point.get("position_w"), list)
            and isinstance(point.get("impulse_ns"), list)
            and point.get("force_proxy_n") is not None
            for point in points
        ),
        "pose_velocity_and_guard_distance_present": bool(
            lineage_ok and math.isclose(float(guard.get("clearance_m", -1.0)), 0.50, abs_tol=1.0e-12)
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", default=str(DEFAULT_SUMMARY))
    parser.add_argument(
        "--diagnostic-dir",
        default="",
        help="Directory containing diagnostic_summary.json; overrides the default --summary path.",
    )
    parser.add_argument("--output", default="")
    parser.add_argument("--allow-inconclusive", action="store_true")
    args = parser.parse_args()
    diagnostic_dir = Path(args.diagnostic_dir).resolve() if str(args.diagnostic_dir).strip() else None
    summary_path = (
        diagnostic_dir / "diagnostic_summary.json"
        if diagnostic_dir is not None
        else Path(args.summary).resolve()
    )
    if not summary_path.is_file():
        raise SystemExit(f"missing diagnostic summary: {summary_path}")
    summary = _read(summary_path)
    row_audits: list[dict[str, Any]] = []
    for row in list(summary.get("rows") or []):
        provenance_path = Path(str(row.get("provenance_path") or "")).resolve()
        payload = _read(provenance_path) if provenance_path.is_file() else {}
        hard_checks = _first_hard_checks(payload)
        checks = {
            "provenance_exists": provenance_path.is_file(),
            "schema": payload.get("schema") == "md_qd_swarm_t32_c2b_contact_exact_provenance_v1",
            "diagnostic_only": payload.get("diagnostic_only") is True,
            "c2b_retry_false": payload.get("c2b_retry") is False,
            "no_training_permission": payload.get("training_or_oracle_permission") is False,
            "threshold_exactly_0_20_n": math.isclose(
                float(payload.get("hard_contact_threshold_n", -1.0)), HARD_CONTACT_THRESHOLD_N, abs_tol=1.0e-12
            ),
            "threshold_unchanged": payload.get("threshold_changed") is False,
            "child_metadata_guard_clearance_0_50_m": math.isclose(
                float(dict(payload.get("metadata") or {}).get("trajectory_guard_clearance_m", -1.0)),
                0.50,
                abs_tol=1.0e-12,
            ),
            "child_metadata_local_clearance_0_50_m": math.isclose(
                float(dict(payload.get("metadata") or {}).get("local_safety_clearance_m", -1.0)),
                0.50,
                abs_tol=1.0e-12,
            ),
            "original_e8g_hash_frozen": payload.get("original_e8g_runner_sha256") == FROZEN_E8G_SHA256,
            "all_policy_inner_steps_observed": bool(
                dict(payload.get("recording_contract") or {}).get("all_policy_inner_steps_observed")
            ),
            **hard_checks,
        }
        exact_pass = bool(checks) and all(bool(value) for value in checks.values())
        inconclusive_ok = bool(args.allow_inconclusive) and all(
            bool(checks[key])
            for key in (
                "provenance_exists",
                "schema",
                "diagnostic_only",
                "c2b_retry_false",
                "no_training_permission",
                "threshold_exactly_0_20_n",
                "threshold_unchanged",
                "child_metadata_guard_clearance_0_50_m",
                "child_metadata_local_clearance_0_50_m",
                "original_e8g_hash_frozen",
                "all_policy_inner_steps_observed",
            )
        )
        row_audits.append(
            {
                "job_id": row.get("job_id"),
                "seed": row.get("seed"),
                "action_role": row.get("action_role"),
                "provenance_path": str(provenance_path),
                "checks": checks,
                "exact_provenance_pass": exact_pass,
                "inconclusive_contract_pass": inconclusive_ok,
            }
        )
    global_checks = {
        "summary_schema": summary.get("schema")
        == "md_qd_swarm_t32_c2b_contact_exact_diagnostic_summary_v1",
        "diagnostic_only": summary.get("diagnostic_only") is True,
        "c2b_retry_false": summary.get("c2b_retry") is False,
        "no_retrain_permission": summary.get("retrain_permission") is False,
        "no_paper_permission": summary.get("paper_main_table_permission") is False,
        "threshold_exactly_0_20_n": math.isclose(
            float(summary.get("hard_contact_threshold_n", -1.0)), HARD_CONTACT_THRESHOLD_N, abs_tol=1.0e-12
        ),
        "frozen_e8g_unchanged": _sha256(FROZEN_E8G) == FROZEN_E8G_SHA256
        and summary.get("original_e8g_runner_unchanged") is True,
        "expected_failed_seeds_only": {int(row.get("seed", -1)) for row in list(summary.get("rows") or [])}
        == {2026079253, 2026079254},
        "default_anchor_minimal_reproduction_only": {
            str(row.get("action_role")) for row in list(summary.get("rows") or [])
        }
        == {"forced_default_anchor"},
        "zero_automatic_retries": all(
            "attempt" not in row or int(row.get("attempt", 1)) == 1 for row in list(summary.get("rows") or [])
        ),
    }
    global_pass = bool(global_checks) and all(bool(value) for value in global_checks.values())
    exact_pass = global_pass and bool(row_audits) and all(row["exact_provenance_pass"] for row in row_audits)
    contract_pass = global_pass and bool(row_audits) and all(
        row["exact_provenance_pass"] or row["inconclusive_contract_pass"] for row in row_audits
    )
    if exact_pass:
        gate_status = "pass_c2b_exact_contact_diagnostic_audit"
    elif contract_pass and args.allow_inconclusive:
        gate_status = "pass_inconclusive_c2b_contact_diagnostic_contract_only"
    else:
        gate_status = "fail_c2b_exact_contact_diagnostic_audit"
    audit = {
        "schema": "md_qd_swarm_t32_c2b_contact_exact_diagnostic_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "summary": str(summary_path),
        "summary_sha256": _sha256(summary_path),
        "global_checks": global_checks,
        "row_audits": row_audits,
        "gate_status": gate_status,
        "diagnostic_only": True,
        "c2b_retry": False,
        "training_or_oracle_permission": False,
        "claim_boundary": "A pass identifies exact contact provenance; it does not pass or retry C2b.",
    }
    output_path = (
        Path(args.output).resolve()
        if str(args.output).strip()
        else summary_path.parent / "diagnostic_audit.json"
    )
    _write(output_path, audit)
    print(json.dumps({"gate_status": gate_status, "row_count": len(row_audits)}, sort_keys=True))
    return 0 if gate_status.startswith("pass_") else 1


if __name__ == "__main__":
    raise SystemExit(main())
