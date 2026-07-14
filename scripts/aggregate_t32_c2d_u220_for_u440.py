"""Freeze the complete, safety-audited C2d U220 screen before U440 construction.

The original U220 launch and the visual-guard repair launch write to separate
roots.  This tool is deliberately an after-the-fact *auditor*, not a runner:
it accepts exactly one safe result for each frozen action, rejects ambiguity,
and only writes a canonical summary when all 28 rows are present.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

from audit_t32_c2d_execution_uniformity import inspect_manifest


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
PREREG = PLAN / "T32_C2D_RACING_ORACLE_PREREGISTRATION_V2_2026-07-11.json"
U220_ROOT = ROOT / "paper_notes/t32_c2d_v2_race_u220_9241_9247_20260711"
MANIFEST = U220_ROOT / "c2d_race_manifest.json"
OUTPUT = U220_ROOT / "c2d_u220_canonical_summary.json"
RESULT_NAME = "c2d_race_live_result.json"
SCHEMA = "md_qd_swarm_t32_c2d_u220_canonical_summary_v1"


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()


def finite_metric(row: dict[str, Any], key: str) -> bool:
    try:
        return math.isfinite(float(row["quality_telemetry"]["confirmed_by_budget"][key]))
    except (KeyError, TypeError, ValueError):
        return False


def safety_and_lineage_ok(row: dict[str, Any], *, manifest: dict[str, Any]) -> tuple[bool, str]:
    if row.get("schema") != "md_qd_swarm_t32_c2d_race_live_result_v1":
        return False, "wrong_result_schema"
    if row.get("job_manifest_payload_sha256") != manifest.get("payload_sha256"):
        return False, "stale_or_foreign_manifest"
    if row.get("execution_ok") is not True:
        return False, "execution_not_ok"
    checks = dict(row.get("activation_checks") or {})
    required_checks = (
        "candidate_set_hash_match",
        "exact_outcome_horizon",
        "executed_route_hash_present",
        "external_contact",
        "forced_selector_applied",
        "gate_exists",
        "public_state_hash_match",
        "route_execution_ok",
        "seed_match",
        "selected_action_match",
        "target_decision_exists",
        "visual_integrity",
    )
    if not all(checks.get(name) is True for name in required_checks):
        return False, "activation_checks_failed"
    if row.get("visual_integrity_gate_status") != "pass_visual_integrity":
        return False, "visual_gate_failed"
    try:
        contact = float(row.get("external_collider_max_force_n"))
    except (TypeError, ValueError):
        return False, "contact_not_numeric"
    if not math.isfinite(contact) or contact > 0.20:
        return False, "contact_gate_failed"
    if not finite_metric(row, "U120") or not finite_metric(row, "U220"):
        return False, "missing_u120_or_u220"
    return True, "pass"


def expected_rows(manifest: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    expected: dict[tuple[str, str], dict[str, Any]] = {}
    for job in manifest.get("jobs") or []:
        for action in job.get("actions") or []:
            key = (str(job["job_id"]), str(action["role"]))
            if key in expected:
                raise ValueError(f"duplicate frozen key: {key}")
            expected[key] = {"job": job, "action": action}
    if len(expected) != 28:
        raise ValueError(f"frozen U220 manifest expected 28 rows, found {len(expected)}")
    return expected


def collect() -> dict[str, Any]:
    prereg = read(PREREG)
    manifest = read(MANIFEST)
    execution_contract = inspect_manifest(MANIFEST)
    if execution_contract["gate_status"] != "pass_c2d_uniform_execution_runner_contract":
        raise ValueError(
            "C2d U220 execution contract is invalid: "
            + ", ".join(execution_contract["errors"])
        )
    expected = expected_rows(manifest)
    candidates: dict[tuple[str, str], list[dict[str, Any]]] = {key: [] for key in expected}
    rejected: list[dict[str, str]] = []
    for path in sorted(U220_ROOT.rglob(RESULT_NAME)):
        try:
            row = read(path)
        except (OSError, json.JSONDecodeError) as exc:
            rejected.append({"artifact": str(path), "reason": f"unreadable:{exc}"})
            continue
        key = (str(row.get("job_id")), str(row.get("action_role")))
        if key not in expected:
            rejected.append({"artifact": str(path), "reason": "not_in_frozen_manifest"})
            continue
        frozen = expected[key]
        if int(row.get("seed", -1)) != int(frozen["job"]["seed"]):
            rejected.append({"artifact": str(path), "reason": "seed_does_not_match_frozen_job"})
            continue
        if row.get("forced_action_id") != frozen["action"]["action_id"]:
            rejected.append({"artifact": str(path), "reason": "forced_action_does_not_match_frozen_job"})
            continue
        passed, reason = safety_and_lineage_ok(row, manifest=manifest)
        if not passed:
            rejected.append({"artifact": str(path), "reason": reason})
            continue
        candidates[key].append({"row": row, "artifact": str(path)})

    selected: list[dict[str, Any]] = []
    missing: list[dict[str, str]] = []
    ambiguous: list[dict[str, Any]] = []
    for key, frozen in expected.items():
        values = candidates[key]
        if len(values) == 1:
            selected.append(values[0])
        elif not values:
            missing.append({"job_id": key[0], "action_role": key[1]})
        else:
            ambiguous.append({
                "job_id": key[0],
                "action_role": key[1],
                "safe_artifacts": [value["artifact"] for value in values],
            })
    selected.sort(key=lambda value: (int(value["row"]["seed"]), str(value["row"]["action_role"])))
    complete = not missing and not ambiguous and len(selected) == len(expected)
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "preregistration": {"path": str(PREREG), "sha256": sha(PREREG)},
        "u220_manifest": {
            "path": str(MANIFEST),
            "sha256": sha(MANIFEST),
            "payload_sha256": manifest["payload_sha256"],
        },
        "expected_action_rows": len(expected),
        "completed_execution_ok_rows": len(selected),
        "safe_row_cardinality_complete": complete,
        "results": [value["row"] for value in selected],
        "selected_artifacts": [value["artifact"] for value in selected],
        "missing_frozen_rows": missing,
        "ambiguous_safe_rows": ambiguous,
        "rejected_artifacts": rejected,
        "gate_status": "pass_c2d_u220_screen_execution" if complete else "blocked_c2d_u220_screen_incomplete_or_ambiguous",
        "u440_permission": complete,
        "training_permission": False,
        "claim_boundary": prereg["claim_boundary"],
    }
    payload["payload_sha256"] = canonical(payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("audit", help="report current frozen-row coverage without writing")
    build = sub.add_parser("build", help="write canonical summary only when all 28 safe rows exist")
    build.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args()
    try:
        payload = collect()
        if args.command == "audit":
            print(json.dumps({
                "gate_status": payload["gate_status"],
                "completed": payload["completed_execution_ok_rows"],
                "expected": payload["expected_action_rows"],
                "missing": len(payload["missing_frozen_rows"]),
                "ambiguous": len(payload["ambiguous_safe_rows"]),
                "rejected": len(payload["rejected_artifacts"]),
            }, sort_keys=True))
            return 0
        if payload["gate_status"] != "pass_c2d_u220_screen_execution":
            raise ValueError("C2d U220 screen incomplete, ambiguous, or safety/lineage-invalid")
        output = Path(args.output).resolve()
        if output.exists():
            raise ValueError(f"refusing to overwrite canonical summary: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"status": "pass_c2d_u220_canonical_summary", "path": str(output), "rows": 28}, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"[c2d-u220-canonical] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
