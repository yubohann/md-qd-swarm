"""Static contract smoke for C3 camera-semantic route heading realization.

The sparse-3D target sampler admits a target when at least one *public cell
plus a fixed camera heading* can see it.  A forced opportunity can therefore
be evaluated only if its bound route also binds and realizes those headings.
This no-Isaac smoke distinguishes the legacy unbound state from the required
route-heading state without opening an evaluator-hidden target manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
CONTROLLER = ROOT / "scripts" / "run_cf2x_multirotor_smoke.py"
REQUIRED_ROUTE_HEADING_KEYS = (
    "proposal_route_headings_deg",
    "proposal_route_heading_hash",
    "route_heading_semantic_mode",
)


def _read(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _action(plan: dict[str, Any], role: str) -> dict[str, Any]:
    matches = [item for item in list(plan.get("actions") or []) if item.get("role") == role]
    if len(matches) != 1:
        raise ValueError(f"expected one {role} action, found {len(matches)}")
    return dict(matches[0])


def _route_heading_report(action: dict[str, Any]) -> dict[str, Any]:
    command = [str(value) for value in list(action.get("command") or [])]
    missing = [key for key in REQUIRED_ROUTE_HEADING_KEYS if key not in action]
    command_has_heading = any("heading" in token.lower() or "yaw" in token.lower() for token in command)
    return {
        "action_id": str(action.get("action_id") or ""),
        "proposal_route_cells": list(action.get("proposal_route_cells") or []),
        "proposal_route_hash": str(action.get("proposal_route_hash") or ""),
        "missing_route_heading_keys": missing,
        "command_has_heading_or_yaw_argument": command_has_heading,
        "route_heading_bound": not missing,
    }


def _controller_supports_heading_target() -> bool:
    source = CONTROLLER.read_text(encoding="utf-8")
    start = source.index("def _hover_pd_target(")
    end = source.index("\ndef ", start + 1)
    body = source[start:end]
    return "desired_yaw_w" in body and "yaw_kp" in body and "yaw_error" in body


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--target-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expect", choices=("unbound", "bound"), required=True)
    args = parser.parse_args()

    plan = _read(args.plan)
    audit = _read(args.target_audit)
    opportunity = _action(plan, "diffusion_opportunity")
    heading = _route_heading_report(opportunity)
    default_exposure = int(audit.get("actual_default_camera_frustum_exposure_count", -1))
    witness_counts = list(audit.get("nondefault_public_camera_frustum_witness_count_by_target") or [])
    controller_supports_heading = _controller_supports_heading_target()
    unbound = bool(
        heading["missing_route_heading_keys"]
        and not heading["command_has_heading_or_yaw_argument"]
    )
    expected = args.expect == "unbound"
    expectation_met = unbound == expected
    report = {
        "schema": "md_qd_swarm_t32_camera_route_heading_contract_smoke_v1",
        "result": "pass" if expectation_met else "fail",
        "expected_contract_state": str(args.expect),
        "heading_realization_contract": "unbound" if unbound else "bound_or_indeterminate",
        "default_camera_frustum_exposure_count": default_exposure,
        "nondefault_camera_witness_target_count": sum(int(count) > 0 for count in witness_counts),
        "target_count": len(witness_counts),
        "opportunity": heading,
        "controller_supports_yaw_target": controller_supports_heading,
        "runner_sha256": _sha256(RUNNER),
        "controller_sha256": _sha256(CONTROLLER),
        "plan_sha256": _sha256(args.plan),
        "target_audit_sha256": _sha256(args.target_audit),
        "failure_reason": (
            "sampler proves a heading-dependent witness but forced route/control do not bind a heading"
            if unbound
            else ""
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if expectation_met else 1


if __name__ == "__main__":
    raise SystemExit(main())
