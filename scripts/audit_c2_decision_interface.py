# ruff: noqa: E402, I001
"""Audit the pinned C2-Explorer control surface without modifying upstream code."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.contracts.io import write_json_atomic


SCHEMA_VERSION = "c2-decision-interface-audit-v1"
PINNED_COMMIT = "fd1c76a49a4453f91da4984e123b56932c5382f3"

FSM_PATH = Path("src/swarm_exploration/exploration_manager/src/c2_exploration_fsm.cpp")
MANAGER_HEADER_PATH = Path(
    "src/swarm_exploration/exploration_manager/include/exploration_manager/c2_exploration_manager.h"
)
TRAJECTORY_SERVER_PATH = Path("src/swarm_exploration/plan_manage/src/traj_server.cpp")
BSPLINE_MESSAGE_PATH = Path("src/swarm_exploration/bspline/msg/Bspline.msg")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_head(checkout: Path) -> str | None:
    result = subprocess.run(
        ("git", "-C", str(checkout), "rev-parse", "HEAD"),
        check=False,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        text=True,
        timeout=10,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _read_source(checkout: Path, relative: Path, errors: list[str]) -> str:
    path = checkout / relative
    if not path.is_file():
        errors.append(f"SOURCE_MISSING:{relative.as_posix()}")
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def _require(text: str, token: str, label: str, errors: list[str]) -> None:
    if token not in text:
        errors.append(f"EXPECTED_SOURCE_PATTERN_MISSING:{label}")


def audit_c2_decision_interface(checkout: Path) -> dict[str, Any]:
    """Return a source-bound verdict about C2's external decision surface.

    A passing audit means the documented source facts were found.  It explicitly
    does not mean that a QD+RL adapter exists or that arbitrary B-splines are
    safe to publish into the simulator.
    """

    checkout = checkout.resolve()
    errors: list[str] = []
    head = _git_head(checkout)
    if head != PINNED_COMMIT:
        errors.append("UPSTREAM_COMMIT_MISMATCH")

    fsm = _read_source(checkout, FSM_PATH, errors)
    manager_header = _read_source(checkout, MANAGER_HEADER_PATH, errors)
    trajectory_server = _read_source(checkout, TRAJECTORY_SERVER_PATH, errors)
    bspline_message = _read_source(checkout, BSPLINE_MESSAGE_PATH, errors)

    for token, label in (
        ('nh.subscribe("/move_base_simple/goal"', "trigger_subscription"),
        ('nh.advertise<bspline::Bspline>("/planning/bspline"', "bspline_publication"),
        ("expl_manager_->planExploreMotion(", "internal_exploration_planning"),
        ("transitState(PLAN_TRAJ, \"FSM\")", "internal_periodic_replanning"),
        ("struct AllocationCandidateSet", "internal_candidate_set"),
        ("private:", "private_manager_section"),
        ("ros::Subscriber bspline_sub = node.subscribe(\"planning/bspline\"", "bspline_input"),
        ("if (msg->traj_id <= traj_id_)", "trajectory_order_check"),
        ("float64[] knots", "bspline_knots"),
        ("geometry_msgs/Point[] pos_pts", "bspline_control_points"),
    ):
        if label in {
            "trigger_subscription",
            "bspline_publication",
            "internal_exploration_planning",
            "internal_periodic_replanning",
        }:
            source = fsm
        elif label in {"internal_candidate_set", "private_manager_section"}:
            source = manager_header
        elif label in {"bspline_input", "trajectory_order_check"}:
            source = trajectory_server
        else:
            source = bspline_message
        _require(source, token, label, errors)

    # These names are deliberately narrow: the audit does not claim to prove a
    # universal negative over all ROS topics, only that the pinned main FSM does
    # not expose the adapter boundary we would need under documented names.
    native_external_selector = any(
        token in fsm
        for token in (
            "external_candidate",
            "candidate_selection",
            "action_token",
            "method_action",
            "policy_choice",
        )
    )
    finite_bsplines_checked = (
        "std::isfinite" in trajectory_server or "isfinite" in trajectory_server
    )
    collision_bsplines_checked = "checkTrajCollision" in trajectory_server

    source_hashes = {
        relative.as_posix(): _sha256(checkout / relative)
        for relative in (
            FSM_PATH,
            MANAGER_HEADER_PATH,
            TRAJECTORY_SERVER_PATH,
            BSPLINE_MESSAGE_PATH,
        )
        if (checkout / relative).is_file()
    }
    audit_passed = not errors
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS" if audit_passed else "FAIL",
        "upstream": {
            "checkout": str(checkout),
            "expected_commit": PINNED_COMMIT,
            "observed_commit": head,
            "source_sha256": source_hashes,
        },
        "decision_interface": {
            "native_trigger": "/move_base_simple/goal",
            "native_planning_owner": (
                "C2ExplorationFSM -> C2ExplorationManager.planExploreMotion"
            ),
            "native_trajectory_output": "/planning/bspline_<drone_id>",
            "trajectory_message": "bspline/Bspline",
            "trajectory_fields": [
                "order",
                "traj_id",
                "start_time",
                "knots",
                "pos_pts",
                "yaw_pts",
                "yaw_dt",
            ],
            "internal_candidate_set_scope": (
                "C2ExplorationManager private AllocationCandidateSet"
            ),
            "external_selector_endpoint_found": native_external_selector,
            "periodic_internal_replanning": True,
        },
        "trajectory_server_boundary": {
            "requires_strictly_increasing_traj_id": True,
            "finite_value_validation_found": finite_bsplines_checked,
            "collision_validation_in_callback_found": collision_bsplines_checked,
            "safe_for_unvalidated_external_bsplines": False,
        },
        "adapter_verdict": {
            "status": "REQUIRES_ISOLATED_OVERLAY",
            "native_c2_baseline": (
                "keep the pinned source and its launch path unchanged for baseline runs"
            ),
            "direct_external_bspline_publish": (
                "REJECTED: competes with the native FSM and bypasses required trajectory validation"
            ),
            "recommended_boundary": (
                "an isolated, separately built C2 overlay must expose a decision snapshot, "
                "a bounded candidate-selection request and a receipt; it must retain C2 "
                "map updates, "
                "generation, safety checks and all upstream baseline runs unchanged"
            ),
            "admission_prerequisites": [
                "M0-H/M0-V task and metric validity",
                "public observation/action schema",
                "candidate legality and trajectory validation",
                "one-owner command arbitration",
                "paired native-baseline and overlay smoke cases",
            ],
        },
        "claim_limit": (
            "This static source audit neither implements an overlay nor demonstrates QD+RL "
            "performance, target-search semantics, or a safe external controller."
        ),
        "errors": sorted(errors),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit the pinned C2 decision interface")
    parser.add_argument(
        "--checkout",
        type=Path,
        default=ROOT / "external" / "baselines" / "c2-explorer",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            ROOT
            / "reports"
            / "benchmark-qualification"
            / "c2"
            / "decision-interface-audit-v1.json"
        ),
    )
    args = parser.parse_args()
    report = audit_c2_decision_interface(args.checkout)
    output = args.output if args.output.is_absolute() else ROOT / args.output
    write_json_atomic(output, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "adapter_verdict": report["adapter_verdict"]["status"],
                "output": str(output),
            }
        )
    )
    return 0 if report["status"] == "PASS" else 8


if __name__ == "__main__":
    raise SystemExit(main())
