"""Build one pre-registered C2 feasibility run from an evaluator aggregate.

The source aggregate is already produced by evaluator-side C2 opportunity
auditing.  This adapter only binds it to a frozen feasibility slot; it never
opens, serializes, or forwards target truth.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.adapters.c2_feasibility_bracket import C2FeasibilityPolicy
from aerocity_method.contracts.io import read_json_object, write_json_atomic


def build_run(
    root: Path,
    config_path: Path,
    aggregate_path: Path,
    *,
    run_id: str,
) -> dict[str, Any]:
    policy = C2FeasibilityPolicy.load(root.resolve(), config_path.resolve())
    slot = next((row for row in policy.slots if row.run_id == run_id), None)
    if slot is None:
        raise ValueError(f"run_id is not registered: {run_id}")
    aggregate = read_json_object(aggregate_path.resolve())
    required = {
        "schema_version",
        "benchmark_id",
        "scene_id",
        "runtime_observation",
        "opportunity_audit",
        "confirmed_recall",
        "status",
        "claim_limit",
    }
    if set(aggregate) != required:
        raise ValueError("C2 runtime opportunity aggregate fields mismatch")
    if aggregate["benchmark_id"] != "C2-Explorer-MARSIM":
        raise ValueError("C2 runtime opportunity benchmark mismatch")
    if aggregate["scene_id"] != policy.public_context["scene_id"]:
        raise ValueError("C2 runtime opportunity scene mismatch")
    if aggregate["status"] != "PASS":
        raise ValueError("C2 runtime opportunity aggregate is not passed")
    runtime = aggregate["runtime_observation"]
    opportunity = aggregate["opportunity_audit"]
    recall = aggregate["confirmed_recall"]
    if not all(isinstance(row, dict) for row in (runtime, opportunity, recall)):
        raise ValueError("C2 runtime opportunity sections must be objects")
    if recall.get("evaluation_horizon_seconds") != policy.public_context[
        "evaluation_horizon_seconds"
    ]:
        raise ValueError("C2 runtime opportunity horizon mismatch")
    if opportunity.get("evaluator_manifest_hash") != recall.get("evaluator_manifest_hash"):
        raise ValueError("C2 runtime opportunity manifest mismatch")
    return {
        "schema_version": "c2-feasibility-run-v1",
        "benchmark_id": "C2-Explorer-MARSIM",
        "policy_id": policy.policy_id,
        "run_id": slot.run_id,
        "run_kind": slot.run_kind,
        "target_visibility": slot.target_visibility,
        "public_context": policy.public_context,
        "runtime_observation": runtime,
        "opportunity_audit": opportunity,
        "confirmed_recall": recall,
        "status": "PASS",
        "claim_limit": (
            "Feasibility bracket binding only; the source run was evaluated with public C2 "
            "sensor evidence and evaluator-private target scoring. "
            + policy.claim_limit
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "external" / "c2_feasibility_bracket.json",
    )
    parser.add_argument("--aggregate", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build_run(
        args.root,
        args.config,
        args.aggregate,
        run_id=args.run_id,
    )
    write_json_atomic(args.output, result)
    print(json.dumps({"status": result["status"], "run_id": result["run_id"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
