"""Read-only re-audit of a completed prefix-horizon discovery smoke."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for path in (ROOT, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import run_t32_c3_prefix_horizon_discovery_smoke as prefix  # noqa: E402


SCHEMA = "md_qd_swarm_t32_c3_prefix_horizon_discovery_smoke_reaudit_v1"


def audit(*, result_path: Path, output: Path) -> dict[str, Any]:
    result_path = result_path.resolve()
    output = output.resolve()
    result = prefix._read(result_path, label="prefix-horizon smoke result")
    if result.get("schema") != prefix.SCHEMA:
        raise prefix.PrefixSmokeError("unsupported prefix-horizon smoke result")
    gate_binding = dict(result.get("source_gate") or {})
    gate_path = Path(str(gate_binding.get("path") or "")).resolve()
    if gate_binding != prefix._binding(gate_path):
        raise prefix.PrefixSmokeError("prefix-horizon gate binding drifted")
    gate = prefix._read(gate_path, label="prefix-horizon gate")
    selected = [dict(row) for row in result.get("selected_actions") or []]
    policy_updates = int(result.get("policy_updates", -1))
    curve = dict(gate.get("confirmed_return_curve") or {})
    curve_contract = dict(gate.get("confirmed_return_curve_contract") or {})
    event_updates = [
        int(dict(event).get("policy_update_index", -1))
        for event in [
            *list(gate.get("target_discovery_events") or []),
            *[
                event
                for event in list(gate.get("target_state_events") or [])
                if dict(event).get("event") == "target_confirmed_release_agents"
            ],
        ]
    ]
    checks = {
        "source_result_immutable_and_bound": result.get("source_gate") == prefix._binding(gate_path),
        "durable_parent_completion": gate.get("live_run_state") == "process_exit_ready",
        "requested_horizon_completed": int(gate.get("policy_update_count", -1)) == policy_updates,
        "event_updates_within_completed_horizon": all(
            0 <= update <= policy_updates for update in event_updates
        ),
        "common_u10_to_u500_curve": set(curve) == {f"U{point}" for point in range(10, 501, 10)},
        "unobserved_horizons_are_null": all(
            (value is not None and float(value) >= 0.0)
            if point <= policy_updates
            else value is None
            for point, value in ((point, curve.get(f"U{point}")) for point in range(10, 501, 10))
        ),
        "honest_prefix_completion_marker": int(curve_contract.get("completed_policy_updates", -1)) == policy_updates
        and curve_contract.get("complete_through_curve_horizon") is (policy_updates >= 500),
        "diffusion_chain_and_descriptor_graph_route_semantics_valid": prefix._route_contracts_valid(selected),
        "hidden_policy_false": gate.get("hidden_manifest_loaded_by_policy") is False,
        "safety_clean": gate.get("quality_safety_rejected") is False
        and int(gate.get("trajectory_segment_collision_count", 0) or 0) == 0
        and int(gate.get("out_of_bounds_count", 0) or 0) == 0,
        "queued_confirmation_protocol_valid": gate.get("one_confirmer_per_target_assignment") is True
        and gate.get("broadcast_keeps_non_confirming_drones_searching") is True,
        # Prefix diagnostics establish sensor/runtime information only.  A
        # fixed confirmation count was inherited from the retired target-v3
        # task and would make every U50 audit fail by construction while also
        # tuning the sparse-3D protocol to an obsolete outcome target.
        "prefix_has_no_formal_label_authority": (
            policy_updates < 500
            and curve_contract.get("complete_through_curve_horizon") is False
            and (
                result.get("formal_claim_allowed") is False
                or (
                    result.get("formal_gate_authority") is False
                    and result.get("training_authority") is False
                )
            )
        ),
    }
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "pass_c3_prefix_horizon_discovery_smoke_reaudit" if all(checks.values()) else "fail_c3_prefix_horizon_discovery_smoke_reaudit",
        "source_result": prefix._binding(result_path),
        "source_gate": prefix._binding(gate_path),
        "policy_updates": policy_updates,
        "checks": checks,
        "observed_results": dict(result.get("observed_results") or {}),
        "selected_action_summary": [
            {
                "role": str(row.get("role") or ""),
                "action_id": str(dict(row.get("action") or {}).get("action_id") or ""),
                "primary_source": str(dict(row.get("action") or {}).get("primary_source") or ""),
                "proposal_route_hash": str(
                    dict(dict(dict(row.get("action") or {}).get("metadata") or {}).get("public_route_contract") or {}).get("proposal_route_hash") or ""
                ),
            }
            for row in selected
        ],
        "claim_boundary": "Read-only correction of the diagnostic wrapper's route-semantic check. It does not alter or rerun the U150 physics result and is not a paired C3 label or performance gate.",
    }
    prefix._atomic(output, payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        payload = audit(result_path=args.result, output=args.output)
    except (prefix.PrefixSmokeError, OSError, TypeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps({"status": payload["status"], "checks": payload["checks"]}, sort_keys=True))
    return 0 if payload["status"].startswith("pass_") else 1


if __name__ == "__main__":
    raise SystemExit(main())
