"""CPU-only contract smoke for the evaluator-owned U10...U500 return curve."""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from t32_confirmed_return_curve import build_confirmed_return_curve


def main() -> int:
    # A duplicate and an out-of-order confirmation for target 1 prove that the
    # curve uses exactly one earliest evaluator event.  The detection event
    # carries an estimate but is deliberately ignored and never serialized.
    events = [
        {"event": "target_detected_assign_confirmers", "target_index": 0, "policy_update_index": 4, "post_detection_target_estimate_xyz": [1.0, 2.0, 3.0]},
        {"event": "target_confirmed_release_agents", "target_index": 1, "policy_update_index": 41},
        {"event": "target_confirmed_release_agents", "target_index": 0, "policy_update_index": 10},
        {"event": "target_confirmed_release_agents", "target_index": 1, "policy_update_index": 31},
        {"event": "target_confirmed_release_agents", "target_index": 2, "policy_update_index": 221},
        {"event": "target_confirmed_release_agents", "target_index": 3, "policy_update_index": 500},
    ]
    curve = build_confirmed_return_curve(target_state_events=events, completed_policy_updates=500)
    points = dict(curve["confirmed_return_curve"])
    rendered = json.dumps(curve, sort_keys=True)
    expected_keys = [f"U{update}" for update in range(10, 501, 10)]
    checks = {
        "full_u10_to_u500_curve": list(points) == expected_keys,
        "unique_earliest_confirmation_only": points["U40"] == 2.0 and points["U50"] == 2.0,
        "u220_and_terminal_from_same_event_source": points["U220"] == 2.0 and points["U500"] == 4.0,
        "auc_u220_expected": dict(curve["confirmed_auc_by_horizon"])["U220"] == 399.0,
        "event_source_declared": curve["event_source"] == "target_confirmed_release_agents",
        "hidden_coordinates_not_consumed": curve["hidden_coordinates_consumed"] is False,
        "curve_payload_has_no_coordinates": "xyz" not in rendered.lower() and "estimate" not in rendered.lower(),
        "run_complete_through_u500": curve["complete_through_curve_horizon"] is True,
    }
    payload = {
        "schema": "md_qd_swarm_t32_c3_confirmed_return_curve_smoke_v1",
        "checks": checks,
        "curve_contract": {
            key: curve[key]
            for key in (
                "schema", "event_source", "event_fields_consumed", "hidden_coordinates_consumed",
                "unique_confirmation_rule", "curve_interval_updates", "curve_horizon_updates",
            )
        },
        "result": "pass" if all(checks.values()) else "fail",
        "claim_boundary": "CPU-only evaluator curve contract; no Isaac process, target manifest, C3 label, or performance claim.",
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["result"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
