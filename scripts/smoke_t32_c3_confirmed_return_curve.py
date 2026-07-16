"""CPU-only contract smoke for the evaluator-owned U10...U500 return curve."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from t32_confirmed_return_curve import build_confirmed_return_curve
import run_t32_c3_forced_return_label as forced_label


def _expect_curve_contract_failure(payload: dict) -> bool:
    try:
        forced_label._validate_label_confirmed_return_curves(payload)
    except forced_label.ForcedReturnError:
        return True
    return False


def _expect_metric_contract_failure(metrics: dict) -> bool:
    try:
        forced_label._validated_confirmed_return_curve(metrics, role="negative fixture")
    except forced_label.ForcedReturnError:
        return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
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
    partial = build_confirmed_return_curve(
        target_state_events=[
            {"event": "target_confirmed_release_agents", "target_index": 0, "policy_update_index": 10},
            {"event": "target_confirmed_release_agents", "target_index": 1, "policy_update_index": 50},
        ],
        completed_policy_updates=50,
    )
    rendered = json.dumps(curve, sort_keys=True)
    expected_keys = [f"U{update}" for update in range(10, 501, 10)]
    metrics = {
        "confirmed_return_curve": points,
        "confirmed_return_curve_contract": {
            key: curve[key]
            for key in (
                "schema", "event_source", "event_fields_consumed", "hidden_coordinates_consumed",
                "unique_confirmation_rule", "curve_interval_updates", "curve_horizon_updates",
                "completed_policy_updates", "complete_through_curve_horizon",
            )
        },
        "confirmed@U500": points["U500"],
    }
    candidate_binding = forced_label._validated_confirmed_return_curve(metrics, role="candidate")
    baseline_binding = forced_label._validated_confirmed_return_curve(metrics, role="baseline")
    label_curve_payload = {
        "observation_contract": forced_label.CONFIRMED_RETURN_CURVE_CONTRACT,
        "confirmed_return_curve": candidate_binding["curve"],
        "baseline_confirmed_return_curve": baseline_binding["curve"],
        "delta_confirmed_return_curve": {key: 0.0 for key in expected_keys},
        "confirmed_return_curve_contract": candidate_binding["contract"],
        "baseline_confirmed_return_curve_contract": baseline_binding["contract"],
        "confirmed_return_curve_sha256": candidate_binding["sha256"],
        "baseline_confirmed_return_curve_sha256": baseline_binding["sha256"],
    }
    forced_label._validate_label_confirmed_return_curves(label_curve_payload)
    # Production JSON is written with sorted keys.  Reloading must not make a
    # complete U10...U500 curve invalid merely because U100 precedes U20 in
    # lexical object order.
    sorted_metrics = json.loads(json.dumps(metrics, sort_keys=True))
    sorted_candidate_binding = forced_label._validated_confirmed_return_curve(
        sorted_metrics,
        role="sorted-json candidate",
    )
    sorted_label_curve_payload = json.loads(json.dumps(label_curve_payload, sort_keys=True))
    forced_label._validate_label_confirmed_return_curves(sorted_label_curve_payload)
    dropped_point = copy.deepcopy(label_curve_payload)
    dropped_point["confirmed_return_curve"].pop("U490")
    missing_terminal_summary = copy.deepcopy(metrics)
    missing_terminal_summary.pop("confirmed@U500")
    checks = {
        "full_u10_to_u500_curve": list(points) == expected_keys,
        "unique_earliest_confirmation_only": points["U40"] == 2.0 and points["U50"] == 2.0,
        "u220_and_terminal_from_same_event_source": points["U220"] == 2.0 and points["U500"] == 4.0,
        "auc_u220_expected": dict(curve["confirmed_auc_by_horizon"])["U220"] == 399.0,
        "event_source_declared": curve["event_source"] == "target_confirmed_release_agents",
        "hidden_coordinates_not_consumed": curve["hidden_coordinates_consumed"] is False,
        "curve_payload_has_no_coordinates": "xyz" not in rendered.lower() and "estimate" not in rendered.lower(),
        "run_complete_through_u500": curve["complete_through_curve_horizon"] is True,
        "prefix_preserves_observed_values_and_nulls_unobserved_horizons": (
            partial["confirmed_return_curve"]["U10"] == 1.0
            and partial["confirmed_return_curve"]["U50"] == 2.0
            and all(partial["confirmed_return_curve"][f"U{update}"] is None for update in range(60, 501, 10))
            and partial["confirmed_auc_by_horizon"]["U220"] is None
            and partial["confirmed_auc_by_horizon"]["U500"] is None
            and partial["complete_through_curve_horizon"] is False
            and partial["unobserved_horizon_encoding"] == "null"
        ),
        "prefix_points_mark_unobserved_horizons": (
            partial["confirmed_return_curve_points"][4] == {"policy_update": 50, "confirmed": 2.0, "observed": True}
            and partial["confirmed_return_curve_points"][5] == {"policy_update": 60, "confirmed": None, "observed": False}
        ),
        "sorted_json_metric_curve_is_accepted": (
            sorted_candidate_binding["curve"]["U500"] == points["U500"]
        ),
        "sorted_json_label_curves_are_accepted": True,
        "strict_label_retains_candidate_default_and_delta_curves": True,
        "strict_label_missing_intermediate_point_fails_closed": _expect_curve_contract_failure(dropped_point),
        "missing_u500_summary_fails_closed": _expect_metric_contract_failure(missing_terminal_summary),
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
    if args.output is not None:
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise ValueError(f"refusing to overwrite smoke result: {output}")
        output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["result"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
