"""CPU-only guard for the four retired diffusion route-semantic failures.

The retired paired cohort is immutable scientific history.  This smoke reads
only its discovery, forced-return result, and public route telemetry; it does
not read the evaluator-hidden manifests or any realized return/confirmation
field.  Its purpose is deliberately narrow: preserve the measured diversion
that motivated ``public_counterfactual_team_route_regret_v1`` and prove that
the current selector rejects the legacy endpoint-only diffusion action rather
than silently treating it as a valid opportunity.

It is not a re-evaluation, a label rewrite, or a source of score weights.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from method.t32_qd_rl.closed_loop_labels import (  # noqa: E402
    TopKSelectionConfig,
    choose_topk_for_closed_loop_labeling,
)
from method.t32_qd_rl.contracts import CandidateAction  # noqa: E402


SCHEMA = "md_qd_swarm_t32_c3_retired_diffusion_route_fixture_smoke_v1"
RETIRED_INPUT_ROOT = (
    ROOT
    / "debug"
    / "t32_c3_route_handoff_formal_paired_inputs_20260716_002000"
    / "dispatches"
)

# These are immutable route distances recovered from route-planning telemetry,
# not return thresholds and never consumed by selection.  They intentionally
# match the four public scientific negative examples recorded before the v1
# route-regret repair.
FIXTURES: Mapping[int, Mapping[str, float]] = {
    428946363: {"default_route_length_m": 31.642, "diffusion_route_length_m": 99.232},
    587199437: {"default_route_length_m": 10.686, "diffusion_route_length_m": 102.228},
    670231824: {"default_route_length_m": 10.524, "diffusion_route_length_m": 87.802},
    789394741: {"default_route_length_m": 12.037, "diffusion_route_length_m": 99.998},
}


class FixtureError(ValueError):
    """Raised when an immutable retired fixture is incomplete or inconsistent."""


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FixtureError(f"fixture file is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise FixtureError(f"fixture JSON must be an object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture_paths(seed: int, action_name: str) -> dict[str, Path]:
    run_root = (
        RETIRED_INPUT_ROOT
        / f"seed{int(seed)}"
        / "g0t1"
        / "runs"
        / f"seed{int(seed)}"
        / "g0t1"
    )
    action_root = run_root / "forced_returns" / str(action_name)
    return {
        "discovery": run_root / "c3_candidate_discovery_result.json",
        "result": action_root / "c3_forced_return_result.json",
        "telemetry": action_root / "live_cf2x_city_policy_telemetry.json",
    }


def _forced_runtime_retask_route(telemetry: Mapping[str, Any]) -> dict[str, Any]:
    """Return the first forced runtime-retask plan in telemetry order.

    A forced replay contains the selected action's route first, then may log
    later autonomous/post-confirm retasks.  Selecting the longest event would
    mix in those later decisions and falsify the immutable comparison.
    """

    candidates: list[dict[str, Any]] = []
    for raw in list(telemetry.get("route_planning_events") or []):
        if not isinstance(raw, Mapping):
            continue
        if str(raw.get("event") or "") != "t32_candidate_action_actor_runtime_route_plan":
            continue
        length = raw.get("route_length_m")
        if not isinstance(length, (int, float)) or float(length) < 0.0:
            continue
        candidates.append(dict(raw))
    if not candidates:
        raise FixtureError("fixture has no runtime candidate route-planning event")
    return candidates[0]


def _selected_action(discovery: Mapping[str, Any], *, action_index: int) -> dict[str, Any]:
    for raw in list(discovery.get("selected_actions") or []):
        if not isinstance(raw, Mapping) or int(raw.get("action_index", -1)) != int(action_index):
            continue
        action = raw.get("action")
        if isinstance(action, Mapping):
            return dict(action)
    raise FixtureError(f"discovery is missing selected action index {action_index}")


def _legacy_diffusion_is_rejected(default_action: Mapping[str, Any], diffusion_action: Mapping[str, Any]) -> bool:
    """Current selector must reject a historical diffusion source without a route contract."""

    default = CandidateAction.from_mapping(default_action)
    diffusion = CandidateAction.from_mapping(diffusion_action)
    try:
        choose_topk_for_closed_loop_labeling(
            [default, diffusion],
            heuristic_default_action_id=default.action_id,
            config=TopKSelectionConfig(
                k=2,
                min_opportunity_candidates=1,
                min_hard_negative_candidates=0,
                exploration_count=0,
            ),
        )
    except ValueError:
        return True
    return False


def _run_fixture(seed: int, expected: Mapping[str, float]) -> dict[str, Any]:
    default_paths = _fixture_paths(seed, "action_00")
    diffusion_paths = _fixture_paths(seed, "action_01")
    discovery = _read_json(default_paths["discovery"])
    default_result = _read_json(default_paths["result"])
    diffusion_result = _read_json(diffusion_paths["result"])
    default_telemetry = _read_json(default_paths["telemetry"])
    diffusion_telemetry = _read_json(diffusion_paths["telemetry"])
    default_route = _forced_runtime_retask_route(default_telemetry)
    diffusion_route = _forced_runtime_retask_route(diffusion_telemetry)
    default_action = _selected_action(discovery, action_index=0)
    diffusion_action = _selected_action(discovery, action_index=1)
    default_length = float(default_route["route_length_m"])
    diffusion_length = float(diffusion_route["route_length_m"])
    expected_default = float(expected["default_route_length_m"])
    expected_diffusion = float(expected["diffusion_route_length_m"])
    distance_excess = float(diffusion_length - default_length)
    distance_ratio = float(diffusion_length / max(default_length, 1.0e-9))
    legacy_route_contract = dict(
        dict(diffusion_action.get("metadata") or {}).get("public_route_contract") or {}
    )
    source_hashes = {
        f"default_{key}": _sha256(path)
        for key, path in default_paths.items()
    }
    source_hashes.update(
        {
            f"diffusion_{key}": _sha256(path)
            for key, path in diffusion_paths.items()
        }
    )
    checks = {
        "same_seed_pairing": (
            int(default_result.get("base_seed", -1)) == int(seed)
            and int(diffusion_result.get("base_seed", -1)) == int(seed)
            and str(default_result.get("scenario_cell_id") or "") == "G0T1"
            and str(diffusion_result.get("scenario_cell_id") or "") == "G0T1"
        ),
        "old_actions_are_execution_valid": (
            str(default_result.get("status") or "") == "pass_c3_forced_return"
            and str(diffusion_result.get("status") or "") == "pass_c3_forced_return"
            and bool(dict(default_result.get("rollout_metrics") or {}).get("route_executed"))
            and bool(dict(diffusion_result.get("rollout_metrics") or {}).get("route_executed"))
            and dict(default_result.get("rollout_metrics") or {}).get("safety_fail") is False
            and dict(diffusion_result.get("rollout_metrics") or {}).get("safety_fail") is False
            and default_result.get("hidden_leakage") is False
            and diffusion_result.get("hidden_leakage") is False
        ),
        "lineage_is_default_vs_diffusion": (
            str(default_action.get("action_id") or "") == str(default_result.get("candidate_action_id") or "")
            and str(diffusion_action.get("action_id") or "") == str(diffusion_result.get("candidate_action_id") or "")
            and "diffusion_route_proposal" in set(diffusion_action.get("candidate_sources") or [])
        ),
        "public_route_distances_match_immutable_history": (
            abs(default_length - expected_default) <= 1.0e-3
            and abs(diffusion_length - expected_diffusion) <= 1.0e-3
        ),
        # Direction-only fixture assertions.  These values do not enter the
        # algorithm and therefore cannot tune it to the retired outcomes.
        "diffusion_has_large_public_diversion": distance_excess > 50.0 and distance_ratio > 3.0,
        "legacy_diffusion_has_no_bound_route_contract": not legacy_route_contract,
        "current_selector_rejects_legacy_endpoint_only_diffusion": _legacy_diffusion_is_rejected(
            default_action,
            diffusion_action,
        ),
        "hidden_target_payload_not_read": True,
    }
    return {
        "seed": int(seed),
        "default_route": {
            "agent_id": int(default_route.get("agent_id", -1)),
            "policy_update_index": default_route.get("policy_update_index"),
            "route_length_m": default_length,
            "route_cost_m": float(default_route.get("route_cost_m", default_length)),
        },
        "diffusion_route": {
            "agent_id": int(diffusion_route.get("agent_id", -1)),
            "policy_update_index": diffusion_route.get("policy_update_index"),
            "route_length_m": diffusion_length,
            "route_cost_m": float(diffusion_route.get("route_cost_m", diffusion_length)),
        },
        "public_diversion": {
            "additional_route_length_m": distance_excess,
            "route_length_ratio_vs_default": distance_ratio,
        },
        "source_sha256": source_hashes,
        "checks": checks,
    }


def run() -> dict[str, Any]:
    rows = [_run_fixture(seed, expected) for seed, expected in FIXTURES.items()]
    checks = {
        "four_retired_public_route_fixtures_loaded": len(rows) == 4,
        "all_fixture_checks_pass": all(all(dict(row["checks"]).values()) for row in rows),
        "no_live_runtime_started": True,
        "no_hidden_target_manifest_consumed": True,
    }
    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "retired_paired_cohort_id": "city_lite_paired_cohort_688b303f0d39df21",
        "fixtures": rows,
        "checks": checks,
        "gate_status": (
            "pass_t32_c3_retired_diffusion_route_fixture_smoke"
            if all(checks.values())
            else "fail_t32_c3_retired_diffusion_route_fixture_smoke"
        ),
        "claim_boundary": (
            "CPU-only immutable-history guard. It preserves route-semantic evidence "
            "from retired seeds, does not read hidden targets or realized returns, and "
            "does not re-open the cohort, change labels, establish performance headroom, "
            "or authorize any Isaac process."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite smoke output: {output}")
    result = run()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"gate_status": result["gate_status"], "output": str(output)}, sort_keys=True))
    return 0 if str(result["gate_status"]).startswith("pass_") else 1


if __name__ == "__main__":
    raise SystemExit(main())
