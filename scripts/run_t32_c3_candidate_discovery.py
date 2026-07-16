"""Discover one C3 CandidateSet under actor-off control from a bound dispatch."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import t32_c3_dispatch_loader as dispatch_contract
from method.t32_qd_rl.closed_loop_labels import (
    TopKSelectionConfig,
    choose_topk_for_closed_loop_labeling,
    is_hard_negative_candidate,
    is_opportunity_candidate,
)
from method.t32_qd_rl.contracts import CandidateSet
from method.t32_qd_rl.public_route_regret import PUBLIC_ROUTE_REGRET_SCHEMA


SCHEMA = "md_qd_swarm_t32_c3_candidate_discovery_result_v1"
PARENT_SUPERVISION_SCHEMA = "md_qd_swarm_t32_c3_candidate_discovery_parent_supervision_v1"
FAMILY_LINEAGE_SCHEMA = "md_qd_swarm_t32_c3_opportunity_family_lineage_v1"
DEFAULT_ROLE = "heuristic_default"
F9_ROLE = "f9_hard_negative"
OPPORTUNITY_FAMILIES = ("diffusion_opportunity", "descriptor_opportunity")
GENERIC_OPPORTUNITY_ROLE = "runtime_opportunity"


class DiscoveryError(ValueError):
    """Raised when a discovery row cannot produce strict C3 candidates."""


FORBIDDEN_HIDDEN_TOKENS = (
    "hidden_target_xyz",
    "hidden_target_coordinates",
    "target_coordinate",
    "target_coordinates",
    "evaluator_hidden_targets",
)
FALSE_ONLY_AUDIT_FIELDS = frozenset({"f9_target_coordinates_used"})


def _assert_no_hidden_keys(value: Any, path: str = "$") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            lowered = str(key).lower()
            # This provenance bit proves that F9 did not consume target coordinates.
            # It is admissible only when explicitly false; a true/missing-equivalent
            # value remains fail-closed rather than bypassing the leakage boundary.
            if lowered in FALSE_ONLY_AUDIT_FIELDS:
                if item is not False:
                    raise DiscoveryError(f"F9 target-coordinate audit must be false at {path}.{key}")
                continue
            if any(token in lowered for token in FORBIDDEN_HIDDEN_TOKENS):
                raise DiscoveryError(f"hidden evaluator field leaked into CandidateSet at {path}.{key}")
            _assert_no_hidden_keys(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_no_hidden_keys(item, f"{path}[{index}]")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise DiscoveryError(f"refusing to overwrite immutable discovery artifact: {path}")
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _atomic_replace(path: Path, payload: dict[str, Any]) -> None:
    """Replace a runner payload only after its child exit is observed.

    The runner deliberately stops at ``payload_written_close_pending`` because
    Isaac can terminate immediately from ``SimulationApp.close``.  Its parent
    owns the only permitted transition to durable completion.  This helper is
    intentionally separate from ``_write``: command and result artifacts stay
    immutable, while these two live runner payloads have an explicit
    parent-owned finalization transition.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _read_json_object(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise DiscoveryError(f"missing {label}: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DiscoveryError(f"invalid {label}: {path}") from exc
    if not isinstance(value, dict):
        raise DiscoveryError(f"{label} must be a JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise DiscoveryError(f"missing source-bound file: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _promote_after_child_exit(
    *,
    output: Path,
    child_returncode: int,
    expected_policy_updates: int,
    runner_path: Path,
) -> dict[str, Any]:
    """Promote exactly one complete candidate-discovery child payload.

    This is transport finalization only.  It validates runner-written public
    payloads and the observed return code; it does not select a CandidateSet,
    read hidden target coordinates, or transform an execution failure into a
    discovery result.
    """

    if int(expected_policy_updates) < 10 or int(expected_policy_updates) > 500:
        raise DiscoveryError("candidate discovery horizon must be within U10...U500")
    gate_path = output / "gate_decision.json"
    status_path = output / "live_run_status.json"
    gate = _read_json_object(gate_path, label="candidate discovery gate decision")
    status = _read_json_object(status_path, label="candidate discovery live status")
    pending = (
        gate.get("live_run_state") == "payload_written_close_pending"
        and status.get("live_run_state") == "payload_written_close_pending"
    )
    checks = {
        "child_returncode_zero": int(child_returncode) == 0,
        "child_payload_was_pending": pending,
        "matrix_payload_complete": gate.get("gate_status") == "matrix_row_complete"
        and gate.get("matrix_row_execution_ok") is True
        and int(gate.get("policy_update_count", -1)) == int(expected_policy_updates)
        and int(gate.get("planned_policy_update_count", -1)) == int(expected_policy_updates),
        "hidden_policy_separation": gate.get("hidden_manifest_loaded_by_policy") is False
        and gate.get("hidden_manifest_loaded_by_evaluator_only") is True,
        "candidate_reports_present": isinstance(gate.get("candidate_action_decision_reports"), list),
        "runner_payload_has_no_error": not str(gate.get("error") or "").strip()
        and not str(gate.get("traceback") or "").strip(),
    }
    supervision = {
        "schema": PARENT_SUPERVISION_SCHEMA,
        "parent_entrypoint": _binding(Path(__file__)),
        "runner": _binding(runner_path),
        "expected_policy_updates": int(expected_policy_updates),
        "child_returncode": int(child_returncode),
        "child_exit_observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
        "finalization_owner": "parent_observed_child_exit",
        "target_coordinates_or_outcomes_consumed": False,
    }
    if not all(checks.values()):
        gate["candidate_discovery_parent_supervision"] = {**supervision, "result": "fail"}
        _atomic_replace(gate_path, gate)
        raise DiscoveryError("candidate discovery child exited without a complete promotable payload")
    completed_at = datetime.now(timezone.utc).isoformat()
    supervision.update({"result": "pass", "process_exit_ready_at_utc": completed_at})
    gate["candidate_discovery_parent_supervision"] = supervision
    gate["live_run_state"] = "process_exit_ready"
    gate["simulation_app_close_completed_at_utc"] = completed_at
    _atomic_replace(gate_path, gate)
    _atomic_replace(
        status_path,
        {
            "schema": str(status.get("schema") or "s4_s5_e8g_live_run_status_v1"),
            "live_run_state": "process_exit_ready",
            "progress_phase": "parent_observed_child_exit",
            "status_updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "run_started_at_utc": gate.get("run_started_at_utc"),
            "run_completed_at_utc": gate.get("run_completed_at_utc"),
            "simulation_app_close_completed_at_utc": completed_at,
            "run_wall_time_sec": gate.get("run_wall_time_sec"),
            "gate_status": gate.get("gate_status"),
            "matrix_row_execution_ok": bool(gate.get("matrix_row_execution_ok")),
            "live_method": gate.get("live_method"),
            "smoke_seed": int(gate.get("smoke_seed", -1)),
            "output_dir": str(output),
            "policy_update_count": int(gate.get("policy_update_count", 0) or 0),
            "planned_policy_update_count": int(gate.get("planned_policy_update_count", 0) or 0),
            "discovered_target_indices_so_far": [int(value) for value in (gate.get("discovered_target_indices") or [])],
            "confirmed_target_indices_so_far": [int(value) for value in (gate.get("confirmed_target_indices") or [])],
            "candidate_discovery_parent_supervision": supervision,
        },
    )
    return gate


def _replace_or_append(command: list[str], flag: str, value: str) -> list[str]:
    output = [str(item) for item in command]
    positions = [index for index, item in enumerate(output[:-1]) if item == flag]
    if positions:
        output[positions[-1] + 1] = str(value)
    else:
        output.extend([flag, str(value)])
    return output


def _job(manifest: dict[str, Any], job_id: str) -> dict[str, Any]:
    matches = [dict(row) for row in manifest.get("jobs") or [] if str(row.get("job_id")) == str(job_id)]
    if len(matches) != 1:
        raise DiscoveryError(f"dispatch has no unique job {job_id!r}")
    return matches[0]


def _command(manifest: dict[str, Any], job: dict[str, Any], output: Path) -> list[str]:
    runtime = dict(manifest["runtime"])
    checkpoints = dict(manifest["checkpoints"])
    budget = dict(manifest["budget"])
    control = dict(manifest["runtime_control_contract"])
    phase0 = dict(control["phase0_parameters"])
    inputs = dict(job["inputs"])
    python = str(dict(runtime["isaac_python"])["path"])
    runner = str(dict(runtime["e8g_runner"])["path"])
    scene_contract = str(dict(manifest["scene_contract"])["path"])
    public = str(dict(inputs["public_manifest"])["path"])
    hidden = str(dict(inputs["hidden_manifest_evaluator_only"])["path"])
    command = [
        python,
        runner,
        "--city-lite-c3-candidate-mode",
        "--city-lite-scene-contract", scene_contract,
        "--matrix-row-mode",
        "--live-method", "proposed_descriptor_conditioned_qd_rl",
        "--public-manifest", public,
        "--hidden-manifest", hidden,
        "--output-dir", str(output),
        "--smoke-seed", str(job["base_seed"]),
        "--device", str(runtime["device"]),
        "--policy-updates", str(budget["candidate_discovery_policy_updates"]),
        "--steps-per-update", str(budget["steps_per_update"]),
        "--settle-steps", "80",
        "--telemetry-stride-updates", "1",
        "--low-level-controller", str(control["low_level_controller"]),
        "--actor-command-residual-gain-m", "0.0",
        "--phase0-base-thrust-per-rotor-n", str(phase0["base_thrust_per_rotor_n"]),
        "--phase0-horizontal-max-speed-m-s", str(phase0["horizontal_max_speed_m_s"]),
        "--phase0-horizontal-position-to-velocity-gain",
        str(phase0["horizontal_position_to_velocity_gain"]),
        "--phase0-horizontal-velocity-gain", str(phase0["horizontal_velocity_gain"]),
        "--phase0-max-tilt-rad", str(phase0["max_tilt_rad"]),
        "--reset-public-start-pose-after-sim-reset",
        "--disable-static-presentation-drone-collisions",
        "--enable-proposed-neutral-public-sweep-base",
        "--enable-public-cell-route-planner",
        "--enable-t32-candidate-action-actor-route-starts",
        "--t32-candidate-action-selector", "actor_off",
        "--t32-candidate-action-runtime-selector", "actor_off",
        "--enable-t32-candidate-action-actor-post-confirm",
        "--t32-candidate-action-post-confirm-selector", "actor_off",
        "--t32-candidate-action-post-confirm-missing-actor-policy", "fail_closed",
        "--enable-t32-candidate-action-actor-runtime-retask",
        "--t32-candidate-action-runtime-period-updates", str(budget["runtime_period_updates"]),
        "--t32-candidate-action-runtime-min-age-updates", str(budget["runtime_min_age_updates"]),
        "--t32-candidate-action-runtime-age-source", "route_chain",
        "--t32-candidate-action-runtime-max-decisions", str(budget["runtime_max_decisions"]),
        "--t32-candidate-action-runtime-agent-cooldown-decisions",
        str(budget["runtime_agent_cooldown_decisions"]),
        "--t32-candidate-action-control-response-max-updates",
        str(budget["control_response_max_updates"]),
        "--t32-descriptor-cell-ranker-checkpoint",
        str(dict(checkpoints["descriptor_cell_ranker"])["path"]),
        "--t32-candidate-action-top-k-per-source", "8",
        "--t32-candidate-action-max-candidates", "128",
        "--t32-candidate-action-ranker-top-k-per-agent", "16",
    ]
    _assert_city_lite_c3_command(command, scene_contract=scene_contract)
    return command


def _assert_city_lite_c3_command(command: list[str], *, scene_contract: str) -> None:
    """Reject implicit full-City and legacy-gate execution before Isaac starts."""

    required = {
        "--city-lite-c3-candidate-mode",
        "--city-lite-scene-contract",
        "--actor-command-residual-gain-m",
        "--device",
        "--low-level-controller",
        "--reset-public-start-pose-after-sim-reset",
        "--disable-static-presentation-drone-collisions",
        "--enable-public-cell-route-planner",
    }
    if not required.issubset(command):
        raise DiscoveryError("City-Lite C3 command is missing an explicit runtime contract flag")
    if "--e8g-gate" in command or "--e8j-gate" in command:
        raise DiscoveryError("City-Lite C3 command may not load legacy E8G/E8J gates")
    if command[command.index("--city-lite-scene-contract") + 1] != scene_contract:
        raise DiscoveryError("City-Lite C3 command scene-contract binding drifted")
    if command[command.index("--actor-command-residual-gain-m") + 1] != "0.0":
        raise DiscoveryError("City-Lite C3 command must use zero actor residual")
    if not str(command[command.index("--device") + 1]).startswith("cuda:"):
        raise DiscoveryError("City-Lite C3 command must bind an explicit CUDA device")


def _context(row: dict[str, Any]) -> str:
    return str(row.get("t32_candidate_action_decision_context", row.get("decision_context", "")))


def _update(row: dict[str, Any]) -> int:
    return int(row.get("t32_candidate_action_decision_policy_update_index", row.get("decision_update_index", -999)))


def _is_opportunity_role(role: str) -> bool:
    return role in (*OPPORTUNITY_FAMILIES, GENERIC_OPPORTUNITY_ROLE)


def _family_contract(sampling: dict[str, Any]) -> tuple[tuple[str, frozenset[str]], ...]:
    """Return the fail-closed public source-to-family mapping for City-Lite."""

    if not bool(sampling.get("require_opportunity_family_lineage", False)):
        return ()
    raw = list(sampling.get("opportunity_family_roles") or [])
    contract: list[tuple[str, frozenset[str]]] = []
    for row in raw:
        if not isinstance(row, dict):
            raise DiscoveryError("opportunity family lineage row must be an object")
        role = str(row.get("role") or "")
        sources = frozenset(str(source) for source in row.get("required_sources") or [])
        if role not in OPPORTUNITY_FAMILIES or not sources:
            raise DiscoveryError("opportunity family lineage row is incomplete or unknown")
        contract.append((role, sources))
    if tuple(role for role, _ in contract) != OPPORTUNITY_FAMILIES:
        raise DiscoveryError("City-Lite opportunity family roles must be diffusion then descriptor")
    source_groups = tuple(
        frozenset(str(source) for source in group)
        for group in list(sampling.get("opportunity_source_groups") or [])
        if isinstance(group, list)
    )
    if tuple(sources for _, sources in contract) != source_groups:
        raise DiscoveryError("opportunity family lineage does not match the source-group selection contract")
    return tuple(contract)


def _family_lineage(
    *,
    action: Any,
    action_index: int,
    candidate_set: CandidateSet,
    contract: tuple[tuple[str, frozenset[str]], ...],
) -> dict[str, Any]:
    sources = frozenset(str(source) for source in action.candidate_sources)
    primary_source = str(getattr(action, "primary_source", "") or "")
    matches = [(role, required) for role, required in contract if primary_source in required]
    if primary_source not in sources or len(matches) != 1:
        raise DiscoveryError(
            f"action {action.action_id!r} has ambiguous or absent City-Lite opportunity family lineage"
        )
    role, required = matches[0]
    return {
        "schema": FAMILY_LINEAGE_SCHEMA,
        "role": role,
        "action_index": int(action_index),
        "candidate_action_id": str(action.action_id),
        "candidate_set_hash": candidate_set.candidate_set_hash,
        "public_state_hash": candidate_set.public_state_hash,
        "required_sources": sorted(required),
        "primary_source": primary_source,
        "matched_sources": [primary_source],
        "secondary_sources": sorted(sources.difference({primary_source})),
        "candidate_source_signature": sorted(sources),
        "public_cell_index": int(action.public_cell_index),
        "public_cell_xyz": [float(value) for value in action.public_cell_xyz],
    }


def _opportunity_diversity_audit(
    selected: list[dict[str, Any]],
    sampling: dict[str, Any],
) -> dict[str, Any]:
    """Expose the pre-outcome public diversity decision in the result artifact."""

    opportunity_rows = [
        dict(row)
        for row in selected
        if _is_opportunity_role(str(row.get("role") or ""))
    ]
    opportunities = [dict(row.get("action") or {}) for row in opportunity_rows]
    selected_default_action_id = next(
        (
            str(dict(row.get("action") or {}).get("action_id") or "")
            for row in selected
            if str(row.get("role") or "") == DEFAULT_ROLE
        ),
        "",
    )
    cells = [int(action.get("public_cell_index", -1)) for action in opportunities]
    signatures = [tuple(sorted(str(value) for value in action.get("candidate_sources") or [])) for action in opportunities]
    primary_sources = [str(action.get("primary_source") or "") for action in opportunities]
    xyz = [tuple(float(value) for value in list(action.get("public_cell_xyz") or [])[:3]) for action in opportunities]
    distances: list[float] = []
    for left in range(len(xyz)):
        for right in range(left + 1, len(xyz)):
            if len(xyz[left]) == 3 and len(xyz[right]) == 3:
                distances.append(sum((xyz[left][axis] - xyz[right][axis]) ** 2 for axis in range(3)) ** 0.5)
    required_cells = bool(sampling.get("require_distinct_opportunity_public_cells", False))
    required_signatures = bool(sampling.get("require_distinct_opportunity_source_signatures", False))
    required_role_exclusivity = bool(sampling.get("require_role_exclusive_candidates", False))
    minimum_distance = float(sampling.get("minimum_opportunity_endpoint_distance_m", 0.0) or 0.0)
    source_groups = [
        {str(source) for source in group}
        for group in list(sampling.get("opportunity_source_groups") or [])
        if isinstance(group, list)
    ]
    require_source_groups = bool(sampling.get("require_opportunity_source_group_coverage", False))
    family_contract = _family_contract(sampling)
    excluded_sources = {str(source) for source in list(sampling.get("opportunity_excluded_sources") or [])}
    start_limit = float(sampling.get("maximum_opportunity_candidate_start_distance_norm", 1.0))
    base_limit = float(sampling.get("maximum_opportunity_base_to_candidate_xy_norm", 1.0))
    minimum_gap = float(sampling.get("minimum_opportunity_heuristic_default_score_gap", -1.0))

    def feature(action: dict[str, Any], index: int) -> float | None:
        values = list(action.get("features") or action.get("candidate_feature") or [])
        if len(values) <= index:
            return None
        value = float(values[index])
        return value if math.isfinite(value) else None

    opportunity_source_sets = [{str(value) for value in action.get("candidate_sources") or []} for action in opportunities]
    route_rows: list[dict[str, Any]] = []
    for action in opportunities:
        sources = {str(value) for value in action.get("candidate_sources") or []}
        contract = dict(dict(action.get("metadata") or {}).get("public_route_contract") or {})
        route_rows.append(
            {
                "action_id": str(action.get("action_id") or ""),
                "diffusion_family": "diffusion_route_proposal" in sources,
                "route_contract_owner_source": str(
                    contract.get("route_contract_owner_source") or ""
                ),
                "public_route_contract_schema": contract.get("public_route_contract_schema"),
                "public_only": contract.get("public_only"),
                "evaluator_hidden_state_used": contract.get("evaluator_hidden_state_used"),
                "route_executable": contract.get("route_executable"),
                "endpoint_only_route_semantics": contract.get("endpoint_only_route_semantics"),
                "proposal_route_cells": list(contract.get("proposal_route_cells") or []),
                "source_sampled_route_cells": list(
                    contract.get("source_sampled_route_cells") or []
                ),
                "proposal_route_hash": str(contract.get("proposal_route_hash") or ""),
                "proposal_route_report_semantic": dict(
                    contract.get("proposal_route_report_semantic") or {}
                ),
                "proposal_route_mode": str(
                    dict(contract.get("proposal_route_report_semantic") or {}).get("route_mode")
                    or ""
                ),
                "route_length_m": contract.get("route_length_m"),
                "expected_travel_updates": contract.get("expected_travel_updates"),
                "counterfactual_default_action_id": str(
                    contract.get("counterfactual_default_action_id") or ""
                ),
                "counterfactual_default_team_route_hash": str(
                    contract.get("counterfactual_default_team_route_hash") or ""
                ),
                "abandoned_unobserved_route_debt_cells": dict(
                    contract.get("public_route_regret_components") or {}
                ).get("abandoned_unobserved_route_debt_cells"),
                "rejoin_route_length_m": contract.get("rejoin_route_length_m"),
                "candidate_team_overlap_cells": contract.get("candidate_team_overlap_cells"),
                "candidate_team_workload_imbalance_m": contract.get(
                    "candidate_team_workload_imbalance_m"
                ),
                "projected_team_unique_coverage_u220": contract.get(
                    "projected_team_unique_coverage_u220"
                ),
                "projected_team_unique_coverage_u500": contract.get(
                    "projected_team_unique_coverage_u500"
                ),
                "terminal_public_coverage_non_regression": contract.get(
                    "terminal_public_coverage_non_regression"
                ),
                "public_route_regret": contract.get("public_route_regret"),
            }
        )
    cost_rows = [
        {
            "action_id": str(action.get("action_id") or ""),
            "candidate_start_distance_norm": feature(action, 86),
            "base_to_candidate_xy_norm": feature(action, 88),
            "heuristic_default_score_gap": float(action.get("heuristic_default_score_gap", 0.0) or 0.0),
        }
        for action in opportunities
    ]
    checks = {
        "two_runtime_opportunities": len(opportunities) >= int(sampling["minimum_runtime_opportunity_candidates"]),
        "distinct_public_cells": not required_cells or len(cells) == len(set(cells)),
        "distinct_source_signatures": not required_signatures or len(signatures) == len(set(signatures)),
        "minimum_public_endpoint_distance": not distances or min(distances) >= minimum_distance,
        "role_exclusive": not required_role_exclusivity or all(
            not bool(action.get("hard_negative_candidate", False)) for action in opportunities
        ),
        "required_source_groups": not require_source_groups or (
            bool(source_groups)
            and all(any(group.intersection(sources) for sources in opportunity_source_sets) for group in source_groups)
        ),
        "excluded_sources_absent": all(not excluded_sources.intersection(sources) for sources in opportunity_source_sets),
        "public_cost_limits": all(
            row["candidate_start_distance_norm"] is not None
            and row["base_to_candidate_xy_norm"] is not None
            and float(row["candidate_start_distance_norm"]) <= start_limit
            and float(row["base_to_candidate_xy_norm"]) <= base_limit
            and float(row["heuristic_default_score_gap"]) >= minimum_gap
            for row in cost_rows
        ),
        "family_roles_complete": not family_contract
        or [str(row.get("role") or "") for row in opportunity_rows]
        == [role for role, _ in family_contract],
        "family_lineage_bound": not family_contract
        or all(
            dict(row.get("opportunity_family_lineage") or {}).get("role") == str(row.get("role") or "")
            for row in opportunity_rows
        ),
        "diffusion_public_route_contract_complete": all(
            not row["diffusion_family"]
            or (
                row["public_route_contract_schema"] == PUBLIC_ROUTE_REGRET_SCHEMA
                and row["public_only"] is True
                and row["evaluator_hidden_state_used"] is False
                and row["route_executable"] is True
                and row["endpoint_only_route_semantics"] is False
                and row["route_contract_owner_source"] == "diffusion_route_proposal"
                and row["proposal_route_mode"] == "diffusion_sampled_waypoints_stitched_on_public_graph"
                and bool(row["proposal_route_cells"])
                and bool(row["source_sampled_route_cells"])
                and bool(row["proposal_route_hash"])
                and bool(row["proposal_route_report_semantic"])
                and bool(row["counterfactual_default_action_id"])
                and row["counterfactual_default_action_id"] == selected_default_action_id
                and bool(row["counterfactual_default_team_route_hash"])
                and row["terminal_public_coverage_non_regression"] is True
            )
            for row in route_rows
        ),
    }
    return {
        "selection_policy": str(sampling.get("selection_policy") or "legacy_proxy_ranked_v1"),
        "opportunity_public_cell_indices": cells,
        "opportunity_source_signatures": [list(value) for value in signatures],
        "opportunity_primary_sources": primary_sources,
        "opportunity_family_roles": [str(row.get("role") or "") for row in opportunity_rows],
        "opportunity_family_lineage": [dict(row.get("opportunity_family_lineage") or {}) for row in opportunity_rows],
        "opportunity_endpoint_distances_m": distances,
        "required_distinct_public_cells": required_cells,
        "required_distinct_source_signatures": required_signatures,
        "required_role_exclusive_candidates": required_role_exclusivity,
        "minimum_opportunity_endpoint_distance_m": minimum_distance,
        "opportunity_source_groups": [sorted(group) for group in source_groups],
        "require_opportunity_source_group_coverage": require_source_groups,
        "opportunity_excluded_sources": sorted(excluded_sources),
        "public_cost_rows": cost_rows,
        "public_route_regret_rows": route_rows,
        "maximum_opportunity_candidate_start_distance_norm": start_limit,
        "maximum_opportunity_base_to_candidate_xy_norm": base_limit,
        "minimum_opportunity_heuristic_default_score_gap": minimum_gap,
        "checks": checks,
    }


def select_candidate_decision(
    reports: list[dict[str, Any]],
    sampling: dict[str, Any],
) -> tuple[dict[str, Any], CandidateSet, list[dict[str, Any]]]:
    family_contract = _family_contract(sampling)
    errors: list[str] = []
    ordered = sorted(
        [dict(row) for row in reports if isinstance(row, dict)],
        key=lambda row: (0 if _context(row) == "runtime_retask" else 1, _update(row)),
    )
    for report in ordered:
        context = _context(report)
        if context not in {"runtime_retask", "post_confirm"}:
            continue
        normalized = dict(report)
        normalized["decision_context"] = context
        normalized["decision_update_index"] = _update(report)
        try:
            _assert_no_hidden_keys(normalized.get("candidate_actions") or [])
            candidate_set = CandidateSet.from_decision_row(normalized)
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"{context}@{_update(report)}: {exc}")
            continue
        recorded_hash = str(report.get("candidate_set_hash") or "")
        if not recorded_hash or candidate_set.candidate_set_hash != recorded_hash:
            errors.append(f"{context}@{_update(report)}: candidate-set hash mismatch")
            continue
        if not candidate_set.public_state_hash:
            errors.append(f"{context}@{_update(report)}: missing public-state hash")
            continue
        config = TopKSelectionConfig(
            k=int(sampling["k"]),
            min_opportunity_candidates=int(sampling["minimum_runtime_opportunity_candidates"]),
            min_hard_negative_candidates=int(sampling["minimum_hard_negative_candidates"]),
            exploration_count=int(sampling.get("exploration_count", 0)),
            include_heuristic_default=bool(sampling["include_heuristic_default"]),
            allow_teacher_score_sampling=bool(sampling["teacher_score_sampling_allowed"]),
            require_distinct_opportunity_public_cells=bool(sampling.get("require_distinct_opportunity_public_cells", False)),
            require_distinct_opportunity_source_signatures=bool(sampling.get("require_distinct_opportunity_source_signatures", False)),
            minimum_opportunity_endpoint_distance_m=float(sampling.get("minimum_opportunity_endpoint_distance_m", 0.0) or 0.0),
            require_role_exclusive_candidates=bool(sampling.get("require_role_exclusive_candidates", False)),
            opportunity_source_groups=tuple(
                tuple(str(source) for source in group)
                for group in list(sampling.get("opportunity_source_groups") or [])
                if isinstance(group, list)
            ),
            require_opportunity_source_group_coverage=bool(sampling.get("require_opportunity_source_group_coverage", False)),
            require_opportunity_primary_source_group_coverage=bool(
                sampling.get("require_opportunity_primary_source_group_coverage", False)
            ),
            opportunity_excluded_sources=tuple(str(source) for source in list(sampling.get("opportunity_excluded_sources") or [])),
            opportunity_candidate_start_cost_weight=float(sampling.get("opportunity_candidate_start_cost_weight", 0.0)),
            opportunity_base_to_candidate_cost_weight=float(sampling.get("opportunity_base_to_candidate_cost_weight", 0.0)),
            maximum_opportunity_candidate_start_distance_norm=float(sampling.get("maximum_opportunity_candidate_start_distance_norm", 1.0)),
            maximum_opportunity_base_to_candidate_xy_norm=float(sampling.get("maximum_opportunity_base_to_candidate_xy_norm", 1.0)),
            minimum_opportunity_heuristic_default_score_gap=float(sampling.get("minimum_opportunity_heuristic_default_score_gap", -1.0)),
            random_seed=0,
        )
        try:
            chosen = choose_topk_for_closed_loop_labeling(
                candidate_set.candidates,
                heuristic_default_action_id=candidate_set.heuristic_default_action_id,
                config=config,
            )
        except ValueError as exc:
            errors.append(f"{context}@{_update(report)}: {exc}")
            continue
        chosen_ids = [item.action_id for item in chosen]
        def selection_role(item: Any) -> str:
            if item.action_id == candidate_set.heuristic_default_action_id:
                return DEFAULT_ROLE
            opportunity = is_opportunity_candidate(item)
            hard_negative = is_hard_negative_candidate(item)
            if hard_negative:
                return F9_ROLE
            if opportunity:
                if family_contract:
                    return str(_family_lineage(
                        action=item,
                        action_index=-1,
                        candidate_set=candidate_set,
                        contract=family_contract,
                    )["role"])
                return GENERIC_OPPORTUNITY_ROLE
            return "other"

        chosen_roles = [selection_role(item) for item in chosen]
        opportunity_count = sum(_is_opportunity_role(role) for role in chosen_roles)
        hard_negative_count = sum(role == F9_ROLE for role in chosen_roles)
        if (
            len(chosen) != int(sampling["k"])
            or not chosen_ids
            or chosen_ids[0] != candidate_set.heuristic_default_action_id
            or opportunity_count < int(sampling["minimum_runtime_opportunity_candidates"])
            or hard_negative_count < int(sampling["minimum_hard_negative_candidates"])
            or (family_contract and tuple(chosen_roles) != (DEFAULT_ROLE, *[role for role, _ in family_contract], F9_ROLE))
            or (
                not bool(sampling["teacher_score_sampling_allowed"])
                and any(item.teacher_score is not None for item in chosen)
            )
        ):
            errors.append(f"{context}@{_update(report)}: required default/opportunity/hard-negative slate absent")
            continue
        selected = []
        for ordinal, item in enumerate(chosen):
            role = chosen_roles[ordinal]
            row = {
                "action_index": ordinal,
                "role": role,
                "role_basis": (
                    "city_lite_public_source_family_lineage_v1"
                    if role in OPPORTUNITY_FAMILIES
                    else "public_candidate_sources_and_explicit_role_flags_v1"
                ),
                "action": item.to_dict(),
            }
            if role in OPPORTUNITY_FAMILIES:
                lineage = _family_lineage(
                    action=item,
                    action_index=ordinal,
                    candidate_set=candidate_set,
                    contract=family_contract,
                )
                if lineage["role"] != role:
                    raise DiscoveryError("selected City-Lite opportunity family lineage drifted")
                row["opportunity_family_lineage"] = lineage
            selected.append(row)
        diversity = _opportunity_diversity_audit(selected, sampling)
        if not all(bool(value) for value in dict(diversity["checks"]).values()):
            errors.append(f"{context}@{_update(report)}: required public opportunity diversity absent")
            continue
        return normalized, candidate_set, selected
    detail = "; ".join(errors[:8]) if errors else "no eligible post-confirm or runtime-retask decision report"
    raise DiscoveryError("no strict C3 runtime CandidateSet: " + detail)


def _assert_e8g_gate_allows_discovery(
    gate: dict[str, Any],
    control_contract: dict[str, Any] | None = None,
) -> None:
    """Prevent runner-written execution failures from becoming coverage claims."""
    status = str(gate.get("gate_status") or "").strip().lower()
    error = str(gate.get("error") or "").strip()
    traceback_text = str(gate.get("traceback") or "").strip()
    if status in {"", "fail", "error", "not_started"} or error or traceback_text:
        detail = error or (traceback_text.splitlines()[-1] if traceback_text else "missing successful E8g gate status")
        raise DiscoveryError(f"E8g execution gate failed ({status or 'missing'}): {detail}")
    supervision = dict(gate.get("candidate_discovery_parent_supervision") or {})
    supervision_checks = dict(supervision.get("checks") or {})
    if (
        gate.get("live_run_state") != "process_exit_ready"
        or supervision.get("schema") != PARENT_SUPERVISION_SCHEMA
        or supervision.get("result") != "pass"
        or supervision.get("finalization_owner") != "parent_observed_child_exit"
        or int(supervision.get("child_returncode", -1)) != 0
        or not supervision_checks
        or not all(value is True for value in supervision_checks.values())
        or supervision.get("target_coordinates_or_outcomes_consumed") is not False
    ):
        raise DiscoveryError("E8g discovery child lacks parent-observed durable completion")
    if control_contract is None:
        return
    expected = str(control_contract.get("low_level_controller") or "")
    presentation = dict(gate.get("presentation_drone_collision_isolation") or {})
    if (
        str(gate.get("low_level_controller_requested") or "") != expected
        or str(gate.get("low_level_controller_applied") or "") != expected
        or gate.get("low_level_controller_request_applied_match") is not True
    ):
        raise DiscoveryError("E8g execution gate failed: low-level controller contract was not applied")
    if (
        presentation.get("requested") is not True
        or presentation.get("applied") is not True
        or int(presentation.get("presentation_drone_count", -1))
        != int(control_contract.get("presentation_drone_count", -2))
        or int(presentation.get("collision_path_count", -1))
        != int(control_contract.get("presentation_collision_path_count", -2))
        or len(list(presentation.get("layout_collision_proxy_paths_modified") or []))
        != int(control_contract.get("layout_collision_proxy_paths_modified", -1))
        or bool(presentation.get("source_usd_modified"))
        != bool(control_contract.get("source_usd_modified"))
    ):
        raise DiscoveryError("E8g execution gate failed: presentation collision isolation contract was not applied")


def _selection_failure_class(error: Exception) -> str:
    """Keep data-integrity defects out of CandidateSet coverage conclusions."""

    message = str(error).lower()
    coverage_markers = (
        "required default/opportunity/hard-negative slate absent",
        "required opportunity source group absent",
        "no eligible post-confirm or runtime-retask decision report",
    )
    if any(marker in message for marker in coverage_markers):
        return "candidate_set_coverage_failure"
    return "execution_failure"


def validate_discovery_result(payload: dict[str, Any]) -> None:
    if payload.get("schema") != SCHEMA or payload.get("status") != "pass_c3_candidate_discovery":
        raise DiscoveryError("discovery result schema/status is not a pass")
    if payload.get("hidden_leakage") is not False or payload.get("route_lineage_required") is not True:
        raise DiscoveryError("discovery result violates leakage/lineage boundary")
    decision = dict(payload.get("decision") or {})
    candidate_set = CandidateSet.from_decision_row(dict(decision.get("candidate_set") or {}))
    if candidate_set.candidate_set_hash != str(decision.get("candidate_set_hash") or ""):
        raise DiscoveryError("discovery candidate-set hash is stale")
    selected = list(payload.get("selected_actions") or [])
    roles = [str(row.get("role")) for row in selected]
    if len(selected) != 4 or roles.count(DEFAULT_ROLE) != 1:
        raise DiscoveryError("discovery result lacks exactly four actions and one default")
    family_contract = dict(payload.get("opportunity_family_contract") or {})
    if family_contract.get("required") is True:
        expected_roles = [str(value) for value in family_contract.get("roles") or []]
        if expected_roles != list(OPPORTUNITY_FAMILIES) or roles != [DEFAULT_ROLE, *expected_roles, F9_ROLE]:
            raise DiscoveryError("City-Lite discovery result lacks the exact default/family/F9 role order")
        for ordinal, row in enumerate(selected[1:3], start=1):
            action = dict(row.get("action") or {})
            lineage = dict(row.get("opportunity_family_lineage") or {})
            if (
                lineage.get("schema") != FAMILY_LINEAGE_SCHEMA
                or lineage.get("role") != roles[ordinal]
                or int(lineage.get("action_index", -1)) != ordinal
                or lineage.get("candidate_action_id") != action.get("action_id")
                or lineage.get("candidate_set_hash") != candidate_set.candidate_set_hash
                or lineage.get("public_state_hash") != candidate_set.public_state_hash
                or lineage.get("public_cell_index") != action.get("public_cell_index")
                or lineage.get("primary_source") != action.get("primary_source")
                or list(lineage.get("candidate_source_signature") or [])
                != sorted(str(source) for source in action.get("candidate_sources") or [])
            ):
                raise DiscoveryError("City-Lite opportunity family lineage is missing or stale")
    elif roles.count(GENERIC_OPPORTUNITY_ROLE) < 2 or roles.count(F9_ROLE) < 1:
        raise DiscoveryError("discovery result lacks opportunity/hard-negative coverage")


def build_parser() -> argparse.ArgumentParser:
    """Return the executable CLI contract for source-bound dispatch builders."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True, type=Path)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--action-authorization", type=Path, default=None)
    parser.add_argument("--command-only", action="store_true")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    manifest_path = args.job_manifest.resolve()
    manifest = dispatch_contract.validate(manifest_path)
    job = _job(manifest, args.job_id)
    output = args.output_dir.resolve()
    if output != Path(str(job["output_dir"])).resolve():
        raise SystemExit("output directory differs from the immutable dispatch job")
    output.mkdir(parents=True, exist_ok=True)
    command = _command(manifest, job, output)
    plan = {
        "schema": "md_qd_swarm_t32_c3_candidate_discovery_plan_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dispatch_manifest": {
            "path": str(manifest_path),
            "sha256": _sha(manifest_path),
            "payload_sha256": str(manifest.get("payload_sha256") or ""),
        },
        "job_manifest_payload_sha256": str(manifest.get("payload_sha256") or ""),
        "entrypoint": {"path": str(Path(__file__).resolve()), "sha256": _sha(Path(__file__).resolve())},
        "job_id": str(job["job_id"]),
        "job": job,
        "e8g_command": command,
        "command_only": bool(args.command_only),
        "gate_status": (
            "pass_c3_candidate_discovery_command_only"
            if args.command_only else "constructed_c3_candidate_discovery_command"
        ),
        "isaac_started": False,
        "formal_claim_allowed": False,
    }
    command_only_plan_path = output / "c3_candidate_discovery_plan.json"
    execution_plan_path = output / "c3_candidate_discovery_execution_plan.json"
    if args.command_only:
        if args.action_authorization is not None:
            raise DiscoveryError("command-only discovery must not receive a live action authorization")
        _write(command_only_plan_path, plan)
    else:
        if not command_only_plan_path.is_file():
            raise DiscoveryError("actual discovery requires the immutable command-only plan")
        command_only_plan = json.loads(command_only_plan_path.read_text(encoding="utf-8-sig"))
        if (
            command_only_plan.get("command_only") is not True
            or command_only_plan.get("gate_status") != "pass_c3_candidate_discovery_command_only"
            or str(command_only_plan.get("job_manifest_payload_sha256") or "")
            != str(manifest.get("payload_sha256") or "")
            or str(command_only_plan.get("job_id") or "") != str(job["job_id"])
            or list(command_only_plan.get("e8g_command") or []) != command
            or str(dict(command_only_plan.get("entrypoint") or {}).get("sha256") or "")
            != _sha(Path(__file__).resolve())
        ):
            raise DiscoveryError("command-only plan is stale or differs from the executable discovery contract")
        if args.action_authorization is None:
            raise DiscoveryError("actual discovery requires a same-contract one-action authorization")
        authorization_path = args.action_authorization.resolve()
        authorization = dispatch_contract.validate_action_authorization(
            authorization_path,
            manifest_path=manifest_path,
            manifest=manifest,
            job=job,
            action_kind="candidate_discovery",
            action_index=None,
            output_dir=output,
            entrypoint=Path(__file__).resolve(),
        )
        consumption = dispatch_contract.consume_action_authorization(
            authorization,
            authorization_path=authorization_path,
            output_dir=output,
        )
        plan["action_authorization"] = {"path": str(authorization_path), "sha256": _sha(authorization_path)}
        plan["authorization_consumption"] = consumption
        plan["command_only_smoke"] = {
            "path": str(command_only_plan_path),
            "sha256": _sha(command_only_plan_path),
        }
        _write(execution_plan_path, plan)
    if args.command_only:
        print(json.dumps(plan, sort_keys=True))
        return 0
    completed = subprocess.run(command, cwd=ROOT)
    gate_path = output / "gate_decision.json"
    failure_class = "execution_failure"
    try:
        if completed.returncode != 0:
            failure_class = "execution_failure"
            raise DiscoveryError(f"E8g discovery returned {completed.returncode}")
        if not gate_path.is_file():
            failure_class = "execution_failure"
            raise DiscoveryError("E8g discovery did not write gate_decision.json")
        gate = _promote_after_child_exit(
            output=output,
            child_returncode=int(completed.returncode),
            expected_policy_updates=int(dict(manifest["budget"])["candidate_discovery_policy_updates"]),
            runner_path=Path(str(dict(manifest["runtime"])["e8g_runner"]["path"])),
        )
        _assert_e8g_gate_allows_discovery(gate, dict(manifest["runtime_control_contract"]))
        failure_class = "candidate_set_coverage_failure"
        report, candidate_set, selected = select_candidate_decision(
            list(gate.get("candidate_action_decision_reports") or []),
            dict(manifest["candidate_sampling"]),
        )
        decision_context = _context(report)
        decision_update = _update(report)
        result = {
            "schema": SCHEMA,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": "pass_c3_candidate_discovery",
            "execution_returncode": int(completed.returncode),
            "dispatch_manifest": {"path": str(manifest_path), "sha256": _sha(manifest_path)},
            "source_plan": {"path": str(execution_plan_path), "sha256": _sha(execution_plan_path)},
            "source_gate": {"path": str(gate_path), "sha256": _sha(gate_path)},
            "job_id": str(job["job_id"]),
            "layout_id": str(job["layout_id"]),
            "base_seed": int(job["base_seed"]),
            "scenario_cell_id": str(job["scenario_cell_id"]),
            "decision": {
                "context": decision_context,
                "update_index": decision_update,
                "public_state_hash": candidate_set.public_state_hash,
                "candidate_set_hash": candidate_set.candidate_set_hash,
                "candidate_set": candidate_set.to_dict(),
            },
            "selected_actions": selected,
            "opportunity_family_contract": {
                "schema": FAMILY_LINEAGE_SCHEMA,
                "required": bool(_family_contract(dict(manifest["candidate_sampling"]))),
                "roles": [role for role, _ in _family_contract(dict(manifest["candidate_sampling"]))],
            },
            "opportunity_selection_audit": _opportunity_diversity_audit(selected, dict(manifest["candidate_sampling"])),
            "hidden_leakage": False,
            "route_lineage_required": True,
            "snapshot_clone": False,
            "replay_mode": "replay_from_episode_start",
            "formal_claim_allowed": False,
        }
        validate_discovery_result(result)
    except (DiscoveryError, KeyError, TypeError, ValueError) as exc:
        if failure_class == "candidate_set_coverage_failure":
            failure_class = _selection_failure_class(exc)
        result = {
            "schema": SCHEMA,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": "fail_c3_candidate_discovery",
            "execution_returncode": int(completed.returncode),
            "error": str(exc),
            "failure_class": failure_class,
            "job_id": str(job["job_id"]),
            "hidden_leakage": False,
            "formal_claim_allowed": False,
        }
    _write(output / "c3_candidate_discovery_result.json", result)
    return 0 if result["status"].startswith("pass_") else 1


if __name__ == "__main__":
    raise SystemExit(main())
