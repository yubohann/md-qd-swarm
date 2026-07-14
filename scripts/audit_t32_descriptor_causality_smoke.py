"""Audit a G1T0 same-initial-public-state descriptor-causality smoke.

The audit deliberately proves a narrow intervention: each token starts from an
identical public decision state and public candidate slate. It does not claim
an exact simulator snapshot clone after the selected action changes state.
"""

from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from build_t32_descriptor_static_binding_job_manifest_v2 import directory_tree_record
from t32_descriptor_causality_smoke_contract_v2 import (
    FORMAL_CAUSALITY_REQUIRED_CONTROLS,
    require_smoke_v2_manifest_shape,
    verify_smoke_v2_runtime_code_hashes,
)
from t32_descriptor_causality_contract import (
    NON_QUALITY_REALIZED_DESCRIPTOR_INDICES,
    REPO_ROOT,
    SMOKE_GATE_SCHEMA,
    ContractError,
    file_sha256,
    hash_json,
    load_json,
    verify_artifact_records,
    write_json,
)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from method.t32_qd_rl.contracts import CandidateAction  # noqa: E402


REQUIRED_GATE_CHECKS = (
    "hidden_manifest_loaded_by_policy_false",
    "public_manifest_has_no_targets",
    "broadcast_no_pre_detection_hidden_coordinate_leak",
    "out_of_bounds_count_zero",
    "contact_hard_fail_false",
    "trajectory_segment_collision_count_zero",
    "trajectory_guard_enabled",
    "live_loop_complete",
)
REQUIRED_FALSE_FIELDS = (
    "policy_receives_hidden_target_coordinates",
    "policy_receives_pre_detection_hidden_target_coordinates",
    "live_descriptor_target_coordinates_used",
    "f9_target_coordinates_used",
    "candidate_action_policy_may_load_teacher_scores",
)


def _has_nonempty_selected_route_cells(value: Any) -> bool:
    """Validate the authoritative live route list, not an invented count key."""

    return isinstance(value, list) and bool(value)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    parser.add_argument("--output", default="")
    return parser.parse_args(argv)


def _float_list(value: object, field: str, errors: list[str]) -> list[float]:
    if not isinstance(value, list) or len(value) != 8:
        errors.append(f"{field}_must_be_length_8_list")
        return []
    try:
        numbers = [float(item) for item in value]
    except (TypeError, ValueError):
        errors.append(f"{field}_contains_non_numeric_value")
        return []
    if not all(math.isfinite(item) for item in numbers):
        errors.append(f"{field}_contains_non_finite_value")
    return numbers


def _same_vector(left: list[float], right: list[float], tolerance: float = 1.0e-8) -> bool:
    return len(left) == len(right) and all(abs(a - b) <= tolerance for a, b in zip(left, right))


def _int_value(value: object, field: str, errors: list[str], default: int = -1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        errors.append(f"{field}_must_be_integer")
        return default


def _public_candidate_slate_hash(contract: dict[str, Any], errors: list[str]) -> str:
    candidates = contract.get("candidate_actions")
    if not isinstance(candidates, list) or not candidates:
        errors.append("candidate_set_contract_missing_candidate_actions")
        return ""
    public_candidates: list[dict[str, Any]] = []
    for index, raw in enumerate(candidates):
        if not isinstance(raw, dict):
            errors.append(f"candidate_{index}_not_object")
            continue
        try:
            public_candidates.append(CandidateAction.from_mapping(raw).public_hash_payload())
        except (TypeError, ValueError) as exc:
            errors.append(f"candidate_{index}_invalid:{exc}")
    if len(public_candidates) != len(candidates):
        return ""
    payload = {
        "schema": "md_qd_swarm_t32_public_candidate_slate_v1",
        "public_state_hash": str(contract.get("public_state_hash") or ""),
        "decision_context": str(contract.get("decision_context") or ""),
        "heuristic_default_action_id": str(contract.get("heuristic_default_action_id") or ""),
        "candidates": public_candidates,
    }
    if not payload["public_state_hash"] or not payload["decision_context"] or not payload["heuristic_default_action_id"]:
        errors.append("candidate_set_contract_missing_public_binding")
        return ""
    return hash_json(payload)


def _candidate_leakage_errors(contract: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    candidates = contract.get("candidate_actions")
    if not isinstance(candidates, list):
        return ["candidate_set_contract_missing_candidate_actions"]
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, dict):
            errors.append(f"candidate_{index}_not_object")
            continue
        if candidate.get("teacher_score") is not None:
            errors.append(f"candidate_{index}_teacher_score_present")
        metadata = candidate.get("metadata")
        if isinstance(metadata, dict) and bool(metadata.get("f9_target_coordinates_used")):
            errors.append(f"candidate_{index}_f9_target_coordinates_used")
        if bool(candidate.get("f9_target_coordinates_used")):
            errors.append(f"candidate_{index}_top_level_f9_target_coordinates_used")
    return errors


def _find_single(path: Path, filename: str, errors: list[str]) -> Path | None:
    matches = sorted(path.rglob(filename))
    if len(matches) != 1:
        errors.append(f"expected_one_{filename}_found_{len(matches)}")
        return None
    return matches[0]


def _find_single_matrix_row_gate(path: Path, errors: list[str]) -> Path | None:
    matches = sorted(path.rglob("gate_decision.json"))
    row_gates: list[Path] = []
    for match in matches:
        try:
            gate = load_json(match)
        except ContractError as exc:
            errors.append(f"unreadable_gate_decision:{match}:{exc}")
            continue
        if str(gate.get("gate_status") or "") == "matrix_row_complete":
            row_gates.append(match)
    if len(row_gates) != 1:
        errors.append(
            f"expected_one_matrix_row_gate_found_{len(row_gates)}_among_{len(matches)}_gate_decisions"
        )
        return None
    return row_gates[0]


def _parse_row(manifest_path: Path, manifest_hash: str, manifest: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    job_dir = Path(job["output_dir"])
    record_path = job_dir / "job_execution_record.json"
    if not record_path.is_file():
        errors.append("missing_job_execution_record")
        return {"job_id": job["job_id"], "seed": job["seed"], "token": job["descriptor_token_index"], "errors": errors}
    record = load_json(record_path)
    if str(record.get("job_manifest_path")) != str(manifest_path):
        errors.append("job_execution_record_manifest_path_mismatch")
    if str(record.get("job_manifest_sha256") or "").lower() != manifest_hash.lower():
        errors.append("job_execution_record_manifest_hash_mismatch")
    if record.get("runtime_code_sha256") != manifest.get("runtime_code_sha256"):
        errors.append("job_execution_record_code_hash_mismatch")
    record_returncode = _int_value(record.get("returncode", -1), "job_execution_record.returncode", errors)
    if str(record.get("status")) != "completed" or record_returncode != 0:
        errors.append("execution_failure_or_incomplete")
    if bool(record.get("runtime_retask_enabled")):
        errors.append("job_execution_record_runtime_retask_enabled")

    contract_path = _find_single(job_dir, "candidate_actor_contract_manifest.json", errors)
    gate_path = _find_single_matrix_row_gate(job_dir, errors)
    if contract_path is None or gate_path is None:
        return {"job_id": job["job_id"], "seed": job["seed"], "token": job["descriptor_token_index"], "errors": errors}
    contract_manifest = load_json(contract_path)
    if str(contract_manifest.get("schema") or "") != "md_qd_swarm_t32_descriptor_activation_row_contract_v1":
        errors.append("candidate_contract_schema_not_current_descriptor_activation_adapter")
    if str(contract_manifest.get("execution_backend") or "") != "direct_manifest_bound_e8g_row_adapter_v1":
        errors.append("candidate_contract_execution_backend_not_current")
    if contract_manifest.get("legacy_e9_matrix_runner_used") is not False:
        errors.append("candidate_contract_legacy_e9_not_explicitly_false")
    if contract_manifest.get("current_train_side_activation_contract_compatible") is not True:
        errors.append("candidate_contract_current_activation_compatibility_not_true")
    if contract_manifest.get("paper_main_table_permission") is not False:
        errors.append("candidate_contract_paper_permission_not_false")
    if contract_manifest.get("formal_descriptor_causality_established") is not False:
        errors.append("candidate_contract_formal_causality_not_false")
    selectors = list(contract_manifest.get("selectors") or [])
    if selectors != ["actor_on"]:
        errors.append("candidate_contract_not_actor_on_only")
    contract_seeds = [
        _int_value(item, "candidate_contract.seed", errors) for item in contract_manifest.get("seeds") or []
    ]
    if contract_seeds != [int(job["seed"])]:
        errors.append("candidate_contract_seed_binding_mismatch")
    expected_target_root = str(Path(manifest["input_artifacts"]["target_manifest_index"]["path"]).parent)
    if str(contract_manifest.get("target_manifest_root") or "") != expected_target_root:
        errors.append("candidate_contract_target_manifest_binding_mismatch")

    gate = load_json(gate_path)
    if str(gate.get("gate_status")) != "matrix_row_complete" or not bool(gate.get("matrix_row_execution_ok")):
        errors.append("live_gate_not_matrix_row_complete")
    if str(gate.get("live_descriptor_mode_effective")) != "token_index":
        errors.append("live_descriptor_mode_not_token_index")
    if _int_value(
        gate.get("live_descriptor_selected_pool_index", -999),
        "live_descriptor_selected_pool_index",
        errors,
        default=-999,
    ) != int(job["descriptor_token_index"]):
        errors.append("live_descriptor_token_index_mismatch")
    if str(gate.get("decision_context") or "") != "initial_route_start":
        errors.append("gate_initial_decision_context_missing")
    if _int_value(gate.get("retask_actor_decision_count", 0), "retask_actor_decision_count", errors, default=1) != 0:
        errors.append("g1t0_runtime_retask_observed")
    if _int_value(gate.get("post_confirm_actor_decision_count", 0), "post_confirm_actor_decision_count", errors, default=1) != 0:
        errors.append("g1t0_post_confirm_actor_observed")

    for field in REQUIRED_FALSE_FIELDS:
        if field not in gate:
            errors.append(f"missing_leakage_field:{field}")
        elif bool(gate.get(field)):
            errors.append(f"leakage_field_true:{field}")
    gate_checks = gate.get("gate_checks")
    if not isinstance(gate_checks, dict):
        errors.append("missing_gate_checks")
    else:
        for check in REQUIRED_GATE_CHECKS:
            if gate_checks.get(check) is not True:
                errors.append(f"gate_check_not_true:{check}")

    contract = gate.get("candidate_set_contract")
    if not isinstance(contract, dict):
        errors.append("missing_candidate_set_contract")
        contract = {}
    descriptor = _float_list(gate.get("actor_input_descriptor"), "actor_input_descriptor", errors)
    desired_descriptor = _float_list(gate.get("desired_descriptor"), "desired_descriptor", errors)
    contract_descriptor = _float_list(contract.get("desc_prime"), "candidate_set_contract.desc_prime", errors)
    if descriptor and desired_descriptor and not _same_vector(descriptor, desired_descriptor):
        errors.append("desired_descriptor_differs_from_actor_input")
    if descriptor and contract_descriptor and not _same_vector(descriptor, contract_descriptor):
        errors.append("candidate_set_descriptor_differs_from_actor_input")
    descriptor_hash = str(gate.get("live_descriptor_selected_hash") or "")
    if not descriptor_hash:
        errors.append("missing_live_descriptor_selected_hash")
    if not str(gate.get("desc_prime_hash") or ""):
        errors.append("missing_desc_prime_hash")

    trace = gate.get("decision_trace")
    if not isinstance(trace, list):
        errors.append("missing_decision_trace")
        trace = []
    anchor_steps = []
    for step in trace:
        if isinstance(step, dict) and _int_value(
            step.get("decision_update_index", -999), "decision_trace.decision_update_index", errors, default=-999
        ) == -1:
            anchor_steps.append(step)
    if len(anchor_steps) != 1:
        errors.append(f"expected_one_anchor_trace_step_found_{len(anchor_steps)}")
        anchor: dict[str, Any] = {}
    else:
        anchor = anchor_steps[0]
        if str(anchor.get("selector") or "") != "actor_on":
            errors.append("anchor_selector_not_actor_on")
        if not str(anchor.get("route_hash") or "") or not str(anchor.get("executed_route_hash") or ""):
            errors.append("anchor_route_execution_hash_missing")
        if str(anchor.get("public_state_hash") or "") != str(gate.get("public_state_hash") or ""):
            errors.append("anchor_public_state_hash_mismatch")
        if str(anchor.get("candidate_set_hash") or "") != str(contract.get("candidate_set_hash") or ""):
            errors.append("anchor_candidate_set_hash_mismatch")

    public_slate_hash = _public_candidate_slate_hash(contract, errors)
    errors.extend(_candidate_leakage_errors(contract))
    if _int_value(gate.get("actor_decision_count", 0), "actor_decision_count", errors, default=0) <= 0:
        errors.append("actor_authority_field_invalid:actor_decision_count")
    # The live contract emits the actual public route-cell list.  The old
    # auditor looked for a non-existent derived ``*_count`` key and therefore
    # false-failed every otherwise complete row.  Count the authoritative list
    # without weakening the non-empty route requirement.
    selected_route_cells = gate.get("candidate_action_selected_route_cells")
    if not _has_nonempty_selected_route_cells(selected_route_cells):
        errors.append("actor_authority_field_invalid:candidate_action_selected_route_cells")
    for field in ("actor_selected_agent_id", "actor_selected_public_cell_index"):
        if _int_value(gate.get(field, -1), field, errors, default=-1) < 0:
            errors.append(f"actor_authority_field_invalid:{field}")
    if _int_value(gate.get("heuristic_direct_override_count", 0), "heuristic_direct_override_count", errors, default=1) != 0:
        errors.append("heuristic_direct_override_observed")
    for field in (
        "route_executed_from_actor_selected_candidate",
        "physical_control_handoff_applied",
        "physical_control_response_observed",
    ):
        if gate.get(field) is not True:
            errors.append(f"authority_lineage_not_true:{field}")

    realized = _float_list(gate.get("realized_descriptor"), "realized_descriptor", errors)
    non_quality = [realized[index] for index in NON_QUALITY_REALIZED_DESCRIPTOR_INDICES] if realized else []
    return {
        "job_id": str(job["job_id"]),
        "seed": int(job["seed"]),
        "token": int(job["descriptor_token_index"]),
        "job_dir": str(job_dir),
        "gate_path": str(gate_path),
        "candidate_contract_path": str(contract_path),
        "errors": errors,
        "public_state_hash": str(gate.get("public_state_hash") or ""),
        "candidate_set_hash": str(contract.get("candidate_set_hash") or ""),
        "public_candidate_slate_hash": public_slate_hash,
        "decision_context": str(contract.get("decision_context") or ""),
        "heuristic_default_action_id": str(contract.get("heuristic_default_action_id") or ""),
        "descriptor_hash": descriptor_hash,
        "desc_prime_hash": str(gate.get("desc_prime_hash") or ""),
        "descriptor": descriptor,
        "selected_action_id": str(anchor.get("selected_action_id") or ""),
        "route_hash": str(anchor.get("route_hash") or ""),
        "executed_route_hash": str(anchor.get("executed_route_hash") or ""),
        "non_quality_realized_descriptor": non_quality,
        "quality_report_only": gate.get("quality"),
        "targets_confirmed_report_only": gate.get("targets_confirmed"),
    }


def _max_pairwise_l2(values: list[list[float]]) -> float:
    maximum = 0.0
    for index, left in enumerate(values):
        for right in values[index + 1 :]:
            if len(left) != len(right):
                continue
            maximum = max(maximum, math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right))))
    return maximum


def audit_manifest(manifest_path: Path, output_path: Path | None = None) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    manifest = load_json(manifest_path)
    require_smoke_v2_manifest_shape(manifest)
    verify_smoke_v2_runtime_code_hashes(manifest.get("runtime_code_sha256"))
    verify_artifact_records(manifest.get("input_artifacts"))
    target_tree = (manifest.get("input_artifacts") or {}).get("target_manifest_tree")
    if not isinstance(target_tree, dict):
        raise ContractError("Descriptor smoke JobManifest lacks target-manifest-tree provenance")
    if directory_tree_record(Path(str(target_tree.get("path") or ""))) != target_tree:
        raise ContractError("Descriptor smoke target-manifest tree is stale")
    manifest_hash = file_sha256(manifest_path)
    rows = [_parse_row(manifest_path, manifest_hash, manifest, job) for job in manifest["jobs"]]

    blocks: list[dict[str, Any]] = []
    block_errors: list[str] = []
    threshold = float(manifest["outcome_contract"]["minimum_non_quality_response_l2"])
    for seed in manifest["seeds"]:
        items = sorted((row for row in rows if int(row["seed"]) == int(seed)), key=lambda row: row["token"])
        errors: list[str] = []
        if len(items) != len(manifest["descriptor_intervention"]["token_indices"]):
            errors.append("missing_or_duplicate_token_rows")
        token_set = {int(row["token"]) for row in items}
        if token_set != set(manifest["descriptor_intervention"]["token_indices"]):
            errors.append("token_set_mismatch")
        for field in ("public_state_hash", "public_candidate_slate_hash", "decision_context", "heuristic_default_action_id"):
            values = {str(row.get(field) or "") for row in items}
            if len(values) != 1 or "" in values:
                errors.append(f"same_initial_public_state_failure:{field}")
        descriptor_hashes = {str(row.get("descriptor_hash") or "") for row in items}
        if len(descriptor_hashes) != len(items) or "" in descriptor_hashes:
            errors.append("descriptor_token_not_distinct_within_seed")
        candidate_set_hashes = {str(row.get("candidate_set_hash") or "") for row in items}
        if len(candidate_set_hashes) != len(items) or "" in candidate_set_hashes:
            errors.append("descriptor_aware_candidate_set_hash_not_distinct")
        action_response = len({str(row.get("selected_action_id") or "") for row in items}) > 1
        route_response = len({str(row.get("route_hash") or "") for row in items}) > 1
        non_quality_l2 = _max_pairwise_l2(
            [list(row.get("non_quality_realized_descriptor") or []) for row in items]
        )
        non_quality_response = non_quality_l2 > threshold
        response_observed = bool(action_response or route_response or non_quality_response)
        blocks.append(
            {
                "seed": int(seed),
                "row_count": len(items),
                "public_state_hash": items[0].get("public_state_hash") if items else "",
                "public_candidate_slate_hash": items[0].get("public_candidate_slate_hash") if items else "",
                "action_response_observed": action_response,
                "route_response_observed": route_response,
                "non_quality_response_l2": non_quality_l2,
                "non_quality_response_observed": non_quality_response,
                "response_observed": response_observed,
                "errors": errors,
            }
        )
        block_errors.extend(f"seed_{seed}:{error}" for error in errors)

    descriptor_token_consistency_errors: list[str] = []
    for token in manifest["descriptor_intervention"]["token_indices"]:
        token_rows = [row for row in rows if int(row["token"]) == int(token)]
        values = {str(row.get("descriptor_hash") or "") for row in token_rows}
        if len(values) != 1 or "" in values:
            descriptor_token_consistency_errors.append(f"token_{token}:descriptor_not_fixed_across_seeds")

    row_errors = [f"{row['job_id']}:{error}" for row in rows for error in row.get("errors") or []]
    response_blocks = sum(1 for block in blocks if bool(block["response_observed"]))
    required_response_blocks = math.ceil(
        float(manifest["outcome_contract"]["minimum_seed_response_fraction"]) * len(blocks)
    )
    structural_pass = not row_errors and not block_errors and not descriptor_token_consistency_errors
    response_pass = response_blocks >= required_response_blocks
    passed = bool(structural_pass and response_pass)
    failures = row_errors + block_errors + descriptor_token_consistency_errors
    if not response_pass:
        failures.append(
            f"insufficient_non_quality_or_behavior_response:{response_blocks}/{len(blocks)}<required_{required_response_blocks}"
        )
    gate = {
        "schema": SMOKE_GATE_SCHEMA,
        "created_at_utc": _timestamp(),
        "job_manifest_path": str(manifest_path),
        "job_manifest_sha256": manifest_hash,
        "runtime_code_sha256": manifest["runtime_code_sha256"],
        "scenario_cell": "G1T0",
        "evidence_scope": "train_innerdev_g1t0_descriptor_causality_smoke_only",
        "gate_status": (
            "pass_train_side_descriptor_causality_smoke_activation"
            if passed
            else "fail_or_incomplete_descriptor_causality_smoke"
        ),
        "passed": passed,
        "same_initial_public_state_verified": structural_pass,
        "same_public_candidate_slate_verified": structural_pass,
        "descriptor_token_fixed_across_seeds": not descriptor_token_consistency_errors,
        "response_blocks": response_blocks,
        "required_response_blocks": required_response_blocks,
        "quality_is_not_a_pass_criterion": True,
        "learned_checkpoint_activation_probe_only": True,
        "policy_independent_descriptor_controllability_established": False,
        "formal_causality_required_controls": list(FORMAL_CAUSALITY_REQUIRED_CONTROLS),
        "quality_values_report_only": [row.get("quality_report_only") for row in rows],
        "targets_confirmed_report_only": [row.get("targets_confirmed_report_only") for row in rows],
        "exact_simulator_snapshot_clone": False,
        "later_trajectory_divergence_allowed": True,
        "runtime_retask_enabled": False,
        "formal_qd_archive_claim_unlocked": False,
        "validation64_promotion_unlocked": False,
        "method_q1_formal_permission": False,
        "formal_causality_followup_permitted": passed,
        "rows": rows,
        "seed_blocks": blocks,
        "failure_reasons": failures,
        "next_action": (
            "Prepare the separately preregistered 12-seed x 8-token formal causality study."
            if passed
            else "Do not train or promote QD claims; investigate the first failed structural or response condition."
        ),
    }
    destination = output_path or Path(manifest["execution"]["output_dir"]) / "descriptor_causality_smoke_gate.json"
    write_json(destination, gate)
    return gate


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        gate = audit_manifest(
            Path(args.job_manifest), Path(args.output).resolve() if str(args.output).strip() else None
        )
    except ContractError as exc:
        print(f"descriptor causality audit blocked: {exc}")
        return 2
    print(gate["gate_status"])
    return 0 if bool(gate["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
