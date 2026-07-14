"""Machine-enforced T32 experiment protocol.

The narrative plans explain *why* an experiment exists.  This module is the
small, dependency-free source used by runners to decide which split a seed
belongs to, which gate thresholds apply, and whether a QD quality value is
formal-ready.  Keeping these rules executable prevents stale shell defaults or
ad-hoc row formulas from silently changing the scientific protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

from method.t32_qd_rl.contracts import (
    F9_LEGACY_ARTIFACT_VERSIONS,
    F9_PUBLIC_STATE_DETECTOR_VERSION,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONTRACT_PATH = (
    ROOT
    / "T32_SPLIT_PLANS_2026-07-07"
    / "T32_MACHINE_CONTRACT_2026-07-11.json"
)
DEFAULT_BEHAVIOR_PRESSURE_CONTRACT_PATH = (
    ROOT
    / "T32_SPLIT_PLANS_2026-07-07"
    / "T32_BEHAVIOR_PRESSURE_CONTRACT_2026-07-11.json"
)
QD_QUALITY_VERSION = "t32_qd_quality_v1"


def _read_json_object(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"T32 machine contract must be a JSON object: {path}")
    return payload


def contract_sha256(path: str | Path = DEFAULT_CONTRACT_PATH) -> str:
    """Return the SHA256 of the exact contract bytes used by a runner."""

    resolved = Path(path).expanduser().resolve()
    return hashlib.sha256(resolved.read_bytes()).hexdigest()


def validate_t32_machine_contract(contract: Mapping[str, Any]) -> None:
    """Fail closed when a required protocol section is absent or inconsistent."""

    required_sections = (
        "authority",
        "artifacts",
        "split_contract",
        "profile_contract",
        "actoroff_job_contract",
        "candidate_parity_contract",
        "gate_registry",
        "qd_contract",
        "codesign_contract",
        "preregistration_contract",
        "formal_runner_contract",
        "resource_contract",
        "claim_boundaries",
    )
    missing_sections = [key for key in required_sections if key not in contract]
    if missing_sections:
        raise ValueError(f"T32 machine contract missing sections: {missing_sections}")

    split = contract.get("split_contract")
    if not isinstance(split, Mapping):
        raise ValueError("split_contract must be an object")
    calibration = {int(value) for value in split.get("profile_calibration_seeds", [])}
    holdout = {int(value) for value in split.get("profile_holdout_seeds", [])}
    inner_dev = {
        int(value)
        for value in ((split.get("train_partition") or {}).get("inner_dev_seeds") or [])
    }
    named_sets = {
        "profile_calibration": calibration,
        "profile_holdout": holdout,
        "train_innerdev32": inner_dev,
    }
    for name, values in named_sets.items():
        if not values:
            raise ValueError(f"{name} seed set must not be empty")
    names = list(named_sets)
    for index, lhs_name in enumerate(names):
        for rhs_name in names[index + 1 :]:
            overlap = named_sets[lhs_name] & named_sets[rhs_name]
            if overlap:
                raise ValueError(
                    f"T32 split sets overlap: {lhs_name} vs {rhs_name}: {sorted(overlap)}"
                )

    qd = contract.get("qd_contract")
    if not isinstance(qd, Mapping):
        raise ValueError("qd_contract must be an object")
    if str(qd.get("quality_version")) != QD_QUALITY_VERSION:
        raise ValueError(
            f"Unsupported QD quality version {qd.get('quality_version')!r}; "
            f"expected {QD_QUALITY_VERSION!r}"
        )
    required_metrics = qd.get("formal_quality_required_metrics")
    weights = qd.get("quality_weights")
    if not isinstance(required_metrics, list) or not required_metrics:
        raise ValueError("formal_quality_required_metrics must be a non-empty list")
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError("quality_weights must be a non-empty object")

    primary_archive = qd.get("formal_primary_archive")
    if not isinstance(primary_archive, Mapping):
        raise ValueError("formal_primary_archive must be an object")
    if str(primary_archive.get("design_version")) != "t32_qd_primary_archive_2d8_v1":
        raise ValueError("Unsupported formal primary archive design")
    primary_dim = int(primary_archive.get("dimension", 0))
    primary_bins = int(primary_archive.get("bins_per_axis", 0))
    if primary_dim != 2 or primary_bins != 8:
        raise ValueError("Formal primary archive must be the budgeted 2D x 8-bin design")
    if int(primary_archive.get("dense_cell_count", 0)) != primary_bins**primary_dim:
        raise ValueError("Formal primary archive dense cell count is inconsistent")
    axis_status = str(primary_archive.get("design_status") or "")
    if axis_status == "axis_selection_unresolved_fail_closed":
        if primary_archive.get("archive_measure_indices") is not None:
            raise ValueError("Unresolved formal archive indices must remain null")
        if primary_archive.get("archive_measure_axis_ids") is not None:
            raise ValueError("Unresolved formal archive axis ids must remain null")
        if bool(primary_archive.get("formal_archive_admission_allowed")):
            raise ValueError("Unresolved formal archive axes must fail closed")
    elif axis_status == "axes_frozen_after_causality_and_leakage_audit":
        indices = primary_archive.get("archive_measure_indices")
        axis_ids = primary_archive.get("archive_measure_axis_ids")
        if not isinstance(indices, list) or len(indices) != primary_dim:
            raise ValueError("Frozen formal archive must define exactly two indices")
        if not isinstance(axis_ids, list) or len(axis_ids) != primary_dim:
            raise ValueError("Frozen formal archive must define exactly two axis ids")
    else:
        raise ValueError(f"Unknown formal archive design status: {axis_status!r}")

    sensitivity_archive = qd.get("train_side_sensitivity_archive")
    if not isinstance(sensitivity_archive, Mapping):
        raise ValueError("train_side_sensitivity_archive must be an object")
    if (
        list(sensitivity_archive.get("archive_measure_indices") or []) != [0, 1, 2, 3]
        or int(sensitivity_archive.get("bins_per_axis", 0)) != 4
        or bool(sensitivity_archive.get("formal_archive_admission_allowed"))
    ):
        raise ValueError("The legacy 4D x 4-bin archive must remain train-side diagnostic only")

    resources = contract.get("resource_contract")
    if int((resources or {}).get("maximum_parallel_isaac_processes", 0)) <= 0:
        raise ValueError("maximum_parallel_isaac_processes must be positive")
    if int((resources or {}).get("maximum_retries_per_row", -1)) < 0:
        raise ValueError("maximum_retries_per_row must be non-negative")
    if int((resources or {}).get("confirmatory_evidence_episode_count_preregistered", 0)) != 2032:
        raise ValueError("The preregistered confirmatory evidence episode count must be 2032")
    evidence_cap = int((resources or {}).get("confirmatory_evidence_episode_cap", 0))
    if evidence_cap != 2048:
        raise ValueError("The confirmatory evidence episode cap must be 2048")
    if int((resources or {}).get("formal_total_live_row_cap_before_new_preregistration", 0)) != evidence_cap:
        raise ValueError("Legacy live-row cap alias must match the confirmatory evidence episode cap")
    cap_scope = str((resources or {}).get("confirmatory_evidence_episode_cap_scope") or "")
    for excluded_domain in (
        "training environment steps",
        "training GPU-hours",
        "QD asks",
        "external adapter/reproduction",
        "realism-control runs",
    ):
        if excluded_domain not in cap_scope:
            raise ValueError(
                "Confirmatory evidence cap scope does not exclude " + excluded_domain
            )
    budget_domains = (resources or {}).get("budget_domains")
    required_budget_domains = {
        "training",
        "qd_search_and_correction",
        "external_reproduction",
        "realism_control",
        "storage",
    }
    if not isinstance(budget_domains, Mapping) or set(budget_domains) != required_budget_domains:
        raise ValueError("Resource budget domains are incomplete")
    numeric_caps_by_domain = {
        "training": ("environment_step_cap", "gpu_hour_cap", "wall_clock_hour_cap"),
        "qd_search_and_correction": ("ask_cap", "rollout_cap", "repeat_evaluation_cap"),
        "external_reproduction": (
            "adapter_gpu_hour_cap",
            "native_reproduction_episode_cap",
            "wall_clock_hour_cap",
        ),
        "realism_control": (
            "neutral_manifest_run_cap",
            "sensitivity_run_cap",
            "wall_clock_hour_cap",
        ),
        "storage": ("artifact_gib_cap",),
    }
    for domain_name, cap_names in numeric_caps_by_domain.items():
        domain = budget_domains.get(domain_name)
        if not isinstance(domain, Mapping):
            raise ValueError(f"Resource budget domain must be an object: {domain_name}")
        status = str(domain.get("status") or "")
        if status not in {"unresolved_fail_closed", "frozen"}:
            raise ValueError(f"Unknown resource budget status for {domain_name}: {status!r}")
        if not str(domain.get("required_before") or "").strip():
            raise ValueError(f"Resource budget domain lacks a required_before boundary: {domain_name}")
        if status == "unresolved_fail_closed":
            if any(domain.get(cap_name) is not None for cap_name in cap_names):
                raise ValueError(
                    f"Unresolved resource domain must not carry pseudo-frozen caps: {domain_name}"
                )
        else:
            for cap_name in cap_names:
                try:
                    cap_value = float(domain.get(cap_name))
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Frozen resource cap must be numeric: {domain_name}.{cap_name}"
                    ) from exc
                if not math.isfinite(cap_value) or cap_value <= 0:
                    raise ValueError(
                        f"Frozen resource cap must be positive: {domain_name}.{cap_name}"
                    )

    actoroff_job = contract.get("actoroff_job_contract")
    if not isinstance(actoroff_job, Mapping):
        raise ValueError("actoroff_job_contract must be an object")
    if str(actoroff_job.get("schema")) != "md_qd_swarm_t32_actoroff_micro_job_v1":
        raise ValueError("Unsupported actor-off JobManifest schema")
    if str(actoroff_job.get("allowed_partition")) != "train256":
        raise ValueError("Actor-off micro jobs must be restricted to train256")
    if set(actoroff_job.get("required_decision_contexts") or []) != {
        "route_start",
        "runtime_retask",
        "post_confirm",
    }:
        raise ValueError("Actor-off JobManifest decision-context contract drifted")
    if str(actoroff_job.get("required_selector_for_actoroff_micro")) != "actor_off":
        raise ValueError("Actor-off micro JobManifest must require actor_off selectors")
    if str(actoroff_job.get("post_confirm_missing_actor_policy")) != "fail_closed":
        raise ValueError("Post-confirm missing-Actor policy must fail closed")
    runtime_binding = actoroff_job.get("runtime_axis_readiness_binding") or {}
    if not bool(runtime_binding.get("required_when_runtime_intervention_axes_nonempty")):
        raise ValueError("Runtime-axis actor-off micro probes must bind readiness")
    if not bool(runtime_binding.get("require_current_machine_and_behavior_contract_hashes")):
        raise ValueError("Runtime readiness must bind current machine/behavior hashes")
    if not bool(runtime_binding.get("require_each_runtime_axis_source_ready")):
        raise ValueError("Every runtime intervention axis must be source-ready")
    if int((resources or {}).get("actoroff_micro_row_cap", 0)) <= 0:
        raise ValueError("actoroff_micro_row_cap must be positive")
    if int((resources or {}).get("actoroff_collection_runtime_decision_cap", 0)) <= 0:
        raise ValueError("actoroff_collection_runtime_decision_cap must be positive")

    preregistration = contract.get("preregistration_contract")
    if not isinstance(preregistration, Mapping):
        raise ValueError("preregistration_contract must be an object")
    maximum_rounds = int(preregistration.get("maximum_codesign_rounds", 0))
    round_index = int(preregistration.get("codesign_round_index", -1))
    if maximum_rounds != int((contract.get("codesign_contract") or {}).get("maximum_rounds_before_freeze_or_downgrade", 0)):
        raise ValueError("Preregistration and co-design round caps disagree")
    if round_index < 0 or round_index > maximum_rounds:
        raise ValueError("codesign_round_index must be inside the registered round budget")
    if int(preregistration.get("validation64_use_count", -1)) not in {0, 1}:
        raise ValueError("validation64_use_count must be 0 or 1 for a frozen version")
    if int(preregistration.get("validation64_study_claim_family_use_count", -1)) not in {0, 1}:
        raise ValueError("validation64 study/claim-family use count must be 0 or 1")
    if int(preregistration.get("validation64_study_claim_family_use_cap", 0)) != 1:
        raise ValueError("validation64 study/claim-family use cap must be exactly one")
    if bool(preregistration.get("validation64_version_bump_reset_allowed", True)):
        raise ValueError("A version bump cannot reset validation64 study/claim-family use")
    if int(preregistration.get("blind128_use_count", -1)) not in {0, 1}:
        raise ValueError("blind128_use_count must be 0 or 1 for a frozen version")
    if not str(preregistration.get("sequential_look_rule") or "").strip():
        raise ValueError("A sequential-look rule is required")
    if not str(preregistration.get("permanent_stop_rule") or "").strip():
        raise ValueError("A permanent stop rule is required")

    validation = split.get("validation_partition") or {}
    if int(validation.get("maximum_gate_uses_per_study_claim_family", 0)) != 1:
        raise ValueError("validation64 must be one-shot per study/claim family")
    if not bool(validation.get("version_bump_does_not_reset_study_claim_family_use")):
        raise ValueError("validation64 use cannot be reset by version bump")
    if not bool(validation.get("codesign_must_be_frozen_before_first_open")):
        raise ValueError("Co-design must freeze before validation64 is first opened")
    failure_policy = str(validation.get("failure_policy") or "")
    if "stop_or_permanently_downgrade" not in failure_policy or "without_reusing_validation64" not in failure_policy:
        raise ValueError("validation64 failure must stop/downgrade without reuse")

    parity = contract.get("candidate_parity_contract") or {}
    if str(parity.get("forced_oracle_protocol")) != "matched_public_state_replay_forced_candidate_oracle":
        raise ValueError("C2 forced-oracle protocol must truthfully identify matched replay")
    if bool(parity.get("true_snapshot_clone_implemented", True)):
        raise ValueError("Current C2 wrapper does not implement simulator snapshot cloning")
    required_replay = {
        "seed",
        "configuration_sha256",
        "public_state_hash",
        "candidate_set_hash",
        "decision_update_index",
        "activation_hashes",
    }
    if set(parity.get("required_forced_replay_bindings") or []) != required_replay:
        raise ValueError("C2 matched-replay binding fields drifted")

    formal_methods = int((resources or {}).get("formal_method_count", 0))
    rows_per_method = int((resources or {}).get("formal_rows_per_method_validation_plus_blind", 0))
    formal_cap = int((resources or {}).get("formal_validation_and_blind_native_row_cap", 0))
    validation_blocks = int((resources or {}).get("confirmatory_validation_base_block_count", 0))
    blind_blocks = int((resources or {}).get("confirmatory_blind_base_block_count", 0))
    factor_cells = int((resources or {}).get("confirmatory_factor_cells_per_base_block", 0))
    if (validation_blocks + blind_blocks) * factor_cells != rows_per_method:
        raise ValueError("Formal rows per method must be derived from paired base blocks x four cells")
    if str((resources or {}).get("confirmatory_statistical_unit")) != "paired_base_block_cluster_not_individual_factor_cell":
        raise ValueError("Formal statistics must use paired base blocks, not factor cells, as independent units")
    if formal_methods != 9 or rows_per_method != 192 or formal_cap != formal_methods * rows_per_method:
        raise ValueError("Formal validation+blind row cap must equal 9 methods x 192 rows = 1728")
    expected_confirmatory = (
        formal_cap
        + int((resources or {}).get("descriptor_causality_formal_row_count", 0))
        + int((resources or {}).get("forced_oracle_micro_rollout_cap", 0))
        + 2 * int((resources or {}).get("actoroff_micro_row_cap", 0))
    )
    if expected_confirmatory != 2032:
        raise ValueError("Confirmatory evidence episode derivation must equal 2032")
    if evidence_cap < expected_confirmatory:
        raise ValueError("Confirmatory evidence episode cap cannot cover the preregistered breakdown")

    gate_registry = contract.get("gate_registry") or {}
    resource_gate = gate_registry.get("G_RESOURCE_BUDGET_FREEZE") or {}
    if set(resource_gate.get("required_domains") or []) != required_budget_domains:
        raise ValueError("Resource budget gate domains drifted from resource_contract")
    archive_gate = gate_registry.get("G_FORMAL_ARCHIVE_DESIGN_FREEZE") or {}
    if (
        str(archive_gate.get("required_design")) != str(primary_archive.get("design_version"))
        or int(archive_gate.get("required_dimension", 0)) != primary_dim
        or int(archive_gate.get("required_bins_per_axis", 0)) != primary_bins
    ):
        raise ValueError("Formal archive design gate drifted from qd_contract")

    formal_runner = contract.get("formal_runner_contract") or {}
    if (
        str(formal_runner.get("legacy_runner_status"))
        != "legacy_diagnostic_only_explicit_opt_in_required"
        or bool(formal_runner.get("legacy_runner_paper_permission_allowed", True))
        or bool(formal_runner.get("current_formal_runner_ready", True))
        or formal_runner.get("current_formal_runner_path") is not None
    ):
        raise ValueError("Current formal runner must remain fail-closed while only legacy E9 exists")
    if str(formal_runner.get("legacy_runner_opt_in_flag")) != "--allow-legacy-diagnostic-runner":
        raise ValueError("Legacy E9 runner opt-in flag drifted")


def load_t32_machine_contract(
    path: str | Path = DEFAULT_CONTRACT_PATH,
    *,
    validate: bool = True,
) -> dict[str, Any]:
    """Load the authoritative contract and attach provenance without mutating disk."""

    resolved = Path(path).expanduser().resolve()
    contract = _read_json_object(resolved)
    if validate:
        validate_t32_machine_contract(contract)
    payload = dict(contract)
    payload["_contract_path"] = str(resolved)
    payload["_contract_sha256"] = contract_sha256(resolved)
    return payload


def validate_t32_behavior_pressure_contract(contract: Mapping[str, Any]) -> None:
    """Validate the F1-F9 layer, claim and profile-composition contract."""

    if str(contract.get("schema")) != "md_qd_swarm_t32_behavior_pressure_contract_v1":
        raise ValueError(f"Unsupported behavior-pressure schema: {contract.get('schema')!r}")
    axes = contract.get("axes")
    layers = contract.get("layers")
    combinations = contract.get("combination_registry")
    profiles = contract.get("generator_profiles")
    if not isinstance(axes, Mapping) or set(axes) != {f"f{index}" for index in range(1, 10)}:
        raise ValueError("Behavior-pressure axes must be exactly f1 through f9")
    if not isinstance(layers, Mapping) or set(layers) != {
        "environment_geometry",
        "runtime_coordination",
        "partial_observability_hard_negative",
    }:
        raise ValueError("Behavior-pressure contract must define exactly three canonical layers")
    layer_axis_ids = [
        str(axis_id)
        for layer in layers.values()
        for axis_id in ((layer or {}).get("axis_ids") or [])
    ]
    if len(layer_axis_ids) != 9 or set(layer_axis_ids) != set(axes):
        raise ValueError("The three layers must partition f1-f9 exactly once")
    for axis_id, axis in axes.items():
        if str((axis or {}).get("layer")) not in layers:
            raise ValueError(f"Axis {axis_id} has an unknown layer")
        if str(axis_id) in {"f4", "f5", "f6"} and not bool(
            (axis or {}).get("mechanism_claim_requires_runtime")
        ):
            raise ValueError(f"Axis {axis_id} must require runtime evidence for mechanism claims")
    f2 = axes["f2"] or {}
    f2_status = str(f2.get("implementation_status"))
    if not (
        "historical_support_zero" in f2_status
        and "fresh_support_pending" in f2_status
        and str(f2.get("static_generation_role")) == "diagnostic_until_nonzero_tag_support"
    ):
        raise ValueError(
            "F2 must remain diagnostic: historical support is zero and fresh support is pending"
        )
    for axis_id in ("f7", "f8"):
        if "proposal_only" not in str((axes[axis_id] or {}).get("implementation_status")):
            raise ValueError(f"Axis {axis_id} must remain proposal-only")
    f9 = axes["f9"] or {}
    if "post_build_public_state_ambiguity_pair_detector_implemented" not in str(
        f9.get("implementation_status")
    ):
        raise ValueError("F9 post-build public-state ambiguity-pair detector must remain registered")
    if str(f9.get("static_generation_role")) != "metadata_only_not_selected_component":
        raise ValueError("F9 must remain excluded from static target generation")
    if str(f9.get("post_build_detector_version")) != F9_PUBLIC_STATE_DETECTOR_VERSION:
        raise ValueError("F9 post-build detector version drifted")
    if set(f9.get("legacy_artifact_versions_accepted") or []) != set(
        F9_LEGACY_ARTIFACT_VERSIONS
    ):
        raise ValueError("F9 legacy artifact compatibility set drifted")
    if bool(f9.get("candidate_membership_changed", True)):
        raise ValueError("F9 detector cannot change candidate membership")
    if bool(f9.get("actor_feature_included", True)):
        raise ValueError("F9 detector annotation cannot enter Actor features")

    if not isinstance(combinations, Mapping) or not isinstance(profiles, Mapping):
        raise ValueError("combination_registry and generator_profiles must be objects")
    expected_hypotheses = {
        "qd_hypothesis": ["f1", "f3"],
        "rl_hypothesis": ["f4", "f5", "f9"],
        "hybrid_hypothesis": ["f1", "f3", "f4", "f5", "f9"],
    }
    for combination_id, expected_axes in expected_hypotheses.items():
        combination = combinations.get(combination_id) or {}
        actual = list(combination.get("hypothesis_axes") or [])
        if actual != expected_axes:
            raise ValueError(
                f"Combination {combination_id} drifted: expected {expected_axes}, got {actual}"
            )
    expected_probe_permissions = {
        "frozen_v2b_control": False,
        "generator_neutral_control": False,
        "qd_hypothesis": False,
        "rl_hypothesis": True,
        "hybrid_hypothesis": True,
    }
    for combination_id, expected in expected_probe_permissions.items():
        actual = bool(
            (combinations.get(combination_id) or {}).get("actoroff_micro_probe_allowed", False)
        )
        if actual is not expected:
            raise ValueError(
                f"Combination {combination_id} actoroff_micro_probe_allowed drifted: "
                f"expected {expected}, got {actual}"
            )
    expected_descriptor_permissions = {
        "frozen_v2b_control": False,
        "generator_neutral_control": False,
        "qd_hypothesis": True,
        "rl_hypothesis": False,
        "hybrid_hypothesis": False,
    }
    for combination_id, expected in expected_descriptor_permissions.items():
        actual = bool(
            (combinations.get(combination_id) or {}).get(
                "descriptor_causality_probe_allowed", False
            )
        )
        if actual is not expected:
            raise ValueError(
                f"Combination {combination_id} descriptor_causality_probe_allowed drifted: "
                f"expected {expected}, got {actual}"
            )
    frozen = combinations.get("frozen_v2b_control") or {}
    if str(frozen.get("profile_id")) != "v2b_selected_f1_f3_f6_diagnostic_f2_f4_f5":
        raise ValueError("Frozen v2b control profile id changed")
    if list(frozen.get("static_selection_axes") or []) != ["f1", "f3", "f6"]:
        raise ValueError("Frozen v2b static composition changed")

    scenario = contract.get("scenario_factorial_design") or {}
    if str(scenario.get("design_id")) != "t32_scenario_g_by_t_2x2_v1":
        raise ValueError("Scenario design must be the registered G-by-T 2x2")
    required_scenario_cells = {"G0T0", "G0T1", "G1T0", "G1T1"}
    if set(scenario.get("required_cells_per_block") or []) != required_scenario_cells:
        raise ValueError("Scenario design must contain exactly G0T0/G0T1/G1T0/G1T1")
    expected_cell_registry = {
        "G0T0": "generator_neutral_control",
        "G0T1": "rl_hypothesis",
        "G1T0": "qd_hypothesis",
        "G1T1": "hybrid_hypothesis",
    }
    if dict(scenario.get("cell_registry") or {}) != expected_cell_registry:
        raise ValueError("Scenario cell registry drifted")
    if str(scenario.get("historical_anchor_combination_id")) != "frozen_v2b_control":
        raise ValueError("v2b must remain a historical anchor outside the G-by-T factorial")
    for cell_id, combination_id in expected_cell_registry.items():
        combination = combinations.get(combination_id) or {}
        if str(combination.get("scenario_cell_id")) != cell_id:
            raise ValueError(f"Combination {combination_id} is not bound to scenario cell {cell_id}")
    g0t0 = combinations.get("generator_neutral_control") or {}
    g0t1 = combinations.get("rl_hypothesis") or {}
    g1t0 = combinations.get("qd_hypothesis") or {}
    g1t1 = combinations.get("hybrid_hypothesis") or {}
    if g0t0.get("static_selection_axes") not in ([], None):
        raise ValueError("G0 must not optimize an F1-F9 static pressure axis")
    if list(g1t0.get("static_selection_axes") or []) != ["f1", "f3"]:
        raise ValueError("G1 must select only F1+F3")
    for lhs, rhs, label in ((g0t0, g0t1, "G0"), (g1t0, g1t1, "G1")):
        if str(lhs.get("static_geometry_owner_profile_id")) != str(
            rhs.get("static_geometry_owner_profile_id")
        ):
            raise ValueError(f"{label} T0/T1 must share one static geometry owner")
    for combination_id in ("rl_hypothesis", "hybrid_hypothesis"):
        combination = combinations.get(combination_id) or {}
        if list(combination.get("runtime_intervention_axes") or []) != ["f4", "f5"]:
            raise ValueError(f"{combination_id} T1 intervention axes must be exactly F4/F5")
        if list(combination.get("detector_strata_axes") or []) != ["f9"]:
            raise ValueError(f"{combination_id} must keep F9 detector-only")
        if list(combination.get("telemetry_only_axes") or []) != ["f6"]:
            raise ValueError(f"{combination_id} must keep F6 telemetry-only")

    method_design = contract.get("method_factorial_design") or {}
    if str(method_design.get("design_id")) != "t32_method_q_by_r_2x2_v1":
        raise ValueError("Method design must be the separate Q-by-R 2x2")
    if set(method_design.get("required_method_cells") or []) != {
        "Q0R0", "Q0R1", "Q1R0", "Q1R1"
    }:
        raise ValueError("Method design must contain exactly Q0R0/Q0R1/Q1R0/Q1R1")

    axis_to_key = {str(axis_id): str((axis or {}).get("generator_key")) for axis_id, axis in axes.items()}
    for profile_id, profile in profiles.items():
        static_axes = [str(value) for value in ((profile or {}).get("static_selection_axes") or [])]
        if any(axis_id not in axes for axis_id in static_axes):
            raise ValueError(f"Profile {profile_id} references an unknown static axis")
        if any(axis_id in {"f7", "f8", "f9"} for axis_id in static_axes):
            raise ValueError(f"Profile {profile_id} treats an unimplemented proposal as generated")
        if any(not axis_to_key.get(axis_id) for axis_id in static_axes):
            raise ValueError(f"Profile {profile_id} has an axis without a generator key")
        combination_id = (profile or {}).get("combination_id")
        combination = combinations.get(combination_id) if combination_id else None
        expected_probe = bool((combination or {}).get("actoroff_micro_probe_allowed", False))
        if bool((profile or {}).get("actoroff_micro_probe_allowed", False)) != expected_probe:
            raise ValueError(f"Profile {profile_id} actoroff micro-probe permission drifted")
        expected_descriptor = bool(
            (combination or {}).get("descriptor_causality_probe_allowed", False)
        )
        if bool((profile or {}).get("descriptor_causality_probe_allowed", False)) != expected_descriptor:
            raise ValueError(f"Profile {profile_id} descriptor-causality permission drifted")
        if "static_actoroff_unlock_allowed" in (profile or {}):
            raise ValueError(f"Profile {profile_id} contains removed static actor-off unlock field")
        proposal_axes = {str(value) for value in ((profile or {}).get("proposal_axes") or [])}
        if not proposal_axes <= {"f7", "f8", "f9"}:
            raise ValueError(f"Profile {profile_id} has a non-proposal axis in proposal_axes")
    defaults = [str(value) for value in contract.get("static_holdout_default_profile_ids") or []]
    if not defaults or defaults[0] != str(frozen.get("profile_id")):
        raise ValueError("Static holdout defaults must start with frozen v2b")
    if any(profile_id not in profiles for profile_id in defaults):
        raise ValueError("Static holdout defaults reference an unknown profile")

    claims = contract.get("claim_contract") or {}
    if bool(claims.get("orthogonality_assumed")) or bool(
        claims.get("empirical_independence_established")
    ):
        raise ValueError("F1-F9 orthogonality or empirical independence cannot be pre-assumed")


def load_t32_behavior_pressure_contract(
    path: str | Path = DEFAULT_BEHAVIOR_PRESSURE_CONTRACT_PATH,
    *,
    validate: bool = True,
) -> dict[str, Any]:
    """Load the machine-readable F1-F9 layer and composition registry."""

    resolved = Path(path).expanduser().resolve()
    contract = _read_json_object(resolved)
    if validate:
        validate_t32_behavior_pressure_contract(contract)
    payload = dict(contract)
    payload["_contract_path"] = str(resolved)
    payload["_contract_sha256"] = contract_sha256(resolved)
    return payload


def gate_thresholds(
    gate_id: str,
    contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return one registered gate, rejecting invented or misspelled gate names."""

    payload = load_t32_machine_contract() if contract is None else contract
    registry = payload.get("gate_registry") or {}
    if gate_id not in registry:
        raise KeyError(f"Unknown T32 gate {gate_id!r}; choices={sorted(registry)}")
    gate = registry[gate_id]
    if not isinstance(gate, Mapping):
        raise ValueError(f"T32 gate {gate_id!r} must be an object")
    return dict(gate)


def _formal_seed_role(seed: int) -> str | None:
    # Formal manifests use decimal seed blocks with deliberately unused values
    # inside train256.  A seed inside the broad train range is therefore only a
    # train seed if it is present in the manifest; callers can pass that fact to
    # ``seed_role`` through ``manifest_split``.
    if 2026080000 <= seed <= 2026080071:
        return "validation64"
    if 2026081000 <= seed <= 2026081127:
        return "blind128"
    if 2026079000 <= seed <= 2026079271:
        return "train256_candidate"
    return None


def seed_role(
    seed: int,
    contract: Mapping[str, Any] | None = None,
    *,
    manifest_split: str | None = None,
) -> str:
    """Classify a T32 seed and optionally verify it against a manifest split.

    ``train256_candidate`` is intentionally conservative because the formal
    train block has unused seed values.  Passing ``manifest_split='train256'``
    promotes it to ``train_fit224`` or ``train_innerdev32`` only after the
    caller has verified membership in the selected manifest.
    """

    value = int(seed)
    payload = load_t32_machine_contract() if contract is None else contract
    split = payload.get("split_contract") or {}
    if value in {int(item) for item in split.get("profile_calibration_seeds", [])}:
        role = "profile_calibration"
    elif value in {int(item) for item in split.get("profile_holdout_seeds", [])}:
        role = "profile_holdout"
    else:
        role = _formal_seed_role(value) or "unregistered"

    if manifest_split is not None:
        requested = str(manifest_split).strip().lower()
        allowed = {"train256", "validation64", "blind128"}
        if requested not in allowed:
            raise ValueError(f"Unknown manifest split {manifest_split!r}; choices={sorted(allowed)}")
        expected = "train256" if role == "train256_candidate" else role
        if expected != requested:
            raise ValueError(
                f"Seed {value} belongs to {role!r}, not manifest split {requested!r}"
            )
        if requested == "train256":
            inner_dev = {
                int(item)
                for item in ((split.get("train_partition") or {}).get("inner_dev_seeds") or [])
            }
            return "train_innerdev32" if value in inner_dev else "train_fit224"
    return role


def _finite_unit_interval(value: Any, name: str) -> float:
    if isinstance(value, bool):
        number = float(value)
    else:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"QD metric {name!r} must be numeric, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"QD metric {name!r} must be finite, got {number!r}")
    if number < -1.0e-9 or number > 1.0 + 1.0e-9:
        raise ValueError(f"QD metric {name!r} must be normalized to [0, 1], got {number!r}")
    return min(1.0, max(0.0, number))


@dataclass(frozen=True)
class QDQualityResult:
    """Versioned QD quality plus enough provenance to audit archive admission."""

    quality: float
    quality_version: str
    formal_ready: bool
    missing_metrics: tuple[str, ...]
    components: dict[str, float]
    safety_rejected: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "quality": float(self.quality),
            "quality_version": self.quality_version,
            "formal_ready": bool(self.formal_ready),
            "missing_metrics": list(self.missing_metrics),
            "components": dict(self.components),
            "safety_rejected": bool(self.safety_rejected),
        }


def compute_t32_qd_quality(
    metrics: Mapping[str, Any],
    *,
    allow_partial: bool = False,
    contract: Mapping[str, Any] | None = None,
) -> QDQualityResult:
    """Compute ``t32_qd_quality_v1`` from normalized public outcome metrics.

    Formal archive admission requires every registered metric.  Diagnostic
    smokes may request ``allow_partial=True``; absent terms then contribute
    zero and the returned result is explicitly ``formal_ready=False``.
    Safety failure always hard-rejects the row with quality ``-1``.
    """

    payload = load_t32_machine_contract() if contract is None else contract
    qd = payload.get("qd_contract") or {}
    version = str(qd.get("quality_version"))
    if version != QD_QUALITY_VERSION:
        raise ValueError(f"Unsupported QD quality version: {version!r}")
    required = tuple(str(item) for item in qd.get("formal_quality_required_metrics") or [])
    missing = tuple(name for name in required if name not in metrics or metrics.get(name) is None)
    if missing and not allow_partial:
        raise ValueError(f"Formal QD quality is missing required metrics: {list(missing)}")

    values: dict[str, float] = {}
    for name in required:
        if name in missing:
            values[name] = 0.0
        elif name == "safety_failure":
            values[name] = _finite_unit_interval(float(bool(metrics.get(name))), name)
        else:
            values[name] = _finite_unit_interval(metrics.get(name), name)

    safety_rejected = bool(values.get("safety_failure", 0.0) > 0.0)
    weights = qd.get("quality_weights") or {}
    components = {
        "confirmed_final_fraction": float(weights["confirmed_final_fraction"])
        * values.get("confirmed_final_fraction", 0.0),
        "confirmed_u220_fraction": float(weights["confirmed_u220_fraction"])
        * values.get("confirmed_u220_fraction", 0.0),
        "aurc_confirmed_normalized": float(weights["aurc_confirmed_normalized"])
        * values.get("aurc_confirmed_normalized", 0.0),
        "time_to_26_efficiency": float(weights["time_to_26_efficiency"])
        * values.get("time_to_26_efficiency", 0.0),
        "coverage_efficiency": float(weights["coverage_efficiency"])
        * values.get("coverage_efficiency", 0.0),
        "duplicate_coverage_rate_penalty": -float(weights["duplicate_coverage_rate_penalty"])
        * values.get("duplicate_coverage_rate", 0.0),
        "route_failure_rate_penalty": -float(weights["route_failure_rate_penalty"])
        * values.get("route_failure_rate", 0.0),
    }
    quality = -1.0 if safety_rejected else float(sum(components.values()))
    formal_ready = not missing and not safety_rejected
    return QDQualityResult(
        quality=quality,
        quality_version=version,
        formal_ready=formal_ready,
        missing_metrics=missing,
        components=components,
        safety_rejected=safety_rejected,
    )
