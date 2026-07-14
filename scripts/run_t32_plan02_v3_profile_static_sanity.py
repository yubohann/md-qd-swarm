"""Plan-02 behavior-pressure profile static sanity runner and aggregator.

This script does not train an actor and does not unlock Phase04/05.  It
compares versioned target-family profiles on static evidence only:

* F1-F6 static geometry correlates (never runtime-mechanism evidence).
* F7/F8/F9 diagnostic proposal scores.
* generation / obstacle / visibility / leakage / diversity / aggregate gates.

Use ``--stage commands`` first to inspect the exact heavy commands.  Use
``--stage run`` only when the profile batch jobs should actually be launched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.experiment_protocol import (  # noqa: E402
    gate_thresholds,
    load_t32_behavior_pressure_contract,
    load_t32_machine_contract,
    seed_role,
)


DEFAULT_PYTHON = Path.home() / "anaconda3" / "envs" / "env_isaaclab" / "python.exe"
DEFAULT_BASE_TAG = "behavior_pressure_v4_holdout_static_control_20260711"
DEFAULT_SEEDS = "2026070212-2026070223"
BEHAVIOR_PRESSURE_CONTRACT = load_t32_behavior_pressure_contract()
DEFAULT_PROFILES = tuple(BEHAVIOR_PRESSURE_CONTRACT["static_holdout_default_profile_ids"])


@dataclass(frozen=True)
class ProfileSpec:
    profile: str
    alias: str
    family_stem_label: str
    intended_use: str
    profile_role: str
    combination_id: str | None
    hypothesis_axes: tuple[str, ...]
    runtime_intervention_axes: tuple[str, ...]
    proposal_axes: tuple[str, ...]
    actoroff_micro_probe_allowed: bool
    descriptor_causality_probe_allowed: bool
    scenario_cell_id: str | None
    geometry_factor_level: str | None
    task_pressure_factor_level: str | None
    static_geometry_owner_profile_id: str
    task_pressure_overlay_id: str | None
    telemetry_only_axes: tuple[str, ...]
    detector_strata_axes: tuple[str, ...]


def _profile_specs_from_contract() -> dict[str, ProfileSpec]:
    combinations = BEHAVIOR_PRESSURE_CONTRACT["combination_registry"]
    historical_anchor_profile = str(combinations["frozen_v2b_control"]["profile_id"])
    factorial_control_profile = str(combinations["generator_neutral_control"]["profile_id"])
    specs: dict[str, ProfileSpec] = {}
    for profile_id, registered in BEHAVIOR_PRESSURE_CONTRACT["generator_profiles"].items():
        registered_role = str(registered.get("profile_role") or "")
        if profile_id == historical_anchor_profile:
            runner_role = "historical_anchor"
        elif profile_id == factorial_control_profile:
            runner_role = "factorial_control"
        elif "legacy_calibration" in registered_role:
            runner_role = "legacy_calibration"
        elif "optional" in registered_role:
            runner_role = "optional_diagnostic"
        else:
            runner_role = "candidate"
        combination_id = registered.get("combination_id")
        combination = combinations.get(combination_id) if combination_id else None
        specs[str(profile_id)] = ProfileSpec(
            profile=str(profile_id),
            alias=str(registered["alias"]),
            family_stem_label=str(registered["family_stem_label"]),
            intended_use=str(registered["intended_use"]),
            profile_role=runner_role,
            combination_id=str(combination_id) if combination_id else None,
            hypothesis_axes=tuple(str(value) for value in ((combination or {}).get("hypothesis_axes") or [])),
            runtime_intervention_axes=tuple(
                str(value) for value in (registered.get("runtime_intervention_axes") or [])
            ),
            proposal_axes=tuple(str(value) for value in (registered.get("proposal_axes") or [])),
            actoroff_micro_probe_allowed=bool(
                (combination or {}).get("actoroff_micro_probe_allowed", False)
            ),
            descriptor_causality_probe_allowed=bool(
                (combination or {}).get("descriptor_causality_probe_allowed", False)
            ),
            scenario_cell_id=(
                str((combination or {}).get("scenario_cell_id"))
                if (combination or {}).get("scenario_cell_id")
                else None
            ),
            geometry_factor_level=(
                str((combination or {}).get("geometry_factor_level"))
                if (combination or {}).get("geometry_factor_level")
                else None
            ),
            task_pressure_factor_level=(
                str((combination or {}).get("task_pressure_factor_level"))
                if (combination or {}).get("task_pressure_factor_level")
                else None
            ),
            static_geometry_owner_profile_id=str(
                (combination or {}).get("static_geometry_owner_profile_id") or profile_id
            ),
            task_pressure_overlay_id=(
                str((combination or {}).get("task_pressure_overlay_id"))
                if (combination or {}).get("task_pressure_overlay_id")
                else None
            ),
            telemetry_only_axes=tuple(
                str(value) for value in ((combination or {}).get("telemetry_only_axes") or [])
            ),
            detector_strata_axes=tuple(
                str(value) for value in ((combination or {}).get("detector_strata_axes") or [])
            ),
        )
    return specs


PROFILE_SPECS = _profile_specs_from_contract()

CORE_COMPONENTS = (
    "f1_altitude_decoupled",
    "f3_far_sector_tail",
    "f4_chain_continuity",
    "f5_post_confirm_debt",
    "f6_decoy_coverage",
)
RUNTIME_CORRELATE_COMPONENTS = (
    "f4_chain_continuity",
    "f5_post_confirm_debt",
    "f6_decoy_coverage",
)
GEOMETRY_PROXY_COMPONENTS = (
    "f1_altitude_decoupled",
    "f3_far_sector_tail",
    "f6_decoy_coverage",
)
PROPOSAL_SCORE_KEYS = (
    "f7_delayed_reveal_bottleneck_unlock_proposal_score",
    "f8_cooperative_handoff_split_confirm_proposal_score",
    "f9_ambiguity_cluster_symmetry_breaking_proposal_score",
)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, ensure_ascii=False)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def _resolve(path_text: str | Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return ROOT / path


def _parse_profiles(raw: str) -> list[ProfileSpec]:
    profiles: list[ProfileSpec] = []
    for item in str(raw).split(","):
        name = item.strip()
        if not name:
            continue
        if name not in PROFILE_SPECS:
            raise ValueError(f"Unknown profile {name!r}; choices={sorted(PROFILE_SPECS)}")
        profiles.append(PROFILE_SPECS[name])
    if not profiles:
        raise ValueError("No profiles selected")
    if sum(1 for spec in profiles if spec.profile_role == "historical_anchor") != 1:
        raise ValueError(
            "Static eligibility requires exactly one frozen v2b historical anchor; "
            "the anchor is not factorial G0"
        )
    requested_cells = {spec.scenario_cell_id for spec in profiles if spec.scenario_cell_id}
    required_cells = set(
        str(value)
        for value in (BEHAVIOR_PRESSURE_CONTRACT.get("scenario_factorial_design") or {}).get(
            "required_cells_per_block", []
        )
    )
    if requested_cells and requested_cells != required_cells:
        raise ValueError(
            "Fresh scenario-factorial eligibility requires the complete G0T0/G0T1/G1T0/G1T1 block; "
            f"requested={sorted(requested_cells)} required={sorted(required_cells)}"
        )
    return profiles


def _parse_seed_spec(raw: str) -> list[int]:
    seeds: list[int] = []
    for token in str(raw).split(","):
        item = token.strip()
        if not item:
            continue
        if "-" in item:
            start_text, end_text = item.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            if end < start:
                raise ValueError(f"Descending seed range is not allowed: {item!r}")
            seeds.extend(range(start, end + 1))
        else:
            seeds.append(int(item))
    unique = sorted(set(seeds))
    if len(unique) != len(seeds):
        raise ValueError("Seed specification contains duplicates")
    if not unique:
        raise ValueError("No seeds selected")
    return unique


def _static_seed_scope(
    seeds: list[int],
    *,
    contract: dict[str, Any],
    allow_calibration_debug: bool,
) -> str:
    roles = {seed_role(seed, contract) for seed in seeds}
    if roles == {"profile_holdout"}:
        minimum = int(gate_thresholds("G_STATIC_PROFILE_ELIGIBILITY", contract).get("minimum_shared_seed_count", 8))
        # Backward-compatible contracts may keep this threshold under the
        # profile effect gate rather than the gate registry.
        minimum = int(
            ((contract.get("profile_contract") or {}).get("control_relative_effect_gate") or {}).get(
                "minimum_shared_seed_count", minimum
            )
        )
        if len(seeds) < minimum:
            raise ValueError(
                f"Profile holdout evidence requires at least {minimum} seeds, got {len(seeds)}"
            )
        return "profile_holdout_eligibility"
    if roles == {"profile_calibration"} and allow_calibration_debug:
        return "profile_calibration_debug_only"
    if "profile_calibration" in roles:
        raise ValueError(
            "Calibration seeds are no longer eligible for profile selection. "
            "Use --allow-calibration-seeds-debug only to reproduce historical diagnostics."
        )
    raise ValueError(
        f"Static profile runner accepts only registered profile-holdout seeds; got roles={sorted(roles)}"
    )


def _profile_tag(base_tag: str, spec: ProfileSpec) -> str:
    return f"{str(base_tag).strip()}_{spec.alias}"


def _static_geometry_owner(spec: ProfileSpec) -> ProfileSpec:
    owner = PROFILE_SPECS.get(spec.static_geometry_owner_profile_id)
    if owner is None:
        raise ValueError(
            f"Profile {spec.profile!r} references unknown static geometry owner "
            f"{spec.static_geometry_owner_profile_id!r}"
        )
    if owner.static_geometry_owner_profile_id != owner.profile:
        raise ValueError(
            f"Static geometry owner {owner.profile!r} must own itself, got "
            f"{owner.static_geometry_owner_profile_id!r}"
        )
    return owner


def _unique_static_geometry_owners(profiles: list[ProfileSpec]) -> list[ProfileSpec]:
    owners: dict[str, ProfileSpec] = {}
    for spec in profiles:
        owner = _static_geometry_owner(spec)
        owners.setdefault(owner.profile, owner)
    return list(owners.values())


def _batch_summary_path(base_tag: str, spec: ProfileSpec) -> Path:
    owner = _static_geometry_owner(spec)
    return ROOT / "paper_notes" / f"plan02_selected_family_batch_{_profile_tag(base_tag, owner)}" / "batch_summary.json"


def _output_dir(base_tag: str) -> Path:
    return ROOT / "paper_notes" / f"t32_plan02_v3_profile_static_sanity_{base_tag}"


def _runner_command(args: argparse.Namespace, spec: ProfileSpec) -> list[str]:
    owner = _static_geometry_owner(spec)
    return [
        str(_resolve(args.python)),
        "scripts\\run_t32_plan02_selected_family_audit_batch.py",
        "--host-python",
        str(_resolve(args.python)),
        "--seeds",
        str(args.seeds),
        "--tag",
        _profile_tag(str(args.base_tag), owner),
        "--family-stem-label",
        owner.family_stem_label,
        "--selected-composite-profile",
        owner.profile,
        "--target-counts",
        str(args.target_counts),
        "--target-candidate-xy-step-m",
        str(float(args.target_candidate_xy_step_m)),
        "--max-selection-attempts",
        str(int(args.max_selection_attempts)),
        "--nearest-challenge-selection-pool-size",
        str(int(args.nearest_challenge_selection_pool_size)),
        "--nearest-challenge-selection-score-window",
        str(float(args.nearest_challenge_selection_score_window)),
        "--isaaclab-bat",
        str(args.isaaclab_bat),
        "--opening-aware-geometry-dir",
        str(args.opening_aware_geometry_dir),
        "--min-diversity-layout-count",
        str(int(args.min_diversity_layout_count)),
    ]


def _safe_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _safe_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return int(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(statistics.mean(values))


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = max(0.0, min(1.0, float(q))) * float(len(ordered) - 1)
    lo = int(pos)
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - float(lo)
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def _point3(value: Any) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        raise ValueError(f"Expected xyz point, got {value!r}")
    return (round(float(value[0]), 3), round(float(value[1]), 3), round(float(value[2]), 3))


def _target_set_hash(targets: list[tuple[float, float, float]]) -> str:
    rounded = [[round(float(v), 3) for v in target] for target in targets]
    data = json.dumps(sorted(rounded), separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _profile_target_sets(
    manifest_index: dict[str, Any],
) -> dict[str, set[tuple[float, float, float]]]:
    target_sets: dict[str, set[tuple[float, float, float]]] = {}
    for manifest in manifest_index.get("manifests") or []:
        if not isinstance(manifest, dict):
            continue
        seed = str(manifest.get("seed") or manifest.get("layout_id") or "")
        hidden_path_text = str(manifest.get("hidden_manifest") or "")
        if not hidden_path_text:
            continue
        hidden_path = _resolve(hidden_path_text)
        if not hidden_path.is_file():
            continue
        hidden = _read_json(hidden_path)
        target_sets[seed] = {_point3(item) for item in hidden.get("targets") or []}
    return dict(sorted(target_sets.items()))


def _profile_target_set_hashes(manifest_index: dict[str, Any]) -> dict[str, str]:
    return {
        seed: _target_set_hash(sorted(targets))
        for seed, targets in _profile_target_sets(manifest_index).items()
    }


def _manifest_seed_values(manifest_index: dict[str, Any]) -> list[int]:
    values: list[int] = []
    for manifest in manifest_index.get("manifests") or []:
        if not isinstance(manifest, dict):
            continue
        raw = manifest.get("seed")
        if raw is None:
            continue
        values.append(int(raw))
    return sorted(set(values))


def _target_jaccard(
    lhs: set[tuple[float, float, float]],
    rhs: set[tuple[float, float, float]],
) -> float:
    union = lhs | rhs
    if not union:
        return 1.0
    return float(len(lhs & rhs)) / float(len(union))


def _target_stats(manifest_index: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for manifest in manifest_index.get("manifests") or []:
        metrics = manifest.get("metrics") or {}
        for stat in metrics.get("nearest_challenge_target_stats_no_xyz") or []:
            if isinstance(stat, dict):
                rows.append(stat)
    return rows


def _component_layout_counts(manifest_index: dict[str, Any]) -> dict[str, list[int]]:
    out = {
        name: []
        for name in set(CORE_COMPONENTS)
        | set(RUNTIME_CORRELATE_COMPONENTS)
        | set(GEOMETRY_PROXY_COMPONENTS)
    }
    for manifest in manifest_index.get("manifests") or []:
        metrics = manifest.get("metrics") or {}
        counts = metrics.get("challenge_family_component_counts") or {}
        for name in out:
            out[name].append(_safe_int(counts.get(name)))
    return out


def _proposal_score_summary(manifest_index: dict[str, Any]) -> dict[str, dict[str, Any]]:
    values_by_key: dict[str, list[float]] = {key: [] for key in PROPOSAL_SCORE_KEYS}
    for stat in _target_stats(manifest_index):
        scores = stat.get("challenge_family_scores_no_xyz") or {}
        for key in PROPOSAL_SCORE_KEYS:
            if key in scores:
                values_by_key[key].append(_safe_float(scores.get(key)))
    return {
        key: {
            "count": len(values),
            "mean": _mean(values),
            "p50": _percentile(values, 0.50),
            "p90": _percentile(values, 0.90),
            "max": max(values) if values else None,
            "ge_0_50_count": sum(1 for value in values if float(value) >= 0.50),
            "ge_0_70_count": sum(1 for value in values if float(value) >= 0.70),
        }
        for key, values in values_by_key.items()
    }


def _count_pressure_score(component_means: dict[str, float | None], components: tuple[str, ...], scale: float) -> float:
    vals: list[float] = []
    for name in components:
        raw = component_means.get(name)
        if raw is None:
            vals.append(0.0)
        else:
            vals.append(min(1.0, max(0.0, float(raw) / max(1.0, float(scale)))))
    if not vals:
        return 0.0
    return float(statistics.mean(vals))


def _profile_static_report(
    *,
    spec: ProfileSpec,
    batch_summary_path: Path,
    expected_seeds: list[int],
) -> dict[str, Any]:
    owner = _static_geometry_owner(spec)
    factor_metadata = {
        "scenario_cell_id": spec.scenario_cell_id,
        "geometry_factor_level": spec.geometry_factor_level,
        "task_pressure_factor_level": spec.task_pressure_factor_level,
        "static_geometry_owner_profile_id": owner.profile,
        "static_geometry_owner_alias": owner.alias,
        "static_geometry_manifest_reused": owner.profile != spec.profile,
        "task_pressure_overlay_id": spec.task_pressure_overlay_id,
        "task_pressure_overlay_applied_in_static_stage": False,
        "telemetry_only_axes": list(spec.telemetry_only_axes),
        "detector_strata_axes": list(spec.detector_strata_axes),
        "descriptor_causality_probe_allowed": spec.descriptor_causality_probe_allowed,
    }
    if not batch_summary_path.is_file():
        return {
            "profile": spec.profile,
            "alias": spec.alias,
            "profile_role": spec.profile_role,
            "intended_use": spec.intended_use,
            "combination_id": spec.combination_id,
            "hypothesis_axes": list(spec.hypothesis_axes),
            "runtime_intervention_axes": list(spec.runtime_intervention_axes),
            "proposal_axes": list(spec.proposal_axes),
            "actoroff_micro_probe_allowed": spec.actoroff_micro_probe_allowed,
            **factor_metadata,
            "artifact_status": "missing_batch_summary",
            "batch_summary": _rel(batch_summary_path),
            "static_sanity_gate_pass": False,
            "eligible_for_train_side_actoroff_micro": False,
            "failure_reasons": ["missing_batch_summary"],
        }
    batch = _read_json(batch_summary_path)
    manifest_index_path = _resolve(str(batch.get("manifest_index") or ""))
    manifest_index = _read_json(manifest_index_path) if manifest_index_path.is_file() else {}
    constraints = manifest_index.get("constraints") or {}
    layout_count = _safe_int(manifest_index.get("layout_count"))
    target_count_values = manifest_index.get("target_counts") or []
    target_count = _safe_int(target_count_values[0]) if target_count_values else 32
    component_totals = constraints.get("challenge_family_component_totals") or {}
    layout_counts = _component_layout_counts(manifest_index)
    component_means = {
        name: _mean([float(value) for value in values])
        for name, values in sorted(layout_counts.items())
    }
    component_mins = {
        name: min(values) if values else None
        for name, values in sorted(layout_counts.items())
    }
    proposal_scores = _proposal_score_summary(manifest_index)
    target_set_hashes_by_seed = _profile_target_set_hashes(manifest_index)
    actual_seeds = _manifest_seed_values(manifest_index)
    f9_mean = _safe_float(
        proposal_scores["f9_ambiguity_cluster_symmetry_breaking_proposal_score"].get("mean"),
        default=0.0,
    )
    runtime_correlate_proxy_score = _count_pressure_score(
        component_means,
        RUNTIME_CORRELATE_COMPONENTS,
        scale=max(4.0, target_count / 4.0),
    )
    geometry_proxy_score = _count_pressure_score(
        component_means,
        GEOMETRY_PROXY_COMPONENTS,
        scale=max(4.0, target_count / 4.0),
    )
    combined_static_proxy_score = float(
        0.45 * geometry_proxy_score
        + 0.45 * runtime_correlate_proxy_score
        + 0.10 * min(1.0, f9_mean)
    )
    obstacle_summary = batch.get("obstacle_summary") or {}
    visibility_summary = batch.get("visibility_summary") or {}
    leakage_summary = batch.get("leakage_summary") or {}
    diversity_summary = batch.get("diversity_summary") or {}
    failures: list[str] = []
    if str(batch.get("gate_status")) != "pass":
        failures.append("batch_gate_not_pass")
    if str(batch.get("aggregate_gate_status")) != "pass_selected_family_static_audits":
        failures.append("aggregate_gate_not_pass")
    if _safe_int(obstacle_summary.get("obstacle_overlap_failure_count")) != 0:
        failures.append("obstacle_overlap_failure")
    if _safe_int(obstacle_summary.get("visual_obstacle_overlap_failure_count")) != 0:
        failures.append("visual_obstacle_overlap_failure")
    if _safe_int(visibility_summary.get("public_frontier_contract_failure_count")) != 0:
        failures.append("visibility_frontier_contract_failure")
    if _safe_int(leakage_summary.get("hidden_target_coordinate_hit_count")) != 0:
        failures.append("hidden_target_coordinate_leakage")
    if _safe_int(leakage_summary.get("forbidden_key_hit_count")) != 0:
        failures.append("forbidden_key_leakage")
    if diversity_summary and _safe_int(diversity_summary.get("duplicate_target_set_hash_count")) != 0:
        failures.append("duplicate_target_set_hash")
    if actual_seeds != sorted(int(seed) for seed in expected_seeds):
        failures.append("manifest_seed_set_mismatch")
    if str(constraints.get("selected_composite_profile") or "") != owner.profile:
        failures.append("selected_profile_metadata_mismatch")

    static_sanity_gate_pass = not failures
    return {
        "profile": spec.profile,
        "alias": spec.alias,
        "profile_role": spec.profile_role,
        "combination_id": spec.combination_id,
        "hypothesis_axes": list(spec.hypothesis_axes),
        "runtime_intervention_axes": list(spec.runtime_intervention_axes),
        "proposal_axes": list(spec.proposal_axes),
        "actoroff_micro_probe_allowed": spec.actoroff_micro_probe_allowed,
        **factor_metadata,
        "family_stem_label": spec.family_stem_label,
        "intended_use": spec.intended_use,
        "artifact_status": "present",
        "batch_summary": _rel(batch_summary_path),
        "manifest_index": _rel(manifest_index_path),
        "selected_composite_profile_recorded": constraints.get("selected_composite_profile"),
        "selected_family_components": constraints.get("selected_family_components"),
        "diagnostic_family_components": constraints.get("diagnostic_family_components"),
        "component_totals": component_totals,
        "component_mean_count_per_layout": component_means,
        "component_min_count_per_layout": component_mins,
        "target_set_hashes_by_seed": target_set_hashes_by_seed,
        "target_set_signature_sha256": hashlib.sha256(
            json.dumps(target_set_hashes_by_seed, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        ).hexdigest(),
        "proposal_score_summary": proposal_scores,
        "runtime_correlate_proxy_score": runtime_correlate_proxy_score,
        "geometry_proxy_score": geometry_proxy_score,
        "combined_static_proxy_score": combined_static_proxy_score,
        "static_proxy_scores_are_mechanism_evidence": False,
        "layout_count": layout_count,
        "actual_seeds": actual_seeds,
        "expected_seeds": list(expected_seeds),
        "seed_count": _safe_int(batch.get("seed_count")),
        "target_counts": target_count_values,
        "obstacle_summary": obstacle_summary,
        "visibility_summary": visibility_summary,
        "leakage_summary": leakage_summary,
        "diversity_summary": diversity_summary,
        "static_sanity_gate_pass": bool(static_sanity_gate_pass),
        "eligible_for_train_side_actoroff_micro": False,
        "failure_reasons": failures,
        "diagnostic_warnings": (
            ["f2_opening_los_count_zero; do not claim opening-aware family support"]
            if _safe_int(component_totals.get("f2_opening_los")) == 0
            else []
        ),
        "claim_boundary": [
            "Static profile sanity is not runtime headroom evidence.",
            "A legal scenario block still needs a G0-versus-G1 geometry effect and exact T0/T1 manifest reuse within each G level.",
            "Only the two T1 cells can enter bounded train-side actor-off micro collection; G1T0 goes to descriptor causality instead.",
            "F7/F8 are proposals; F9 static score is metadata for a runtime detector/evaluation stratum, not a generation factor.",
            "F4/F5 static correlates cannot establish runtime mechanisms, and F6 remains telemetry-only for new claims.",
        ],
    }


def _component_rate_vector(report: dict[str, Any]) -> dict[str, float]:
    totals = report.get("component_totals") or {}
    layout_count = max(1, _safe_int(report.get("layout_count")))
    target_counts = report.get("target_counts") or []
    target_count = max(1, _safe_int(target_counts[0]) if target_counts else 1)
    denominator = float(layout_count * target_count)
    return {
        name: _safe_float(totals.get(name)) / denominator
        for name in (
            "f1_altitude_decoupled",
            "f2_opening_los",
            "f3_far_sector_tail",
            "f4_chain_continuity",
            "f5_post_confirm_debt",
            "f6_decoy_coverage",
        )
    }


def _proposal_mean_vector(report: dict[str, Any]) -> dict[str, float]:
    summary = report.get("proposal_score_summary") or {}
    return {
        key: _safe_float((summary.get(key) or {}).get("mean"))
        for key in PROPOSAL_SCORE_KEYS
    }


def _l1(lhs: dict[str, float], rhs: dict[str, float]) -> float:
    return float(sum(abs(float(lhs.get(key, 0.0)) - float(rhs.get(key, 0.0))) for key in sorted(set(lhs) | set(rhs))))


def _load_report_target_sets(report: dict[str, Any]) -> dict[str, set[tuple[float, float, float]]]:
    manifest_index_path = _resolve(str(report.get("manifest_index") or ""))
    if not manifest_index_path.is_file():
        return {}
    return _profile_target_sets(_read_json(manifest_index_path))


def _pair_static_metrics(lhs: dict[str, Any], rhs: dict[str, Any]) -> dict[str, Any]:
    lhs_sets = _load_report_target_sets(lhs)
    rhs_sets = _load_report_target_sets(rhs)
    shared = sorted(set(lhs_sets) & set(rhs_sets))
    jaccards = [_target_jaccard(lhs_sets[seed], rhs_sets[seed]) for seed in shared]
    mean_jaccard = _mean(jaccards)
    return {
        "lhs_alias": str(lhs.get("alias")),
        "rhs_alias": str(rhs.get("alias")),
        "shared_seed_count": len(shared),
        "mean_target_jaccard": mean_jaccard,
        "mean_target_membership_change": (
            None if mean_jaccard is None else float(1.0 - mean_jaccard)
        ),
        "per_seed_target_hash_equal": all(
            (lhs.get("target_set_hashes_by_seed") or {}).get(seed)
            == (rhs.get("target_set_hashes_by_seed") or {}).get(seed)
            for seed in shared
        ),
        "same_manifest_index_path": str(lhs.get("manifest_index") or "")
        == str(rhs.get("manifest_index") or ""),
        "component_rate_l1_manipulation_check_only": _l1(
            _component_rate_vector(lhs), _component_rate_vector(rhs)
        ),
        "proposal_mean_l1_manipulation_check_only": _l1(
            _proposal_mean_vector(lhs), _proposal_mean_vector(rhs)
        ),
    }


def _apply_scenario_factorial_gate(
    profile_reports: list[dict[str, Any]],
    *,
    contract: dict[str, Any],
    evidence_scope: str,
) -> dict[str, Any]:
    profile_contract = contract.get("profile_contract") or {}
    thresholds = profile_contract.get("scenario_factorial_static_gate") or {}
    min_shared = int(thresholds.get("minimum_shared_seed_count", 8))
    max_geometry_jaccard = float(thresholds.get("maximum_mean_target_jaccard_g0_vs_g1", 0.90))
    required_cells = ["G0T0", "G0T1", "G1T0", "G1T1"]
    by_cell = {
        str(item.get("scenario_cell_id")): item
        for item in profile_reports
        if item.get("scenario_cell_id")
    }
    anchors = [item for item in profile_reports if item.get("profile_role") == "historical_anchor"]
    missing_cells = [cell for cell in required_cells if cell not in by_cell]
    block_failures: list[str] = []
    if len(anchors) != 1:
        block_failures.append("exactly_one_v2b_historical_anchor_required")
    elif not bool(anchors[0].get("static_sanity_gate_pass")):
        block_failures.append("v2b_historical_anchor_static_audit_failed")
    if missing_cells:
        block_failures.append("incomplete_scenario_factorial_block")

    for item in profile_reports:
        item["eligible_for_train_side_actoroff_micro"] = False
        item["eligible_for_descriptor_causality_smoke"] = False
        item["eligibility_failure_reasons"] = []
        item["recommended_next_action"] = "retain_as_historical_anchor" if item in anchors else "await_complete_scenario_gate"

    geometry_effect: dict[str, Any] = {}
    manifest_sharing: list[dict[str, Any]] = []
    geometry_effect_pass = False
    manifest_sharing_pass = False
    if not missing_cells:
        geometry_effect = _pair_static_metrics(by_cell["G0T0"], by_cell["G1T0"])
        geometry_effect_pass = (
            int(geometry_effect["shared_seed_count"]) >= min_shared
            and geometry_effect["mean_target_jaccard"] is not None
            and float(geometry_effect["mean_target_jaccard"]) <= max_geometry_jaccard
        )
        geometry_effect["gate_pass"] = bool(geometry_effect_pass)
        geometry_effect["decision_uses_component_or_proposal_scores"] = False
        for lhs_cell, rhs_cell in (("G0T0", "G0T1"), ("G1T0", "G1T1")):
            pair = _pair_static_metrics(by_cell[lhs_cell], by_cell[rhs_cell])
            pair["cells"] = [lhs_cell, rhs_cell]
            pair["gate_pass"] = bool(
                int(pair["shared_seed_count"]) >= min_shared
                and bool(pair["per_seed_target_hash_equal"])
                and bool(pair["same_manifest_index_path"])
                and pair["mean_target_jaccard"] == 1.0
            )
            manifest_sharing.append(pair)
        manifest_sharing_pass = all(bool(item["gate_pass"]) for item in manifest_sharing)
        if not geometry_effect_pass:
            block_failures.append("g0_g1_geometry_effect_below_threshold")
        if not manifest_sharing_pass:
            block_failures.append("within_g_t0_t1_manifest_identity_failed")
        if any(not bool(by_cell[cell].get("static_sanity_gate_pass")) for cell in required_cells):
            block_failures.append("scenario_cell_static_audit_failed")
    if evidence_scope != "profile_holdout_eligibility":
        block_failures.append("calibration_debug_cannot_unlock_collection")

    static_block_pass = not block_failures
    actoroff_aliases: list[str] = []
    descriptor_aliases: list[str] = []
    if not missing_cells:
        for cell in required_cells:
            item = by_cell[cell]
            failures = list(block_failures)
            if cell.endswith("T1"):
                if not bool(item.get("actoroff_micro_probe_allowed")):
                    failures.append("t1_actoroff_probe_not_permitted_by_behavior_contract")
                eligible_actoroff = not failures
                item["eligible_for_train_side_actoroff_micro"] = eligible_actoroff
                item["recommended_next_action"] = (
                    "eligible_for_bounded_actoroff_manifest_precheck"
                    if eligible_actoroff
                    else "repair_scenario_gate_before_actoroff"
                )
                if eligible_actoroff:
                    actoroff_aliases.append(str(item.get("alias")))
            elif cell == "G1T0":
                if not bool(item.get("descriptor_causality_probe_allowed")):
                    failures.append("descriptor_causality_probe_not_permitted_by_behavior_contract")
                eligible_descriptor = not failures
                item["eligible_for_descriptor_causality_smoke"] = eligible_descriptor
                item["recommended_next_action"] = (
                    "eligible_for_descriptor_causality_smoke"
                    if eligible_descriptor
                    else "repair_scenario_gate_before_descriptor_smoke"
                )
                if eligible_descriptor:
                    descriptor_aliases.append(str(item.get("alias")))
            elif cell == "G0T0":
                item["recommended_next_action"] = "retain_as_generator_neutral_factorial_control"
            item["eligibility_failure_reasons"] = failures

    return {
        "design_id": str(
            (BEHAVIOR_PRESSURE_CONTRACT.get("scenario_factorial_design") or {}).get("design_id")
        ),
        "evidence_scope": evidence_scope,
        "required_cells": required_cells,
        "missing_cells": missing_cells,
        "historical_anchor_alias": str(anchors[0].get("alias")) if len(anchors) == 1 else None,
        "geometry_effect": geometry_effect,
        "within_geometry_manifest_sharing": manifest_sharing,
        "static_block_pass": static_block_pass,
        "block_failure_reasons": block_failures,
        "actoroff_eligible_aliases": actoroff_aliases,
        "actoroff_eligible_count": len(actoroff_aliases),
        "descriptor_causality_eligible_aliases": descriptor_aliases,
        "descriptor_causality_eligible_count": len(descriptor_aliases),
        "maximum_actoroff_profiles": 2,
        "thresholds": {
            "minimum_shared_seed_count": min_shared,
            "maximum_mean_target_jaccard_g0_vs_g1": max_geometry_jaccard,
            "within_g_t0_t1_exact_manifest_identity_required": True,
        },
        "gate_note": (
            "Scenario G0 versus G1 must show a preregistered target-membership effect, while T0 and T1 "
            "must reuse the exact same manifest within G. Component/proposal scores are reported only as "
            "manipulation checks. The separate method Q-by-R design is not evaluated here."
        ),
    }


def _markdown_summary(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# T32 Plan02 Scenario G-by-T Static Holdout Summary")
    lines.append("")
    lines.append(f"created_utc: `{report.get('created_utc')}`")
    lines.append(f"gate_status: `{report.get('gate_status')}`")
    lines.append("")
    lines.append(f"evidence_scope: `{report.get('evidence_scope')}`")
    lines.append("")
    lines.append("## Scenario cells and historical anchor")
    lines.append("")
    lines.append("| profile | role | scenario cell | geometry owner | legal | actor-off | descriptor | next |")
    lines.append("|---|---|---|---|---:|---:|---:|---|")
    for item in report.get("profile_reports") or []:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{item.get('profile')}`",
                    str(item.get("profile_role")),
                    str(item.get("scenario_cell_id") or "anchor"),
                    str(item.get("static_geometry_owner_alias")),
                    str(bool(item.get("static_sanity_gate_pass"))),
                    str(bool(item.get("eligible_for_train_side_actoroff_micro"))),
                    str(bool(item.get("eligible_for_descriptor_causality_smoke"))),
                    str(item.get("recommended_next_action")),
                ]
            )
            + " |"
        )
    lines.append("")
    gate = report.get("scenario_factorial_gate") or {}
    if gate:
        lines.append("## Scenario G-by-T gate")
        lines.append("")
        geometry = gate.get("geometry_effect") or {}
        lines.append(
            f"static_block_pass: `{bool(gate.get('static_block_pass'))}`, "
            f"G0/G1 mean Jaccard: `{geometry.get('mean_target_jaccard')}`, "
            f"actor-off T1 cells: `{_safe_int(gate.get('actoroff_eligible_count'))}`, "
            f"descriptor G1T0 cells: `{_safe_int(gate.get('descriptor_causality_eligible_count'))}`"
        )
        lines.append("")
        lines.append(f"- {gate.get('gate_note')}")
        lines.append("")
    lines.append("## Boundary")
    lines.append("")
    for item in report.get("claim_boundary") or []:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines) + "\n"


def _summarize(args: argparse.Namespace, profiles: list[ProfileSpec]) -> dict[str, Any]:
    contract = load_t32_machine_contract()
    expected_seeds = _parse_seed_spec(str(args.seeds))
    evidence_scope = _static_seed_scope(
        expected_seeds,
        contract=contract,
        allow_calibration_debug=bool(args.allow_calibration_seeds_debug),
    )
    profile_reports = [
        _profile_static_report(
            spec=spec,
            batch_summary_path=_batch_summary_path(str(args.base_tag), spec),
            expected_seeds=expected_seeds,
        )
        for spec in profiles
    ]
    scenario_factorial_gate = _apply_scenario_factorial_gate(
        profile_reports,
        contract=contract,
        evidence_scope=evidence_scope,
    )
    static_audit_pass_count = sum(1 for item in profile_reports if bool(item.get("static_sanity_gate_pass")))
    eligible_count = int(scenario_factorial_gate.get("actoroff_eligible_count", 0))
    descriptor_count = int(scenario_factorial_gate.get("descriptor_causality_eligible_count", 0))
    if evidence_scope != "profile_holdout_eligibility":
        gate_status = "diagnostic_only_calibration_no_unlock"
    elif bool(scenario_factorial_gate.get("static_block_pass")) and eligible_count == 2 and descriptor_count == 1:
        gate_status = "pass_static_profile_eligibility"
    else:
        gate_status = "fail_static_profile_eligibility_or_not_run"
    report = {
        "schema": "md_qd_swarm_t32_plan02_profile_static_control_v3",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        # ``machine_contract_sha256`` remains a backward-compatible alias for
        # the contract under which this summary artifact was created.  A later
        # reinterpretation must never replace that provenance hash; it adds an
        # explicit interpretation binding instead.
        "machine_contract_sha256": str(contract["_contract_sha256"]),
        "artifact_contract_sha256": str(contract["_contract_sha256"]),
        "artifact_contract_version": str(contract.get("contract_version")),
        "interpretation_contract_sha256": str(contract["_contract_sha256"]),
        "interpretation_contract_version": str(contract.get("contract_version")),
        "artifact_contract_differs_from_current": False,
        "contract_binding_semantics": (
            "machine_contract_sha256/artifact_contract_sha256 identify the artifact-generation "
            "contract; interpretation_contract_* identify the current contract used to interpret "
            "the artifact. Reinterpretation may add metadata but must not rewrite generation provenance."
        ),
        "base_tag": str(args.base_tag),
        "seeds": str(args.seeds),
        "seed_values": expected_seeds,
        "evidence_scope": evidence_scope,
        "profile_count": len(profile_reports),
        "static_audit_pass_count": int(static_audit_pass_count),
        "eligible_candidate_count": eligible_count,
        "descriptor_causality_candidate_count": descriptor_count,
        "gate_status": gate_status,
        "scientific_best_profile_selected": False,
        "selection_decision": None,
        "profile_reports": profile_reports,
        "scenario_factorial_gate": scenario_factorial_gate,
        "claim_boundary": [
            "Static evidence checks the scenario G-by-T block: G0/G1 geometry effect plus exact T0/T1 manifest identity within G. It does not choose a scientifically best profile.",
            "The v2b distribution is a historical anchor outside the factorial block; G0 is generator-neutral/base after legality filtering and is not a realism-neutral distribution.",
            "Exactly the two T1 scenario cells may enter bounded actor-off manifest precheck; G1T0 follows the descriptor-causality branch and consumes no actor-off row budget.",
            "Scenario G-by-T and method Q-by-R are separate designs. This static summary contains no method-factorial result.",
            "This summary never authorizes forced oracle scaling, retraining, validation64, blind128, or Phase04/05.",
            "T1 is F4/F5 plus the frozen public hard-negative source. F9 is only a detector/oracle stratum and F6 is telemetry-only across all cells.",
            "T1 static eligibility permits only an at-most-8-row train-side actor-off micro probe per cell; current runtime-readiness hashes and source-ready axes remain mandatory in the JobManifest.",
        ],
    }
    out_dir = _output_dir(str(args.base_tag))
    _write_json(out_dir / "profile_static_sanity_summary.json", report)
    _write_text(out_dir / "profile_static_sanity_summary.md", _markdown_summary(report))
    return report


def _run_logged(name: str, command: list[str], log_path: Path) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        log.write(f"$ {' '.join(command)}\n")
        log.write(f"started_utc={datetime.now(timezone.utc).isoformat()}\n\n")
        log.flush()
        proc = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, text=True)
    duration_s = time.perf_counter() - started
    return {
        "name": name,
        "returncode": int(proc.returncode),
        "duration_s": float(duration_s),
        "log_path": _rel(log_path),
        "command": command,
    }


def _run_batches(args: argparse.Namespace, profiles: list[ProfileSpec]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    out_dir = _output_dir(str(args.base_tag))
    pending: list[tuple[ProfileSpec, list[str], Path]] = []
    geometry_owners = _unique_static_geometry_owners(profiles)
    for spec in geometry_owners:
        batch_summary = _batch_summary_path(str(args.base_tag), spec)
        if batch_summary.is_file() and not bool(args.force):
            results.append(
                {
                    "name": spec.alias,
                    "returncode": 0,
                    "skipped_existing_batch_summary": True,
                    "batch_summary": _rel(batch_summary),
                    "command": _runner_command(args, spec),
                }
            )
            continue
        pending.append((spec, _runner_command(args, spec), out_dir / "logs" / f"{spec.alias}.log"))

    max_workers = max(1, int(args.max_parallel_profiles))
    if max_workers <= 1:
        for spec, command, log_path in pending:
            result = _run_logged(spec.alias, command, log_path)
            results.append(result)
            if int(result["returncode"]) != 0 and not bool(args.keep_going):
                break
    else:
        # Profile-level parallelism is intentionally coarse: each profile wrapper
        # still owns its own generation/audit/gate files and logs.
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_to_spec = {
                pool.submit(_run_logged, spec.alias, command, log_path): spec
                for spec, command, log_path in pending
            }
            for future in as_completed(future_to_spec):
                spec = future_to_spec[future]
                try:
                    result = future.result()
                except BaseException as exc:
                    result = {
                        "name": spec.alias,
                        "returncode": 98,
                        "exception": repr(exc),
                        "log_path": _rel(out_dir / "logs" / f"{spec.alias}.log"),
                        "command": _runner_command(args, spec),
                    }
                results.append(result)
        results.sort(key=lambda item: str(item.get("name")))
    _write_json(
        out_dir / "profile_static_sanity_run_results.json",
        {
            "schema": "md_qd_swarm_t32_plan02_profile_static_control_run_results_v2",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "base_tag": str(args.base_tag),
            "evidence_scope": str(args.evidence_scope),
            "machine_contract_sha256": str(args.machine_contract_sha256),
            "max_parallel_profiles": int(max_workers),
            "logical_profile_count": len(profiles),
            "unique_static_geometry_batch_count": len(geometry_owners),
            "parallel_failure_boundary": [
                "A nonzero returncode is a profile batch execution failure, not an algorithm failure.",
                "Missing row/gate artifacts must be debugged before using the profile for collection or retraining.",
            ],
            "results": results,
        },
    )
    return results


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["commands", "run", "summarize", "all"], default="commands")
    parser.add_argument("--base-tag", default=DEFAULT_BASE_TAG)
    parser.add_argument("--profiles", default=",".join(DEFAULT_PROFILES))
    parser.add_argument("--seeds", default=DEFAULT_SEEDS)
    parser.add_argument("--target-counts", default="32")
    parser.add_argument("--python", default=str(DEFAULT_PYTHON))
    parser.add_argument("--isaaclab-bat", default=r"C:\Users\Administrator\IsaacLab\isaaclab.bat")
    parser.add_argument(
        "--opening-aware-geometry-dir",
        default=str(ROOT / "paper_notes" / "opening_aware_city_geometry_20260704_seed0108_liveartifact_v2"),
    )
    parser.add_argument("--target-candidate-xy-step-m", type=float, default=4.0)
    parser.add_argument("--max-selection-attempts", type=int, default=8)
    parser.add_argument("--nearest-challenge-selection-pool-size", type=int, default=6)
    parser.add_argument("--nearest-challenge-selection-score-window", type=float, default=0.12)
    parser.add_argument("--min-diversity-layout-count", type=int, default=4)
    parser.add_argument("--max-parallel-profiles", type=int, default=4)
    parser.add_argument(
        "--allow-calibration-seeds-debug",
        action="store_true",
        help="Reproduce old calibration diagnostics without creating eligibility or collection unlocks.",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--keep-going", action="store_true")
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    requested_python = _resolve(args.python)
    if not requested_python.is_file():
        raise FileNotFoundError(f"--python does not exist: {requested_python}")
    if Path(sys.executable).resolve() != requested_python.resolve():
        raise RuntimeError(
            "Static-sanity orchestrator interpreter mismatch. Launch with "
            f"{requested_python}, not {Path(sys.executable).resolve()}."
        )
    contract = load_t32_machine_contract()
    seed_values = _parse_seed_spec(str(args.seeds))
    args.evidence_scope = _static_seed_scope(
        seed_values,
        contract=contract,
        allow_calibration_debug=bool(args.allow_calibration_seeds_debug),
    )
    args.machine_contract_sha256 = str(contract["_contract_sha256"])
    max_parallel_allowed = int(
        (contract.get("resource_contract") or {}).get("maximum_parallel_isaac_processes", 4)
    )
    if int(args.max_parallel_profiles) > max_parallel_allowed:
        raise ValueError(
            f"--max-parallel-profiles={args.max_parallel_profiles} exceeds machine-contract cap "
            f"{max_parallel_allowed}"
        )
    profiles = _parse_profiles(str(args.profiles))
    out_dir = _output_dir(str(args.base_tag))
    geometry_owners = _unique_static_geometry_owners(profiles)
    commands = [
        {
            "static_geometry_owner_profile": owner.profile,
            "static_geometry_owner_alias": owner.alias,
            "owner_role": owner.profile_role,
            "applies_to_logical_profiles": [
                spec.profile
                for spec in profiles
                if spec.static_geometry_owner_profile_id == owner.profile
            ],
            "applies_to_scenario_cells": [
                spec.scenario_cell_id
                for spec in profiles
                if spec.static_geometry_owner_profile_id == owner.profile and spec.scenario_cell_id
            ],
            "family_stem_label": owner.family_stem_label,
            "batch_summary": _rel(_batch_summary_path(str(args.base_tag), owner)),
            "command": _runner_command(args, owner),
        }
        for owner in geometry_owners
    ]
    logical_profiles = [
        {
            "profile": spec.profile,
            "alias": spec.alias,
            "profile_role": spec.profile_role,
            "combination_id": spec.combination_id,
            "scenario_cell_id": spec.scenario_cell_id,
            "geometry_factor_level": spec.geometry_factor_level,
            "task_pressure_factor_level": spec.task_pressure_factor_level,
            "static_geometry_owner_profile_id": spec.static_geometry_owner_profile_id,
            "task_pressure_overlay_id": spec.task_pressure_overlay_id,
            "runtime_intervention_axes": list(spec.runtime_intervention_axes),
            "detector_strata_axes": list(spec.detector_strata_axes),
            "telemetry_only_axes": list(spec.telemetry_only_axes),
            "actoroff_micro_probe_allowed": spec.actoroff_micro_probe_allowed,
            "descriptor_causality_probe_allowed": spec.descriptor_causality_probe_allowed,
        }
        for spec in profiles
    ]
    scenario_blocks = [
        {
            "base_seed": seed,
            "historical_anchor": next(
                spec.profile for spec in profiles if spec.profile_role == "historical_anchor"
            ),
            "scenario_cells": {
                str(spec.scenario_cell_id): {
                    "logical_profile": spec.profile,
                    "static_geometry_owner_profile_id": spec.static_geometry_owner_profile_id,
                    "task_pressure_overlay_id": spec.task_pressure_overlay_id,
                }
                for spec in profiles
                if spec.scenario_cell_id
            },
        }
        for seed in seed_values
    ]
    _write_json(
        out_dir / "planned_profile_static_sanity_commands.json",
        {
            "schema": "md_qd_swarm_t32_plan02_profile_static_control_commands_v2",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "base_tag": str(args.base_tag),
            "seeds": str(args.seeds),
            "seed_values": seed_values,
            "evidence_scope": str(args.evidence_scope),
            "machine_contract_sha256": str(args.machine_contract_sha256),
            "max_parallel_profiles": int(args.max_parallel_profiles),
            "logical_profile_count": len(profiles),
            "scenario_cell_count": sum(1 for spec in profiles if spec.scenario_cell_id),
            "unique_static_geometry_batch_count": len(commands),
            "logical_profiles": logical_profiles,
            "scenario_blocks": scenario_blocks,
            "commands": commands,
            "claim_boundary": [
                "Commands launch static target manifest/audit batches only.",
                "They do not start actor-off collection, forced oracle, or retraining.",
                "The v2b profile is a historical anchor outside the scenario factorial; it is not G0.",
                "G0 is generator-neutral/base after legality filtering, not a real-world or SAREnv-calibrated neutral distribution.",
                "Five logical profiles map to four scenario cells plus the v2b anchor, but only three unique static geometry batches are generated.",
                "G0T0/G0T1 and G1T0/G1T1 bind the exact same owner manifest within G; T1 is applied only at runtime.",
                "Scenario G-by-T and method Q-by-R are different 2x2 designs; this command artifact contains no method evidence.",
                "Legacy v3 aliases are calibration-only and cannot unlock collection.",
                "The default heavy run uses geometry-owner parallelism subject to --max-parallel-profiles.",
            ],
        },
    )
    if args.stage == "commands":
        print(
            json.dumps(
                {
                    "stage": "commands",
                    "evidence_scope": str(args.evidence_scope),
                    "command_count": len(commands),
                    "logical_profile_count": len(profiles),
                    "scenario_cell_count": sum(1 for spec in profiles if spec.scenario_cell_id),
                    "output_dir": _rel(out_dir),
                },
                indent=2,
            )
        )
        return 0

    run_failed = False
    if args.stage in {"run", "all"}:
        results = _run_batches(args, profiles)
        run_failed = any(int(item.get("returncode", 1)) != 0 for item in results)
        if run_failed and args.stage == "run":
            print(json.dumps({"stage": args.stage, "run_status": "fail", "output_dir": _rel(out_dir)}, indent=2))
            return 1

    if args.stage in {"summarize", "all"}:
        report = _summarize(args, profiles)
        print(
            json.dumps(
                {
                    "stage": args.stage,
                    "gate_status": report["gate_status"],
                    "scientific_best_profile_selected": False,
                    "eligible_candidate_count": report.get("eligible_candidate_count"),
                    "actoroff_eligible_aliases": (
                        report.get("scenario_factorial_gate") or {}
                    ).get("actoroff_eligible_aliases"),
                    "descriptor_causality_eligible_aliases": (
                        report.get("scenario_factorial_gate") or {}
                    ).get("descriptor_causality_eligible_aliases"),
                    "output_dir": _rel(out_dir),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        if run_failed:
            return 1
        return 0 if str(report.get("gate_status")) == "pass_static_profile_eligibility" else 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
