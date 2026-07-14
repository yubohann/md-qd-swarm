"""Build and validate a public-only T32 morphology-stratum calibration input.

The artifact is intentionally narrower than a T32 target generator.  It binds
the local SAREnv source-control fit/holdout split to a deterministic surface of
public candidate cells derived from public T32 volume, starts, and geometry
boxes.  It never reads evaluator-hidden manifests, never creates targets, and
never uses policy returns or proposed-method outcomes.  Its uniform candidate
mass is a calibration input, not an empirical realism calibration or a
promotion artifact.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from run_t32_sarenv_neutral_mapping_interface_smoke import (
    DEFAULT_MACHINE_CONTRACT,
    DEFAULT_REALISM_REGISTRY,
    DEFAULT_SOURCE_CONTROL,
    GEOMETRY_SCHEMA,
    MACHINE_CONTRACT_SCHEMA,
    MAPPING_VERSION,
    PUBLIC_MANIFEST_SCHEMA,
    REALISM_REGISTRY_SCHEMA,
    ROOT,
    SOURCE_SCHEMA,
    _canonical_sha256,
    _finite_float,
    _inside_box,
    _read_json,
    _rel,
    _sha256,
    _validate_geometry,
    _validate_public_manifest,
)


SCHEMA = "md_qd_swarm_t32_sarenv_public_morphology_support_v1"
DEFAULT_OUTPUT = (
    ROOT
    / "paper_notes"
    / "t32_sarenv_public_morphology_support_20260711"
    / "public_morphology_support.json"
)
FORBIDDEN_CANDIDATE_KEYS = {
    "targets",
    "target_coordinates",
    "hidden_manifest_path",
    "evaluator_hidden_target_manifest",
    "method_outcomes",
    "policy_returns",
    "proposed_method_outcomes",
}
REQUIRED_CANDIDATE_KEYS = {
    "candidate_id",
    "xyz_m",
    "uniform_calibration_mass",
    "public_height_stratum",
    "public_radial_stratum",
    "public_morphology_stratum",
    "radial_fraction_from_public_start_centroid",
    "nearest_public_hard_structure_clearance_m",
    "nearest_public_opening_or_glass_clearance_m",
}


def _root_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _point_box_distance(point: tuple[float, float, float], box: dict[str, Any]) -> float:
    lower = box["min"]
    upper = box["max"]
    squared = 0.0
    for coordinate, lo, hi in zip(point, lower, upper, strict=True):
        if coordinate < lo:
            squared += (lo - coordinate) ** 2
        elif coordinate > hi:
            squared += (coordinate - hi) ** 2
    return math.sqrt(squared)


def _public_morphology_stratum(
    *,
    nearest_hard_clearance_m: float,
    nearest_soft_clearance_m: float,
    hard_adjacency_m: float,
    opening_adjacency_m: float,
) -> str:
    if nearest_hard_clearance_m <= hard_adjacency_m:
        return "public_hard_structure_adjacency"
    if nearest_soft_clearance_m <= opening_adjacency_m:
        return "public_opening_or_glass_adjacency"
    return "public_clear_support"


def _public_radial_stratum(radial_fraction: float) -> str:
    if radial_fraction < 1.0 / 3.0:
        return "public_radial_near"
    if radial_fraction < 2.0 / 3.0:
        return "public_radial_middle"
    return "public_radial_far"


def _hard_box_proximity_diagnostics(
    candidates: list[dict[str, Any]],
    hard_boxes: list[dict[str, Any]],
    *,
    hard_adjacency_m: float,
) -> list[dict[str, Any]]:
    nearest_counts = [0 for _ in hard_boxes]
    near_counts = [0 for _ in hard_boxes]
    for candidate in candidates:
        point = tuple(float(value) for value in candidate["xyz_m"])
        distances = [_point_box_distance(point, box) for box in hard_boxes]
        nearest_index = min(range(len(distances)), key=lambda index: distances[index])
        nearest_counts[nearest_index] += 1
        if distances[nearest_index] <= hard_adjacency_m:
            near_counts[nearest_index] += 1
    rows: list[dict[str, Any]] = []
    for index, box in enumerate(hard_boxes):
        provenance = box.get("morphology_diagnostic") or {}
        rows.append(
            {
                "public_hard_box_id": str(provenance.get("public_hard_box_id") or f"public_hard_box_{index:02d}"),
                "geometry_class": str(provenance.get("geometry_class") or ""),
                "classification_reason": str(provenance.get("classification_reason") or ""),
                "source": str(provenance.get("source") or ""),
                "path_tail": str(provenance.get("path_tail") or ""),
                "size_m": list(provenance.get("size_m") or []),
                "nearest_candidate_count": nearest_counts[index],
                "nearest_candidate_fraction": nearest_counts[index] / len(candidates),
                "nearest_within_hard_adjacency_count": near_counts[index],
                "nearest_within_hard_adjacency_fraction": near_counts[index] / len(candidates),
            }
        )
    return sorted(
        rows,
        key=lambda row: (
            -int(row["nearest_within_hard_adjacency_count"]),
            str(row["public_hard_box_id"]),
        ),
    )


def _source_feature_means(rows: list[dict[str, Any]]) -> dict[str, float]:
    feature_names = sorted(
        {
            str(name)
            for row in rows
            for name in (row.get("normalized_feature_type_probability_mass") or {})
        }
    )
    if not rows:
        return {name: 0.0 for name in feature_names}
    return {
        name: float(
            sum(
                float((row.get("normalized_feature_type_probability_mass") or {}).get(name, 0.0))
                for row in rows
            )
            / len(rows)
        )
        for name in feature_names
    }


def _source_split_reference(source: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    split = source.get("source_center_stratified_fit_holdout") or {}
    datasets = [row for row in (source.get("datasets") or []) if isinstance(row, dict)]
    fit_rows = [row for row in datasets if row.get("source_partition") == "source_fit"]
    holdout_rows = [row for row in datasets if row.get("source_partition") == "source_holdout"]
    recorded_fit_ids = {str(value) for value in (split.get("fit_dataset_ids") or [])}
    recorded_holdout_ids = {str(value) for value in (split.get("holdout_dataset_ids") or [])}
    actual_fit_ids = {str(row.get("dataset_id")) for row in fit_rows}
    actual_holdout_ids = {str(row.get("dataset_id")) for row in holdout_rows}
    if not bool(split.get("center_disjoint")):
        errors.append("source_split_center_disjoint_not_true")
    if recorded_fit_ids != actual_fit_ids:
        errors.append("source_fit_ids_do_not_match_source_artifact")
    if recorded_holdout_ids != actual_holdout_ids:
        errors.append("source_holdout_ids_do_not_match_source_artifact")
    if actual_fit_ids & actual_holdout_ids:
        errors.append("source_fit_holdout_dataset_overlap")
    if len(actual_fit_ids) + len(actual_holdout_ids) != len(datasets):
        errors.append("source_split_does_not_cover_all_datasets")

    fit_feature_mass = _source_feature_means(fit_rows)
    holdout_feature_mass = _source_feature_means(holdout_rows)
    feature_names = sorted(set(fit_feature_mass) | set(holdout_feature_mass))
    feature_l1 = float(
        sum(abs(fit_feature_mass.get(name, 0.0) - holdout_feature_mass.get(name, 0.0)) for name in feature_names)
    )
    spatial_source = source.get("spatial_source_summary") or {}
    spatial_reference_names = [
        "normalized_entropy",
        "weighted_radial_fraction_mean",
        "weighted_radial_fraction_p50",
        "weighted_radial_fraction_p90",
        "coarse_high_mass_cluster_count",
        "coarse_high_mass_probability",
    ]
    spatial_deltas: dict[str, float] = {}
    for name in spatial_reference_names:
        try:
            fit_mean = _finite_float(
                ((spatial_source.get("source_fit") or {}).get(name) or {}).get("mean"),
                field=f"source_fit.{name}.mean",
            )
            holdout_mean = _finite_float(
                ((spatial_source.get("source_holdout") or {}).get(name) or {}).get("mean"),
                field=f"source_holdout.{name}.mean",
            )
            spatial_deltas[name] = abs(fit_mean - holdout_mean)
        except (TypeError, ValueError):
            errors.append(f"source_spatial_summary_missing_or_nonfinite:{name}")

    reference = {
        "split_version": split.get("version"),
        "split_unit": split.get("unit"),
        "source_center_disjoint": bool(split.get("center_disjoint")),
        "source_fit_dataset_ids": sorted(actual_fit_ids, key=int),
        "source_holdout_dataset_ids": sorted(actual_holdout_ids, key=int),
        "source_fit_dataset_count": len(actual_fit_ids),
        "source_holdout_dataset_count": len(actual_holdout_ids),
        "source_fit_feature_type_mean_probability_mass": fit_feature_mass,
        "source_holdout_feature_type_mean_probability_mass": holdout_feature_mass,
        "fit_holdout_feature_mass_l1_descriptive": feature_l1,
        "fit_holdout_spatial_mean_abs_deltas_descriptive": spatial_deltas,
        "source_holdout_usage": (
            "locked independent descriptive reference only; it does not set candidate mass, morphology labels, "
            "or any target distribution parameter in this artifact"
        ),
    }
    return reference, errors


def _validate_contracts(
    source: dict[str, Any],
    *,
    source_path: Path,
    realism_registry: dict[str, Any],
    realism_registry_path: Path,
    machine_contract: dict[str, Any],
    machine_contract_path: Path,
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    if str(source.get("schema")) != SOURCE_SCHEMA:
        errors.append("source_control_schema_mismatch")
    if not bool((source.get("source_adapter_readiness") or {}).get("ready")):
        errors.append("source_adapter_not_ready")
    mapping = source.get("t32_public_geometry_mapping_specification") or {}
    if str(mapping.get("version")) != MAPPING_VERSION:
        errors.append("source_mapping_version_mismatch")
    if str(mapping.get("status")) != "specification_only_t32_neutral_manifests_not_generated":
        errors.append("source_mapping_not_in_pending_nonpromotion_state")
    forbidden_source_inputs = {str(value).lower() for value in (mapping.get("forbidden_inputs") or [])}
    if not any("hidden" in value and "target" in value for value in forbidden_source_inputs):
        errors.append("source_mapping_does_not_forbid_hidden_targets")
    if not any("method" in value and "outcome" in value for value in forbidden_source_inputs):
        errors.append("source_mapping_does_not_forbid_method_outcomes")

    if str(realism_registry.get("schema")) != REALISM_REGISTRY_SCHEMA:
        errors.append("realism_registry_schema_mismatch")
    if str(machine_contract.get("schema")) != MACHINE_CONTRACT_SCHEMA:
        errors.append("machine_contract_schema_mismatch")
    if str((realism_registry.get("neutral_reference") or {}).get("source_adapter_artifact")) != _rel(source_path):
        errors.append("realism_registry_source_control_path_mismatch")
    if str((machine_contract.get("authority") or {}).get("sarenv_neutral_source_control")) != _rel(source_path):
        errors.append("machine_contract_source_control_path_mismatch")

    promotion = realism_registry.get("promotion_artifact_contract") or {}
    if str(promotion.get("source_control_schema")) != SOURCE_SCHEMA:
        errors.append("promotion_source_control_schema_mismatch")
    if str(promotion.get("source_mapping_version")) != MAPPING_VERSION:
        errors.append("promotion_source_mapping_version_mismatch")
    registry_promotion = realism_registry.get("promotion_evidence") or {}
    source_promotion = source.get("promotion_evidence") or {}
    if bool(registry_promotion.get("source_adapter_ready")) != bool(
        (source.get("source_adapter_readiness") or {}).get("ready")
    ):
        errors.append("source_adapter_ready_registry_mismatch")
    if {
        str(key): value for key, value in registry_promotion.items() if str(key) != "source_adapter_ready"
    } != source_promotion:
        errors.append("source_promotion_evidence_registry_mismatch")
    promotion_split = promotion.get("split") or {}
    promotion_seeds = {int(value) for value in (promotion_split.get("seeds") or [])}
    machine_holdout = {
        int(value)
        for value in ((machine_contract.get("split_contract") or {}).get("profile_holdout_seeds") or [])
    }
    if promotion_seeds != machine_holdout:
        errors.append("realism_promotion_split_machine_holdout_mismatch")

    return (
        {
            "source_control": {
                "path": _rel(source_path),
                "sha256": _sha256(source_path),
                "schema": source.get("schema"),
                "mapping_version": mapping.get("version"),
                "mapping_status": mapping.get("status"),
            },
            "realism_registry": {
                "path": _rel(realism_registry_path),
                "sha256": _sha256(realism_registry_path),
                "schema": realism_registry.get("schema"),
            },
            "machine_contract": {
                "path": _rel(machine_contract_path),
                "sha256": _sha256(machine_contract_path),
                "schema": machine_contract.get("schema"),
            },
            "realism_promotion_split": {
                "name": promotion_split.get("name"),
                "role": promotion_split.get("role"),
                "seeds": sorted(promotion_seeds),
                "forbidden_splits": list(promotion_split.get("forbidden_splits") or []),
            },
        },
        errors,
    )


def _build_surface(
    public_manifest: dict[str, Any],
    *,
    hard_boxes: list[dict[str, Any]],
    soft_boxes: list[dict[str, Any]],
    grid_step_m: float,
    support_z_values_m: list[float],
    hard_adjacency_m: float,
    opening_adjacency_m: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not math.isfinite(grid_step_m) or grid_step_m <= 0.0:
        raise ValueError("grid_step_m must be a finite positive number")
    if not math.isfinite(hard_adjacency_m) or hard_adjacency_m < 0.0:
        raise ValueError("hard_adjacency_m must be finite and non-negative")
    if not math.isfinite(opening_adjacency_m) or opening_adjacency_m < 0.0:
        raise ValueError("opening_adjacency_m must be finite and non-negative")
    volume = [float(value) for value in public_manifest["formal_scoring_volume_m"]]
    x_min, x_max, y_min, y_max, z_min, z_max = volume
    z_values = sorted({_finite_float(value, field="support_z_values_m") for value in support_z_values_m})
    if not z_values or any(value < z_min or value > z_max for value in z_values):
        raise ValueError("every support_z_values_m entry must be inside public formal_scoring_volume_m")

    starts = np.asarray(public_manifest["drone_starts"], dtype=np.float64)
    start_center = starts[:, :2].mean(axis=0)
    clearance_cap_m = math.sqrt((x_max - x_min) ** 2 + (y_max - y_min) ** 2 + (z_max - z_min) ** 2)
    normalizer = max(
        math.dist(start_center.tolist(), [x_corner, y_corner])
        for x_corner in (x_min, x_max)
        for y_corner in (y_min, y_max)
    )
    x_values = np.arange(x_min + grid_step_m / 2.0, x_max, grid_step_m, dtype=np.float64)
    y_values = np.arange(y_min + grid_step_m / 2.0, y_max, grid_step_m, dtype=np.float64)
    candidates: list[dict[str, Any]] = []
    for height_index, z_value in enumerate(z_values):
        for y_index, y_value in enumerate(y_values):
            for x_index, x_value in enumerate(x_values):
                point = (float(x_value), float(y_value), float(z_value))
                if any(_inside_box(point, box) for box in hard_boxes):
                    continue
                hard_clearance = min(
                    (_point_box_distance(point, box) for box in hard_boxes), default=clearance_cap_m
                )
                soft_clearance = min(
                    (_point_box_distance(point, box) for box in soft_boxes), default=clearance_cap_m
                )
                radial_fraction = min(
                    1.0,
                    math.dist([point[0], point[1]], start_center.tolist()) / max(normalizer, 1e-12),
                )
                candidates.append(
                    {
                        "candidate_id": f"public_z{height_index:02d}_y{y_index:03d}_x{x_index:03d}",
                        "xyz_m": [point[0], point[1], point[2]],
                        "public_height_stratum": f"public_height_{height_index:02d}",
                        "public_radial_stratum": _public_radial_stratum(radial_fraction),
                        "public_morphology_stratum": _public_morphology_stratum(
                            nearest_hard_clearance_m=hard_clearance,
                            nearest_soft_clearance_m=soft_clearance,
                            hard_adjacency_m=hard_adjacency_m,
                            opening_adjacency_m=opening_adjacency_m,
                        ),
                        "radial_fraction_from_public_start_centroid": radial_fraction,
                        "nearest_public_hard_structure_clearance_m": hard_clearance,
                        "nearest_public_opening_or_glass_clearance_m": soft_clearance,
                    }
                )
    if not candidates:
        raise ValueError("public geometry filtering left no candidate support cells")
    mass = 1.0 / len(candidates)
    for candidate in candidates:
        candidate["uniform_calibration_mass"] = mass
    candidates.sort(key=lambda row: str(row["candidate_id"]))
    counts = Counter(str(row["public_morphology_stratum"]) for row in candidates)
    height_counts = Counter(str(row["public_height_stratum"]) for row in candidates)
    radial_counts = Counter(str(row["public_radial_stratum"]) for row in candidates)
    surface_identity = {
        "formal_scoring_volume_m": volume,
        "drone_starts": [[float(value) for value in row] for row in starts.tolist()],
        "hard_boxes": hard_boxes,
        "soft_boxes": soft_boxes,
        "grid_step_m": grid_step_m,
        "support_z_values_m": z_values,
        "hard_adjacency_m": hard_adjacency_m,
        "opening_adjacency_m": opening_adjacency_m,
        "candidates": candidates,
    }
    stratum_fractions = {name: count / len(candidates) for name, count in sorted(counts.items())}
    hard_box_diagnostics = _hard_box_proximity_diagnostics(
        candidates,
        hard_boxes,
        hard_adjacency_m=hard_adjacency_m,
    )
    return candidates, {
        "surface_sha256": _canonical_sha256(surface_identity),
        "candidate_count": len(candidates),
        "uniform_mass_sum": float(sum(row["uniform_calibration_mass"] for row in candidates)),
        "morphology_stratum_counts": dict(sorted(counts.items())),
        "morphology_stratum_fractions": stratum_fractions,
        "largest_morphology_stratum_fraction": max(stratum_fractions.values()),
        "morphology_balance_diagnostic": (
            "descriptive only; do not tune public geometry or thresholds against method outcomes to reduce it"
        ),
        "hard_box_proximity_diagnostics": hard_box_diagnostics,
        "height_stratum_counts": dict(sorted(height_counts.items())),
        "radial_stratum_counts": dict(sorted(radial_counts.items())),
        "grid_step_m": grid_step_m,
        "support_z_values_m": z_values,
        "hard_adjacency_m": hard_adjacency_m,
        "opening_adjacency_m": opening_adjacency_m,
        "clearance_cap_m": clearance_cap_m,
        "mass_rule": "uniform mass over public support only; no SAREnv feature label is semantically mapped to a T32 stratum",
    }


def _validate_candidate_rows(rows: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(rows, list) or not rows:
        return ["candidate_surface_missing_or_empty"]
    ids: set[str] = set()
    mass_sum = 0.0
    for index, row_any in enumerate(rows):
        row = row_any if isinstance(row_any, dict) else {}
        if set(row) != REQUIRED_CANDIDATE_KEYS:
            errors.append(f"candidate[{index}]_schema_mismatch")
            continue
        if set(row) & FORBIDDEN_CANDIDATE_KEYS:
            errors.append(f"candidate[{index}]_contains_forbidden_key")
        candidate_id = str(row.get("candidate_id") or "")
        if not candidate_id or candidate_id in ids:
            errors.append(f"candidate[{index}]_missing_or_duplicate_id")
        ids.add(candidate_id)
        xyz = row.get("xyz_m")
        if not isinstance(xyz, list) or len(xyz) != 3:
            errors.append(f"candidate[{index}]_invalid_xyz")
        else:
            try:
                [_finite_float(value, field=f"candidate[{index}].xyz_m") for value in xyz]
            except (TypeError, ValueError):
                errors.append(f"candidate[{index}]_nonfinite_xyz")
        try:
            mass = _finite_float(row.get("uniform_calibration_mass"), field=f"candidate[{index}].mass")
            radial = _finite_float(
                row.get("radial_fraction_from_public_start_centroid"),
                field=f"candidate[{index}].radial",
            )
            hard_clearance = _finite_float(
                row.get("nearest_public_hard_structure_clearance_m"),
                field=f"candidate[{index}].hard_clearance",
            )
            soft_clearance = _finite_float(
                row.get("nearest_public_opening_or_glass_clearance_m"),
                field=f"candidate[{index}].soft_clearance",
            )
            if mass <= 0.0 or not 0.0 <= radial <= 1.0 or hard_clearance < 0.0 or soft_clearance < 0.0:
                errors.append(f"candidate[{index}]_invalid_public_metric_range")
            mass_sum += mass
        except (TypeError, ValueError):
            errors.append(f"candidate[{index}]_nonfinite_metric")
        if str(row.get("public_morphology_stratum")) not in {
            "public_hard_structure_adjacency",
            "public_opening_or_glass_adjacency",
            "public_clear_support",
        }:
            errors.append(f"candidate[{index}]_invalid_morphology_stratum")
    if not math.isclose(mass_sum, 1.0, rel_tol=0.0, abs_tol=1e-12):
        errors.append("candidate_uniform_mass_not_normalized")
    return errors


def _validate_artifact(path: Path) -> tuple[bool, dict[str, Any]]:
    payload = _read_json(path)
    errors: list[str] = []
    if str(payload.get("schema")) != SCHEMA:
        errors.append("schema_mismatch")
    if str(payload.get("artifact_role")) != "public_only_calibration_input_candidate_surface":
        errors.append("artifact_role_mismatch")
    if bool(payload.get("creates_t32_targets")):
        errors.append("artifact_claims_target_generation")
    if bool((payload.get("promotion_eligibility") or {}).get("eligible")):
        errors.append("artifact_claims_promotion_eligibility")
    boundary = payload.get("public_only_boundary") or {}
    expected_boundary = {
        "hidden_target_coordinates_read": False,
        "method_or_policy_outcomes_read": False,
        "policy_may_load_this_artifact": False,
        "target_manifest_generated": False,
    }
    if {key: boundary.get(key) for key in expected_boundary} != expected_boundary:
        errors.append("public_only_boundary_mismatch")
    errors.extend(_validate_candidate_rows(payload.get("candidates")))

    binding = payload.get("input_bindings") or {}
    for name in ("source_control", "realism_registry", "machine_contract", "public_geometry"):
        row = binding.get(name) or {}
        raw_path = row.get("path")
        if not raw_path:
            errors.append(f"binding.{name}_missing_path")
            continue
        current_path = _root_path(str(raw_path))
        if not current_path.is_file():
            errors.append(f"binding.{name}_file_missing")
        elif str(row.get("sha256")) != _sha256(current_path):
            errors.append(f"binding.{name}_stale_sha256")
    source_binding = binding.get("source_control") or {}
    registry_binding = binding.get("realism_registry") or {}
    machine_binding = binding.get("machine_contract") or {}
    geometry_binding = binding.get("public_geometry") or {}
    source_path = _root_path(str(source_binding.get("path") or ""))
    registry_path = _root_path(str(registry_binding.get("path") or ""))
    machine_path = _root_path(str(machine_binding.get("path") or ""))
    geometry_path = _root_path(str(geometry_binding.get("path") or ""))
    if all(path_item.is_file() for path_item in (source_path, registry_path, machine_path, geometry_path)):
        current_source = _read_json(source_path)
        current_registry = _read_json(registry_path)
        current_machine = _read_json(machine_path)
        _bindings, current_contract_errors = _validate_contracts(
            current_source,
            source_path=source_path,
            realism_registry=current_registry,
            realism_registry_path=registry_path,
            machine_contract=current_machine,
            machine_contract_path=machine_path,
        )
        errors.extend(f"current_contract:{error}" for error in current_contract_errors)
        current_split, current_split_errors = _source_split_reference(current_source)
        errors.extend(f"current_source_split:{error}" for error in current_split_errors)
        recorded_split = payload.get("source_holdout_split_binding") or {}
        for key in (
            "source_fit_dataset_ids",
            "source_holdout_dataset_ids",
            "source_center_disjoint",
            "split_version",
        ):
            if recorded_split.get(key) != current_split.get(key):
                errors.append(f"source_holdout_split_binding_stale:{key}")
        geometry_payload = _read_json(geometry_path)
        geometry_validation, _hard_boxes = _validate_geometry(geometry_payload, path=geometry_path)
        if not bool(geometry_validation.get("valid_public_geometry_input")):
            errors.append("current_public_geometry_not_target_independent")
    for index, row_any in enumerate(payload.get("public_manifest_inputs") or []):
        row = row_any if isinstance(row_any, dict) else {}
        public_path = _root_path(str(row.get("path") or ""))
        if not public_path.is_file():
            errors.append(f"public_manifest_inputs[{index}]_missing")
            continue
        if str(row.get("sha256")) != _sha256(public_path):
            errors.append(f"public_manifest_inputs[{index}]_stale_sha256")
            continue
        validation = _validate_public_manifest(_read_json(public_path), path=public_path)
        if not bool(validation.get("valid_public_only_input")):
            errors.append(f"public_manifest_inputs[{index}]_not_public_only")
    source_split = payload.get("source_holdout_split_binding") or {}
    fit_ids = {str(value) for value in (source_split.get("source_fit_dataset_ids") or [])}
    holdout_ids = {str(value) for value in (source_split.get("source_holdout_dataset_ids") or [])}
    if not bool(source_split.get("source_center_disjoint")) or fit_ids & holdout_ids:
        errors.append("source_holdout_split_not_disjoint")
    return not errors, {"artifact": _rel(path), "passed": not errors, "errors": errors}


def _self_test() -> dict[str, bool]:
    box = {"min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 1.0]}
    clear_distance = _point_box_distance((2.0, 2.0, 2.0), box)
    fixture_rows = [
        {
            "candidate_id": "public_z00_y000_x000",
            "xyz_m": [2.0, 2.0, 2.0],
            "uniform_calibration_mass": 1.0,
            "public_height_stratum": "public_height_00",
            "public_radial_stratum": "public_radial_near",
            "public_morphology_stratum": "public_clear_support",
            "radial_fraction_from_public_start_centroid": 0.0,
            "nearest_public_hard_structure_clearance_m": clear_distance,
            "nearest_public_opening_or_glass_clearance_m": clear_distance,
        }
    ]
    invalid_rows = [dict(fixture_rows[0], hidden_manifest_path="forbidden")]
    invalid_method_rows = [dict(fixture_rows[0], method_outcomes="forbidden")]
    return {
        "point_box_distance": math.isclose(clear_distance, math.sqrt(3.0), abs_tol=1e-12),
        "morphology_hard_precedence": _public_morphology_stratum(
            nearest_hard_clearance_m=0.0,
            nearest_soft_clearance_m=0.0,
            hard_adjacency_m=1.0,
            opening_adjacency_m=1.0,
        )
        == "public_hard_structure_adjacency",
        "morphology_opening_classification": _public_morphology_stratum(
            nearest_hard_clearance_m=2.0,
            nearest_soft_clearance_m=0.5,
            hard_adjacency_m=1.0,
            opening_adjacency_m=1.0,
        )
        == "public_opening_or_glass_adjacency",
        "candidate_schema_accepts_public_only_fixture": not _validate_candidate_rows(fixture_rows),
        "candidate_schema_rejects_hidden_key": bool(_validate_candidate_rows(invalid_rows)),
        "candidate_schema_rejects_method_outcome_key": bool(_validate_candidate_rows(invalid_method_rows)),
    }


def _markdown(report: dict[str, Any]) -> str:
    summary = report["surface_summary"]
    split = report["source_holdout_split_binding"]
    dominant_box = (summary.get("hard_box_proximity_diagnostics") or [{}])[0]
    lines = [
        "# Public Morphology-Stratum Calibration Input",
        "",
        f"gate status: `{report['gate_status']}`",
        f"candidate count: `{summary['candidate_count']}`",
        f"surface hash: `{summary['surface_sha256']}`",
        "",
        report["claim_boundary"],
        "",
        "| public morphology stratum | candidate count |",
        "|---|---:|",
    ]
    for name, count in summary["morphology_stratum_counts"].items():
        lines.append(f"| `{name}` | `{count}` |")
    lines.extend(
        [
            "",
            f"SAREnv source split: `{split['source_fit_dataset_count']}` fit / "
            f"`{split['source_holdout_dataset_count']}` locked holdout datasets; center-disjoint: "
            f"`{str(split['source_center_disjoint']).lower()}`.",
            f"Largest public morphology stratum fraction: `{summary['largest_morphology_stratum_fraction']:.3f}` "
            "(descriptive diagnostic, not an optimization target).",
            "Dominant public hard-box proximity row: "
            f"`{dominant_box.get('public_hard_box_id', '-')}` / "
            f"`{dominant_box.get('nearest_within_hard_adjacency_count', '-')}` candidates within the hard-adjacency band.",
            "",
            "The source holdout is descriptive only here. This artifact has no T32 target coordinates, target "
            "manifest, method outcome, reward, or policy-return field, and is not promotion evidence.",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-control", type=Path, default=DEFAULT_SOURCE_CONTROL)
    parser.add_argument("--realism-registry", type=Path, default=DEFAULT_REALISM_REGISTRY)
    parser.add_argument("--machine-contract", type=Path, default=DEFAULT_MACHINE_CONTRACT)
    parser.add_argument("--public-manifest", type=Path, action="append")
    parser.add_argument("--geometry-artifact", type=Path)
    parser.add_argument("--grid-step-m", type=float, default=4.0)
    parser.add_argument("--support-z-m", type=float, nargs="+", default=[9.0, 11.0, 13.0, 15.0])
    parser.add_argument("--hard-adjacency-m", type=float, default=8.0)
    parser.add_argument("--opening-adjacency-m", type=float, default=8.0)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--validate-artifact", type=Path)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        checks = _self_test()
        print(json.dumps({"self_test": checks, "passed": all(checks.values())}, indent=2, sort_keys=True))
        return 0 if all(checks.values()) else 1
    if args.validate_artifact is not None:
        passed, report = _validate_artifact(args.validate_artifact.resolve())
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if passed else 1
    if not args.public_manifest:
        raise ValueError("At least one --public-manifest is required to build a support artifact")
    if args.geometry_artifact is None:
        raise ValueError("--geometry-artifact is required to build a support artifact")

    source_path = args.source_control.resolve()
    registry_path = args.realism_registry.resolve()
    machine_path = args.machine_contract.resolve()
    geometry_path = args.geometry_artifact.resolve()
    source = _read_json(source_path)
    registry = _read_json(registry_path)
    machine = _read_json(machine_path)
    geometry = _read_json(geometry_path)
    input_bindings, contract_errors = _validate_contracts(
        source,
        source_path=source_path,
        realism_registry=registry,
        realism_registry_path=registry_path,
        machine_contract=machine,
        machine_contract_path=machine_path,
    )
    geometry_binding, hard_boxes = _validate_geometry(geometry, path=geometry_path)
    if str(geometry.get("schema")) != GEOMETRY_SCHEMA:
        contract_errors.append("public_geometry_schema_mismatch")
    soft_boxes = []
    for index, raw in enumerate(geometry.get("soft_cost_boxes") or []):
        if not isinstance(raw, dict):
            contract_errors.append(f"soft_cost_boxes[{index}]_not_object")
            continue
        try:
            minimum = [_finite_float(value, field=f"soft_cost_boxes[{index}].min") for value in raw["min"]]
            maximum = [_finite_float(value, field=f"soft_cost_boxes[{index}].max") for value in raw["max"]]
            if len(minimum) != 3 or len(maximum) != 3 or any(a >= b for a, b in zip(minimum, maximum, strict=True)):
                raise ValueError("invalid bounds")
            soft_boxes.append({"min": minimum, "max": maximum})
        except (KeyError, TypeError, ValueError):
            contract_errors.append(f"soft_cost_boxes[{index}]_invalid_bounds")
    for index, (box, raw_any) in enumerate(zip(hard_boxes, geometry.get("hard_block_boxes") or [], strict=True)):
        raw = raw_any if isinstance(raw_any, dict) else {}
        box["morphology_diagnostic"] = {
            "public_hard_box_id": f"public_hard_box_{index:02d}",
            "geometry_class": raw.get("geometry_class"),
            "classification_reason": raw.get("classification_reason"),
            "source": raw.get("source"),
            "path_tail": str(raw.get("path") or "").split("/")[-1],
            "size_m": raw.get("size"),
        }
    input_bindings["public_geometry"] = geometry_binding

    public_input_rows: list[dict[str, Any]] = []
    surface_hashes_by_geometry: dict[str, set[str]] = defaultdict(set)
    first_surface: tuple[list[dict[str, Any]], dict[str, Any]] | None = None
    for public_path_any in args.public_manifest:
        public_path = public_path_any.resolve()
        public_payload = _read_json(public_path)
        validation = _validate_public_manifest(public_payload, path=public_path)
        row = {
            "path": validation["path"],
            "sha256": validation["sha256"],
            "public_manifest_seed": validation["target_density_seed"],
            "public_manifest_count": validation["target_count"],
            "public_geometry_signature_sha256": validation["public_geometry_signature_sha256"],
            "valid_public_only_input": validation["valid_public_only_input"],
            "errors": validation["errors"],
        }
        if bool(validation["valid_public_only_input"]) and bool(geometry_binding["valid_public_geometry_input"]):
            candidates, summary = _build_surface(
                public_payload,
                hard_boxes=hard_boxes,
                soft_boxes=soft_boxes,
                grid_step_m=float(args.grid_step_m),
                support_z_values_m=list(args.support_z_m),
                hard_adjacency_m=float(args.hard_adjacency_m),
                opening_adjacency_m=float(args.opening_adjacency_m),
            )
            row["surface_sha256"] = summary["surface_sha256"]
            surface_hashes_by_geometry[str(validation["public_geometry_signature_sha256"])].add(
                str(summary["surface_sha256"])
            )
            if first_surface is None:
                first_surface = (candidates, summary)
        public_input_rows.append(row)

    source_reference, source_split_errors = _source_split_reference(source)
    contract_errors.extend(source_split_errors)
    self_checks = _self_test()
    support_invariant = bool(surface_hashes_by_geometry) and all(
        len(hashes) == 1 for hashes in surface_hashes_by_geometry.values()
    )
    candidates, surface_summary = first_surface if first_surface is not None else ([], {})
    candidate_errors = _validate_candidate_rows(candidates)
    gate_checks = {
        "source_registry_machine_contract_bound": not contract_errors,
        "all_inputs_public_only": bool(public_input_rows) and all(
            bool(row["valid_public_only_input"]) for row in public_input_rows
        ),
        "public_geometry_target_independent": bool(geometry_binding["valid_public_geometry_input"]),
        "equivalent_public_geometry_surface_invariant": support_invariant,
        "candidate_surface_schema_and_mass_valid": not candidate_errors,
        "source_center_holdout_split_bound_and_disjoint": bool(source_reference["source_center_disjoint"])
        and not bool(set(source_reference["source_fit_dataset_ids"]) & set(source_reference["source_holdout_dataset_ids"])),
        "pure_python_self_test": all(self_checks.values()),
    }
    report = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_role": "public_only_calibration_input_candidate_surface",
        "gate_status": "pass_calibration_input_only_no_promotion"
        if all(gate_checks.values())
        else "fail_calibration_input_validation",
        "passed": all(gate_checks.values()),
        "creates_t32_targets": False,
        "claim_boundary": (
            "This artifact is a public-only calibration input. It does not generate T32 targets, implement a "
            "source-to-urban semantic equivalence, demonstrate empirical realism, rank methods, or unlock any "
            "collection, training, validation64, blind128, or paper claim."
        ),
        "public_only_boundary": {
            "hidden_target_coordinates_read": False,
            "method_or_policy_outcomes_read": False,
            "policy_may_load_this_artifact": False,
            "target_manifest_generated": False,
        },
        "input_bindings": input_bindings,
        "public_manifest_inputs": public_input_rows,
        "source_holdout_split_binding": source_reference,
        "surface_summary": surface_summary,
        "candidates": candidates,
        "surface_hashes_by_public_geometry": {
            signature: sorted(hashes)
            for signature, hashes in sorted(surface_hashes_by_geometry.items())
        },
        "gate_checks": gate_checks,
        "candidate_validation_errors": candidate_errors,
        "self_test": self_checks,
        "promotion_eligibility": {
            "eligible": False,
            "reasons": [
                "The artifact has no T32 target manifest and no source-to-urban semantic mapping.",
                "SAREnv source holdout is bound but not used for a preregistered calibration test.",
                "No distribution distance, sensitivity, ranking robustness, or same-contract baseline evidence exists.",
                "It is intentionally unregistered in the active promotion evidence registry.",
            ],
        },
    }
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    output_path.with_suffix(".md").write_text(_markdown(report), encoding="utf-8")
    validated, validation_report = _validate_artifact(output_path)
    print(
        json.dumps(
            {
                "output": _rel(output_path),
                "gate_status": report["gate_status"],
                "passed": report["passed"],
                "post_write_validation_passed": validated,
                "post_write_validation_errors": validation_report["errors"],
                "promotion_eligible": False,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if report["passed"] and validated else 1


if __name__ == "__main__":
    raise SystemExit(main())
