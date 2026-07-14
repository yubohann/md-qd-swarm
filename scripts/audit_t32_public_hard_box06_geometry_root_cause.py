"""Read-only CPU audit for T32 public_hard_box_06 morphology dominance.

This tool is deliberately independent from the target generator and contract
writers. It replays the public support geometry recorded in the morphology
artifact, checks formal-volume clipping invariance, and distinguishes the
visual/morphology role of the soundwall AABB from the recorded trajectory
collision proxy role. It never reads hidden targets or writes a target
manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUPPORT_ARTIFACT = (
    ROOT
    / "paper_notes"
    / "t32_sarenv_public_morphology_support_20260711"
    / "g0_g1_innerdev_public_morphology_support.json"
)
DEFAULT_GEOMETRY_ARTIFACT = (
    ROOT
    / "paper_notes"
    / "opening_aware_city_geometry_20260704_seed0108_liveartifact_v2"
    / "opening_aware_route_graph_costs.json"
)
DEFAULT_PUBLIC_MANIFEST = (
    ROOT
    / "paper_notes"
    / "s4_s5_e10_target_density_T32_g0_generator_neutral_base_behavior_pressure_v4_train_innerdev_c2b_20260711_g0_openingaware_route_los"
    / "T32_seed2026079252"
    / "target_density_T32_seed2026079252_public_manifest.json"
)
DEFAULT_OUTPUT = (
    ROOT
    / "paper_notes"
    / "t32_public_hard_box06_geometry_root_cause_audit_20260711"
    / "audit_report.json"
)
SCHEMA = "md_qd_swarm_t32_public_hard_box06_geometry_root_cause_audit_v1"
SOUNDWALL_PATH_TAIL = "Prop__extrusion_soundwall_01"
TARGET_HARD_BOX_ID = "public_hard_box_06"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def _float_list(raw: Any, *, expected: int, field: str) -> list[float]:
    if not isinstance(raw, list) or len(raw) != expected:
        raise ValueError(f"{field} must contain exactly {expected} numeric values")
    values = [float(value) for value in raw]
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{field} must be finite")
    return values


def _validate_box(raw: Any, *, field: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"{field} must be an object")
    minimum = _float_list(raw.get("min"), expected=3, field=f"{field}.min")
    maximum = _float_list(raw.get("max"), expected=3, field=f"{field}.max")
    if any(lower >= upper for lower, upper in zip(minimum, maximum, strict=True)):
        raise ValueError(f"{field} has invalid AABB bounds")
    return {**raw, "min": minimum, "max": maximum}


def _volume_to_box(volume: list[float]) -> dict[str, list[float]]:
    if len(volume) != 6:
        raise ValueError("formal scoring volume must have six values")
    minimum = [volume[0], volume[2], volume[4]]
    maximum = [volume[1], volume[3], volume[5]]
    if any(lower >= upper for lower, upper in zip(minimum, maximum, strict=True)):
        raise ValueError("formal scoring volume has invalid bounds")
    return {"min": minimum, "max": maximum}


def _inside_box(point: list[float], box: dict[str, Any]) -> bool:
    return all(
        float(lower) <= float(coordinate) <= float(upper)
        for coordinate, lower, upper in zip(point, box["min"], box["max"], strict=True)
    )


def _point_box_distance(point: list[float], box: dict[str, Any]) -> float:
    squared = 0.0
    for coordinate, lower, upper in zip(point, box["min"], box["max"], strict=True):
        if coordinate < lower:
            squared += (lower - coordinate) ** 2
        elif coordinate > upper:
            squared += (coordinate - upper) ** 2
    return math.sqrt(squared)


def _clip_box_to_volume(box: dict[str, Any], volume_box: dict[str, list[float]]) -> dict[str, Any] | None:
    minimum = [max(float(a), float(b)) for a, b in zip(box["min"], volume_box["min"], strict=True)]
    maximum = [min(float(a), float(b)) for a, b in zip(box["max"], volume_box["max"], strict=True)]
    if any(lower > upper for lower, upper in zip(minimum, maximum, strict=True)):
        return None
    return {**box, "min": minimum, "max": maximum}


def _box_size(box: dict[str, Any]) -> list[float]:
    return [float(upper) - float(lower) for lower, upper in zip(box["min"], box["max"], strict=True)]


def _box_volume(box: dict[str, Any]) -> float:
    return math.prod(_box_size(box))


def _lattice_points(volume: list[float], grid_step_m: float, support_z_values_m: list[float]) -> list[dict[str, Any]]:
    if not math.isfinite(grid_step_m) or grid_step_m <= 0.0:
        raise ValueError("grid step must be finite and positive")
    x_min, x_max, y_min, y_max, z_min, z_max = volume
    rows: list[dict[str, Any]] = []
    x_values: list[float] = []
    y_values: list[float] = []
    value = x_min + grid_step_m / 2.0
    while value < x_max - 1.0e-12:
        x_values.append(float(value))
        value += grid_step_m
    value = y_min + grid_step_m / 2.0
    while value < y_max - 1.0e-12:
        y_values.append(float(value))
        value += grid_step_m
    for height_index, z_value in enumerate(support_z_values_m):
        if not z_min <= z_value <= z_max:
            raise ValueError("support z value lies outside formal volume")
        for y_index, y_value in enumerate(y_values):
            for x_index, x_value in enumerate(x_values):
                rows.append(
                    {
                        "candidate_id": f"public_z{height_index:02d}_y{y_index:03d}_x{x_index:03d}",
                        "xyz_m": [x_value, y_value, z_value],
                        "height_index": height_index,
                    }
                )
    return rows


def _nearest_index_and_distance(point: list[float], boxes: list[dict[str, Any]]) -> tuple[int, float]:
    distances = [_point_box_distance(point, box) for box in boxes]
    index = min(range(len(distances)), key=lambda item: (distances[item], item))
    return index, distances[index]


def _candidate_rows_match(expected: list[dict[str, Any]], actual: list[dict[str, Any]]) -> dict[str, Any]:
    ids_match = [str(row.get("candidate_id")) for row in actual] == [row["candidate_id"] for row in expected]
    coordinate_mismatch_count = 0
    for left, right in zip(expected, actual, strict=False):
        raw_point = right.get("xyz_m") if isinstance(right, dict) else None
        if not isinstance(raw_point, list) or len(raw_point) != 3:
            coordinate_mismatch_count += 1
            continue
        if any(abs(float(a) - float(b)) > 1.0e-9 for a, b in zip(left["xyz_m"], raw_point, strict=True)):
            coordinate_mismatch_count += 1
    return {
        "expected_candidate_count": len(expected),
        "recorded_candidate_count": len(actual),
        "candidate_ids_match": ids_match,
        "candidate_coordinate_mismatch_count": coordinate_mismatch_count,
        "exact_surface_replay": bool(ids_match and coordinate_mismatch_count == 0 and len(expected) == len(actual)),
    }


def _inside_count_by_height(rows: list[dict[str, Any]], box: dict[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        key = f"public_height_{int(row['height_index']):02d}"
        if _inside_box(row["xyz_m"], box):
            counts[key] = counts.get(key, 0) + 1
    return counts


def _find_recorded_diagnostic(summary: dict[str, Any]) -> dict[str, Any]:
    for raw in summary.get("hard_box_proximity_diagnostics") or []:
        if isinstance(raw, dict) and str(raw.get("public_hard_box_id")) == TARGET_HARD_BOX_ID:
            return raw
    raise ValueError(f"missing {TARGET_HARD_BOX_ID} hard-box diagnostic")


def _role_alignment(
    *,
    soundwall: dict[str, Any],
    geometry_contract_path: Path,
    structural_hard_box_archive_path: Path,
) -> dict[str, Any]:
    contract = _read_json(geometry_contract_path)
    structural_hard_archive = _read_json(structural_hard_box_archive_path)
    raw_proxy_path = str(contract.get("source_geometry_artifact") or "")
    if not raw_proxy_path:
        raise ValueError("geometry contract lacks source_geometry_artifact")
    trajectory_proxy_path = Path(raw_proxy_path).resolve()
    if not trajectory_proxy_path.is_file():
        raise FileNotFoundError(trajectory_proxy_path)
    trajectory_proxy = _read_json(trajectory_proxy_path)
    collision_boxes = [
        _validate_box(raw, field=f"trajectory_collision_proxy[{index}]")
        for index, raw in enumerate(trajectory_proxy.get("structural_boxes_first") or [])
    ]
    soundwall_path = str(soundwall.get("path") or "")
    collision_paths = {str(box.get("path") or "") for box in collision_boxes}
    hard_archive_paths = {
        str(raw.get("path") or "")
        for raw in structural_hard_archive.get("boxes") or []
        if isinstance(raw, dict)
    }
    max_extent_m = max(_box_size(soundwall))
    full_city_summary = contract.get("full_city_motion_summary") or {}
    motion_max_extent_m = float(full_city_summary.get("max_box_extent_m"))
    trajectory = (contract.get("geometry_contract") or {}).get("trajectory_collision") or {}
    return {
        "soundwall_source": str(soundwall.get("source") or ""),
        "soundwall_source_layer": str(soundwall.get("source_layer") or ""),
        "is_recorded_public_morphology_hard_box": True,
        "is_in_saved_structural_hard_box_archive": soundwall_path in hard_archive_paths,
        "is_recorded_trajectory_collision_proxy_member": soundwall_path in collision_paths,
        "recorded_trajectory_collision_proxy_box_count": len(collision_boxes),
        "recorded_trajectory_collision_proxy_artifact": {
            "path": _rel(trajectory_proxy_path),
            "sha256": _sha256(trajectory_proxy_path),
        },
        "recorded_trajectory_collision_proxy_source": structural_hard_archive.get(
            "trajectory_collision_geometry_source_remains"
        )
        or trajectory.get("source"),
        "full_city_motion_max_box_extent_m": motion_max_extent_m,
        "soundwall_max_extent_m": max_extent_m,
        "soundwall_exceeds_motion_max_extent_m": max_extent_m > motion_max_extent_m,
        "extent_excess_m": max_extent_m - motion_max_extent_m,
        "physical_collision_claim": "not_established_by_this_audit",
        "interpretation": (
            "The soundwall is present in the recorded visual/morphology hard-box input but absent from the "
            "recorded trajectory collision proxy list. This establishes a role mismatch in the saved artifacts, "
            "not a claim that the underlying USD mesh lacks PhysX collision."
        ),
    }


def _audit(
    *,
    support_path: Path,
    geometry_path: Path,
    public_manifest_path: Path,
    geometry_contract_path: Path,
    structural_collision_path: Path,
) -> dict[str, Any]:
    support = _read_json(support_path)
    geometry = _read_json(geometry_path)
    public_manifest = _read_json(public_manifest_path)
    summary = support.get("surface_summary") or {}
    volume = _float_list(public_manifest.get("formal_scoring_volume_m"), expected=6, field="formal_scoring_volume_m")
    volume_box = _volume_to_box(volume)
    grid_step_m = float(summary.get("grid_step_m"))
    support_z_values_m = [float(value) for value in summary.get("support_z_values_m") or []]
    hard_adjacency_m = float(summary.get("hard_adjacency_m"))
    hard_boxes = [
        _validate_box(raw, field=f"hard_block_boxes[{index}]")
        for index, raw in enumerate(geometry.get("hard_block_boxes") or [])
    ]
    if not hard_boxes:
        raise ValueError("geometry artifact has no hard block boxes")
    target_index = int(TARGET_HARD_BOX_ID.rsplit("_", 1)[1])
    if target_index >= len(hard_boxes):
        raise ValueError(f"{TARGET_HARD_BOX_ID} is outside hard block array")
    soundwall = hard_boxes[target_index]
    if str(soundwall.get("path") or "").split("/")[-1] != SOUNDWALL_PATH_TAIL:
        raise ValueError("public_hard_box_06 no longer resolves to the expected soundwall path")
    recorded_candidates = [row for row in support.get("candidates") or [] if isinstance(row, dict)]
    raw_lattice = _lattice_points(volume, grid_step_m, support_z_values_m)
    replay_candidates = [
        row for row in raw_lattice if not any(_inside_box(row["xyz_m"], box) for box in hard_boxes)
    ]
    replay = _candidate_rows_match(replay_candidates, recorded_candidates)
    clipped_boxes: list[dict[str, Any]] = []
    for index, box in enumerate(hard_boxes):
        clipped = _clip_box_to_volume(box, volume_box)
        if clipped is None:
            raise ValueError(f"hard_block_boxes[{index}] does not overlap the formal scoring volume")
        clipped_boxes.append(clipped)
    clipped_replay_candidates = [
        row for row in raw_lattice if not any(_inside_box(row["xyz_m"], box) for box in clipped_boxes)
    ]
    clipped_replay = _candidate_rows_match(clipped_replay_candidates, recorded_candidates)
    full_distance_clip_distance_max_abs = 0.0
    nearest_index_changed_count = 0
    hard_label_changed_count = 0
    recorded_hard_label_mismatch_count = 0
    nearest_soundwall_count = 0
    nearest_soundwall_within_band_count = 0
    soundwall_within_band_any_count = 0
    hard_count_with_soundwall = 0
    hard_count_without_soundwall = 0
    hard_labels_attributable_to_soundwall = 0
    no_soundwall_boxes = [box for index, box in enumerate(hard_boxes) if index != target_index]
    for row in recorded_candidates:
        point = _float_list(row.get("xyz_m"), expected=3, field=f"candidate.{row.get('candidate_id')}.xyz_m")
        full_index, full_distance = _nearest_index_and_distance(point, hard_boxes)
        clip_index, clip_distance = _nearest_index_and_distance(point, clipped_boxes)
        full_distance_clip_distance_max_abs = max(full_distance_clip_distance_max_abs, abs(full_distance - clip_distance))
        nearest_index_changed_count += int(full_index != clip_index)
        full_hard = full_distance <= hard_adjacency_m
        clipped_hard = clip_distance <= hard_adjacency_m
        hard_label_changed_count += int(full_hard != clipped_hard)
        recorded_hard = str(row.get("public_morphology_stratum")) == "public_hard_structure_adjacency"
        recorded_hard_label_mismatch_count += int(recorded_hard != full_hard)
        hard_count_with_soundwall += int(full_hard)
        no_soundwall_distance = min(_point_box_distance(point, box) for box in no_soundwall_boxes)
        no_soundwall_hard = no_soundwall_distance <= hard_adjacency_m
        hard_count_without_soundwall += int(no_soundwall_hard)
        hard_labels_attributable_to_soundwall += int(full_hard and not no_soundwall_hard)
        soundwall_distance = _point_box_distance(point, soundwall)
        soundwall_within_band_any_count += int(soundwall_distance <= hard_adjacency_m)
        nearest_soundwall_count += int(full_index == target_index)
        nearest_soundwall_within_band_count += int(full_index == target_index and full_distance <= hard_adjacency_m)
    soundwall_clipped = clipped_boxes[target_index]
    recorded_diagnostic = _find_recorded_diagnostic(summary)
    raw_inside_soundwall_count = sum(_inside_box(row["xyz_m"], soundwall) for row in raw_lattice)
    raw_inside_clipped_soundwall_count = sum(_inside_box(row["xyz_m"], soundwall_clipped) for row in raw_lattice)
    raw_support_without_soundwall = [
        row for row in raw_lattice if not any(_inside_box(row["xyz_m"], box) for box in no_soundwall_boxes)
    ]
    clip_size = _box_size(soundwall_clipped)
    original_size = _box_size(soundwall)
    original_volume = _box_volume(soundwall)
    clipped_volume = _box_volume(soundwall_clipped)
    public_manifest_is_target_free = not any(
        key in public_manifest for key in ("targets", "target_coordinates", "hidden_target_coordinates")
    )
    role = _role_alignment(
        soundwall=soundwall,
        geometry_contract_path=geometry_contract_path,
        structural_hard_box_archive_path=structural_collision_path,
    )
    checks = {
        "public_manifest_has_no_target_coordinates": public_manifest_is_target_free,
        "support_surface_exactly_replays_from_recorded_geometry": bool(replay["exact_surface_replay"]),
        "formal_volume_clipping_does_not_change_support_replay": bool(clipped_replay["exact_surface_replay"]),
        "formal_volume_clipping_does_not_change_nearest_hard_classification": (
            full_distance_clip_distance_max_abs <= 1.0e-12
            and nearest_index_changed_count == 0
            and hard_label_changed_count == 0
        ),
        "recorded_hard_labels_match_geometry_replay": recorded_hard_label_mismatch_count == 0,
        "recorded_726_count_reproduces": nearest_soundwall_within_band_count
        == int(recorded_diagnostic.get("nearest_within_hard_adjacency_count")),
        "soundwall_absent_from_recorded_trajectory_collision_proxy": not bool(
            role["is_recorded_trajectory_collision_proxy_member"]
        ),
    }
    return {
        "schema": SCHEMA,
        "artifact_role": "read_only_cpu_geometry_root_cause_audit",
        "creates_t32_targets": False,
        "changes_target_distribution": False,
        "changes_thresholds": False,
        "public_only_boundary": {
            "hidden_target_coordinates_read": False,
            "method_or_policy_outcomes_read": False,
            "target_manifest_generated": False,
        },
        "input_bindings": {
            "support_artifact": {"path": _rel(support_path), "sha256": _sha256(support_path)},
            "geometry_artifact": {"path": _rel(geometry_path), "sha256": _sha256(geometry_path)},
            "public_manifest": {"path": _rel(public_manifest_path), "sha256": _sha256(public_manifest_path)},
            "geometry_contract": {"path": _rel(geometry_contract_path), "sha256": _sha256(geometry_contract_path)},
            "structural_hard_box_archive": {
                "path": _rel(structural_collision_path),
                "sha256": _sha256(structural_collision_path),
            },
        },
        "fixed_recorded_parameters": {
            "formal_scoring_volume_m": volume,
            "grid_step_m": grid_step_m,
            "support_z_values_m": support_z_values_m,
            "hard_adjacency_m": hard_adjacency_m,
            "hard_box_count": len(hard_boxes),
            "target_hard_box_id": TARGET_HARD_BOX_ID,
        },
        "formal_volume_clipping": {
            "soundwall_full_aabb": {"min": soundwall["min"], "max": soundwall["max"], "size_m": original_size},
            "soundwall_clipped_aabb": {
                "min": soundwall_clipped["min"],
                "max": soundwall_clipped["max"],
                "size_m": clip_size,
            },
            "full_aabb_volume_m3": original_volume,
            "clipped_aabb_volume_m3": clipped_volume,
            "clipped_to_full_aabb_volume_fraction": clipped_volume / original_volume,
            "formal_clip_changes_box_extent": any(
                abs(a - b) > 1.0e-12 for a, b in zip(original_size, clip_size, strict=True)
            ),
            "raw_lattice_count": len(raw_lattice),
            "soundwall_inside_raw_lattice_count": raw_inside_soundwall_count,
            "soundwall_inside_raw_lattice_count_after_clip": raw_inside_clipped_soundwall_count,
            "soundwall_inside_raw_lattice_count_by_height": _inside_count_by_height(raw_lattice, soundwall),
            "support_count_with_all_hard_boxes": len(replay_candidates),
            "support_count_with_clipped_hard_boxes": len(clipped_replay_candidates),
            "support_count_if_soundwall_is_removed_diagnostic_only": len(raw_support_without_soundwall),
            "formal_clip_distance_invariant_max_abs_m": full_distance_clip_distance_max_abs,
            "formal_clip_nearest_hard_index_changed_count": nearest_index_changed_count,
            "formal_clip_hard_label_changed_count": hard_label_changed_count,
            "interpretation": (
                "The source extractor used overlap filtering rather than crop-to-volume storage. For this in-volume "
                "candidate lattice, clipping the overlapping AABB is exactly distance- and label-invariant. The lack "
                "of clipping is therefore a provenance/diagnostic issue, not the numerical cause of the 726 count."
            ),
        },
        "hard_adjacency_replay": {
            "recorded_candidate_count": len(recorded_candidates),
            "recorded_hard_structure_adjacency_count": sum(
                str(row.get("public_morphology_stratum")) == "public_hard_structure_adjacency"
                for row in recorded_candidates
            ),
            "recomputed_hard_structure_adjacency_count": hard_count_with_soundwall,
            "recomputed_hard_count_without_soundwall_on_frozen_support": hard_count_without_soundwall,
            "hard_labels_attributable_to_soundwall_on_frozen_support": hard_labels_attributable_to_soundwall,
            "soundwall_within_hard_band_any_count": soundwall_within_band_any_count,
            "soundwall_nearest_candidate_count": nearest_soundwall_count,
            "soundwall_nearest_within_hard_band_count": nearest_soundwall_within_band_count,
            "recorded_soundwall_nearest_within_hard_band_count": int(
                recorded_diagnostic.get("nearest_within_hard_adjacency_count")
            ),
            "recorded_hard_label_mismatch_count": recorded_hard_label_mismatch_count,
            "interpretation": (
                "The 726/1520 figure is reproduced solely from the recorded public AABB geometry, fixed 4m lattice, "
                "fixed support heights, and recorded 8m hard-adjacency rule. It is therefore a morphology-definition "
                "outcome, not evidence that 726 independently sampled scene locations have confirmed physical collision."
            ),
        },
        "collision_vs_morphology_role": role,
        "checks": checks,
        "passed": all(checks.values()),
        "gate_status": "pass_diagnostic_only" if all(checks.values()) else "fail_input_or_replay_validation",
        "falsifiable_conclusions": [
            "If a future pure replay using the same public manifest, hard boxes, 4m grid, support z values, and 8m rule does not recover 726 nearest-within-band candidates for public_hard_box_06, this audit is falsified.",
            "If clipping each hard AABB to the formal volume changes any in-volume candidate nearest hard distance or hard label, the clipping-invariance conclusion is falsified.",
            "If the soundwall appears in the contract-linked structural_boxes_first trajectory proxy without rebuilding that artifact, the saved role-mismatch conclusion is falsified.",
            "The underlying USD mesh collision state remains unproven here; a non-mutating UsdPhysics/mesh or contact query can confirm or reject collision independently of this morphology result.",
        ],
        "next_safe_action": (
            "Do not tune the threshold, target distribution, or generator. First run a versioned, read-only USD collision "
            "provenance check for Prop__extrusion_soundwall_01 (UsdPhysics collision API plus collision-mesh/contact "
            "evidence) and compare it to the existing full_city_motion_boxes proxy. Treat any later geometry-role change "
            "as a separately reviewed artifact migration, not a calibration adjustment."
        ),
    }


def _self_test() -> dict[str, bool]:
    volume = _volume_to_box([0.0, 10.0, 0.0, 10.0, 0.0, 10.0])
    full = {"min": [-5.0, -5.0, 2.0], "max": [5.0, 15.0, 8.0]}
    clipped = _clip_box_to_volume(full, volume)
    point = [9.0, 9.0, 9.0]
    outside = {"min": [11.0, 0.0, 0.0], "max": [12.0, 1.0, 1.0]}
    return {
        "clip_preserves_overlapping_box": clipped is not None and clipped["min"] == [0.0, 0.0, 2.0],
        "distance_is_invariant_for_point_inside_volume": clipped is not None
        and math.isclose(_point_box_distance(point, full), _point_box_distance(point, clipped), abs_tol=1.0e-12),
        "non_overlapping_box_clips_to_none": _clip_box_to_volume(outside, volume) is None,
        "point_inside_box": _inside_box([0.0, 5.0, 5.0], volume),
    }


def _markdown(report: dict[str, Any]) -> str:
    clipping = report["formal_volume_clipping"]
    replay = report["hard_adjacency_replay"]
    role = report["collision_vs_morphology_role"]
    lines = [
        "# public_hard_box_06 Geometry Root-Cause Audit",
        "",
        f"gate status: `{report['gate_status']}`",
        "",
        "| check | result |",
        "|---|---:|",
        f"| public support candidates | `{replay['recorded_candidate_count']}` |",
        f"| soundwall nearest within fixed hard band | `{replay['soundwall_nearest_within_hard_band_count']}` |",
        f"| hard labels attributable to soundwall on frozen support | `{replay['hard_labels_attributable_to_soundwall_on_frozen_support']}` |",
        f"| raw lattice cells inside soundwall AABB | `{clipping['soundwall_inside_raw_lattice_count']}` |",
        f"| clipping-induced hard-label changes | `{clipping['formal_clip_hard_label_changed_count']}` |",
        f"| soundwall recorded in trajectory collision proxy | `{str(role['is_recorded_trajectory_collision_proxy_member']).lower()}` |",
        "",
        "The large soundwall AABB changes when formally clipped, but clipping is exactly invariant for the already in-volume support lattice. The 726 count is therefore driven by the recorded visual/morphology AABB plus fixed lattice and threshold, not by the absence of AABB cropping. It is not, by itself, evidence of confirmed physical collision at 726 scene locations.",
        "",
        "The saved geometry artifacts place the soundwall in public morphology hard boxes while omitting it from the recorded trajectory collision proxy list. This is a role mismatch, not proof about the mesh's actual PhysX collision state.",
        "",
        "Next safe action: run the recorded collision-provenance check before any generator, threshold, or target-distribution change.",
    ]
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--support-artifact", type=Path, default=DEFAULT_SUPPORT_ARTIFACT)
    parser.add_argument("--geometry-artifact", type=Path, default=DEFAULT_GEOMETRY_ARTIFACT)
    parser.add_argument("--public-manifest", type=Path, default=DEFAULT_PUBLIC_MANIFEST)
    parser.add_argument("--geometry-contract", type=Path)
    parser.add_argument("--structural-collision-boxes", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        checks = _self_test()
        print(json.dumps({"self_test": checks, "passed": all(checks.values())}, indent=2, sort_keys=True))
        return 0 if all(checks.values()) else 1
    support_path = args.support_artifact.resolve()
    geometry_path = args.geometry_artifact.resolve()
    public_manifest_path = args.public_manifest.resolve()
    geometry_contract_path = (
        args.geometry_contract.resolve() if args.geometry_contract else geometry_path.with_name("geometry_contract.json")
    )
    structural_collision_path = (
        args.structural_collision_boxes.resolve()
        if args.structural_collision_boxes
        else geometry_path.with_name("structural_collision_boxes.json")
    )
    for path in (
        support_path,
        geometry_path,
        public_manifest_path,
        geometry_contract_path,
        structural_collision_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    report = _audit(
        support_path=support_path,
        geometry_path=geometry_path,
        public_manifest_path=public_manifest_path,
        geometry_contract_path=geometry_contract_path,
        structural_collision_path=structural_collision_path,
    )
    output_path = args.output.resolve()
    _write_json(output_path, report)
    output_path.with_suffix(".md").write_text(_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "audit": _rel(output_path),
                "gate_status": report["gate_status"],
                "passed": report["passed"],
                "soundwall_nearest_within_hard_band_count": report["hard_adjacency_replay"][
                    "soundwall_nearest_within_hard_band_count"
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
