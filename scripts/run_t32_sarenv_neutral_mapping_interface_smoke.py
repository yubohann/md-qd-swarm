"""Run a CPU-only public-input smoke for the SAREnv neutral-control interface.

This is deliberately *not* a T32 realism-calibration or promotion artifact.
It reads a frozen SAREnv source-control artifact, policy-loadable public T32
manifests, and a public geometry artifact.  It refuses hidden target manifests,
does not generate targets, and only derives a uniform public support surface
after public legality filtering.  The output proves that the future
source-to-T32 mapping interface has a reproducible, public-only input path;
it cannot unlock training, collection, validation64, blind128, or a realism
claim.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PLAN_DIR = ROOT / "T32_SPLIT_PLANS_2026-07-07"
DEFAULT_SOURCE_CONTROL = PLAN_DIR / "T32_SARENV_NEUTRAL_SOURCE_CONTROL_2026-07-11.json"
DEFAULT_REALISM_REGISTRY = PLAN_DIR / "T32_REALISM_CALIBRATION_REGISTRY_2026-07-11.json"
DEFAULT_MACHINE_CONTRACT = PLAN_DIR / "T32_MACHINE_CONTRACT_2026-07-11.json"
DEFAULT_OUTPUT = (
    ROOT
    / "paper_notes"
    / "t32_sarenv_neutral_mapping_interface_smoke_20260711"
    / "sarenv_neutral_mapping_interface_smoke.json"
)

SOURCE_SCHEMA = "md_qd_swarm_t32_sarenv_neutral_source_control_v2"
REALISM_REGISTRY_SCHEMA = "md_qd_swarm_t32_realism_calibration_registry_v2"
MACHINE_CONTRACT_SCHEMA = "md_qd_swarm_t32_machine_contract_v2"
PUBLIC_MANIFEST_SCHEMA = "md_qd_swarm_s4_s5_e10_city_public_target_density_manifest_v1"
GEOMETRY_SCHEMA = "md_qd_swarm_s4_s5_opening_aware_city_geometry_v1"
MAPPING_VERSION = "t32_sarenv_public_geometry_mapping_spec_v2"
SMOKE_SCHEMA = "md_qd_swarm_t32_sarenv_neutral_mapping_interface_smoke_v1"

_FORBIDDEN_PUBLIC_KEYS = {
    "targets",
    "hidden_manifest_path",
    "source_scene_manifest_path",
    "audit_scene_manifest_path",
    "evaluator_hidden_target_manifest",
}


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def _rooted_path(value: Any, *, field: str) -> Path:
    """Resolve a source-control path without allowing it to escape the project."""
    raw = Path(str(value or ""))
    candidate = raw if raw.is_absolute() else ROOT / raw
    resolved = candidate.resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"{field} escapes the project root: {value!r}") from exc
    return resolved


def _git_provenance(repo: Path) -> dict[str, Any]:
    def _run(*arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(repo), *arguments],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )

    try:
        revision = _run("rev-parse", "HEAD")
        origin = _run("config", "--get", "remote.origin.url")
        status = _run("status", "--porcelain=v1")
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "git_revision_available": False,
            "commit": None,
            "origin": None,
            "worktree_clean": None,
            "error": repr(exc),
        }
    return {
        "git_revision_available": revision.returncode == 0 and bool(revision.stdout.strip()),
        "commit": revision.stdout.strip() or None,
        "origin": origin.stdout.strip() or None,
        "worktree_clean": status.returncode == 0 and not status.stdout.strip(),
        "error": None,
    }


def _validate_source_provenance(source: dict[str, Any]) -> dict[str, Any]:
    """Recheck the immutable SAREnv inputs recorded by source-control."""
    errors: list[str] = []
    provenance = source.get("provenance")
    if not isinstance(provenance, dict):
        return {
            "valid": False,
            "errors": ["source_control_provenance_missing"],
            "git": {},
            "source_files": {},
        }

    try:
        source_root = _rooted_path(provenance.get("sarenv_root"), field="sarenv_root")
    except ValueError as exc:
        errors.append(str(exc))
        source_root = ROOT
    if not source_root.is_dir():
        errors.append("sarenv_root_missing")

    expected_commit = str(provenance.get("sarenv_git_commit") or "")
    git = _git_provenance(source_root) if source_root.is_dir() else {}
    if not expected_commit:
        errors.append("sarenv_git_commit_missing")
    elif git.get("commit") != expected_commit:
        errors.append("sarenv_git_commit_stale")
    if git.get("worktree_clean") is not True:
        errors.append("sarenv_worktree_not_clean")
    origin = str(git.get("origin") or "").lower().replace(".git", "")
    if "namurproject/sarenv" not in origin:
        errors.append("sarenv_git_origin_not_official")

    source_files = provenance.get("source_files")
    expected_names = {"lost_person", "metrics", "generation", "feature_weights"}
    observed_files: dict[str, Any] = {}
    if not isinstance(source_files, dict) or set(source_files) != expected_names:
        errors.append("source_file_inventory_mismatch")
        source_files = {}
    for name in sorted(expected_names):
        row = source_files.get(name)
        if not isinstance(row, dict):
            errors.append(f"source_file_missing:{name}")
            continue
        try:
            path = _rooted_path(row.get("path"), field=f"source_files.{name}.path")
        except ValueError as exc:
            errors.append(str(exc))
            continue
        actual = {
            "path": _rel(path),
            "present": path.is_file(),
            "sha256": _sha256(path) if path.is_file() else None,
            "size_bytes": path.stat().st_size if path.is_file() else None,
        }
        observed_files[name] = actual
        if not path.is_file():
            errors.append(f"source_file_absent:{name}")
            continue
        if str(row.get("sha256") or "") != actual["sha256"]:
            errors.append(f"source_file_hash_stale:{name}")
        expected_size = row.get("size_bytes")
        if (
            not isinstance(expected_size, int)
            or isinstance(expected_size, bool)
            or expected_size != actual["size_bytes"]
        ):
            errors.append(f"source_file_size_stale:{name}")

    return {
        "valid": not errors,
        "errors": errors,
        "git": git,
        "source_files": observed_files,
    }


def _canonical_sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _finite_float(value: Any, *, field: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    return number


def _walk_keys(value: Any, *, prefix: str = "") -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            current = f"{prefix}.{key}" if prefix else str(key)
            yield current
            yield from _walk_keys(child, prefix=current)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk_keys(child, prefix=f"{prefix}[{index}]")


def _validate_public_manifest(payload: dict[str, Any], *, path: Path) -> dict[str, Any]:
    errors: list[str] = []
    if str(payload.get("schema")) != PUBLIC_MANIFEST_SCHEMA:
        errors.append("schema_mismatch")
    if str(payload.get("manifest_role")) != "policy_planner_training_public_input":
        errors.append("manifest_role_not_public_policy_input")
    if payload.get("policy_may_load_this_file") is not True:
        errors.append("policy_may_load_this_file_not_true")
    if payload.get("target_coordinates_available_to_policy") is not False:
        errors.append("target_coordinates_available_to_policy_not_false")
    if payload.get("evaluator_hidden_manifest_required") is not True:
        errors.append("evaluator_hidden_manifest_required_not_true")
    if payload.get("policy_must_not_load_source_scene_manifest") is not True:
        errors.append("policy_must_not_load_source_scene_manifest_not_true")

    forbidden_inputs = {str(value) for value in (payload.get("forbidden_policy_inputs") or [])}
    if "hidden target coordinates" not in forbidden_inputs:
        errors.append("hidden_target_coordinates_not_forbidden")
    if "evaluator_hidden_target_manifest" not in forbidden_inputs:
        errors.append("hidden_manifest_not_forbidden")

    forbidden_key_paths = [
        key_path
        for key_path in _walk_keys(payload)
        if key_path.rsplit(".", 1)[-1] in _FORBIDDEN_PUBLIC_KEYS
    ]
    if forbidden_key_paths:
        errors.append("forbidden_public_key:" + ",".join(sorted(forbidden_key_paths)))

    volume = payload.get("formal_scoring_volume_m")
    if not isinstance(volume, list) or len(volume) != 6:
        errors.append("formal_scoring_volume_missing_or_invalid")
    else:
        try:
            x_min, x_max, y_min, y_max, z_min, z_max = [
                _finite_float(value, field="formal_scoring_volume_m") for value in volume
            ]
            if not (x_min < x_max and y_min < y_max and z_min < z_max):
                errors.append("formal_scoring_volume_nonincreasing")
        except (TypeError, ValueError):
            errors.append("formal_scoring_volume_nonfinite")

    starts = payload.get("drone_starts")
    if not isinstance(starts, list) or not starts:
        errors.append("drone_starts_missing")
    else:
        try:
            for index, start in enumerate(starts):
                if not isinstance(start, list) or len(start) != 3:
                    raise ValueError(f"start {index} is not xyz")
                [_finite_float(value, field=f"drone_starts[{index}]") for value in start]
        except (TypeError, ValueError):
            errors.append("drone_starts_nonfinite_or_invalid")

    public_geometry_identity = {
        "formal_scoring_volume_m": payload.get("formal_scoring_volume_m"),
        "drone_starts": payload.get("drone_starts"),
        "region": payload.get("region"),
        "task_obstacle_prims": payload.get("task_obstacle_prims"),
        "sensor_config": payload.get("sensor_config"),
    }
    return {
        "path": _rel(path),
        "sha256": _sha256(path),
        "target_density_seed": int(payload.get("target_density_seed", -1)),
        "target_count": int(payload.get("target_count", -1)),
        "public_geometry_signature_sha256": _canonical_sha256(public_geometry_identity),
        "valid_public_only_input": not errors,
        "errors": errors,
    }


def _validate_geometry(payload: dict[str, Any], *, path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    errors: list[str] = []
    if str(payload.get("schema")) != GEOMETRY_SCHEMA:
        errors.append("schema_mismatch")
    if payload.get("target_coordinates_used") is not False:
        errors.append("target_coordinates_used_not_false")
    geometry_source = str(payload.get("geometry_source") or "")
    if not geometry_source.startswith("opening_aware_"):
        errors.append("geometry_source_not_public_opening_aware_artifact")

    boxes = payload.get("hard_block_boxes")
    parsed_boxes: list[dict[str, Any]] = []
    if not isinstance(boxes, list) or not boxes:
        errors.append("hard_block_boxes_missing")
    else:
        for index, raw in enumerate(boxes):
            if not isinstance(raw, dict):
                errors.append(f"hard_block_boxes[{index}]_not_object")
                continue
            try:
                lo = [_finite_float(value, field=f"hard_block_boxes[{index}].min") for value in raw["min"]]
                hi = [_finite_float(value, field=f"hard_block_boxes[{index}].max") for value in raw["max"]]
                if len(lo) != 3 or len(hi) != 3 or any(a >= b for a, b in zip(lo, hi, strict=True)):
                    raise ValueError("invalid bounds")
                parsed_boxes.append({"min": lo, "max": hi})
            except (KeyError, TypeError, ValueError):
                errors.append(f"hard_block_boxes[{index}]_invalid_bounds")

    return (
        {
            "path": _rel(path),
            "sha256": _sha256(path),
            "geometry_source": geometry_source,
            "target_coordinates_used": payload.get("target_coordinates_used"),
            "hard_block_box_count": len(parsed_boxes),
            "valid_public_geometry_input": not errors,
            "errors": errors,
        },
        parsed_boxes,
    )


def _inside_box(point: tuple[float, float, float], box: dict[str, Any]) -> bool:
    lo = box["min"]
    hi = box["max"]
    return all(lo[index] <= point[index] <= hi[index] for index in range(3))


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    order = np.argsort(values, kind="stable")
    ordered_values = values[order]
    ordered_weights = weights[order]
    total = float(ordered_weights.sum())
    if total <= 0.0:
        return 0.0
    index = int(np.searchsorted(np.cumsum(ordered_weights), quantile * total, side="left"))
    return float(ordered_values[min(index, len(ordered_values) - 1)])


def _connected_components(mask: np.ndarray) -> list[int]:
    visited = np.zeros(mask.shape, dtype=bool)
    sizes: list[int] = []
    height, width = mask.shape
    for row in range(height):
        for col in range(width):
            if not mask[row, col] or visited[row, col]:
                continue
            stack = [(row, col)]
            visited[row, col] = True
            size = 0
            while stack:
                current_row, current_col = stack.pop()
                size += 1
                for next_row, next_col in (
                    (current_row - 1, current_col),
                    (current_row + 1, current_col),
                    (current_row, current_col - 1),
                    (current_row, current_col + 1),
                ):
                    if (
                        0 <= next_row < height
                        and 0 <= next_col < width
                        and mask[next_row, next_col]
                        and not visited[next_row, next_col]
                    ):
                        visited[next_row, next_col] = True
                        stack.append((next_row, next_col))
            sizes.append(size)
    return sizes


def _derive_public_support(
    public_manifest: dict[str, Any],
    boxes: list[dict[str, Any]],
    *,
    grid_step_m: float,
    support_z_m: float,
) -> dict[str, Any]:
    if grid_step_m <= 0.0 or not math.isfinite(grid_step_m):
        raise ValueError("grid_step_m must be a finite positive value")
    volume = [float(value) for value in public_manifest["formal_scoring_volume_m"]]
    x_min, x_max, y_min, y_max, z_min, z_max = volume
    if not z_min <= support_z_m <= z_max:
        raise ValueError("support_z_m is outside public formal_scoring_volume_m")

    x_values = np.arange(x_min + grid_step_m / 2.0, x_max, grid_step_m, dtype=np.float64)
    y_values = np.arange(y_min + grid_step_m / 2.0, y_max, grid_step_m, dtype=np.float64)
    points: list[tuple[float, float, float]] = []
    for y_value in y_values:
        for x_value in x_values:
            point = (float(x_value), float(y_value), float(support_z_m))
            if not any(_inside_box(point, box) for box in boxes):
                points.append(point)
    if not points:
        raise ValueError("public legality filtering left no support cells")

    point_array = np.asarray(points, dtype=np.float64)
    weights = np.full(len(points), 1.0 / len(points), dtype=np.float64)
    starts = np.asarray(public_manifest["drone_starts"], dtype=np.float64)
    start_center = starts[:, :2].mean(axis=0)
    corner_distances = np.asarray(
        [
            math.dist(start_center.tolist(), [corner_x, corner_y])
            for corner_x in (x_min, x_max)
            for corner_y in (y_min, y_max)
        ],
        dtype=np.float64,
    )
    normalizer = max(float(corner_distances.max()), 1e-12)
    radial = np.clip(np.linalg.norm(point_array[:, :2] - start_center, axis=1) / normalizer, 0.0, 1.0)

    tiles = np.zeros((16, 16), dtype=np.float64)
    x_normalized = np.clip((point_array[:, 0] - x_min) / (x_max - x_min), 0.0, 1.0 - 1e-12)
    y_normalized = np.clip((point_array[:, 1] - y_min) / (y_max - y_min), 0.0, 1.0 - 1e-12)
    rows = np.floor(y_normalized * 16).astype(int)
    cols = np.floor(x_normalized * 16).astype(int)
    np.add.at(tiles, (rows, cols), weights)
    positive_tiles = tiles[tiles > 0.0]
    threshold = float(np.quantile(positive_tiles, 0.75)) if positive_tiles.size else math.inf
    high_mask = tiles >= threshold
    cluster_sizes = _connected_components(high_mask)
    entropy = float(-(weights * np.log(weights)).sum())
    metrics = {
        "normalization": "unit_probability_mass; center-normalized 2D radial distance; fixed 16x16 grid",
        "support_cell_count": len(points),
        "cell_probability_hhi": float(np.square(weights).sum()),
        "normalized_entropy": entropy / math.log(len(weights)) if len(weights) > 1 else 0.0,
        "weighted_radial_fraction_mean": float(np.dot(weights, radial)),
        "weighted_radial_fraction_p50": _weighted_quantile(radial, weights, 0.50),
        "weighted_radial_fraction_p90": _weighted_quantile(radial, weights, 0.90),
        "coarse_cluster_definition": "4-connected 16x16 tiles at or above the positive-tile p75 mass",
        "coarse_high_mass_cluster_count": len(cluster_sizes),
        "coarse_high_mass_probability": float(tiles[high_mask].sum()) if cluster_sizes else 0.0,
        "coarse_high_mass_tile_fraction": float(high_mask.mean()),
        "largest_cluster_tile_fraction": (
            0.0 if not cluster_sizes else max(cluster_sizes) / float(tiles.size)
        ),
    }
    surface_identity = {
        "formal_scoring_volume_m": volume,
        "drone_starts": [[float(value) for value in row] for row in starts.tolist()],
        "hard_block_boxes": boxes,
        "grid_step_m": float(grid_step_m),
        "support_z_m": float(support_z_m),
        "selection_rule": "uniform mass over public grid cells outside public hard-block boxes",
    }
    return {
        "surface_sha256": _canonical_sha256(surface_identity),
        "support_parameters": {
            "grid_step_m": float(grid_step_m),
            "support_z_m": float(support_z_m),
            "selection_rule": surface_identity["selection_rule"],
            "hidden_target_coordinates_read": False,
            "policy_or_method_outcomes_read": False,
        },
        "metrics": metrics,
    }


def _finite_metric_interface(source: dict[str, Any], surface: dict[str, Any]) -> dict[str, Any]:
    source_fit = ((source.get("spatial_source_summary") or {}).get("source_fit") or {})
    metric_names = [
        "normalized_entropy",
        "weighted_radial_fraction_mean",
        "weighted_radial_fraction_p50",
        "weighted_radial_fraction_p90",
        "coarse_high_mass_cluster_count",
        "coarse_high_mass_probability",
    ]
    rows: list[dict[str, Any]] = []
    for name in metric_names:
        band = source_fit.get(name) or {}
        value = surface["metrics"].get(name)
        try:
            source_min = _finite_float(band["min"], field=f"source_fit.{name}.min")
            source_max = _finite_float(band["max"], field=f"source_fit.{name}.max")
            t32_value = _finite_float(value, field=f"surface.{name}")
            compatible = source_min <= source_max and math.isfinite(t32_value)
        except (KeyError, TypeError, ValueError):
            source_min = None
            source_max = None
            t32_value = None
            compatible = False
        rows.append(
            {
                "metric": name,
                "source_fit_min": source_min,
                "source_fit_max": source_max,
                "public_support_value": t32_value,
                "interface_values_finite": compatible,
                "within_source_fit_range": (
                    None
                    if not compatible
                    else bool(float(source_min) <= float(t32_value) <= float(source_max))
                ),
            }
        )
    return {
        "metric_rows": rows,
        "all_required_source_summary_metrics_present": all(
            bool(row["interface_values_finite"]) for row in rows
        ),
        "claim_boundary": (
            "Range membership is a display-only compatibility check. It is not a calibrated distribution "
            "distance, does not use a T32 target manifest, and cannot satisfy a promotion threshold."
        ),
    }


def _self_test() -> dict[str, bool]:
    points = np.asarray([[0.25, 0.25], [0.75, 0.75], [0.25, 0.75], [0.75, 0.25]], dtype=np.float64)
    weights = np.full(4, 0.25, dtype=np.float64)
    radial = np.linalg.norm(points - np.asarray([0.5, 0.5]), axis=1)
    p50 = _weighted_quantile(radial, weights, 0.50)
    reversed_p50 = _weighted_quantile(radial[::-1], weights[::-1], 0.50)
    fixture = {
        "schema": PUBLIC_MANIFEST_SCHEMA,
        "manifest_role": "policy_planner_training_public_input",
        "policy_may_load_this_file": True,
        "target_coordinates_available_to_policy": False,
        "evaluator_hidden_manifest_required": True,
        "policy_must_not_load_source_scene_manifest": True,
        "forbidden_policy_inputs": ["hidden target coordinates", "evaluator_hidden_target_manifest"],
        "formal_scoring_volume_m": [0, 1, 0, 1, 0, 1],
        "drone_starts": [[0.0, 0.0, 0.5]],
        "target_density_seed": 1,
        "target_count": 32,
    }
    valid = _validate_public_manifest(fixture, path=Path(__file__))
    invalid_fixture = dict(fixture)
    invalid_fixture["targets"] = [[0.5, 0.5, 0.5]]
    invalid = _validate_public_manifest(invalid_fixture, path=Path(__file__))
    return {
        "weighted_quantile_order_invariant": math.isclose(p50, reversed_p50, abs_tol=1e-12),
        "public_manifest_fixture_accepted": bool(valid["valid_public_only_input"]),
        "hidden_target_key_fixture_rejected": not bool(invalid["valid_public_only_input"]),
    }


def _markdown(report: dict[str, Any]) -> str:
    calibration_contract = report["calibration_contract"]
    lines = [
        "# SAREnv neutral mapping interface smoke",
        "",
        f"status: `{report['status']}`",
        f"passed: `{str(report['passed']).lower()}`",
        "",
        report["claim_boundary"],
        "",
        "The interface inputs are intentionally train-inner-dev only and must not be reused as the "
        "realism-promotion holdout:",
        "",
        f"- interface target seeds: `{calibration_contract['interface_input_target_seeds']}`",
        f"- promotion split: `{calibration_contract['promotion_split']['name']}`",
        f"- overlap: `{calibration_contract['interface_input_seed_overlap_with_promotion_split']}`",
        f"- source provenance current: `{str(report['source_control']['provenance_validation']['valid']).lower()}`",
        "",
        "| public manifest | public-only valid | support hash | support cells |",
        "|---|---:|---|---:|",
    ]
    for row in report["public_inputs"]:
        support = row.get("public_support") or {}
        lines.append(
            "| `{path}` | `{valid}` | `{surface}` | `{cells}` |".format(
                path=row["path"],
                valid=str(row["valid_public_only_input"]).lower(),
                surface=support.get("surface_sha256", "-"),
                cells=(support.get("metrics") or {}).get("support_cell_count", "-"),
            )
        )
    lines.extend(
        [
            "",
            "The derived support uses only formal public volume, public drone starts, and public hard-block boxes. "
            "It is a uniform support surface, not a target manifest or a real-world distribution estimate.",
            "",
            "| metric | finite interface | source-fit range membership |",
            "|---|---:|---:|",
        ]
    )
    for row in report["distribution_metric_interface"]["metric_rows"]:
        membership = row["within_source_fit_range"]
        lines.append(
            f"| `{row['metric']}` | `{str(row['interface_values_finite']).lower()}` | "
            f"`{'-' if membership is None else str(membership).lower()}` |"
        )
    lines.extend(
        [
            "",
            "This artifact is intentionally not registered as promotion evidence. It leaves empirical T32 calibration blocked.",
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
    parser.add_argument("--grid-step-m", type=float, default=8.0)
    parser.add_argument("--support-z-m", type=float, default=11.0)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        checks = _self_test()
        print(json.dumps({"self_test": checks, "passed": all(checks.values())}, indent=2, sort_keys=True))
        return 0 if all(checks.values()) else 1

    if not args.public_manifest:
        raise ValueError("At least one --public-manifest is required unless --self-test is used")
    if args.geometry_artifact is None:
        raise ValueError("--geometry-artifact is required unless --self-test is used")

    source_path = args.source_control.resolve()
    realism_registry_path = args.realism_registry.resolve()
    machine_contract_path = args.machine_contract.resolve()
    geometry_path = args.geometry_artifact.resolve()
    source = _read_json(source_path)
    realism_registry = _read_json(realism_registry_path)
    machine_contract = _read_json(machine_contract_path)
    geometry = _read_json(geometry_path)
    source_errors: list[str] = []
    source_provenance = _validate_source_provenance(source)
    source_errors.extend(str(error) for error in source_provenance["errors"])
    if str(source.get("schema")) != SOURCE_SCHEMA:
        source_errors.append("source_control_schema_mismatch")
    if not bool((source.get("source_adapter_readiness") or {}).get("ready")):
        source_errors.append("source_adapter_not_ready")
    mapping = source.get("t32_public_geometry_mapping_specification") or {}
    if str(mapping.get("version")) != MAPPING_VERSION:
        source_errors.append("mapping_version_mismatch")
    if str(mapping.get("status")) != "specification_only_t32_neutral_manifests_not_generated":
        source_errors.append("mapping_status_not_expected_pending_state")
    forbidden_mapping_inputs = {str(value).lower() for value in (mapping.get("forbidden_inputs") or [])}
    if not any("hidden" in value and "target" in value for value in forbidden_mapping_inputs):
        source_errors.append("source_mapping_does_not_forbid_hidden_targets")
    if not any("method" in value and "outcome" in value for value in forbidden_mapping_inputs):
        source_errors.append("source_mapping_does_not_forbid_method_outcomes")
    source_does_not_unlock = {
        str(value) for value in ((source.get("source_adapter_readiness") or {}).get("does_not_unlock") or [])
    }
    required_non_unlocks = {"policy training", "validation64", "blind128"}

    contract_errors: list[str] = []
    if str(realism_registry.get("schema")) != REALISM_REGISTRY_SCHEMA:
        contract_errors.append("realism_registry_schema_mismatch")
    if str(machine_contract.get("schema")) != MACHINE_CONTRACT_SCHEMA:
        contract_errors.append("machine_contract_schema_mismatch")
    neutral_reference = realism_registry.get("neutral_reference") or {}
    if str(neutral_reference.get("source_adapter_artifact")) != _rel(source_path):
        contract_errors.append("realism_registry_source_control_path_mismatch")
    promotion_contract = realism_registry.get("promotion_artifact_contract") or {}
    if str(promotion_contract.get("source_control_schema")) != SOURCE_SCHEMA:
        contract_errors.append("promotion_contract_source_schema_mismatch")
    if str(promotion_contract.get("source_mapping_version")) != MAPPING_VERSION:
        contract_errors.append("promotion_contract_mapping_version_mismatch")
    registry_promotion = realism_registry.get("promotion_evidence") or {}
    source_promotion = source.get("promotion_evidence") or {}
    if bool(registry_promotion.get("source_adapter_ready")) != bool(
        (source.get("source_adapter_readiness") or {}).get("ready")
    ):
        contract_errors.append("registry_source_adapter_ready_mismatch")
    if {
        str(key): value
        for key, value in registry_promotion.items()
        if str(key) != "source_adapter_ready"
    } != source_promotion:
        contract_errors.append("registry_source_promotion_evidence_mismatch")
    if str((machine_contract.get("authority") or {}).get("sarenv_neutral_source_control")) != _rel(source_path):
        contract_errors.append("machine_contract_source_control_path_mismatch")
    promotion_split = promotion_contract.get("split") or {}
    promotion_seeds = {int(value) for value in (promotion_split.get("seeds") or [])}
    machine_holdout_seeds = {
        int(value) for value in ((machine_contract.get("split_contract") or {}).get("profile_holdout_seeds") or [])
    }
    if promotion_seeds != machine_holdout_seeds:
        contract_errors.append("promotion_split_disagrees_with_machine_profile_holdout")

    geometry_summary, boxes = _validate_geometry(geometry, path=geometry_path)
    public_rows: list[dict[str, Any]] = []
    for public_path_any in args.public_manifest:
        public_path = public_path_any.resolve()
        public_payload = _read_json(public_path)
        row = _validate_public_manifest(public_payload, path=public_path)
        if row["valid_public_only_input"] and geometry_summary["valid_public_geometry_input"]:
            row["public_support"] = _derive_public_support(
                public_payload,
                boxes,
                grid_step_m=float(args.grid_step_m),
                support_z_m=float(args.support_z_m),
            )
        public_rows.append(row)

    support_hashes_by_public_geometry: dict[str, set[str]] = {}
    for row in public_rows:
        if not row.get("public_support"):
            continue
        public_signature = str(row.get("public_geometry_signature_sha256") or "")
        support_hashes_by_public_geometry.setdefault(public_signature, set()).add(
            str((row.get("public_support") or {}).get("surface_sha256") or "")
        )
    first_support = next((row.get("public_support") for row in public_rows if row.get("public_support")), None)
    input_target_seeds = {int(row["target_density_seed"]) for row in public_rows}
    innerdev_seeds = {
        int(value)
        for value in (
            (((machine_contract.get("split_contract") or {}).get("train_partition") or {}).get("inner_dev_seeds"))
            or []
        )
    }
    metric_interface = (
        _finite_metric_interface(source, first_support)
        if first_support is not None
        else {
            "metric_rows": [],
            "all_required_source_summary_metrics_present": False,
            "claim_boundary": "No valid public support surface was available.",
        }
    )
    self_checks = _self_test()
    checks = {
        "source_control_valid_and_pending_only": not source_errors,
        "source_provenance_current": bool(source_provenance["valid"]),
        "public_geometry_target_independent": bool(geometry_summary["valid_public_geometry_input"]),
        "all_public_manifests_public_only": bool(public_rows) and all(
            bool(row["valid_public_only_input"]) for row in public_rows
        ),
        "all_public_supports_derived": bool(public_rows) and all(
            bool(row.get("public_support")) for row in public_rows
        ),
        "equivalent_public_geometry_has_seed_invariant_support": bool(
            support_hashes_by_public_geometry
        ) and all(len(hashes) == 1 for hashes in support_hashes_by_public_geometry.values()),
        "source_distribution_metric_interface_complete": bool(
            metric_interface["all_required_source_summary_metrics_present"]
        ),
        "pure_python_self_test": all(self_checks.values()),
        "source_adapter_explicitly_does_not_unlock_protected_work": required_non_unlocks.issubset(
            source_does_not_unlock
        ),
        "realism_registry_and_machine_contract_bind_source": not contract_errors,
        "interface_smoke_uses_train_innerdev_not_realism_holdout": bool(input_target_seeds)
        and input_target_seeds.issubset(innerdev_seeds)
        and not bool(input_target_seeds & promotion_seeds),
    }
    report = {
        "schema": SMOKE_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "interface_smoke_passed_not_empirical_t32_realism_calibration"
        if all(checks.values())
        else "interface_smoke_failed",
        "passed": all(checks.values()),
        "claim_boundary": (
            "This CPU-only smoke proves a public-only neutral-support interface. It does not generate or compare "
            "T32 target manifests, does not calibrate a real-world target distribution, and cannot unlock any "
            "training, collection, validation, blind evaluation, or paper realism claim."
        ),
        "source_control": {
            "path": _rel(source_path),
            "sha256": _sha256(source_path),
            "schema": source.get("schema"),
            "mapping_version": mapping.get("version"),
            "mapping_status": mapping.get("status"),
            "does_not_unlock": sorted(source_does_not_unlock),
            "promotion_evidence_snapshot": source.get("promotion_evidence") or {},
            "provenance_validation": source_provenance,
            "errors": source_errors,
        },
        "calibration_contract": {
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
            "promotion_split": {
                "name": promotion_split.get("name"),
                "role": promotion_split.get("role"),
                "seeds": sorted(promotion_seeds),
            },
            "interface_input_target_seeds": sorted(input_target_seeds),
            "interface_input_seed_overlap_with_promotion_split": sorted(input_target_seeds & promotion_seeds),
            "interface_input_seeds_in_train_innerdev": sorted(input_target_seeds & innerdev_seeds),
            "errors": contract_errors,
        },
        "public_geometry": geometry_summary,
        "public_inputs": public_rows,
        "support_hashes_by_public_geometry": {
            signature: sorted(hashes)
            for signature, hashes in sorted(support_hashes_by_public_geometry.items())
        },
        "distribution_metric_interface": metric_interface,
        "checks": checks,
        "self_test": self_checks,
        "promotion_eligibility": {
            "eligible": False,
            "reasons": [
                "This smoke derives a uniform public support surface, not a versioned T32 neutral target manifest.",
                "No public morphology-stratum adapter exists yet.",
                "No preregistered source-holdout or distribution-distance test was run.",
                "No method ranking, distance sensitivity, or same-contract baseline evidence was consulted.",
            ],
        },
    }
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    output_path.with_suffix(".md").write_text(_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": _rel(output_path),
                "passed": report["passed"],
                "status": report["status"],
                "promotion_eligible": False,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
