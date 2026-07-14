"""Build an auditable SAREnv source control without running T32 experiments.

This adapter reads only the public SAREnv dataset and source code.  It records
source-distribution statistics and a public-geometry mapping specification; it
does not create T32 target manifests and cannot unlock a realism claim.
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict, deque
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
from typing import Any, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SARENV_ROOT = ROOT / "external" / "public_benchmarks" / "SAREnv_git"
DEFAULT_DATASET_ROOT = SARENV_ROOT / "sarenv_dataset"
DEFAULT_OUTPUT = (
    ROOT
    / "T32_SPLIT_PLANS_2026-07-07"
    / "T32_SARENV_NEUTRAL_SOURCE_CONTROL_2026-07-11.json"
)
LOST_PERSON_SOURCE = SARENV_ROOT / "sarenv" / "core" / "lost_person.py"
METRICS_SOURCE = SARENV_ROOT / "sarenv" / "analytics" / "metrics.py"
GENERATION_SOURCE = SARENV_ROOT / "sarenv" / "core" / "generation.py"
WEIGHTS_SOURCE = SARENV_ROOT / "sarenv" / "utils" / "lost_person_behavior.py"

FEATURE_RE = re.compile(
    rb'"properties"\s*:\s*\{\s*"feature_type"\s*:\s*"([^"\\]+)"\s*,'
    rb'\s*"area"\s*:\s*([-+0-9.eE]+)\s*,'
    rb'\s*"area_probability"\s*:\s*([-+0-9.eE]+)\s*\}'
)
METADATA_PATTERNS = {
    "environment_type": re.compile(rb'"environment_type"\s*:\s*"([^"]+)"'),
    "climate": re.compile(rb'"climate"\s*:\s*"([^"]+)"'),
    "center_point": re.compile(rb'"center_point"\s*:\s*(\[[^\]]+\])'),
    "meter_per_bin": re.compile(rb'"meter_per_bin"\s*:\s*([-+0-9.eE]+)'),
    "radius_km": re.compile(rb'"radius_km"\s*:\s*([-+0-9.eE]+)'),
    "bounds": re.compile(rb'"bounds"\s*:\s*(\[[^\]]+\])'),
}

AXIS_SOURCE_SUPPORT: dict[str, dict[str, Any]] = {
    "F1": {
        "support_class": "unsupported",
        "source_observables": [],
        "boundary": "SAREnv heatmaps are two-dimensional and contain no altitude strata.",
    },
    "F2": {
        "support_class": "unsupported",
        "source_observables": [],
        "boundary": "SAREnv does not expose T32 opening, facade or line-of-sight geometry.",
    },
    "F3": {
        "support_class": "direct",
        "source_observables": [
            "normalized_2d_probability_mass",
            "center_normalized_radial_tail",
            "coarse_probability_clusters",
        ],
        "boundary": "Direct support is limited to two-dimensional density, radial-tail and clustering statistics.",
    },
    "F4": {
        "support_class": "transferred",
        "source_observables": ["distance_discounted_first_visible_probability_mass"],
        "boundary": "A path-distance metric transfers, but SAREnv does not validate runtime retasking or route commitment.",
    },
    "F5": {
        "support_class": "unsupported",
        "source_observables": [],
        "boundary": "SAREnv has no target-confirmation intervention or post-confirm remaining-debt process.",
    },
    "F6": {
        "support_class": "transferred",
        "source_observables": ["unique_first_visible_probability_mass"],
        "boundary": "Unique coverage accounting transfers; multi-agent duplicate-coverage realism does not.",
    },
    "F7": {
        "support_class": "unsupported",
        "source_observables": [],
        "boundary": "SAREnv does not identify delayed-reveal bottlenecks in T32 geometry.",
    },
    "F8": {
        "support_class": "unsupported",
        "source_observables": [],
        "boundary": "SAREnv does not model multi-agent discovery/confirmation handoff.",
    },
    "F9": {
        "support_class": "transferred",
        "source_observables": ["coarse_probability_clusters"],
        "boundary": "Cluster statistics transfer, but ambiguity candidates and hard negatives require a separate T32 oracle.",
    },
}

SOURCE_SPLIT_VERSION = "sarenv_center_disjoint_env_climate_stratified_80_20_v1"
FIRST_VISIBLE_METRIC_VERSION = "t32_synchronous_first_visible_quality_v1"


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source(path: Path) -> dict[str, Any]:
    return {"path": _rel(path), "sha256": _sha256(path), "size_bytes": path.stat().st_size}


def _git_commit(repo: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = result.stdout.strip()
    return value or None


def _load_feature_base_weights(path: Path) -> dict[str, float]:
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in module.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "FEATURE_PROBABILITIES"
            for target in node.targets
        ):
            payload = ast.literal_eval(node.value)
            return {str(key): float(value) for key, value in payload.items()}
    raise ValueError(f"FEATURE_PROBABILITIES missing from {path}")


def _scan_geojson(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Stream feature properties and metadata without materializing coordinates."""

    digest = hashlib.sha256()
    carry = b""
    tail = b""
    feature_count = 0
    area_sum = 0.0
    probability_sum = 0.0
    type_probability: dict[str, float] = defaultdict(float)
    type_count: dict[str, int] = defaultdict(int)
    overlap = 2048
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
            combined = carry + block
            carry_length = len(carry)
            for match in FEATURE_RE.finditer(combined):
                if match.end() <= carry_length:
                    continue
                feature_type = match.group(1).decode("utf-8")
                area = float(match.group(2))
                probability = float(match.group(3))
                feature_count += 1
                area_sum += area
                probability_sum += probability
                type_probability[feature_type] += probability
                type_count[feature_type] += 1
            carry = combined[-overlap:]
            tail = (tail + block)[-16384:]

    metadata: dict[str, Any] = {}
    for key, pattern in METADATA_PATTERNS.items():
        matches = list(pattern.finditer(tail))
        if not matches:
            raise ValueError(f"Missing {key} metadata in {path}")
        raw = matches[-1].group(1)
        if key in {"center_point", "bounds"}:
            metadata[key] = json.loads(raw.decode("utf-8"))
        elif key in {"meter_per_bin", "radius_km"}:
            metadata[key] = float(raw)
        else:
            metadata[key] = raw.decode("utf-8")

    return (
        {
            "feature_count": feature_count,
            "feature_area_sum": area_sum,
            "feature_probability_sum": probability_sum,
            "feature_type_counts": dict(sorted(type_count.items())),
            "feature_type_probability_mass": dict(sorted(type_probability.items())),
        },
        {
            "path": _rel(path),
            "sha256": digest.hexdigest(),
            "size_bytes": path.stat().st_size,
            **metadata,
        },
    )


def _weighted_quantile_from_histogram(hist: np.ndarray, quantile: float) -> float:
    total = float(hist.sum())
    if total <= 0:
        return 0.0
    index = int(np.searchsorted(np.cumsum(hist), quantile * total, side="left"))
    return min(1.0, max(0.0, (index + 0.5) / len(hist)))


def _coarse_tiles(probabilities: np.ndarray, bins: int = 16) -> np.ndarray:
    height, width = probabilities.shape
    output = np.zeros((bins, bins), dtype=np.float64)
    y_edges = np.linspace(0, height, bins + 1, dtype=int)
    x_edges = np.linspace(0, width, bins + 1, dtype=int)
    for row in range(bins):
        for col in range(bins):
            output[row, col] = float(
                probabilities[y_edges[row] : y_edges[row + 1], x_edges[col] : x_edges[col + 1]].sum()
            )
    return output


def _connected_components(mask: np.ndarray) -> list[int]:
    visited = np.zeros(mask.shape, dtype=bool)
    sizes: list[int] = []
    height, width = mask.shape
    for row in range(height):
        for col in range(width):
            if not mask[row, col] or visited[row, col]:
                continue
            queue: deque[tuple[int, int]] = deque([(row, col)])
            visited[row, col] = True
            size = 0
            while queue:
                current_row, current_col = queue.popleft()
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
                        queue.append((next_row, next_col))
            sizes.append(size)
    return sizes


def _heatmap_stats(path: Path, meter_per_bin: float, radius_km: float) -> dict[str, Any]:
    heatmap = np.load(path, mmap_mode="r", allow_pickle=False)
    if heatmap.ndim != 2:
        raise ValueError(f"Expected 2D heatmap: {path}")
    values = np.asarray(heatmap, dtype=np.float64)
    values = np.where(np.isfinite(values) & (values > 0), values, 0.0)
    total = float(values.sum())
    probabilities = values / total if total > 0 else values
    positive = probabilities[probabilities > 0]
    hhi = float(np.square(positive).sum()) if positive.size else 0.0
    entropy = float(-(positive * np.log(positive)).sum()) if positive.size else 0.0
    normalized_entropy = entropy / math.log(positive.size) if positive.size > 1 else 0.0

    height, width = probabilities.shape
    y, x = np.ogrid[:height, :width]
    center_y = (height - 1) / 2.0
    center_x = (width - 1) / 2.0
    radius_m = max(float(radius_km) * 1000.0, 1.0)
    radial_fraction = np.sqrt((y - center_y) ** 2 + (x - center_x) ** 2) * meter_per_bin / radius_m
    clipped_fraction = np.clip(radial_fraction, 0.0, 1.0)
    radial_hist, _ = np.histogram(clipped_fraction, bins=200, range=(0.0, 1.0), weights=probabilities)

    tiles = _coarse_tiles(probabilities)
    nonzero_tiles = tiles[tiles > 0]
    threshold = float(np.quantile(nonzero_tiles, 0.75)) if nonzero_tiles.size else math.inf
    high_mask = tiles >= threshold
    component_sizes = _connected_components(high_mask)
    high_mass = float(tiles[high_mask].sum()) if component_sizes else 0.0

    return {
        "path": _rel(path),
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
        "shape": [int(height), int(width)],
        "probability_sum": total,
        "positive_cell_count": int(positive.size),
        "cell_probability_hhi": hhi,
        "effective_probability_cell_count": 0.0 if hhi <= 0 else 1.0 / hhi,
        "normalized_entropy": normalized_entropy,
        "weighted_radial_fraction_mean": float((probabilities * clipped_fraction).sum()),
        "weighted_radial_fraction_p50": _weighted_quantile_from_histogram(radial_hist, 0.50),
        "weighted_radial_fraction_p90": _weighted_quantile_from_histogram(radial_hist, 0.90),
        "coarse_cluster_definition": "4-connected 16x16 tiles at or above the positive-tile p75 mass",
        "coarse_high_mass_cluster_count": len(component_sizes),
        "coarse_high_mass_tile_fraction": float(high_mask.mean()),
        "coarse_high_mass_probability": high_mass,
        "largest_cluster_tile_fraction": (
            0.0 if not component_sizes else max(component_sizes) / float(tiles.size)
        ),
    }


def _summary(values: Iterable[float]) -> dict[str, float]:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return {"min": 0.0, "median": 0.0, "mean": 0.0, "max": 0.0}
    return {
        "min": min(finite),
        "median": statistics.median(finite),
        "mean": statistics.fmean(finite),
        "max": max(finite),
    }


def _spatial_summary(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, float]]:
    materialized = list(rows)
    return {
        "cell_probability_hhi": _summary(
            row["heatmap"]["cell_probability_hhi"] for row in materialized
        ),
        "normalized_entropy": _summary(
            row["heatmap"]["normalized_entropy"] for row in materialized
        ),
        "effective_probability_cell_count": _summary(
            row["heatmap"]["effective_probability_cell_count"] for row in materialized
        ),
        "weighted_radial_fraction_mean": _summary(
            row["heatmap"]["weighted_radial_fraction_mean"] for row in materialized
        ),
        "weighted_radial_fraction_p50": _summary(
            row["heatmap"]["weighted_radial_fraction_p50"] for row in materialized
        ),
        "weighted_radial_fraction_p90": _summary(
            row["heatmap"]["weighted_radial_fraction_p90"] for row in materialized
        ),
        "coarse_high_mass_cluster_count": _summary(
            row["heatmap"]["coarse_high_mass_cluster_count"] for row in materialized
        ),
        "coarse_high_mass_probability": _summary(
            row["heatmap"]["coarse_high_mass_probability"] for row in materialized
        ),
    }


def _source_center_stratified_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Freeze an 80/20 split by source center within environment/climate strata."""

    strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
    center_owners: dict[str, str] = {}
    for row in rows:
        metadata = row["metadata"]
        center = [float(value) for value in metadata["center_point"][:2]]
        center_key = f"{center[0]:.7f},{center[1]:.7f}"
        if center_key in center_owners:
            raise ValueError(
                f"Source center is not unique: {center_key} belongs to "
                f"{center_owners[center_key]} and {row['dataset_id']}"
            )
        center_owners[center_key] = str(row["dataset_id"])
        stratum = f"{metadata['environment_type']}::{metadata['climate']}"
        row["source_center_key"] = center_key
        row["source_stratum"] = stratum
        strata[stratum].append(row)

    split_rows: list[dict[str, Any]] = []
    fit_ids: list[str] = []
    holdout_ids: list[str] = []
    for stratum, members in sorted(strata.items()):
        ranked = sorted(
            members,
            key=lambda row: hashlib.sha256(
                f"{SOURCE_SPLIT_VERSION}|{row['source_center_key']}".encode("ascii")
            ).hexdigest(),
        )
        holdout_count = max(1, int(round(0.20 * len(ranked))))
        holdout = {str(row["dataset_id"]) for row in ranked[:holdout_count]}
        for row in members:
            dataset_id = str(row["dataset_id"])
            partition = "source_holdout" if dataset_id in holdout else "source_fit"
            row["source_partition"] = partition
            (holdout_ids if partition == "source_holdout" else fit_ids).append(dataset_id)
        split_rows.append(
            {
                "stratum": stratum,
                "dataset_count": len(members),
                "fit_count": len(members) - holdout_count,
                "holdout_count": holdout_count,
                "fit_dataset_ids": sorted(
                    (str(row["dataset_id"]) for row in members if str(row["dataset_id"]) not in holdout),
                    key=int,
                ),
                "holdout_dataset_ids": sorted(holdout, key=int),
            }
        )

    fit_ids.sort(key=int)
    holdout_ids.sort(key=int)
    return {
        "version": SOURCE_SPLIT_VERSION,
        "unit": "unique SAREnv source center",
        "strata": ["environment_type", "climate"],
        "allocation": "within each stratum, center-key SHA-256 rank; first 20 percent holdout",
        "fit_role": "fit neutral mapping bands and no method-facing parameter",
        "holdout_role": "one-shot source-distribution calibration check",
        "center_disjoint": not bool(set(fit_ids) & set(holdout_ids)),
        "fit_dataset_ids": fit_ids,
        "holdout_dataset_ids": holdout_ids,
        "fit_count": len(fit_ids),
        "holdout_count": len(holdout_ids),
        "stratum_rows": split_rows,
    }


def synchronous_first_visible_quality(
    cell_probability_mass: dict[str, float],
    visibility_events: Iterable[dict[str, Any]],
    *,
    gamma_per_meter: float,
) -> dict[str, Any]:
    """Credit each cell once at its first synchronized multi-agent visibility step."""

    gamma = float(gamma_per_meter)
    if not 0.0 < gamma <= 1.0:
        raise ValueError("gamma_per_meter must be in (0, 1]")
    masses = {str(key): float(value) for key, value in cell_probability_mass.items()}
    if not masses or any(not math.isfinite(value) or value < 0.0 for value in masses.values()):
        raise ValueError("cell_probability_mass must contain finite non-negative values")

    first: dict[str, tuple[int, float]] = {}
    for event in visibility_events:
        step = int(event["synchronized_step"])
        distance = float(event["agent_cumulative_path_distance_m"])
        if step < 0 or not math.isfinite(distance) or distance < 0.0:
            raise ValueError("visibility events require non-negative synchronized step and distance")
        for cell_id_any in set(event.get("visible_cell_ids") or []):
            cell_id = str(cell_id_any)
            if cell_id not in masses:
                raise ValueError(f"Unknown visible cell id: {cell_id}")
            candidate = (step, distance)
            previous = first.get(cell_id)
            if previous is None or candidate < previous:
                first[cell_id] = candidate

    credited_mass = sum(masses[cell_id] for cell_id in first)
    discounted_mass = sum(
        masses[cell_id] * (gamma ** distance)
        for cell_id, (_step, distance) in first.items()
    )
    total_mass = sum(masses.values())
    return {
        "metric_version": FIRST_VISIBLE_METRIC_VERSION,
        "credited_cell_count": len(first),
        "unique_first_visible_probability_mass": credited_mass,
        "distance_discounted_first_visible_probability_mass": discounted_mass,
        "normalized_unique_first_visible_quality": 0.0 if total_mass <= 0 else credited_mass / total_mass,
        "normalized_discounted_first_visible_quality": 0.0 if total_mass <= 0 else discounted_mass / total_mass,
        "first_visibility": {
            cell_id: {"synchronized_step": step, "minimum_agent_path_distance_m": distance}
            for cell_id, (step, distance) in sorted(first.items())
        },
    }


def _first_visible_metric_unit_smoke() -> dict[str, Any]:
    masses = {"a": 0.20, "b": 0.35, "c": 0.45}
    events = [
        {
            "synchronized_step": 0,
            "agent_id": "uav_1",
            "agent_cumulative_path_distance_m": 10.0,
            "visible_cell_ids": ["a", "b"],
        },
        {
            "synchronized_step": 0,
            "agent_id": "uav_0",
            "agent_cumulative_path_distance_m": 8.0,
            "visible_cell_ids": ["b"],
        },
        {
            "synchronized_step": 1,
            "agent_id": "uav_0",
            "agent_cumulative_path_distance_m": 12.0,
            "visible_cell_ids": ["c"],
        },
    ]
    base = synchronous_first_visible_quality(masses, events, gamma_per_meter=0.999)
    reversed_result = synchronous_first_visible_quality(
        masses, reversed(events), gamma_per_meter=0.999
    )
    repeated_result = synchronous_first_visible_quality(
        masses,
        [*events, {**events[2], "synchronized_step": 2, "agent_cumulative_path_distance_m": 20.0}],
        gamma_per_meter=0.999,
    )
    overlap_once = math.isclose(
        float(base["unique_first_visible_probability_mass"]),
        sum(masses.values()),
        rel_tol=0.0,
        abs_tol=1e-12,
    ) and int(base["credited_cell_count"]) == len(masses)
    order_invariant = base == reversed_result
    repeated_path_no_gain = base == repeated_result
    checks = {
        "input_order_invariant": order_invariant,
        "same_step_multi_agent_overlap_counted_once": overlap_once,
        "repeated_path_does_not_increase_quality": repeated_path_no_gain,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "reference_result": base,
    }


def _mapping_specification() -> dict[str, Any]:
    return {
        "version": "t32_sarenv_public_geometry_mapping_spec_v2",
        "status": "specification_only_t32_neutral_manifests_not_generated",
        "domain_transfer_rule": (
            "Use rank/quantile constraints, not a one-to-one semantic claim between rural SAREnv feature labels and urban T32 cells."
        ),
        "public_input_allowlist": [
            "fixed mission start and public spawn geometry",
            "public traversability and route-graph costs",
            "public floor/height stratum",
            "public obstacle, opening and line-of-sight geometry",
            "public candidate-cell identifier before target assignment",
        ],
        "forbidden_inputs": [
            "policy checkpoint identity",
            "method returns, candidate ranks or proposed-method outcomes",
            "evaluator hidden-target coordinates during policy execution",
            "validation64 or blind128 outcomes",
        ],
        "feature_weight_mapping": {
            "source": "equal-dataset mean of normalized SAREnv feature_type area_probability mass",
            "target": "predeclared T32 public morphology strata",
            "rule": "quantile-match stratum mass after a versioned public-only stratum adapter; do not rename SAREnv labels as T32 urban truth",
            "state": "t32_public_morphology_stratum_adapter_pending",
        },
        "cluster_and_dispersion_mapping": {
            "source": [
                "cell_probability_hhi",
                "normalized_entropy",
                "coarse_high_mass_cluster_count",
                "weighted_radial_fraction_p50",
                "weighted_radial_fraction_p90",
            ],
            "target": "same statistics over neutral T32 public candidate-cell probability mass",
            "rule": "match preregistered quantile bands without consulting policy outcomes",
            "state": "t32_neutral_manifest_generation_pending",
        },
        "scale_invariant_statistic_contract": {
            "version": "t32_sarenv_scale_invariant_statistics_v1",
            "normalization": [
                "normalize every heatmap to unit probability mass",
                "express radius as distance divided by the declared source radius",
                "aggregate probability on a fixed 16x16 normalized-domain grid before cluster statistics",
                "compare probability quantiles or normalized divergences, never raw pixel counts",
            ],
            "preregistered_source_statistics": [
                "normalized_entropy",
                "weighted_radial_fraction_mean",
                "weighted_radial_fraction_p50",
                "weighted_radial_fraction_p90",
                "coarse_high_mass_cluster_count",
                "coarse_high_mass_probability",
            ],
            "forbidden_cross_domain_statistics": [
                "raw positive-cell count",
                "raw effective cell count without a resolution correction",
                "raw source radius in kilometers as a T32 distance target",
                "raw feature area as a T32 probability weight",
            ],
        },
        "axis_source_support": AXIS_SOURCE_SUPPORT,
        "distance_and_path_cost_mapping": {
            "source": "SAREnv center-normalized radial probability quantiles",
            "primary_t32_metric": "public shortest-path cost from the fixed mission start, normalized by reachable p95 cost",
            "sensitivity_metrics": [
                "public Euclidean distance",
                "public route-graph hard-block shortest-path cost",
                "public route-graph soft-cost shortest-path cost",
            ],
            "state": "distance_metric_preregistration_and_robustness_thresholds_pending",
        },
        "time_discount_metric": {
            "source_formula": "sum newly visible probability mass * discount_factor ** cumulative_path_distance",
            "source_default_discount_factor": 0.999,
            "source_default_distance_half_life_m": math.log(0.5) / math.log(0.999),
            "t32_metric_spec": (
                "synchronous multi-agent first-visible neutral mass; each cell is credited once at its earliest "
                "synchronized step and discounted by the minimum observing-agent cumulative public path distance"
            ),
            "metric_version": FIRST_VISIBLE_METRIC_VERSION,
            "invariants": [
                "input event order does not change the score",
                "same-step multi-agent overlap is credited once",
                "repeating an already observed path cannot increase the score",
            ],
            "state": "gamma_sensitivity_and_method_ranking_robustness_preregistration_pending",
        },
        "leakage_contract": {
            "manifest_creation": "offline evaluator process may assign targets after public-only probability construction",
            "policy_execution": "all methods receive the same public manifest and never receive hidden target coordinates",
            "feedback": "neutral parameters freeze before method evaluation and cannot be updated from method outcomes",
            "same_contract": "all compared methods use identical versioned neutral manifests, seeds and budgets",
        },
        "claim_boundary": (
            "This mapping specification establishes source-adapter readiness only. It is not empirical T32 realism calibration."
        ),
    }


def build_report(dataset_root: Path, dataset_limit: int | None = None) -> dict[str, Any]:
    dataset_dirs = sorted(
        (path for path in dataset_root.iterdir() if path.is_dir() and path.name.isdigit()),
        key=lambda path: int(path.name),
    )
    inventory_count = len(dataset_dirs)
    if dataset_limit is not None:
        if dataset_limit <= 0:
            raise ValueError("dataset_limit must be positive")
        dataset_dirs = dataset_dirs[:dataset_limit]

    base_weights = _load_feature_base_weights(WEIGHTS_SOURCE)
    rows: list[dict[str, Any]] = []
    type_masses: dict[str, list[float]] = defaultdict(list)
    for directory in dataset_dirs:
        geojson_path = directory / "features.geojson"
        heatmap_path = directory / "heatmap.npy"
        if not geojson_path.is_file() or not heatmap_path.is_file():
            raise FileNotFoundError(f"Incomplete SAREnv dataset directory: {directory}")
        feature_stats, geojson = _scan_geojson(geojson_path)
        heatmap = _heatmap_stats(
            heatmap_path,
            meter_per_bin=float(geojson["meter_per_bin"]),
            radius_km=float(geojson["radius_km"]),
        )
        probability_sum = float(feature_stats["feature_probability_sum"])
        normalized_masses = {
            key: (float(value) / probability_sum if probability_sum > 0 else 0.0)
            for key, value in feature_stats["feature_type_probability_mass"].items()
        }
        for feature_type in base_weights:
            type_masses[feature_type].append(float(normalized_masses.get(feature_type, 0.0)))
        rows.append(
            {
                "dataset_id": directory.name,
                "metadata": {
                    key: geojson[key]
                    for key in ("environment_type", "climate", "center_point", "meter_per_bin", "radius_km", "bounds")
                },
                "features": feature_stats,
                "normalized_feature_type_probability_mass": dict(sorted(normalized_masses.items())),
                "heatmap": heatmap,
                "provenance": {
                    "geojson": {key: geojson[key] for key in ("path", "sha256", "size_bytes")},
                    "heatmap": {key: heatmap[key] for key in ("path", "sha256", "size_bytes")},
                },
            }
        )

    source_split = _source_center_stratified_split(rows)
    fit_rows = [row for row in rows if row["source_partition"] == "source_fit"]
    holdout_rows = [row for row in rows if row["source_partition"] == "source_holdout"]
    metric_unit_smoke = _first_visible_metric_unit_smoke()

    source_weight_summary = {
        feature_type: {
            "source_base_weight": float(base_weights[feature_type]),
            "equal_dataset_probability_mass": _summary(type_masses[feature_type]),
            "dataset_presence_fraction": (
                sum(value > 0 for value in type_masses[feature_type]) / len(type_masses[feature_type])
                if type_masses[feature_type]
                else 0.0
            ),
        }
        for feature_type in sorted(base_weights)
    }
    aggregate_signature = hashlib.sha256(
        json.dumps(
            [
                {
                    "dataset_id": row["dataset_id"],
                    "geojson_sha256": row["provenance"]["geojson"]["sha256"],
                    "heatmap_sha256": row["provenance"]["heatmap"]["sha256"],
                }
                for row in rows
            ],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    integrity_failures: list[dict[str, Any]] = []
    for row in rows:
        feature_probability_sum = float(row["features"]["feature_probability_sum"])
        heatmap_probability_sum = float(row["heatmap"]["probability_sum"])
        reasons: list[str] = []
        if int(row["features"]["feature_count"]) <= 0:
            reasons.append("empty_feature_inventory")
        if not math.isclose(feature_probability_sum, 1.0, rel_tol=0.0, abs_tol=1e-6):
            reasons.append("feature_probability_not_normalized")
        if not math.isclose(heatmap_probability_sum, 1.0, rel_tol=0.0, abs_tol=1e-6):
            reasons.append("heatmap_probability_not_normalized")
        numeric_heatmap_values = [
            row["heatmap"]["cell_probability_hhi"],
            row["heatmap"]["normalized_entropy"],
            row["heatmap"]["weighted_radial_fraction_mean"],
            row["heatmap"]["weighted_radial_fraction_p50"],
            row["heatmap"]["weighted_radial_fraction_p90"],
        ]
        if not all(math.isfinite(float(value)) for value in numeric_heatmap_values):
            reasons.append("nonfinite_spatial_statistic")
        if reasons:
            integrity_failures.append({"dataset_id": row["dataset_id"], "reasons": reasons})

    complete_inventory = len(rows) == inventory_count and dataset_limit is None
    source_adapter_ready = complete_inventory and not integrity_failures
    return {
        "schema": "md_qd_swarm_t32_sarenv_neutral_source_control_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "claim_status": "source_adapter_ready_t32_realism_not_empirically_calibrated",
        "source_adapter_readiness": {
            "ready": source_adapter_ready,
            "reason": (
                "all local SAREnv datasets audited and public-only T32 mapping specification frozen"
                if source_adapter_ready
                else "partial or invalid dataset audit; not a readiness artifact"
            ),
            "does_not_unlock": [
                "T32 neutral realism claim",
                "policy training",
                "validation64",
                "blind128",
            ],
        },
        "provenance": {
            "sarenv_root": _rel(SARENV_ROOT),
            "sarenv_git_commit": _git_commit(SARENV_ROOT),
            "source_files": {
                "lost_person": _source(LOST_PERSON_SOURCE),
                "metrics": _source(METRICS_SOURCE),
                "generation": _source(GENERATION_SOURCE),
                "feature_weights": _source(WEIGHTS_SOURCE),
            },
            "dataset_content_signature_sha256": aggregate_signature,
        },
        "dataset_inventory": {
            "root": _rel(dataset_root),
            "discovered_dataset_count": inventory_count,
            "audited_dataset_count": len(rows),
            "complete": complete_inventory,
            "dataset_limit": dataset_limit,
        },
        "dataset_integrity": {
            "passed": not integrity_failures,
            "normalization_absolute_tolerance": 1e-6,
            "failure_count": len(integrity_failures),
            "failures": integrity_failures,
        },
        "source_mechanism": {
            "victim_sampling": (
                "feature type by summed area_probability, then feature by area_probability, then point within a 15 m feature buffer"
            ),
            "probability_construction": (
                "feature base weight * geometry area * log-normal center-distance density, normalized per dataset"
            ),
            "coverage_metric": "unique visible probability mass plus time-discounted visible probability mass",
            "distance_discount": "discount_factor ** cumulative path distance; source default 0.999",
        },
        "source_support_boundary": {
            "directly_supported_phenomena": [
                "two-dimensional probability density",
                "center-normalized radial tail",
                "coarse probability clustering",
            ],
            "not_directly_supported": [
                "altitude or three-dimensional visibility",
                "opening-aware line of sight",
                "runtime retasking or post-confirm debt",
                "multi-agent handoff or duplicate-coverage dynamics",
                "ambiguity hard-negative causality",
            ],
            "axis_support": AXIS_SOURCE_SUPPORT,
        },
        "source_center_stratified_fit_holdout": source_split,
        "feature_weight_summary": source_weight_summary,
        "spatial_source_summary": {
            "all": _spatial_summary(rows),
            "source_fit": _spatial_summary(fit_rows),
            "source_holdout": _spatial_summary(holdout_rows),
        },
        "synchronous_multi_agent_first_visible_quality_contract": {
            "version": FIRST_VISIBLE_METRIC_VERSION,
            "credit_unit": "neutral public candidate-cell probability mass",
            "first_visibility_rule": "earliest synchronized step, then minimum observing-agent cumulative path distance",
            "overlap_rule": "a cell contributes at most once across all agents",
            "repeat_rule": "later visibility of an already credited cell contributes zero",
            "hidden_target_rule": "the metric consumes frozen neutral public probability mass, never evaluator target coordinates",
            "unit_smoke": metric_unit_smoke,
        },
        "t32_public_geometry_mapping_specification": _mapping_specification(),
        "promotion_evidence": {
            "versioned_t32_neutral_manifests": False,
            "distance_robustness_preregistered_and_run": False,
            "ranking_robustness_preregistered_and_run": False,
            "distribution_distance_report": False,
            "sensitivity_analysis": False,
            "same_contract_baseline_comparison": False,
        },
        "datasets": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--dataset-limit",
        type=int,
        default=None,
        help="Deterministic prefix smoke only. Omit for the complete readiness artifact.",
    )
    parser.add_argument(
        "--metric-contract-smoke-only",
        action="store_true",
        help="Run the pure-Python first-visible metric invariants without reading datasets or writing artifacts.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.metric_contract_smoke_only:
        smoke = _first_visible_metric_unit_smoke()
        print(json.dumps(smoke, indent=2, sort_keys=True))
        return 0 if smoke["passed"] else 1
    if args.dataset_limit is not None and args.output.resolve() == DEFAULT_OUTPUT.resolve():
        raise ValueError(
            "A partial --dataset-limit smoke cannot overwrite the canonical source-control artifact; "
            "provide an explicit non-canonical --output path"
        )
    report = build_report(args.dataset_root.resolve(), dataset_limit=args.dataset_limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": _rel(args.output),
                "source_adapter_ready": report["source_adapter_readiness"]["ready"],
                "audited_dataset_count": report["dataset_inventory"]["audited_dataset_count"],
                "validated_realism_claim_ready": False,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
