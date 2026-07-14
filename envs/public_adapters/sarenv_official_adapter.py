"""In-process official SAREnv evaluator for budgeted outer-loop checks.

The normal `sarenv` adapter is a fast local rollout.  This module is deliberately
slower: every candidate is mapped to official SAREnv path-generator parameters
and evaluated with DatasetLoader, LostPersonLocationGenerator, and PathEvaluator.
Use it for small official-driver search probes, not for unconstrained sweeps.
Official-driver failures are fail-closed; they never fall back to the local
proxy adapter under an official implementation identity.
"""

from __future__ import annotations

import hashlib
import os
import random
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from envs.mission_spec import MissionSpec
from mdqd.official_alignment import sarenv_official_prior_params


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _stable_seed(*parts: Any) -> int:
    digest = hashlib.sha1("|".join(str(part) for part in parts).encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _official_budget(fidelity: str) -> tuple[list[str], list[str], int]:
    token = str(fidelity).lower()
    if "expanded" in token or "full" in token or "f3" in token or "f4" in token:
        return ["1", "2", "3", "10", "20"], ["small", "medium"], 8
    if "medium" in token or "f2" in token:
        return ["1", "2", "3"], ["small"], 8
    return ["1"], ["small"], 5


@lru_cache(maxsize=16)
def _load_environment(dataset_id: str, size: str):
    root = _project_root()
    sarenv_root = root / "external" / "public_benchmarks" / "SAREnv_git"
    sys.path.insert(0, str(sarenv_root))
    from sarenv import DatasetLoader

    loader = DatasetLoader(str(sarenv_root / "sarenv_dataset" / str(dataset_id)))
    item = loader.load_environment(str(size))
    if item is None:
        raise RuntimeError(f"SAREnv returned no dataset item for {dataset_id}/{size}")
    return item


def _compact_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    victim_metrics = metrics.get("victim_detection_metrics", {})
    return {
        "total_likelihood_score": float(metrics.get("total_likelihood_score", 0.0)),
        "total_time_discounted_score": float(metrics.get("total_time_discounted_score", 0.0)),
        "victim_percentage_found": float(victim_metrics.get("percentage_found", 0.0)),
        "found_victim_count": float(len(victim_metrics.get("found_victim_indices", []))),
        "area_covered_km2": float(metrics.get("area_covered", 0.0)),
        "total_path_length_km": float(metrics.get("total_path_length", 0.0)),
    }


def _evaluate_item(
    *,
    item: Any,
    candidate_id: str,
    dataset_id: str,
    size: str,
    values: dict[str, Any],
    victims: int,
    discount_factor: float,
) -> dict[str, Any]:
    import geopandas as gpd
    import numpy as np
    from shapely.geometry import Point

    from sarenv import LostPersonLocationGenerator
    from sarenv.analytics.metrics import PathEvaluator
    from sarenv.analytics.paths import (
        generate_concentric_circles_path,
        generate_greedy_path,
        generate_pizza_zigzag_path,
        generate_spiral_path,
    )

    params = sarenv_official_prior_params(values)
    random.seed(_stable_seed("sarenv_official_outer", candidate_id, dataset_id, size))
    victim_generator = LostPersonLocationGenerator(item)
    victim_points = victim_generator.generate_locations(n=int(victims), percent_random_samples=0)
    victims_gdf = gpd.GeoDataFrame(geometry=victim_points, crs=item.features.crs)

    minx, miny, maxx, maxy = item.bounds
    center_point_proj = gpd.GeoDataFrame(geometry=[Point(item.center_point)], crs="EPSG:4326").to_crs(item.features.crs)
    center_x = float(center_point_proj.geometry.x.iloc[0])
    center_y = float(center_point_proj.geometry.y.iloc[0])
    meters_per_bin_x = (maxx - minx) / max(1, int(item.heatmap.shape[1]))
    meters_per_bin_y = (maxy - miny) / max(1, int(item.heatmap.shape[0]))
    meters_per_bin = int(max(1.0, round((meters_per_bin_x + meters_per_bin_y) / 2.0)))
    evaluator = PathEvaluator(
        item.heatmap,
        item.bounds,
        victims_gdf,
        fov_deg=float(params["fov_deg"]),
        altitude=float(params["altitude"]),
        meters_per_bin=meters_per_bin,
    )

    path_generators = {
        "spiral": generate_spiral_path(
            center_x=center_x,
            center_y=center_y,
            max_radius=float(item.radius_km * 1000.0),
            fov_deg=float(params["fov_deg"]),
            altitude=float(params["altitude"]),
            overlap=float(params["overlap"]),
            num_drones=int(params["num_drones"]),
            path_point_spacing_m=float(params["path_spacing_m"]),
            budget=float(params["budget_m"]),
        ),
        "concentric_circles": generate_concentric_circles_path(
            center_x=center_x,
            center_y=center_y,
            max_radius=float(item.radius_km * 1000.0),
            fov_deg=float(params["fov_deg"]),
            altitude=float(params["altitude"]),
            overlap=float(params["overlap"]),
            num_drones=int(params["num_drones"]),
            path_point_spacing_m=float(params["path_spacing_m"]),
            transition_distance_m=float(params["transition_distance_m"]),
            budget=float(params["budget_m"]),
        ),
        "pizza_zigzag": generate_pizza_zigzag_path(
            center_x=center_x,
            center_y=center_y,
            max_radius=float(item.radius_km * 1000.0),
            fov_deg=float(params["fov_deg"]),
            altitude=float(params["altitude"]),
            overlap=float(params["overlap"]),
            num_drones=int(params["num_drones"]),
            path_point_spacing_m=float(params["path_spacing_m"]),
            border_gap_m=float(params["border_gap_m"]),
            budget=float(params["budget_m"]),
        ),
        "greedy": generate_greedy_path(
            center_x=center_x,
            center_y=center_y,
            num_drones=int(params["num_drones"]),
            probability_map=item.heatmap,
            bounds=item.bounds,
            max_radius=float(item.radius_km * 1000.0),
            fov_deg=float(params["fov_deg"]),
            altitude=float(params["altitude"]),
            budget=float(params["budget_m"]),
        ),
    }
    evaluations: dict[str, dict[str, float]] = {}
    for name, paths in path_generators.items():
        evaluations[name] = _compact_metrics(evaluator.calculate_all_metrics(paths, discount_factor=discount_factor))
    best_name, best_metrics = max(evaluations.items(), key=lambda pair: pair[1]["total_likelihood_score"])
    return {
        "dataset_id": str(dataset_id),
        "size": str(size),
        "best_generator": best_name,
        "metrics": best_metrics,
        "gene_selected_generator": str(params["gene_selected_generator"]),
        "params": params,
        "heatmap_shape": [int(v) for v in item.heatmap.shape],
        "heatmap_sum": float(np.sum(item.heatmap)),
        "features_count": int(len(item.features)),
    }


def _official_to_mdqd_metrics(rows: list[dict[str, Any]], values: dict[str, Any], fidelity: str) -> dict[str, float]:
    params = sarenv_official_prior_params(values)
    likelihoods = [float(row["metrics"]["total_likelihood_score"]) for row in rows]
    victim_rates = [float(row["metrics"]["victim_percentage_found"]) / 100.0 for row in rows]
    areas = [float(row["metrics"]["area_covered_km2"]) for row in rows]
    path_lengths = [float(row["metrics"]["total_path_length_km"]) for row in rows]
    likelihood = _mean(likelihoods)
    victim_rate = _mean(victim_rates)
    area_km2 = _mean(areas)
    path_length_km = _mean(path_lengths)

    likelihood_norm = _clip(likelihood / 0.018)
    area_norm = _clip(area_km2 / 0.42)
    coverage = _clip(0.50 * area_norm + 0.30 * likelihood_norm + 0.20 * victim_rate)
    success = _clip(0.50 * victim_rate + 0.35 * likelihood_norm + 0.15 * area_norm)
    drones_norm = _clip((float(params["num_drones"]) - 2.0) / 6.0)
    spacing_norm = _clip((float(params["path_spacing_m"]) - 10.0) / 50.0)
    overlap = _clip(float(params["overlap"]))
    communication = _clip(0.10 + 0.075 * float(params["num_drones"]) + 0.10 * overlap)
    search_dispersion = _clip(0.38 * area_norm + 0.32 * spacing_norm + 0.30 * drones_norm)
    path_aggressiveness = _clip(0.46 * spacing_norm + 0.28 * _clip(path_length_km / 3.6) + 0.26 * (1.0 - overlap))
    formation_compactness = _clip(0.62 * overlap + 0.23 * (1.0 - spacing_norm) + 0.15 * (1.0 - search_dispersion))
    constraint_violation = _clip(0.03 + 0.05 * overlap + 0.04 * max(0.0, path_length_km - 3.2))
    generalization = _clip(0.45 * likelihood_norm + 0.30 * area_norm + 0.25 * success)
    return {
        "success_rate": success,
        "coverage_rate": coverage,
        "formation_error": 1.0 - formation_compactness,
        "formation_compactness": formation_compactness,
        "search_dispersion": search_dispersion,
        "communication_load": communication,
        "path_aggressiveness": path_aggressiveness,
        "constraint_violation": constraint_violation,
        "generalization_score": generalization,
        "evaluation_cost": float(len(rows)) * (10.0 if "expanded" in str(fidelity).lower() else 4.0),
        "episode_return": likelihood_norm + coverage + success - constraint_violation,
        "completion_time": _clip(path_length_km / 3.6),
        "path_cost": path_length_km,
        "victim_found_rate": victim_rate,
        "first_detection_time": _clip(1.0 - 0.52 * success - 0.20 * likelihood_norm),
        "duplicate_coverage": _clip(0.26 * (1.0 - search_dispersion) + 0.18 * overlap),
        "search_efficiency": _clip(0.45 * likelihood_norm + 0.30 * coverage + 0.25 * victim_rate),
        "fov_utilization": _clip(0.34 * area_norm + 0.32 * coverage + 0.18 * search_dispersion + 0.16 * likelihood_norm),
        "team_dispersion": search_dispersion,
        "adapter_external_backend": 1.0,
        "official_driver_candidate_evaluation": 1.0,
        "official_likelihood": likelihood,
        "official_likelihood_norm": likelihood_norm,
        "official_victim_found_rate": victim_rate,
        "official_area_km2": area_km2,
        "official_path_length_km": path_length_km,
    }


def evaluate(mission: MissionSpec, candidate_id: str, values: dict[str, Any], *, fidelity: str) -> dict[str, float]:
    dataset_ids, sizes, victims = _official_budget(fidelity)
    try:
        os.environ.setdefault("MPLBACKEND", "Agg")
        root = _project_root()
        sarenv_root = root / "external" / "public_benchmarks" / "SAREnv_git"
        if not sarenv_root.exists():
            raise RuntimeError(f"SAREnv checkout not found: {sarenv_root}")
        sys.path.insert(0, str(sarenv_root))

        rows = []
        for dataset_id in dataset_ids:
            for size in sizes:
                item = _load_environment(str(dataset_id), str(size))
                rows.append(
                    _evaluate_item(
                        item=item,
                        candidate_id=candidate_id,
                        dataset_id=str(dataset_id),
                        size=str(size),
                        values=values,
                        victims=victims,
                        discount_factor=0.999,
                    )
                )
        return _official_to_mdqd_metrics(rows, values, fidelity)
    except Exception as exc:
        raise RuntimeError(
            "SAREnv official-driver evaluation failed closed; proxy fallback is forbidden"
        ) from exc
