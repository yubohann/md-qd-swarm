"""Run a small official SAREnv dataset/path-evaluator smoke.

This script imports the local official SAREnv checkout, loads real Git LFS
dataset files, generates plausible lost-person locations, evaluates several
official coverage-path generators, and writes paper-audit metrics in our JSON
format. It is intentionally small enough to run as a CI/sanity layer.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sarenv-root", default="external/public_benchmarks/SAREnv_git")
    parser.add_argument("--dataset-ids", nargs="+", default=["1"])
    parser.add_argument("--sizes", nargs="+", default=["small"])
    parser.add_argument("--output", default="results/public_benchmarks/sarenv_official_smoke.json")
    parser.add_argument("--victims", type=int, default=5)
    parser.add_argument("--num-drones", type=int, default=3)
    parser.add_argument("--fov-deg", type=float, default=70.0)
    parser.add_argument("--altitude", type=float, default=50.0)
    parser.add_argument("--overlap", type=float, default=0.25)
    parser.add_argument("--path-spacing-m", type=float, default=25.0)
    parser.add_argument("--transition-distance-m", type=float, default=40.0)
    parser.add_argument("--border-gap-m", type=float, default=25.0)
    parser.add_argument("--budget-m", type=float, default=1800.0)
    parser.add_argument("--discount-factor", type=float, default=0.999)
    parser.add_argument("--seed", type=int, default=7)
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            pass
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _summarize_paths(paths: list[Any]) -> dict[str, Any]:
    lengths = [float(getattr(path, "length", 0.0)) for path in paths]
    nonempty = [length for length in lengths if length > 0.0]
    return {
        "path_count": len(paths),
        "nonempty_path_count": len(nonempty),
        "total_length_m": sum(lengths),
        "mean_length_m": sum(lengths) / max(1, len(lengths)),
        "max_length_m": max(lengths) if lengths else 0.0,
    }


def _compact_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    victim_metrics = metrics.get("victim_detection_metrics", {})
    return {
        "total_likelihood_score": float(metrics.get("total_likelihood_score", 0.0)),
        "total_time_discounted_score": float(metrics.get("total_time_discounted_score", 0.0)),
        "victim_percentage_found": float(victim_metrics.get("percentage_found", 0.0)),
        "found_victim_count": len(victim_metrics.get("found_victim_indices", [])),
        "area_covered_km2": float(metrics.get("area_covered", 0.0)),
        "total_path_length_km": float(metrics.get("total_path_length", 0.0)),
    }


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    sarenv_root = (root / args.sarenv_root).resolve()
    output = (root / args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path.insert(0, str(sarenv_root))

    report: dict[str, Any] = {
        "schema": "md_qd_swarm_sarenv_official_smoke_v1",
        "sarenv_root": str(sarenv_root),
        "official_backend": "SAREnv DatasetLoader + analytics.paths + PathEvaluator",
        "ok": False,
        "config": {
            "dataset_ids": list(args.dataset_ids),
            "sizes": list(args.sizes),
            "victims": int(args.victims),
            "num_drones": int(args.num_drones),
            "fov_deg": float(args.fov_deg),
            "altitude": float(args.altitude),
            "overlap": float(args.overlap),
            "path_spacing_m": float(args.path_spacing_m),
            "budget_m": float(args.budget_m),
            "discount_factor": float(args.discount_factor),
            "seed": int(args.seed),
        },
    }

    try:
        import geopandas as gpd
        import numpy as np
        from shapely.geometry import Point

        from sarenv import DatasetLoader, LostPersonLocationGenerator
        from sarenv.analytics.metrics import PathEvaluator
        from sarenv.analytics.paths import (
            generate_concentric_circles_path,
            generate_greedy_path,
            generate_pizza_zigzag_path,
            generate_spiral_path,
        )

        start = time.time()
        rows = []
        for dataset_id in args.dataset_ids:
            dataset_dir = sarenv_root / "sarenv_dataset" / str(dataset_id)
            loader = DatasetLoader(str(dataset_dir))
            for size in args.sizes:
                item = loader.load_environment(size)
                if item is None:
                    raise RuntimeError(f"SAREnv returned no dataset item for {dataset_id}/{size}")

                generator = LostPersonLocationGenerator(item)
                victims = generator.generate_locations(n=int(args.victims), percent_random_samples=0)
                victims_gdf = gpd.GeoDataFrame(geometry=victims, crs=item.features.crs)

                minx, miny, maxx, maxy = item.bounds
                center_point_proj = gpd.GeoDataFrame(
                    geometry=[Point(item.center_point)],
                    crs="EPSG:4326",
                ).to_crs(item.features.crs)
                center_x = float(center_point_proj.geometry.x.iloc[0])
                center_y = float(center_point_proj.geometry.y.iloc[0])
                meters_per_bin_x = (maxx - minx) / max(1, int(item.heatmap.shape[1]))
                meters_per_bin_y = (maxy - miny) / max(1, int(item.heatmap.shape[0]))
                meters_per_bin = int(max(1.0, round((meters_per_bin_x + meters_per_bin_y) / 2.0)))
                evaluator = PathEvaluator(
                    item.heatmap,
                    item.bounds,
                    victims_gdf,
                    fov_deg=float(args.fov_deg),
                    altitude=float(args.altitude),
                    meters_per_bin=meters_per_bin,
                )

                path_generators = {
                    "spiral": generate_spiral_path(
                        center_x=center_x,
                        center_y=center_y,
                        max_radius=float(item.radius_km * 1000.0),
                        fov_deg=float(args.fov_deg),
                        altitude=float(args.altitude),
                        overlap=float(args.overlap),
                        num_drones=int(args.num_drones),
                        path_point_spacing_m=float(args.path_spacing_m),
                        budget=float(args.budget_m),
                    ),
                    "concentric_circles": generate_concentric_circles_path(
                        center_x=center_x,
                        center_y=center_y,
                        max_radius=float(item.radius_km * 1000.0),
                        fov_deg=float(args.fov_deg),
                        altitude=float(args.altitude),
                        overlap=float(args.overlap),
                        num_drones=int(args.num_drones),
                        path_point_spacing_m=float(args.path_spacing_m),
                        transition_distance_m=float(args.transition_distance_m),
                        budget=float(args.budget_m),
                    ),
                    "pizza_zigzag": generate_pizza_zigzag_path(
                        center_x=center_x,
                        center_y=center_y,
                        max_radius=float(item.radius_km * 1000.0),
                        fov_deg=float(args.fov_deg),
                        altitude=float(args.altitude),
                        overlap=float(args.overlap),
                        num_drones=int(args.num_drones),
                        path_point_spacing_m=float(args.path_spacing_m),
                        border_gap_m=float(args.border_gap_m),
                        budget=float(args.budget_m),
                    ),
                    "greedy": generate_greedy_path(
                        center_x=center_x,
                        center_y=center_y,
                        num_drones=int(args.num_drones),
                        probability_map=item.heatmap,
                        bounds=item.bounds,
                        max_radius=float(item.radius_km * 1000.0),
                        fov_deg=float(args.fov_deg),
                        altitude=float(args.altitude),
                        budget=float(args.budget_m),
                    ),
                }

                evaluations = {}
                for name, paths in path_generators.items():
                    metrics = evaluator.calculate_all_metrics(paths, discount_factor=float(args.discount_factor))
                    evaluations[name] = {
                        "paths": _summarize_paths(paths),
                        "metrics": _compact_metrics(metrics),
                    }

                best_by_likelihood = max(
                    evaluations.items(),
                    key=lambda item_pair: item_pair[1]["metrics"]["total_likelihood_score"],
                )
                rows.append(
                    {
                        "dataset_id": str(dataset_id),
                        "size": str(size),
                        "center_point_lon_lat": [float(item.center_point[0]), float(item.center_point[1])],
                        "radius_km": float(item.radius_km),
                        "bounds": [float(v) for v in item.bounds],
                        "heatmap_shape": [int(v) for v in item.heatmap.shape],
                        "heatmap_sum": float(np.sum(item.heatmap)),
                        "heatmap_max": float(np.max(item.heatmap)),
                        "features_count": int(len(item.features)),
                        "victims_requested": int(args.victims),
                        "victims_generated": int(len(victims)),
                        "victim_crs": str(victims_gdf.crs),
                        "environment_climate": str(item.environment_climate),
                        "environment_type": str(item.environment_type),
                        "meters_per_bin_estimate": int(meters_per_bin),
                        "evaluations": evaluations,
                        "best_by_likelihood": {
                            "path_generator": best_by_likelihood[0],
                            "total_likelihood_score": best_by_likelihood[1]["metrics"]["total_likelihood_score"],
                        },
                    }
                )

        report.update(
            {
                "ok": True,
                "elapsed_s": time.time() - start,
                "dataset_item_count": len(rows),
                "items": rows,
            }
        )
    except Exception as exc:
        report.update(
            {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        )

    output.write_text(json.dumps(_jsonable(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(_jsonable(report), indent=2, ensure_ascii=False))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
