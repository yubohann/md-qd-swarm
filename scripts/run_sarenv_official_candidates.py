"""Evaluate selected MD-QD candidates with the official SAREnv path evaluator.

This is an official-driver bridge, not a full replacement for the local
outer-loop evaluator. It maps selected candidate genes to official SAREnv
parameters, runs real SAREnv DatasetLoader/path generators/PathEvaluator, and
writes an audit artifact for paper-level sanity checking.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from mdqd.fidelity_calibration import DescriptorCalibratedFidelityModel, load_default_sarenv_calibration
from mdqd.fidelity_scheduler import FidelityScheduler
from mdqd.io import read_jsonl, write_json
from mdqd.official_alignment import official_alignment_score, sarenv_official_prior_params, sarenv_official_prior_score
from scripts.run_sarenv_official_smoke import _compact_metrics, _jsonable, _summarize_paths


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, help="Run directory containing evaluations.jsonl")
    parser.add_argument("--sarenv-root", default="external/public_benchmarks/SAREnv_git")
    parser.add_argument("--dataset-ids", nargs="+", default=["1", "2", "3"])
    parser.add_argument("--sizes", nargs="+", default=["small"])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--selection",
        choices=[
            "quality",
            "official_prior",
            "hybrid",
            "evidence",
            "robust_evidence",
            "calibrated_evidence",
            "relevance_calibrated_evidence",
        ],
        default="quality",
    )
    parser.add_argument(
        "--calibration-pattern",
        nargs="*",
        default=None,
        help="Optional glob patterns for descriptor-calibrated evidence training data.",
    )
    parser.add_argument(
        "--calibration-leave-one-seed-out",
        action="store_true",
        help="Exclude the current --seed from calibration bridge data to avoid seed leakage.",
    )
    parser.add_argument("--victims", type=int, default=8)
    parser.add_argument("--discount-factor", type=float, default=0.999)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", default="results/public_benchmarks/sarenv_official_candidates_latest")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _stable_seed(*parts: Any) -> int:
    digest = hashlib.sha1("|".join(str(part) for part in parts).encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _selection_score(
    record: dict[str, Any],
    selection: str,
    *,
    calibration_model: DescriptorCalibratedFidelityModel | None = None,
) -> float:
    if selection in {"calibrated_evidence", "relevance_calibrated_evidence"}:
        if calibration_model is None:
            return 0.0
        return calibration_model.score_record(record).score
    if selection in {"evidence", "robust_evidence"}:
        metrics = record.get("metrics") or {}
        scheduler = FidelityScheduler()
        kwargs = {
            "quality": float(record.get("quality", 0.0)),
            "archive_updated": bool(record.get("archive_updated", False)),
            "descriptor_novelty": 0.5,
            "cost": float(metrics.get("evaluation_cost", 1.0)),
            "official_prior": sarenv_official_prior_score(dict(record.get("values") or {})),
        }
        if selection == "robust_evidence":
            return scheduler.robust_promotion_score(**kwargs)
        return scheduler.promotion_score(**kwargs)
    mode = "sarenv_official_prior" if selection == "official_prior" else selection
    return official_alignment_score(record, mode)


def _select_records(
    records: list[dict[str, Any]],
    top_k: int,
    selection: str,
    *,
    calibration_model: DescriptorCalibratedFidelityModel | None = None,
) -> list[dict[str, Any]]:
    seen: set[str] = set()
    selected = []
    for record in sorted(
        records,
        key=lambda item: _selection_score(item, selection, calibration_model=calibration_model),
        reverse=True,
    ):
        cid = str(record.get("candidate_id", ""))
        if cid and cid not in seen:
            selected.append(record)
            seen.add(cid)
        if len(selected) >= top_k:
            break
    return selected


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# SAREnv Official Candidate Bridge",
        "",
        f"Source run: `{report.get('source_run')}`",
        f"Official backend: `{report.get('official_backend')}`",
        f"OK: `{report.get('ok')}`",
        "",
        "| Candidate | Source quality | Generator | Official likelihood | Victim found | Area km2 | Budget m | Drones | FOV | Altitude |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report.get("candidate_summaries", []):
        p = item.get("official_params", {})
        lines.append(
            "| "
            f"`{item.get('candidate_id')}` | "
            f"{float(item.get('source_quality', 0.0)):.4f} | "
            f"{item.get('best_generator')} | "
            f"{float(item.get('mean_best_likelihood', 0.0)):.6f} | "
            f"{float(item.get('mean_best_victim_found', 0.0)):.4f} | "
            f"{float(item.get('mean_best_area_km2', 0.0)):.4f} | "
            f"{float(p.get('budget_m', 0.0)):.1f} | "
            f"{int(p.get('num_drones', 0))} | "
            f"{float(p.get('fov_deg', 0.0)):.1f} | "
            f"{float(p.get('altitude', 0.0)):.1f} |"
        )
    lines.extend(
        [
            "",
            "Notes:",
            "",
            "- This is selected-candidate official SAREnv evaluation, not full outer-loop official evaluation.",
            "- Candidate genes affect official parameters such as drone count, field of view, altitude, overlap, spacing, and budget.",
            "- All four official path generators are evaluated; `Generator` reports the mean-best generator across selected official items.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    source_run = Path(args.source_run)
    if not source_run.is_absolute():
        source_run = root / source_run
    sarenv_root = (root / args.sarenv_root).resolve()
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "schema": "md_qd_swarm_sarenv_official_candidate_bridge_v1",
        "source_run": str(source_run),
        "sarenv_root": str(sarenv_root),
        "official_backend": "SAREnv DatasetLoader + official path generators + PathEvaluator",
        "ok": False,
        "config": {
            "dataset_ids": list(args.dataset_ids),
            "sizes": list(args.sizes),
            "top_k": int(args.top_k),
            "selection": str(args.selection),
            "victims": int(args.victims),
            "discount_factor": float(args.discount_factor),
            "seed": int(args.seed),
        },
    }

    try:
        sys.path.insert(0, str(sarenv_root))
        os.environ.setdefault("MPLBACKEND", "Agg")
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

        records = read_jsonl(source_run / "evaluations.jsonl")
        calibration_model = None
        if str(args.selection) in {"calibrated_evidence", "relevance_calibrated_evidence"}:
            calibration_model = load_default_sarenv_calibration(
                root,
                exclude_seed=int(args.seed) if args.calibration_leave_one_seed_out else None,
                patterns=args.calibration_pattern,
                descriptor_relevance_weighting=str(args.selection) == "relevance_calibrated_evidence",
            )
            report["calibration"] = {
                "model": "DescriptorCalibratedFidelityModel",
                "observation_count": len(calibration_model.observations),
                "official_scale": calibration_model.official_scale,
                "prior_scale": calibration_model.prior_scale,
                "descriptor_relevance_weighting": calibration_model.descriptor_relevance_weighting,
                "descriptor_weights": list(calibration_model.descriptor_weights),
                "leave_one_seed_out": bool(args.calibration_leave_one_seed_out),
                "patterns": args.calibration_pattern,
            }
        selected = _select_records(
            records,
            int(args.top_k),
            str(args.selection),
            calibration_model=calibration_model,
        )
        if not selected:
            raise RuntimeError(f"No candidate records found in {source_run}")

        start = time.time()
        candidate_rows = []
        for record in selected:
            cid = str(record["candidate_id"])
            values = dict(record.get("values") or {})
            params = sarenv_official_prior_params(values)
            item_rows = []
            generator_counts: dict[str, int] = {}

            for dataset_id in args.dataset_ids:
                loader = DatasetLoader(str(sarenv_root / "sarenv_dataset" / str(dataset_id)))
                for size in args.sizes:
                    random.seed(int(args.seed) + _stable_seed(cid, dataset_id, size))
                    item = loader.load_environment(str(size))
                    if item is None:
                        raise RuntimeError(f"SAREnv returned no dataset item for {dataset_id}/{size}")

                    victim_generator = LostPersonLocationGenerator(item)
                    victims = victim_generator.generate_locations(n=int(args.victims), percent_random_samples=0)
                    victims_gdf = gpd.GeoDataFrame(geometry=victims, crs=item.features.crs)
                    center_point_proj = gpd.GeoDataFrame(
                        geometry=[Point(item.center_point)],
                        crs="EPSG:4326",
                    ).to_crs(item.features.crs)
                    center_x = float(center_point_proj.geometry.x.iloc[0])
                    center_y = float(center_point_proj.geometry.y.iloc[0])

                    minx, miny, maxx, maxy = item.bounds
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

                    evaluations = {}
                    for name, paths in path_generators.items():
                        metrics = evaluator.calculate_all_metrics(paths, discount_factor=float(args.discount_factor))
                        evaluations[name] = {
                            "paths": _summarize_paths(paths),
                            "metrics": _compact_metrics(metrics),
                        }

                    best_name, best_eval = max(
                        evaluations.items(),
                        key=lambda pair: pair[1]["metrics"]["total_likelihood_score"],
                    )
                    generator_counts[best_name] = generator_counts.get(best_name, 0) + 1
                    item_rows.append(
                        {
                            "dataset_id": str(dataset_id),
                            "size": str(size),
                            "heatmap_shape": [int(v) for v in item.heatmap.shape],
                            "heatmap_sum": float(np.sum(item.heatmap)),
                            "features_count": int(len(item.features)),
                            "victims_generated": int(len(victims)),
                            "meters_per_bin_estimate": int(meters_per_bin),
                            "evaluations": evaluations,
                            "best_by_likelihood": {
                                "path_generator": best_name,
                                "total_likelihood_score": best_eval["metrics"]["total_likelihood_score"],
                                "victim_percentage_found": best_eval["metrics"]["victim_percentage_found"],
                                "area_covered_km2": best_eval["metrics"]["area_covered_km2"],
                            },
                            "gene_selected_generator": params["gene_selected_generator"],
                        }
                    )

            best_items = [row["best_by_likelihood"] for row in item_rows]
            mean_likelihood = sum(float(item["total_likelihood_score"]) for item in best_items) / max(1, len(best_items))
            mean_found = sum(float(item["victim_percentage_found"]) for item in best_items) / max(1, len(best_items))
            mean_area = sum(float(item["area_covered_km2"]) for item in best_items) / max(1, len(best_items))
            best_generator = max(generator_counts.items(), key=lambda pair: (pair[1], pair[0]))[0]
            candidate_rows.append(
                {
                    "candidate_id": cid,
                    "source_quality": float(record.get("quality", 0.0)),
                    "selection": str(args.selection),
                    "selection_score": _selection_score(
                        record,
                        str(args.selection),
                        calibration_model=calibration_model,
                    ),
                    "calibrated_evidence": (
                        calibration_model.score_record(record).to_dict()
                        if calibration_model is not None
                        else None
                    ),
                    "official_prior_score": sarenv_official_prior_score(values),
                    "source_metrics": record.get("metrics", {}),
                    "source_descriptor": record.get("descriptor", {}),
                    "official_params": params,
                    "item_count": len(item_rows),
                    "best_generator": best_generator,
                    "best_generator_counts": generator_counts,
                    "mean_best_likelihood": mean_likelihood,
                    "mean_best_victim_found": mean_found,
                    "mean_best_area_km2": mean_area,
                    "items": item_rows,
                }
            )

        report.update(
            {
                "ok": True,
                "elapsed_s": time.time() - start,
                "candidate_count": len(candidate_rows),
                "candidate_summaries": candidate_rows,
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

    json_path = output_dir / "sarenv_official_candidate_bridge.json"
    md_path = output_dir / "sarenv_official_candidate_bridge.md"
    write_json(json_path, _jsonable(report))
    _write_markdown(md_path, _jsonable(report))
    print(json.dumps(_jsonable({"json": str(json_path), "md": str(md_path), "ok": report.get("ok")}), ensure_ascii=False, indent=2))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
