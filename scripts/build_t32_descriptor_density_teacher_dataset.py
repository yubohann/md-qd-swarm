"""Build layout-level descriptor-density labels for the T32 cell ranker.

The first T32 ranker teacher used one sample per hidden target.  That made
offline top-k accuracy easy but mismatched live inference: live desc_prime is a
target-free behavior style, not a token that names one hidden target.  This
script converts redacted target-viewpoint teacher samples into layout-level
labels:

    public layout + desc_prime style -> public cell with highest target density

The online policy must not load this dataset.  It is evaluator-only training
data derived from already-redacted teacher samples.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "t32_descriptor_density_teacher_dataset_20260708"


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return ROOT / p


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            rows.append(row)
    return rows


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_source_row(row: dict[str, Any]) -> None:
    if not bool(row.get("hidden_target_coordinates_redacted")):
        raise ValueError("Source teacher row is not redacted")
    if bool(row.get("policy_may_load_this_sample")) or bool(row.get("planner_may_load_this_sample")):
        raise ValueError("Source teacher row is incorrectly policy/planner-loadable")
    desc = row.get("teacher_desc_prime_style")
    if not isinstance(desc, list) or len(desc) != 8:
        raise ValueError("Source teacher row lacks 8D teacher_desc_prime_style")
    label = row.get("teacher_public_cell_list_position")
    if label is None or int(label) < 0:
        raise ValueError("Source teacher row lacks valid teacher_public_cell_list_position")


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _descriptor_pool(seed: int, size: int) -> list[list[float]]:
    anchors = [
        [0.18, 0.20, 0.32, 0.20, 0.18, 0.10, 0.20, 0.25],
        [0.18, 0.72, 0.48, 0.42, 0.30, 0.15, 0.45, 0.46],
        [0.50, 0.50, 0.50, 0.35, 0.35, 0.50, 0.50, 0.50],
        [0.78, 0.28, 0.72, 0.58, 0.42, 0.75, 0.65, 0.59],
        [0.82, 0.72, 0.78, 0.78, 0.55, 0.85, 0.85, 0.77],
        [0.28, 0.48, 0.72, 0.50, 0.55, 0.35, 0.72, 0.49],
        [0.62, 0.18, 0.42, 0.62, 0.70, 0.65, 0.35, 0.41],
        [0.40, 0.82, 0.62, 0.72, 0.75, 0.25, 0.90, 0.61],
    ]
    rng = random.Random(int(seed))
    pool = [list(token) for token in anchors[: max(0, min(size, len(anchors)))]]
    while len(pool) < int(size):
        x = rng.uniform(0.10, 0.90)
        y = rng.uniform(0.10, 0.90)
        z = rng.uniform(0.25, 0.88)
        far = rng.uniform(0.10, 0.90)
        chain = rng.uniform(0.15, 0.85)
        start = rng.uniform(0.0, 1.0)
        progress = rng.uniform(0.0, 1.0)
        pool.append(
            [
                round(x, 4),
                round(y, 4),
                round(z, 4),
                round(far, 4),
                round(chain, 4),
                round(start, 4),
                round(progress, 4),
                round((x + y + z) / 3.0, 4),
            ]
        )
    return pool


def _style_score(
    desc: list[float],
    target_style: list[float],
    route_cost_m: float,
    distance_to_target_m: float,
    route_cost_mode: str,
    route_cost_scale_m: float,
) -> float:
    weights = [2.5, 2.5, 2.2, 1.0, 0.7, 0.25, 0.15, 1.0]
    dist = sum(float(w) * abs(float(a) - float(b)) for w, a, b in zip(weights, desc, target_style))
    style_match = math.exp(-2.25 * dist)
    route_cost = max(0.0, float(route_cost_m))
    scale = max(1.0e-6, float(route_cost_scale_m))
    if str(route_cost_mode) == "far_bonus":
        route_weight = 1.0 + min(1.0, route_cost / scale)
    elif str(route_cost_mode) == "time_penalty":
        route_weight = 1.0 / (1.0 + route_cost / scale)
    else:
        route_weight = 1.0
    view_quality = 1.0 / (1.0 + 0.08 * max(0.0, float(distance_to_target_m)))
    return float(style_match * route_weight * view_quality)


def build_dataset(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_paths = [_resolve(path) for path in args.teacher_samples_jsonl]
    source_rows: list[dict[str, Any]] = []
    for path in source_paths:
        source_rows.extend(_read_jsonl(path))
    if len(source_rows) < int(args.min_source_samples):
        raise ValueError(f"Need at least {args.min_source_samples} source samples, got {len(source_rows)}")
    for row in source_rows:
        _validate_source_row(row)

    by_manifest: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in source_rows:
        by_manifest[str(row["public_manifest"])].append(row)

    pool = _descriptor_pool(seed=int(args.descriptor_pool_seed), size=int(args.descriptor_pool_size))
    samples_path = output_dir / "teacher_samples.jsonl"
    sample_count = 0
    layout_reports: list[dict[str, Any]] = []
    with samples_path.open("w", encoding="utf-8") as stream:
        for manifest, rows in sorted(by_manifest.items()):
            labels_seen: set[int] = set()
            for token_index, desc in enumerate(pool):
                cell_scores: dict[int, float] = defaultdict(float)
                cell_source_counts: dict[int, int] = defaultdict(int)
                for row in rows:
                    label = int(row["teacher_public_cell_list_position"])
                    score = _style_score(
                        desc,
                        [float(value) for value in row["teacher_desc_prime_style"]],
                        route_cost_m=float(row.get("teacher_route_cost_m") or 0.0),
                        distance_to_target_m=float(row.get("teacher_distance_to_target_m") or 0.0),
                        route_cost_mode=str(args.route_cost_mode),
                        route_cost_scale_m=float(args.route_cost_scale_m),
                    )
                    cell_scores[label] += score
                    cell_source_counts[label] += 1
                if not cell_scores:
                    continue
                best_cell = max(cell_scores.items(), key=lambda item: (item[1], cell_source_counts[item[0]], -item[0]))[0]
                top_k = max(1, int(args.soft_label_top_k))
                temperature = max(1.0e-6, float(args.soft_label_temperature))
                ranked_cells = sorted(
                    cell_scores.items(),
                    key=lambda item: (float(item[1]), int(cell_source_counts[item[0]]), -int(item[0])),
                    reverse=True,
                )[:top_k]
                soft_weights_raw = [
                    max(0.0, float(score)) ** (1.0 / temperature)
                    for _position, score in ranked_cells
                ]
                soft_weight_sum = sum(soft_weights_raw)
                if soft_weight_sum <= 0.0:
                    soft_weights = [1.0 / float(len(ranked_cells)) for _item in ranked_cells]
                else:
                    soft_weights = [float(value) / float(soft_weight_sum) for value in soft_weights_raw]
                labels_seen.add(int(best_cell))
                sample = {
                    "schema": "md_qd_swarm_t32_descriptor_density_teacher_sample_v2",
                    "layout_id": str(rows[0].get("layout_id")),
                    "layout_seed": int(rows[0].get("layout_seed", -1)),
                    "target_index": -1,
                    "target_count": int(rows[0].get("target_count", len(rows))),
                    "teacher_source": "redacted_target_viewpoints_to_layout_descriptor_density_labels",
                    "policy_may_load_this_sample": False,
                    "planner_may_load_this_sample": False,
                    "hidden_target_coordinates_redacted": True,
                    "public_manifest": manifest,
                    "public_manifest_sha256": str(rows[0].get("public_manifest_sha256") or ""),
                    "hidden_manifest_sha256": str(rows[0].get("hidden_manifest_sha256") or ""),
                    "viewpoint_source": "layout_density_aggregate",
                    "teacher_public_cell_list_position": int(best_cell),
                    "teacher_public_cell_index": None,
                    "teacher_viewpoint_xyz": [],
                    "teacher_route_chain_cell_positions": [int(best_cell)],
                    "teacher_route_chain_length": 1,
                    "teacher_route_cost_m": 0.0,
                    "teacher_source_start_index": None,
                    "teacher_distance_to_target_m": 0.0,
                    "teacher_desc_prime_style": [float(value) for value in desc],
                    "density_label_score": float(cell_scores[int(best_cell)]),
                    "density_label_source_target_count": int(cell_source_counts[int(best_cell)]),
                    "density_soft_label_top_k": int(len(ranked_cells)),
                    "density_soft_label_temperature": float(temperature),
                    "teacher_public_cell_soft_label_positions": [
                        int(position) for position, _score in ranked_cells
                    ],
                    "teacher_public_cell_soft_label_weights": [
                        float(weight) for weight in soft_weights
                    ],
                    "teacher_public_cell_soft_label_scores": [
                        float(score) for _position, score in ranked_cells
                    ],
                    "density_descriptor_pool_index": int(token_index),
                    "density_descriptor_pool_size": int(len(pool)),
                    "density_route_cost_mode": str(args.route_cost_mode),
                    "density_route_cost_scale_m": float(args.route_cost_scale_m),
                }
                stream.write(json.dumps(sample, sort_keys=True) + "\n")
                sample_count += 1
            layout_reports.append(
                {
                    "public_manifest": manifest,
                    "source_target_sample_count": int(len(rows)),
                    "density_sample_count": int(len(pool)),
                    "unique_density_label_count": int(len(labels_seen)),
                }
            )

    gate_checks = {
        "source_sample_count_ge_min": len(source_rows) >= int(args.min_source_samples),
        "density_sample_count_ge_min": sample_count >= int(args.min_density_samples),
        "layout_count_ge_min": len(by_manifest) >= int(args.min_layouts),
        "hidden_coordinates_redacted_from_samples": True,
        "policy_planner_may_not_load": True,
    }
    report = {
        "schema": "md_qd_swarm_t32_descriptor_density_teacher_dataset_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass" if all(gate_checks.values()) else "fail",
        "gate_checks": gate_checks,
        "source_teacher_samples_jsonl": [_rel(path) for path in source_paths],
        "source_teacher_samples_sha256": {str(_rel(path)): _sha256_file(path) for path in source_paths},
        "output_samples_jsonl": _rel(samples_path),
        "layout_count": int(len(by_manifest)),
        "source_sample_count": int(len(source_rows)),
        "density_sample_count": int(sample_count),
        "descriptor_pool_size": int(len(pool)),
        "descriptor_pool_seed": int(args.descriptor_pool_seed),
        "route_cost_mode": str(args.route_cost_mode),
        "route_cost_scale_m": float(args.route_cost_scale_m),
        "soft_label_top_k": int(args.soft_label_top_k),
        "soft_label_temperature": float(args.soft_label_temperature),
        "layouts": layout_reports,
        "claim_boundary": [
            "This is evaluator-only offline teacher data.",
            "It uses redacted target-viewpoint labels to train layout-level descriptor-density behavior.",
            "Online policy, planner, live runner, and public route scheduler must not load this dataset.",
            "Live RL-on superiority must still be proven on validation/blind manifests.",
        ],
    }
    _write_json(output_dir / "teacher_dataset_report.json", report)
    _write_json(output_dir / "gate_decision.json", report)
    return report


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-samples-jsonl", nargs="+", required=True)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--descriptor-pool-size", type=int, default=32)
    parser.add_argument("--descriptor-pool-seed", type=int, default=20260708)
    parser.add_argument("--route-cost-mode", choices=["far_bonus", "time_penalty", "neutral"], default="far_bonus")
    parser.add_argument("--route-cost-scale-m", type=float, default=140.0)
    parser.add_argument("--soft-label-top-k", type=int, default=8)
    parser.add_argument("--soft-label-temperature", type=float, default=1.0)
    parser.add_argument("--min-source-samples", type=int, default=1)
    parser.add_argument("--min-density-samples", type=int, default=1)
    parser.add_argument("--min-layouts", type=int, default=1)
    return parser


def main() -> None:
    report = build_dataset(build_argparser().parse_args())
    print(
        json.dumps(
            {
                "gate_status": report["gate_status"],
                "layout_count": report["layout_count"],
                "density_sample_count": report["density_sample_count"],
                "descriptor_pool_size": report["descriptor_pool_size"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
