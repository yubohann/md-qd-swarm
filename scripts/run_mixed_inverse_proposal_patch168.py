"""Patch168 mixed Sobol + learned inverse proposal audit for cf2x.

Patch167 showed that learned inverse proposals can land near target descriptors
but are too narrow as a standalone archive search method. This script tests the
next bounded step: keep Sobol/random controls for broad coverage, then replace a
small fraction of the budget with learned inverse proposals targeting observed
support cells.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from random import Random
from typing import Any

import numpy as np

from baselines.random_search import initial_population as random_initial_population
from baselines.sobol_search import initial_population as sobol_initial_population
from mdqd.archive import QDArchive
from mdqd.candidate import Candidate
from mdqd.descriptors import Descriptor
from mdqd.io import append_jsonl, load_experiment_config, write_json
from mdqd.search_space import SearchSpace
from scripts.analyze_learned_inverse_landing_patch167 import (
    DEFAULT_CF2X_GLOBS,
    InverseModel,
    descriptor_cell,
    evaluate_values,
    load_missions,
    load_rows,
    project_root,
    spearman_by_dim,
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/algorithms/md_qd_swarm_cf2x_formation.yaml")
    parser.add_argument("--input-glob", action="append", default=None)
    parser.add_argument("--output-dir", default="paper_notes/patch168_mixed_inverse_proposal")
    parser.add_argument("--results-dir", default="results/patch168_mixed_inverse_proposal")
    parser.add_argument("--budget", type=int, default=72)
    parser.add_argument("--seeds", default="311,313,317")
    parser.add_argument("--bins", type=int, default=6)
    parser.add_argument("--fidelity", default="F1_short_rollout")
    parser.add_argument("--inverse-ratios", default="0.25,0.50,0.75")
    parser.add_argument("--models", default="knn1_uniform,knn3_distance")
    parser.add_argument("--max-train-rows", type=int, default=0)
    parser.add_argument("--standard-prefix", default="patch168")
    return parser


def parse_csv_numbers(text: str, cast: Any) -> list[Any]:
    return [cast(item.strip()) for item in text.split(",") if item.strip()]


def prototype_targets(rows: list[dict[str, Any]], *, count: int, bins: int, rng: Random) -> list[list[float]]:
    """Select diverse high-quality descriptor prototypes from observed support."""

    by_cell: dict[tuple[int, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_cell[descriptor_cell(row["descriptor"], bins)].append(row)
    prototypes: list[list[float]] = []
    for _cell, cell_rows in by_cell.items():
        best = max(cell_rows, key=lambda item: float(item["quality"]))
        prototypes.append([float(item) for item in best["descriptor"]])
    rng.shuffle(prototypes)
    if not prototypes:
        raise RuntimeError("no descriptor prototypes available")
    out: list[list[float]] = []
    while len(out) < count:
        out.extend(prototypes)
    return out[:count]


def archive_summary(records: list[dict[str, Any]], bins: int) -> dict[str, Any]:
    archive = QDArchive(bins=bins)
    for record in records:
        descriptor = Descriptor(
            names=("formation_compactness", "search_dispersion", "communication_load", "path_aggressiveness"),
            values=tuple(float(item) for item in record["descriptor"]["values"]),
        )
        archive.update(
            descriptor=descriptor,
            quality=float(record["quality"]),
            record={
                "candidate_id": record["candidate_id"],
                "quality": record["quality"],
                "descriptor": descriptor.to_dict(),
                "metrics": record["metrics"],
                "constraint_report": record["constraint_report"],
            },
        )
    qualities = [float(record["quality"]) for record in records]
    return {
        "count": len(records),
        "cell_count": int(archive.to_dict()["cell_count"]),
        "qd_score": float(archive.to_dict()["qd_score"]),
        "best_quality": float(max(qualities)) if qualities else 0.0,
        "mean_quality": float(np.mean(qualities)) if qualities else 0.0,
    }


def build_archive(records: list[dict[str, Any]], bins: int) -> QDArchive:
    archive = QDArchive(bins=bins)
    for record in records:
        descriptor = Descriptor(
            names=("formation_compactness", "search_dispersion", "communication_load", "path_aggressiveness"),
            values=tuple(float(item) for item in record["descriptor"]["values"]),
        )
        archive.update(
            descriptor=descriptor,
            quality=float(record["quality"]),
            record={
                "candidate_id": record["candidate_id"],
                "values": record["values"],
                "quality": record["quality"],
                "descriptor": descriptor.to_dict(),
                "metrics": record["metrics"],
                "constraint_report": record["constraint_report"],
            },
        )
    return archive


def landing_summary(records: list[dict[str, Any]], bins: int) -> dict[str, Any]:
    inverse_records = [record for record in records if record.get("target_descriptor") is not None]
    if not inverse_records:
        return {
            "inverse_count": 0,
            "same_cell_hit": 0.0,
            "adjacent_l1_le_1_hit": 0.0,
            "mean_descriptor_l2": 0.0,
            "target_realized_spearman_mean": 0.0,
        }
    target = np.asarray([record["target_descriptor"] for record in inverse_records], dtype=float)
    realized = np.asarray([record["descriptor"]["values"] for record in inverse_records], dtype=float)
    target_cells = [descriptor_cell(item, bins) for item in target.tolist()]
    realized_cells = [descriptor_cell(item, bins) for item in realized.tolist()]
    l1 = np.asarray(
        [sum(abs(a - b) for a, b in zip(t_cell, r_cell)) for t_cell, r_cell in zip(target_cells, realized_cells)],
        dtype=float,
    )
    l2 = np.linalg.norm(target - realized, axis=1)
    rho = spearman_by_dim(target, realized)
    return {
        "inverse_count": len(inverse_records),
        "same_cell_hit": float(np.mean([a == b for a, b in zip(target_cells, realized_cells)])),
        "adjacent_l1_le_1_hit": float(np.mean(l1 <= 1)),
        "adjacent_l1_le_2_hit": float(np.mean(l1 <= 2)),
        "mean_cell_l1": float(np.mean(l1)),
        "mean_descriptor_l2": float(np.mean(l2)),
        "target_realized_spearman_by_dim": rho,
        "target_realized_spearman_mean": float(np.mean(rho)),
    }


def evaluate_candidate(
    *,
    evaluator: str,
    missions: list[Any],
    candidate: Candidate,
    fidelity: str,
    bins: int,
    variant: str,
    seed: int,
) -> dict[str, Any]:
    metrics, descriptor, quality, constraint = evaluate_values(
        evaluator=evaluator,
        missions=missions,
        candidate_id=candidate.candidate_id,
        values=candidate.values,
        fidelity=fidelity,
    )
    return {
        "schema": "md_qd_swarm_patch168_mixed_inverse_record_v1",
        "variant": variant,
        "seed": seed,
        "generation": candidate.generation,
        "candidate_id": candidate.candidate_id,
        "source": candidate.source,
        "parent_ids": list(candidate.parent_ids),
        "operator_id": candidate.operator_id,
        "target_descriptor": list(candidate.target_descriptor) if candidate.target_descriptor is not None else None,
        "values": candidate.values,
        "fidelity": fidelity,
        "per_mission": [
            {
                "mission_id": mission.mission_id,
                "task_type": mission.task_type,
                "metrics": metrics,
            }
            for mission in missions
        ],
        "quality": quality,
        "descriptor": descriptor.to_dict(),
        "cell": list(descriptor_cell(descriptor.values, bins)),
        "metrics": metrics,
        "constraint_report": constraint,
    }


def run_variant(
    *,
    variant: str,
    seed: int,
    budget: int,
    inverse_ratio: float,
    inverse_model: str | None,
    inverse: InverseModel | None,
    targets: list[list[float]],
    space: SearchSpace,
    missions: list[Any],
    fidelity: str,
    bins: int,
    results_dir: Path,
) -> list[dict[str, Any]]:
    rng = Random(seed)
    inverse_count = int(round(budget * inverse_ratio)) if inverse_model else 0
    inverse_count = max(0, min(budget, inverse_count))
    broad_count = budget - inverse_count
    candidates: list[Candidate] = []
    if variant.startswith("random_control"):
        candidates.extend(random_initial_population(space, population_size=budget, rng=rng))
    else:
        candidates.extend(sobol_initial_population(space, population_size=broad_count, rng=rng))
    if inverse is not None:
        for idx, target in enumerate(targets[:inverse_count]):
            values = inverse.propose(np.asarray(target, dtype=float))
            candidates.append(
                Candidate.build(
                    values=space.repair(values),
                    generation=1,
                    source=f"patch168_s{seed}_{variant}",
                    index=idx,
                    target_descriptor=tuple(float(item) for item in target),
                )
            )
    records: list[dict[str, Any]] = []
    for candidate in candidates[:budget]:
        record = evaluate_candidate(
            evaluator="cf2x_formation",
            missions=missions,
            candidate=candidate,
            fidelity=fidelity,
            bins=bins,
            variant=variant,
            seed=seed,
        )
        records.append(record)
        append_jsonl(results_dir / "evaluations.jsonl", record)
    return records


def write_standard_run_dirs(
    *,
    root: Path,
    config: dict[str, Any],
    missions: list[Any],
    by_variant_seed: dict[tuple[str, int], list[dict[str, Any]]],
    budget: int,
    bins: int,
    fidelity: str,
    standard_prefix: str,
) -> list[str]:
    run_dirs: list[str] = []
    output_root = root / str(config.get("output_root", "results"))
    for (variant, seed), records in sorted(by_variant_seed.items()):
        run_dir = output_root / f"{standard_prefix}_{variant}_b{budget}_s{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        for stale_name in ["evaluations.jsonl", "archive.json", "run_summary.json", "run_config.json", "missions.json"]:
            stale = run_dir / stale_name
            if stale.exists():
                stale.unlink()
        run_config = dict(config)
        run_config["algorithm"] = {"name": f"patch168:{variant}", "patch": 168}
        run_config["seed"] = seed
        run_config.setdefault("fidelity", {})["initial"] = fidelity
        write_json(run_dir / "run_config.json", run_config)
        write_json(run_dir / "missions.json", [mission.to_dict() for mission in missions])
        for record in records:
            append_jsonl(run_dir / "evaluations.jsonl", record)
        archive = build_archive(records, bins)
        write_json(run_dir / "archive.json", archive.to_dict())
        summary = {
            "schema": "md_qd_swarm_run_summary_v1",
            "run_dir": str(run_dir),
            "algorithm": f"{standard_prefix}:{variant}",
            "budget": budget,
            "evaluations": len(records),
            "archive": archive.to_dict(),
            "best": sorted(
                [{"candidate_id": item["candidate_id"], "quality": item["quality"], "metrics": item["metrics"]} for item in records],
                key=lambda item: float(item["quality"]),
                reverse=True,
            )[:5],
        }
        write_json(run_dir / "run_summary.json", summary)
        run_dirs.append(str(run_dir.relative_to(root)))
    return run_dirs


def main() -> None:
    args = build_argparser().parse_args()
    root = project_root()
    config = load_experiment_config(root / args.config)
    space = SearchSpace.from_config(config)
    missions = load_missions(root, config)
    patterns = args.input_glob or DEFAULT_CF2X_GLOBS
    train_rows, paths, dataset_summary = load_rows(root, patterns, max_rows=args.max_train_rows)
    if len(train_rows) < 30:
        raise RuntimeError(f"not enough rows: {len(train_rows)}")
    seeds = parse_csv_numbers(args.seeds, int)
    ratios = parse_csv_numbers(args.inverse_ratios, float)
    model_names = [item.strip() for item in args.models.split(",") if item.strip()]
    output_dir = root / args.output_dir
    results_dir = root / args.results_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    eval_path = results_dir / "evaluations.jsonl"
    if eval_path.exists():
        eval_path.unlink()

    inverse_models = {
        name: InverseModel(name=name, space=space, train_rows=train_rows, seed=168 + idx)
        for idx, name in enumerate(model_names)
    }

    all_records: list[dict[str, Any]] = []
    for seed in seeds:
        rng = Random(seed + 16800)
        targets = prototype_targets(train_rows, count=args.budget, bins=args.bins, rng=rng)
        for control in ("random_control", "sobol_control"):
            records = run_variant(
                variant=control,
                seed=seed,
                budget=args.budget,
                inverse_ratio=0.0,
                inverse_model=None,
                inverse=None,
                targets=targets,
                space=space,
                missions=missions,
                fidelity=args.fidelity,
                bins=args.bins,
                results_dir=results_dir,
            )
            all_records.extend(records)
        for model_name, inverse in inverse_models.items():
            for ratio in ratios:
                variant = f"mixed_{model_name}_r{int(round(ratio * 100)):03d}"
                records = run_variant(
                    variant=variant,
                    seed=seed,
                    budget=args.budget,
                    inverse_ratio=ratio,
                    inverse_model=model_name,
                    inverse=inverse,
                    targets=targets,
                    space=space,
                    missions=missions,
                    fidelity=args.fidelity,
                    bins=args.bins,
                    results_dir=results_dir,
                )
                all_records.extend(records)

    by_variant_seed: defaultdict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    by_variant: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in all_records:
        by_variant_seed[(record["variant"], int(record["seed"]))].append(record)
        by_variant[record["variant"]].append(record)

    standard_run_dirs = write_standard_run_dirs(
        root=root,
        config=config,
        missions=missions,
        by_variant_seed=by_variant_seed,
        budget=args.budget,
        bins=args.bins,
        fidelity=args.fidelity,
        standard_prefix=args.standard_prefix,
    )

    variant_seed_summary = {
        f"{variant}_s{seed}": {
            **archive_summary(records, args.bins),
            **landing_summary(records, args.bins),
        }
        for (variant, seed), records in sorted(by_variant_seed.items())
    }
    variant_summary = {
        variant: {
            **archive_summary(records, args.bins),
            **landing_summary(records, args.bins),
            "seed_count": len({int(record["seed"]) for record in records}),
            "mean_cells_by_seed": float(
                np.mean([variant_seed_summary[f"{variant}_s{seed}"]["cell_count"] for seed in seeds])
            ),
            "mean_qd_by_seed": float(
                np.mean([variant_seed_summary[f"{variant}_s{seed}"]["qd_score"] for seed in seeds])
            ),
        }
        for variant, records in sorted(by_variant.items())
    }
    summary = {
        "schema": "md_qd_swarm_patch168_mixed_inverse_summary_v1",
        "budget": args.budget,
        "seeds": seeds,
        "bins": args.bins,
        "fidelity": args.fidelity,
        "input_patterns": patterns,
        "input_paths": [str(path.relative_to(root)) for path in paths],
        "dataset": dataset_summary,
        "standard_run_dirs": standard_run_dirs,
        "variants": variant_summary,
        "variant_seed_summary": variant_seed_summary,
    }
    write_json(results_dir / "run_summary.json", summary)
    write_json(output_dir / "patch168_mixed_inverse_summary.json", summary)

    lines = [
        "# Patch168 mixed Sobol + learned inverse proposal audit",
        "",
        f"Budget: `{args.budget}`; seeds: `{', '.join(str(item) for item in seeds)}`; bins: `{args.bins}`.",
        "",
        "## Variant summary",
        "",
        "| Variant | mean cells/seed | mean QD/seed | best quality | inverse same | inverse adjacent | inverse L2 | inverse rho |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant, item in sorted(variant_summary.items(), key=lambda kv: kv[1]["mean_qd_by_seed"], reverse=True):
        lines.append(
            "| {variant} | {cells:.4f} | {qd:.4f} | {best:.4f} | {same:.4f} | {adj:.4f} | {l2:.4f} | {rho:.4f} |".format(
                variant=variant,
                cells=item["mean_cells_by_seed"],
                qd=item["mean_qd_by_seed"],
                best=item["best_quality"],
                same=item["same_cell_hit"],
                adj=item["adjacent_l1_le_1_hit"],
                l2=item["mean_descriptor_l2"],
                rho=item["target_realized_spearman_mean"],
            )
        )
    lines.extend(
        [
            "",
            "## Gate",
            "",
            "- Mixed variants must beat same-script Sobol/random controls on QD or Regret_QD before entering the main runner.",
            "- A variant that only improves inverse landing but loses broad cells/QD remains a diagnostic, not a method win.",
        ]
    )
    (output_dir / "patch168_mixed_inverse_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(variant_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
