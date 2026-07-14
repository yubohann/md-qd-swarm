"""Patch136 soft archive shadow diagnostic.

Patch135 shows that Patch134 learned coarse cells are useful as an explanatory
signal but not strong enough to replace the archive or generation.  This patch
therefore tests a different 2026-facing idea without changing the optimizer:
score candidates by soft coverage over the existing 4D descriptor space.

The official 4D hard archive remains the evaluation archive.  The soft archive
is only an acquisition shadow: each selected descriptor contributes a Gaussian
kernel to nearby cells, and the selector rewards expected high-fidelity archive
gain, soft missing-cell coverage, local uncertainty, and low redundancy while
penalizing weak official priors.  Passing this audit would justify an online
official-driver probe; failing it keeps soft archives as a limitation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np

from mdqd.io import read_json, write_json
from scripts.analyze_guarded_learned_descriptor_shadow_patch135 import (
    DEFAULT_INPUT_GLOBS,
    DEFAULT_PATCH134_DATASET,
    DEFAULT_PATCH134_MODEL,
    Patch134GenePredictor,
    _actual_pvoi_oracle,
    _aggregate,
    _archive_from_records,
    _audit_subset,
    _build_patch134_stats,
    _cell_id,
    _cheap_features,
    _descriptor_values,
    _expand_inputs,
    _is_portfolio_component_path,
    _load_records,
    _prior_score,
    _safe_float,
    _sequential_selector,
)
from mdqd.io import read_jsonl


DEFAULT_OUTPUT_DIR = "paper_notes/patch136_soft_archive_shadow_b36"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-glob", action="append", default=None)
    parser.add_argument("--patch134-model", default=DEFAULT_PATCH134_MODEL)
    parser.add_argument("--patch134-dataset", default=DEFAULT_PATCH134_DATASET)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--selection-budget", type=int, default=36)
    parser.add_argument("--bins", type=int, default=6)
    parser.add_argument("--sigma", type=float, default=0.28)
    parser.add_argument("--random-repeats", type=int, default=32)
    parser.add_argument("--seed", type=int, default=136)
    parser.add_argument("--include-component-runs", action="store_true")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _cell_centers(bins: int) -> np.ndarray:
    coords: list[list[float]] = []
    for a in range(bins):
        for b in range(bins):
            for c in range(bins):
                for d in range(bins):
                    coords.append([(a + 0.5) / bins, (b + 0.5) / bins, (c + 0.5) / bins, (d + 0.5) / bins])
    return np.asarray(coords, dtype=np.float32)


def _descriptor_array(record: dict[str, Any]) -> np.ndarray:
    return np.asarray(_descriptor_values(record), dtype=np.float32)


def _predicted_old_cell_descriptor(record: dict[str, Any], predictor: Patch134GenePredictor, stats: dict[str, Any], bins: int) -> np.ndarray:
    cheap = _cheap_features(record, predictor, stats)
    label = str(cheap.get("predicted_old_cell", ""))
    try:
        coords = [int(part) for part in label.split("_")[:4]]
        if len(coords) == 4 and all(0 <= coord < bins for coord in coords):
            return np.asarray([(coord + 0.5) / bins for coord in coords], dtype=np.float32)
    except ValueError:
        pass
    return _descriptor_array(record)


def _soft_weights(descriptor: np.ndarray, centers: np.ndarray, sigma: float, top_k: int = 48) -> tuple[np.ndarray, np.ndarray]:
    dist2 = np.sum((centers - descriptor.reshape(1, -1)) ** 2, axis=1)
    k = max(1, min(top_k, len(dist2)))
    idx = np.argpartition(dist2, k - 1)[:k]
    weights = np.exp(-dist2[idx] / max(1e-9, 2.0 * sigma * sigma))
    total = float(np.sum(weights))
    if total <= 0.0:
        weights = np.ones_like(weights) / float(len(weights))
    else:
        weights = weights / total
    return idx, weights.astype(np.float32)


def _hard_quality_reference(records: list[dict[str, Any]], bins: int, centers: np.ndarray) -> np.ndarray:
    ref = np.zeros((len(centers),), dtype=np.float32)
    for record in records:
        cell = _cell_id(record, bins)
        coords = [int(part) for part in cell.split("_")]
        index = ((coords[0] * bins + coords[1]) * bins + coords[2]) * bins + coords[3]
        ref[index] = max(ref[index], _safe_float(record.get("quality"), 0.0))
    return ref


def _soft_selector(
    records: list[dict[str, Any]],
    budget: int,
    predictor: Patch134GenePredictor,
    stats: dict[str, Any],
    *,
    bins: int,
    sigma: float,
    mode: str,
    descriptor_source: str,
    rng: random.Random,
) -> list[dict[str, Any]]:
    centers = _cell_centers(bins)
    remaining = list(records)
    rng.shuffle(remaining)
    selected: list[dict[str, Any]] = []
    soft_coverage = np.zeros((len(centers),), dtype=np.float32)
    soft_quality = np.zeros((len(centers),), dtype=np.float32)
    selected_old_cells: set[str] = set()
    selected_coarse_cells: set[str] = set()
    reference_quality = _hard_quality_reference(records, bins, centers)
    reference_max = max(1e-6, float(np.max(reference_quality)))
    reference_quality = reference_quality / reference_max

    cache: dict[int, tuple[np.ndarray, np.ndarray, dict[str, Any]]] = {}

    def prepared(record: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        key = id(record)
        if key not in cache:
            cheap = _cheap_features(record, predictor, stats)
            if descriptor_source == "predicted_old_cell":
                descriptor = _predicted_old_cell_descriptor(record, predictor, stats, bins)
            else:
                descriptor = _descriptor_array(record)
            idx, weights = _soft_weights(descriptor, centers, sigma=sigma)
            cache[key] = (idx, weights, cheap)
        return cache[key]

    def score(record: dict[str, Any]) -> float:
        idx, weights, cheap = prepared(record)
        cheap_quality = float(cheap["learned_quality"])
        prior_norm = float(cheap["prior_norm"])
        coarse_cell = str(cheap["coarse_cell"])
        old_cell = str(cheap["predicted_old_cell"])
        soft_missing_gain = float(np.sum(weights * np.maximum(0.0, 1.0 - soft_coverage[idx])))
        soft_quality_gain = float(np.sum(weights * np.maximum(0.0, cheap_quality - soft_quality[idx])))
        reference_gap = float(np.sum(weights * np.maximum(0.0, reference_quality[idx] - soft_quality[idx])))
        redundancy = float(np.sum(weights * soft_coverage[idx]))
        coarse_novelty = 1.0 if coarse_cell not in selected_coarse_cells else 0.0
        old_novelty = 1.0 if old_cell not in selected_old_cells else 0.0
        support_uncertainty = 1.0 / math.sqrt(1.0 + float(cheap.get("coarse_support", 0.0)))
        quality_floor_penalty = max(0.0, 0.33 - prior_norm)
        if mode == "soft_coverage_only":
            return soft_missing_gain + 0.18 * old_novelty + 0.10 * coarse_novelty - 0.18 * redundancy
        if mode == "soft_quality_only":
            return 1.10 * soft_quality_gain + 0.30 * cheap_quality - 0.26 * quality_floor_penalty
        if mode == "soft_no_learned":
            return (
                0.68 * soft_missing_gain
                + 0.72 * max(0.0, prior_norm - float(np.sum(weights * soft_quality[idx])))
                + 0.24 * old_novelty
                - 0.20 * redundancy
            )
        return (
            0.78 * soft_missing_gain
            + 0.92 * soft_quality_gain
            + 0.30 * reference_gap
            + 0.22 * support_uncertainty
            + 0.18 * old_novelty
            + 0.14 * coarse_novelty
            + 0.16 * cheap_quality
            - 0.26 * redundancy
            - 0.42 * quality_floor_penalty
        )

    while remaining and len(selected) < budget:
        best = max(remaining, key=score)
        remaining.remove(best)
        selected.append(best)
        idx, weights, cheap = prepared(best)
        cheap_quality = float(cheap["learned_quality"])
        soft_coverage[idx] = np.maximum(soft_coverage[idx], weights)
        soft_quality[idx] = np.maximum(soft_quality[idx], weights * cheap_quality)
        selected_old_cells.add(str(cheap["predicted_old_cell"]))
        selected_coarse_cells.add(str(cheap["coarse_cell"]))
    return selected


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row if key != "selected_ids"})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: value for key, value in row.items() if key in fields})


def _decision(aggregate: list[dict[str, Any]]) -> dict[str, Any]:
    by_policy = {str(row.get("policy")): row for row in aggregate}
    deployable_names = [
        "shadow_patch136_predicted_soft_archive",
        "shadow_patch136_predicted_soft_coverage_only",
    ]
    deployable_rows = [by_policy[name] for name in deployable_names if name in by_policy]
    if not deployable_rows:
        return {"passes_guard": False, "reason": "deployable_soft_policy_missing"}
    best_deployable = min(deployable_rows, key=lambda row: float(row.get("regret_qd_observable_mean", 999.0)))
    soft = best_deployable
    random_row = by_policy.get("shadow_random") or {}
    actual_random = by_policy.get("actual_random") or {}
    patch135 = by_policy.get("shadow_patch134_guarded") or {}
    soft_regret = float(soft.get("regret_qd_observable_mean", 999.0))
    random_regret = float(random_row.get("regret_qd_observable_mean", -999.0))
    actual_random_regret = float(actual_random.get("regret_qd_observable_mean", -999.0))
    patch135_regret = float(patch135.get("regret_qd_observable_mean", 999.0))
    entropy = float(soft.get("descriptor_entropy_norm_mean", 0.0))
    random_entropy = float(random_row.get("descriptor_entropy_norm_mean", 0.0))
    wins = []
    losses = []
    for name in [
        "shadow_random",
        "actual_random",
        "shadow_patch134_guarded",
        "shadow_patch136_realized_soft_archive",
        "shadow_patch136_realized_soft_coverage_only",
        "shadow_patch136_predicted_soft_archive",
        "shadow_patch136_predicted_soft_coverage_only",
        "shadow_patch136_soft_quality_only",
        "shadow_patch136_soft_no_learned",
    ]:
        row = by_policy.get(name)
        if not row:
            continue
        if soft_regret < float(row.get("regret_qd_observable_mean", 999.0)):
            wins.append(name)
        else:
            losses.append(name)
    passes = bool(
        soft_regret < random_regret
        and soft_regret < patch135_regret
        and soft_regret <= actual_random_regret
        and entropy >= 0.95 * random_entropy
    )
    return {
        "passes_guard": passes,
        "best_deployable_soft_policy": soft.get("policy"),
        "soft_regret_qd_observable_mean": soft_regret,
        "shadow_random_regret_qd_observable_mean": random_regret,
        "actual_random_regret_qd_observable_mean": actual_random_regret,
        "patch135_guarded_regret_qd_observable_mean": patch135_regret,
        "soft_descriptor_entropy_norm_mean": entropy,
        "shadow_random_descriptor_entropy_norm_mean": random_entropy,
        "wins_against": wins,
        "losses_or_ties_against": losses,
        "realized_soft_upper_bound_regret": float(
            (by_policy.get("shadow_patch136_realized_soft_coverage_only") or {}).get(
                "regret_qd_observable_mean", 999.0
            )
        ),
        "recommended_next_step": (
            "run a small online official-driver deployable soft-coverage probe"
            if passes
            else "keep soft archive as a shadow diagnostic; repair deployable descriptor prediction before any archive change"
        ),
    }


def _fmt(row: dict[str, Any], field: str, precision: int = 4) -> str:
    return f"{float(row.get(field + '_mean', 0.0)):.{precision}f} +/- {float(row.get(field + '_std', 0.0)):.{precision}f}"


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Patch136 Soft Archive Shadow Diagnostic",
        "",
        "The official 4D archive remains unchanged. This is a retrospective acquisition shadow over already evaluated official-driver pools.",
        "",
        f"Selection budget: `{report['selection_budget']}`",
        f"Seeds: `{report['seeds']}`",
        f"Sigma: `{report['sigma']}`",
        f"Input records: `{report['record_count']}` from `{report['input_path_count']}` files",
        "",
        "## Aggregate",
        "",
        "| Policy | Rows | Cells | QD_H | Regret_QD obs | Coverage regret | Cell-quality regret | 4D entropy | Coarse entropy | Best likelihood | Mean likelihood |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(report["aggregate"], key=lambda item: float(item.get("regret_qd_observable_mean", 0.0))):
        lines.append(
            f"| {row['policy']} | {row['row_count']} | "
            f"{_fmt(row, 'archive_cells')} | {_fmt(row, 'qd_h_observable')} | "
            f"{_fmt(row, 'regret_qd_observable')} | {_fmt(row, 'coverage_regret')} | "
            f"{_fmt(row, 'cell_quality_regret')} | {_fmt(row, 'descriptor_entropy_norm')} | "
            f"{_fmt(row, 'learned_coarse_entropy_norm')} | "
            f"{_fmt(row, 'best_official_likelihood', 6)} | {_fmt(row, 'mean_official_likelihood', 6)} |"
        )
    decision = report["decision"]
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"- Guard passed: `{decision.get('passes_guard')}`",
            f"- Best deployable soft policy: `{decision.get('best_deployable_soft_policy')}`",
            f"- Wins against: `{decision.get('wins_against')}`",
            f"- Losses/ties against: `{decision.get('losses_or_ties_against')}`",
            f"- Recommendation: {decision.get('recommended_next_step')}",
            "",
            "## Interpretation Guard",
            "",
            "- Realized-soft rows use already evaluated descriptors and should be read as upper-bound diagnostics.",
            "- Deployable-soft rows use Patch134 gene-predicted old-cell centers before seeing realized behavior.",
            "- A pass requires the best deployable soft policy to lower observable high-fidelity archive regret versus shadow random, actual random, and Patch135 guarded learned descriptors.",
            "- A pass also requires no archive-entropy collapse relative to shadow random.",
            "- This diagnostic does not change generation or the official 4D archive.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    input_patterns = args.input_glob or DEFAULT_INPUT_GLOBS
    paths = _expand_inputs(root, input_patterns)
    paths = [path for path in paths if args.include_component_runs or not _is_portfolio_component_path(path)]
    records = _load_records(root, paths, include_component_runs=bool(args.include_component_runs))
    records = [record for record in records if record.get("_seed") is not None]
    if not records:
        raise SystemExit("No candidate records found for Patch136 soft archive shadow.")

    predictor = Patch134GenePredictor(root / args.patch134_model)
    stats = _build_patch134_stats(read_jsonl(root / args.patch134_dataset), predictor)
    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_seed_run: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        seed = int(record["_seed"])
        by_seed[seed].append(record)
        by_seed_run[(seed, str(record["_algorithm"]), str(record["_run_dir"]))].append(record)

    rows: list[dict[str, Any]] = []
    for seed, seed_records in sorted(by_seed.items()):
        ideal_archive = _archive_from_records(seed_records, int(args.bins))
        budget = max(1, min(int(args.selection_budget), len(seed_records)))
        for (run_seed, algorithm, _run_dir), run_records in sorted(by_seed_run.items()):
            if run_seed != seed:
                continue
            selected = sorted(run_records, key=lambda item: int(item.get("_row_index", 0)))[:budget]
            rows.append(
                _audit_subset(
                    policy=f"actual_{algorithm}",
                    source="actual_run",
                    seed=seed,
                    repeat=None,
                    records=selected,
                    ideal_archive=ideal_archive,
                    bins=int(args.bins),
                    predictor=predictor,
                )
            )

        rows.append(
            _audit_subset(
                policy="shadow_patch134_guarded",
                source="cheap_selector",
                seed=seed,
                repeat=None,
                records=_sequential_selector(
                    seed_records,
                    budget,
                    predictor,
                    stats,
                    mode="patch134_guarded",
                    rng=random.Random(args.seed * 17 + seed),
                ),
                ideal_archive=ideal_archive,
                bins=int(args.bins),
                predictor=predictor,
            )
        )
        for mode, label, descriptor_source in [
            ("soft_archive", "shadow_patch136_realized_soft_archive", "realized"),
            ("soft_coverage_only", "shadow_patch136_realized_soft_coverage_only", "realized"),
            ("soft_archive", "shadow_patch136_predicted_soft_archive", "predicted_old_cell"),
            ("soft_coverage_only", "shadow_patch136_predicted_soft_coverage_only", "predicted_old_cell"),
            ("soft_quality_only", "shadow_patch136_soft_quality_only", "predicted_old_cell"),
            ("soft_no_learned", "shadow_patch136_soft_no_learned", "predicted_old_cell"),
        ]:
            rows.append(
                _audit_subset(
                    policy=label,
                    source="cheap_selector",
                    seed=seed,
                    repeat=None,
                    records=_soft_selector(
                        seed_records,
                        budget,
                        predictor,
                        stats,
                        bins=int(args.bins),
                        sigma=float(args.sigma),
                        mode=mode,
                        descriptor_source=descriptor_source,
                        rng=random.Random(args.seed * 1009 + seed * 53 + len(label)),
                    ),
                    ideal_archive=ideal_archive,
                    bins=int(args.bins),
                    predictor=predictor,
                )
            )
        rows.append(
            _audit_subset(
                policy="shadow_actual_pvoi_oracle",
                source="oracle_upper_bound",
                seed=seed,
                repeat=None,
                records=_actual_pvoi_oracle(seed_records, budget, int(args.bins)),
                ideal_archive=ideal_archive,
                bins=int(args.bins),
                predictor=predictor,
            )
        )
        for repeat in range(max(1, int(args.random_repeats))):
            local_rng = random.Random(args.seed * 2003 + seed * 101 + repeat)
            shuffled = list(seed_records)
            local_rng.shuffle(shuffled)
            rows.append(
                _audit_subset(
                    policy="shadow_random",
                    source="cheap_selector",
                    seed=seed,
                    repeat=repeat,
                    records=shuffled[:budget],
                    ideal_archive=ideal_archive,
                    bins=int(args.bins),
                    predictor=predictor,
                )
            )

    aggregate = _aggregate(rows)
    report = {
        "schema": "md_qd_swarm_patch136_soft_archive_shadow_v1",
        "input_globs": input_patterns,
        "input_path_count": len(paths),
        "record_count": len(records),
        "seeds": sorted(by_seed),
        "selection_budget": int(args.selection_budget),
        "bins": int(args.bins),
        "sigma": float(args.sigma),
        "rows": rows,
        "aggregate": aggregate,
        "decision": _decision(aggregate),
        "limits": [
            "Retrospective official-driver pool only; not an online optimizer run.",
            "Soft archive is an acquisition shadow; official 4D archive remains the evaluation archive.",
            "A pass only authorizes a small online probe, not archive replacement.",
        ],
    }
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "patch136_soft_archive_shadow.json", report)
    _write_csv(rows, output_dir / "patch136_shadow_rows.csv")
    _write_csv(aggregate, output_dir / "patch136_shadow_aggregate.csv")
    _write_markdown(report, output_dir / "patch136_soft_archive_shadow.md")
    print(json.dumps({"output_dir": str(output_dir), "rows": len(rows), "records": len(records)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
