"""Patch137 deployable descriptor-prediction repair shadow.

Patch136 showed a useful split: realized soft coverage is strong, but the
deployable predicted-soft selector fails because gene-predicted descriptor
landing is too noisy.  This patch tests a conservative repair without changing
the optimizer: for each held-out official-driver seed, train cheap
gene-to-realized-descriptor predictors on the other seeds, then use the
predicted descriptor for the same soft-coverage selector.

The audit is leakage-controlled at the seed level.  High-fidelity outcomes and
realized descriptors from the held-out seed are used only for scoring.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import warnings
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.feature_extraction import DictVectorizer

from mdqd.io import read_jsonl, write_json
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
    _safe_float,
    _sequential_selector,
    _stable_key,
)
from scripts.analyze_soft_archive_shadow_patch136 import (
    _cell_centers,
    _decision as _patch136_decision,
    _soft_selector,
    _soft_weights,
)
from scripts.build_learned_descriptor_dataset import feature_dict


DEFAULT_OUTPUT_DIR = "paper_notes/patch137_descriptor_prediction_repair_shadow_b36"
warnings.filterwarnings(
    "ignore",
    message="`sklearn.utils.parallel.delayed` should be used with `sklearn.utils.parallel.Parallel`.*",
    category=UserWarning,
)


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
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--include-component-runs", action="store_true")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _cell_tuple(record: dict[str, Any], bins: int) -> tuple[int, int, int, int]:
    coords = []
    for value in _descriptor_values(record):
        coords.append(min(bins - 1, int(math.floor(max(0.0, min(1.0, float(value))) * bins))))
    return tuple(coords)  # type: ignore[return-value]


def _cell_label_from_tuple(cell: tuple[int, int, int, int]) -> str:
    return "_".join(str(int(item)) for item in cell)


def _old_cell_center(label: str, bins: int) -> np.ndarray:
    try:
        coords = [int(part) for part in str(label).split("_")[:4]]
        if len(coords) == 4 and all(0 <= coord < bins for coord in coords):
            return np.asarray([(coord + 0.5) / bins for coord in coords], dtype=np.float32)
    except ValueError:
        pass
    return np.full((4,), 0.5, dtype=np.float32)


def _record_features(
    record: dict[str, Any],
    predictor: Patch134GenePredictor,
    stats: dict[str, Any],
) -> dict[str, float]:
    values = record.get("values") or {}
    features = {f"gene.{key}": float(value) for key, value in feature_dict(values).items()}
    cheap = _cheap_features(record, predictor, stats)
    pred_center = _old_cell_center(str(cheap.get("predicted_old_cell", "")), bins=6)
    for key in [
        "patch134_score",
        "prior_norm",
        "coarse_mean",
        "old_mean",
        "coarse_support",
        "old_support",
        "learned_quality",
    ]:
        features[f"patch134.{key}"] = float(cheap.get(key, 0.0))
    for index, value in enumerate(pred_center):
        features[f"patch134.old_center_{index}"] = float(value)
    return features


class SeedHoldoutDescriptorPredictor:
    def __init__(
        self,
        train_records: list[dict[str, Any]],
        predictor: Patch134GenePredictor,
        stats: dict[str, Any],
        *,
        bins: int,
        seed: int,
    ) -> None:
        self.bins = bins
        self.predictor = predictor
        self.stats = stats
        self.vectorizer = DictVectorizer(sparse=False)
        x = self.vectorizer.fit_transform([_record_features(row, predictor, stats) for row in train_records])
        y_descriptor = np.asarray([_descriptor_values(row) for row in train_records], dtype=float)
        y_cells = np.asarray([_cell_tuple(row, bins) for row in train_records], dtype=int)
        self.regressor = ExtraTreesRegressor(
            n_estimators=220,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        )
        self.regressor.fit(x, y_descriptor)
        self.classifier = ExtraTreesClassifier(
            n_estimators=220,
            min_samples_leaf=2,
            random_state=seed + 17,
            n_jobs=-1,
        )
        self.classifier.fit(x, y_cells)
        self._x_cache: dict[str, np.ndarray] = {}
        self._regressed_cache: dict[str, np.ndarray] = {}
        self._classified_cache: dict[str, np.ndarray] = {}

    def _x(self, record: dict[str, Any]) -> np.ndarray:
        key = _stable_key(record)
        if key not in self._x_cache:
            self._x_cache[key] = self.vectorizer.transform([_record_features(record, self.predictor, self.stats)])
        return self._x_cache[key]

    def regressed_descriptor(self, record: dict[str, Any]) -> np.ndarray:
        key = _stable_key(record)
        if key not in self._regressed_cache:
            self._regressed_cache[key] = np.asarray(
                np.clip(self.regressor.predict(self._x(record))[0], 0.0, 1.0),
                dtype=np.float32,
            )
        return self._regressed_cache[key]

    def classified_descriptor(self, record: dict[str, Any]) -> np.ndarray:
        key = _stable_key(record)
        if key not in self._classified_cache:
            pred = self.classifier.predict(self._x(record))[0]
            self._classified_cache[key] = np.asarray(
                [(int(coord) + 0.5) / self.bins for coord in pred[:4]],
                dtype=np.float32,
            )
        return self._classified_cache[key]

    def hybrid_descriptor(self, record: dict[str, Any]) -> np.ndarray:
        regressed = self.regressed_descriptor(record)
        classified = self.classified_descriptor(record)
        return np.asarray(np.clip(0.62 * regressed + 0.38 * classified, 0.0, 1.0), dtype=np.float32)


def _prediction_metrics(
    records: list[dict[str, Any]],
    descriptor_fn: Any,
    bins: int,
) -> dict[str, Any]:
    if not records:
        return {
            "count": 0,
            "exact_cell_accuracy": 0.0,
            "neighbor_l1_le_1_accuracy": 0.0,
            "mean_l1_cell_distance": 0.0,
            "mean_descriptor_l1": 0.0,
        }
    true_cells = np.asarray([_cell_tuple(record, bins) for record in records], dtype=int)
    true_desc = np.asarray([_descriptor_values(record) for record in records], dtype=float)
    pred_desc = np.asarray([np.clip(descriptor_fn(record), 0.0, 1.0) for record in records], dtype=float)
    pred_cells = np.asarray(
        [[min(bins - 1, int(math.floor(float(value) * bins))) for value in row] for row in pred_desc],
        dtype=int,
    )
    delta = np.abs(true_cells - pred_cells)
    l1 = delta.sum(axis=1)
    return {
        "count": len(records),
        "exact_cell_accuracy": float((l1 == 0).mean()),
        "neighbor_l1_le_1_accuracy": float((l1 <= 1).mean()),
        "neighbor_l1_le_2_accuracy": float((l1 <= 2).mean()),
        "mean_l1_cell_distance": float(l1.mean()),
        "mean_descriptor_l1": float(np.abs(true_desc - pred_desc).sum(axis=1).mean()),
    }


def _soft_selector_with_descriptor_fn(
    records: list[dict[str, Any]],
    budget: int,
    predictor: Patch134GenePredictor,
    stats: dict[str, Any],
    *,
    bins: int,
    sigma: float,
    mode: str,
    descriptor_fn: Any,
    rng: random.Random,
) -> list[dict[str, Any]]:
    centers = _cell_centers(bins)
    remaining = list(records)
    rng.shuffle(remaining)
    selected: list[dict[str, Any]] = []
    soft_coverage = np.zeros((len(centers),), dtype=np.float32)
    selected_old_cells: set[str] = set()
    selected_coarse_cells: set[str] = set()
    cache: dict[int, tuple[np.ndarray, np.ndarray, dict[str, Any]]] = {}

    def prepared(record: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        key = id(record)
        if key not in cache:
            descriptor = np.asarray(np.clip(descriptor_fn(record), 0.0, 1.0), dtype=np.float32)
            idx, weights = _soft_weights(descriptor, centers, sigma=sigma)
            cheap = _cheap_features(record, predictor, stats)
            cache[key] = (idx, weights, cheap)
        return cache[key]

    def score(record: dict[str, Any]) -> float:
        idx, weights, cheap = prepared(record)
        old_cell = str(cheap["predicted_old_cell"])
        coarse_cell = str(cheap["coarse_cell"])
        prior_norm = float(cheap["prior_norm"])
        cheap_quality = float(cheap["learned_quality"])
        soft_missing_gain = float(np.sum(weights * np.maximum(0.0, 1.0 - soft_coverage[idx])))
        redundancy = float(np.sum(weights * soft_coverage[idx]))
        old_novelty = 1.0 if old_cell not in selected_old_cells else 0.0
        coarse_novelty = 1.0 if coarse_cell not in selected_coarse_cells else 0.0
        quality_floor_penalty = max(0.0, 0.33 - prior_norm)
        if mode == "coverage_only":
            return (
                soft_missing_gain
                + 0.20 * old_novelty
                + 0.12 * coarse_novelty
                + 0.05 * cheap_quality
                - 0.18 * redundancy
                - 0.12 * quality_floor_penalty
            )
        return (
            0.88 * soft_missing_gain
            + 0.22 * old_novelty
            + 0.16 * coarse_novelty
            + 0.20 * cheap_quality
            + 0.08 / math.sqrt(1.0 + float(cheap.get("coarse_support", 0.0)))
            - 0.24 * redundancy
            - 0.20 * quality_floor_penalty
        )

    while remaining and len(selected) < budget:
        best = max(remaining, key=score)
        remaining.remove(best)
        selected.append(best)
        idx, weights, cheap = prepared(best)
        soft_coverage[idx] = np.maximum(soft_coverage[idx], weights)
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


def _summary_by_model(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["model"])].append(row)
    out: list[dict[str, Any]] = []
    for model, model_rows in sorted(grouped.items()):
        payload: dict[str, Any] = {"model": model, "seed_count": len(model_rows)}
        for key in [
            "exact_cell_accuracy",
            "neighbor_l1_le_1_accuracy",
            "neighbor_l1_le_2_accuracy",
            "mean_l1_cell_distance",
            "mean_descriptor_l1",
        ]:
            values = [float(row[key]) for row in model_rows]
            payload[f"{key}_mean"] = mean(values) if values else 0.0
            payload[f"{key}_std"] = stdev(values) if len(values) > 1 else 0.0
        out.append(payload)
    out.sort(key=lambda row: (float(row["neighbor_l1_le_1_accuracy_mean"]), -float(row["mean_l1_cell_distance_mean"])), reverse=True)
    return out


def _decision(aggregate: list[dict[str, Any]], prediction_summary: list[dict[str, Any]]) -> dict[str, Any]:
    by_policy = {str(row.get("policy")): row for row in aggregate}
    candidate_names = [
        "shadow_patch137_regressor_soft_coverage",
        "shadow_patch137_classifier_soft_coverage",
        "shadow_patch137_hybrid_soft_coverage",
        "shadow_patch137_hybrid_soft_archive",
    ]
    candidate_rows = [by_policy[name] for name in candidate_names if name in by_policy]
    if not candidate_rows:
        return {"passes_guard": False, "reason": "patch137_policy_missing"}
    best = min(candidate_rows, key=lambda row: float(row.get("regret_qd_observable_mean", 999.0)))
    shadow_random = by_policy.get("shadow_random") or {}
    actual_random = by_policy.get("actual_random") or {}
    patch135 = by_policy.get("shadow_patch134_guarded") or {}
    patch136 = by_policy.get("shadow_patch136_predicted_soft_coverage_only") or {}
    best_regret = float(best.get("regret_qd_observable_mean", 999.0))
    best_entropy = float(best.get("descriptor_entropy_norm_mean", 0.0))
    shadow_random_regret = float(shadow_random.get("regret_qd_observable_mean", -999.0))
    actual_random_regret = float(actual_random.get("regret_qd_observable_mean", -999.0))
    patch135_regret = float(patch135.get("regret_qd_observable_mean", -999.0))
    patch136_regret = float(patch136.get("regret_qd_observable_mean", -999.0))
    random_entropy = float(shadow_random.get("descriptor_entropy_norm_mean", 0.0))
    pred_best = prediction_summary[0] if prediction_summary else {}
    prediction_ok = (
        float(pred_best.get("neighbor_l1_le_1_accuracy_mean", 0.0)) >= 0.20
        and float(pred_best.get("mean_l1_cell_distance_mean", 999.0)) < 4.0
    )
    passes_guard = (
        best_regret < shadow_random_regret
        and best_regret <= actual_random_regret
        and best_regret < patch135_regret
        and best_regret < patch136_regret
        and best_entropy >= random_entropy - 0.03
        and prediction_ok
    )
    losses = []
    wins = []
    for name in ["shadow_random", "actual_random", "shadow_patch134_guarded", "shadow_patch136_predicted_soft_coverage_only"]:
        row = by_policy.get(name)
        if not row:
            continue
        if best_regret < float(row.get("regret_qd_observable_mean", 999.0)):
            wins.append(name)
        else:
            losses.append(name)
    return {
        "passes_guard": bool(passes_guard),
        "best_policy": best.get("policy"),
        "best_regret_qd_observable_mean": best_regret,
        "best_descriptor_entropy_norm_mean": best_entropy,
        "shadow_random_regret_qd_observable_mean": shadow_random_regret,
        "actual_random_regret_qd_observable_mean": actual_random_regret,
        "patch135_guarded_regret_qd_observable_mean": patch135_regret,
        "patch136_predicted_soft_regret_qd_observable_mean": patch136_regret,
        "prediction_ok": bool(prediction_ok),
        "best_prediction_model": pred_best.get("model"),
        "wins_against": wins,
        "losses_or_ties_against": losses,
        "recommended_next_step": (
            "authorize a small online official-driver descriptor-prediction repair probe"
            if passes_guard
            else "do not adopt predicted soft archive; move to inverse proposal generation or collect more trajectory-backed landing data"
        ),
    }


def _fmt(row: dict[str, Any], field: str, precision: int = 4) -> str:
    mean_value = float(row.get(f"{field}_mean", row.get(field, 0.0)))
    std_value = float(row.get(f"{field}_std", 0.0))
    return f"{mean_value:.{precision}f} +/- {std_value:.{precision}f}"


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Patch137 Descriptor Prediction Repair Shadow",
        "",
        "The official 4D archive remains unchanged. Each seed is held out while descriptor predictors are trained on the other seeds.",
        "",
        f"Selection budget: `{report['selection_budget']}`",
        f"Seeds: `{report['seeds']}`",
        f"Input records: `{report['record_count']}` from `{report['input_path_count']}` files",
        "",
        "## Prediction Summary",
        "",
        "| Model | L1<=1 acc | L1<=2 acc | Mean L1 cell distance | Mean descriptor L1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in report["prediction_summary"]:
        lines.append(
            f"| {row['model']} | {_fmt(row, 'neighbor_l1_le_1_accuracy')} | "
            f"{_fmt(row, 'neighbor_l1_le_2_accuracy')} | {_fmt(row, 'mean_l1_cell_distance')} | "
            f"{_fmt(row, 'mean_descriptor_l1')} |"
        )
    lines.extend(["", "## Aggregate", ""])
    lines.append(
        "| Policy | Cells | QD_H | Regret_QD obs | Coverage regret | Cell-quality regret | 4D entropy | Coarse entropy |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in sorted(report["aggregate"], key=lambda item: float(item.get("regret_qd_observable_mean", 0.0))):
        lines.append(
            f"| {row['policy']} | {_fmt(row, 'archive_cells')} | {_fmt(row, 'qd_h_observable')} | "
            f"{_fmt(row, 'regret_qd_observable')} | {_fmt(row, 'coverage_regret')} | "
            f"{_fmt(row, 'cell_quality_regret')} | {_fmt(row, 'descriptor_entropy_norm')} | "
            f"{_fmt(row, 'learned_coarse_entropy_norm')} |"
        )
    decision = report["decision"]
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"- Guard passed: `{decision.get('passes_guard')}`",
            f"- Best policy: `{decision.get('best_policy')}`",
            f"- Prediction ok: `{decision.get('prediction_ok')}` via `{decision.get('best_prediction_model')}`",
            f"- Wins against: `{decision.get('wins_against')}`",
            f"- Losses/ties against: `{decision.get('losses_or_ties_against')}`",
            f"- Recommendation: {decision.get('recommended_next_step')}",
            "",
            "## Interpretation Guard",
            "",
            "- This is a seed-held-out shadow, not an online optimizer run.",
            "- Held-out seed descriptors and official outcomes are used only for scoring.",
            "- A pass requires better observable high-fidelity archive regret than shadow random, actual random, Patch135, and Patch136 predicted-soft without entropy collapse.",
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
        raise SystemExit("No candidate records found for Patch137 descriptor prediction repair.")

    predictor = Patch134GenePredictor(root / args.patch134_model)
    stats = _build_patch134_stats(read_jsonl(root / args.patch134_dataset), predictor)
    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_seed_run: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        seed = int(record["_seed"])
        by_seed[seed].append(record)
        by_seed_run[(seed, str(record["_algorithm"]), str(record["_run_dir"]))].append(record)

    rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for seed, seed_records in sorted(by_seed.items()):
        train_records = [record for other_seed, seed_rows in by_seed.items() if other_seed != seed for record in seed_rows]
        holdout_model = SeedHoldoutDescriptorPredictor(
            train_records,
            predictor,
            stats,
            bins=int(args.bins),
            seed=int(args.seed) * 100 + seed,
        )
        descriptor_fns = {
            "patch134_old_cell": lambda record: _old_cell_center(
                str(_cheap_features(record, predictor, stats).get("predicted_old_cell", "")),
                int(args.bins),
            ),
            "extra_trees_regressor": holdout_model.regressed_descriptor,
            "extra_trees_classifier": holdout_model.classified_descriptor,
            "extra_trees_hybrid": holdout_model.hybrid_descriptor,
        }
        for model_name, descriptor_fn in descriptor_fns.items():
            metrics = _prediction_metrics(seed_records, descriptor_fn, int(args.bins))
            prediction_rows.append({"seed": seed, "model": model_name, **metrics})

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
        rows.append(
            _audit_subset(
                policy="shadow_patch136_predicted_soft_coverage_only",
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
                    mode="soft_coverage_only",
                    descriptor_source="predicted_old_cell",
                    rng=random.Random(args.seed * 1009 + seed * 53),
                ),
                ideal_archive=ideal_archive,
                bins=int(args.bins),
                predictor=predictor,
            )
        )
        for label, mode, descriptor_fn in [
            ("shadow_patch137_regressor_soft_coverage", "coverage_only", holdout_model.regressed_descriptor),
            ("shadow_patch137_classifier_soft_coverage", "coverage_only", holdout_model.classified_descriptor),
            ("shadow_patch137_hybrid_soft_coverage", "coverage_only", holdout_model.hybrid_descriptor),
            ("shadow_patch137_hybrid_soft_archive", "archive", holdout_model.hybrid_descriptor),
        ]:
            rows.append(
                _audit_subset(
                    policy=label,
                    source="seed_holdout_descriptor_predictor",
                    seed=seed,
                    repeat=None,
                    records=_soft_selector_with_descriptor_fn(
                        seed_records,
                        budget,
                        predictor,
                        stats,
                        bins=int(args.bins),
                        sigma=float(args.sigma),
                        mode=mode,
                        descriptor_fn=descriptor_fn,
                        rng=random.Random(args.seed * 2027 + seed * 97 + len(label)),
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
    prediction_summary = _summary_by_model(prediction_rows)
    report = {
        "schema": "md_qd_swarm_patch137_descriptor_prediction_repair_shadow_v1",
        "input_globs": input_patterns,
        "input_path_count": len(paths),
        "record_count": len(records),
        "seeds": sorted(by_seed),
        "selection_budget": int(args.selection_budget),
        "bins": int(args.bins),
        "sigma": float(args.sigma),
        "rows": rows,
        "prediction_rows": prediction_rows,
        "prediction_summary": prediction_summary,
        "aggregate": aggregate,
        "decision": _decision(aggregate, prediction_summary),
        "limits": [
            "Retrospective official-driver pool only; not an online optimizer run.",
            "Seed-held-out descriptor prediction is deployable-style but still uses previously collected official-driver pools.",
            "A pass authorizes only a small online probe, not archive replacement.",
        ],
    }
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "patch137_descriptor_prediction_repair_shadow.json", report)
    _write_csv(rows, output_dir / "patch137_shadow_rows.csv")
    _write_csv(aggregate, output_dir / "patch137_shadow_aggregate.csv")
    _write_csv(prediction_rows, output_dir / "patch137_prediction_rows.csv")
    _write_csv(prediction_summary, output_dir / "patch137_prediction_summary.csv")
    _write_markdown(report, output_dir / "patch137_descriptor_prediction_repair_shadow.md")
    print(json.dumps({"output_dir": str(output_dir), "rows": len(rows), "records": len(records)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
