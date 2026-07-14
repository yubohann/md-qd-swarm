"""Patch167 learned inverse descriptor-landing audit.

This script tests whether a target descriptor can be mapped back to a candidate
gene that actually lands near the requested descriptor after re-evaluation.  It
is deliberately an audit, not a new default algorithm: generation is allowed to
advance only if held-out landing, QD, and regret-style signals improve against
simple controls.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.neighbors import NearestNeighbors

from envs.mission_spec import MissionSpec
from envs.public_adapters.cf2x_formation_adapter import evaluate as evaluate_cf2x
from envs.public_adapters.vmas_adapter import evaluate as evaluate_vmas
from mdqd.archive import QDArchive
from mdqd.candidate import Candidate
from mdqd.descriptors import Descriptor, extract_descriptor
from mdqd.io import append_jsonl, load_experiment_config, load_structured_config, write_json
from mdqd.metrics import compute_quality, constraint_report, objective_vector
from mdqd.search_space import SearchSpace, Variable


DEFAULT_CF2X_GLOBS = [
    "results/patch164_cf2x*_b72_s*/evaluations.jsonl",
    "results/patch165_cf2x*_b36_s*/evaluations.jsonl",
    "results/patch158*_cf2x*_b36_s*/evaluations.jsonl",
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/algorithms/md_qd_swarm_cf2x_formation.yaml")
    parser.add_argument("--input-glob", action="append", default=None)
    parser.add_argument("--output-dir", default="paper_notes/patch167_learned_inverse_landing")
    parser.add_argument("--results-dir", default="results/patch167_learned_inverse_landing")
    parser.add_argument("--evaluator", choices=["cf2x_formation", "vmas"], default="cf2x_formation")
    parser.add_argument("--fidelity", default="F1_short_rollout")
    parser.add_argument("--bins", type=int, default=6)
    parser.add_argument("--seed", type=int, default=166)
    parser.add_argument("--targets-per-seed", type=int, default=18)
    parser.add_argument("--max-train-rows", type=int, default=0)
    parser.add_argument("--max-folds", type=int, default=3)
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def expand_inputs(root: Path, patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(Path(item) for item in glob.glob(str(root / pattern), recursive=True))
    return sorted(set(path for path in paths if path.exists()))


def parse_seed(path: Path) -> str:
    match = re.search(r"_s(\d+)(?:\\|/|$)", str(path.parent))
    if match:
        return match.group(1)
    match = re.search(r"_s(\d+)", path.parent.name)
    return match.group(1) if match else "unknown"


def descriptor_cell(values: list[float] | tuple[float, ...], bins: int) -> tuple[int, ...]:
    cell = []
    for value in values:
        clipped = max(0.0, min(1.0, float(value)))
        cell.append(min(bins - 1, int(math.floor(clipped * bins))))
    return tuple(cell)


def cell_id(cell: tuple[int, ...]) -> str:
    return "_".join(str(item) for item in cell)


def stable_key(values: dict[str, Any], descriptor: list[float], quality: float) -> str:
    payload = {"values": values, "descriptor": [round(float(item), 6) for item in descriptor], "quality": round(quality, 6)}
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def load_rows(root: Path, patterns: list[str], *, max_rows: int) -> tuple[list[dict[str, Any]], list[Path], dict[str, Any]]:
    paths = expand_inputs(root, patterns)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    duplicates = 0
    for path in paths:
        seed = parse_seed(path)
        for record in read_jsonl(path):
            values = record.get("values") or {}
            descriptor = (record.get("descriptor") or {}).get("values") or []
            if not values or len(descriptor) != 4:
                continue
            quality = float(record.get("quality", 0.0))
            key = stable_key(values, descriptor, quality)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            rows.append(
                {
                    "path": str(path),
                    "run_dir": path.parent.name,
                    "seed": seed,
                    "values": dict(values),
                    "descriptor": [float(item) for item in descriptor],
                    "cell": descriptor_cell(descriptor, 6),
                    "quality": quality,
                    "source": str(record.get("source", "")),
                }
            )
            if max_rows and len(rows) >= max_rows:
                break
        if max_rows and len(rows) >= max_rows:
            break
    summary = {
        "input_path_count": len(paths),
        "kept_rows": len(rows),
        "duplicate_rows_skipped": duplicates,
        "seed_counts": dict(Counter(row["seed"] for row in rows).most_common()),
    }
    return rows, paths, summary


def load_missions(root: Path, config: dict[str, Any]) -> list[MissionSpec]:
    missions: list[MissionSpec] = []
    for item in config.get("missions", []):
        mission_path = root / str(item)
        missions.append(MissionSpec.from_dict(load_structured_config(mission_path)))
    if not missions:
        raise ValueError("config has no missions")
    return missions


def numeric_variables(space: SearchSpace) -> list[Variable]:
    return [var for var in space.variables if var.choices is None and var.bounds is not None]


def categorical_variables(space: SearchSpace) -> list[Variable]:
    return [var for var in space.variables if var.choices is not None]


def normalize_numeric(var: Variable, value: Any) -> float:
    assert var.bounds is not None
    lo, hi = var.bounds
    if hi <= lo:
        return 0.0
    return max(0.0, min(1.0, (float(value) - lo) / (hi - lo)))


def denormalize_numeric(var: Variable, value: float) -> Any:
    assert var.bounds is not None
    lo, hi = var.bounds
    raw = lo + max(0.0, min(1.0, float(value))) * (hi - lo)
    return var.repair(raw)


def descriptor_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([row["descriptor"] for row in rows], dtype=float)


def numeric_matrix(rows: list[dict[str, Any]], variables: list[Variable]) -> np.ndarray:
    return np.asarray(
        [[normalize_numeric(var, row["values"].get(var.name, var.default)) for var in variables] for row in rows],
        dtype=float,
    )


class InverseModel:
    def __init__(self, *, name: str, space: SearchSpace, train_rows: list[dict[str, Any]], seed: int) -> None:
        self.name = name
        self.space = space
        self.train_rows = train_rows
        self.seed = seed
        self.num_vars = numeric_variables(space)
        self.cat_vars = categorical_variables(space)
        self.x_desc = descriptor_matrix(train_rows)
        self.y_num = numeric_matrix(train_rows, self.num_vars)
        self.quality = np.asarray([float(row["quality"]) for row in train_rows], dtype=float)
        self.nn: NearestNeighbors | None = None
        self.regressor: ExtraTreesRegressor | None = None
        self.classifiers: dict[str, ExtraTreesClassifier] = {}
        self.k = 1
        self.weighting = "uniform"
        self._fit()

    def _fit(self) -> None:
        if self.name.startswith("knn"):
            parts = self.name.split("_")
            self.k = int(parts[0].replace("knn", ""))
            self.weighting = parts[1] if len(parts) > 1 else "uniform"
            self.nn = NearestNeighbors(n_neighbors=min(self.k, len(self.train_rows)), metric="euclidean")
            self.nn.fit(self.x_desc)
            return
        if self.name == "extratrees64":
            n_estimators, min_leaf = 64, 1
        elif self.name == "extratrees160_leaf3":
            n_estimators, min_leaf = 160, 3
        else:
            raise ValueError(f"unknown inverse model: {self.name}")
        self.regressor = ExtraTreesRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=min_leaf,
            random_state=self.seed,
        )
        self.regressor.fit(self.x_desc, self.y_num)
        for var in self.cat_vars:
            choices = list(var.choices or ())
            y = np.asarray([choices.index(row["values"].get(var.name, var.default)) for row in self.train_rows], dtype=int)
            clf = ExtraTreesClassifier(
                n_estimators=n_estimators,
                min_samples_leaf=min_leaf,
                random_state=self.seed + len(self.classifiers) + 11,
            )
            clf.fit(self.x_desc, y)
            self.classifiers[var.name] = clf

    def propose(self, target: np.ndarray) -> dict[str, Any]:
        if self.nn is not None:
            distances, indices = self.nn.kneighbors(target.reshape(1, -1), return_distance=True)
            idx = indices[0]
            dist = distances[0]
            if self.weighting == "distance":
                weights = 1.0 / np.maximum(dist, 1e-6)
            elif self.weighting == "quality":
                local_q = self.quality[idx]
                weights = np.maximum(local_q - local_q.min() + 1e-3, 1e-3)
            else:
                weights = np.ones_like(dist)
            weights = weights / max(float(weights.sum()), 1e-12)
            values: dict[str, Any] = {}
            for col, var in enumerate(self.num_vars):
                values[var.name] = denormalize_numeric(var, float(np.dot(weights, self.y_num[idx, col])))
            for var in self.cat_vars:
                vote: defaultdict[Any, float] = defaultdict(float)
                for weight, row_idx in zip(weights, idx):
                    vote[self.train_rows[int(row_idx)]["values"].get(var.name, var.default)] += float(weight)
                values[var.name] = max(vote.items(), key=lambda item: item[1])[0]
            return self.space.repair(values)

        assert self.regressor is not None
        pred = np.asarray(self.regressor.predict(target.reshape(1, -1))[0], dtype=float)
        values = {}
        for col, var in enumerate(self.num_vars):
            values[var.name] = denormalize_numeric(var, float(pred[col]))
        for var in self.cat_vars:
            clf = self.classifiers[var.name]
            pred_idx = int(clf.predict(target.reshape(1, -1))[0])
            choices = list(var.choices or ())
            values[var.name] = choices[max(0, min(len(choices) - 1, pred_idx))]
        return self.space.repair(values)


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(values), dtype=float)
    return ranks


def spearman_by_dim(targets: np.ndarray, realized: np.ndarray) -> list[float]:
    out: list[float] = []
    for dim in range(targets.shape[1]):
        a = rankdata(targets[:, dim])
        b = rankdata(realized[:, dim])
        if float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
            out.append(0.0)
        else:
            out.append(float(np.corrcoef(a, b)[0, 1]))
    return out


def evaluate_values(
    *,
    evaluator: str,
    missions: list[MissionSpec],
    candidate_id: str,
    values: dict[str, Any],
    fidelity: str,
) -> tuple[dict[str, float], Descriptor, float, dict[str, Any]]:
    aggregate: dict[str, float] = {}
    for mission in missions:
        if evaluator == "cf2x_formation":
            metrics = evaluate_cf2x(mission, candidate_id, values, fidelity=fidelity)
        elif evaluator == "vmas":
            metrics = evaluate_vmas(mission, candidate_id, values, fidelity=fidelity)
        else:
            raise ValueError(f"unsupported evaluator: {evaluator}")
        for key, value in metrics.items():
            aggregate[key] = aggregate.get(key, 0.0) + float(value)
    aggregate = {key: value / len(missions) for key, value in aggregate.items()}
    descriptor = extract_descriptor(aggregate)
    quality = compute_quality(aggregate)
    constraint = constraint_report(aggregate, max_violation=0.18)
    return aggregate, descriptor, quality, constraint


def summarize_records(records: list[dict[str, Any]], bins: int) -> dict[str, Any]:
    by_model: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_model[str(record["model"])].append(record)
    summary: dict[str, Any] = {}
    for model, rows in sorted(by_model.items()):
        targets = np.asarray([row["target_descriptor"] for row in rows], dtype=float)
        realized = np.asarray([row["realized_descriptor"] for row in rows], dtype=float)
        target_cells = [tuple(row["target_cell"]) for row in rows]
        realized_cells = [tuple(row["realized_cell"]) for row in rows]
        delta = np.asarray(
            [[abs(a - b) for a, b in zip(target, realized)] for target, realized in zip(target_cells, realized_cells)],
            dtype=float,
        )
        l1 = delta.sum(axis=1)
        l2 = np.linalg.norm(targets - realized, axis=1)
        archive = QDArchive(bins=bins)
        for row in rows:
            descriptor = Descriptor(
                names=("formation_compactness", "search_dispersion", "communication_load", "path_aggressiveness"),
                values=tuple(float(item) for item in row["realized_descriptor"]),
            )
            archive.update(
                descriptor=descriptor,
                quality=float(row["quality"]),
                record={
                    "candidate_id": row["candidate_id"],
                    "quality": row["quality"],
                    "descriptor": descriptor.to_dict(),
                    "metrics": row["metrics"],
                    "constraint_report": row["constraint_report"],
                },
            )
        spearman = spearman_by_dim(targets, realized)
        summary[model] = {
            "count": len(rows),
            "same_cell_hit": float(np.mean([a == b for a, b in zip(target_cells, realized_cells)])),
            "adjacent_l1_le_1_hit": float(np.mean(l1 <= 1)),
            "adjacent_l1_le_2_hit": float(np.mean(l1 <= 2)),
            "mean_cell_l1": float(np.mean(l1)),
            "mean_descriptor_l2": float(np.mean(l2)),
            "median_descriptor_l2": float(np.median(l2)),
            "mean_quality": float(np.mean([row["quality"] for row in rows])),
            "best_quality": float(np.max([row["quality"] for row in rows])),
            "archive_cell_count": int(archive.to_dict()["cell_count"]),
            "archive_qd_score": float(archive.to_dict()["qd_score"]),
            "target_realized_spearman_by_dim": spearman,
            "target_realized_spearman_mean": float(np.mean(spearman)),
        }
    return summary


def select_targets(rows: list[dict[str, Any]], count: int, rng: Random) -> list[dict[str, Any]]:
    if len(rows) <= count:
        return list(rows)
    # Prefer diverse descriptor cells before filling random remaining targets.
    by_cell: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_cell[cell_id(tuple(row["cell"]))].append(row)
    targets: list[dict[str, Any]] = []
    for _cell, cell_rows in sorted(by_cell.items()):
        targets.append(rng.choice(cell_rows))
        if len(targets) >= count:
            return targets
    remaining = [row for row in rows if row not in targets]
    rng.shuffle(remaining)
    return (targets + remaining)[:count]


def main() -> None:
    args = build_argparser().parse_args()
    root = project_root()
    config = load_experiment_config(root / args.config)
    space = SearchSpace.from_config(config)
    missions = load_missions(root, config)
    patterns = args.input_glob or DEFAULT_CF2X_GLOBS
    rows, paths, dataset_summary = load_rows(root, patterns, max_rows=args.max_train_rows)
    if len(rows) < 30:
        raise RuntimeError(f"not enough rows for inverse audit: {len(rows)}")

    rng = Random(args.seed)
    seeds = [seed for seed, count in Counter(row["seed"] for row in rows).most_common() if seed != "unknown" and count >= 10]
    seeds = seeds[: max(1, int(args.max_folds))]
    if not seeds:
        raise RuntimeError("no seed groups with enough data")

    model_names = [
        "random_control",
        "self_upper_bound",
        "knn1_uniform",
        "knn3_distance",
        "knn5_quality",
        "extratrees64",
        "extratrees160_leaf3",
    ]
    output_dir = root / args.output_dir
    results_dir = root / args.results_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    eval_records: list[dict[str, Any]] = []
    for fold_index, holdout_seed in enumerate(seeds, start=1):
        train_rows = [row for row in rows if row["seed"] != holdout_seed]
        heldout_rows = [row for row in rows if row["seed"] == holdout_seed]
        targets = select_targets(heldout_rows, args.targets_per_seed, rng)
        inverse_models = {
            name: InverseModel(name=name, space=space, train_rows=train_rows, seed=args.seed + fold_index)
            for name in model_names
            if name not in {"random_control", "self_upper_bound"}
        }
        for target_index, target_row in enumerate(targets):
            target = np.asarray(target_row["descriptor"], dtype=float)
            target_cell = descriptor_cell(target.tolist(), args.bins)
            for model_name in model_names:
                if model_name == "random_control":
                    values = space.sample(rng)
                elif model_name == "self_upper_bound":
                    values = space.repair(dict(target_row["values"]))
                else:
                    values = inverse_models[model_name].propose(target)
                candidate = Candidate.build(
                    values=values,
                    generation=fold_index,
                    source=f"patch166_{model_name}",
                    index=target_index,
                    target_descriptor=tuple(float(item) for item in target),
                )
                metrics, descriptor, quality, constraint = evaluate_values(
                    evaluator=args.evaluator,
                    missions=missions,
                    candidate_id=candidate.candidate_id,
                    values=values,
                    fidelity=args.fidelity,
                )
                realized = list(descriptor.values)
                record = {
                    "schema": "md_qd_swarm_patch167_inverse_landing_record_v1",
                    "fold": fold_index,
                    "holdout_seed": holdout_seed,
                    "model": model_name,
                    "candidate_id": candidate.candidate_id,
                    "source_target_run": target_row["run_dir"],
                    "target_descriptor": [float(item) for item in target],
                    "target_cell": list(target_cell),
                    "values": values,
                    "realized_descriptor": realized,
                    "realized_cell": list(descriptor_cell(realized, args.bins)),
                    "quality": quality,
                    "metrics": metrics,
                    "constraint_report": constraint,
                    "objective_vector": objective_vector(metrics),
                }
                eval_records.append(record)
                append_jsonl(results_dir / "evaluations.jsonl", record)

    summary = {
        "schema": "md_qd_swarm_patch167_inverse_landing_summary_v1",
        "evaluator": args.evaluator,
        "fidelity": args.fidelity,
        "bins": args.bins,
        "seed": args.seed,
        "targets_per_seed": args.targets_per_seed,
        "holdout_seeds": seeds,
        "input_patterns": patterns,
        "input_paths": [str(path.relative_to(root)) for path in paths],
        "dataset": dataset_summary,
        "model_summary": summarize_records(eval_records, args.bins),
    }
    write_json(results_dir / "run_summary.json", summary)
    write_json(output_dir / "patch167_learned_inverse_landing_summary.json", summary)

    lines = [
        "# Patch167 learned inverse landing audit",
        "",
        f"Evaluator: `{args.evaluator}`; fidelity: `{args.fidelity}`; bins: `{args.bins}`.",
        "",
        "This audit trains inverse descriptor-to-gene proposal models on all but one seed, then re-evaluates proposed genes against held-out target descriptors. It is a bounded tuning audit, not a default algorithm adoption.",
        "",
        "## Dataset",
        "",
        f"- Input paths: `{dataset_summary['input_path_count']}`",
        f"- Kept rows: `{dataset_summary['kept_rows']}`",
        f"- Duplicates skipped: `{dataset_summary['duplicate_rows_skipped']}`",
        f"- Holdout seeds: `{', '.join(seeds)}`",
        "",
        "## Landing summary",
        "",
        "| Model | same | adjacent L1<=1 | adjacent L1<=2 | L2 | Spearman | cells | QD | best quality |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model, item in sorted(summary["model_summary"].items(), key=lambda kv: kv[1]["mean_descriptor_l2"]):
        lines.append(
            "| {model} | {same:.4f} | {adj1:.4f} | {adj2:.4f} | {l2:.4f} | {rho:.4f} | {cells} | {qd:.4f} | {best:.4f} |".format(
                model=model,
                same=item["same_cell_hit"],
                adj1=item["adjacent_l1_le_1_hit"],
                adj2=item["adjacent_l1_le_2_hit"],
                l2=item["mean_descriptor_l2"],
                rho=item["target_realized_spearman_mean"],
                cells=item["archive_cell_count"],
                qd=item["archive_qd_score"],
                best=item["best_quality"],
            )
        )
    lines.extend(
        [
            "",
            "## Gate interpretation",
            "",
            "- Passing requires learned inverse models to materially beat `random_control` on landing and not collapse QD/cell coverage.",
            "- `self_upper_bound` is not deployable; it checks whether the evaluator itself can reproduce held-out target descriptors under new candidate ids.",
            "- If learned models improve L2/correlation but same/adjacent hits remain near zero, they are useful diagnostics but should not enter online generation.",
        ]
    )
    (output_dir / "patch167_learned_inverse_landing_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary["model_summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
