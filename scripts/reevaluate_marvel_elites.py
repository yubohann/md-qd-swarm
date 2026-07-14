"""Repeated raw re-evaluation for MARVEL matrix archive elites.

The normal MARVEL adapter seeds rollouts from candidate_id, which makes a
second call deterministic. This script keeps the candidate_id/map linkage fixed
but varies the rollout seed so archive elites are tested for seed robustness.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from envs.public_adapters.marvel_adapter import _add_marvel_metrics, _marvel_policy
from envs.public_adapters.simple_swarm_env import rollout_policy
from mdqd.archive import QDArchive
from mdqd.descriptors import extract_descriptor
from mdqd.io import write_json
from mdqd.metrics import compute_quality, constraint_report
from scripts.run_mdqd_search import load_missions


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True, help="MARVEL matrix summary JSON.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--max-elites-per-run",
        type=int,
        default=0,
        help="0 means use every archive elite; otherwise keep top-N by archive quality per run.",
    )
    parser.add_argument("--seed", type=int, default=230625)
    return parser


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _stable_seed(*parts: object) -> int:
    raw = "::".join(str(part) for part in parts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) % (2**32)


def _eval_values(record: dict[str, Any]) -> dict[str, Any]:
    values = dict(record.get("values") or {})
    target = record.get("target_descriptor")
    if target is not None:
        values["policy_descriptor_target"] = [float(item) for item in target[:4]]
        values["policy_executor_mode"] = "descriptor_conditioned_local"
    return values


def _run_raw_repeat(
    *,
    record: dict[str, Any],
    run_config: dict[str, Any],
    repeat: int,
    base_seed: int,
) -> dict[str, Any]:
    missions = load_missions(run_config, None)
    values = _eval_values(record)
    fidelity = str(record.get("fidelity") or run_config.get("fidelity", {}).get("initial", "F1_short_rollout"))
    aggregate: dict[str, float] = {}
    candidate_id = str(record["candidate_id"])
    per_mission: list[dict[str, Any]] = []
    for mission in missions:
        raw_seed = _stable_seed(base_seed, candidate_id, mission.mission_id, repeat)
        result = rollout_policy(
            mission,
            _marvel_policy(values, mission),
            seed=raw_seed,
            horizon=min(180, mission.time_limit),
            communication_values=values,
        )
        metrics = _add_marvel_metrics(
            result.metrics,
            mission,
            values,
            fidelity=fidelity,
            candidate_id=candidate_id,
        )
        per_mission.append({"mission_id": mission.mission_id, "metrics": metrics})
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                aggregate[key] = aggregate.get(key, 0.0) + float(value)
    aggregate = {key: value / len(missions) for key, value in aggregate.items()}
    descriptor = extract_descriptor(aggregate)
    quality = compute_quality(aggregate)
    constraints = constraint_report(
        aggregate,
        max_violation=float(run_config.get("constraints", {}).get("max_violation", 0.15)),
    )
    return {
        "candidate_id": candidate_id,
        "repeat": int(repeat),
        "quality": float(quality),
        "descriptor": descriptor.to_dict(),
        "metrics": aggregate,
        "constraint_report": constraints,
        "per_mission": per_mission,
    }


def _cell_id(values: list[float], bins: int) -> str:
    coords = [str(int(max(0, min(bins - 1, float(value) * bins)))) for value in values]
    return "_".join(coords)


def _select_elites(run_dir: Path, max_elites: int) -> list[dict[str, Any]]:
    archive = _read_json(run_dir / "archive.json")
    records = {row["candidate_id"]: row for row in _read_jsonl(run_dir / "evaluations.jsonl")}
    elites: list[dict[str, Any]] = []
    for cell in archive.get("cells", []):
        candidate_id = str(cell.get("candidate_id"))
        record = records.get(candidate_id)
        if record is None:
            continue
        enriched = dict(record)
        enriched["archive_cell_id"] = cell.get("cell_id")
        enriched["archive_cell_quality"] = float(cell.get("quality", record.get("quality", 0.0)))
        elites.append(enriched)
    elites.sort(key=lambda row: float(row.get("archive_cell_quality", row.get("quality", 0.0))), reverse=True)
    if max_elites > 0:
        return elites[:max_elites]
    return elites


def _summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": float(mean(values)),
        "std": float(pstdev(values)) if len(values) > 1 else 0.0,
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _aggregate_candidate(
    *,
    source_record: dict[str, Any],
    repeats: list[dict[str, Any]],
    bins: int,
) -> dict[str, Any]:
    quality_values = [float(row["quality"]) for row in repeats]
    descriptor_values = [
        [float(item) for item in (row.get("descriptor") or {}).get("values", [])]
        for row in repeats
    ]
    dim = len(descriptor_values[0]) if descriptor_values else 4
    descriptor_mean = [
        float(mean([descriptor[index] for descriptor in descriptor_values])) if descriptor_values else 0.0
        for index in range(dim)
    ]
    descriptor_std = [
        float(pstdev([descriptor[index] for descriptor in descriptor_values])) if len(descriptor_values) > 1 else 0.0
        for index in range(dim)
    ]
    cells = [_cell_id(descriptor, bins) for descriptor in descriptor_values]
    original_desc = (source_record.get("descriptor") or {}).get("values") or [0.0] * dim
    original_cell = str(source_record.get("archive_cell_id") or _cell_id(original_desc, bins))
    return {
        "algorithm": source_record.get("algorithm"),
        "seed": source_record.get("seed"),
        "run_dir": source_record.get("run_dir"),
        "candidate_id": source_record["candidate_id"],
        "source": source_record.get("source"),
        "target_descriptor": source_record.get("target_descriptor"),
        "original_quality": float(source_record.get("quality", 0.0)),
        "original_cell_id": original_cell,
        "mean_quality": float(mean(quality_values)) if quality_values else 0.0,
        "std_quality": float(pstdev(quality_values)) if len(quality_values) > 1 else 0.0,
        "min_quality": float(min(quality_values)) if quality_values else 0.0,
        "descriptor_mean": descriptor_mean,
        "descriptor_std": descriptor_std,
        "mean_cell_id": _cell_id(descriptor_mean, bins),
        "cell_stability_rate": float(sum(cell == original_cell for cell in cells) / max(1, len(cells))),
        "repeat_cells": cells,
        "direct_executor_active": float(
            mean([float((row.get("metrics") or {}).get("marvel_direct_executor_active", 0.0)) for row in repeats])
        )
        if repeats
        else 0.0,
        "landing_error_mean": float(
            mean(
                [
                    float((row.get("metrics") or {}).get("marvel_target_landing_error", 0.0))
                    for row in repeats
                    if "marvel_target_landing_error" in (row.get("metrics") or {})
                ]
            )
        )
        if any("marvel_target_landing_error" in (row.get("metrics") or {}) for row in repeats)
        else None,
    }


def _algorithm_summary(rows: list[dict[str, Any]], bins: int) -> dict[str, Any]:
    archive = QDArchive(bins=bins)
    for row in rows:
        descriptor = extract_descriptor(
            {
                "formation_compactness": row["descriptor_mean"][0],
                "search_dispersion": row["descriptor_mean"][1],
                "communication_load": row["descriptor_mean"][2],
                "path_aggressiveness": row["descriptor_mean"][3],
            }
        )
        archive.update(
            descriptor=descriptor,
            quality=float(row["mean_quality"]),
            record={
                "candidate_id": row["candidate_id"],
                "quality": float(row["mean_quality"]),
                "constraint_report": {"feasible": True},
            },
        )
    qualities = [float(row["mean_quality"]) for row in rows]
    original_qualities = [float(row["original_quality"]) for row in rows]
    return {
        "algorithm": rows[0]["algorithm"] if rows else "unknown",
        "candidate_count": len(rows),
        "robust_cell_count": len(archive.cells),
        "robust_qd_score": archive.qd_score(),
        "mean_quality": _summarize(qualities),
        "original_quality": _summarize(original_qualities),
        "mean_quality_delta": float(mean([q - o for q, o in zip(qualities, original_qualities)])) if rows else 0.0,
        "cell_stability_rate_mean": float(mean([float(row["cell_stability_rate"]) for row in rows])) if rows else 0.0,
        "direct_executor_active_mean": float(mean([float(row["direct_executor_active"]) for row in rows])) if rows else 0.0,
        "landing_error_mean": float(
            mean([float(row["landing_error_mean"]) for row in rows if row["landing_error_mean"] is not None])
        )
        if any(row["landing_error_mean"] is not None for row in rows)
        else None,
    }


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# MARVEL Repeated Raw Re-Evaluation",
        "",
        f"Summary input: `{payload['summary_path']}`",
        f"Repeats: `{payload['repeats']}`",
        f"Max elites per run: `{payload['max_elites_per_run']}`",
        "",
        "| Algorithm | Candidates | Robust cells | Robust QD | Mean quality | Delta vs original | Cell stability | Direct active | Landing error |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(payload["algorithm_summary"], key=lambda item: float(item["robust_qd_score"]), reverse=True):
        landing = row["landing_error_mean"]
        landing_text = "" if landing is None else f"{float(landing):.4f}"
        lines.append(
            "| {algorithm} | {candidate_count} | {robust_cell_count} | {robust_qd_score:.4f} | "
            "{mean_quality:.4f} | {delta:.4f} | {stability:.4f} | {active:.4f} | {landing} |".format(
                algorithm=row["algorithm"],
                candidate_count=int(row["candidate_count"]),
                robust_cell_count=int(row["robust_cell_count"]),
                robust_qd_score=float(row["robust_qd_score"]),
                mean_quality=float(row["mean_quality"]["mean"]),
                delta=float(row["mean_quality_delta"]),
                stability=float(row["cell_stability_rate_mean"]),
                active=float(row["direct_executor_active_mean"]),
                landing=landing_text,
            )
        )
    lines.extend(
        [
            "",
            "## Gate",
            "",
            f"- Pass weak robust QD gate: `{payload['gate']['pass_weak_robust_qd']}`",
            f"- Pass strong robust QD gate: `{payload['gate']['pass_strong_robust_qd']}`",
            f"- Robust QD rank: `{payload['gate']['robust_qd_rank']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    summary_path = Path(args.summary).resolve()
    payload = _read_json(summary_path)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    repeats = max(1, int(args.repeats))
    max_elites = max(0, int(args.max_elites_per_run))

    candidate_rows: list[dict[str, Any]] = []
    repeat_rows: list[dict[str, Any]] = []
    bins_by_run: dict[str, int] = {}
    for run in payload.get("runs", []):
        run_dir = Path(run["run_dir"])
        run_config = _read_json(run_dir / "run_config.json")
        archive = _read_json(run_dir / "archive.json")
        bins = int(archive.get("bins", run_config.get("archive", {}).get("bins", 6)))
        bins_by_run[str(run_dir)] = bins
        elites = _select_elites(run_dir, max_elites)
        for elite in elites:
            elite["algorithm"] = run.get("algorithm")
            elite["seed"] = run.get("seed")
            elite["run_dir"] = str(run_dir)
            repeated: list[dict[str, Any]] = []
            for repeat in range(repeats):
                item = _run_raw_repeat(
                    record=elite,
                    run_config=run_config,
                    repeat=repeat,
                    base_seed=int(args.seed),
                )
                item.update(
                    {
                        "algorithm": run.get("algorithm"),
                        "seed": run.get("seed"),
                        "run_dir": str(run_dir),
                        "original_cell_id": elite.get("archive_cell_id"),
                    }
                )
                repeated.append(item)
                repeat_rows.append(item)
            candidate_rows.append(_aggregate_candidate(source_record=elite, repeats=repeated, bins=bins))

    by_algorithm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidate_rows:
        by_algorithm[str(row["algorithm"])].append(row)
    # All current MARVEL configs use one bins value; keep the first for summary.
    bins = next(iter(bins_by_run.values()), 6)
    algorithm_summary = [_algorithm_summary(rows, bins) for rows in by_algorithm.values()]
    robust_qd_rank = [
        row["algorithm"]
        for row in sorted(algorithm_summary, key=lambda item: float(item["robust_qd_score"]), reverse=True)
    ]
    by_alg = {row["algorithm"]: row for row in algorithm_summary}
    mdqd = by_alg.get("md_qd_swarm")
    weak = [by_alg[name] for name in ("random", "sobol") if name in by_alg]
    strong = [by_alg[name] for name in ("map_elites", "cma_me", "nsga2", "sa_rvea", "age_moea2") if name in by_alg]
    gate = {
        "pass_weak_robust_qd": bool(
            mdqd
            and weak
            and float(mdqd["robust_qd_score"]) > max(float(row["robust_qd_score"]) for row in weak)
            and int(mdqd["robust_cell_count"]) > max(int(row["robust_cell_count"]) for row in weak)
        ),
        "pass_strong_robust_qd": bool(
            mdqd
            and len(strong) == 5
            and sum(float(mdqd["robust_qd_score"]) > float(row["robust_qd_score"]) for row in strong) >= 4
            and sum(int(mdqd["robust_cell_count"]) > int(row["robust_cell_count"]) for row in strong) >= 3
        ),
        "robust_qd_rank": robust_qd_rank,
    }
    out = {
        "schema": "md_qd_swarm_marvel_repeated_raw_reeval_v1",
        "summary_path": str(summary_path),
        "repeats": repeats,
        "max_elites_per_run": max_elites,
        "candidate_count": len(candidate_rows),
        "repeat_count": len(repeat_rows),
        "algorithm_summary": sorted(algorithm_summary, key=lambda item: str(item["algorithm"])),
        "gate": gate,
        "candidates": candidate_rows,
    }
    write_json(output_dir / "marvel_repeated_raw_reeval_summary.json", out)
    # The full repeat rows are useful for auditing but can be large.
    (output_dir / "marvel_repeated_raw_reeval_repeats.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in repeat_rows),
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_repeated_raw_reeval_summary.md", out)
    print({"output_dir": str(output_dir), "candidate_count": len(candidate_rows), "repeat_count": len(repeat_rows), "gate": gate})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
