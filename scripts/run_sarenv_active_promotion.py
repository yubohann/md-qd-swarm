"""Budgeted active official-promotion loop for SAREnv.

Patch18 made descriptor-calibrated evidence useful for selecting a final top-k
set. Patch19 turns that idea into an active multi-fidelity loop: evaluate a
small batch with the official SAREnv driver, update the descriptor-conditioned
calibration model, then choose the next batch under the remaining official
budget. This is still a selected-candidate official bridge, not a full
official-driver outer-loop replacement.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

from mdqd.fidelity_calibration import (
    DescriptorCalibratedFidelityModel,
    FidelityCalibrationObservation,
    load_default_sarenv_calibration,
)
from mdqd.io import read_json, read_jsonl, write_json
from mdqd.official_alignment import sarenv_official_prior_score


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, help="Run directory containing evaluations.jsonl")
    parser.add_argument("--output-dir", default="results/public_benchmarks/sarenv_active_promotion_patch19_latest")
    parser.add_argument("--dataset-ids", nargs="+", default=["1", "2", "3", "10", "20"])
    parser.add_argument("--sizes", nargs="+", default=["small", "medium"])
    parser.add_argument("--victims", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--calibration-pattern", nargs="*", default=None)
    parser.add_argument("--calibration-leave-one-seed-out", action="store_true")
    parser.add_argument("--exploration-weight", type=float, default=0.16)
    parser.add_argument("--novelty-weight", type=float, default=0.10)
    parser.add_argument("--regret-penalty", type=float, default=0.08)
    parser.add_argument(
        "--descriptor-relevance-weighting",
        action="store_true",
        help="Weight descriptor-neighborhood distances by observed official-fidelity gap relevance.",
    )
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _descriptor_values(record: dict[str, Any]) -> tuple[float, ...]:
    descriptor = record.get("descriptor") or record.get("source_descriptor") or {}
    values = descriptor.get("values") if isinstance(descriptor, dict) else None
    if values:
        return tuple(max(0.0, min(1.0, float(item))) for item in values[:4])
    metrics = record.get("metrics") or record.get("source_metrics") or {}
    return (
        float(metrics.get("formation_compactness", 0.5)),
        float(metrics.get("search_dispersion", 0.5)),
        float(metrics.get("communication_load", 0.5)),
        float(metrics.get("path_aggressiveness", 0.5)),
    )


def _distance(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    if not a or not b:
        return 1.0
    n = min(len(a), len(b))
    return math.sqrt(sum((a[idx] - b[idx]) ** 2 for idx in range(n)) / n)


def _novelty(record: dict[str, Any], selected: list[dict[str, Any]]) -> float:
    if not selected:
        return 0.5
    descriptor = _descriptor_values(record)
    nearest = min(_distance(descriptor, _descriptor_values(item)) for item in selected)
    return max(0.0, min(1.0, nearest))


def _candidate_id(record: dict[str, Any]) -> str:
    return str(record.get("candidate_id", ""))


def _active_score(
    record: dict[str, Any],
    *,
    model: DescriptorCalibratedFidelityModel,
    selected: list[dict[str, Any]],
    exploration_weight: float,
    novelty_weight: float,
    regret_penalty: float,
) -> dict[str, float]:
    novelty = _novelty(record, selected)
    calibrated = model.score_record(record, descriptor_novelty=novelty)
    prior = sarenv_official_prior_score(dict(record.get("values") or {}))
    normalized_prior = max(0.0, min(1.0, prior / max(1e-9, model.prior_scale)))
    score = (
        0.42 * calibrated.score
        + 0.24 * calibrated.expected_official
        + 0.12 * normalized_prior
        + float(exploration_weight) * calibrated.uncertainty
        + float(novelty_weight) * novelty
        - float(regret_penalty) * calibrated.ranking_regret
    )
    return {
        "active_score": max(0.0, min(1.0, score)),
        "calibrated_score": calibrated.score,
        "expected_official": calibrated.expected_official,
        "normalized_prior": normalized_prior,
        "uncertainty": calibrated.uncertainty,
        "ranking_regret": calibrated.ranking_regret,
        "descriptor_novelty": novelty,
    }


def _select_batch(
    records: list[dict[str, Any]],
    *,
    model: DescriptorCalibratedFidelityModel,
    selected: list[dict[str, Any]],
    evaluated_ids: set[str],
    batch_size: int,
    exploration_weight: float,
    novelty_weight: float,
    regret_penalty: float,
) -> list[dict[str, Any]]:
    candidates = [item for item in records if _candidate_id(item) not in evaluated_ids]
    batch: list[dict[str, Any]] = []
    while candidates and len(batch) < batch_size:
        pick = max(
            candidates,
            key=lambda item: _active_score(
                item,
                model=model,
                selected=selected + batch,
                exploration_weight=exploration_weight,
                novelty_weight=novelty_weight,
                regret_penalty=regret_penalty,
            )["active_score"],
        )
        batch.append(pick)
        candidates = [item for item in candidates if _candidate_id(item) != _candidate_id(pick)]
    return batch


def _write_round_source(round_dir: Path, records: list[dict[str, Any]]) -> Path:
    source = round_dir / "_round_source"
    source.mkdir(parents=True, exist_ok=True)
    with (source / "evaluations.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return source


def _official_bridge_command(
    *,
    source_run: Path,
    output_dir: Path,
    dataset_ids: list[str],
    sizes: list[str],
    victims: int,
    seed: int,
    batch_size: int,
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "scripts.run_sarenv_official_candidates",
        "--source-run",
        str(source_run),
        "--selection",
        "quality",
        "--top-k",
        str(batch_size),
        "--dataset-ids",
        *dataset_ids,
        "--sizes",
        *sizes,
        "--victims",
        str(victims),
        "--seed",
        str(seed),
        "--output-dir",
        str(output_dir),
    ]


def _observations_from_bridge(path: Path) -> list[FidelityCalibrationObservation]:
    payload = read_json(path)
    config = payload.get("config") or {}
    seed = int(config["seed"]) if "seed" in config else None
    observations: list[FidelityCalibrationObservation] = []
    for item in payload.get("candidate_summaries") or []:
        observations.append(
            FidelityCalibrationObservation(
                descriptor=_descriptor_values(item),
                source_quality=float(item.get("source_quality", 0.0)),
                official_prior=float(item.get("official_prior_score", 0.0)),
                official_likelihood=float(item.get("mean_best_likelihood", 0.0)),
                selection="active_calibrated",
                seed=seed,
                candidate_id=str(item.get("candidate_id", "")),
            )
        )
    return observations


def _refresh_model(
    base_model: DescriptorCalibratedFidelityModel,
    loop_observations: list[FidelityCalibrationObservation],
) -> DescriptorCalibratedFidelityModel:
    return DescriptorCalibratedFidelityModel(
        [*base_model.observations, *loop_observations],
        bandwidth=base_model.bandwidth,
        neighbors=base_model.neighbors,
        descriptor_relevance_weighting=base_model.descriptor_relevance_weighting,
    )


def _mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    config = report.get("config") or {}
    relevance_mode = bool(config.get("descriptor_relevance_weighting"))
    mode_label = "descriptor-relevance weighted" if relevance_mode else "unweighted descriptor-neighborhood"
    lines = [
        "# SAREnv Active Official Promotion",
        "",
        "This run uses a fixed SAREnv official-evaluation budget in rounds. After each",
        "round, official observations are fed back into the descriptor-calibrated",
        "fidelity model before the next batch is selected.",
        "",
        f"Mode: `{mode_label}`",
        f"Source run: `{Path(str(report.get('source_run'))).name}`",
        f"Rounds: `{report.get('rounds')}`, batch size: `{report.get('batch_size')}`, evaluated: `{report.get('candidate_count')}`",
        "",
        "## Aggregate",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Best official likelihood | {float(report.get('best_candidate_likelihood', 0.0)):.6f} |",
        f"| Mean official likelihood | {float(report.get('mean_candidate_likelihood', 0.0)):.6f} |",
        f"| Best victim found | {float(report.get('best_candidate_victim_found', 0.0)):.4f} |",
        f"| Mean victim found | {float(report.get('mean_candidate_victim_found', 0.0)):.4f} |",
        f"| Mean area km2 | {float(report.get('mean_candidate_area_km2', 0.0)):.4f} |",
        "",
        "## Rounds",
        "",
        "| Round | Candidates | Best likelihood | Mean likelihood | Mean victims |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in report.get("rounds_detail", []):
        lines.append(
            f"| {row.get('round')} | {row.get('candidate_count')} | "
            f"{float(row.get('best_likelihood', 0.0)):.6f} | "
            f"{float(row.get('mean_likelihood', 0.0)):.6f} | "
            f"{float(row.get('mean_victim_found', 0.0)):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Candidate Trace",
            "",
            "| Round | Candidate | Active score | Cal score | Expected H | Uncertainty | Official likelihood | Victims | Generator |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    score_by_id = {item["candidate_id"]: item for item in report.get("selection_trace", [])}
    for row in report.get("candidate_summaries", []):
        trace = score_by_id.get(str(row.get("candidate_id")), {})
        lines.append(
            f"| {trace.get('round', '')} | `{row.get('candidate_id')}` | "
            f"{float(trace.get('active_score', 0.0)):.4f} | "
            f"{float(trace.get('calibrated_score', 0.0)):.4f} | "
            f"{float(trace.get('expected_official', 0.0)):.4f} | "
            f"{float(trace.get('uncertainty', 0.0)):.4f} | "
            f"{float(row.get('mean_best_likelihood', 0.0)):.6f} | "
            f"{float(row.get('mean_best_victim_found', 0.0)):.4f} | "
            f"{row.get('best_generator')} |"
        )
    lines.extend(
        [
            "",
            "## Claim Guardrails",
            "",
            "- This is budgeted official promotion over an existing candidate pool, not a full official-driver offspring loop.",
            "- It tests whether official feedback can update descriptor-conditioned promotion decisions during the run.",
            "- Use it as ES-MFO evidence; do not present it as proof of universal MD-QD dominance.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    source_run = Path(args.source_run)
    if not source_run.is_absolute():
        source_run = root / source_run
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    records = read_jsonl(source_run / "evaluations.jsonl")
    if not records:
        raise RuntimeError(f"No evaluations.jsonl records found in {source_run}")

    base_model = load_default_sarenv_calibration(
        root,
        exclude_seed=int(args.seed) if args.calibration_leave_one_seed_out else None,
        patterns=args.calibration_pattern,
        descriptor_relevance_weighting=bool(args.descriptor_relevance_weighting),
    )
    model = base_model
    loop_observations: list[FidelityCalibrationObservation] = []
    selected_records: list[dict[str, Any]] = []
    evaluated_ids: set[str] = set()
    selection_trace: list[dict[str, Any]] = []
    candidate_summaries: list[dict[str, Any]] = []
    rounds_detail: list[dict[str, Any]] = []

    for round_index in range(1, int(args.rounds) + 1):
        batch = _select_batch(
            records,
            model=model,
            selected=selected_records,
            evaluated_ids=evaluated_ids,
            batch_size=int(args.batch_size),
            exploration_weight=float(args.exploration_weight),
            novelty_weight=float(args.novelty_weight),
            regret_penalty=float(args.regret_penalty),
        )
        if not batch:
            break
        for record in batch:
            scores = _active_score(
                record,
                model=model,
                selected=selected_records,
                exploration_weight=float(args.exploration_weight),
                novelty_weight=float(args.novelty_weight),
                regret_penalty=float(args.regret_penalty),
            )
            selection_trace.append({"round": round_index, "candidate_id": _candidate_id(record), **scores})

        round_dir = output_dir / f"round_{round_index:02d}"
        round_source = _write_round_source(round_dir, batch)
        bridge_dir = round_dir / "official_bridge"
        cmd = _official_bridge_command(
            source_run=round_source,
            output_dir=bridge_dir,
            dataset_ids=[str(item) for item in args.dataset_ids],
            sizes=[str(item) for item in args.sizes],
            victims=int(args.victims),
            seed=int(args.seed) + round_index - 1,
            batch_size=len(batch),
        )
        subprocess.run(cmd, cwd=root, check=True)
        bridge_path = bridge_dir / "sarenv_official_candidate_bridge.json"
        bridge_payload = read_json(bridge_path)
        rows = list(bridge_payload.get("candidate_summaries") or [])
        candidate_summaries.extend(rows)
        selected_records.extend(batch)
        evaluated_ids.update(_candidate_id(record) for record in batch)
        loop_observations.extend(_observations_from_bridge(bridge_path))
        model = _refresh_model(base_model, loop_observations)

        likelihoods = [float(item.get("mean_best_likelihood", 0.0)) for item in rows]
        victims = [float(item.get("mean_best_victim_found", 0.0)) for item in rows]
        rounds_detail.append(
            {
                "round": round_index,
                "candidate_count": len(rows),
                "bridge_path": str(bridge_path),
                "best_likelihood": max(likelihoods) if likelihoods else 0.0,
                "mean_likelihood": _mean(likelihoods),
                "mean_victim_found": _mean(victims),
            }
        )

    likelihoods = [float(item.get("mean_best_likelihood", 0.0)) for item in candidate_summaries]
    victims = [float(item.get("mean_best_victim_found", 0.0)) for item in candidate_summaries]
    areas = [float(item.get("mean_best_area_km2", 0.0)) for item in candidate_summaries]
    report: dict[str, Any] = {
        "schema": "md_qd_swarm_sarenv_active_promotion_v1",
        "ok": True,
        "source_run": str(source_run),
        "selection": "active_calibrated",
        "rounds": int(args.rounds),
        "batch_size": int(args.batch_size),
        "candidate_count": len(candidate_summaries),
        "config": {
            "dataset_ids": list(args.dataset_ids),
            "sizes": list(args.sizes),
            "victims": int(args.victims),
            "seed": int(args.seed),
            "exploration_weight": float(args.exploration_weight),
            "novelty_weight": float(args.novelty_weight),
            "regret_penalty": float(args.regret_penalty),
            "calibration_leave_one_seed_out": bool(args.calibration_leave_one_seed_out),
            "descriptor_relevance_weighting": bool(args.descriptor_relevance_weighting),
            "descriptor_weights": list(base_model.descriptor_weights),
            "base_calibration_observations": len(base_model.observations),
            "final_calibration_observations": len(model.observations),
        },
        "selection_trace": selection_trace,
        "rounds_detail": rounds_detail,
        "candidate_summaries": candidate_summaries,
        "best_candidate_likelihood": max(likelihoods) if likelihoods else 0.0,
        "mean_candidate_likelihood": _mean(likelihoods),
        "best_candidate_victim_found": max(victims) if victims else 0.0,
        "mean_candidate_victim_found": _mean(victims),
        "mean_candidate_area_km2": _mean(areas),
    }
    write_json(output_dir / "active_promotion_summary.json", report)
    _write_markdown(output_dir / "active_promotion_summary.md", report)

    bridge_like = {
        "schema": "md_qd_swarm_sarenv_official_candidate_bridge_v1",
        "source_run": str(source_run),
        "official_backend": "SAREnv DatasetLoader + official path generators + PathEvaluator",
        "ok": True,
        "config": {
            "dataset_ids": list(args.dataset_ids),
            "sizes": list(args.sizes),
            "top_k": len(candidate_summaries),
            "selection": "active_calibrated",
            "victims": int(args.victims),
            "seed": int(args.seed),
        },
        "candidate_count": len(candidate_summaries),
        "candidate_summaries": candidate_summaries,
        "active_promotion_summary": str(output_dir / "active_promotion_summary.json"),
    }
    write_json(output_dir / "sarenv_official_candidate_bridge.json", bridge_like)
    print(json.dumps({"ok": True, "output_dir": str(output_dir), "candidates": len(candidate_summaries)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
