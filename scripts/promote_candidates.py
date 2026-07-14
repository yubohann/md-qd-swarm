"""Promote selected candidates from a cheap run to a higher-fidelity evaluator."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

from envs.mission_spec import MissionSpec
from envs.public_adapters.marvel_adapter import evaluate as evaluate_marvel
from envs.public_adapters.pogema_adapter import evaluate as evaluate_pogema
from envs.public_adapters.proxy_swarm import evaluate_proxy
from envs.public_adapters.sarenv_adapter import evaluate as evaluate_sarenv
from envs.public_adapters.vmas_adapter import evaluate as evaluate_vmas
from mdqd.archive import QDArchive
from mdqd.descriptors import Descriptor, descriptor_distance, extract_descriptor
from mdqd.fidelity_calibration import DescriptorCalibratedFidelityModel, load_default_sarenv_calibration
from mdqd.fidelity_scheduler import FidelityScheduler
from mdqd.io import append_jsonl, read_json, read_jsonl, write_json
from mdqd.metrics import compute_quality, constraint_report, objective_vector
from mdqd.official_alignment import official_alignment_score, sarenv_official_prior_score


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--output-run", default=None)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--novel-k", type=int, default=2)
    parser.add_argument(
        "--selection",
        choices=["quality", "official_prior", "hybrid", "evidence", "robust_evidence", "calibrated_evidence"],
        default="quality",
    )
    parser.add_argument("--calibration-pattern", nargs="*", default=None)
    parser.add_argument("--calibration-exclude-seed", type=int, default=None)
    parser.add_argument("--evaluator", choices=["proxy", "vmas", "pogema", "sarenv", "marvel"], default="vmas")
    parser.add_argument("--fidelity", default="F1_short_rollout")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _descriptor(record: dict[str, Any]) -> Descriptor:
    payload = record["descriptor"]
    return Descriptor(names=tuple(payload["names"]), values=tuple(float(item) for item in payload["values"]))


def _record_cost(record: dict[str, Any]) -> float:
    metrics = record.get("metrics") or {}
    return float(metrics.get("evaluation_cost", 1.0))


def _record_official_prior(record: dict[str, Any]) -> float:
    if "sarenv_official_prior_score" in record:
        return float(record.get("sarenv_official_prior_score") or 0.0)
    return sarenv_official_prior_score(dict(record.get("values") or {}))


def _evidence_score(record: dict[str, Any], *, descriptor_novelty: float) -> float:
    scheduler = FidelityScheduler()
    return scheduler.promotion_score(
        quality=float(record.get("quality", 0.0)),
        archive_updated=bool(record.get("archive_updated", False)),
        descriptor_novelty=descriptor_novelty,
        cost=_record_cost(record),
        official_prior=_record_official_prior(record),
    )


def _robust_evidence_score(record: dict[str, Any], *, descriptor_novelty: float) -> float:
    scheduler = FidelityScheduler()
    return scheduler.robust_promotion_score(
        quality=float(record.get("quality", 0.0)),
        archive_updated=bool(record.get("archive_updated", False)),
        descriptor_novelty=descriptor_novelty,
        cost=_record_cost(record),
        official_prior=_record_official_prior(record),
    )


def _selection_score(
    record: dict[str, Any],
    selection: str,
    *,
    descriptor_novelty: float = 0.5,
    calibration_model: DescriptorCalibratedFidelityModel | None = None,
) -> float:
    if selection == "calibrated_evidence":
        if calibration_model is None:
            return 0.0
        return calibration_model.score_record(record, descriptor_novelty=descriptor_novelty).score
    if selection == "evidence":
        return _evidence_score(record, descriptor_novelty=descriptor_novelty)
    if selection == "robust_evidence":
        return _robust_evidence_score(record, descriptor_novelty=descriptor_novelty)
    mode = "sarenv_official_prior" if selection == "official_prior" else selection
    return official_alignment_score(record, mode)


def select_for_promotion(
    records: list[dict[str, Any]],
    *,
    top_k: int,
    novel_k: int,
    selection: str = "quality",
    calibration_model: DescriptorCalibratedFidelityModel | None = None,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()

    def novelty(item: dict[str, Any]) -> float:
        if not selected:
            return 0.5
        return min(descriptor_distance(_descriptor(item), _descriptor(chosen)) for chosen in selected)

    candidates = list(records)
    while candidates and len(selected) < max(0, top_k):
        pick = max(
            candidates,
            key=lambda item: _selection_score(
                item,
                selection,
                descriptor_novelty=novelty(item),
                calibration_model=calibration_model,
            ),
        )
        selected.append(pick)
        selected_ids.add(pick["candidate_id"])
        candidates = [item for item in candidates if item["candidate_id"] not in selected_ids]

    candidates = [item for item in records if item["candidate_id"] not in selected_ids]
    while candidates and len(selected) < top_k + novel_k:
        pick = max(
            candidates,
            key=lambda item: (
                novelty(item),
                _selection_score(
                    item,
                    selection,
                    descriptor_novelty=novelty(item),
                    calibration_model=calibration_model,
                ),
            ),
        )
        selected.append(pick)
        selected_ids.add(pick["candidate_id"])
        candidates = [item for item in candidates if item["candidate_id"] not in selected_ids]
    return selected


def _evaluate(evaluator: str, mission: MissionSpec, record: dict[str, Any], fidelity: str) -> dict[str, float]:
    if evaluator == "proxy":
        return evaluate_proxy(mission, record["candidate_id"], record["values"], fidelity=fidelity)
    if evaluator == "vmas":
        return evaluate_vmas(mission, record["candidate_id"], record["values"], fidelity=fidelity)
    if evaluator == "pogema":
        return evaluate_pogema(mission, record["candidate_id"], record["values"], fidelity=fidelity)
    if evaluator == "sarenv":
        return evaluate_sarenv(mission, record["candidate_id"], record["values"], fidelity=fidelity)
    if evaluator == "marvel":
        return evaluate_marvel(mission, record["candidate_id"], record["values"], fidelity=fidelity)
    raise ValueError(f"Unsupported evaluator: {evaluator}")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    source_run = Path(args.source_run)
    if not source_run.is_absolute():
        source_run = root / source_run
    output_name = args.output_run or f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_promoted_{args.fidelity}"
    output_run = root / "results" / output_name
    output_run.mkdir(parents=True, exist_ok=True)

    source_records = read_jsonl(source_run / "evaluations.jsonl")
    source_config = read_json(source_run / "run_config.json")
    missions = [MissionSpec.from_dict(item) for item in read_json(source_run / "missions.json")]
    calibration_model = None
    if str(args.selection) == "calibrated_evidence":
        calibration_model = load_default_sarenv_calibration(
            root,
            exclude_seed=args.calibration_exclude_seed,
            patterns=args.calibration_pattern,
        )
    selected = select_for_promotion(
        source_records,
        top_k=args.top_k,
        novel_k=args.novel_k,
        selection=str(args.selection),
        calibration_model=calibration_model,
    )
    archive = QDArchive(bins=int(source_config.get("archive", {}).get("bins", 6)))
    promoted_records: list[dict[str, Any]] = []

    write_json(
        output_run / "run_config.json",
        {
            "schema": "md_qd_swarm_promotion_config_v1",
            "source_run": str(source_run),
            "source_algorithm": source_config.get("algorithm", {}).get("name"),
            "selection": {"top_k": args.top_k, "novel_k": args.novel_k, "mode": str(args.selection)},
            "calibration": (
                {
                    "model": "DescriptorCalibratedFidelityModel",
                    "observation_count": len(calibration_model.observations),
                    "official_scale": calibration_model.official_scale,
                    "prior_scale": calibration_model.prior_scale,
                    "patterns": args.calibration_pattern,
                    "exclude_seed": args.calibration_exclude_seed,
                }
                if calibration_model is not None
                else None
            ),
            "evaluator": args.evaluator,
            "fidelity": args.fidelity,
            "archive": source_config.get("archive", {}),
        },
    )
    write_json(output_run / "missions.json", [mission.to_dict() for mission in missions])

    for source in selected:
        per_mission = []
        aggregate: dict[str, float] = {}
        for mission in missions:
            metrics = _evaluate(args.evaluator, mission, source, args.fidelity)
            per_mission.append({"mission_id": mission.mission_id, "task_type": mission.task_type, "metrics": metrics})
            for key, value in metrics.items():
                aggregate[key] = aggregate.get(key, 0.0) + float(value)
        aggregate = {key: value / len(missions) for key, value in aggregate.items()}
        quality = compute_quality(aggregate)
        descriptor = extract_descriptor(aggregate)
        constraints = constraint_report(
            aggregate,
            max_violation=float(source_config.get("constraints", {}).get("max_violation", 0.15)),
        )
        archive_updated = archive.update(
            descriptor=descriptor,
            quality=quality,
            record={
                "candidate_id": source["candidate_id"],
                "values": source["values"],
                "quality": quality,
                "descriptor": descriptor.to_dict(),
                "metrics": aggregate,
            },
        )
        record = {
            "schema": "md_qd_swarm_promotion_record_v1",
            "candidate_id": source["candidate_id"],
            "source_quality": source["quality"],
            "selection_score": _selection_score(
                source,
                str(args.selection),
                calibration_model=calibration_model,
            ),
            "calibrated_evidence": (
                calibration_model.score_record(source).to_dict()
                if calibration_model is not None
                else None
            ),
            "promotion_evidence": {
                "score": _evidence_score(source, descriptor_novelty=0.5),
                "official_prior": _record_official_prior(source),
                "evaluation_cost": _record_cost(source),
                "archive_updated": bool(source.get("archive_updated", False)),
            },
            "source_descriptor": source["descriptor"],
            "values": source["values"],
            "fidelity": args.fidelity,
            "evaluator": args.evaluator,
            "per_mission": per_mission,
            "metrics": aggregate,
            "quality": quality,
            "descriptor": descriptor.to_dict(),
            "objective_vector": objective_vector(aggregate),
            "constraint_report": constraints,
            "archive_updated": archive_updated,
        }
        promoted_records.append(record)
        append_jsonl(output_run / "evaluations.jsonl", record)

    summary = {
        "schema": "md_qd_swarm_promotion_summary_v1",
        "source_run": str(source_run),
        "output_run": str(output_run),
        "promoted": len(promoted_records),
        "archive": archive.to_dict(),
        "best": sorted(
            [{"candidate_id": item["candidate_id"], "quality": item["quality"], "metrics": item["metrics"]} for item in promoted_records],
            key=lambda item: item["quality"],
            reverse=True,
        ),
    }
    write_json(output_run / "archive.json", archive.to_dict())
    write_json(output_run / "promotion_summary.json", summary)
    write_json(output_run / "run_summary.json", summary)
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
