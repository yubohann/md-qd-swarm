"""Evaluate a trained T32 descriptor-conditioned public-cell ranker.

This is an evaluator-only offline check.  It may read teacher labels to measure
held-out top-k accuracy, but online policy/planner code must never load these
teacher samples or hidden manifests.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from train_t32_descriptor_cell_ranker import (  # noqa: E402
    DEFAULT_GEOMETRY_DIR,
    RankerConfig,
    T32DescriptorCellRanker,
    _evaluate,
    _load_opening_aware_audit_geometry,
    _public_cells_for_manifest,
    _read_jsonl,
    _rel,
    _resolve,
    _validate_sample,
    _write_json,
)


def _read_checkpoint(path: Path, device: torch.device) -> T32DescriptorCellRanker:
    payload = torch.load(path, map_location=device)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected checkpoint dict: {path}")
    contract = payload.get("contract") or {}
    config_payload = contract.get("config") or {}
    if not isinstance(config_payload, dict):
        raise ValueError(f"Checkpoint lacks ranker config: {path}")
    config = RankerConfig(**{key: int(value) for key, value in config_payload.items()})
    model = T32DescriptorCellRanker(config).to(device)
    state = payload.get("model_state_dict")
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint lacks model_state_dict: {path}")
    model.load_state_dict(state)
    return model


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device("cuda" if bool(args.cuda) and torch.cuda.is_available() else "cpu")
    checkpoint = _resolve(args.checkpoint)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for path_text in args.teacher_samples_jsonl:
        rows.extend(_read_jsonl(_resolve(path_text)))
    if int(args.max_samples) > 0:
        rows = rows[: int(args.max_samples)]
    for row in rows:
        _validate_sample(row)

    by_manifest: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_manifest[str(row["public_manifest"])].append(row)
    geometry = _load_opening_aware_audit_geometry(_resolve(args.opening_aware_geometry_dir))
    cell_cache: dict[str, torch.Tensor] = {}
    cell_counts: dict[str, int] = {}
    for manifest in sorted(by_manifest):
        _public, features, count = _public_cells_for_manifest(_resolve(manifest), geometry, args)
        cell_cache[manifest] = features
        cell_counts[manifest] = int(count)
        for row in by_manifest[manifest]:
            label = int(row["teacher_public_cell_list_position"])
            if not (0 <= label < count):
                raise ValueError(f"Teacher cell position {label} outside public cell count {count}: {manifest}")

    model = _read_checkpoint(checkpoint, device)
    metrics = _evaluate(model, dict(by_manifest), cell_cache, device)
    gate_checks = {
        "checkpoint_loaded": checkpoint.is_file(),
        "min_sample_count": len(rows) >= int(args.min_samples),
        "top16_ge_min": metrics["top16"] >= float(args.min_top16),
        "descriptor_effect_ge_min": metrics["descriptor_effect_l1"] >= float(args.min_descriptor_effect_l1),
        "evaluator_only_teacher_labels": True,
        "online_policy_not_allowed_teacher_samples": True,
    }
    report = {
        "schema": "md_qd_swarm_t32_descriptor_cell_ranker_eval_report_v1",
        "gate_status": "pass" if all(gate_checks.values()) else "fail",
        "gate_checks": gate_checks,
        "checkpoint": _rel(checkpoint),
        "teacher_samples_jsonl": [_rel(_resolve(path)) for path in args.teacher_samples_jsonl],
        "output_dir": _rel(output_dir),
        "sample_count": len(rows),
        "manifest_count": len(by_manifest),
        "cell_count_min": min(cell_counts.values()) if cell_counts else 0,
        "cell_count_max": max(cell_counts.values()) if cell_counts else 0,
        "device": str(device),
        "metrics": metrics,
        "ranker_config": asdict(model.config),
        "claim_boundary": [
            "This is offline evaluator-only top-k evidence.",
            "It does not prove live RL superiority.",
            "Teacher samples and hidden labels are not loadable by online policy/planner.",
        ],
    }
    _write_json(output_dir / "eval_report.json", report)
    _write_json(output_dir / "gate_decision.json", report)
    return report


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--teacher-samples-jsonl", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--opening-aware-geometry-dir", default=str(DEFAULT_GEOMETRY_DIR))
    parser.add_argument("--min-samples", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--min-top16", type=float, default=0.50)
    parser.add_argument("--min-descriptor-effect-l1", type=float, default=1.0e-5)
    parser.add_argument("--xy-step-m", type=float, default=10.0)
    parser.add_argument("--z-values-m", nargs="*", type=float, default=[9.0, 11.0, 13.0, 15.0])
    parser.add_argument("--obstacle-clearance-m", type=float, default=0.5)
    parser.add_argument("--enable-public-frontier-staggered-cells", action="store_true")
    parser.add_argument("--public-frontier-staggered-fraction", type=float, default=0.5)
    return parser


def main() -> int:
    report = evaluate(build_argparser().parse_args())
    print(
        json.dumps(
            {
                "gate_status": report["gate_status"],
                "sample_count": report["sample_count"],
                "manifest_count": report["manifest_count"],
                "metrics": report["metrics"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["gate_status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
