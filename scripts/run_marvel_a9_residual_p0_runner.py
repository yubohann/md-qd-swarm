"""Fresh A9 residual-policy P0 runner.

This is stricter than ``run_marvel_a9_residual_p0_gate.py``: it does not only
consume existing smoke rows. It loads a saved ``descriptor_residual_head.pth``,
reconstructs the official MARVEL PolicyNet and candidate heuristic policy, then
runs fresh official TestWorker episodes for official-vs-A9 residual comparison.

Boundary: this is still a P0 repair runner, not paper-scale MARVEL success. It
does not authorize b80/b120/b160, 10-seed tables, or official benchmark claims.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path
from statistics import mean
from typing import Any

from mdqd.io import read_jsonl, write_json
from method.marvel_descriptor_replay import build_episode_record, write_jsonl as write_replay_jsonl
from method.marvel_official_contract import OFFICIAL_DESCRIPTOR_NAMES
from method.marvel_official_contract import official_cell_id as official_descriptor_cell_id
from scripts.audit_marvel_policy_injection import make_candidate_policy_class
from scripts.run_marvel_a9_residual_p0_gate import _transition_safe_summary
from scripts.run_marvel_descriptor_residual_policy_smoke import (
    DescriptorResidualEvalRecorder,
    _aggregate,
    _descriptor_from_record,
    _load_a8_map_metadata,
    _policy_score,
    _record_selection_score,
    _run_worker_rows_fixed_seeds,
    _select_records_for_residual,
    make_residual_head,
    marvel_official_benchmark_params,
)
from scripts.run_marvel_official_smoke import _jsonable


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_a9_residual_p0_runner_v1"


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload if isinstance(payload, dict) else {}


def _float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _mean(values: list[float]) -> float:
    return float(mean(values)) if values else 0.0


def _load_smoke_report(smoke_dir: Path) -> dict[str, Any]:
    report_path = smoke_dir / "marvel_descriptor_residual_policy_smoke.json"
    return _read_json(report_path) if report_path.exists() else {}


def _candidate_ids_from_report(report: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    for item in report.get("candidate_reports", []):
        if isinstance(item, dict) and item.get("candidate_id") is not None:
            ids.append(str(item["candidate_id"]))
    return sorted(set(ids))


def _records_by_id(source_run: Path) -> dict[str, dict[str, Any]]:
    records = read_jsonl(source_run / "evaluations.jsonl")
    return {str(row.get("candidate_id")): row for row in records if row.get("candidate_id") is not None}


def _select_candidate_records(
    *,
    source_run: Path,
    report: dict[str, Any],
    top_k: int,
    selection: str,
    candidate_ids: list[str],
) -> list[dict[str, Any]]:
    by_id = _records_by_id(source_run)
    if candidate_ids:
        missing = [cid for cid in candidate_ids if cid not in by_id]
        if missing:
            raise RuntimeError(f"candidate ids not found in {source_run / 'evaluations.jsonl'}: {missing}")
        return [by_id[cid] for cid in candidate_ids]
    records = list(by_id.values())
    selected = _select_records_for_residual(records, int(top_k), str(selection))
    report_ids = _candidate_ids_from_report(report)
    if report_ids:
        return [row for row in selected if str(row.get("candidate_id")) in set(report_ids)] or selected
    return selected


def _seed_map_from_smoke(smoke_dir: Path, candidate_id: str) -> dict[int, int]:
    rows = read_jsonl(smoke_dir / "marvel_abc_replay_episodes.jsonl")
    seed_by_map: dict[int, int] = {}
    for row in rows:
        if str(row.get("candidate_id")) != str(candidate_id):
            continue
        if str(row.get("route")) != "A_descriptor_residual_collection":
            continue
        seed_by_map[int(row["map_index"])] = int(row["seed"])
    return seed_by_map


def _episode_record_rows(
    *,
    policy_rows: dict[str, list[dict[str, Any]]],
    candidate_id: str,
    descriptor: list[float],
    descriptor_source: str,
    source_quality: float,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for policy_label, rows in policy_rows.items():
        for row in rows:
            out.append(
                build_episode_record(
                    route=f"A9_p0_{policy_label}",
                    policy_id=f"a9_p0_{policy_label}_{candidate_id}",
                    candidate_id=candidate_id,
                    map_index=int(row["map_index"]),
                    map_file=str(row["map_file"]),
                    map_metadata=dict(row.get("map_metadata") or {}),
                    seed=int(row["seed"]),
                    descriptor_prime=descriptor,
                    descriptor_prime_source=descriptor_source,
                    metrics=row["compact_metrics"],
                    transition_count=0,
                    source_quality=float(source_quality),
                )
            )
    return out


def _delta_rows(policy_rows: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    official = {
        (int(row["map_index"]), int(row["seed"])): row
        for row in policy_rows.get("official_checkpoint", [])
    }
    residual = {
        (int(row["map_index"]), int(row["seed"])): row
        for row in policy_rows.get("descriptor_residual_policy", [])
    }
    rows: list[dict[str, Any]] = []
    for key in sorted(set(official) & set(residual)):
        off = official[key]["compact_metrics"]
        res = residual[key]["compact_metrics"]
        quality_off = 0.78 * _float(off.get("explored_rate")) + 0.18 * _float(off.get("success_rate")) - 0.04 * _float(off.get("mean_overlap_ratio"))
        quality_res = 0.78 * _float(res.get("explored_rate")) + 0.18 * _float(res.get("success_rate")) - 0.04 * _float(res.get("mean_overlap_ratio"))
        rows.append(
            {
                "map_index": key[0],
                "seed": key[1],
                "map_file": residual[key].get("map_file"),
                "quality_delta": quality_res - quality_off,
                "explored_rate_delta": _float(res.get("explored_rate")) - _float(off.get("explored_rate")),
                "success_rate_delta": _float(res.get("success_rate")) - _float(off.get("success_rate")),
                "overlap_ratio_delta": _float(res.get("mean_overlap_ratio")) - _float(off.get("mean_overlap_ratio")),
                "travel_dist_delta": _float(res.get("travel_dist")) - _float(off.get("travel_dist")),
            }
        )
    return rows


def _pass_candidate(
    *,
    official_score: float,
    residual_score: float,
    aggregates: dict[str, dict[str, float]],
    safe_summary: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    official = aggregates["official_checkpoint"]
    residual = aggregates["descriptor_residual_policy"]
    checks = {
        "score_delta": residual_score - official_score >= float(args.min_score_delta),
        "quality_delta": _float(residual.get("mean_policy_score")) - _float(official.get("mean_policy_score")) >= float(args.min_quality_delta),
        "explored_delta": _float(residual.get("mean_explored_rate")) - _float(official.get("mean_explored_rate")) >= float(args.min_explored_delta),
        "success_delta": _float(residual.get("mean_success_rate")) - _float(official.get("mean_success_rate")) >= float(args.min_success_delta),
        "overlap_delta": _float(residual.get("mean_overlap_ratio")) - _float(official.get("mean_overlap_ratio")) <= float(args.max_overlap_delta),
        "safe_exec": _float(safe_summary.get("executed_in_safe_set_rate")) >= float(args.min_safe_exec_rate),
        "changed": _float(safe_summary.get("executed_changed_vs_official_rate")) >= float(args.min_changed_rate),
    }
    return {"checks": checks, "pass": all(checks.values())}


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# MARVEL A9 Residual P0 Runner",
        "",
        f"OK: `{payload.get('ok')}`",
        f"Decision: `{payload.get('decision')}`",
        f"Selected count: `{payload.get('selected_count')}`",
        f"Official scale-up allowed: `{payload.get('official_scaleup_allowed')}`",
        f"Smoke dir: `{payload.get('smoke_dir')}`",
        f"Head path: `{payload.get('head_path')}`",
        f"Safe-action mode: `{(payload.get('safe_action_contract') or {}).get('mode')}`",
        f"Safe-action margin: `{(payload.get('safe_action_contract') or {}).get('logp_margin')}`",
        f"Official gap fallback threshold: `{(payload.get('safe_action_contract') or {}).get('official_gap_fallback_threshold')}`",
        "",
        "## Summary",
        "",
        "| Candidate | Pass | Score delta | Quality delta | Explored delta | Overlap delta | Travel delta | Safe exec | Changed |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload.get("candidate_reports", []):
        deltas = row.get("deltas", {})
        safe = row.get("safe_action_summary", {})
        lines.append(
            "| {candidate} | {passed} | {score:.4f} | {quality:.4f} | {explored:.4f} | {overlap:.4f} | {travel:.4f} | {safe_exec:.4f} | {changed:.4f} |".format(
                candidate=row.get("candidate_id"),
                passed=row.get("pass_filter"),
                score=_float(deltas.get("score_delta")),
                quality=_float(deltas.get("quality_delta")),
                explored=_float(deltas.get("explored_rate_delta")),
                overlap=_float(deltas.get("overlap_ratio_delta")),
                travel=_float(deltas.get("travel_dist_delta")),
                safe_exec=_float(safe.get("executed_in_safe_set_rate")),
                changed=_float(safe.get("executed_changed_vs_official_rate")),
            )
        )
    lines.extend(
        [
            "",
            "## Gate Thresholds",
            "",
            "```text",
        ]
    )
    for key, value in payload.get("thresholds", {}).items():
        lines.append(f"{key} = {value}")
    lines.extend(
        [
            "```",
            "",
            "## Boundary",
            "",
            payload.get("boundary", ""),
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-dir", default="paper_notes/abc_exec_20260626_a9_p0_repair_smoke_m10_s32_margin6")
    parser.add_argument("--head-path", default=None)
    parser.add_argument("--source-run", default=None)
    parser.add_argument("--marvel-root", default=None)
    parser.add_argument("--output-dir", default="paper_notes/abc_exec_20260626_a9_residual_p0_runner_margin6_m10")
    parser.add_argument("--candidate-id", nargs="*", default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--selection", default=None)
    parser.add_argument("--eval-map-indices", nargs="*", type=int, default=None)
    parser.add_argument("--seed-mode", choices=["fresh", "same_seed_from_smoke"], default="same_seed_from_smoke")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-episode-step", type=int, default=None)
    parser.add_argument("--num-sim-steps", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--descriptor-target-mode", choices=["official_proxy", "local"], default=None)
    parser.add_argument("--safe-action-set-mode", choices=["none", "official_topk_margin"], default=None)
    parser.add_argument("--safe-action-top-k", type=int, default=None)
    parser.add_argument("--safe-action-logp-margin", type=float, default=None)
    parser.add_argument("--official-gap-fallback-threshold", type=float, default=None)
    parser.add_argument("--residual-alpha", type=float, default=None)
    parser.add_argument("--z-budget", type=float, default=None)
    parser.add_argument("--snd-desired", type=float, default=None)
    parser.add_argument("--eval-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--save-gifs", action="store_true")
    parser.add_argument("--min-score-delta", type=float, default=0.0)
    parser.add_argument("--min-quality-delta", type=float, default=0.0)
    parser.add_argument("--min-explored-delta", type=float, default=0.0)
    parser.add_argument("--min-success-delta", type=float, default=0.0)
    parser.add_argument("--max-overlap-delta", type=float, default=0.02)
    parser.add_argument("--min-safe-exec-rate", type=float, default=0.99)
    parser.add_argument("--min-changed-rate", type=float, default=0.25)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    smoke_dir = _resolve(args.smoke_dir)
    report = _load_smoke_report(smoke_dir)
    head_path = _resolve(args.head_path) if args.head_path else smoke_dir / "descriptor_residual_head.pth"
    if not head_path.exists():
        raise FileNotFoundError(f"missing residual head: {head_path}")
    head_payload = None

    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "ok": False,
        "smoke_dir": str(smoke_dir),
        "head_path": str(head_path),
        "output_dir": str(output_dir),
    }

    old_cwd = Path.cwd()
    old_path = list(sys.path)
    try:
        import numpy as np
        import torch

        if args.eval_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA eval-device requested but CUDA is unavailable")

        head_payload = torch.load(head_path, map_location="cpu")
        head_config = dict(head_payload.get("config") or {})
        source_run = _resolve(args.source_run or head_config.get("source_run") or report.get("source_run"))
        marvel_root = _resolve(args.marvel_root or head_config.get("marvel_root") or report.get("marvel_root") or "external/public_benchmarks/MARVEL")
        top_k = int(args.top_k if args.top_k is not None else head_config.get("top_k", 1))
        selection = str(args.selection or head_config.get("selection", "marvel_proxy"))
        eval_maps = [int(x) for x in (args.eval_map_indices if args.eval_map_indices else head_config.get("eval_map_indices", [0]))]
        seed = int(args.seed if args.seed is not None else head_config.get("seed", 260625))
        max_episode_step = int(args.max_episode_step if args.max_episode_step is not None else head_config.get("max_episode_step", 32))
        num_sim_steps = int(args.num_sim_steps if args.num_sim_steps is not None else head_config.get("num_sim_steps", 1))
        hidden_dim = int(args.hidden_dim if args.hidden_dim is not None else head_config.get("hidden_dim", 48))
        descriptor_mode = str(args.descriptor_target_mode or head_config.get("descriptor_target_mode", "official_proxy"))
        safe_mode = str(args.safe_action_set_mode or head_config.get("safe_action_set_mode", "official_topk_margin"))
        safe_top_k = int(args.safe_action_top_k if args.safe_action_top_k is not None else head_config.get("safe_action_top_k", 5))
        safe_margin = float(args.safe_action_logp_margin if args.safe_action_logp_margin is not None else head_config.get("safe_action_logp_margin", 6.0))
        gap_fallback_threshold = float(
            args.official_gap_fallback_threshold
            if args.official_gap_fallback_threshold is not None
            else head_config.get("official_gap_fallback_threshold", 0.0)
        )
        residual_alpha = float(args.residual_alpha if args.residual_alpha is not None else head_config.get("residual_alpha", 1.5))
        z_budget = float(args.z_budget if args.z_budget is not None else head_config.get("z_budget", 0.5))
        snd_desired = float(args.snd_desired if args.snd_desired is not None else head_config.get("snd_desired", 0.0))

        candidate_ids = [str(x) for x in (args.candidate_id or [])]
        if not candidate_ids:
            candidate_ids = _candidate_ids_from_report(report)
        selected_records = _select_candidate_records(
            source_run=source_run,
            report=report,
            top_k=top_k,
            selection=selection,
            candidate_ids=candidate_ids,
        )
        if not selected_records:
            raise RuntimeError("no candidate records selected for A9 residual P0 runner")

        os.environ.setdefault("MPLBACKEND", "Agg")
        os.chdir(marvel_root)
        sys.path.insert(0, str(marvel_root))

        import test_parameter as tp
        import utils.test_worker as tw
        from utils.model import PolicyNet

        device = torch.device(args.eval_device)
        checkpoint_path = marvel_root / tp.load_path / "checkpoint.pth"
        checkpoint = torch.load(checkpoint_path, map_location=device)
        map_order = list(os.listdir("maps_test"))
        for map_index in eval_maps:
            if map_index < 0 or map_index >= len(map_order):
                raise ValueError(f"map index {map_index} outside maps_test size {len(map_order)}")
        a8_contract = _load_a8_map_metadata(None, map_order)
        map_metadata_by_file = {
            str(name): dict(value)
            for name, value in (a8_contract.get("metadata_by_file") or {}).items()
            if isinstance(value, dict)
        }

        tw.SAVE_GIFS = bool(args.save_gifs)
        tp.SAVE_GIFS = bool(args.save_gifs)
        candidate_policy_cls = make_candidate_policy_class(torch)
        candidate_reports: list[dict[str, Any]] = []
        all_episode_records: list[dict[str, Any]] = []
        all_transition_records: list[dict[str, Any]] = []
        all_validation_errors: list[str] = []
        start = time.time()

        for candidate_index, record in enumerate(selected_records):
            cid = str(record["candidate_id"])
            values = dict(record.get("values") or {})
            descriptor = _descriptor_from_record(record, descriptor_mode)
            params = marvel_official_benchmark_params(max_episode_step=max_episode_step, num_sim_steps=num_sim_steps)

            residual_head = make_residual_head(torch, hidden_dim)
            residual_head.load_state_dict(head_payload["residual_head"])
            residual_head.to(device)
            residual_head.eval()

            official_eval = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
            official_eval.load_state_dict(checkpoint["policy_model"])
            official_eval.eval()

            residual_eval_official = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
            residual_eval_official.load_state_dict(checkpoint["policy_model"])
            residual_eval_official.eval()

            residual_eval_candidate = candidate_policy_cls(values, cid).to(device)
            residual_eval_candidate.eval()

            residual_eval = DescriptorResidualEvalRecorder(
                torch=torch,
                official_policy=residual_eval_official,
                candidate_policy=residual_eval_candidate,
                residual_head=residual_head,
                descriptor=descriptor,
                residual_alpha=residual_alpha,
                z_budget=z_budget,
                snd_desired=snd_desired,
                policy_id=f"a9_p0_descriptor_residual_policy_{cid}",
                candidate_id=cid,
                n_agent=int(params["n_agent"]),
                descriptor_source=descriptor_mode,
                route="A9_p0_descriptor_residual_policy",
                safe_action_set_mode=safe_mode,
                safe_action_top_k=safe_top_k,
                safe_action_logp_margin=safe_margin,
                official_gap_fallback_threshold=gap_fallback_threshold,
            ).to(device)
            residual_eval.eval()

            if args.seed_mode == "same_seed_from_smoke":
                seeds_by_map = _seed_map_from_smoke(smoke_dir, cid)
                missing = [int(x) for x in eval_maps if int(x) not in seeds_by_map]
                if missing:
                    raise RuntimeError(f"same_seed_from_smoke requested but collection seeds are missing for maps {missing}")
                official_rows = _run_worker_rows_fixed_seeds(
                    torch=torch,
                    np=np,
                    tw=tw,
                    tp=tp,
                    policy=official_eval,
                    policy_label="official_checkpoint",
                    params=params,
                    map_indices=eval_maps,
                    map_order=map_order,
                    map_metadata_by_file=map_metadata_by_file,
                    episode_seeds_by_map=seeds_by_map,
                    device=device,
                    save_gifs=bool(args.save_gifs),
                )
                residual_rows = _run_worker_rows_fixed_seeds(
                    torch=torch,
                    np=np,
                    tw=tw,
                    tp=tp,
                    policy=residual_eval,
                    policy_label="descriptor_residual_policy",
                    params=params,
                    map_indices=eval_maps,
                    map_order=map_order,
                    map_metadata_by_file=map_metadata_by_file,
                    episode_seeds_by_map=seeds_by_map,
                    device=device,
                    save_gifs=bool(args.save_gifs),
                )
            else:
                seeds_by_map = {
                    int(map_index): int(seed) + int(map_index) * 1009 + 97 * int(candidate_index)
                    for map_index in eval_maps
                }
                official_rows = _run_worker_rows_fixed_seeds(
                    torch=torch,
                    np=np,
                    tw=tw,
                    tp=tp,
                    policy=official_eval,
                    policy_label="official_checkpoint",
                    params=params,
                    map_indices=eval_maps,
                    map_order=map_order,
                    map_metadata_by_file=map_metadata_by_file,
                    episode_seeds_by_map=seeds_by_map,
                    device=device,
                    save_gifs=bool(args.save_gifs),
                )
                residual_rows = _run_worker_rows_fixed_seeds(
                    torch=torch,
                    np=np,
                    tw=tw,
                    tp=tp,
                    policy=residual_eval,
                    policy_label="descriptor_residual_policy",
                    params=params,
                    map_indices=eval_maps,
                    map_order=map_order,
                    map_metadata_by_file=map_metadata_by_file,
                    episode_seeds_by_map=seeds_by_map,
                    device=device,
                    save_gifs=bool(args.save_gifs),
                )

            all_transition_records.extend(residual_eval.transition_records)
            all_validation_errors.extend(residual_eval.validation_errors)
            if residual_eval.validation_errors:
                raise RuntimeError(f"Residual eval replay validation failed: {sorted(set(residual_eval.validation_errors))[:12]}")

            policy_rows = {
                "official_checkpoint": official_rows,
                "descriptor_residual_policy": residual_rows,
            }
            all_episode_records.extend(
                _episode_record_rows(
                    policy_rows=policy_rows,
                    candidate_id=cid,
                    descriptor=descriptor,
                    descriptor_source=descriptor_mode,
                    source_quality=float(record.get("quality", 0.0)),
                )
            )
            aggregates = {label: _aggregate(rows) for label, rows in policy_rows.items()}
            official_score = _policy_score(aggregates["official_checkpoint"])
            residual_score = _policy_score(aggregates["descriptor_residual_policy"])
            safe_summary = _transition_safe_summary(
                residual_eval.transition_records,
                top_k=safe_top_k,
                logp_margin=safe_margin,
            )
            pass_report = _pass_candidate(
                official_score=official_score,
                residual_score=residual_score,
                aggregates=aggregates,
                safe_summary=safe_summary,
                args=args,
            )
            deltas = {
                "score_delta": residual_score - official_score,
                "quality_delta": _float(aggregates["descriptor_residual_policy"].get("mean_policy_score")) - _float(aggregates["official_checkpoint"].get("mean_policy_score")),
                "explored_rate_delta": _float(aggregates["descriptor_residual_policy"].get("mean_explored_rate")) - _float(aggregates["official_checkpoint"].get("mean_explored_rate")),
                "success_rate_delta": _float(aggregates["descriptor_residual_policy"].get("mean_success_rate")) - _float(aggregates["official_checkpoint"].get("mean_success_rate")),
                "overlap_ratio_delta": _float(aggregates["descriptor_residual_policy"].get("mean_overlap_ratio")) - _float(aggregates["official_checkpoint"].get("mean_overlap_ratio")),
                "travel_dist_delta": _float(aggregates["descriptor_residual_policy"].get("mean_travel_dist")) - _float(aggregates["official_checkpoint"].get("mean_travel_dist")),
            }
            candidate_reports.append(
                {
                    "candidate_id": cid,
                    "source_quality": float(record.get("quality", 0.0)),
                    "selection_score": _record_selection_score(record, selection),
                    "descriptor_prime": descriptor,
                    "descriptor_prime_cell": official_descriptor_cell_id(tuple(float(x) for x in descriptor[:4])),
                    "official_params": params,
                    "policy_aggregates": aggregates,
                    "deltas": deltas,
                    "safe_action_summary": safe_summary,
                    "gate": pass_report,
                    "pass_filter": bool(pass_report["pass"]),
                    "per_map_deltas": _delta_rows(policy_rows),
                    "policy_rows": policy_rows,
                }
            )

        transition_path = output_dir / "marvel_a9_residual_p0_runner_transitions.jsonl"
        episode_path = output_dir / "marvel_a9_residual_p0_runner_episodes.jsonl"
        transition_count = write_replay_jsonl(transition_path, all_transition_records)
        episode_count = write_replay_jsonl(episode_path, all_episode_records)
        selected = [row["candidate_id"] for row in candidate_reports if row.get("pass_filter")]

        payload.update(
            {
                "ok": True,
                "elapsed_s": time.time() - start,
                "source_run": str(source_run),
                "marvel_root": str(marvel_root),
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_episode": int(checkpoint.get("episode", -1)),
                "config": {
                    "eval_map_indices": eval_maps,
                    "seed_mode": str(args.seed_mode),
                    "seed": seed,
                    "max_episode_step": max_episode_step,
                    "num_sim_steps": num_sim_steps,
                    "eval_device": str(device),
                },
                "descriptor_target_contract": {
                    "mode": descriptor_mode,
                    "names": list(OFFICIAL_DESCRIPTOR_NAMES),
                },
                "safe_action_contract": {
                    "mode": safe_mode,
                    "top_k": safe_top_k,
                    "logp_margin": safe_margin,
                    "official_gap_fallback_threshold": gap_fallback_threshold,
                    "boundary": "Constrains residual eval actions only; optional official-gap fallback is a diagnostic confidence gate, not a formal safety certificate.",
                },
                "residual_contract": {
                    "hidden_dim": hidden_dim,
                    "residual_alpha": residual_alpha,
                    "z_budget": z_budget,
                    "snd_desired": snd_desired,
                },
                "thresholds": {
                    "min_score_delta": float(args.min_score_delta),
                    "min_quality_delta": float(args.min_quality_delta),
                    "min_explored_delta": float(args.min_explored_delta),
                    "min_success_delta": float(args.min_success_delta),
                    "max_overlap_delta": float(args.max_overlap_delta),
                    "min_safe_exec_rate": float(args.min_safe_exec_rate),
                    "min_changed_rate": float(args.min_changed_rate),
                },
                "replay": {
                    "transition_replay_path": str(transition_path),
                    "episode_replay_path": str(episode_path),
                    "transition_count": int(transition_count),
                    "episode_count": int(episode_count),
                    "schema_ok": True,
                    "schema_validation_errors": all_validation_errors,
                },
                "candidate_reports": candidate_reports,
                "selected_candidate_ids": selected,
                "selected_count": len(selected),
                "ready_for_official_p0_review": bool(selected),
                "official_scaleup_allowed": False,
                "decision": "a9_residual_p0_runner_passed_for_review" if selected else "a9_residual_p0_runner_failed",
                "boundary": (
                    "Fresh A9 residual-policy P0 repair runner. This is not the "
                    "full paper gate and does not authorize b80/b120/b160, 10-seed "
                    "main tables, or official MARVEL success claims."
                ),
            }
        )
    except Exception as exc:
        payload.update(
            {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "official_scaleup_allowed": False,
                "decision": "a9_residual_p0_runner_error",
            }
        )
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_path

    json_path = output_dir / "marvel_a9_residual_p0_runner.json"
    md_path = output_dir / "marvel_a9_residual_p0_runner.md"
    jsonable = _jsonable(payload)
    write_json(json_path, jsonable)
    _write_markdown(md_path, jsonable)
    print(
        json.dumps(
            {
                "json": str(json_path),
                "md": str(md_path),
                "ok": bool(payload.get("ok")),
                "decision": payload.get("decision"),
                "selected_count": payload.get("selected_count", 0),
                "official_scaleup_allowed": False,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if payload.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
