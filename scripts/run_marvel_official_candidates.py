"""Evaluate selected candidates through the official MARVEL TestWorker path.

This is a parameter bridge, not policy injection. Candidate genes are mapped to
official MARVEL TestWorker parameters, while the executed policy remains the
official pretrained MARVEL checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from mdqd.io import read_jsonl, write_json
from scripts.run_marvel_official_smoke import _jsonable, _mean


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, help="Run directory containing evaluations.jsonl")
    parser.add_argument("--marvel-root", default="external/public_benchmarks/MARVEL")
    parser.add_argument("--output-dir", default="results/public_benchmarks/marvel_official_candidates_latest")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--selection",
        choices=["quality", "coverage", "marvel_proxy", "balanced"],
        default="quality",
    )
    parser.add_argument("--map-indices", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-episode-step", type=int, default=16)
    parser.add_argument("--num-sim-steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--save-gifs", action="store_true")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _norm(value: Any, low: float, high: float) -> float:
    return _clamp((float(value) - low) / max(1e-9, high - low), 0.0, 1.0)


def _stable_seed(*parts: Any) -> int:
    digest = hashlib.sha1("|".join(str(part) for part in parts).encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _selection_score(record: dict[str, Any], selection: str) -> float:
    metrics = record.get("metrics") or {}
    quality = float(record.get("quality", 0.0))
    coverage = float(metrics.get("coverage_rate", 0.0))
    fov_score = float(metrics.get("constrained_fov_score", metrics.get("search_efficiency", 0.0)))
    duplicate = float(metrics.get("duplicate_coverage", 0.0))
    violation = float(metrics.get("constraint_violation", 0.0))
    if selection == "coverage":
        return coverage - 0.15 * duplicate - 0.25 * violation
    if selection == "marvel_proxy":
        return fov_score + 0.35 * coverage - 0.12 * duplicate - 0.25 * violation
    if selection == "balanced":
        descriptor = (record.get("descriptor") or {}).get("values") or []
        descriptor_bonus = sum(abs(float(item) - 0.5) for item in descriptor[:4]) / 4.0 if descriptor else 0.0
        return 0.55 * quality + 0.35 * fov_score + 0.10 * descriptor_bonus - 0.20 * violation
    return quality


def _select_records(records: list[dict[str, Any]], top_k: int, selection: str) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in sorted(records, key=lambda item: _selection_score(item, selection), reverse=True):
        cid = str(record.get("candidate_id", ""))
        if not cid or cid in seen:
            continue
        selected.append(record)
        seen.add(cid)
        if len(selected) >= top_k:
            break
    return selected


def marvel_official_candidate_params(
    values: dict[str, Any],
    *,
    max_episode_step: int,
    num_sim_steps: int,
) -> dict[str, Any]:
    """Map MD-QD genes to the MARVEL TestWorker parameters it can actually use."""

    coverage = _norm(values.get("coverage_weight", 1.0), 0.2, 2.5)
    progress = _norm(values.get("progress_weight", 1.0), 0.2, 2.5)
    obstacle = _clamp(float(values.get("obstacle_density", 0.25)), 0.0, 1.0)
    deadline = _clamp(float(values.get("deadline_pressure", 0.3)), 0.0, 1.0)
    scout = _clamp(float(values.get("scout_ratio", 0.24)), 0.0, 1.0)
    relay = _clamp(float(values.get("relay_ratio", 0.16)), 0.0, 1.0)
    agent_schedule = _clamp(float(values.get("agent_count_schedule", 0.5)), 0.0, 1.0)
    top_k = _clamp(float(values.get("neighbor_top_k", 4)), 1.0, 8.0)

    n_agent = int(round(2.0 + 1.4 * agent_schedule + 0.6 * ((top_k - 1.0) / 7.0)))
    n_agent = int(_clamp(n_agent, 2, 4))
    fov = int(round(62.0 + 58.0 * coverage + 22.0 * scout + 12.0 * progress - 18.0 * deadline))
    fov = int(_clamp(fov, 60, 150))
    sensor_range = _clamp(7.0 + 4.5 * coverage + 2.0 * (1.0 - obstacle) + 1.2 * scout - 1.0 * deadline, 6.0, 16.0)
    utility_range = _clamp(0.72 * sensor_range + 2.8 * progress + 1.8 * relay, 4.0, 18.0)
    return {
        "n_agent": n_agent,
        "fov": fov,
        "sensor_range": float(sensor_range),
        "utility_range": float(utility_range),
        "max_episode_step": int(max_episode_step),
        "num_sim_steps": int(num_sim_steps),
        "greedy": True,
        "mapping_note": "candidate genes mapped to official TestWorker parameters; policy is official pretrained MARVEL checkpoint",
    }


def _compact_episode_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    overlap_hist = metrics.get("overlap_ratio_history") or []
    explored_hist = metrics.get("explored_rate_history") or []
    length_hist = metrics.get("length_history") or []
    return {
        "travel_dist": float(metrics.get("travel_dist", 0.0)),
        "explored_rate": float(metrics.get("explored_rate", 0.0)),
        "success_rate": 1.0 if bool(metrics.get("success_rate", False)) else 0.0,
        "mean_overlap_ratio": _mean([float(item) for item in overlap_hist]) if overlap_hist else 0.0,
        "final_overlap_ratio": float(overlap_hist[-1]) if overlap_hist else 0.0,
        "explored_rate_history_len": len(explored_hist),
        "length_history_len": len(length_hist),
        "dist_to_0_90": metrics.get("dist_to_0_90", []),
    }


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# MARVEL Official Candidate Parameter Bridge",
        "",
        f"Source run: `{report.get('source_run')}`",
        f"Official backend: `{report.get('official_backend')}`",
        f"OK: `{report.get('ok')}`",
        "",
        "| Candidate | Source quality | Selection score | Agents | FOV | Sensor | Utility | Explored | Success | Overlap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report.get("candidate_summaries", []):
        p = item.get("official_params", {})
        agg = item.get("aggregate", {})
        lines.append(
            "| "
            f"`{item.get('candidate_id')}` | "
            f"{float(item.get('source_quality', 0.0)):.4f} | "
            f"{float(item.get('selection_score', 0.0)):.4f} | "
            f"{int(p.get('n_agent', 0))} | "
            f"{int(p.get('fov', 0))} | "
            f"{float(p.get('sensor_range', 0.0)):.2f} | "
            f"{float(p.get('utility_range', 0.0)):.2f} | "
            f"{float(agg.get('mean_explored_rate', 0.0)):.4f} | "
            f"{float(agg.get('mean_success_rate', 0.0)):.4f} | "
            f"{float(agg.get('mean_overlap_ratio', 0.0)):.4f} |"
        )
    lines.extend(
        [
            "",
            "Notes:",
            "",
            "- This is an official MARVEL TestWorker parameter bridge, not candidate-policy injection.",
            "- The executed policy is the official pretrained MARVEL checkpoint for every candidate.",
            "- Candidate genes only affect official parameters exposed by TestWorker: agents, field of view, sensor range, and utility range.",
            "- Episode step count and simulation substeps are held fixed by default to avoid confusing budget with policy quality.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    source_run = Path(args.source_run)
    if not source_run.is_absolute():
        source_run = root / source_run
    marvel_root = (root / args.marvel_root).resolve()
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "schema": "md_qd_swarm_marvel_official_candidate_parameter_bridge_v1",
        "source_run": str(source_run),
        "marvel_root": str(marvel_root),
        "official_backend": "MARVEL TestWorker + official pretrained PolicyNet checkpoint",
        "candidate_injection": "official_parameter_bridge_only",
        "candidate_policy_status": "not_injected; official checkpoint is shared by all candidate evaluations",
        "ok": False,
        "config": {
            "top_k": int(args.top_k),
            "selection": str(args.selection),
            "map_indices": [int(item) for item in args.map_indices],
            "repeats": int(args.repeats),
            "max_episode_step": int(args.max_episode_step),
            "num_sim_steps": int(args.num_sim_steps),
            "seed": int(args.seed),
            "device": str(args.device),
        },
    }

    old_cwd = Path.cwd()
    try:
        records = read_jsonl(source_run / "evaluations.jsonl")
        selected = _select_records(records, int(args.top_k), str(args.selection))
        if not selected:
            raise RuntimeError(f"No candidate records found in {source_run}")

        os.environ.setdefault("MPLBACKEND", "Agg")
        os.chdir(marvel_root)
        sys.path.insert(0, str(marvel_root))

        import numpy as np
        import torch
        import test_parameter as tp
        import utils.test_worker as tw
        from utils.model import PolicyNet

        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")

        map_order = list(os.listdir("maps_test"))
        for map_index in args.map_indices:
            if int(map_index) < 0 or int(map_index) >= len(map_order):
                raise ValueError(f"map index {map_index} outside maps_test size {len(map_order)}")

        device = torch.device(args.device)
        policy = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
        checkpoint_path = marvel_root / tp.load_path / "checkpoint.pth"
        checkpoint = torch.load(checkpoint_path, map_location=device)
        policy.load_state_dict(checkpoint["policy_model"])
        policy.eval()

        tw.SAVE_GIFS = bool(args.save_gifs)
        tp.SAVE_GIFS = bool(args.save_gifs)

        start = time.time()
        candidate_rows = []
        for record_index, record in enumerate(selected):
            cid = str(record["candidate_id"])
            values = dict(record.get("values") or {})
            params = marvel_official_candidate_params(
                values,
                max_episode_step=int(args.max_episode_step),
                num_sim_steps=int(args.num_sim_steps),
            )
            episode_rows = []
            for map_index in args.map_indices:
                for repeat in range(int(args.repeats)):
                    episode_seed = int(args.seed) + 1009 * int(map_index) + 97 * int(repeat)
                    random.seed(episode_seed)
                    np.random.seed(episode_seed)
                    torch.manual_seed(episode_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(episode_seed)

                    tw.MAX_EPISODE_STEP = int(params["max_episode_step"])
                    tw.NUM_SIM_STEPS = int(params["num_sim_steps"])
                    tp.MAX_EPISODE_STEP = int(params["max_episode_step"])
                    tp.NUM_SIM_STEPS = int(params["num_sim_steps"])

                    worker = tw.TestWorker(
                        meta_agent_id=record_index,
                        policy_net=policy,
                        global_step=int(map_index),
                        n_agent=int(params["n_agent"]),
                        fov=int(params["fov"]),
                        sensor_range=float(params["sensor_range"]),
                        utility_range=float(params["utility_range"]),
                        device=device,
                        save_image=bool(args.save_gifs),
                        greedy=bool(params["greedy"]),
                    )
                    worker.run_episode()
                    metrics = _jsonable(worker.perf_metrics)
                    episode_rows.append(
                        {
                            "map_index": int(map_index),
                            "map_file": str(map_order[int(map_index)]),
                            "repeat": int(repeat),
                            "seed": int(episode_seed),
                            "metrics": metrics,
                            "compact_metrics": _compact_episode_metrics(metrics),
                        }
                    )

            compact = [row["compact_metrics"] for row in episode_rows]
            explored = [float(row["explored_rate"]) for row in compact]
            success = [float(row["success_rate"]) for row in compact]
            travel = [float(row["travel_dist"]) for row in compact]
            overlap = [float(row["mean_overlap_ratio"]) for row in compact]
            aggregate = {
                "mean_explored_rate": _mean(explored),
                "mean_success_rate": _mean(success),
                "mean_travel_dist": _mean(travel),
                "mean_overlap_ratio": _mean(overlap),
                "mean_parameter_bridge_score": 0.75 * _mean(explored) + 0.20 * _mean(success) - 0.05 * _mean(overlap),
            }
            candidate_rows.append(
                {
                    "candidate_id": cid,
                    "source_quality": float(record.get("quality", 0.0)),
                    "selection": str(args.selection),
                    "selection_score": _selection_score(record, str(args.selection)),
                    "source_metrics": record.get("metrics", {}),
                    "source_descriptor": record.get("descriptor", {}),
                    "official_params": params,
                    "aggregate": aggregate,
                    "episodes": episode_rows,
                }
            )

        report.update(
            {
                "ok": True,
                "elapsed_s": time.time() - start,
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_episode": int(checkpoint.get("episode", -1)),
                "map_order_sample": [str(map_order[int(idx)]) for idx in args.map_indices],
                "candidate_count": len(candidate_rows),
                "candidate_summaries": candidate_rows,
                "claim_boundary": [
                    "Official MARVEL policy checkpoint is reused; MD-QD candidate neural policies are not injected.",
                    "This bridge tests whether MD-QD candidate genes map to official MARVEL parameter regimes with different official outcomes.",
                    "Use as sanity and sensitivity evidence, not as full official MARVEL outer-loop evaluation.",
                ],
            }
        )
    except Exception as exc:
        report.update(
            {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        )
    finally:
        os.chdir(old_cwd)

    json_path = output_dir / "marvel_official_candidate_bridge.json"
    md_path = output_dir / "marvel_official_candidate_bridge.md"
    jsonable_report = _jsonable(report)
    write_json(json_path, jsonable_report)
    _write_markdown(md_path, jsonable_report)
    print(json.dumps({"json": str(json_path), "md": str(md_path), "ok": report.get("ok")}, indent=2))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
