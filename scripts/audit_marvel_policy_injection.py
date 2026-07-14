"""Audit whether MARVEL TestWorker can run a candidate-specific policy object.

Patch111/112 used the official pretrained MARVEL checkpoint and mapped MD-QD
genes only to exposed TestWorker parameters. This script tests the next
credibility step: inject a MARVEL-compatible policy object whose action logits
are generated from candidate genes, then run it through the unmodified official
TestWorker.

The injected policy is a deterministic heuristic wrapper, not a trained MARVEL
PolicyNet and not a direct injection of local MD-QD/MAPPO checkpoints. Its role
is to verify the official API path and quantify the boundary for future
candidate-policy retraining or distillation.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from mdqd.io import read_jsonl, write_json
from scripts.run_marvel_official_candidates import (
    _compact_episode_metrics,
    _select_records,
    _selection_score,
    marvel_official_candidate_params,
)
from scripts.run_marvel_official_smoke import _jsonable, _mean


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, help="Run directory containing evaluations.jsonl")
    parser.add_argument("--marvel-root", default="external/public_benchmarks/MARVEL")
    parser.add_argument("--output-dir", default="results/public_benchmarks/marvel_policy_injection_patch113_smoke")
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument(
        "--selection",
        choices=["quality", "coverage", "marvel_proxy", "balanced"],
        default="marvel_proxy",
    )
    parser.add_argument("--map-indices", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-episode-step", type=int, default=12)
    parser.add_argument("--num-sim-steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=113)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--save-gifs", action="store_true")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _norm(value: Any, low: float, high: float) -> float:
    return _clamp((float(value) - low) / max(1e-9, high - low), 0.0, 1.0)


def _candidate_policy_weights(values: dict[str, Any]) -> dict[str, float]:
    coverage = _norm(values.get("coverage_weight", 1.0), 0.2, 2.5)
    progress = _norm(values.get("progress_weight", 1.0), 0.2, 2.5)
    scout = _clamp(float(values.get("scout_ratio", 0.25)), 0.0, 1.0)
    relay = _clamp(float(values.get("relay_ratio", 0.16)), 0.0, 1.0)
    deadline = _clamp(float(values.get("deadline_pressure", 0.35)), 0.0, 1.0)
    communication_penalty = _norm(values.get("communication_penalty", 0.1), 0.02, 0.5)
    time_penalty = _norm(values.get("time_penalty", 0.15), 0.02, 0.6)
    obstacle = _clamp(float(values.get("obstacle_density", 0.25)), 0.0, 1.0)

    return {
        "utility": 0.9 + 1.7 * coverage,
        "frontier": 0.6 + 1.8 * progress + 0.5 * scout,
        "guidepost": 0.25 + 0.85 * relay,
        "dispersion": 0.20 + 0.95 * scout - 0.70 * deadline - 0.35 * time_penalty,
        "heading_novelty": 0.25 + 1.10 * (1.0 - communication_penalty),
        "occupancy_penalty": 0.65 + 0.85 * obstacle,
        "distance_penalty": 0.15 + 0.75 * deadline + 0.55 * time_penalty,
        "temperature": 0.55 + 0.85 * (1.0 - deadline) + 0.35 * scout,
    }


class CandidateHeuristicPolicyNet:  # torch.nn.Module is attached lazily after torch import.
    """Factory marker for static analysis; actual base class is created at runtime."""


def make_candidate_policy_class(torch_module: Any) -> type:
    class _CandidateHeuristicPolicyNet(torch_module.nn.Module):
        def __init__(self, values: dict[str, Any], candidate_id: str):
            super().__init__()
            self.values = dict(values)
            self.candidate_id = str(candidate_id)
            self.weights = _candidate_policy_weights(values)

        def forward(
            self,
            node_inputs,
            node_padding_mask,
            edge_mask,
            current_index,
            current_edge,
            edge_padding_mask,
            frontier_distribution,
            headings_visited,
            neighbor_best_headings,
        ):
            del node_padding_mask, edge_mask, current_index
            device = node_inputs.device
            edge = current_edge.to(device=device, dtype=torch_module.long).squeeze(-1)
            batch_size, edge_count = edge.shape
            feature_count = node_inputs.shape[-1]
            angle_count = frontier_distribution.shape[-1]
            heading_count = neighbor_best_headings.shape[2]

            feature_index = edge.unsqueeze(-1).expand(batch_size, edge_count, feature_count)
            neighbor_features = torch_module.gather(node_inputs, 1, feature_index)
            frontier_index = edge.unsqueeze(-1).expand(batch_size, edge_count, angle_count)
            neighbor_frontier = torch_module.gather(frontier_distribution, 1, frontier_index)
            neighbor_visited = torch_module.gather(headings_visited, 1, frontier_index)

            relative_xy = neighbor_features[..., 0:2]
            distance = torch_module.linalg.norm(relative_xy, dim=-1).clamp(min=0.0, max=4.0)
            utility = neighbor_features[..., 2].clamp(min=0.0, max=4.0)
            guidepost = neighbor_features[..., 3].clamp(min=0.0, max=1.0)
            occupancy = neighbor_features[..., 4].clamp(min=0.0, max=1.0)

            heading_mask = neighbor_best_headings.to(device=device, dtype=node_inputs.dtype)
            frontier_score = (neighbor_frontier.unsqueeze(2) * heading_mask).sum(dim=-1)
            visited_score = (neighbor_visited.unsqueeze(2) * heading_mask).sum(dim=-1).clamp(min=0.0, max=1.0)
            heading_novelty = 1.0 - visited_score

            w = self.weights
            node_score = (
                float(w["utility"]) * utility
                + float(w["guidepost"]) * guidepost
                + float(w["dispersion"]) * distance
                - float(w["occupancy_penalty"]) * occupancy
                - float(w["distance_penalty"]) * distance
            )
            logits = (
                node_score.unsqueeze(-1)
                + float(w["frontier"]) * frontier_score
                + float(w["heading_novelty"]) * heading_novelty
            )
            logits = logits.reshape(batch_size, edge_count * heading_count)

            invalid_edges = edge_padding_mask.to(device=device).bool().squeeze(1)
            invalid_actions = (
                invalid_edges.unsqueeze(-1)
                .expand(batch_size, edge_count, heading_count)
                .reshape(batch_size, edge_count * heading_count)
            )
            if bool(invalid_actions.all(dim=1).any()):
                invalid_actions = invalid_actions.clone()
                invalid_actions[invalid_actions.all(dim=1), :] = False
            logits = logits.masked_fill(invalid_actions, -1.0e9)
            logits = logits / max(1.0e-6, float(w["temperature"]))
            return torch_module.nn.functional.log_softmax(logits, dim=1)

    return _CandidateHeuristicPolicyNet


def _episode_seed(base_seed: int, map_index: int, repeat: int, candidate_index: int, policy_label: str) -> int:
    label_offset = 17 if policy_label == "candidate_heuristic" else 0
    return int(base_seed) + 1009 * int(map_index) + 97 * int(repeat) + 3001 * int(candidate_index) + label_offset


def _run_policy_rows(
    *,
    torch: Any,
    np: Any,
    tw: Any,
    tp: Any,
    policy: Any,
    policy_label: str,
    candidate_index: int,
    params: dict[str, Any],
    map_indices: list[int],
    map_order: list[str],
    repeats: int,
    seed: int,
    device: Any,
    save_gifs: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for map_index in map_indices:
        for repeat in range(int(repeats)):
            episode_seed = _episode_seed(seed, map_index, repeat, candidate_index, policy_label)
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
                meta_agent_id=int(candidate_index),
                policy_net=policy,
                global_step=int(map_index),
                n_agent=int(params["n_agent"]),
                fov=int(params["fov"]),
                sensor_range=float(params["sensor_range"]),
                utility_range=float(params["utility_range"]),
                device=device,
                save_image=bool(save_gifs),
                greedy=bool(params["greedy"]),
            )
            worker.run_episode()
            metrics = _jsonable(worker.perf_metrics)
            rows.append(
                {
                    "policy": policy_label,
                    "map_index": int(map_index),
                    "map_file": str(map_order[int(map_index)]),
                    "repeat": int(repeat),
                    "seed": int(episode_seed),
                    "metrics": metrics,
                    "compact_metrics": _compact_episode_metrics(metrics),
                }
            )
    return rows


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, float]:
    compact = [row["compact_metrics"] for row in rows]
    explored = [float(row["explored_rate"]) for row in compact]
    success = [float(row["success_rate"]) for row in compact]
    travel = [float(row["travel_dist"]) for row in compact]
    overlap = [float(row["mean_overlap_ratio"]) for row in compact]
    return {
        "mean_explored_rate": _mean(explored),
        "mean_success_rate": _mean(success),
        "mean_travel_dist": _mean(travel),
        "mean_overlap_ratio": _mean(overlap),
        "mean_injected_policy_score": 0.75 * _mean(explored) + 0.20 * _mean(success) - 0.05 * _mean(overlap),
    }


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Patch113 MARVEL Policy Injection Audit",
        "",
        f"OK: `{report.get('ok')}`",
        f"Source run: `{report.get('source_run')}`",
        f"Official backend: `{report.get('official_backend')}`",
        "",
        "| Candidate | Policy | Explored | Success | Overlap | Score |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for item in report.get("candidate_summaries", []):
        for policy_label, aggregate in sorted((item.get("policy_aggregates") or {}).items()):
            lines.append(
                "| "
                f"`{item.get('candidate_id')}` | "
                f"{policy_label} | "
                f"{float(aggregate.get('mean_explored_rate', 0.0)):.6f} | "
                f"{float(aggregate.get('mean_success_rate', 0.0)):.6f} | "
                f"{float(aggregate.get('mean_overlap_ratio', 0.0)):.6f} | "
                f"{float(aggregate.get('mean_injected_policy_score', 0.0)):.6f} |"
            )
    lines.extend(
        [
            "",
            "Decision boundary:",
            "",
            "- `candidate_heuristic` is a candidate-specific policy object injected into official MARVEL TestWorker.",
            "- It is not the official pretrained checkpoint and not a trained MARVEL neural policy.",
            "- Direct local MD-QD/MAPPO checkpoint injection remains unsupported because the observation/action contracts differ.",
            "- This closes the API feasibility question only; paper claims still need retraining or distillation before calling it a candidate-policy official benchmark.",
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
        "schema": "md_qd_swarm_marvel_policy_injection_audit_v1",
        "source_run": str(source_run),
        "marvel_root": str(marvel_root),
        "official_backend": "unmodified MARVEL TestWorker",
        "policy_injection_status": "candidate_heuristic_policy_object_injected",
        "direct_mdqd_checkpoint_status": "unsupported_without_MARVEL_policy_distillation_or_retraining",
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
        map_indices = [int(item) for item in args.map_indices]
        for map_index in map_indices:
            if map_index < 0 or map_index >= len(map_order):
                raise ValueError(f"map index {map_index} outside maps_test size {len(map_order)}")

        device = torch.device(args.device)
        official_policy = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
        checkpoint_path = marvel_root / tp.load_path / "checkpoint.pth"
        checkpoint = torch.load(checkpoint_path, map_location=device)
        official_policy.load_state_dict(checkpoint["policy_model"])
        official_policy.eval()

        candidate_policy_cls = make_candidate_policy_class(torch)

        tw.SAVE_GIFS = bool(args.save_gifs)
        tp.SAVE_GIFS = bool(args.save_gifs)

        start = time.time()
        candidate_rows = []
        for candidate_index, record in enumerate(selected):
            cid = str(record["candidate_id"])
            values = dict(record.get("values") or {})
            params = marvel_official_candidate_params(
                values,
                max_episode_step=int(args.max_episode_step),
                num_sim_steps=int(args.num_sim_steps),
            )
            candidate_policy = candidate_policy_cls(values, cid).to(device)
            candidate_policy.eval()

            official_rows = _run_policy_rows(
                torch=torch,
                np=np,
                tw=tw,
                tp=tp,
                policy=official_policy,
                policy_label="official_checkpoint",
                candidate_index=candidate_index,
                params=params,
                map_indices=map_indices,
                map_order=map_order,
                repeats=int(args.repeats),
                seed=int(args.seed),
                device=device,
                save_gifs=bool(args.save_gifs),
            )
            injected_rows = _run_policy_rows(
                torch=torch,
                np=np,
                tw=tw,
                tp=tp,
                policy=candidate_policy,
                policy_label="candidate_heuristic",
                candidate_index=candidate_index,
                params=params,
                map_indices=map_indices,
                map_order=map_order,
                repeats=int(args.repeats),
                seed=int(args.seed),
                device=device,
                save_gifs=bool(args.save_gifs),
            )

            official_aggregate = _aggregate(official_rows)
            injected_aggregate = _aggregate(injected_rows)
            candidate_rows.append(
                {
                    "candidate_id": cid,
                    "source_quality": float(record.get("quality", 0.0)),
                    "selection": str(args.selection),
                    "selection_score": _selection_score(record, str(args.selection)),
                    "source_metrics": record.get("metrics", {}),
                    "source_descriptor": record.get("descriptor", {}),
                    "official_params": params,
                    "candidate_policy_weights": _candidate_policy_weights(values),
                    "policy_aggregates": {
                        "official_checkpoint": official_aggregate,
                        "candidate_heuristic": injected_aggregate,
                    },
                    "episodes": official_rows + injected_rows,
                }
            )

        report.update(
            {
                "ok": True,
                "elapsed_s": time.time() - start,
                "device": str(device),
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_episode": int(checkpoint.get("episode", -1)),
                "candidate_count": len(candidate_rows),
                "map_order_sample": [str(map_order[idx]) for idx in map_indices],
                "candidate_summaries": candidate_rows,
                "claim_boundary": [
                    "Official MARVEL TestWorker accepts a candidate-specific policy object.",
                    "The injected policy in this audit is a deterministic candidate-gene heuristic, not a trained MARVEL checkpoint.",
                    "Direct injection of local MD-QD/MAPPO checkpoints is still unsupported because MARVEL observations and action logits use a different graph/frontier contract.",
                    "Use this as API feasibility and sensitivity evidence, not as final policy-level MARVEL benchmark superiority.",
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

    json_path = output_dir / "marvel_policy_injection_audit.json"
    md_path = output_dir / "marvel_policy_injection_audit.md"
    jsonable_report = _jsonable(report)
    write_json(json_path, jsonable_report)
    _write_markdown(md_path, jsonable_report)
    print(json.dumps({"json": str(json_path), "md": str(md_path), "ok": report.get("ok")}, indent=2))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
