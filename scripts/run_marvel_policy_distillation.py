"""Distill a candidate-conditioned MARVEL-compatible PolicyNet smoke.

Patch113 proved that official MARVEL TestWorker can execute a candidate-specific
policy object, but that object was a heuristic wrapper rather than a MARVEL
PolicyNet checkpoint. This script tests the next bridge: collect official
TestWorker observations, build a candidate-conditioned blended target
distribution, fine-tune a MARVEL PolicyNet by supervised KL distillation, and
evaluate the resulting PolicyNet in the same official TestWorker path.

This is not MARVEL RL retraining and not a performance claim. It is a minimal
checkpoint-compatibility smoke for future candidate-policy official evaluation.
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
from scripts.audit_marvel_policy_injection import make_candidate_policy_class
from scripts.run_marvel_official_candidates import (
    _select_records,
    _selection_score,
    marvel_official_candidate_params,
)
from scripts.run_marvel_official_smoke import _jsonable, _mean


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, help="Run directory containing evaluations.jsonl")
    parser.add_argument("--marvel-root", default="external/public_benchmarks/MARVEL")
    parser.add_argument("--output-dir", default="results/public_benchmarks/marvel_policy_distillation_patch114_mdqd_s7")
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument(
        "--selection",
        choices=["quality", "coverage", "marvel_proxy", "balanced"],
        default="marvel_proxy",
    )
    parser.add_argument("--map-indices", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--eval-map-indices", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--max-episode-step", type=int, default=10)
    parser.add_argument("--num-sim-steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=114)
    parser.add_argument("--collect-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--train-device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--eval-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--max-samples", type=int, default=80)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--blend-alpha", type=float, default=0.25)
    parser.add_argument("--save-gifs", action="store_true")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _compact_episode_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    overlap_hist = metrics.get("overlap_ratio_history") or []
    explored_hist = metrics.get("explored_rate_history") or []
    return {
        "travel_dist": float(metrics.get("travel_dist", 0.0)),
        "explored_rate": float(metrics.get("explored_rate", 0.0)),
        "success_rate": 1.0 if bool(metrics.get("success_rate", False)) else 0.0,
        "mean_overlap_ratio": _mean([float(item) for item in overlap_hist]) if overlap_hist else 0.0,
        "final_overlap_ratio": float(overlap_hist[-1]) if overlap_hist else 0.0,
        "explored_rate_history_len": len(explored_hist),
    }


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
        "mean_policy_score": 0.75 * _mean(explored) + 0.20 * _mean(success) - 0.05 * _mean(overlap),
    }


class ObservationRecorder:
    def __init__(self, torch: Any, official_policy: Any, candidate_policy: Any, blend_alpha: float, max_samples: int):
        self.torch = torch
        self.official_policy = official_policy
        self.candidate_policy = candidate_policy
        self.blend_alpha = max(0.0, min(1.0, float(blend_alpha)))
        self.max_samples = int(max_samples)
        self.samples: list[tuple[list[Any], Any]] = []

    def __call__(self, *observation):
        with self.torch.no_grad():
            official_logp = self.official_policy(*observation)
            candidate_logp = self.candidate_policy(*observation)
            official_prob = official_logp.exp()
            candidate_prob = candidate_logp.exp()
            target_prob = (1.0 - self.blend_alpha) * official_prob + self.blend_alpha * candidate_prob
            target_prob = target_prob / target_prob.sum(dim=1, keepdim=True).clamp_min(1.0e-9)
            if len(self.samples) < self.max_samples:
                self.samples.append(
                    (
                        [item.detach().cpu().clone() for item in observation],
                        target_prob.detach().cpu().clone(),
                    )
                )
            return official_logp


def _run_worker_rows(
    *,
    torch: Any,
    np: Any,
    tw: Any,
    tp: Any,
    policy: Any,
    policy_label: str,
    params: dict[str, Any],
    map_indices: list[int],
    map_order: list[str],
    seed: int,
    device: Any,
    save_gifs: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    label_offsets = {
        "collector_official_actions": 11,
        "official_checkpoint": 23,
        "candidate_heuristic": 37,
        "distilled_policynet": 53,
    }
    for map_index in map_indices:
        episode_seed = int(seed) + int(map_index) * 1009 + int(label_offsets.get(policy_label, 71))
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
            meta_agent_id=0,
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
                "seed": int(episode_seed),
                "metrics": metrics,
                "compact_metrics": _compact_episode_metrics(metrics),
            }
        )
    return rows


def _distill_policy(
    *,
    torch: Any,
    student: Any,
    samples: list[tuple[list[Any], Any]],
    train_device: Any,
    epochs: int,
    learning_rate: float,
) -> dict[str, Any]:
    student.to(train_device)
    student.train()
    optimizer = torch.optim.Adam(student.parameters(), lr=float(learning_rate))
    epoch_losses: list[float] = []
    for epoch in range(int(epochs)):
        rng = random.Random(1000 + epoch)
        order = list(range(len(samples)))
        rng.shuffle(order)
        total = 0.0
        count = 0
        for sample_index in order:
            observation_cpu, target_prob_cpu = samples[sample_index]
            observation = [item.to(train_device) for item in observation_cpu]
            target_prob = target_prob_cpu.to(train_device)
            student_logp = student(*observation)
            loss = torch.sum(target_prob * (target_prob.clamp_min(1.0e-9).log() - student_logp), dim=1).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=10.0)
            optimizer.step()
            total += float(loss.detach().cpu().item())
            count += 1
        epoch_losses.append(total / max(1, count))
    student.eval()
    return {
        "sample_count": len(samples),
        "epochs": int(epochs),
        "learning_rate": float(learning_rate),
        "epoch_losses": epoch_losses,
        "final_loss": epoch_losses[-1] if epoch_losses else None,
    }


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Patch114 MARVEL PolicyNet Distillation Smoke",
        "",
        f"OK: `{report.get('ok')}`",
        f"Candidate: `{report.get('candidate_id')}`",
        f"Distillation samples: `{(report.get('distillation') or {}).get('sample_count')}`",
        f"Final KL loss: `{(report.get('distillation') or {}).get('final_loss')}`",
        "",
        "| Policy | Explored | Success | Overlap | Score |",
        "|---|---:|---:|---:|---:|",
    ]
    for policy_label, aggregate in sorted((report.get("policy_aggregates") or {}).items()):
        lines.append(
            "| "
            f"{policy_label} | "
            f"{float(aggregate.get('mean_explored_rate', 0.0)):.6f} | "
            f"{float(aggregate.get('mean_success_rate', 0.0)):.6f} | "
            f"{float(aggregate.get('mean_overlap_ratio', 0.0)):.6f} | "
            f"{float(aggregate.get('mean_policy_score', 0.0)):.6f} |"
        )
    lines.extend(
        [
            "",
            "Decision boundary:",
            "",
            "- This is a MARVEL-compatible PolicyNet checkpoint smoke, not MARVEL RL retraining.",
            "- The target is a blended official-checkpoint/candidate-heuristic distribution, so the result should be read as a candidate-conditioned distillation path.",
            "- It should not be claimed as candidate-policy superiority unless a larger official evaluation beats the official checkpoint and vetted baselines.",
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
        "schema": "md_qd_swarm_marvel_policy_distillation_smoke_v1",
        "source_run": str(source_run),
        "marvel_root": str(marvel_root),
        "ok": False,
        "config": vars(args),
    }

    old_cwd = Path.cwd()
    try:
        records = read_jsonl(source_run / "evaluations.jsonl")
        selected = _select_records(records, int(args.top_k), str(args.selection))
        if not selected:
            raise RuntimeError(f"No candidate records found in {source_run}")
        record = selected[0]
        cid = str(record["candidate_id"])
        values = dict(record.get("values") or {})
        params = marvel_official_candidate_params(
            values,
            max_episode_step=int(args.max_episode_step),
            num_sim_steps=int(args.num_sim_steps),
        )

        os.environ.setdefault("MPLBACKEND", "Agg")
        os.chdir(marvel_root)
        sys.path.insert(0, str(marvel_root))

        import numpy as np
        import torch
        import test_parameter as tp
        import utils.test_worker as tw
        from utils.model import PolicyNet

        if args.collect_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA collect-device requested but torch.cuda.is_available() is false")
        if args.train_device == "cuda" and not torch.cuda.is_available():
            args.train_device = "cpu"
        if args.eval_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA eval-device requested but torch.cuda.is_available() is false")

        map_order = list(os.listdir("maps_test"))
        map_indices = [int(item) for item in args.map_indices]
        eval_map_indices = [int(item) for item in args.eval_map_indices]
        for map_index in sorted(set(map_indices + eval_map_indices)):
            if map_index < 0 or map_index >= len(map_order):
                raise ValueError(f"map index {map_index} outside maps_test size {len(map_order)}")

        checkpoint_path = marvel_root / tp.load_path / "checkpoint.pth"
        collect_device = torch.device(args.collect_device)
        train_device = torch.device(args.train_device)
        eval_device = torch.device(args.eval_device)

        checkpoint = torch.load(checkpoint_path, map_location=collect_device)
        official_policy = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(collect_device)
        official_policy.load_state_dict(checkpoint["policy_model"])
        official_policy.eval()

        candidate_policy_cls = make_candidate_policy_class(torch)
        candidate_policy = candidate_policy_cls(values, cid).to(collect_device)
        candidate_policy.eval()

        tw.SAVE_GIFS = bool(args.save_gifs)
        tp.SAVE_GIFS = bool(args.save_gifs)

        recorder = ObservationRecorder(
            torch,
            official_policy=official_policy,
            candidate_policy=candidate_policy,
            blend_alpha=float(args.blend_alpha),
            max_samples=int(args.max_samples),
        )
        start = time.time()
        _run_worker_rows(
            torch=torch,
            np=np,
            tw=tw,
            tp=tp,
            policy=recorder,
            policy_label="collector_official_actions",
            params=params,
            map_indices=map_indices,
            map_order=map_order,
            seed=int(args.seed),
            device=collect_device,
            save_gifs=bool(args.save_gifs),
        )

        student = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN)
        student.load_state_dict(checkpoint["policy_model"])
        distillation = _distill_policy(
            torch=torch,
            student=student,
            samples=recorder.samples,
            train_device=train_device,
            epochs=int(args.epochs),
            learning_rate=float(args.learning_rate),
        )
        distilled_checkpoint_path = output_dir / "candidate_distilled_policy_checkpoint.pth"
        torch.save(
            {
                "policy_model": {k: v.detach().cpu() for k, v in student.state_dict().items()},
                "source_official_checkpoint": str(checkpoint_path),
                "candidate_id": cid,
                "distillation": distillation,
            },
            distilled_checkpoint_path,
        )

        official_eval = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(eval_device)
        official_eval.load_state_dict(checkpoint["policy_model"])
        official_eval.eval()

        candidate_eval = candidate_policy_cls(values, cid).to(eval_device)
        candidate_eval.eval()

        distilled_eval = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(eval_device)
        distilled_eval.load_state_dict(student.cpu().state_dict())
        distilled_eval.to(eval_device)
        distilled_eval.eval()

        policy_rows = {
            "official_checkpoint": _run_worker_rows(
                torch=torch,
                np=np,
                tw=tw,
                tp=tp,
                policy=official_eval,
                policy_label="official_checkpoint",
                params=params,
                map_indices=eval_map_indices,
                map_order=map_order,
                seed=int(args.seed) + 100,
                device=eval_device,
                save_gifs=bool(args.save_gifs),
            ),
            "candidate_heuristic": _run_worker_rows(
                torch=torch,
                np=np,
                tw=tw,
                tp=tp,
                policy=candidate_eval,
                policy_label="candidate_heuristic",
                params=params,
                map_indices=eval_map_indices,
                map_order=map_order,
                seed=int(args.seed) + 100,
                device=eval_device,
                save_gifs=bool(args.save_gifs),
            ),
            "distilled_policynet": _run_worker_rows(
                torch=torch,
                np=np,
                tw=tw,
                tp=tp,
                policy=distilled_eval,
                policy_label="distilled_policynet",
                params=params,
                map_indices=eval_map_indices,
                map_order=map_order,
                seed=int(args.seed) + 100,
                device=eval_device,
                save_gifs=bool(args.save_gifs),
            ),
        }

        report.update(
            {
                "ok": True,
                "elapsed_s": time.time() - start,
                "candidate_id": cid,
                "source_quality": float(record.get("quality", 0.0)),
                "selection_score": _selection_score(record, str(args.selection)),
                "official_params": params,
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_episode": int(checkpoint.get("episode", -1)),
                "distilled_checkpoint_path": str(distilled_checkpoint_path),
                "effective_devices": {
                    "collect_device": str(collect_device),
                    "train_device": str(train_device),
                    "eval_device": str(eval_device),
                    "cuda_available": bool(torch.cuda.is_available()),
                    "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                },
                "distillation": distillation,
                "policy_aggregates": {label: _aggregate(rows) for label, rows in policy_rows.items()},
                "policy_rows": policy_rows,
                "claim_boundary": [
                    "MARVEL-compatible PolicyNet checkpoint is produced by supervised distillation, not RL retraining.",
                    "The distillation target blends the official checkpoint and candidate heuristic, so it is a bridge feasibility result.",
                    "Do not claim policy-level MARVEL superiority unless larger official evaluations beat the official checkpoint and baselines.",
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

    json_path = output_dir / "marvel_policy_distillation_smoke.json"
    md_path = output_dir / "marvel_policy_distillation_smoke.md"
    jsonable_report = _jsonable(report)
    write_json(json_path, jsonable_report)
    _write_markdown(md_path, jsonable_report)
    print(json.dumps({"json": str(json_path), "md": str(md_path), "ok": report.get("ok")}, indent=2))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
