"""Guarded MARVEL PolicyNet distillation matrix.

Patch114 showed that a candidate-conditioned MARVEL-compatible PolicyNet can be
produced by supervised distillation, but the distilled checkpoint still trailed
the official pretrained checkpoint. This Patch115 script makes that boundary
explicit: sweep a small set of distillation variants, evaluate every produced
checkpoint through the unmodified official MARVEL TestWorker, and only allow a
candidate-distilled checkpoint to be selected if it passes a no-degrade guard
against the official checkpoint.

The guard is deliberately conservative. If no distilled checkpoint beats or ties
the official checkpoint under the same short-horizon official evaluation, the
selected policy remains the official checkpoint and the candidate route is kept
as translation evidence only.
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
from scripts.run_marvel_official_smoke import _jsonable
from scripts.run_marvel_policy_distillation import _aggregate, _distill_policy, _run_worker_rows


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, help="Run directory containing evaluations.jsonl")
    parser.add_argument("--marvel-root", default="external/public_benchmarks/MARVEL")
    parser.add_argument(
        "--output-dir",
        default="results/public_benchmarks/marvel_guarded_distillation_patch115_mdqd_s7_top1",
    )
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument(
        "--selection",
        choices=["quality", "coverage", "marvel_proxy", "balanced"],
        default="marvel_proxy",
    )
    parser.add_argument("--map-indices", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--eval-map-indices", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--max-episode-step", type=int, default=12)
    parser.add_argument("--num-sim-steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=115)
    parser.add_argument("--collect-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--train-device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--eval-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--max-samples", type=int, default=120)
    parser.add_argument(
        "--variant",
        action="append",
        help=(
            "Distillation variant as blend_alpha:epochs:learning_rate. "
            "May be repeated; defaults to a conservative six-point matrix."
        ),
    )
    parser.add_argument("--max-degrade", type=float, default=0.0)
    parser.add_argument("--save-gifs", action="store_true")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _parse_variant(text: str, index: int) -> dict[str, Any]:
    parts = [part.strip() for part in str(text).split(":")]
    if len(parts) != 3:
        raise ValueError(f"Variant must be blend_alpha:epochs:learning_rate, got {text!r}")
    alpha = float(parts[0])
    epochs = int(parts[1])
    learning_rate = float(parts[2])
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"blend_alpha must be in [0, 1], got {alpha}")
    if epochs <= 0:
        raise ValueError(f"epochs must be positive, got {epochs}")
    if learning_rate <= 0.0:
        raise ValueError(f"learning_rate must be positive, got {learning_rate}")
    return {
        "variant_id": f"v{index:02d}_a{alpha:g}_e{epochs}_lr{learning_rate:g}",
        "blend_alpha": alpha,
        "epochs": epochs,
        "learning_rate": learning_rate,
    }


def _default_variants() -> list[str]:
    return [
        "0.05:2:5e-5",
        "0.10:2:5e-5",
        "0.15:3:5e-5",
        "0.20:3:1e-4",
        "0.25:4:1e-4",
        "0.35:4:1e-4",
    ]


class ProbabilityRecorder:
    def __init__(self, torch: Any, official_policy: Any, candidate_policy: Any, max_samples: int):
        self.torch = torch
        self.official_policy = official_policy
        self.candidate_policy = candidate_policy
        self.max_samples = int(max_samples)
        self.samples: list[dict[str, Any]] = []

    def __call__(self, *observation):
        with self.torch.no_grad():
            official_logp = self.official_policy(*observation)
            candidate_logp = self.candidate_policy(*observation)
            if len(self.samples) < self.max_samples:
                self.samples.append(
                    {
                        "observation": [item.detach().cpu().clone() for item in observation],
                        "official_prob": official_logp.exp().detach().cpu().clone(),
                        "candidate_prob": candidate_logp.exp().detach().cpu().clone(),
                    }
                )
            return official_logp


def _blend_samples(raw_samples: list[dict[str, Any]], alpha: float) -> list[tuple[list[Any], Any]]:
    blended: list[tuple[list[Any], Any]] = []
    blend_alpha = max(0.0, min(1.0, float(alpha)))
    for sample in raw_samples:
        official_prob = sample["official_prob"]
        candidate_prob = sample["candidate_prob"]
        target_prob = (1.0 - blend_alpha) * official_prob + blend_alpha * candidate_prob
        target_prob = target_prob / target_prob.sum(dim=1, keepdim=True).clamp_min(1.0e-9)
        blended.append((sample["observation"], target_prob))
    return blended


def _policy_score(aggregate: dict[str, Any]) -> float:
    return float(aggregate.get("mean_policy_score", 0.0))


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Patch115 MARVEL Guarded Distillation Matrix",
        "",
        f"OK: `{report.get('ok')}`",
        f"Candidate: `{report.get('candidate_id')}`",
        f"Guard max degrade: `{report.get('max_degrade')}`",
        f"Official score: `{(report.get('guard') or {}).get('official_score')}`",
        f"Best distilled score: `{(report.get('guard') or {}).get('best_distilled_score')}`",
        f"No-degrade pass: `{(report.get('guard') or {}).get('no_degrade_pass')}`",
        f"Selected policy: `{(report.get('guard') or {}).get('selected_policy')}`",
        "",
        "| Variant | Alpha | Epochs | LR | Samples | Final KL | Explored | Success | Score | Delta vs official | Pass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in report.get("variant_results", []):
        agg = row.get("aggregate") or {}
        dist = row.get("distillation") or {}
        lines.append(
            f"| {row.get('variant_id')} | "
            f"{float(row.get('blend_alpha', 0.0)):.3f} | "
            f"{int(row.get('epochs', 0))} | "
            f"{float(row.get('learning_rate', 0.0)):.6g} | "
            f"{int(dist.get('sample_count', 0))} | "
            f"{float(dist.get('final_loss', 0.0)):.6f} | "
            f"{float(agg.get('mean_explored_rate', 0.0)):.6f} | "
            f"{float(agg.get('mean_success_rate', 0.0)):.6f} | "
            f"{float(agg.get('mean_policy_score', 0.0)):.6f} | "
            f"{float(row.get('score_delta_vs_official', 0.0)):.6f} | "
            f"`{row.get('no_degrade_pass')}` |"
        )
    lines.extend(
        [
            "",
            "Decision boundary:",
            "",
            "- This is supervised checkpoint distillation/fine-tuning around the official MARVEL checkpoint, not MARVEL RL retraining.",
            "- Candidate-distilled checkpoints are claimable only if the no-degrade guard passes under the official TestWorker evaluation.",
            "- If the guard fails, the guarded policy remains the official checkpoint and the result is negative evidence for policy-level candidate injection.",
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
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    variants = [_parse_variant(text, idx) for idx, text in enumerate(args.variant or _default_variants(), start=1)]
    report: dict[str, Any] = {
        "schema": "md_qd_swarm_marvel_guarded_distillation_matrix_v1",
        "source_run": str(source_run),
        "marvel_root": str(marvel_root),
        "ok": False,
        "config": vars(args),
        "variants": variants,
        "max_degrade": float(args.max_degrade),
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
        official_collect = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(collect_device)
        official_collect.load_state_dict(checkpoint["policy_model"])
        official_collect.eval()

        candidate_policy_cls = make_candidate_policy_class(torch)
        candidate_collect = candidate_policy_cls(values, cid).to(collect_device)
        candidate_collect.eval()

        tw.SAVE_GIFS = bool(args.save_gifs)
        tp.SAVE_GIFS = bool(args.save_gifs)

        recorder = ProbabilityRecorder(
            torch,
            official_policy=official_collect,
            candidate_policy=candidate_collect,
            max_samples=int(args.max_samples),
        )
        start = time.time()
        collection_rows = _run_worker_rows(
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

        official_eval = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(eval_device)
        official_eval.load_state_dict(checkpoint["policy_model"])
        official_eval.eval()
        candidate_eval = candidate_policy_cls(values, cid).to(eval_device)
        candidate_eval.eval()

        official_rows = _run_worker_rows(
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
        )
        candidate_rows = _run_worker_rows(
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
        )
        official_aggregate = _aggregate(official_rows)
        candidate_aggregate = _aggregate(candidate_rows)
        official_score = _policy_score(official_aggregate)

        variant_results: list[dict[str, Any]] = []
        for variant in variants:
            blended_samples = _blend_samples(recorder.samples, float(variant["blend_alpha"]))
            student = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN)
            student.load_state_dict(checkpoint["policy_model"])
            distillation = _distill_policy(
                torch=torch,
                student=student,
                samples=blended_samples,
                train_device=train_device,
                epochs=int(variant["epochs"]),
                learning_rate=float(variant["learning_rate"]),
            )
            variant_checkpoint_path = checkpoint_dir / f"{variant['variant_id']}_candidate_distilled_policy.pth"
            torch.save(
                {
                    "policy_model": {k: v.detach().cpu() for k, v in student.state_dict().items()},
                    "source_official_checkpoint": str(checkpoint_path),
                    "candidate_id": cid,
                    "distillation": distillation,
                    "variant": variant,
                },
                variant_checkpoint_path,
            )

            distilled_eval = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(eval_device)
            distilled_eval.load_state_dict(student.cpu().state_dict())
            distilled_eval.eval()
            rows = _run_worker_rows(
                torch=torch,
                np=np,
                tw=tw,
                tp=tp,
                policy=distilled_eval,
                policy_label=str(variant["variant_id"]),
                params=params,
                map_indices=eval_map_indices,
                map_order=map_order,
                seed=int(args.seed) + 100,
                device=eval_device,
                save_gifs=bool(args.save_gifs),
            )
            aggregate = _aggregate(rows)
            score = _policy_score(aggregate)
            score_delta = score - official_score
            variant_results.append(
                {
                    **variant,
                    "checkpoint_path": str(variant_checkpoint_path),
                    "distillation": distillation,
                    "aggregate": aggregate,
                    "rows": rows,
                    "score_delta_vs_official": score_delta,
                    "no_degrade_pass": bool(score >= official_score - float(args.max_degrade)),
                }
            )

        best_variant = max(variant_results, key=lambda item: _policy_score(item["aggregate"]))
        best_distilled_score = _policy_score(best_variant["aggregate"])
        no_degrade_pass = bool(best_distilled_score >= official_score - float(args.max_degrade))
        selected_policy = "candidate_distilled_policy" if no_degrade_pass else "official_checkpoint"
        selected_checkpoint_path = best_variant["checkpoint_path"] if no_degrade_pass else str(checkpoint_path)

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
                "effective_devices": {
                    "collect_device": str(collect_device),
                    "train_device": str(train_device),
                    "eval_device": str(eval_device),
                    "cuda_available": bool(torch.cuda.is_available()),
                    "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                },
                "sample_count": len(recorder.samples),
                "collection_rows": collection_rows,
                "official_aggregate": official_aggregate,
                "candidate_heuristic_aggregate": candidate_aggregate,
                "variant_results": variant_results,
                "guard": {
                    "official_score": official_score,
                    "candidate_heuristic_score": _policy_score(candidate_aggregate),
                    "best_variant_id": best_variant["variant_id"],
                    "best_distilled_score": best_distilled_score,
                    "best_score_delta_vs_official": best_distilled_score - official_score,
                    "no_degrade_pass": no_degrade_pass,
                    "selected_policy": selected_policy,
                    "selected_checkpoint_path": selected_checkpoint_path,
                },
                "claim_boundary": [
                    "Guarded MARVEL PolicyNet distillation is supervised fine-tuning around the official checkpoint, not RL retraining.",
                    "A candidate-distilled checkpoint is selected only when it passes the official-checkpoint no-degrade guard.",
                    "If no variant passes, the route remains policy-translation feasibility evidence, not candidate-policy superiority.",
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

    json_path = output_dir / "marvel_guarded_distillation_matrix.json"
    md_path = output_dir / "marvel_guarded_distillation_matrix.md"
    jsonable_report = _jsonable(report)
    write_json(json_path, jsonable_report)
    _write_markdown(md_path, jsonable_report)
    print(json.dumps({"json": str(json_path), "md": str(md_path), "ok": report.get("ok")}, indent=2))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
