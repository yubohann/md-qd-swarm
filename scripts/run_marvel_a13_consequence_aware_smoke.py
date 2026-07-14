"""A13-1b consequence-aware descriptor fine-tune smoke for MARVEL.

This gate is the only legal continuation after A13-1 supervised retention
failed.  It collects matched single-step safe-set interventions, keeps the
official MARVEL prefix identical, attaches the rollout consequence delta to the
intervened observation, and trains only the descriptor-conditioned A13 head.

Boundary:
* not a calibrated A10d online guard;
* not from-scratch MARVEL training;
* not A13-2 SAC;
* no b80/b120/b160 authorization;
* scale-up remains forbidden unless this tiny official TestWorker gate passes.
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
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from mdqd.io import write_json
from method.marvel_a13_descriptor_finetune import DescriptorConditionedPolicyNet, set_base_trainable
from method.marvel_descriptor_replay import build_episode_record, build_transition_record, validate_transition_record
from method.marvel_descriptor_replay import write_jsonl as write_replay_jsonl
from method.marvel_official_contract import OFFICIAL_DESCRIPTOR_NAMES, official_cell_id, official_proxy_descriptor_from_record
from method.marvel_safe_action_set import official_top1_gap, official_topk_safe_action_mask
from scripts.run_marvel_a10c_matched_intervention_labels import _record_selection_score, _select_candidate_records
from scripts.run_marvel_a10d_single_step_intervention_labels import _one_hot_logp_like, _ranked_safe_indices
from scripts.run_marvel_a13_supervised_retention_smoke import (
    A13EvalRecorder,
    _episode_seed,
    _landing_error,
    _mean,
    _resolve_device,
    _run_recorder_rows,
)
from scripts.run_marvel_descriptor_residual_policy_smoke import (
    _aggregate,
    _load_a8_map_metadata,
    _policy_score,
    marvel_official_benchmark_params,
)
from scripts.run_marvel_official_smoke import _jsonable


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_a13_consequence_aware_smoke_v1"


@dataclass
class A13ConsequenceSample:
    observation: list[Any]
    official_logp: Any
    descriptor: list[float]
    target_batch_index: int
    executed_action_index: int
    official_action_index: int
    policy_label: str
    candidate_id: str
    map_index: int
    map_file: str
    seed: int
    call_index: int
    safe_set_size: int
    official_gap: float
    executed_rel_logp_vs_official: float
    quality_delta: float = 0.0
    explored_rate_delta: float = 0.0
    overlap_ratio_delta: float = 0.0
    travel_dist_delta: float = 0.0
    landing_improvement: float = 0.0
    failure_label: int = 0
    consequence_score: float = 0.0


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", default=str(ROOT / "results" / "patch358_marvel_direct_executor_gate4_b120_full_mdqd_b120_s7"))
    parser.add_argument("--marvel-root", default=str(ROOT / "external" / "public_benchmarks" / "MARVEL"))
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "paper_notes" / "abc_exec_20260626_a13_consequence_aware_smoke_m4"),
    )
    parser.add_argument("--candidate-id", nargs="*", default=["g005_0001_147829e062"])
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument(
        "--selection",
        choices=["quality", "coverage", "marvel_proxy", "balanced", "official_proxy_diverse"],
        default="official_proxy_diverse",
    )
    parser.add_argument("--collect-map-indices", nargs="+", type=int, default=[10, 12])
    parser.add_argument("--eval-map-indices", nargs="+", type=int, default=[10, 12])
    parser.add_argument("--target-call-indices", nargs="+", type=int, default=[8, 9, 10, 11])
    parser.add_argument("--intervention-ranks", nargs="+", type=int, default=[2, 3, 4, 5])
    parser.add_argument("--max-episode-step", type=int, default=24)
    parser.add_argument("--num-sim-steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=260626)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--safe-action-top-k", type=int, default=5)
    parser.add_argument("--safe-action-logp-margin", type=float, default=6.0)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=5.0e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--residual-scale", type=float, default=1.0)
    parser.add_argument("--z-budget", type=float, default=0.50)
    parser.add_argument("--positive-ce-weight", type=float, default=4.0)
    parser.add_argument("--negative-official-weight", type=float, default=2.0)
    parser.add_argument("--unlikelihood-weight", type=float, default=1.0)
    parser.add_argument("--kl-to-official-coef", type=float, default=0.02)
    parser.add_argument("--neutral-official-weight", type=float, default=0.25)
    parser.add_argument("--positive-score-threshold", type=float, default=0.0)
    parser.add_argument("--negative-score-threshold", type=float, default=-0.01)
    parser.add_argument("--min-changed-rate", type=float, default=0.10)
    parser.add_argument("--min-safe-exec-rate", type=float, default=0.99)
    parser.add_argument("--min-aggregate-explored-delta", type=float, default=-0.02)
    parser.add_argument("--min-per-map-explored-delta", type=float, default=-0.05)
    parser.add_argument("--min-landing-improvement", type=float, default=0.02)
    parser.add_argument("--max-gate-maps", type=int, default=5)
    parser.add_argument("--max-training-steps", type=int, default=2000)
    parser.add_argument("--save-gifs", action="store_true")
    return parser


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def _float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _compact_delta(
    official_row: dict[str, Any],
    intervention_row: dict[str, Any],
    descriptor: list[float],
) -> dict[str, float]:
    official = dict(official_row.get("compact_metrics") or {})
    current = dict(intervention_row.get("compact_metrics") or {})
    explored_delta = _float(current.get("explored_rate")) - _float(official.get("explored_rate"))
    overlap_delta = _float(current.get("mean_overlap_ratio")) - _float(official.get("mean_overlap_ratio"))
    travel_delta = _float(current.get("travel_dist")) - _float(official.get("travel_dist"))
    quality_delta = _policy_score(current) - _policy_score(official)
    landing_improvement = _landing_error(descriptor, official) - _landing_error(descriptor, current)
    failure_label = int(explored_delta < -0.05 or overlap_delta > 0.05)
    consequence_score = (
        quality_delta
        + 0.50 * explored_delta
        + 1.00 * landing_improvement
        - 0.25 * max(0.0, overlap_delta)
        - 0.001 * max(0.0, travel_delta)
    )
    return {
        "quality_delta": float(quality_delta),
        "explored_rate_delta": float(explored_delta),
        "success_rate_delta": _float(current.get("success_rate")) - _float(official.get("success_rate")),
        "overlap_ratio_delta": float(overlap_delta),
        "travel_dist_delta": float(travel_delta),
        "landing_improvement": float(landing_improvement),
        "failure_label": float(failure_label),
        "consequence_score": float(consequence_score),
    }


class ConsequenceInterventionRecorder:
    """Official actions except one safe-set rank, with trainable observation capture."""

    def __init__(
        self,
        *,
        torch: Any,
        official_policy: Any,
        target_call_index: int,
        intervention_rank: int,
        safe_action_top_k: int,
        safe_action_logp_margin: float,
        policy_label: str,
        policy_id: str,
        candidate_id: str,
        descriptor: list[float],
        n_agent: int,
    ) -> None:
        self.torch = torch
        self.official_policy = official_policy
        self.target_call_index = int(target_call_index)
        self.intervention_rank = int(intervention_rank)
        self.safe_action_top_k = int(safe_action_top_k)
        self.safe_action_logp_margin = float(safe_action_logp_margin)
        self.policy_label = str(policy_label)
        self.policy_id = str(policy_id)
        self.candidate_id = str(candidate_id)
        self.descriptor = [float(x) for x in descriptor[:4]]
        self.n_agent = max(1, int(n_agent))
        self.samples: list[A13ConsequenceSample] = []
        self.transition_records: list[dict[str, Any]] = []
        self.validation_errors: list[str] = []
        self.map_index: int | None = None
        self.map_file: str | None = None
        self.map_metadata: dict[str, Any] = {}
        self.seed: int | None = None
        self.call_index = 0

    def to(self, device: Any) -> "ConsequenceInterventionRecorder":
        self.official_policy.to(device)
        return self

    def eval(self) -> "ConsequenceInterventionRecorder":
        self.official_policy.eval()
        return self

    def set_episode_context(
        self,
        *,
        map_index: int,
        map_file: str,
        seed: int,
        map_metadata: dict[str, Any] | None = None,
    ) -> None:
        self.map_index = int(map_index)
        self.map_file = str(map_file)
        self.seed = int(seed)
        self.map_metadata = dict(map_metadata or {})
        self.call_index = 0

    def __call__(self, *observation: Any) -> Any:
        return self.forward(*observation)

    def forward(
        self,
        node_inputs: Any,
        node_padding_mask: Any,
        edge_mask: Any,
        current_index: Any,
        current_edge: Any,
        edge_padding_mask: Any,
        frontier_distribution: Any,
        headings_visited: Any,
        neighbor_best_headings: Any,
    ) -> Any:
        observation = (
            node_inputs,
            node_padding_mask,
            edge_mask,
            current_index,
            current_edge,
            edge_padding_mask,
            frontier_distribution,
            headings_visited,
            neighbor_best_headings,
        )
        official_logp = self.official_policy(*observation)
        safe_mask = official_topk_safe_action_mask(
            self.torch,
            official_logp,
            top_k=self.safe_action_top_k,
            logp_margin=self.safe_action_logp_margin,
        )
        official_top = official_logp.argmax(dim=1)
        rank_choice, chosen_rank = _ranked_safe_indices(self.torch, official_logp, safe_mask, self.intervention_rank)
        chosen = official_top.clone()
        batch = int(official_logp.shape[0])
        call_indices = [int(self.call_index + i) for i in range(batch)]
        intervene_mask = self.torch.tensor(
            [idx == self.target_call_index for idx in call_indices],
            device=official_logp.device,
            dtype=self.torch.bool,
        )
        chosen = self.torch.where(intervene_mask, rank_choice, chosen)
        executed_logp = _one_hot_logp_like(self.torch, official_logp, chosen)

        gap = official_top1_gap(self.torch, official_logp)
        safe_count = safe_mask.long().sum(dim=1)
        official_cpu = official_logp.detach().cpu()
        chosen_cpu = chosen.detach().cpu()
        official_top_cpu = official_top.detach().cpu()
        gap_cpu = gap.detach().cpu()
        safe_count_cpu = safe_count.detach().cpu()
        rank_cpu = chosen_rank.detach().cpu()
        intervene_cpu = intervene_mask.detach().cpu()
        for batch_index, call_idx in enumerate(call_indices):
            selected = int(chosen_cpu[batch_index].item())
            official = int(official_top_cpu[batch_index].item())
            selected_logp = float(official_cpu[batch_index, selected].item())
            official_top_logp = float(official_cpu[batch_index, official].item())
            record = build_transition_record(
                route="A13_1b_consequence_collection",
                policy_id=self.policy_id,
                candidate_id=self.candidate_id,
                map_index=self.map_index,
                map_file=self.map_file,
                map_metadata=self.map_metadata,
                seed=self.seed,
                call_index=int(call_idx),
                n_agent=self.n_agent,
                descriptor_prime=self.descriptor,
                descriptor_prime_source="official_proxy_descriptor_from_local_elite",
                observation=observation,
                official_logp=official_logp,
                executed_logp=executed_logp,
                executed_action_source="a13_1b_single_step_safe_set_intervention" if bool(intervene_cpu[batch_index].item()) else "official_prefix",
                reward_components={
                    "intervened": float(bool(intervene_cpu[batch_index].item())),
                    "target_call_index": float(self.target_call_index),
                    "requested_rank": float(self.intervention_rank),
                    "safe_set_size": float(safe_count_cpu[batch_index].item()),
                    "official_gap": float(gap_cpu[batch_index].item()),
                    "executed_rel_logp_vs_official": float(selected_logp - official_top_logp),
                },
                batch_index=batch_index,
            )
            record["consequence_contract"] = {
                "policy_label": self.policy_label,
                "intervened": bool(intervene_cpu[batch_index].item()),
                "target_call_index": int(self.target_call_index),
                "requested_rank": int(self.intervention_rank),
                "executed_rank_zero_indexed": int(rank_cpu[batch_index].item()) if bool(intervene_cpu[batch_index].item()) else 0,
                "safe_action_top_k": int(self.safe_action_top_k),
                "safe_action_logp_margin": float(self.safe_action_logp_margin),
                "safe_set_size": int(safe_count_cpu[batch_index].item()),
                "official_gap": float(gap_cpu[batch_index].item()),
                "official_action_index": official,
                "executed_action_index": selected,
                "changed_vs_official": bool(selected != official),
                "executed_rel_logp_vs_official": float(selected_logp - official_top_logp),
            }
            errors = validate_transition_record(record)
            if errors:
                self.validation_errors.extend(errors)
            self.transition_records.append(record)
            if bool(intervene_cpu[batch_index].item()):
                self.samples.append(
                    A13ConsequenceSample(
                        observation=[item.detach().cpu().clone() for item in observation],
                        official_logp=official_logp.detach().cpu().clone(),
                        descriptor=list(self.descriptor),
                        target_batch_index=int(batch_index),
                        executed_action_index=selected,
                        official_action_index=official,
                        policy_label=self.policy_label,
                        candidate_id=self.candidate_id,
                        map_index=-1 if self.map_index is None else int(self.map_index),
                        map_file="" if self.map_file is None else str(self.map_file),
                        seed=-1 if self.seed is None else int(self.seed),
                        call_index=int(call_idx),
                        safe_set_size=int(safe_count_cpu[batch_index].item()),
                        official_gap=float(gap_cpu[batch_index].item()),
                        executed_rel_logp_vs_official=float(selected_logp - official_top_logp),
                    )
                )
        self.call_index += batch
        return executed_logp


def _attach_consequence(samples: list[A13ConsequenceSample], deltas: dict[tuple[str, int, int], dict[str, float]]) -> None:
    for sample in samples:
        delta = deltas.get((sample.policy_label, int(sample.map_index), int(sample.seed)))
        if not delta:
            continue
        sample.quality_delta = float(delta.get("quality_delta", 0.0))
        sample.explored_rate_delta = float(delta.get("explored_rate_delta", 0.0))
        sample.overlap_ratio_delta = float(delta.get("overlap_ratio_delta", 0.0))
        sample.travel_dist_delta = float(delta.get("travel_dist_delta", 0.0))
        sample.landing_improvement = float(delta.get("landing_improvement", 0.0))
        sample.failure_label = int(delta.get("failure_label", 0.0))
        sample.consequence_score = float(delta.get("consequence_score", 0.0))


def _sample_summary(samples: list[A13ConsequenceSample], positive_threshold: float, negative_threshold: float) -> dict[str, Any]:
    positives = [
        sample
        for sample in samples
        if sample.failure_label == 0 and sample.consequence_score > float(positive_threshold)
    ]
    negatives = [
        sample
        for sample in samples
        if sample.failure_label == 1 or sample.consequence_score < float(negative_threshold)
    ]
    changed = [sample for sample in samples if sample.executed_action_index != sample.official_action_index]
    return {
        "sample_count": len(samples),
        "changed_intervention_count": len(changed),
        "positive_count": len(positives),
        "negative_count": len(negatives),
        "failure_count": sum(int(sample.failure_label) for sample in samples),
        "mean_consequence_score": _mean([sample.consequence_score for sample in samples]),
        "mean_quality_delta": _mean([sample.quality_delta for sample in samples]),
        "mean_explored_rate_delta": _mean([sample.explored_rate_delta for sample in samples]),
        "mean_overlap_ratio_delta": _mean([sample.overlap_ratio_delta for sample in samples]),
        "mean_landing_improvement": _mean([sample.landing_improvement for sample in samples]),
        "mean_safe_set_size": _mean([sample.safe_set_size for sample in samples]),
        "mean_official_gap": _mean([sample.official_gap for sample in samples]),
    }


def _train_consequence_actor(
    *,
    torch: Any,
    actor: Any,
    samples: list[A13ConsequenceSample],
    device: Any,
    epochs: int,
    learning_rate: float,
    positive_ce_weight: float,
    negative_official_weight: float,
    unlikelihood_weight: float,
    kl_to_official_coef: float,
    neutral_official_weight: float,
    positive_score_threshold: float,
    negative_score_threshold: float,
    z_budget: float,
    max_training_steps: int,
) -> dict[str, Any]:
    actor.to(device)
    actor.train()
    set_base_trainable(actor.base_policy, False)
    optimizer = torch.optim.Adam([p for p in actor.parameters() if p.requires_grad], lr=float(learning_rate))
    steps = 0
    losses: list[float] = []
    pos_losses: list[float] = []
    neg_losses: list[float] = []
    kl_losses: list[float] = []
    changed_rates: list[float] = []
    class_counts = {"positive": 0, "negative": 0, "neutral": 0}
    for epoch in range(int(epochs)):
        order = list(range(len(samples)))
        random.Random(13131 + epoch).shuffle(order)
        for index in order:
            if steps >= int(max_training_steps):
                break
            sample = samples[index]
            obs = [item.to(device) for item in sample.observation]
            official_logp = sample.official_logp.to(device)
            descriptor = torch.tensor(
                [sample.descriptor for _ in range(int(official_logp.shape[0]))],
                device=device,
                dtype=official_logp.dtype,
            )
            pred_logp = actor(*obs, desc_prime=descriptor, z_budget=float(z_budget))
            pred_prob = pred_logp.exp()
            official_prob = official_logp.exp()
            kl_pred_official = (pred_prob * (pred_logp - official_logp).clamp(min=-30.0, max=30.0)).sum(dim=1).mean()
            row = int(sample.target_batch_index)
            pred_row = pred_logp[row]
            official_action = torch.tensor([int(sample.official_action_index)], device=device, dtype=torch.long)
            executed_action = torch.tensor([int(sample.executed_action_index)], device=device, dtype=torch.long)
            action_ce = torch.nn.functional.nll_loss(pred_row.reshape(1, -1), executed_action)
            official_ce = torch.nn.functional.nll_loss(pred_row.reshape(1, -1), official_action)
            bad_prob = pred_row.exp().gather(0, executed_action).clamp(min=0.0, max=1.0 - 1.0e-6)
            unlikelihood = -torch.log1p(-bad_prob).mean()
            if sample.failure_label == 0 and sample.consequence_score > float(positive_score_threshold):
                class_counts["positive"] += 1
                weight = float(positive_ce_weight) * (1.0 + min(5.0, max(0.0, 50.0 * sample.consequence_score)))
                supervised = weight * action_ce
                pos_losses.append(float(action_ce.detach().cpu().item()))
            elif sample.failure_label == 1 or sample.consequence_score < float(negative_score_threshold):
                class_counts["negative"] += 1
                weight = float(negative_official_weight) * (1.0 + min(5.0, max(0.0, -50.0 * sample.consequence_score)))
                supervised = weight * official_ce + float(unlikelihood_weight) * unlikelihood
                neg_losses.append(float((official_ce + unlikelihood).detach().cpu().item()))
            else:
                class_counts["neutral"] += 1
                supervised = float(neutral_official_weight) * official_ce
            loss = supervised + float(kl_to_official_coef) * kl_pred_official
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), max_norm=10.0)
            optimizer.step()
            with torch.no_grad():
                changed = (pred_logp.argmax(dim=1) != official_logp.argmax(dim=1)).float().mean()
            losses.append(float(loss.detach().cpu().item()))
            kl_losses.append(float(kl_pred_official.detach().cpu().item()))
            changed_rates.append(float(changed.detach().cpu().item()))
            steps += 1
        if steps >= int(max_training_steps):
            break
    actor.eval()
    return {
        "sample_count": len(samples),
        "epochs_requested": int(epochs),
        "training_steps": int(steps),
        "class_counts_seen_by_optimizer": class_counts,
        "mean_loss": _mean(losses),
        "mean_positive_action_ce": _mean(pos_losses),
        "mean_negative_official_unlikelihood_loss": _mean(neg_losses),
        "mean_kl_pred_to_official": _mean(kl_losses),
        "offline_changed_rate": _mean(changed_rates),
    }


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    summary = payload.get("eval_summary") or {}
    checks = (payload.get("gate") or {}).get("checks") or {}
    lines = [
        "# MARVEL A13-1b Consequence-Aware Smoke",
        "",
        f"Schema: `{payload.get('schema')}`",
        f"OK: `{payload.get('ok')}`",
        f"Decision: `{payload.get('decision')}`",
        f"Official scale-up allowed: `{payload.get('official_scaleup_allowed')}`",
        "",
        "## Boundary",
        "",
        "A13-1b uses matched single-step consequence labels as supervised advantages for the descriptor head. It is not SAC, not an online risk guard, and does not authorize b80/b120/b160.",
        "",
        "## Eval Summary",
        "",
        f"- Changed rate: `{summary.get('changed_rate')}`",
        f"- Safe execution rate: `{summary.get('safe_exec_rate')}`",
        f"- Aggregate explored delta: `{summary.get('aggregate_explored_delta')}`",
        f"- Min per-map explored delta: `{summary.get('min_per_map_explored_delta')}`",
        f"- Landing improvement: `{summary.get('landing_improvement')}`",
        "",
        "## Gate Checks",
        "",
        "| Check | Pass | Value | Threshold |",
        "|---|---:|---:|---:|",
    ]
    for name, row in checks.items():
        lines.append(f"| {name} | `{row.get('pass')}` | `{row.get('value')}` | `{row.get('threshold')}` |")
    lines.extend(["", "## Failure Audit", "", str(payload.get("failure_audit") or "")])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    source_run = _resolve(args.source_run)
    marvel_root = _resolve(args.marvel_root)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "ok": False,
        "decision": "a13_1b_not_started",
        "source_run": str(source_run),
        "marvel_root": str(marvel_root),
        "output_dir": str(output_dir),
        "official_scaleup_allowed": False,
        "b80_b120_b160_allowed": False,
    }
    old_cwd = Path.cwd()
    old_path = list(sys.path)
    try:
        import numpy as np
        import torch

        selected_records = _select_candidate_records(
            source_run=source_run,
            top_k=int(args.top_k),
            selection=str(args.selection),
            candidate_ids=[str(x) for x in (args.candidate_id or [])],
        )
        if not selected_records:
            raise RuntimeError("no candidate records selected for A13-1b")
        all_map_indices = sorted(set(int(x) for x in list(args.collect_map_indices) + list(args.eval_map_indices)))
        if len(all_map_indices) > int(args.max_gate_maps):
            raise RuntimeError(f"A13-1b max_gate_maps exceeded: {len(all_map_indices)} > {args.max_gate_maps}")

        os.environ.setdefault("MPLBACKEND", "Agg")
        os.chdir(marvel_root)
        sys.path.insert(0, str(marvel_root))

        import test_parameter as tp
        import utils.test_worker as tw
        from utils.model import PolicyNet

        device = _resolve_device(torch, str(args.device))
        checkpoint_path = marvel_root / tp.load_path / "checkpoint.pth"
        checkpoint = torch.load(checkpoint_path, map_location=device)
        map_order = list(os.listdir("maps_test"))
        for map_index in all_map_indices:
            if int(map_index) < 0 or int(map_index) >= len(map_order):
                raise ValueError(f"map index {map_index} outside maps_test size {len(map_order)}")
        a8_contract = _load_a8_map_metadata(None, map_order)
        map_metadata_by_file = {
            str(name): dict(value)
            for name, value in (a8_contract.get("metadata_by_file") or {}).items()
            if isinstance(value, dict)
        }
        tw.SAVE_GIFS = bool(args.save_gifs)
        tp.SAVE_GIFS = bool(args.save_gifs)
        params = marvel_official_benchmark_params(
            max_episode_step=int(args.max_episode_step),
            num_sim_steps=int(args.num_sim_steps),
        )

        all_samples: list[A13ConsequenceSample] = []
        all_transition_records: list[dict[str, Any]] = []
        all_episode_records: list[dict[str, Any]] = []
        candidate_payloads: list[dict[str, Any]] = []
        replay_validation_errors: list[str] = []

        for candidate_index, record in enumerate(selected_records):
            cid = str(record.get("candidate_id", f"candidate_{candidate_index}"))
            descriptor = [float(x) for x in official_proxy_descriptor_from_record(record)]
            seed_by_collect_map = {
                int(map_index): _episode_seed(int(args.seed), candidate_index, int(map_index))
                for map_index in args.collect_map_indices
            }
            official_collect_policy = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
            official_collect_policy.load_state_dict(checkpoint["policy_model"])
            official_collect_policy.eval()
            official_collect_rows = _run_recorder_rows(
                torch=torch,
                np=np,
                tw=tw,
                tp=tp,
                policy=official_collect_policy,
                policy_label="official_checkpoint_collect",
                params=params,
                map_indices=[int(x) for x in args.collect_map_indices],
                map_order=map_order,
                episode_seeds_by_map=seed_by_collect_map,
                device=device,
                save_gifs=bool(args.save_gifs),
            )
            official_by_key = {
                (int(row["map_index"]), int(row["seed"])): row
                for row in official_collect_rows
            }
            policy_rows: dict[str, list[dict[str, Any]]] = {"official_checkpoint": official_collect_rows}
            policy_deltas: dict[tuple[str, int, int], dict[str, float]] = {}
            for target_call in [int(x) for x in args.target_call_indices]:
                for rank in [int(x) for x in args.intervention_ranks]:
                    policy_label = f"call_{target_call}_rank_{rank}"
                    intervention_policy = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
                    intervention_policy.load_state_dict(checkpoint["policy_model"])
                    intervention_policy.eval()
                    recorder = ConsequenceInterventionRecorder(
                        torch=torch,
                        official_policy=intervention_policy,
                        target_call_index=target_call,
                        intervention_rank=rank,
                        safe_action_top_k=int(args.safe_action_top_k),
                        safe_action_logp_margin=float(args.safe_action_logp_margin),
                        policy_label=policy_label,
                        policy_id=f"a13_1b_{policy_label}_{cid}",
                        candidate_id=cid,
                        descriptor=descriptor,
                        n_agent=int(params["n_agent"]),
                    ).to(device)
                    recorder.eval()
                    rows = _run_recorder_rows(
                        torch=torch,
                        np=np,
                        tw=tw,
                        tp=tp,
                        policy=recorder,
                        policy_label=policy_label,
                        params=params,
                        map_indices=[int(x) for x in args.collect_map_indices],
                        map_order=map_order,
                        episode_seeds_by_map=seed_by_collect_map,
                        device=device,
                        save_gifs=bool(args.save_gifs),
                    )
                    policy_rows[policy_label] = rows
                    all_transition_records.extend(recorder.transition_records)
                    replay_validation_errors.extend(recorder.validation_errors)
                    for row in rows:
                        key = (int(row["map_index"]), int(row["seed"]))
                        official_row = official_by_key.get(key)
                        if official_row is None:
                            continue
                        policy_deltas[(policy_label, int(row["map_index"]), int(row["seed"]))] = _compact_delta(
                            official_row,
                            row,
                            descriptor,
                        )
                    _attach_consequence(recorder.samples, policy_deltas)
                    all_samples.extend(recorder.samples)

            aggregates = {label: _aggregate(rows) for label, rows in policy_rows.items()}
            for policy_label, rows in policy_rows.items():
                for row in rows:
                    all_episode_records.append(
                        build_episode_record(
                            route=f"A13_1b_collect_{policy_label}",
                            policy_id=f"a13_1b_{policy_label}_{cid}",
                            candidate_id=cid,
                            map_index=int(row["map_index"]),
                            map_file=str(row["map_file"]),
                            map_metadata=dict(row.get("map_metadata") or {}),
                            seed=int(row["seed"]),
                            descriptor_prime=descriptor,
                            descriptor_prime_source="official_proxy_descriptor_from_local_elite",
                            metrics=row["compact_metrics"],
                            transition_count=0,
                            source_quality=float(record.get("quality", 0.0)),
                        )
                    )
            candidate_payloads.append(
                {
                    "candidate_id": cid,
                    "record": record,
                    "descriptor": descriptor,
                    "descriptor_cell": official_cell_id(tuple(descriptor)),
                    "selection_score": _record_selection_score(record, str(args.selection)),
                    "source_quality": float(record.get("quality", 0.0)),
                    "collect_policy_aggregates": aggregates,
                }
            )

        if replay_validation_errors:
            raise RuntimeError(f"replay validation failed: {sorted(set(replay_validation_errors))[:12]}")
        if not all_samples:
            raise RuntimeError("A13-1b collected zero consequence samples")

        actor_base = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
        actor_base.load_state_dict(checkpoint["policy_model"])
        actor_base.eval()
        actor = DescriptorConditionedPolicyNet(
            actor_base,
            hidden_dim=int(args.hidden_dim),
            residual_scale=float(args.residual_scale),
        ).to(device)
        set_base_trainable(actor.base_policy, False)
        training = _train_consequence_actor(
            torch=torch,
            actor=actor,
            samples=all_samples,
            device=device,
            epochs=int(args.epochs),
            learning_rate=float(args.learning_rate),
            positive_ce_weight=float(args.positive_ce_weight),
            negative_official_weight=float(args.negative_official_weight),
            unlikelihood_weight=float(args.unlikelihood_weight),
            kl_to_official_coef=float(args.kl_to_official_coef),
            neutral_official_weight=float(args.neutral_official_weight),
            positive_score_threshold=float(args.positive_score_threshold),
            negative_score_threshold=float(args.negative_score_threshold),
            z_budget=float(args.z_budget),
            max_training_steps=int(args.max_training_steps),
        )

        all_official_rows: list[dict[str, Any]] = []
        all_a13_rows: list[dict[str, Any]] = []
        eval_recorders: list[A13EvalRecorder] = []
        for candidate_index, payload in enumerate(candidate_payloads):
            cid = str(payload["candidate_id"])
            descriptor = [float(x) for x in payload["descriptor"]]
            seed_by_eval_map = {
                int(map_index): _episode_seed(int(args.seed) + 9000, candidate_index, int(map_index))
                for map_index in args.eval_map_indices
            }
            official_eval = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
            official_eval.load_state_dict(checkpoint["policy_model"])
            official_eval.eval()
            official_rows = _run_recorder_rows(
                torch=torch,
                np=np,
                tw=tw,
                tp=tp,
                policy=official_eval,
                policy_label="official_checkpoint",
                params=params,
                map_indices=[int(x) for x in args.eval_map_indices],
                map_order=map_order,
                episode_seeds_by_map=seed_by_eval_map,
                device=device,
                save_gifs=bool(args.save_gifs),
            )
            official_for_recorder = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
            official_for_recorder.load_state_dict(checkpoint["policy_model"])
            official_for_recorder.eval()
            recorder = A13EvalRecorder(
                torch=torch,
                official_policy=official_for_recorder,
                actor=actor,
                descriptor=descriptor,
                policy_id=f"A13_1b_consequence_actor_{cid}",
                candidate_id=cid,
                n_agent=int(params["n_agent"]),
                z_budget=float(args.z_budget),
            )
            a13_rows = _run_recorder_rows(
                torch=torch,
                np=np,
                tw=tw,
                tp=tp,
                policy=recorder,
                policy_label="a13_1b_consequence_actor",
                params=params,
                map_indices=[int(x) for x in args.eval_map_indices],
                map_order=map_order,
                episode_seeds_by_map=seed_by_eval_map,
                device=device,
                save_gifs=bool(args.save_gifs),
            )
            replay_validation_errors.extend(recorder.validation_errors)
            all_transition_records.extend(recorder.transition_records)
            eval_recorders.append(recorder)
            for row in official_rows:
                row["candidate_id"] = cid
                row["descriptor_prime"] = descriptor
            for row in a13_rows:
                row["candidate_id"] = cid
                row["descriptor_prime"] = descriptor
            all_official_rows.extend(official_rows)
            all_a13_rows.extend(a13_rows)
            for policy_label, rows in (("official_checkpoint", official_rows), ("a13_1b_consequence_actor", a13_rows)):
                for row in rows:
                    all_episode_records.append(
                        build_episode_record(
                            route=f"A13_1b_eval_{policy_label}",
                            policy_id=f"{policy_label}_{cid}",
                            candidate_id=cid,
                            map_index=int(row["map_index"]),
                            map_file=str(row["map_file"]),
                            map_metadata=dict(row.get("map_metadata") or {}),
                            seed=int(row["seed"]),
                            descriptor_prime=descriptor,
                            descriptor_prime_source="official_proxy_descriptor_from_local_elite",
                            metrics=row["compact_metrics"],
                            transition_count=0,
                            source_quality=float(payload.get("source_quality", 0.0)),
                        )
                    )

        if replay_validation_errors:
            raise RuntimeError(f"eval replay validation failed: {sorted(set(replay_validation_errors))[:12]}")

        official_agg = _aggregate(all_official_rows)
        a13_agg = _aggregate(all_a13_rows)
        official_score = _policy_score(official_agg)
        a13_score = _policy_score(a13_agg)
        official_by_key = {
            (str(row.get("candidate_id")), str(row.get("map_file")), int(row.get("seed", -1))): row
            for row in all_official_rows
        }
        per_map_deltas: list[dict[str, Any]] = []
        landing_improvements: list[float] = []
        for row in all_a13_rows:
            key = (str(row.get("candidate_id")), str(row.get("map_file")), int(row.get("seed", -1)))
            official_row = official_by_key.get(key)
            if official_row is None:
                continue
            descriptor = [float(x) for x in row.get("descriptor_prime", [0.5, 0.5, 0.5, 0.5])[:4]]
            official_metrics = official_row["compact_metrics"]
            a13_metrics = row["compact_metrics"]
            official_landing = _landing_error(descriptor, official_metrics)
            a13_landing = _landing_error(descriptor, a13_metrics)
            landing_improvements.append(official_landing - a13_landing)
            per_map_deltas.append(
                {
                    "map_index": int(row["map_index"]),
                    "map_file": row.get("map_file"),
                    "seed": int(row["seed"]),
                    "explored_delta": _float(a13_metrics.get("explored_rate")) - _float(official_metrics.get("explored_rate")),
                    "success_delta": _float(a13_metrics.get("success_rate")) - _float(official_metrics.get("success_rate")),
                    "overlap_delta": _float(a13_metrics.get("mean_overlap_ratio")) - _float(official_metrics.get("mean_overlap_ratio")),
                    "travel_dist_delta": _float(a13_metrics.get("travel_dist")) - _float(official_metrics.get("travel_dist")),
                    "official_landing_error": official_landing,
                    "a13_landing_error": a13_landing,
                    "landing_improvement": official_landing - a13_landing,
                }
            )
        total_calls = sum(int(rec.call_count) for rec in eval_recorders)
        total_changed = sum(int(rec.changed_count) for rec in eval_recorders)
        total_safe = sum(int(rec.safe_count) for rec in eval_recorders)
        changed_rate = total_changed / max(1, total_calls)
        safe_exec_rate = total_safe / max(1, total_calls)
        aggregate_explored_delta = _float(a13_agg.get("mean_explored_rate")) - _float(official_agg.get("mean_explored_rate"))
        min_per_map_explored_delta = min((float(row["explored_delta"]) for row in per_map_deltas), default=0.0)
        landing_improvement = _mean(landing_improvements)

        transition_path = output_dir / "marvel_a13_1b_replay_transitions.jsonl"
        episode_path = output_dir / "marvel_a13_1b_replay_episodes.jsonl"
        transition_count = write_replay_jsonl(transition_path, all_transition_records)
        episode_count = write_replay_jsonl(episode_path, all_episode_records)
        head_path = output_dir / "a13_1b_consequence_actor_head.pth"
        torch.save(
            {
                "condition_encoder": {k: v.detach().cpu() for k, v in actor.condition_encoder.state_dict().items()},
                "action_residual": {k: v.detach().cpu() for k, v in actor.action_residual.state_dict().items()},
                "config": vars(args),
                "training": training,
                "sample_summary": _sample_summary(
                    all_samples,
                    positive_threshold=float(args.positive_score_threshold),
                    negative_threshold=float(args.negative_score_threshold),
                ),
                "candidate_payloads": candidate_payloads,
                "boundary": "A13-1b consequence-aware head only; official base checkpoint is not included.",
            },
            head_path,
        )

        eval_summary = {
            "official_score": official_score,
            "a13_score": a13_score,
            "score_delta": a13_score - official_score,
            "aggregate_explored_delta": aggregate_explored_delta,
            "min_per_map_explored_delta": min_per_map_explored_delta,
            "landing_improvement": landing_improvement,
            "changed_rate": changed_rate,
            "safe_exec_rate": safe_exec_rate,
            "total_eval_calls": total_calls,
            "total_changed_actions": total_changed,
            "official_aggregate": official_agg,
            "a13_aggregate": a13_agg,
        }
        sample_summary = _sample_summary(
            all_samples,
            positive_threshold=float(args.positive_score_threshold),
            negative_threshold=float(args.negative_score_threshold),
        )
        checks = {
            "max_maps": {"pass": len(all_map_indices) <= int(args.max_gate_maps), "value": len(all_map_indices), "threshold": int(args.max_gate_maps)},
            "max_training_steps": {"pass": int(training["training_steps"]) <= int(args.max_training_steps), "value": int(training["training_steps"]), "threshold": int(args.max_training_steps)},
            "has_consequence_samples": {"pass": len(all_samples) > 0, "value": len(all_samples), "threshold": 1},
            "has_positive_or_negative_labels": {
                "pass": int(sample_summary["positive_count"]) + int(sample_summary["negative_count"]) > 0,
                "value": int(sample_summary["positive_count"]) + int(sample_summary["negative_count"]),
                "threshold": 1,
            },
            "changed_rate": {"pass": changed_rate >= float(args.min_changed_rate), "value": changed_rate, "threshold": float(args.min_changed_rate)},
            "safe_exec_rate": {"pass": safe_exec_rate >= float(args.min_safe_exec_rate), "value": safe_exec_rate, "threshold": float(args.min_safe_exec_rate)},
            "aggregate_explored_delta": {
                "pass": aggregate_explored_delta >= float(args.min_aggregate_explored_delta),
                "value": aggregate_explored_delta,
                "threshold": float(args.min_aggregate_explored_delta),
            },
            "min_per_map_explored_delta": {
                "pass": min_per_map_explored_delta >= float(args.min_per_map_explored_delta),
                "value": min_per_map_explored_delta,
                "threshold": float(args.min_per_map_explored_delta),
            },
            "landing_improvement": {
                "pass": landing_improvement >= float(args.min_landing_improvement),
                "value": landing_improvement,
                "threshold": float(args.min_landing_improvement),
            },
            "replay_schema_valid": {"pass": True, "value": 1.0, "threshold": 1.0},
            "no_scaleup": {"pass": True, "value": 0.0, "threshold": 0.0},
        }
        gate_pass = all(bool(item["pass"]) for item in checks.values())
        failed = [key for key, item in checks.items() if not item["pass"]]
        failure_audit = ""
        if not gate_pass:
            failure_audit = (
                "A13-1b did not pass all tiny consequence-aware gates. "
                f"Failed checks: {failed}. Stop before A13-2. "
                "If changed_rate is still too low, the descriptor head cannot overcome the official logit gaps even with consequence labels. "
                "If explored/landing fail despite movement, consequence labels are not sufficient for stable descriptor-conditioned exploration."
            )
        report.update(
            {
                "ok": bool(gate_pass),
                "decision": "a13_1b_consequence_aware_passed_no_scaleup" if gate_pass else "a13_1b_consequence_aware_failed_stop",
                "elapsed_s": time.time() - start,
                "device": str(device),
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_episode": int(checkpoint.get("episode", -1)),
                "config": vars(args),
                "candidate_payloads": candidate_payloads,
                "sample_summary": sample_summary,
                "training": training,
                "eval_summary": eval_summary,
                "per_map_deltas": per_map_deltas,
                "gate": {
                    "tag": "A13-1b_consequence_aware_smoke",
                    "checks": checks,
                    "allow_scaleup": False,
                },
                "replay": {
                    "transition_path": str(transition_path),
                    "episode_path": str(episode_path),
                    "transition_count": transition_count,
                    "episode_count": episode_count,
                    "schema_ok": True,
                },
                "head_path": str(head_path),
                "official_descriptor_names": list(OFFICIAL_DESCRIPTOR_NAMES),
                "failure_audit": failure_audit,
                "official_scaleup_allowed": False,
                "b80_b120_b160_allowed": False,
            }
        )
    except Exception as exc:
        report.update(
            {
                "ok": False,
                "decision": "a13_1b_exception_failed_stop",
                "elapsed_s": time.time() - start,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "official_scaleup_allowed": False,
                "b80_b120_b160_allowed": False,
            }
        )
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_path

    json_path = output_dir / "marvel_a13_consequence_aware_smoke.json"
    md_path = output_dir / "MARVEL_A13_CONSEQUENCE_AWARE_SMOKE.md"
    write_json(json_path, _jsonable(report))
    _write_markdown(md_path, _jsonable(report))
    print(json.dumps({"ok": report.get("ok"), "decision": report.get("decision"), "json": str(json_path), "md": str(md_path)}, indent=2))
    return 0 if report.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
