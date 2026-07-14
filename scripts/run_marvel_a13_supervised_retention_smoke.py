"""A13-1 supervised retention smoke for descriptor-conditioned MARVEL.

This is the first post-interface A13 gate.  It fine-tunes only the descriptor
conditioning heads around the official MARVEL PolicyNet, using official-policy
retention plus a small descriptor-target behavior signal.  It then evaluates the
same descriptor-conditioned policy through the official TestWorker on a tiny
map subset.

Boundary:
* no SAC updates;
* no from-scratch MARVEL training;
* max maps/steps are enforced by the A13-1 gate;
* pass/fail only authorizes the next tiny gate, never b80/b120/b160.
"""

from __future__ import annotations

import argparse
import contextlib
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

from mdqd.io import read_jsonl, write_json
from method.marvel_a13_descriptor_finetune import DescriptorConditionedPolicyNet, set_base_trainable
from method.marvel_descriptor_replay import build_episode_record, build_transition_record, validate_transition_record
from method.marvel_official_contract import (
    OFFICIAL_DESCRIPTOR_NAMES,
    official_cell_id,
    official_descriptor,
    official_proxy_descriptor_from_record,
)
from scripts.audit_marvel_policy_injection import make_candidate_policy_class
from scripts.run_marvel_descriptor_residual_policy_smoke import (
    _aggregate,
    _policy_score,
    _record_selection_score,
    _run_worker_rows_fixed_seeds,
    _select_records_for_residual,
    marvel_official_benchmark_params,
)
from scripts.run_marvel_official_candidates import _compact_episode_metrics
from scripts.run_marvel_official_smoke import _jsonable


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_a13_supervised_retention_smoke_v1"


@dataclass
class A13SupervisedSample:
    observation: list[Any]
    official_logp: Any
    candidate_logp: Any
    target_prob: Any
    descriptor: list[float]
    candidate_id: str
    map_index: int
    seed: int
    target_weight: float = 1.0


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-run",
        default=str(ROOT / "results" / "patch358_marvel_direct_executor_gate4_b120_full_mdqd_b120_s7"),
    )
    parser.add_argument("--marvel-root", default=str(ROOT / "external" / "public_benchmarks" / "MARVEL"))
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "paper_notes" / "abc_exec_20260626_a13_supervised_retention_smoke_m2"),
    )
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument(
        "--selection",
        choices=["quality", "coverage", "marvel_proxy", "balanced", "official_proxy_diverse"],
        default="official_proxy_diverse",
    )
    parser.add_argument("--collect-map-indices", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--eval-map-indices", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--max-episode-step", type=int, default=24)
    parser.add_argument("--num-sim-steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=260626)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-samples-per-candidate", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--residual-scale", type=float, default=0.25)
    parser.add_argument("--blend-alpha", type=float, default=0.20)
    parser.add_argument("--kl-to-official-coef", type=float, default=0.05)
    parser.add_argument("--behavior-bc-coef", type=float, default=0.10)
    parser.add_argument(
        "--candidate-action-ce-weight",
        type=float,
        default=0.0,
        help="Optional repair: direct CE on the candidate heuristic argmax when soft blend targets are washed out by official logit gaps.",
    )
    parser.add_argument("--z-budget", type=float, default=0.50)
    parser.add_argument("--min-changed-rate", type=float, default=0.10)
    parser.add_argument("--min-safe-exec-rate", type=float, default=0.99)
    parser.add_argument("--min-aggregate-explored-delta", type=float, default=-0.02)
    parser.add_argument("--min-per-map-explored-delta", type=float, default=-0.05)
    parser.add_argument("--min-landing-improvement", type=float, default=0.02)
    parser.add_argument("--max-gate-maps", type=int, default=5)
    parser.add_argument("--max-training-steps", type=int, default=2000)
    parser.add_argument("--save-gifs", action="store_true")
    return parser


@contextlib.contextmanager
def official_marvel_context(marvel_root: Path):
    old_cwd = Path.cwd()
    old_path = list(sys.path)
    os.chdir(marvel_root)
    sys.path.insert(0, str(marvel_root))
    try:
        yield
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_path


def _resolve_device(torch: Any, requested: str) -> Any:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    return torch.device(requested)


def _mean(values: list[float]) -> float:
    return float(mean(values)) if values else 0.0


def _landing_error(target: list[float], metrics: dict[str, Any]) -> float:
    realized = official_descriptor(
        {
            "travel_dist": metrics.get("travel_dist", 0.0),
            "explored_rate": metrics.get("explored_rate", 0.0),
            "success_rate": bool(metrics.get("success_rate", False)),
            "overlap_ratio_mean": metrics.get("mean_overlap_ratio", metrics.get("overlap_ratio", 0.0)),
            "dist_to_0_90": metrics.get("dist_to_0_90"),
        }
    )
    return float(sum(abs(float(a) - float(b)) for a, b in zip(target[:4], realized)) / 4.0)


def _select_records(source_run: Path, top_k: int, selection: str) -> list[dict[str, Any]]:
    path = source_run / "evaluations.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"source evaluations not found: {path}")
    records = read_jsonl(path)
    if not records:
        raise RuntimeError(f"no evaluation records in {path}")
    return _select_records_for_residual(records, int(top_k), str(selection))


class A13CollectionRecorder:
    def __init__(
        self,
        *,
        torch: Any,
        official_policy: Any,
        candidate_policy: Any,
        descriptor: list[float],
        policy_id: str,
        candidate_id: str,
        n_agent: int,
        blend_alpha: float,
        max_samples: int,
        z_budget: float,
    ) -> None:
        self.torch = torch
        self.official_policy = official_policy
        self.candidate_policy = candidate_policy
        self.descriptor = [float(x) for x in descriptor[:4]]
        self.policy_id = str(policy_id)
        self.candidate_id = str(candidate_id)
        self.n_agent = int(n_agent)
        self.blend_alpha = max(0.0, min(1.0, float(blend_alpha)))
        self.max_samples = int(max_samples)
        self.z_budget = float(z_budget)
        self.samples: list[A13SupervisedSample] = []
        self.transition_records: list[dict[str, Any]] = []
        self.validation_errors: list[str] = []
        self.map_index: int | None = None
        self.map_file: str | None = None
        self.map_metadata: dict[str, Any] = {}
        self.seed: int | None = None
        self.call_index = 0
        self.official_policy.eval()
        self.candidate_policy.eval()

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

    def __call__(self, *observation):
        with self.torch.no_grad():
            official_logp = self.official_policy(*observation)
            candidate_logp = self.candidate_policy(*observation)
            official_prob = official_logp.exp()
            candidate_prob = candidate_logp.exp()
            target_prob = (1.0 - self.blend_alpha) * official_prob + self.blend_alpha * candidate_prob
            target_prob = target_prob / target_prob.sum(dim=1, keepdim=True).clamp_min(1.0e-9)
            target_prob = target_prob.masked_fill(official_logp < -1.0e7, 0.0)
            target_prob = target_prob / target_prob.sum(dim=1, keepdim=True).clamp_min(1.0e-9)
            if len(self.samples) < self.max_samples:
                self.samples.append(
                    A13SupervisedSample(
                        observation=[item.detach().cpu().clone() for item in observation],
                        official_logp=official_logp.detach().cpu().clone(),
                        candidate_logp=candidate_logp.detach().cpu().clone(),
                        target_prob=target_prob.detach().cpu().clone(),
                        descriptor=list(self.descriptor),
                        candidate_id=self.candidate_id,
                        map_index=-1 if self.map_index is None else int(self.map_index),
                        seed=-1 if self.seed is None else int(self.seed),
                    )
                )
            for batch_index in range(int(official_logp.shape[0])):
                record = build_transition_record(
                    route="A13_1_collection_official_actions",
                    policy_id=self.policy_id,
                    candidate_id=self.candidate_id,
                    map_index=self.map_index,
                    map_file=self.map_file,
                    map_metadata=self.map_metadata,
                    seed=self.seed,
                    call_index=self.call_index,
                    n_agent=self.n_agent,
                    descriptor_prime=self.descriptor,
                    descriptor_prime_source="official_proxy_descriptor_from_local_elite",
                    observation=observation,
                    official_logp=official_logp,
                    candidate_logp=candidate_logp,
                    target_prob=target_prob,
                    executed_logp=official_logp,
                    executed_action_source="official_collection_retention",
                    reward_components={"blend_alpha": self.blend_alpha, "z_budget": self.z_budget},
                    batch_index=batch_index,
                )
                errors = validate_transition_record(record)
                if errors:
                    self.validation_errors.extend(errors)
                self.transition_records.append(record)
                self.call_index += 1
            return official_logp


class A13EvalRecorder:
    def __init__(
        self,
        *,
        torch: Any,
        official_policy: Any,
        actor: Any,
        descriptor: list[float],
        policy_id: str,
        candidate_id: str,
        n_agent: int,
        z_budget: float,
    ) -> None:
        self.torch = torch
        self.official_policy = official_policy
        self.actor = actor
        self.descriptor = [float(x) for x in descriptor[:4]]
        self.policy_id = str(policy_id)
        self.candidate_id = str(candidate_id)
        self.n_agent = int(n_agent)
        self.z_budget = float(z_budget)
        self.transition_records: list[dict[str, Any]] = []
        self.validation_errors: list[str] = []
        self.changed_count = 0
        self.call_count = 0
        self.episode_call_index = 0
        self.safe_count = 0
        self.map_index: int | None = None
        self.map_file: str | None = None
        self.map_metadata: dict[str, Any] = {}
        self.seed: int | None = None
        self.official_policy.eval()
        self.actor.eval()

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
        self.episode_call_index = 0

    def __call__(self, *observation):
        with self.torch.no_grad():
            official_logp = self.official_policy(*observation)
            descriptor = self.torch.tensor(
                [self.descriptor for _ in range(int(official_logp.shape[0]))],
                device=official_logp.device,
                dtype=official_logp.dtype,
            )
            a13_logp = self.actor(*observation, desc_prime=descriptor, z_budget=self.z_budget)
            official_action = official_logp.argmax(dim=1)
            a13_action = a13_logp.argmax(dim=1)
            valid = official_logp > -1.0e7
            chosen_valid = valid.gather(1, a13_action.reshape(-1, 1)).reshape(-1)
            self.changed_count += int((official_action != a13_action).sum().detach().cpu().item())
            self.safe_count += int(chosen_valid.sum().detach().cpu().item())
            for batch_index in range(int(official_logp.shape[0])):
                record = build_transition_record(
                    route="A13_1_eval_descriptor_actor",
                    policy_id=self.policy_id,
                    candidate_id=self.candidate_id,
                    map_index=self.map_index,
                    map_file=self.map_file,
                    map_metadata=self.map_metadata,
                    seed=self.seed,
                    call_index=self.episode_call_index,
                    n_agent=self.n_agent,
                    descriptor_prime=self.descriptor,
                    descriptor_prime_source="official_proxy_descriptor_from_local_elite",
                    observation=observation,
                    official_logp=official_logp,
                    residual_logp=a13_logp,
                    executed_logp=a13_logp,
                    executed_action_source="a13_descriptor_conditioned_actor",
                    reward_components={"z_budget": self.z_budget},
                    batch_index=batch_index,
                )
                errors = validate_transition_record(record)
                if errors:
                    self.validation_errors.extend(errors)
                self.transition_records.append(record)
                self.episode_call_index += 1
                self.call_count += 1
            return a13_logp

    def summary(self) -> dict[str, float]:
        return {
            "call_count": float(self.call_count),
            "changed_count": float(self.changed_count),
            "changed_rate": self.changed_count / max(1, self.call_count),
            "safe_exec_rate": self.safe_count / max(1, self.call_count),
        }


def _run_recorder_rows(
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
    episode_seeds_by_map: dict[int, int],
    device: Any,
    save_gifs: bool,
) -> list[dict[str, Any]]:
    return _run_worker_rows_fixed_seeds(
        torch=torch,
        np=np,
        tw=tw,
        tp=tp,
        policy=policy,
        policy_label=policy_label,
        params=params,
        map_indices=map_indices,
        map_order=map_order,
        map_metadata_by_file={},
        episode_seeds_by_map=episode_seeds_by_map,
        device=device,
        save_gifs=save_gifs,
    )


def _train_actor(
    *,
    torch: Any,
    actor: Any,
    samples: list[A13SupervisedSample],
    device: Any,
    epochs: int,
    learning_rate: float,
    kl_to_official_coef: float,
    behavior_bc_coef: float,
    candidate_action_ce_weight: float,
    z_budget: float,
    max_training_steps: int,
) -> dict[str, Any]:
    actor.to(device)
    actor.train()
    set_base_trainable(actor.base_policy, False)
    optimizer = torch.optim.Adam([p for p in actor.parameters() if p.requires_grad], lr=float(learning_rate))
    steps = 0
    losses: list[float] = []
    target_ces: list[float] = []
    official_kls: list[float] = []
    official_bcs: list[float] = []
    candidate_action_ces: list[float] = []
    changed_rates: list[float] = []
    for epoch in range(int(epochs)):
        order = list(range(len(samples)))
        random.Random(9900 + epoch).shuffle(order)
        for index in order:
            if steps >= int(max_training_steps):
                break
            sample = samples[index]
            obs = [item.to(device) for item in sample.observation]
            target_prob = sample.target_prob.to(device)
            official_logp = sample.official_logp.to(device)
            candidate_logp = sample.candidate_logp.to(device)
            descriptor = torch.tensor(
                [sample.descriptor for _ in range(int(target_prob.shape[0]))],
                device=device,
                dtype=target_prob.dtype,
            )
            pred_logp = actor(*obs, desc_prime=descriptor, z_budget=float(z_budget))
            pred_prob = pred_logp.exp()
            target_ce = -(target_prob * pred_logp).sum(dim=1).mean()
            official_prob = official_logp.exp()
            kl_pred_official = (pred_prob * (pred_logp - official_logp).clamp(min=-30.0, max=30.0)).sum(dim=1).mean()
            official_bc = -(official_prob * pred_logp).sum(dim=1).mean()
            candidate_action = candidate_logp.argmax(dim=1)
            candidate_action_ce = torch.nn.functional.nll_loss(pred_logp, candidate_action)
            loss = (
                float(sample.target_weight) * target_ce
                + float(kl_to_official_coef) * kl_pred_official
                + float(behavior_bc_coef) * official_bc
                + float(candidate_action_ce_weight) * candidate_action_ce
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), max_norm=10.0)
            optimizer.step()
            with torch.no_grad():
                changed = (pred_logp.argmax(dim=1) != official_logp.argmax(dim=1)).float().mean()
            losses.append(float(loss.detach().cpu().item()))
            target_ces.append(float(target_ce.detach().cpu().item()))
            official_kls.append(float(kl_pred_official.detach().cpu().item()))
            official_bcs.append(float(official_bc.detach().cpu().item()))
            candidate_action_ces.append(float(candidate_action_ce.detach().cpu().item()))
            changed_rates.append(float(changed.detach().cpu().item()))
            steps += 1
        if steps >= int(max_training_steps):
            break
    actor.eval()
    return {
        "sample_count": len(samples),
        "epochs_requested": int(epochs),
        "training_steps": int(steps),
        "mean_loss": _mean(losses),
        "mean_target_ce": _mean(target_ces),
        "mean_kl_pred_to_official": _mean(official_kls),
        "mean_official_bc": _mean(official_bcs),
        "mean_candidate_action_ce": _mean(candidate_action_ces),
        "candidate_action_ce_weight": float(candidate_action_ce_weight),
        "offline_changed_rate": _mean(changed_rates),
    }


def _episode_seed(base_seed: int, candidate_index: int, map_index: int) -> int:
    return int(base_seed) + 1009 * int(map_index) + 3001 * int(candidate_index) + 17


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(_jsonable(row), sort_keys=True) + "\n")
    return len(rows)


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    gate = payload.get("gate", {})
    eval_summary = payload.get("eval_summary", {})
    lines = [
        "# MARVEL A13-1 Supervised Retention Smoke",
        "",
        f"OK: `{payload.get('ok')}`",
        f"Decision: `{payload.get('decision')}`",
        f"Official scale-up allowed: `{payload.get('official_scaleup_allowed')}`",
        "",
        "## Gate",
        "",
        "| Check | Pass | Value | Threshold |",
        "|---|---:|---:|---:|",
    ]
    for key, item in gate.get("checks", {}).items():
        lines.append(f"| `{key}` | `{item.get('pass')}` | `{item.get('value')}` | `{item.get('threshold')}` |")
    lines.extend(
        [
            "",
            "## Summary",
            "",
            "```text",
            f"changed_rate = {eval_summary.get('changed_rate')}",
            f"safe_exec_rate = {eval_summary.get('safe_exec_rate')}",
            f"aggregate_explored_delta = {eval_summary.get('aggregate_explored_delta')}",
            f"min_per_map_explored_delta = {eval_summary.get('min_per_map_explored_delta')}",
            f"landing_improvement = {eval_summary.get('landing_improvement')}",
            "```",
            "",
            "## Boundary",
            "",
            "A13-1 is a tiny supervised-retention smoke only. It does not run SAC updates, does not authorize b80/b120/b160, and does not claim official MARVEL success.",
            "",
        ]
    )
    if not payload.get("ok"):
        lines.extend(
            [
                "## Failure Audit",
                "",
                payload.get("failure_audit", "No failure audit recorded."),
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    source_run = Path(args.source_run).resolve()
    marvel_root = Path(args.marvel_root).resolve()
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "ok": False,
        "decision": "not_run",
        "official_scaleup_allowed": False,
        "b80_b120_b160_allowed": False,
        "source_run": str(source_run),
        "output_dir": str(output_dir),
        "boundary": "A13-1 supervised retention smoke only.",
    }
    old_cwd = Path.cwd()
    start = time.time()
    try:
        selected = _select_records(source_run, int(args.top_k), str(args.selection))
        all_map_indices = sorted(set(int(x) for x in list(args.collect_map_indices) + list(args.eval_map_indices)))
        if len(all_map_indices) > int(args.max_gate_maps):
            raise RuntimeError(f"A13-1 max maps exceeded: {len(all_map_indices)} > {args.max_gate_maps}")

        with official_marvel_context(marvel_root):
            import numpy as np
            import torch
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
            params = marvel_official_benchmark_params(
                max_episode_step=int(args.max_episode_step),
                num_sim_steps=int(args.num_sim_steps),
            )
            candidate_policy_cls = make_candidate_policy_class(torch)
            all_samples: list[A13SupervisedSample] = []
            all_transition_records: list[dict[str, Any]] = []
            all_episode_records: list[dict[str, Any]] = []
            candidate_payloads: list[dict[str, Any]] = []
            replay_validation_errors: list[str] = []

            tw.SAVE_GIFS = bool(args.save_gifs)
            tp.SAVE_GIFS = bool(args.save_gifs)

            for candidate_index, record in enumerate(selected):
                cid = str(record.get("candidate_id", f"candidate_{candidate_index}"))
                descriptor = [float(x) for x in official_proxy_descriptor_from_record(record)]
                values = dict(record.get("values") or {})
                official_collect = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
                official_collect.load_state_dict(checkpoint["policy_model"])
                official_collect.eval()
                candidate_collect = candidate_policy_cls(values, cid).to(device)
                candidate_collect.eval()
                collector = A13CollectionRecorder(
                    torch=torch,
                    official_policy=official_collect,
                    candidate_policy=candidate_collect,
                    descriptor=descriptor,
                    policy_id=f"A13_collect_{cid}",
                    candidate_id=cid,
                    n_agent=int(params["n_agent"]),
                    blend_alpha=float(args.blend_alpha),
                    max_samples=int(args.max_samples_per_candidate),
                    z_budget=float(args.z_budget),
                )
                seed_by_map = {
                    int(map_index): _episode_seed(int(args.seed), candidate_index, int(map_index))
                    for map_index in args.collect_map_indices
                }
                collection_rows = _run_recorder_rows(
                    torch=torch,
                    np=np,
                    tw=tw,
                    tp=tp,
                    policy=collector,
                    policy_label="a13_collection_official_actions",
                    params=params,
                    map_indices=[int(x) for x in args.collect_map_indices],
                    map_order=map_order,
                    episode_seeds_by_map=seed_by_map,
                    device=device,
                    save_gifs=bool(args.save_gifs),
                )
                replay_validation_errors.extend(collector.validation_errors)
                all_samples.extend(collector.samples)
                all_transition_records.extend(collector.transition_records)
                for row in collection_rows:
                    all_episode_records.append(
                        build_episode_record(
                            route="A13_1_collection_official_actions",
                            policy_id=f"A13_collect_{cid}",
                            candidate_id=cid,
                            map_index=int(row["map_index"]),
                            map_file=str(row["map_file"]),
                            map_metadata=dict(row.get("map_metadata") or {}),
                            seed=int(row["seed"]),
                            descriptor_prime=descriptor,
                            descriptor_prime_source="official_proxy_descriptor_from_local_elite",
                            metrics=row["compact_metrics"],
                            transition_count=int(len(collector.transition_records)),
                            source_quality=float(record.get("quality", 0.0)),
                        )
                    )
                candidate_payloads.append(
                    {
                        "candidate_id": cid,
                        "record": record,
                        "values": values,
                        "descriptor": descriptor,
                        "descriptor_cell": official_cell_id(tuple(descriptor)),
                        "selection_score": _record_selection_score(record, str(args.selection)),
                        "source_quality": float(record.get("quality", 0.0)),
                        "collected_samples": len(collector.samples),
                    }
                )

            if replay_validation_errors:
                raise RuntimeError(f"replay validation failed: {sorted(set(replay_validation_errors))[:12]}")
            if not all_samples:
                raise RuntimeError("A13-1 collected zero supervised samples")

            actor_base = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
            actor_base.load_state_dict(checkpoint["policy_model"])
            actor_base.eval()
            actor = DescriptorConditionedPolicyNet(
                actor_base,
                hidden_dim=int(args.hidden_dim),
                residual_scale=float(args.residual_scale),
            ).to(device)
            set_base_trainable(actor.base_policy, False)
            training = _train_actor(
                torch=torch,
                actor=actor,
                samples=all_samples,
                device=device,
                epochs=int(args.epochs),
                learning_rate=float(args.learning_rate),
                kl_to_official_coef=float(args.kl_to_official_coef),
                behavior_bc_coef=float(args.behavior_bc_coef),
                candidate_action_ce_weight=float(args.candidate_action_ce_weight),
                z_budget=float(args.z_budget),
                max_training_steps=int(args.max_training_steps),
            )

            all_official_rows: list[dict[str, Any]] = []
            all_a13_rows: list[dict[str, Any]] = []
            eval_recorders: list[A13EvalRecorder] = []
            for candidate_index, payload in enumerate(candidate_payloads):
                cid = str(payload["candidate_id"])
                descriptor = [float(x) for x in payload["descriptor"]]
                seed_by_map = {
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
                    episode_seeds_by_map=seed_by_map,
                    device=device,
                    save_gifs=bool(args.save_gifs),
                )
                eval_official_for_recorder = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
                eval_official_for_recorder.load_state_dict(checkpoint["policy_model"])
                eval_official_for_recorder.eval()
                recorder = A13EvalRecorder(
                    torch=torch,
                    official_policy=eval_official_for_recorder,
                    actor=actor,
                    descriptor=descriptor,
                    policy_id=f"A13_descriptor_actor_{cid}",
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
                    policy_label="a13_descriptor_actor",
                    params=params,
                    map_indices=[int(x) for x in args.eval_map_indices],
                    map_order=map_order,
                    episode_seeds_by_map=seed_by_map,
                    device=device,
                    save_gifs=bool(args.save_gifs),
                )
                for row in official_rows:
                    row["candidate_id"] = cid
                    row["descriptor_prime"] = descriptor
                for row in a13_rows:
                    row["candidate_id"] = cid
                    row["descriptor_prime"] = descriptor
                replay_validation_errors.extend(recorder.validation_errors)
                all_transition_records.extend(recorder.transition_records)
                eval_recorders.append(recorder)
                all_official_rows.extend(official_rows)
                all_a13_rows.extend(a13_rows)
                for policy_label, rows in (("official_checkpoint", official_rows), ("a13_descriptor_actor", a13_rows)):
                    for row in rows:
                        all_episode_records.append(
                            build_episode_record(
                                route=f"A13_1_eval_{policy_label}",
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
                        "explored_delta": float(a13_metrics.get("explored_rate", 0.0)) - float(official_metrics.get("explored_rate", 0.0)),
                        "success_delta": float(a13_metrics.get("success_rate", 0.0)) - float(official_metrics.get("success_rate", 0.0)),
                        "overlap_delta": float(a13_metrics.get("mean_overlap_ratio", 0.0)) - float(official_metrics.get("mean_overlap_ratio", 0.0)),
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
            aggregate_explored_delta = float(a13_agg.get("mean_explored_rate", 0.0)) - float(official_agg.get("mean_explored_rate", 0.0))
            min_per_map_explored_delta = min((float(row["explored_delta"]) for row in per_map_deltas), default=0.0)
            landing_improvement = _mean(landing_improvements)
            transition_path = output_dir / "marvel_a13_replay_transitions.jsonl"
            episode_path = output_dir / "marvel_a13_replay_episodes.jsonl"
            transition_count = _write_jsonl(transition_path, all_transition_records)
            episode_count = _write_jsonl(episode_path, all_episode_records)
            head_path = output_dir / "a13_descriptor_actor_head.pth"
            torch.save(
                {
                    "condition_encoder": {k: v.detach().cpu() for k, v in actor.condition_encoder.state_dict().items()},
                    "action_residual": {k: v.detach().cpu() for k, v in actor.action_residual.state_dict().items()},
                    "config": vars(args),
                    "training": training,
                    "candidate_payloads": candidate_payloads,
                    "boundary": "A13-1 supervised retention head only; official base checkpoint is not included.",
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
            checks = {
                "max_maps": {"pass": len(all_map_indices) <= int(args.max_gate_maps), "value": len(all_map_indices), "threshold": int(args.max_gate_maps)},
                "max_training_steps": {"pass": int(training["training_steps"]) <= int(args.max_training_steps), "value": int(training["training_steps"]), "threshold": int(args.max_training_steps)},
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
            failure_audit = ""
            if not gate_pass:
                failed = [key for key, item in checks.items() if not item["pass"]]
                failure_audit = (
                    "A13-1 did not pass all supervised retention gates. "
                    f"Failed checks: {failed}. Stop before A13-2; inspect per-map deltas, "
                    "target-realized descriptor landing, and whether blend/retention loss is too inert or too disruptive."
                )
            report.update(
                {
                    "ok": bool(gate_pass),
                    "decision": "a13_1_supervised_retention_passed_no_scaleup" if gate_pass else "a13_1_supervised_retention_failed_stop",
                    "elapsed_s": time.time() - start,
                    "device": str(device),
                    "checkpoint_path": str(checkpoint_path),
                    "selected_count": len(selected),
                    "candidate_payloads": candidate_payloads,
                    "training": training,
                    "eval_summary": eval_summary,
                    "per_map_deltas": per_map_deltas,
                    "gate": {
                        "tag": "A13-1_supervised_retention_smoke",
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
                "decision": "a13_1_exception_failed_stop",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "official_scaleup_allowed": False,
                "b80_b120_b160_allowed": False,
            }
        )
    finally:
        os.chdir(old_cwd)

    json_path = output_dir / "marvel_a13_supervised_retention_smoke.json"
    md_path = output_dir / "MARVEL_A13_SUPERVISED_RETENTION_SMOKE.md"
    write_json(json_path, _jsonable(report))
    _write_markdown(md_path, _jsonable(report))
    print(json.dumps({"ok": report.get("ok"), "decision": report.get("decision"), "json": str(json_path), "md": str(md_path)}, indent=2))
    return 0 if report.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
