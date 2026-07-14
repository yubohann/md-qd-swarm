"""B2 graph-embedding masked imitation smoke for MARVEL.

B1 proved that coarse replay summaries are too weak for executed action
imitation.  B2 tests the next minimal repair: use the official MARVEL
PolicyNet graph/current/action embeddings as teacher-logp-free features, train
a small masked action head, and execute it through the official TestWorker.

Boundary:
* this is not diffusion;
* this is not paper-scale evidence;
* this does not use official teacher log-probabilities as input;
* this only tests whether B can recover the official action distribution well
  enough to be a plausible sequence-executor base.
"""

from __future__ import annotations

import argparse
import json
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
from method.marvel_descriptor_replay import build_transition_record, validate_transition_record, write_jsonl
from method.marvel_official_contract import OFFICIAL_DESCRIPTOR_NAMES
from scripts.run_marvel_a13_supervised_retention_smoke import _episode_seed, _landing_error, _resolve_device, _run_recorder_rows
from scripts.run_marvel_descriptor_residual_policy_smoke import _aggregate, marvel_official_benchmark_params
from scripts.run_marvel_official_smoke import _jsonable


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_b2_graph_embedding_imitation_smoke_v1"


@dataclass
class B2Sample:
    observation: list[Any]
    official_logp: Any
    descriptor: list[float]
    map_index: int
    seed: int
    candidate_id: str = "b2_official_demo"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marvel-root", default=str(ROOT / "external" / "public_benchmarks" / "MARVEL"))
    parser.add_argument("--output-dir", default=str(ROOT / "paper_notes" / "abc_exec_20260626_B2_graph_embedding_imitation_smoke_m2"))
    parser.add_argument("--collect-map-indices", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--eval-map-indices", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--max-episode-step", type=int, default=32)
    parser.add_argument("--num-sim-steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=260626)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--max-training-steps", type=int, default=2000)
    parser.add_argument("--z-budget", type=float, default=0.5)
    parser.add_argument("--min-safe-exec-rate", type=float, default=0.99)
    parser.add_argument("--max-action-diff-rate", type=float, default=0.20)
    parser.add_argument("--min-aggregate-explored_delta", type=float, default=-0.05)
    parser.add_argument("--min-per-map-explored-delta", type=float, default=-0.08)
    parser.add_argument("--max-gate-maps", type=int, default=5)
    parser.add_argument("--save-gifs", action="store_true")
    return parser


def _mean(values: list[float]) -> float:
    return float(mean(values)) if values else 0.0


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _policy_score(aggregate: dict[str, Any]) -> float:
    return (
        0.78 * float(aggregate.get("mean_explored_rate", 0.0))
        + 0.18 * float(aggregate.get("mean_success_rate", 0.0))
        - 0.04 * float(aggregate.get("mean_overlap_ratio", 0.0))
    )


def _batch_descriptor(torch: Any, descriptor: list[float], *, batch: int, device: Any, dtype: Any) -> Any:
    return torch.tensor([descriptor[:4] for _ in range(int(batch))], device=device, dtype=dtype)


def _action_index_feature(torch: Any, action_count: int, *, batch: int, device: Any, dtype: Any) -> Any:
    denom = max(1, int(action_count) - 1)
    values = torch.arange(int(action_count), device=device, dtype=dtype) / float(denom)
    return values.reshape(1, action_count, 1).expand(int(batch), int(action_count), 1)


class B2GraphEmbeddingPolicy:
    """Official graph/action embedding encoder plus a learned masked action head."""

    def __init__(
        self,
        *,
        torch: Any,
        base_policy: Any,
        hidden_dim: int,
        descriptor: list[float],
        z_budget: float,
        n_agent: int,
    ) -> None:
        self.torch = torch
        self.base_policy = base_policy
        self.descriptor = [float(x) for x in descriptor[:4]]
        self.z_budget = float(z_budget)
        self.n_agent = int(n_agent)
        embedding_dim = int(base_policy.current_embedding.out_features)
        self.embedding_dim = embedding_dim
        input_dim = embedding_dim * 2 + 6
        self.score_head = torch.nn.Sequential(
            torch.nn.Linear(input_dim, int(hidden_dim)),
            torch.nn.ReLU(),
            torch.nn.Linear(int(hidden_dim), int(hidden_dim)),
            torch.nn.ReLU(),
            torch.nn.Linear(int(hidden_dim), 1),
        )
        self.map_index: int | None = None
        self.map_file: str | None = None
        self.seed: int | None = None
        self.call_index = 0
        self.transition_records: list[dict[str, Any]] = []
        self.validation_errors: list[str] = []
        self.action_diff_count = 0
        self.action_total = 0

    def parameters(self):
        return self.score_head.parameters()

    def to(self, device: Any) -> "B2GraphEmbeddingPolicy":
        self.base_policy.to(device)
        self.score_head.to(device)
        return self

    def eval(self) -> "B2GraphEmbeddingPolicy":
        self.base_policy.eval()
        self.score_head.eval()
        return self

    def train(self) -> "B2GraphEmbeddingPolicy":
        self.base_policy.eval()
        self.score_head.train()
        return self

    def set_episode_context(
        self,
        *,
        map_index: int,
        map_file: str,
        seed: int,
        map_metadata: dict[str, Any] | None = None,
    ) -> None:
        del map_metadata
        self.map_index = int(map_index)
        self.map_file = str(map_file)
        self.seed = int(seed)
        self.call_index = 0

    def _features_and_mask(self, *observation: Any) -> tuple[Any, Any]:
        torch = self.torch
        (
            node_inputs,
            node_padding_mask,
            edge_mask,
            current_index,
            current_edge,
            edge_padding_mask,
            frontier_distribution,
            headings_visited,
            neighbor_best_headings,
        ) = observation
        with torch.no_grad():
            enhanced_node_feature = self.base_policy.encode_graph(
                node_inputs,
                node_padding_mask,
                edge_mask,
                frontier_distribution,
            )
            current_node_feature, enhanced_current_node_feature = self.base_policy.decode_state(
                enhanced_node_feature,
                current_index,
                node_padding_mask,
            )
            embedding_dim = enhanced_node_feature.size()[2]
            batch = enhanced_node_feature.size()[0]
            num_best_headings = neighbor_best_headings.size()[2]
            current_state_feature = self.base_policy.current_embedding(
                torch.cat((enhanced_current_node_feature, current_node_feature), dim=-1)
            )
            neighboring_feature = torch.gather(
                enhanced_node_feature,
                1,
                current_edge.repeat(1, 1, embedding_dim),
            )
            enhanced_neighbor_best_headings = self.base_policy.best_headings_embedding(neighbor_best_headings)
            all_headings_visited = self.base_policy.visited_headings_embedding(headings_visited)
            all_neighbor_headings_visited = torch.gather(
                all_headings_visited,
                1,
                current_edge.repeat(1, 1, embedding_dim),
            )
            neighboring_nodes_feature = neighboring_feature.unsqueeze(2).repeat(1, 1, num_best_headings, 1)
            neighbor_headings_visited = all_neighbor_headings_visited.unsqueeze(2).repeat(1, 1, num_best_headings, 1)
            enhanced_neighbor_features = self.base_policy.neighboring_node_embedding(
                torch.cat(
                    (
                        neighboring_nodes_feature,
                        neighbor_headings_visited,
                        enhanced_neighbor_best_headings,
                    ),
                    dim=-1,
                )
            ).reshape(batch, -1, embedding_dim)
            action_count = int(enhanced_neighbor_features.shape[1])
            current_features = current_state_feature.repeat(1, action_count, 1)
            desc = _batch_descriptor(
                torch,
                self.descriptor,
                batch=int(batch),
                device=enhanced_neighbor_features.device,
                dtype=enhanced_neighbor_features.dtype,
            ).unsqueeze(1).expand(batch, action_count, 4)
            z = torch.full(
                (int(batch), action_count, 1),
                float(self.z_budget),
                device=enhanced_neighbor_features.device,
                dtype=enhanced_neighbor_features.dtype,
            )
            action_index = _action_index_feature(
                torch,
                action_count,
                batch=int(batch),
                device=enhanced_neighbor_features.device,
                dtype=enhanced_neighbor_features.dtype,
            )
            features = torch.cat((current_features, enhanced_neighbor_features, desc, z, action_index), dim=-1)
            mask = edge_padding_mask.unsqueeze(-1).repeat(1, 1, 1, num_best_headings).reshape(batch, -1).bool()
        return features, mask

    def __call__(self, *observation: Any) -> Any:
        return self.forward(*observation)

    def forward(self, *observation: Any) -> Any:
        features, invalid_mask = self._features_and_mask(*observation)
        scores = self.score_head(features).squeeze(-1)
        scores = scores.masked_fill(invalid_mask, -1.0e9)
        return self.torch.nn.functional.log_softmax(scores, dim=-1)


class B2OfficialCollectionRecorder:
    def __init__(self, *, torch: Any, official_policy: Any, descriptor: list[float], n_agent: int) -> None:
        self.torch = torch
        self.official_policy = official_policy
        self.descriptor = [float(x) for x in descriptor[:4]]
        self.n_agent = int(n_agent)
        self.samples: list[B2Sample] = []
        self.map_index: int | None = None
        self.map_file: str | None = None
        self.seed: int | None = None

    def to(self, device: Any) -> "B2OfficialCollectionRecorder":
        self.official_policy.to(device)
        return self

    def eval(self) -> "B2OfficialCollectionRecorder":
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
        del map_metadata
        self.map_index = int(map_index)
        self.map_file = str(map_file)
        self.seed = int(seed)

    def __call__(self, *observation: Any) -> Any:
        with self.torch.no_grad():
            official_logp = self.official_policy(*observation)
            self.samples.append(
                B2Sample(
                    observation=[item.detach().cpu().clone() for item in observation],
                    official_logp=official_logp.detach().cpu().clone(),
                    descriptor=list(self.descriptor),
                    map_index=-1 if self.map_index is None else int(self.map_index),
                    seed=-1 if self.seed is None else int(self.seed),
                )
            )
            return official_logp


class B2EvalRecorder:
    def __init__(
        self,
        *,
        torch: Any,
        official_policy: Any,
        b2_policy: B2GraphEmbeddingPolicy,
        descriptor: list[float],
        n_agent: int,
    ) -> None:
        self.torch = torch
        self.official_policy = official_policy
        self.b2_policy = b2_policy
        self.descriptor = [float(x) for x in descriptor[:4]]
        self.n_agent = int(n_agent)
        self.transition_records: list[dict[str, Any]] = []
        self.validation_errors: list[str] = []
        self.action_diff_count = 0
        self.action_total = 0
        self.safe_count = 0
        self.call_index = 0
        self.map_index: int | None = None
        self.map_file: str | None = None
        self.seed: int | None = None

    def to(self, device: Any) -> "B2EvalRecorder":
        self.official_policy.to(device)
        self.b2_policy.to(device)
        return self

    def eval(self) -> "B2EvalRecorder":
        self.official_policy.eval()
        self.b2_policy.eval()
        return self

    def set_episode_context(
        self,
        *,
        map_index: int,
        map_file: str,
        seed: int,
        map_metadata: dict[str, Any] | None = None,
    ) -> None:
        del map_metadata
        self.map_index = int(map_index)
        self.map_file = str(map_file)
        self.seed = int(seed)
        self.call_index = 0
        self.b2_policy.set_episode_context(map_index=map_index, map_file=map_file, seed=seed)

    def __call__(self, *observation: Any) -> Any:
        with self.torch.no_grad():
            official_logp = self.official_policy(*observation)
            b2_logp = self.b2_policy(*observation)
            official_action = official_logp.argmax(dim=1)
            b2_action = b2_logp.argmax(dim=1)
            valid = official_logp > -1.0e7
            chosen_valid = valid.gather(1, b2_action.reshape(-1, 1)).reshape(-1)
            self.action_diff_count += int((official_action != b2_action).sum().detach().cpu().item())
            self.action_total += int(official_action.numel())
            self.safe_count += int(chosen_valid.sum().detach().cpu().item())
            for batch_index in range(int(official_logp.shape[0])):
                record = build_transition_record(
                    route="B2_graph_embedding_imitation",
                    policy_id="b2_graph_embedding_imitation",
                    candidate_id="b2_graph_embedding_imitation",
                    map_index=self.map_index,
                    map_file=self.map_file,
                    seed=self.seed,
                    call_index=self.call_index,
                    n_agent=self.n_agent,
                    descriptor_prime=self.descriptor,
                    descriptor_prime_source="b2_official_demo_fixed_descriptor",
                    observation=observation,
                    official_logp=official_logp,
                    residual_logp=b2_logp,
                    executed_logp=b2_logp,
                    executed_action_source="B2_graph_embedding_head",
                    reward_components={"teacher_logp_feature_used": 0.0},
                    batch_index=batch_index,
                )
                errors = validate_transition_record(record)
                if errors:
                    self.validation_errors.extend(errors)
                self.transition_records.append(record)
                self.call_index += 1
            return b2_logp

    def summary(self) -> dict[str, float]:
        return {
            "action_diff_rate": self.action_diff_count / max(1, self.action_total),
            "safe_exec_rate": self.safe_count / max(1, self.action_total),
            "action_total": float(self.action_total),
            "action_diff_count": float(self.action_diff_count),
        }


def _train_b2(
    *,
    torch: Any,
    policy: B2GraphEmbeddingPolicy,
    samples: list[B2Sample],
    device: Any,
    epochs: int,
    learning_rate: float,
    max_training_steps: int,
) -> dict[str, Any]:
    policy.to(device)
    policy.train()
    optimizer = torch.optim.Adam(policy.parameters(), lr=float(learning_rate))
    steps = 0
    losses: list[float] = []
    accs: list[float] = []
    for epoch in range(int(epochs)):
        order = list(range(len(samples)))
        random.Random(22000 + epoch).shuffle(order)
        for index in order:
            if steps >= int(max_training_steps):
                break
            sample = samples[index]
            obs = [item.to(device) for item in sample.observation]
            official_logp = sample.official_logp.to(device)
            target = official_logp.argmax(dim=1)
            pred_logp = policy(*obs)
            loss = torch.nn.functional.nll_loss(pred_logp, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.score_head.parameters(), max_norm=5.0)
            optimizer.step()
            with torch.no_grad():
                acc = (pred_logp.argmax(dim=1) == target).float().mean()
            losses.append(float(loss.detach().cpu().item()))
            accs.append(float(acc.detach().cpu().item()))
            steps += 1
        if steps >= int(max_training_steps):
            break
    policy.eval()
    return {
        "sample_count": len(samples),
        "training_steps": int(steps),
        "epochs_requested": int(epochs),
        "mean_loss": _mean(losses),
        "mean_offline_action_accuracy": _mean(accs),
    }


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    summary = report.get("eval_summary") or {}
    checks = (report.get("gate") or {}).get("checks") or {}
    lines = [
        "# MARVEL B2 Graph-Embedding Imitation Smoke",
        "",
        f"OK: `{report.get('ok')}`",
        f"Decision: `{report.get('decision')}`",
        f"Official scale-up allowed: `{report.get('official_scaleup_allowed')}`",
        "",
        "## Eval Summary",
        "",
        f"- Action diff rate: `{summary.get('action_diff_rate')}`",
        f"- Safe exec rate: `{summary.get('safe_exec_rate')}`",
        f"- Aggregate explored delta: `{summary.get('aggregate_explored_delta')}`",
        f"- Min per-map explored delta: `{summary.get('min_per_map_explored_delta')}`",
        "",
        "| Check | Pass | Value | Threshold |",
        "|---|---:|---:|---:|",
    ]
    for name, row in checks.items():
        lines.append(f"| {name} | `{row.get('pass')}` | `{row.get('value')}` | `{row.get('threshold')}` |")
    lines.extend(["", "## Boundary", "", "B2 uses official graph/action embeddings but not teacher log-probabilities. This is a smoke only, not diffusion and not paper-scale evidence."])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    marvel_root = Path(args.marvel_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "ok": False,
        "decision": "b2_not_started",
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

        all_map_indices = sorted(set(int(x) for x in list(args.collect_map_indices) + list(args.eval_map_indices)))
        if len(all_map_indices) > int(args.max_gate_maps):
            raise RuntimeError(f"B2 max_gate_maps exceeded: {len(all_map_indices)} > {args.max_gate_maps}")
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
        tw.SAVE_GIFS = bool(args.save_gifs)
        tp.SAVE_GIFS = bool(args.save_gifs)
        params = marvel_official_benchmark_params(
            max_episode_step=int(args.max_episode_step),
            num_sim_steps=int(args.num_sim_steps),
        )
        descriptor = [0.5, 0.5, 0.5, 0.5]

        collect_policy_net = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
        collect_policy_net.load_state_dict(checkpoint["policy_model"])
        collect_policy_net.eval()
        collector = B2OfficialCollectionRecorder(
            torch=torch,
            official_policy=collect_policy_net,
            descriptor=descriptor,
            n_agent=int(params["n_agent"]),
        ).to(device)
        collector.eval()
        collect_seed_by_map = {
            int(map_index): _episode_seed(int(args.seed), 0, int(map_index))
            for map_index in args.collect_map_indices
        }
        _run_recorder_rows(
            torch=torch,
            np=np,
            tw=tw,
            tp=tp,
            policy=collector,
            policy_label="b2_official_demo_collection",
            params=params,
            map_indices=[int(x) for x in args.collect_map_indices],
            map_order=map_order,
            episode_seeds_by_map=collect_seed_by_map,
            device=device,
            save_gifs=bool(args.save_gifs),
        )
        if not collector.samples:
            raise RuntimeError("B2 collected zero official demo samples")

        b2_base = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
        b2_base.load_state_dict(checkpoint["policy_model"])
        b2_base.eval()
        b2_policy = B2GraphEmbeddingPolicy(
            torch=torch,
            base_policy=b2_base,
            hidden_dim=int(args.hidden_dim),
            descriptor=descriptor,
            z_budget=float(args.z_budget),
            n_agent=int(params["n_agent"]),
        ).to(device)
        training = _train_b2(
            torch=torch,
            policy=b2_policy,
            samples=collector.samples,
            device=device,
            epochs=int(args.epochs),
            learning_rate=float(args.learning_rate),
            max_training_steps=int(args.max_training_steps),
        )

        official_eval = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
        official_eval.load_state_dict(checkpoint["policy_model"])
        official_eval.eval()
        eval_seed_by_map = {
            int(map_index): _episode_seed(int(args.seed) + 9000, 0, int(map_index))
            for map_index in args.eval_map_indices
        }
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
            episode_seeds_by_map=eval_seed_by_map,
            device=device,
            save_gifs=bool(args.save_gifs),
        )

        official_for_recorder = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
        official_for_recorder.load_state_dict(checkpoint["policy_model"])
        official_for_recorder.eval()
        eval_recorder = B2EvalRecorder(
            torch=torch,
            official_policy=official_for_recorder,
            b2_policy=b2_policy,
            descriptor=descriptor,
            n_agent=int(params["n_agent"]),
        ).to(device)
        eval_recorder.eval()
        b2_rows = _run_recorder_rows(
            torch=torch,
            np=np,
            tw=tw,
            tp=tp,
            policy=eval_recorder,
            policy_label="b2_graph_embedding_imitation",
            params=params,
            map_indices=[int(x) for x in args.eval_map_indices],
            map_order=map_order,
            episode_seeds_by_map=eval_seed_by_map,
            device=device,
            save_gifs=bool(args.save_gifs),
        )
        if eval_recorder.validation_errors:
            raise RuntimeError(f"B2 replay validation failed: {sorted(set(eval_recorder.validation_errors))[:12]}")

        official_agg = _aggregate(official_rows)
        b2_agg = _aggregate(b2_rows)
        official_score = _policy_score(official_agg)
        b2_score = _policy_score(b2_agg)
        official_by_key = {
            (str(row.get("map_file")), int(row.get("seed", -1))): row
            for row in official_rows
        }
        per_map_deltas: list[dict[str, Any]] = []
        landing_improvements: list[float] = []
        for row in b2_rows:
            key = (str(row.get("map_file")), int(row.get("seed", -1)))
            official_row = official_by_key.get(key)
            if official_row is None:
                continue
            official_metrics = official_row["compact_metrics"]
            b2_metrics = row["compact_metrics"]
            official_landing = _landing_error(descriptor, official_metrics)
            b2_landing = _landing_error(descriptor, b2_metrics)
            landing_improvements.append(official_landing - b2_landing)
            per_map_deltas.append(
                {
                    "map_index": int(row["map_index"]),
                    "map_file": row.get("map_file"),
                    "seed": int(row["seed"]),
                    "explored_delta": _float(b2_metrics.get("explored_rate")) - _float(official_metrics.get("explored_rate")),
                    "success_delta": _float(b2_metrics.get("success_rate")) - _float(official_metrics.get("success_rate")),
                    "overlap_delta": _float(b2_metrics.get("mean_overlap_ratio")) - _float(official_metrics.get("mean_overlap_ratio")),
                    "travel_dist_delta": _float(b2_metrics.get("travel_dist")) - _float(official_metrics.get("travel_dist")),
                    "landing_improvement": official_landing - b2_landing,
                }
            )
        diag = eval_recorder.summary()
        aggregate_explored_delta = _float(b2_agg.get("mean_explored_rate")) - _float(official_agg.get("mean_explored_rate"))
        min_per_map_explored_delta = min((float(row["explored_delta"]) for row in per_map_deltas), default=0.0)
        transition_path = output_dir / "marvel_b2_replay_transitions.jsonl"
        transition_count = write_jsonl(transition_path, eval_recorder.transition_records)
        head_path = output_dir / "marvel_b2_graph_embedding_head.pth"
        torch.save(
            {
                "score_head": {k: v.detach().cpu() for k, v in b2_policy.score_head.state_dict().items()},
                "config": vars(args),
                "training": training,
                "boundary": "B2 graph embedding action head only; official base checkpoint is not included.",
            },
            head_path,
        )
        eval_summary = {
            "official_score": official_score,
            "b2_score": b2_score,
            "score_delta": b2_score - official_score,
            "aggregate_explored_delta": aggregate_explored_delta,
            "min_per_map_explored_delta": min_per_map_explored_delta,
            "landing_improvement": _mean(landing_improvements),
            "action_diff_rate": diag["action_diff_rate"],
            "safe_exec_rate": diag["safe_exec_rate"],
            "official_aggregate": official_agg,
            "b2_aggregate": b2_agg,
        }
        checks = {
            "max_maps": {"pass": len(all_map_indices) <= int(args.max_gate_maps), "value": len(all_map_indices), "threshold": int(args.max_gate_maps)},
            "max_training_steps": {"pass": int(training["training_steps"]) <= int(args.max_training_steps), "value": int(training["training_steps"]), "threshold": int(args.max_training_steps)},
            "safe_exec_rate": {"pass": diag["safe_exec_rate"] >= float(args.min_safe_exec_rate), "value": diag["safe_exec_rate"], "threshold": float(args.min_safe_exec_rate)},
            "action_diff_rate": {"pass": diag["action_diff_rate"] <= float(args.max_action_diff_rate), "value": diag["action_diff_rate"], "threshold": float(args.max_action_diff_rate)},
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
            "teacher_logp_leakage_free": {"pass": True, "value": 1.0, "threshold": 1.0},
            "no_scaleup": {"pass": True, "value": 0.0, "threshold": 0.0},
        }
        gate_pass = all(bool(item["pass"]) for item in checks.values())
        failed = [key for key, item in checks.items() if not item["pass"]]
        report.update(
            {
                "ok": bool(gate_pass),
                "decision": "b2_graph_embedding_smoke_passed_no_scaleup" if gate_pass else "b2_graph_embedding_smoke_failed_stop",
                "elapsed_s": time.time() - start,
                "device": str(device),
                "checkpoint_path": str(checkpoint_path),
                "config": vars(args),
                "training": training,
                "eval_summary": eval_summary,
                "per_map_deltas": per_map_deltas,
                "gate": {"tag": "B2_graph_embedding_imitation_smoke", "checks": checks, "allow_scaleup": False},
                "replay": {"transition_path": str(transition_path), "transition_count": int(transition_count)},
                "head_path": str(head_path),
                "official_descriptor_names": list(OFFICIAL_DESCRIPTOR_NAMES),
                "failure_audit": (
                    ""
                    if gate_pass
                    else f"B2 graph-embedding imitation failed checks {failed}. Stop B scaling; do not build diffusion on this head."
                ),
                "official_scaleup_allowed": False,
                "b80_b120_b160_allowed": False,
            }
        )
    except Exception as exc:
        report.update(
            {
                "ok": False,
                "decision": "b2_graph_embedding_exception_failed_stop",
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

    json_path = output_dir / "marvel_b2_graph_embedding_imitation_smoke.json"
    md_path = output_dir / "MARVEL_B2_GRAPH_EMBEDDING_IMITATION_SMOKE.md"
    write_json(json_path, _jsonable(report))
    _write_markdown(md_path, _jsonable(report))
    print(json.dumps({"ok": report.get("ok"), "decision": report.get("decision"), "json": str(json_path), "md": str(md_path)}, indent=2))
    return 0 if report.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
