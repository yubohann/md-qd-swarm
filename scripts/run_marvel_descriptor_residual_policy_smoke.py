"""Descriptor-conditioned residual MARVEL policy smoke.

This is A-minimal for the MARVEL A/B/C plan. It is not full SAC retraining.
It checks whether a learned desc_prime-conditioned residual head can sit on the
official MARVEL PolicyNet logits and run through the unmodified official
TestWorker. The residual head is trained by guarded supervised KL against a
blend of the official policy and a candidate heuristic policy.

Claim boundary:
* This is a learned actor-logit adaptation smoke.
* It proves official graph/action contract compatibility for desc_prime.
* It is not a final QD/SAC result and not a paper main-table claim.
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
from typing import Any

from method.marvel_descriptor_replay import (
    build_episode_record,
    build_transition_record,
    validate_transition_record,
    write_jsonl as write_replay_jsonl,
)
from method.marvel_official_contract import OFFICIAL_DESCRIPTOR_NAMES, official_proxy_descriptor_from_record
from method.marvel_official_contract import official_cell_id as official_descriptor_cell_id
from method.marvel_safe_action_set import (
    SAFE_ACTION_SET_CONTRACT,
    apply_official_gap_fallback,
    constrain_logp_to_official_safe_action_set,
)
from mdqd.io import read_jsonl, write_json
from scripts.audit_marvel_policy_injection import make_candidate_policy_class
from scripts.run_marvel_official_candidates import (
    _compact_episode_metrics,
    _select_records,
    _selection_score,
    marvel_official_candidate_params,
)
from scripts.run_marvel_official_smoke import _jsonable
from scripts.run_marvel_policy_distillation import _aggregate


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, help="Run directory containing evaluations.jsonl")
    parser.add_argument("--marvel-root", default="external/public_benchmarks/MARVEL")
    parser.add_argument("--output-dir", default="paper_notes/abc_exec_20260625_A_descriptor_residual_smoke")
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument(
        "--selection",
        choices=["quality", "coverage", "marvel_proxy", "balanced", "official_proxy_diverse"],
        default="marvel_proxy",
    )
    parser.add_argument("--collect-map-indices", nargs="+", type=int, default=[0])
    parser.add_argument("--eval-map-indices", nargs="+", type=int, default=[0])
    parser.add_argument(
        "--a8-map-manifest",
        default=None,
        help=(
            "Optional A8 rotated-map manifest. When supplied, matching map_file "
            "metadata is recorded in transition/episode replay for rotation audits."
        ),
    )
    parser.add_argument("--max-episode-step", type=int, default=32)
    parser.add_argument("--num-sim-steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=260625)
    parser.add_argument("--collect-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--train-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--eval-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--max-samples-per-candidate", type=int, default=128)
    parser.add_argument(
        "--collector-action-mode",
        choices=["official", "candidate", "target_blend"],
        default="official",
        help="Which policy distribution is actually returned to TestWorker during replay collection.",
    )
    parser.add_argument(
        "--same-seed-eval",
        action="store_true",
        help="Evaluate official/candidate/residual policies on the same map seeds used by collection rows.",
    )
    parser.add_argument(
        "--record-residual-eval-transitions",
        action="store_true",
        help="Record transition replay while executing the trained descriptor residual policy during eval.",
    )
    parser.add_argument(
        "--residual-target-gating",
        choices=["none", "candidate_no_degrade"],
        default="none",
        help="A3.5 diagnostic: gate residual supervised targets using same-seed candidate no-degrade labels.",
    )
    parser.add_argument("--gated-explored-margin", type=float, default=0.05)
    parser.add_argument("--gated-travel-ratio-margin", type=float, default=1.25)
    parser.add_argument("--gated-overlap-margin", type=float, default=0.08)
    parser.add_argument(
        "--safe-target-loss-weight",
        type=float,
        default=1.0,
        help="A3.9 diagnostic: upweight safe candidate targets inside gated residual training.",
    )
    parser.add_argument(
        "--safe-action-ce-weight",
        type=float,
        default=0.0,
        help="A3.10 diagnostic: add CE on candidate argmax only for safe gated samples.",
    )
    parser.add_argument(
        "--record-policy-embeddings",
        action="store_true",
        help="Record official PolicyNet graph/current/neighbor embedding summaries in transition replay for A1 critic smoke.",
    )
    parser.add_argument(
        "--descriptor-target-mode",
        choices=["official_proxy", "local"],
        default="official_proxy",
        help="Use official MARVEL metric proxy targets by default; local is kept only for ablation/backward comparison.",
    )
    parser.add_argument(
        "--official-param-mode",
        choices=["benchmark_default", "candidate_bridge"],
        default="benchmark_default",
        help="Freeze official benchmark parameters by default; candidate_bridge is an ablation of the old parameter bridge.",
    )
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=3.0e-3)
    parser.add_argument("--blend-alpha", type=float, default=0.18)
    parser.add_argument("--residual-alpha", type=float, default=0.75)
    parser.add_argument(
        "--safe-action-set-mode",
        choices=["none", "official_topk_margin"],
        default="none",
        help="Constrain residual eval policy to official valid top-k actions within a logp margin.",
    )
    parser.add_argument("--safe-action-top-k", type=int, default=5)
    parser.add_argument("--safe-action-logp-margin", type=float, default=6.0)
    parser.add_argument(
        "--official-gap-fallback-threshold",
        type=float,
        default=0.0,
        help=(
            "A9 risk fallback: if >0, force official top-1 when official top1-top2 "
            "valid log-probability gap is at least this value."
        ),
    )
    parser.add_argument(
        "--z-budget",
        type=float,
        default=0.50,
        help=(
            "A5 epigraph-style no-degrade/cost budget conditioning input. "
            "This enters the residual actor head directly; higher values are "
            "a MARVEL diagnostic convention for a looser residual budget."
        ),
    )
    parser.add_argument(
        "--snd-desired",
        type=float,
        default=0.0,
        help="A5/DiCo desired multi-agent residual diversity conditioning input.",
    )
    parser.add_argument("--official-kl-coef", type=float, default=0.08)
    parser.add_argument("--residual-l2-coef", type=float, default=1.0e-4)
    parser.add_argument("--hidden-dim", type=int, default=48)
    parser.add_argument("--max-degrade", type=float, default=0.03)
    parser.add_argument("--save-gifs", action="store_true")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _local_descriptor_from_record(record: dict[str, Any]) -> list[float]:
    target = record.get("target_descriptor")
    if isinstance(target, dict):
        values = target.get("values")
        if isinstance(values, list) and len(values) >= 4:
            return [float(x) for x in values[:4]]
    if isinstance(target, list) and len(target) >= 4:
        return [float(x) for x in target[:4]]
    policy_target = (record.get("values") or {}).get("policy_descriptor_target")
    if isinstance(policy_target, list) and len(policy_target) >= 4:
        return [float(x) for x in policy_target[:4]]
    descriptor = record.get("descriptor")
    if isinstance(descriptor, dict):
        values = descriptor.get("values")
        if isinstance(values, list) and len(values) >= 4:
            return [float(x) for x in values[:4]]
    return [0.5, 0.5, 0.5, 0.5]


def _descriptor_from_record(record: dict[str, Any], mode: str) -> list[float]:
    if mode == "official_proxy":
        return [float(x) for x in official_proxy_descriptor_from_record(record)]
    return _local_descriptor_from_record(record)


def _record_selection_score(record: dict[str, Any], selection: str) -> float:
    if selection == "official_proxy_diverse":
        return _selection_score(record, "marvel_proxy")
    return _selection_score(record, selection)


def _select_records_for_residual(records: list[dict[str, Any]], top_k: int, selection: str) -> list[dict[str, Any]]:
    if selection != "official_proxy_diverse":
        return _select_records(records, int(top_k), selection)

    def distance(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
        return sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)) ** 0.5

    ranked = sorted(records, key=lambda item: _record_selection_score(item, selection), reverse=True)
    best_by_cell: dict[str, dict[str, Any]] = {}
    for record in ranked:
        cid = str(record.get("candidate_id", ""))
        if not cid:
            continue
        cell_id = official_descriptor_cell_id(official_proxy_descriptor_from_record(record))
        if cell_id not in best_by_cell:
            best_by_cell[cell_id] = record

    cell_reps = list(best_by_cell.values())
    if not cell_reps:
        return []
    max_score = max(_record_selection_score(record, selection) for record in cell_reps)
    min_score = min(_record_selection_score(record, selection) for record in cell_reps)
    score_range = max(1.0e-9, max_score - min_score)
    score_floor = max_score - 0.55
    pool = [record for record in cell_reps if _record_selection_score(record, selection) >= score_floor]
    if len(pool) < min(int(top_k), len(cell_reps)):
        pool = cell_reps

    selected: list[dict[str, Any]] = [max(pool, key=lambda item: _record_selection_score(item, selection))]
    seen_ids: set[str] = {str(selected[0].get("candidate_id", ""))}
    while len(selected) < int(top_k) and len(seen_ids) < len(pool):
        selected_descriptors = [official_proxy_descriptor_from_record(item) for item in selected]

        def farthest_score(record: dict[str, Any]) -> float:
            desc = official_proxy_descriptor_from_record(record)
            min_dist = min(distance(desc, old_desc) for old_desc in selected_descriptors)
            norm_score = (_record_selection_score(record, selection) - min_score) / score_range
            return min_dist + 0.10 * norm_score

        remaining = [record for record in pool if str(record.get("candidate_id", "")) not in seen_ids]
        if not remaining:
            break
        chosen = max(remaining, key=farthest_score)
        selected.append(chosen)
        seen_ids.add(str(chosen.get("candidate_id", "")))

    for record in ranked:
        if len(selected) >= int(top_k):
            break
        cid = str(record.get("candidate_id", ""))
        if not cid or cid in seen_ids:
            continue
        selected.append(record)
        seen_ids.add(cid)
        if len(selected) >= int(top_k):
            break
    return selected


def _load_a8_map_metadata(manifest_path: Path | None, map_order: list[str]) -> dict[str, Any]:
    if manifest_path is None:
        return {
            "enabled": False,
            "manifest_path": None,
            "manifest_schema": None,
            "matched_map_count": 0,
            "missing_map_files": [],
            "metadata_by_file": {},
        }
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = payload.get("entries") if isinstance(payload.get("entries"), list) else []
    by_file: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        generated_file = str(entry.get("generated_file") or "")
        if not generated_file:
            continue
        by_file[generated_file] = {
            "a8_manifest_schema": payload.get("schema"),
            "a8_manifest_path": str(manifest_path),
            "rotation_id": entry.get("rotation_id"),
            "rotation_degrees": entry.get("rotation_degrees"),
            "source_map_index": entry.get("source_map_index"),
            "source_map_file": entry.get("source_map_file"),
            "generated_map_index": entry.get("generated_map_index"),
            "generated_file": generated_file,
            "heading_transform": entry.get("heading_transform"),
            "inverse_descriptor_transform": entry.get("inverse_descriptor_transform"),
            "coordinate_convention": payload.get("coordinate_convention"),
        }
    matched = {name: by_file[name] for name in map_order if name in by_file}
    return {
        "enabled": True,
        "manifest_path": str(manifest_path),
        "manifest_schema": payload.get("schema"),
        "matched_map_count": len(matched),
        "missing_map_files": [name for name in map_order if name not in by_file],
        "metadata_by_file": matched,
        "rotation_ids": sorted({str(item.get("rotation_id")) for item in matched.values() if item.get("rotation_id")}),
    }


def _policy_score(aggregate: dict[str, Any]) -> float:
    return (
        0.78 * float(aggregate.get("mean_explored_rate", 0.0))
        + 0.18 * float(aggregate.get("mean_success_rate", 0.0))
        - 0.04 * float(aggregate.get("mean_overlap_ratio", 0.0))
    )


def _tensor_prefix(value: Any, *, max_items: int = 64) -> list[float]:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "reshape"):
        value = value.reshape(-1)
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, list):
        value = [value]
    out: list[float] = []
    for item in value[:max_items]:
        try:
            out.append(float(item))
        except Exception:
            out.append(0.0)
    return out


def _official_policy_embedding_summary(*, torch: Any, policy: Any, observation: tuple[Any, ...] | list[Any]) -> dict[str, Any]:
    """Extract official graph-policy embeddings without changing action logits."""

    if not all(hasattr(policy, name) for name in ("encode_graph", "decode_state", "current_embedding")):
        return {"available": False, "reason": "policy_has_no_embedding_methods"}
    try:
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
            enhanced_node_feature = policy.encode_graph(node_inputs, node_padding_mask, edge_mask, frontier_distribution)
            current_node_feature, enhanced_current_node_feature = policy.decode_state(
                enhanced_node_feature, current_index, node_padding_mask
            )
            current_state_feature = policy.current_embedding(
                torch.cat((enhanced_current_node_feature, current_node_feature), dim=-1)
            )
            embedding_dim = int(enhanced_node_feature.size()[2])
            batch_size = int(enhanced_node_feature.size()[0])
            num_best_headings = int(neighbor_best_headings.size()[2])
            neighboring_feature = torch.gather(enhanced_node_feature, 1, current_edge.repeat(1, 1, embedding_dim))
            enhanced_neighbor_best_headings = policy.best_headings_embedding(neighbor_best_headings)
            all_headings_visited = policy.visited_headings_embedding(headings_visited)
            all_neighbor_headings_visited = torch.gather(
                all_headings_visited,
                1,
                current_edge.repeat(1, 1, embedding_dim),
            )
            neighboring_nodes_feature = neighboring_feature.unsqueeze(2).repeat(1, 1, num_best_headings, 1)
            neighbor_headings_visited = all_neighbor_headings_visited.unsqueeze(2).repeat(1, 1, num_best_headings, 1)
            enhanced_neighbor_features = policy.neighboring_node_embedding(
                torch.cat(
                    (
                        neighboring_nodes_feature,
                        neighbor_headings_visited,
                        enhanced_neighbor_best_headings,
                    ),
                    dim=-1,
                )
            ).reshape(batch_size, -1, embedding_dim)
            valid_neighbor_count = (edge_padding_mask <= 0).float().sum(dim=1)
            return {
                "available": True,
                "embedding_dim": embedding_dim,
                "graph_mean_prefix": _tensor_prefix(enhanced_node_feature.mean(dim=1), max_items=64),
                "graph_std_prefix": _tensor_prefix(enhanced_node_feature.std(dim=1, unbiased=False), max_items=64),
                "current_node_prefix": _tensor_prefix(current_node_feature, max_items=64),
                "enhanced_current_prefix": _tensor_prefix(enhanced_current_node_feature, max_items=64),
                "current_state_prefix": _tensor_prefix(current_state_feature, max_items=64),
                "neighbor_mean_prefix": _tensor_prefix(enhanced_neighbor_features.mean(dim=1), max_items=64),
                "neighbor_std_prefix": _tensor_prefix(enhanced_neighbor_features.std(dim=1, unbiased=False), max_items=64),
                "valid_neighbor_count": _tensor_prefix(valid_neighbor_count, max_items=8),
            }
    except Exception as exc:
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}


def marvel_official_benchmark_params(*, max_episode_step: int, num_sim_steps: int) -> dict[str, Any]:
    """Official-compatible MARVEL TestWorker params for learned executor gates."""

    return {
        "n_agent": 4,
        "fov": 120,
        "sensor_range": 10.0,
        "utility_range": 9.0,
        "max_episode_step": int(max_episode_step),
        "num_sim_steps": int(num_sim_steps),
        "greedy": True,
        "mapping_note": "official benchmark parameters frozen; desc_prime only conditions the residual policy head",
    }


def _params_for_mode(values: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if str(args.official_param_mode) == "candidate_bridge":
        return marvel_official_candidate_params(
            values,
            max_episode_step=int(args.max_episode_step),
            num_sim_steps=int(args.num_sim_steps),
        )
    return marvel_official_benchmark_params(
        max_episode_step=int(args.max_episode_step),
        num_sim_steps=int(args.num_sim_steps),
    )


@dataclass
class ResidualSample:
    official_logp: Any
    candidate_logp: Any
    target_prob: Any
    descriptor: list[float]
    z_budget: float = 0.50
    snd_desired: float = 0.0
    candidate_id: str = ""
    map_index: int = -1
    seed: int = -1
    target_gate: str = "blend"
    target_weight: float = 1.0


class DescriptorResidualRecorder:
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
        z_budget: float,
        snd_desired: float,
        max_samples: int,
        descriptor_source: str,
        record_policy_embeddings: bool,
        collector_action_mode: str,
    ):
        self.torch = torch
        self.official_policy = official_policy
        self.candidate_policy = candidate_policy
        self.descriptor = [float(x) for x in descriptor[:4]]
        self.policy_id = str(policy_id)
        self.candidate_id = str(candidate_id)
        self.n_agent = int(n_agent)
        self.blend_alpha = max(0.0, min(1.0, float(blend_alpha)))
        self.z_budget = float(z_budget)
        self.snd_desired = float(snd_desired)
        self.max_samples = int(max_samples)
        self.descriptor_source = str(descriptor_source)
        self.record_policy_embeddings = bool(record_policy_embeddings)
        self.collector_action_mode = str(collector_action_mode)
        self.samples: list[ResidualSample] = []
        self.transition_records: list[dict[str, Any]] = []
        self.validation_errors: list[str] = []
        self.map_index: int | None = None
        self.map_file: str | None = None
        self.map_metadata: dict[str, Any] = {}
        self.seed: int | None = None
        self.call_index = 0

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
        self.map_metadata = dict(map_metadata or {})
        self.seed = int(seed)
        self.call_index = 0

    def __call__(self, *observation):
        with self.torch.no_grad():
            official_logp = self.official_policy(*observation)
            candidate_logp = self.candidate_policy(*observation)
            policy_embedding = (
                _official_policy_embedding_summary(torch=self.torch, policy=self.official_policy, observation=observation)
                if self.record_policy_embeddings
                else None
            )
            official_prob = official_logp.exp()
            candidate_prob = candidate_logp.exp()
            target_prob = (1.0 - self.blend_alpha) * official_prob + self.blend_alpha * candidate_prob
            target_prob = target_prob / target_prob.sum(dim=1, keepdim=True).clamp_min(1.0e-9)
            target_logp = target_prob.clamp_min(1.0e-30).log()
            invalid = official_logp < -1.0e7
            target_logp = target_logp.masked_fill(invalid, -1.0e9)
            if self.collector_action_mode == "candidate":
                executed_logp = candidate_logp
            elif self.collector_action_mode == "target_blend":
                executed_logp = target_logp
            else:
                executed_logp = official_logp
            if len(self.samples) < self.max_samples:
                self.samples.append(
                    ResidualSample(
                        official_logp=official_logp.detach().cpu().clone(),
                        candidate_logp=candidate_logp.detach().cpu().clone(),
                        target_prob=target_prob.detach().cpu().clone(),
                        descriptor=list(self.descriptor),
                        z_budget=float(self.z_budget),
                        snd_desired=float(self.snd_desired),
                        candidate_id=self.candidate_id,
                        map_index=-1 if self.map_index is None else int(self.map_index),
                        seed=-1 if self.seed is None else int(self.seed),
                        target_gate="blend",
                        target_weight=1.0,
                    )
                )
            for batch_index in range(int(official_logp.shape[0])):
                record = build_transition_record(
                    route="A_descriptor_residual_collection",
                    policy_id=self.policy_id,
                    candidate_id=self.candidate_id,
                    map_index=self.map_index,
                    map_file=self.map_file,
                    map_metadata=self.map_metadata,
                    seed=self.seed,
                    call_index=self.call_index,
                    n_agent=self.n_agent,
                    descriptor_prime=self.descriptor,
                    descriptor_prime_source=self.descriptor_source,
                    observation=observation,
                    official_logp=official_logp,
                    candidate_logp=candidate_logp,
                    target_prob=target_prob,
                    executed_logp=executed_logp,
                    executed_action_source=self.collector_action_mode,
                    policy_embedding=policy_embedding,
                    reward_components={
                        "blend_alpha": self.blend_alpha,
                        "z_budget": self.z_budget,
                        "snd_desired": self.snd_desired,
                        "collector_policy": {"official": 0.0, "candidate": 1.0, "target_blend": 2.0}.get(
                            self.collector_action_mode,
                            0.0,
                        ),
                        "collector_action_mode_code": {"official": 0.0, "candidate": 1.0, "target_blend": 2.0}.get(
                            self.collector_action_mode,
                            0.0,
                        ),
                    },
                    batch_index=batch_index,
                )
                errors = validate_transition_record(record)
                if errors:
                    self.validation_errors.extend(errors)
                self.transition_records.append(record)
                self.call_index += 1
            return executed_logp


class DescriptorResidualHead:
    """Factory marker; actual torch module is created lazily."""


def make_residual_head(torch: Any, hidden_dim: int) -> Any:
    class _DescriptorResidualHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.Linear(9, int(hidden_dim)),
                torch.nn.ReLU(),
                torch.nn.Linear(int(hidden_dim), int(hidden_dim)),
                torch.nn.ReLU(),
                torch.nn.Linear(int(hidden_dim), 1),
            )

        def forward(self, official_logp, candidate_logp, descriptor, z_budget=None, snd_desired=None):
            batch, action_count = official_logp.shape
            desc = descriptor.to(device=official_logp.device, dtype=official_logp.dtype)
            desc = desc.reshape(batch, 1, 4).expand(batch, action_count, 4)
            z = _conditioning_tensor_for_logp(
                torch,
                0.50 if z_budget is None else z_budget,
                official_logp,
            ).reshape(batch, 1, 1).expand(batch, action_count, 1)
            snd = _conditioning_tensor_for_logp(
                torch,
                0.0 if snd_desired is None else snd_desired,
                official_logp,
            ).reshape(batch, 1, 1).expand(batch, action_count, 1)
            official_feature = official_logp.clamp(min=-30.0, max=0.0)
            candidate_feature = candidate_logp.clamp(min=-30.0, max=0.0)
            delta = (candidate_feature - official_feature).clamp(min=-30.0, max=30.0)
            features = torch.cat(
                [
                    official_feature.unsqueeze(-1),
                    candidate_feature.unsqueeze(-1),
                    delta.unsqueeze(-1),
                    desc,
                    z,
                    snd,
                ],
                dim=-1,
            )
            return self.net(features).squeeze(-1)

    return _DescriptorResidualHead()


def _descriptor_tensor_for_logp(torch: Any, descriptor: list[float], logp: Any) -> Any:
    return torch.tensor([descriptor for _ in range(logp.shape[0])], dtype=logp.dtype, device=logp.device)


def _conditioning_tensor_for_logp(torch: Any, value: Any, logp: Any) -> Any:
    if hasattr(value, "to"):
        tensor = value.to(device=logp.device, dtype=logp.dtype)
        if tensor.ndim == 0:
            tensor = tensor.reshape(1)
        if tensor.shape[0] == logp.shape[0]:
            return tensor.reshape(logp.shape[0])
        return tensor.reshape(-1)[0].repeat(logp.shape[0])
    return torch.tensor([float(value) for _ in range(logp.shape[0])], dtype=logp.dtype, device=logp.device)


def _train_residual_head(
    *,
    torch: Any,
    head: Any,
    samples: list[ResidualSample],
    train_device: Any,
    epochs: int,
    learning_rate: float,
    residual_alpha: float,
    official_kl_coef: float,
    residual_l2_coef: float,
    safe_action_ce_weight: float,
) -> dict[str, Any]:
    head.to(train_device)
    head.train()
    optimizer = torch.optim.Adam(head.parameters(), lr=float(learning_rate))
    epoch_losses: list[float] = []
    epoch_target_kls: list[float] = []
    epoch_official_kls: list[float] = []
    epoch_residual_l2s: list[float] = []
    epoch_safe_action_ces: list[float] = []
    for epoch in range(int(epochs)):
        order = list(range(len(samples)))
        random.Random(7000 + epoch).shuffle(order)
        total = 0.0
        target_total = 0.0
        official_total = 0.0
        residual_total = 0.0
        safe_action_total = 0.0
        count = 0
        for sample_index in order:
            sample = samples[sample_index]
            official_logp = sample.official_logp.to(train_device)
            candidate_logp = sample.candidate_logp.to(train_device)
            target_prob = sample.target_prob.to(train_device)
            target_weight = float(getattr(sample, "target_weight", 1.0))
            descriptor = _descriptor_tensor_for_logp(torch, sample.descriptor, official_logp)
            z_budget = _conditioning_tensor_for_logp(torch, getattr(sample, "z_budget", 0.50), official_logp)
            snd_desired = _conditioning_tensor_for_logp(torch, getattr(sample, "snd_desired", 0.0), official_logp)
            residual = head(official_logp, candidate_logp, descriptor, z_budget, snd_desired)
            logits = official_logp + float(residual_alpha) * residual
            logits = logits.masked_fill(official_logp < -1.0e7, -1.0e9)
            student_logp = torch.nn.functional.log_softmax(logits, dim=1)
            target_kl = torch.sum(target_prob * (target_prob.clamp_min(1.0e-9).log() - student_logp), dim=1).mean()
            safe_action_ce = torch.tensor(0.0, device=train_device)
            if str(getattr(sample, "target_gate", "")) == "candidate_no_degrade" and float(safe_action_ce_weight) > 0.0:
                candidate_action = candidate_logp.argmax(dim=1)
                safe_action_ce = torch.nn.functional.nll_loss(student_logp, candidate_action)
            valid = official_logp > -1.0e7
            student_prob = student_logp.exp()
            official_kl_terms = student_prob * (student_logp - official_logp.clamp(min=-30.0, max=0.0))
            official_kl = official_kl_terms.masked_fill(~valid, 0.0).sum(dim=1).mean()
            valid_residual = residual.masked_select(valid)
            residual_l2 = (valid_residual.pow(2).mean() if valid_residual.numel() else residual.pow(2).mean())
            loss = (
                target_weight * target_kl
                + float(safe_action_ce_weight) * safe_action_ce
                + float(official_kl_coef) * official_kl
                + float(residual_l2_coef) * residual_l2
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=5.0)
            optimizer.step()
            total += float(loss.detach().cpu().item())
            target_total += float(target_kl.detach().cpu().item())
            official_total += float(official_kl.detach().cpu().item())
            residual_total += float(residual_l2.detach().cpu().item())
            safe_action_total += float(safe_action_ce.detach().cpu().item())
            count += 1
        epoch_losses.append(total / max(1, count))
        epoch_target_kls.append(target_total / max(1, count))
        epoch_official_kls.append(official_total / max(1, count))
        epoch_residual_l2s.append(residual_total / max(1, count))
        epoch_safe_action_ces.append(safe_action_total / max(1, count))
    head.eval()
    return {
        "sample_count": len(samples),
        "epochs": int(epochs),
        "learning_rate": float(learning_rate),
        "residual_alpha": float(residual_alpha),
        "official_kl_coef": float(official_kl_coef),
        "residual_l2_coef": float(residual_l2_coef),
        "safe_action_ce_weight": float(safe_action_ce_weight),
        "epoch_losses": epoch_losses,
        "epoch_target_kls": epoch_target_kls,
        "epoch_official_kls": epoch_official_kls,
        "epoch_residual_l2s": epoch_residual_l2s,
        "epoch_safe_action_ces": epoch_safe_action_ces,
        "final_loss": epoch_losses[-1] if epoch_losses else None,
        "final_target_kl": epoch_target_kls[-1] if epoch_target_kls else None,
        "final_official_kl": epoch_official_kls[-1] if epoch_official_kls else None,
        "final_residual_l2": epoch_residual_l2s[-1] if epoch_residual_l2s else None,
        "final_safe_action_ce": epoch_safe_action_ces[-1] if epoch_safe_action_ces else None,
    }


def _no_degrade_label(
    candidate_metrics: dict[str, Any],
    official_metrics: dict[str, Any],
    *,
    explored_margin: float,
    travel_ratio_margin: float,
    overlap_margin: float,
) -> dict[str, Any]:
    off_travel = max(1.0, float(official_metrics.get("travel_dist", 0.0)))
    cand_travel = float(candidate_metrics.get("travel_dist", 0.0))
    explored_guard = float(candidate_metrics.get("explored_rate", 0.0)) >= float(official_metrics.get("explored_rate", 0.0)) - float(explored_margin)
    success_guard = float(candidate_metrics.get("success_rate", 0.0)) >= float(official_metrics.get("success_rate", 0.0))
    travel_guard = cand_travel <= off_travel * float(travel_ratio_margin)
    overlap_guard = float(candidate_metrics.get("mean_overlap_ratio", 0.0)) <= float(official_metrics.get("mean_overlap_ratio", 0.0)) + float(overlap_margin)
    candidate_score = _policy_score(candidate_metrics)
    official_score = _policy_score(official_metrics)
    return {
        "no_degrade": bool(explored_guard and success_guard and travel_guard and overlap_guard),
        "explored_guard": bool(explored_guard),
        "success_guard": bool(success_guard),
        "travel_guard": bool(travel_guard),
        "overlap_guard": bool(overlap_guard),
        "explored_delta": float(candidate_metrics.get("explored_rate", 0.0)) - float(official_metrics.get("explored_rate", 0.0)),
        "success_delta": float(candidate_metrics.get("success_rate", 0.0)) - float(official_metrics.get("success_rate", 0.0)),
        "travel_ratio": cand_travel / off_travel,
        "overlap_delta": float(candidate_metrics.get("mean_overlap_ratio", 0.0)) - float(official_metrics.get("mean_overlap_ratio", 0.0)),
        "candidate_score": candidate_score,
        "official_score": official_score,
        "score_delta": candidate_score - official_score,
    }


def _apply_candidate_no_degrade_gating(
    samples: list[ResidualSample],
    gate_by_key: dict[tuple[str, int], bool],
    *,
    safe_target_loss_weight: float,
) -> tuple[list[ResidualSample], dict[str, Any]]:
    gated: list[ResidualSample] = []
    safe_count = 0
    fallback_count = 0
    missing_count = 0
    for sample in samples:
        key = (str(sample.candidate_id), int(sample.map_index))
        safe = gate_by_key.get(key)
        if safe is None:
            missing_count += 1
            safe = False
        if safe:
            target_prob = sample.candidate_logp.exp().detach().cpu().clone()
            gate = "candidate_no_degrade"
            target_weight = float(safe_target_loss_weight)
            safe_count += 1
        else:
            target_prob = sample.official_logp.exp().detach().cpu().clone()
            gate = "official_fallback"
            target_weight = 1.0
            fallback_count += 1
        gated.append(
            ResidualSample(
                official_logp=sample.official_logp,
                candidate_logp=sample.candidate_logp,
                target_prob=target_prob,
                descriptor=list(sample.descriptor),
                z_budget=float(getattr(sample, "z_budget", 0.50)),
                snd_desired=float(getattr(sample, "snd_desired", 0.0)),
                candidate_id=str(sample.candidate_id),
                map_index=int(sample.map_index),
                seed=int(sample.seed),
                target_gate=gate,
                target_weight=target_weight,
            )
        )
    return gated, {
        "sample_count": len(samples),
        "safe_candidate_target_samples": safe_count,
        "official_fallback_samples": fallback_count,
        "missing_gate_samples": missing_count,
        "safe_candidate_target_fraction": safe_count / max(1, len(samples)),
        "safe_target_loss_weight": float(safe_target_loss_weight),
    }


def _run_recorder_worker_rows(
    *,
    torch: Any,
    np: Any,
    tw: Any,
    tp: Any,
    recorder: DescriptorResidualRecorder,
    policy_label: str,
    candidate_index: int,
    params: dict[str, Any],
    map_indices: list[int],
    map_order: list[str],
    map_metadata_by_file: dict[str, dict[str, Any]] | None,
    seed: int,
    device: Any,
    save_gifs: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for map_index in map_indices:
        episode_seed = int(seed) + int(map_index) * 1009 + 97 * int(candidate_index)
        random.seed(episode_seed)
        np.random.seed(episode_seed)
        torch.manual_seed(episode_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(episode_seed)

        tw.MAX_EPISODE_STEP = int(params["max_episode_step"])
        tw.NUM_SIM_STEPS = int(params["num_sim_steps"])
        tp.MAX_EPISODE_STEP = int(params["max_episode_step"])
        tp.NUM_SIM_STEPS = int(params["num_sim_steps"])
        recorder.set_episode_context(
            map_index=int(map_index),
            map_file=str(map_order[int(map_index)]),
            seed=int(episode_seed),
            map_metadata=dict((map_metadata_by_file or {}).get(str(map_order[int(map_index)]), {})),
        )
        transition_count_before = len(recorder.transition_records)
        worker = tw.TestWorker(
            meta_agent_id=int(candidate_index),
            policy_net=recorder,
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
        transition_count = len(recorder.transition_records) - transition_count_before
        rows.append(
            {
                "policy": policy_label,
                "map_index": int(map_index),
                "map_file": str(map_order[int(map_index)]),
                "map_metadata": dict((map_metadata_by_file or {}).get(str(map_order[int(map_index)]), {})),
                "seed": int(episode_seed),
                "metrics": metrics,
                "compact_metrics": _compact_episode_metrics(metrics),
                "transition_count": int(transition_count),
            }
        )
    return rows


def _run_worker_rows_fixed_seeds(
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
    map_metadata_by_file: dict[str, dict[str, Any]] | None,
    episode_seeds_by_map: dict[int, int],
    device: Any,
    save_gifs: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for map_index in map_indices:
        episode_seed = int(episode_seeds_by_map[int(map_index)])
        random.seed(episode_seed)
        np.random.seed(episode_seed)
        torch.manual_seed(episode_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(episode_seed)

        tw.MAX_EPISODE_STEP = int(params["max_episode_step"])
        tw.NUM_SIM_STEPS = int(params["num_sim_steps"])
        tp.MAX_EPISODE_STEP = int(params["max_episode_step"])
        tp.NUM_SIM_STEPS = int(params["num_sim_steps"])
        if hasattr(policy, "set_episode_context"):
            metadata = dict((map_metadata_by_file or {}).get(str(map_order[int(map_index)]), {}))
            try:
                policy.set_episode_context(
                    map_index=int(map_index),
                    map_file=str(map_order[int(map_index)]),
                    seed=int(episode_seed),
                    map_metadata=metadata,
                )
            except TypeError:
                policy.set_episode_context(
                    map_index=int(map_index),
                    map_file=str(map_order[int(map_index)]),
                    seed=int(episode_seed),
                )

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
                "map_metadata": dict((map_metadata_by_file or {}).get(str(map_order[int(map_index)]), {})),
                "seed": int(episode_seed),
                "metrics": metrics,
                "compact_metrics": _compact_episode_metrics(metrics),
            }
        )
    return rows


def _run_worker_rows_with_metadata(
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
    map_metadata_by_file: dict[str, dict[str, Any]] | None,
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
        metadata = dict((map_metadata_by_file or {}).get(str(map_order[int(map_index)]), {}))
        if hasattr(policy, "set_episode_context"):
            try:
                policy.set_episode_context(
                    map_index=int(map_index),
                    map_file=str(map_order[int(map_index)]),
                    seed=int(episode_seed),
                    map_metadata=metadata,
                )
            except TypeError:
                policy.set_episode_context(
                    map_index=int(map_index),
                    map_file=str(map_order[int(map_index)]),
                    seed=int(episode_seed),
                )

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
                "map_metadata": metadata,
                "seed": int(episode_seed),
                "metrics": metrics,
                "compact_metrics": _compact_episode_metrics(metrics),
            }
        )
    return rows


def _distribution_audit(
    *,
    torch: Any,
    head: Any,
    samples: list[ResidualSample],
    device: Any,
    residual_alpha: float,
) -> dict[str, float]:
    if not samples:
        return {}
    head.to(device)
    head.eval()
    rows: list[dict[str, float]] = []
    with torch.no_grad():
        for sample in samples:
            official_logp = sample.official_logp.to(device)
            candidate_logp = sample.candidate_logp.to(device)
            descriptor = _descriptor_tensor_for_logp(torch, sample.descriptor, official_logp)
            z_budget = _conditioning_tensor_for_logp(torch, getattr(sample, "z_budget", 0.50), official_logp)
            snd_desired = _conditioning_tensor_for_logp(torch, getattr(sample, "snd_desired", 0.0), official_logp)
            residual = head(official_logp, candidate_logp, descriptor, z_budget, snd_desired)
            logits = official_logp + float(residual_alpha) * residual
            invalid = official_logp < -1.0e7
            logits = logits.masked_fill(invalid, -1.0e9)
            residual_logp = torch.nn.functional.log_softmax(logits, dim=1)
            official_prob = official_logp.exp()
            residual_prob = residual_logp.exp()
            candidate_prob = candidate_logp.exp()
            official_entropy = -(official_prob * official_logp).sum(dim=1)
            residual_entropy = -(residual_prob * residual_logp).sum(dim=1)
            candidate_entropy = -(candidate_prob * candidate_logp).sum(dim=1)
            kl_residual_official = torch.sum(
                residual_prob * (residual_logp - official_logp).clamp(min=-30.0, max=30.0),
                dim=1,
            )
            invalid_mass = residual_prob.masked_select(invalid).sum() if bool(invalid.any()) else torch.tensor(0.0, device=device)
            valid_residual = residual.masked_select(~invalid)
            if valid_residual.numel() == 0:
                valid_residual = residual.reshape(-1)
            rows.append(
                {
                    "official_entropy": float(official_entropy.mean().detach().cpu().item()),
                    "candidate_entropy": float(candidate_entropy.mean().detach().cpu().item()),
                    "residual_entropy": float(residual_entropy.mean().detach().cpu().item()),
                    "kl_residual_official": float(kl_residual_official.mean().detach().cpu().item()),
                    "mean_abs_valid_residual": float(valid_residual.abs().mean().detach().cpu().item()),
                    "max_abs_valid_residual": float(valid_residual.abs().max().detach().cpu().item()),
                    "invalid_action_probability_mass": float(invalid_mass.detach().cpu().item()),
                }
            )
    keys = rows[0].keys()
    return {key: float(sum(row[key] for row in rows) / len(rows)) for key in keys}


def make_descriptor_residual_policy_class(torch: Any) -> type:
    class _DescriptorResidualPolicy(torch.nn.Module):
        def __init__(
            self,
            official_policy: Any,
            candidate_policy: Any,
            residual_head: Any,
            descriptor: list[float],
            residual_alpha: float,
            z_budget: float = 0.50,
            snd_desired: float = 0.0,
            safe_action_set_mode: str = "none",
            safe_action_top_k: int = 5,
            safe_action_logp_margin: float = 6.0,
            official_gap_fallback_threshold: float = 0.0,
        ):
            super().__init__()
            self.official_policy = official_policy
            self.candidate_policy = candidate_policy
            self.residual_head = residual_head
            self.descriptor = [float(x) for x in descriptor[:4]]
            self.residual_alpha = float(residual_alpha)
            self.z_budget = float(z_budget)
            self.snd_desired = float(snd_desired)
            self.safe_action_set_mode = str(safe_action_set_mode)
            self.safe_action_top_k = int(safe_action_top_k)
            self.safe_action_logp_margin = float(safe_action_logp_margin)
            self.official_gap_fallback_threshold = float(official_gap_fallback_threshold)
            for module in (self.official_policy, self.candidate_policy, self.residual_head):
                module.eval()

        def forward(self, *observation):
            with torch.no_grad():
                official_logp = self.official_policy(*observation)
                candidate_logp = self.candidate_policy(*observation)
                descriptor = _descriptor_tensor_for_logp(torch, self.descriptor, official_logp)
                z_budget = _conditioning_tensor_for_logp(torch, self.z_budget, official_logp)
                snd_desired = _conditioning_tensor_for_logp(torch, self.snd_desired, official_logp)
                residual = self.residual_head(official_logp, candidate_logp, descriptor, z_budget, snd_desired)
                logits = official_logp + self.residual_alpha * residual
                logits = logits.masked_fill(official_logp < -1.0e7, -1.0e9)
                residual_logp = torch.nn.functional.log_softmax(logits, dim=1)
                if self.safe_action_set_mode == "official_topk_margin":
                    residual_logp = constrain_logp_to_official_safe_action_set(
                        torch,
                        official_logp=official_logp,
                        selector_logp=residual_logp,
                        top_k=self.safe_action_top_k,
                        logp_margin=self.safe_action_logp_margin,
                    )
                residual_logp = apply_official_gap_fallback(
                    torch,
                    official_logp=official_logp,
                    selector_logp=residual_logp,
                    gap_threshold=self.official_gap_fallback_threshold,
                )
                return residual_logp

    return _DescriptorResidualPolicy


class DescriptorResidualEvalRecorder:
    def __init__(
        self,
        *,
        torch: Any,
        official_policy: Any,
        candidate_policy: Any,
        residual_head: Any,
        descriptor: list[float],
        residual_alpha: float,
        z_budget: float,
        snd_desired: float,
        policy_id: str,
        candidate_id: str,
        n_agent: int,
        descriptor_source: str,
        route: str = "A_eval_descriptor_residual_policy",
        safe_action_set_mode: str = "none",
        safe_action_top_k: int = 5,
        safe_action_logp_margin: float = 6.0,
        official_gap_fallback_threshold: float = 0.0,
    ):
        self.torch = torch
        self.official_policy = official_policy
        self.candidate_policy = candidate_policy
        self.residual_head = residual_head
        self.descriptor = [float(x) for x in descriptor[:4]]
        self.residual_alpha = float(residual_alpha)
        self.z_budget = float(z_budget)
        self.snd_desired = float(snd_desired)
        self.policy_id = str(policy_id)
        self.candidate_id = str(candidate_id)
        self.n_agent = int(n_agent)
        self.descriptor_source = str(descriptor_source)
        self.route = str(route)
        self.safe_action_set_mode = str(safe_action_set_mode)
        self.safe_action_top_k = int(safe_action_top_k)
        self.safe_action_logp_margin = float(safe_action_logp_margin)
        self.official_gap_fallback_threshold = float(official_gap_fallback_threshold)
        self.transition_records: list[dict[str, Any]] = []
        self.validation_errors: list[str] = []
        self.map_index: int | None = None
        self.map_file: str | None = None
        self.map_metadata: dict[str, Any] = {}
        self.seed: int | None = None
        self.call_index = 0
        for module in (self.official_policy, self.candidate_policy, self.residual_head):
            module.eval()

    def to(self, device: Any):
        for module in (self.official_policy, self.candidate_policy, self.residual_head):
            module.to(device)
        return self

    def eval(self):
        for module in (self.official_policy, self.candidate_policy, self.residual_head):
            module.eval()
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
        self.map_metadata = dict(map_metadata or {})
        self.seed = int(seed)
        self.call_index = 0

    def __call__(self, *observation):
        with self.torch.no_grad():
            official_logp = self.official_policy(*observation)
            candidate_logp = self.candidate_policy(*observation)
            descriptor = _descriptor_tensor_for_logp(self.torch, self.descriptor, official_logp)
            z_budget = _conditioning_tensor_for_logp(self.torch, self.z_budget, official_logp)
            snd_desired = _conditioning_tensor_for_logp(self.torch, self.snd_desired, official_logp)
            residual = self.residual_head(official_logp, candidate_logp, descriptor, z_budget, snd_desired)
            logits = official_logp + self.residual_alpha * residual
            logits = logits.masked_fill(official_logp < -1.0e7, -1.0e9)
            residual_logp = self.torch.nn.functional.log_softmax(logits, dim=1)
            if self.safe_action_set_mode == "official_topk_margin":
                residual_logp = constrain_logp_to_official_safe_action_set(
                    self.torch,
                    official_logp=official_logp,
                    selector_logp=residual_logp,
                    top_k=self.safe_action_top_k,
                    logp_margin=self.safe_action_logp_margin,
                )
            residual_logp = apply_official_gap_fallback(
                self.torch,
                official_logp=official_logp,
                selector_logp=residual_logp,
                gap_threshold=self.official_gap_fallback_threshold,
            )
            for batch_index in range(int(official_logp.shape[0])):
                record = build_transition_record(
                    route=self.route,
                    policy_id=self.policy_id,
                    candidate_id=self.candidate_id,
                    map_index=self.map_index,
                    map_file=self.map_file,
                    map_metadata=self.map_metadata,
                    seed=self.seed,
                    call_index=self.call_index,
                    n_agent=self.n_agent,
                    descriptor_prime=self.descriptor,
                    descriptor_prime_source=self.descriptor_source,
                    observation=observation,
                    official_logp=official_logp,
                    candidate_logp=candidate_logp,
                    residual_logp=residual_logp,
                    executed_logp=residual_logp,
                    executed_action_source="descriptor_residual_policy",
                    reward_components={
                        "collector_policy": 3.0,
                        "collector_action_mode_code": 3.0,
                        "residual_alpha": self.residual_alpha,
                        "z_budget": self.z_budget,
                        "snd_desired": self.snd_desired,
                        "safe_action_set_enabled": 1.0 if self.safe_action_set_mode == "official_topk_margin" else 0.0,
                        "safe_action_top_k": float(self.safe_action_top_k),
                        "safe_action_logp_margin": float(self.safe_action_logp_margin),
                        "official_gap_fallback_threshold": float(self.official_gap_fallback_threshold),
                    },
                    batch_index=batch_index,
                )
                errors = validate_transition_record(record)
                if errors:
                    self.validation_errors.extend(errors)
                self.transition_records.append(record)
                self.call_index += 1
            return residual_logp


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# MARVEL Descriptor-Conditioned Residual Policy Smoke",
        "",
        f"OK: `{report.get('ok')}`",
        f"Source run: `{report.get('source_run')}`",
        f"Descriptor target mode: `{(report.get('descriptor_target_contract') or {}).get('mode')}`",
        f"Official parameter mode: `{(report.get('official_parameter_contract') or {}).get('mode')}`",
        f"Descriptor target names: `{(report.get('descriptor_target_contract') or {}).get('names')}`",
        f"True z-conditioned actor evidence: `{(report.get('epigraph_z_conditioning_contract') or {}).get('true_z_conditioned_actor_evidence')}`",
        f"z_budget: `{(report.get('epigraph_z_conditioning_contract') or {}).get('z_budget')}`",
        f"snd_desired: `{(report.get('epigraph_z_conditioning_contract') or {}).get('snd_desired')}`",
        f"Safe-action-set mode: `{(report.get('safe_action_set_contract') or {}).get('mode')}`",
        f"Safe-action top-k: `{(report.get('safe_action_set_contract') or {}).get('top_k')}`",
        f"Safe-action logp margin: `{(report.get('safe_action_set_contract') or {}).get('logp_margin')}`",
        f"Official gap fallback threshold: `{(report.get('safe_action_set_contract') or {}).get('official_gap_fallback_threshold')}`",
        f"Selected candidates: `{len(report.get('candidate_reports') or [])}`",
        f"Training samples: `{(report.get('training') or {}).get('sample_count')}`",
        f"Final KL: `{(report.get('training') or {}).get('final_loss')}`",
        f"Final target KL: `{(report.get('training') or {}).get('final_target_kl')}`",
        f"Final official KL: `{(report.get('training') or {}).get('final_official_kl')}`",
        f"Final residual L2: `{(report.get('training') or {}).get('final_residual_l2')}`",
        f"Final safe action CE: `{(report.get('training') or {}).get('final_safe_action_ce')}`",
        f"Target gate mode: `{(report.get('target_gate_contract') or {}).get('mode')}`",
        f"Target gate applied: `{(report.get('target_gate_contract') or {}).get('applied')}`",
        f"Target gate positive rate: `{(report.get('target_gate_contract') or {}).get('candidate_gate_positive_rate')}`",
        f"Safe candidate target sample fraction: `{((report.get('target_gate_contract') or {}).get('sample_gate') or {}).get('safe_candidate_target_fraction')}`",
        "",
        "## Replay Schema",
        "",
        f"Schema OK: `{(report.get('replay') or {}).get('schema_ok')}`",
        f"Transition records: `{(report.get('replay') or {}).get('transition_count')}`",
        f"Episode records: `{(report.get('replay') or {}).get('episode_count')}`",
        f"Transition replay: `{(report.get('replay') or {}).get('transition_replay_path')}`",
        f"Episode replay: `{(report.get('replay') or {}).get('episode_replay_path')}`",
        "",
        "## Action Distribution Audit",
        "",
    ]
    for key, value in sorted((report.get("distribution_audit") or {}).items()):
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(
        [
            "",
        "## Guard",
        "",
        f"Official score: `{(report.get('guard') or {}).get('official_score')}`",
        f"Mean residual score: `{(report.get('guard') or {}).get('mean_residual_score')}`",
        f"Best residual score: `{(report.get('guard') or {}).get('best_residual_score')}`",
        f"Mean residual delta vs official: `{(report.get('guard') or {}).get('mean_residual_delta_vs_official')}`",
        f"Best residual delta vs official: `{(report.get('guard') or {}).get('best_residual_delta_vs_official')}`",
        f"Per-candidate residual win rate: `{(report.get('guard') or {}).get('per_candidate_residual_win_rate')}`",
        f"Pass no-degrade guard: `{(report.get('guard') or {}).get('pass_no_degrade')}`",
        "",
        "| Candidate | Policy | Explored | Success | Overlap | Score | Delta vs official |",
        "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    official_score = float((report.get("guard") or {}).get("official_score", 0.0))
    for item in report.get("candidate_reports", []):
        cid = item.get("candidate_id")
        for policy_label, aggregate in sorted((item.get("policy_aggregates") or {}).items()):
            score = _policy_score(aggregate)
            lines.append(
                "| "
                f"`{cid}` | `{policy_label}` | "
                f"{float(aggregate.get('mean_explored_rate', 0.0)):.6f} | "
                f"{float(aggregate.get('mean_success_rate', 0.0)):.6f} | "
                f"{float(aggregate.get('mean_overlap_ratio', 0.0)):.6f} | "
                f"{score:.6f} | "
                f"{score - official_score:.6f} |"
            )
    lines.extend(
        [
            "",
        "## Claim Boundary",
            "",
            "- This is A-minimal official-interface adaptation evidence, not full SAC retraining.",
            "- `desc_prime` enters the learned residual actor head and official MARVEL action logits path.",
            "- `official_proxy` targets are local-metric proxies only; official archive cells must use realized official rollout descriptors.",
            "- `benchmark_default` freezes official TestWorker parameters so the learned residual actor, not a parameter bridge, carries the method signal.",
            "- The critic/QNet and QD-aware replay are not implemented in this smoke.",
            "- If this no-degrade guard fails, do not scale to b80/b120; audit why residual logits degrade official exploration.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    source_run = Path(args.source_run)
    if not source_run.is_absolute():
        source_run = root / source_run
    marvel_root = Path(args.marvel_root)
    if not marvel_root.is_absolute():
        marvel_root = root / marvel_root
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "schema": "md_qd_swarm_marvel_descriptor_residual_policy_smoke_v1",
        "ok": False,
        "source_run": str(source_run),
        "marvel_root": str(marvel_root),
        "config": vars(args),
    }

    old_cwd = Path.cwd()
    try:
        records = read_jsonl(source_run / "evaluations.jsonl")
        selected = _select_records_for_residual(records, int(args.top_k), str(args.selection))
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

        if args.collect_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA collect-device requested but CUDA is unavailable")
        if args.train_device == "cuda" and not torch.cuda.is_available():
            args.train_device = "cpu"
        if args.eval_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA eval-device requested but CUDA is unavailable")

        collect_device = torch.device(args.collect_device)
        train_device = torch.device(args.train_device)
        eval_device = torch.device(args.eval_device)
        checkpoint_path = marvel_root / tp.load_path / "checkpoint.pth"
        checkpoint = torch.load(checkpoint_path, map_location=collect_device)
        map_order = list(os.listdir("maps_test"))
        a8_manifest_path = None
        if args.a8_map_manifest:
            a8_manifest_path = Path(args.a8_map_manifest)
            if not a8_manifest_path.is_absolute():
                a8_manifest_path = root / a8_manifest_path
        a8_rotation_contract = _load_a8_map_metadata(a8_manifest_path, map_order)
        map_metadata_by_file = {
            str(name): dict(value)
            for name, value in (a8_rotation_contract.get("metadata_by_file") or {}).items()
            if isinstance(value, dict)
        }
        all_map_indices = sorted(set([int(x) for x in args.collect_map_indices] + [int(x) for x in args.eval_map_indices]))
        for map_index in all_map_indices:
            if map_index < 0 or map_index >= len(map_order):
                raise ValueError(f"map index {map_index} outside maps_test size {len(map_order)}")

        candidate_policy_cls = make_candidate_policy_class(torch)
        residual_head = make_residual_head(torch, int(args.hidden_dim))
        all_samples: list[ResidualSample] = []
        all_transition_records: list[dict[str, Any]] = []
        all_episode_records: list[dict[str, Any]] = []
        replay_validation_errors: list[str] = []
        candidate_payloads: list[dict[str, Any]] = []
        start = time.time()

        tw.SAVE_GIFS = bool(args.save_gifs)
        tp.SAVE_GIFS = bool(args.save_gifs)

        for candidate_index, record in enumerate(selected):
            cid = str(record["candidate_id"])
            values = dict(record.get("values") or {})
            descriptor = _descriptor_from_record(record, str(args.descriptor_target_mode))
            params = _params_for_mode(values, args)
            official_collect = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(collect_device)
            official_collect.load_state_dict(checkpoint["policy_model"])
            official_collect.eval()
            candidate_collect = candidate_policy_cls(values, cid).to(collect_device)
            candidate_collect.eval()
            recorder = DescriptorResidualRecorder(
                torch=torch,
                official_policy=official_collect,
                candidate_policy=candidate_collect,
                descriptor=descriptor,
                policy_id=f"A_collect_{cid}",
                candidate_id=cid,
                n_agent=int(params["n_agent"]),
                blend_alpha=float(args.blend_alpha),
                z_budget=float(args.z_budget),
                snd_desired=float(args.snd_desired),
                max_samples=int(args.max_samples_per_candidate),
                descriptor_source=str(args.descriptor_target_mode),
                record_policy_embeddings=bool(args.record_policy_embeddings),
                collector_action_mode=str(args.collector_action_mode),
            )
            collection_rows = _run_recorder_worker_rows(
                torch=torch,
                np=np,
                tw=tw,
                tp=tp,
                recorder=recorder,
                policy_label="collector_official_actions",
                candidate_index=candidate_index,
                params=params,
                map_indices=[int(x) for x in args.collect_map_indices],
                map_order=map_order,
                map_metadata_by_file=map_metadata_by_file,
                seed=int(args.seed) + 1000 * candidate_index,
                device=collect_device,
                save_gifs=bool(args.save_gifs),
            )
            all_samples.extend(recorder.samples)
            all_transition_records.extend(recorder.transition_records)
            replay_validation_errors.extend(recorder.validation_errors)
            for row in collection_rows:
                all_episode_records.append(
                    build_episode_record(
                        route="A_descriptor_residual_collection",
                        policy_id=f"A_collect_{cid}",
                        candidate_id=cid,
                        map_index=int(row["map_index"]),
                        map_file=str(row["map_file"]),
                        map_metadata=dict(row.get("map_metadata") or {}),
                        seed=int(row["seed"]),
                        descriptor_prime=descriptor,
                        descriptor_prime_source=str(args.descriptor_target_mode),
                        metrics=row["compact_metrics"],
                        transition_count=int(row["transition_count"]),
                        source_quality=float(record.get("quality", 0.0)),
                    )
                )
            candidate_payloads.append(
                {
                    "record": record,
                    "candidate_id": cid,
                    "values": values,
                    "descriptor": descriptor,
                    "descriptor_target_mode": str(args.descriptor_target_mode),
                    "official_params": params,
                    "collector_action_mode": str(args.collector_action_mode),
                    "same_seed_eval": bool(args.same_seed_eval),
                    "collected_samples": len(recorder.samples),
                    "collection_rows": collection_rows,
                    "transition_records": len(recorder.transition_records),
                    "replay_validation_errors": list(recorder.validation_errors),
                }
            )
        if replay_validation_errors:
            unique_errors = sorted(set(replay_validation_errors))
            raise RuntimeError(f"Replay schema validation failed: {unique_errors[:12]}")

        target_gate_report: dict[str, Any] = {
            "mode": str(args.residual_target_gating),
            "applied": False,
            "candidate_gate_rows": [],
        }
        if str(args.residual_target_gating) == "candidate_no_degrade":
            gate_by_key: dict[tuple[str, int], bool] = {}
            candidate_gate_rows: list[dict[str, Any]] = []
            for candidate_index, payload in enumerate(candidate_payloads):
                cid = payload["candidate_id"]
                values = payload["values"]
                params = payload["official_params"]
                collection_seeds_by_map = {int(row["map_index"]): int(row["seed"]) for row in payload["collection_rows"]}

                official_gate = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(collect_device)
                official_gate.load_state_dict(checkpoint["policy_model"])
                official_gate.eval()
                candidate_gate = candidate_policy_cls(values, cid).to(collect_device)
                candidate_gate.eval()
                official_rows = _run_worker_rows_fixed_seeds(
                    torch=torch,
                    np=np,
                    tw=tw,
                    tp=tp,
                    policy=official_gate,
                    policy_label="gating_official_checkpoint",
                    params=params,
                    map_indices=[int(x) for x in args.collect_map_indices],
                    map_order=map_order,
                    map_metadata_by_file=map_metadata_by_file,
                    episode_seeds_by_map=collection_seeds_by_map,
                    device=collect_device,
                    save_gifs=bool(args.save_gifs),
                )
                candidate_rows = _run_worker_rows_fixed_seeds(
                    torch=torch,
                    np=np,
                    tw=tw,
                    tp=tp,
                    policy=candidate_gate,
                    policy_label="gating_candidate_heuristic",
                    params=params,
                    map_indices=[int(x) for x in args.collect_map_indices],
                    map_order=map_order,
                    map_metadata_by_file=map_metadata_by_file,
                    episode_seeds_by_map=collection_seeds_by_map,
                    device=collect_device,
                    save_gifs=bool(args.save_gifs),
                )
                official_by_map = {int(row["map_index"]): row for row in official_rows}
                for row in official_rows:
                    all_episode_records.append(
                        build_episode_record(
                            route="A_gating_official_checkpoint",
                            policy_id=f"gating_official_checkpoint_{cid}",
                            candidate_id=cid,
                            map_index=int(row["map_index"]),
                            map_file=str(row["map_file"]),
                            map_metadata=dict(row.get("map_metadata") or {}),
                            seed=int(row["seed"]),
                            descriptor_prime=payload["descriptor"],
                            descriptor_prime_source=str(args.descriptor_target_mode),
                            metrics=row["compact_metrics"],
                            transition_count=0,
                            source_quality=float(payload["record"].get("quality", 0.0)),
                        )
                    )
                for row in candidate_rows:
                    official_row = official_by_map[int(row["map_index"])]
                    label = _no_degrade_label(
                        row["compact_metrics"],
                        official_row["compact_metrics"],
                        explored_margin=float(args.gated_explored_margin),
                        travel_ratio_margin=float(args.gated_travel_ratio_margin),
                        overlap_margin=float(args.gated_overlap_margin),
                    )
                    gate_by_key[(str(cid), int(row["map_index"]))] = bool(label["no_degrade"])
                    candidate_gate_rows.append(
                        {
                            "candidate_id": cid,
                            "map_index": int(row["map_index"]),
                            "seed": int(row["seed"]),
                            "label": label,
                            "candidate_metrics": row["compact_metrics"],
                            "official_metrics": official_row["compact_metrics"],
                        }
                    )
                    all_episode_records.append(
                        build_episode_record(
                            route="A_gating_candidate_heuristic",
                            policy_id=f"gating_candidate_heuristic_{cid}",
                            candidate_id=cid,
                            map_index=int(row["map_index"]),
                            map_file=str(row["map_file"]),
                            map_metadata=dict(row.get("map_metadata") or {}),
                            seed=int(row["seed"]),
                            descriptor_prime=payload["descriptor"],
                            descriptor_prime_source=str(args.descriptor_target_mode),
                            metrics=row["compact_metrics"],
                            transition_count=0,
                            source_quality=float(payload["record"].get("quality", 0.0)),
                        )
                    )
            all_samples, gate_sample_report = _apply_candidate_no_degrade_gating(
                all_samples,
                gate_by_key,
                safe_target_loss_weight=float(args.safe_target_loss_weight),
            )
            positives = sum(1 for row in candidate_gate_rows if row["label"]["no_degrade"])
            target_gate_report = {
                "mode": str(args.residual_target_gating),
                "applied": True,
                "candidate_gate_rows": candidate_gate_rows,
                "candidate_gate_episode_count": len(candidate_gate_rows),
                "candidate_gate_positive_count": positives,
                "candidate_gate_positive_rate": positives / max(1, len(candidate_gate_rows)),
                "sample_gate": gate_sample_report,
                "margins": {
                    "explored_margin": float(args.gated_explored_margin),
                    "travel_ratio_margin": float(args.gated_travel_ratio_margin),
                    "overlap_margin": float(args.gated_overlap_margin),
                },
            }

        training = _train_residual_head(
            torch=torch,
            head=residual_head,
            samples=all_samples,
            train_device=train_device,
            epochs=int(args.epochs),
            learning_rate=float(args.learning_rate),
            residual_alpha=float(args.residual_alpha),
            official_kl_coef=float(args.official_kl_coef),
            residual_l2_coef=float(args.residual_l2_coef),
            safe_action_ce_weight=float(args.safe_action_ce_weight),
        )
        distribution_audit = _distribution_audit(
            torch=torch,
            head=residual_head,
            samples=all_samples,
            device=train_device,
            residual_alpha=float(args.residual_alpha),
        )

        residual_policy_cls = make_descriptor_residual_policy_class(torch)
        candidate_reports: list[dict[str, Any]] = []
        official_scores: list[float] = []
        residual_scores: list[float] = []
        candidate_win_flags: list[bool] = []
        for candidate_index, payload in enumerate(candidate_payloads):
            cid = payload["candidate_id"]
            values = payload["values"]
            descriptor = payload["descriptor"]
            params = payload["official_params"]

            official_eval = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(eval_device)
            official_eval.load_state_dict(checkpoint["policy_model"])
            official_eval.eval()
            candidate_eval = candidate_policy_cls(values, cid).to(eval_device)
            candidate_eval.eval()

            residual_eval_official = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(eval_device)
            residual_eval_official.load_state_dict(checkpoint["policy_model"])
            residual_eval_official.eval()
            residual_eval_candidate = candidate_policy_cls(values, cid).to(eval_device)
            residual_eval_candidate.eval()
            residual_eval = residual_policy_cls(
                residual_eval_official,
                residual_eval_candidate,
                residual_head.to(eval_device),
                descriptor,
                float(args.residual_alpha),
                float(args.z_budget),
                float(args.snd_desired),
                str(args.safe_action_set_mode),
                int(args.safe_action_top_k),
                float(args.safe_action_logp_margin),
                float(args.official_gap_fallback_threshold),
            ).to(eval_device)
            residual_eval.eval()
            residual_eval_recorder = None
            if bool(args.record_residual_eval_transitions):
                residual_eval_recorder = DescriptorResidualEvalRecorder(
                    torch=torch,
                    official_policy=residual_eval_official,
                    candidate_policy=residual_eval_candidate,
                    residual_head=residual_head.to(eval_device),
                    descriptor=descriptor,
                    residual_alpha=float(args.residual_alpha),
                    z_budget=float(args.z_budget),
                    snd_desired=float(args.snd_desired),
                    policy_id=f"descriptor_residual_policy_{cid}",
                    candidate_id=cid,
                    n_agent=int(params["n_agent"]),
                    descriptor_source=str(args.descriptor_target_mode),
                    safe_action_set_mode=str(args.safe_action_set_mode),
                    safe_action_top_k=int(args.safe_action_top_k),
                    safe_action_logp_margin=float(args.safe_action_logp_margin),
                    official_gap_fallback_threshold=float(args.official_gap_fallback_threshold),
                ).to(eval_device)
                residual_eval_recorder.eval()
                residual_eval = residual_eval_recorder

            if bool(args.same_seed_eval):
                collection_seeds_by_map = {int(row["map_index"]): int(row["seed"]) for row in payload["collection_rows"]}
                missing_eval_maps = [int(x) for x in args.eval_map_indices if int(x) not in collection_seeds_by_map]
                if missing_eval_maps:
                    raise RuntimeError(
                        "--same-seed-eval requires eval maps to be included in collect maps; "
                        f"missing {missing_eval_maps}"
                    )
                policy_rows = {
                    "official_checkpoint": _run_worker_rows_fixed_seeds(
                        torch=torch,
                        np=np,
                        tw=tw,
                        tp=tp,
                        policy=official_eval,
                        policy_label="official_checkpoint",
                        params=params,
                        map_indices=[int(x) for x in args.eval_map_indices],
                        map_order=map_order,
                        map_metadata_by_file=map_metadata_by_file,
                        episode_seeds_by_map=collection_seeds_by_map,
                        device=eval_device,
                        save_gifs=bool(args.save_gifs),
                    ),
                    "candidate_heuristic": _run_worker_rows_fixed_seeds(
                        torch=torch,
                        np=np,
                        tw=tw,
                        tp=tp,
                        policy=candidate_eval,
                        policy_label="candidate_heuristic",
                        params=params,
                        map_indices=[int(x) for x in args.eval_map_indices],
                        map_order=map_order,
                        map_metadata_by_file=map_metadata_by_file,
                        episode_seeds_by_map=collection_seeds_by_map,
                        device=eval_device,
                        save_gifs=bool(args.save_gifs),
                    ),
                    "descriptor_residual_policy": _run_worker_rows_fixed_seeds(
                        torch=torch,
                        np=np,
                        tw=tw,
                        tp=tp,
                        policy=residual_eval,
                        policy_label="descriptor_residual_policy",
                        params=params,
                        map_indices=[int(x) for x in args.eval_map_indices],
                        map_order=map_order,
                        map_metadata_by_file=map_metadata_by_file,
                        episode_seeds_by_map=collection_seeds_by_map,
                        device=eval_device,
                        save_gifs=bool(args.save_gifs),
                    ),
                }
            else:
                policy_rows = {
                    "official_checkpoint": _run_worker_rows_with_metadata(
                        torch=torch,
                        np=np,
                        tw=tw,
                        tp=tp,
                        policy=official_eval,
                        policy_label="official_checkpoint",
                        params=params,
                        map_indices=[int(x) for x in args.eval_map_indices],
                        map_order=map_order,
                        map_metadata_by_file=map_metadata_by_file,
                        seed=int(args.seed) + 2000 + 1000 * candidate_index,
                        device=eval_device,
                        save_gifs=bool(args.save_gifs),
                    ),
                    "candidate_heuristic": _run_worker_rows_with_metadata(
                        torch=torch,
                        np=np,
                        tw=tw,
                        tp=tp,
                        policy=candidate_eval,
                        policy_label="candidate_heuristic",
                        params=params,
                        map_indices=[int(x) for x in args.eval_map_indices],
                        map_order=map_order,
                        map_metadata_by_file=map_metadata_by_file,
                        seed=int(args.seed) + 2000 + 1000 * candidate_index,
                        device=eval_device,
                        save_gifs=bool(args.save_gifs),
                    ),
                    "descriptor_residual_policy": _run_worker_rows_with_metadata(
                        torch=torch,
                        np=np,
                        tw=tw,
                        tp=tp,
                        policy=residual_eval,
                        policy_label="descriptor_residual_policy",
                        params=params,
                        map_indices=[int(x) for x in args.eval_map_indices],
                        map_order=map_order,
                        map_metadata_by_file=map_metadata_by_file,
                        seed=int(args.seed) + 2000 + 1000 * candidate_index,
                        device=eval_device,
                        save_gifs=bool(args.save_gifs),
                    ),
                }
            if residual_eval_recorder is not None:
                all_transition_records.extend(residual_eval_recorder.transition_records)
                replay_validation_errors.extend(residual_eval_recorder.validation_errors)
                if residual_eval_recorder.validation_errors:
                    unique_errors = sorted(set(residual_eval_recorder.validation_errors))
                    raise RuntimeError(f"Residual eval replay schema validation failed: {unique_errors[:12]}")
            aggregates = {label: _aggregate(rows) for label, rows in policy_rows.items()}
            for policy_label, rows in policy_rows.items():
                for row in rows:
                    all_episode_records.append(
                        build_episode_record(
                            route=f"A_eval_{policy_label}",
                            policy_id=f"{policy_label}_{cid}",
                            candidate_id=cid,
                            map_index=int(row["map_index"]),
                            map_file=str(row["map_file"]),
                            map_metadata=dict(row.get("map_metadata") or {}),
                            seed=int(row["seed"]),
                            descriptor_prime=descriptor,
                            descriptor_prime_source=str(args.descriptor_target_mode),
                            metrics=row["compact_metrics"],
                            transition_count=0,
                            source_quality=float(payload["record"].get("quality", 0.0)),
                        )
                    )
            official_candidate_score = _policy_score(aggregates["official_checkpoint"])
            residual_candidate_score = _policy_score(aggregates["descriptor_residual_policy"])
            official_scores.append(official_candidate_score)
            residual_scores.append(residual_candidate_score)
            candidate_win_flags.append(bool(residual_candidate_score >= official_candidate_score))
            candidate_reports.append(
                {
                    "candidate_id": cid,
                    "source_quality": float(payload["record"].get("quality", 0.0)),
                    "selection_score": _record_selection_score(payload["record"], str(args.selection)),
                    "descriptor_prime": descriptor,
                    "descriptor_prime_cell": official_descriptor_cell_id(tuple(float(x) for x in descriptor[:4])),
                    "official_params": params,
                    "collected_samples": int(payload["collected_samples"]),
                    "policy_aggregates": aggregates,
                    "policy_rows": policy_rows,
                }
            )

        official_score = float(sum(official_scores) / max(1, len(official_scores)))
        mean_residual_score = float(sum(residual_scores) / max(1, len(residual_scores)))
        best_residual_score = float(max(residual_scores)) if residual_scores else 0.0
        per_candidate_win_rate = float(sum(1 for flag in candidate_win_flags if flag) / max(1, len(candidate_win_flags)))
        pass_no_degrade = bool(mean_residual_score >= official_score - float(args.max_degrade))
        head_path = output_dir / "descriptor_residual_head.pth"
        transition_replay_path = output_dir / "marvel_abc_replay_transitions.jsonl"
        episode_replay_path = output_dir / "marvel_abc_replay_episodes.jsonl"
        transition_replay_count = write_replay_jsonl(transition_replay_path, all_transition_records)
        episode_replay_count = write_replay_jsonl(episode_replay_path, all_episode_records)
        torch.save(
            {
                "residual_head": {k: v.detach().cpu() for k, v in residual_head.state_dict().items()},
                "training": training,
                "target_gate_contract": target_gate_report,
                "config": vars(args),
                "candidate_descriptors": [item["descriptor_prime"] for item in candidate_reports],
                "descriptor_target_contract": {
                    "mode": str(args.descriptor_target_mode),
                    "names": list(OFFICIAL_DESCRIPTOR_NAMES),
                    "official_proxy_boundary": "Targets are built from local metrics; official archive update uses realized official metrics.",
                },
                "epigraph_z_conditioning_contract": {
                    "true_z_conditioned_actor_evidence": True,
                    "z_budget": float(args.z_budget),
                    "snd_desired": float(args.snd_desired),
                    "where_z_enters": "residual_head_forward_features",
                    "boundary": "z_budget conditions the residual actor head directly; this is still a smoke, not full SAC/QNet training.",
                },
                "safe_action_set_contract": {
                    "mode": str(args.safe_action_set_mode),
                    "top_k": int(args.safe_action_top_k),
                    "logp_margin": float(args.safe_action_logp_margin),
                    "official_gap_fallback_threshold": float(args.official_gap_fallback_threshold),
                    "contract": SAFE_ACTION_SET_CONTRACT,
                    "enabled": bool(str(args.safe_action_set_mode) == "official_topk_margin"),
                    "boundary": "Constrains residual eval actions only; optional official-gap fallback is a diagnostic confidence gate, not an official safety proof or P0 pass.",
                },
                "official_parameter_contract": {
                    "mode": str(args.official_param_mode),
                    "benchmark_default": marvel_official_benchmark_params(
                        max_episode_step=int(args.max_episode_step),
                        num_sim_steps=int(args.num_sim_steps),
                    ),
                    "candidate_bridge_boundary": "candidate_bridge is kept only as an ablation of the old parameter bridge.",
                },
                "replay_label_contract": {
                    "collector_action_mode": str(args.collector_action_mode),
                    "same_seed_eval": bool(args.same_seed_eval),
                    "record_residual_eval_transitions": bool(args.record_residual_eval_transitions),
                    "boundary": "No-degrade labels are valid only when executed policy and official baseline use the same map/seed contract.",
                },
                "a8_rotation_contract": a8_rotation_contract,
                "claim_boundary": "A-minimal residual actor smoke, not full SAC retraining.",
            },
            head_path,
        )

        report.update(
            {
                "ok": True,
                "elapsed_s": time.time() - start,
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_episode": int(checkpoint.get("episode", -1)),
                "descriptor_target_contract": {
                    "mode": str(args.descriptor_target_mode),
                    "names": list(OFFICIAL_DESCRIPTOR_NAMES),
                    "official_proxy_boundary": "Targets are built from local metrics; official archive update uses realized official metrics.",
                },
                "epigraph_z_conditioning_contract": {
                    "true_z_conditioned_actor_evidence": True,
                    "z_budget": float(args.z_budget),
                    "snd_desired": float(args.snd_desired),
                    "where_z_enters": "residual_head_forward_features",
                    "boundary": "z_budget conditions the residual actor head directly; this is still a smoke, not full SAC/QNet training.",
                },
                "safe_action_set_contract": {
                    "mode": str(args.safe_action_set_mode),
                    "top_k": int(args.safe_action_top_k),
                    "logp_margin": float(args.safe_action_logp_margin),
                    "official_gap_fallback_threshold": float(args.official_gap_fallback_threshold),
                    "contract": SAFE_ACTION_SET_CONTRACT,
                    "enabled": bool(str(args.safe_action_set_mode) == "official_topk_margin"),
                    "boundary": "Constrains residual eval actions only; optional official-gap fallback is a diagnostic confidence gate, not an official safety proof or P0 pass.",
                },
                "official_parameter_contract": {
                    "mode": str(args.official_param_mode),
                    "benchmark_default": marvel_official_benchmark_params(
                        max_episode_step=int(args.max_episode_step),
                        num_sim_steps=int(args.num_sim_steps),
                    ),
                    "candidate_bridge_boundary": "candidate_bridge is kept only as an ablation of the old parameter bridge.",
                },
                "replay_label_contract": {
                    "collector_action_mode": str(args.collector_action_mode),
                    "same_seed_eval": bool(args.same_seed_eval),
                    "record_residual_eval_transitions": bool(args.record_residual_eval_transitions),
                    "boundary": "No-degrade labels are valid only when executed policy and official baseline use the same map/seed contract.",
                },
                "a8_rotation_contract": a8_rotation_contract,
                "effective_devices": {
                    "collect_device": str(collect_device),
                    "train_device": str(train_device),
                    "eval_device": str(eval_device),
                    "cuda_available": bool(torch.cuda.is_available()),
                    "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                },
                "training": training,
                "target_gate_contract": target_gate_report,
                "distribution_audit": distribution_audit,
                "residual_head_path": str(head_path),
                "replay": {
                    "transition_replay_path": str(transition_replay_path),
                    "episode_replay_path": str(episode_replay_path),
                    "transition_count": int(transition_replay_count),
                    "episode_count": int(episode_replay_count),
                    "schema_validation_errors": [],
                    "schema_ok": True,
                },
                "candidate_reports": candidate_reports,
                "guard": {
                    "official_score": official_score,
                    "mean_residual_score": mean_residual_score,
                    "best_residual_score": best_residual_score,
                    "mean_residual_delta_vs_official": mean_residual_score - official_score,
                    "best_residual_delta_vs_official": best_residual_score - official_score,
                    "per_candidate_residual_win_rate": per_candidate_win_rate,
                    "max_degrade": float(args.max_degrade),
                    "pass_no_degrade": pass_no_degrade,
                },
                "claim_boundary": [
                    "Descriptor enters a learned residual actor head and official MARVEL action logits path.",
                    "A5 z_budget and snd_desired enter the residual actor head as conditioning features.",
                    "This script does not train QNet/critic and does not implement SAC replay updates.",
                    "Use as official-interface adaptation smoke before A full SAC.",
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

    jsonable = _jsonable(report)
    json_path = output_dir / "marvel_descriptor_residual_policy_smoke.json"
    md_path = output_dir / "marvel_descriptor_residual_policy_smoke.md"
    write_json(json_path, jsonable)
    _write_markdown(md_path, jsonable)
    print(json.dumps({"json": str(json_path), "md": str(md_path), "ok": report.get("ok")}, indent=2))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
