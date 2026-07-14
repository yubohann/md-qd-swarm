"""A12 support-native safe-set ranker distilled from A11c traces.

This is a smoke/gate diagnostic, not a paper-scale result. It tests whether the
A11c semantic-nearest repair can be converted into a small learned ranker that
scores official safe-set actions directly:

    official obs + desc_prime + official top-k/margin safe-set -> safe action

The ranker is trained from A11c transition logs and evaluated through MARVEL's
official TestWorker. It must not be used for b80/b120/b160 or official success
claims without later gates.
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
from method.marvel_descriptor_replay import (
    build_episode_record,
    build_transition_record,
    validate_transition_record,
    write_jsonl as write_replay_jsonl,
)
from method.marvel_official_contract import OFFICIAL_DESCRIPTOR_NAMES
from method.marvel_official_contract import official_cell_id as official_descriptor_cell_id
from method.marvel_safe_action_set import SAFE_ACTION_SET_CONTRACT, official_topk_safe_action_mask
from scripts.audit_marvel_constrained_safe_action_set import _official_safe_set, _policy_choice_stats
from scripts.run_marvel_a11_direct_projection_p0_runner import (
    _clamp,
    _float,
    _mean,
    _records_by_id,
    make_descriptor_direct_proposal_policy_class,
)
from scripts.run_marvel_descriptor_residual_policy_smoke import (
    _aggregate,
    _descriptor_from_record,
    _load_a8_map_metadata,
    _policy_score,
    _record_selection_score,
    _run_worker_rows_fixed_seeds,
    _select_records_for_residual,
    marvel_official_benchmark_params,
)
from scripts.run_marvel_official_smoke import _jsonable


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_a12_support_native_distill_smoke_v1"


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def _select_candidate_records(
    *,
    source_run: Path,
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
    return _select_records_for_residual(list(by_id.values()), int(top_k), str(selection))


def _safe_mean(values: list[float]) -> float:
    return float(mean(values)) if values else 0.0


def _action_map(record: dict[str, Any]) -> dict[int, dict[str, Any]]:
    semantics = record.get("action_semantics_contract") if isinstance(record.get("action_semantics_contract"), dict) else {}
    actions = semantics.get("actions") if isinstance(semantics.get("actions"), list) else []
    return {int(action.get("action_index", -1)): action for action in actions if isinstance(action, dict)}


def _valid_indices(record: dict[str, Any]) -> list[int]:
    action = record.get("action_contract") if isinstance(record.get("action_contract"), dict) else {}
    valid = action.get("valid_action_mask") if isinstance(action.get("valid_action_mask"), list) else []
    return [idx for idx, flag in enumerate(valid) if bool(flag)]


def _relative_logp(logp: list[Any], valid_indices: list[int], idx: int) -> float:
    if not isinstance(logp, list) or idx >= len(logp):
        return -20.0
    valid_values = [_float(logp[i], -1.0e9) for i in valid_indices if i < len(logp)]
    best = max(valid_values) if valid_values else 0.0
    return max(-20.0, min(5.0, _float(logp[idx], -1.0e9) - best))


def _offline_feature(record: dict[str, Any], action_idx: int) -> list[float]:
    descriptor = [float(x) for x in (record.get("descriptor_prime") or [0.5, 0.5, 0.5, 0.5])[:4]]
    while len(descriptor) < 4:
        descriptor.append(0.5)
    action = _action_map(record).get(int(action_idx), {})
    xy = action.get("neighbor_relative_xy_norm")
    if not (isinstance(xy, list) and len(xy) >= 2):
        xy = [0.0, 0.0]
    x = _float(xy[0])
    y = _float(xy[1])
    distance = min(4.0, math.sqrt(x * x + y * y))
    node_features = action.get("neighbor_node_features_prefix")
    if not isinstance(node_features, list):
        node_features = []
    utility = _float(node_features[2]) if len(node_features) > 2 else 0.0
    guidepost = _float(node_features[3]) if len(node_features) > 3 else 0.0
    occupancy = _float(node_features[4]) if len(node_features) > 4 else 0.0
    semantics = record.get("action_semantics_contract") if isinstance(record.get("action_semantics_contract"), dict) else {}
    heading_count = max(1, int(semantics.get("num_heading_candidates") or 1))
    n_bins = max(1, int(semantics.get("num_heading_bins") or 36))
    heading_rank = _float(action.get("heading_candidate_rank")) / max(1.0, float(heading_count - 1))
    bins = action.get("heading_bins") if isinstance(action.get("heading_bins"), list) else []
    heading_count_norm = len(bins) / float(n_bins)
    heading_center = sum(int(x) for x in bins) / max(1, len(bins)) if bins else _float(action.get("heading_center_bin_proxy"))
    heading_center_norm = heading_center / float(n_bins)
    logit = record.get("logit_contract") if isinstance(record.get("logit_contract"), dict) else {}
    official_logp = logit.get("official_logp_prefix") if isinstance(logit.get("official_logp_prefix"), list) else []
    candidate_logp = logit.get("candidate_logp_prefix") if isinstance(logit.get("candidate_logp_prefix"), list) else []
    valid = _valid_indices(record)
    return [
        *descriptor,
        x,
        y,
        distance,
        utility,
        guidepost,
        occupancy,
        heading_rank,
        heading_center_norm,
        heading_count_norm,
        _relative_logp(official_logp, valid, int(action_idx)),
        _relative_logp(candidate_logp, valid, int(action_idx)),
    ]


def _build_training_groups(rows: list[dict[str, Any]]) -> tuple[list[tuple[list[list[float]], int]], dict[str, Any]]:
    groups: list[tuple[list[list[float]], int]] = []
    skipped = 0
    safe_sizes: list[float] = []
    for record in rows:
        contract = record.get("a11_projection_contract") if isinstance(record.get("a11_projection_contract"), dict) else {}
        safe = contract.get("official_safe_set_indices") if isinstance(contract.get("official_safe_set_indices"), list) else []
        executed = (record.get("action_contract") or {}).get("executed_action_index")
        safe = [int(idx) for idx in safe]
        if executed is None or int(executed) not in safe or not safe:
            skipped += 1
            continue
        features = [_offline_feature(record, idx) for idx in safe]
        target_pos = safe.index(int(executed))
        groups.append((features, target_pos))
        safe_sizes.append(float(len(safe)))
    if not groups:
        raise RuntimeError("no trainable A12 groups found; expected A11c transitions with safe-set and executed action")
    feature_dim = len(groups[0][0][0])
    return groups, {
        "group_count": len(groups),
        "skipped_count": int(skipped),
        "feature_dim": int(feature_dim),
        "mean_safe_set_size": _safe_mean(safe_sizes),
    }


def make_ranker_class(torch: Any) -> type:
    class _SupportNativeRanker(torch.nn.Module):
        def __init__(self, input_dim: int, hidden_dim: int):
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.Linear(int(input_dim), int(hidden_dim)),
                torch.nn.ReLU(),
                torch.nn.Linear(int(hidden_dim), int(hidden_dim)),
                torch.nn.ReLU(),
                torch.nn.Linear(int(hidden_dim), 1),
            )

        def forward(self, features):
            return self.net(features).squeeze(-1)

    return _SupportNativeRanker


def _train_ranker(
    *,
    torch: Any,
    groups: list[tuple[list[list[float]], int]],
    input_dim: int,
    hidden_dim: int,
    epochs: int,
    lr: float,
    seed: int,
    device: Any,
) -> tuple[Any, dict[str, Any]]:
    random.seed(int(seed))
    torch.manual_seed(int(seed))
    ranker_cls = make_ranker_class(torch)
    ranker = ranker_cls(int(input_dim), int(hidden_dim)).to(device)
    optimizer = torch.optim.Adam(ranker.parameters(), lr=float(lr))
    losses: list[float] = []
    accuracies: list[float] = []
    order = list(range(len(groups)))
    for _epoch in range(int(epochs)):
        random.shuffle(order)
        total_loss = 0.0
        correct = 0
        count = 0
        for idx in order:
            features, target_pos = groups[idx]
            x = torch.tensor(features, dtype=torch.float32, device=device)
            target = torch.tensor([int(target_pos)], dtype=torch.long, device=device)
            logits = ranker(x).view(1, -1)
            loss = torch.nn.functional.cross_entropy(logits, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu().item())
            correct += int(logits.argmax(dim=1).detach().cpu().item() == int(target_pos))
            count += 1
        losses.append(total_loss / max(1, count))
        accuracies.append(correct / max(1, count))
    ranker.eval()
    return ranker, {
        "epochs": int(epochs),
        "lr": float(lr),
        "hidden_dim": int(hidden_dim),
        "final_loss": losses[-1] if losses else None,
        "final_train_accuracy": accuracies[-1] if accuracies else None,
        "epoch_losses": losses,
        "epoch_train_accuracies": accuracies,
    }


def _online_features(torch: Any, *, observation: tuple[Any, ...] | list[Any], official_logp: Any, proposal_logp: Any, descriptor: list[float]) -> Any:
    (
        node_inputs,
        _node_padding_mask,
        _edge_mask,
        _current_index,
        current_edge,
        _edge_padding_mask,
        frontier_distribution,
        _headings_visited,
        neighbor_best_headings,
    ) = observation
    device = node_inputs.device
    dtype = node_inputs.dtype
    edge = current_edge.to(device=device, dtype=torch.long).squeeze(-1)
    batch_size, edge_count = edge.shape
    feature_count = int(node_inputs.shape[-1])
    heading_count = int(neighbor_best_headings.shape[2])
    angle_count = int(frontier_distribution.shape[-1])
    feature_index = edge.unsqueeze(-1).expand(batch_size, edge_count, feature_count)
    neighbor_features = torch.gather(node_inputs, 1, feature_index)
    relative_xy = neighbor_features[..., 0:2]
    distance = torch.linalg.norm(relative_xy, dim=-1, keepdim=True).clamp(min=0.0, max=4.0)
    utility = neighbor_features[..., 2:3].clamp(min=0.0, max=4.0)
    guidepost = neighbor_features[..., 3:4].clamp(min=0.0, max=1.0)
    occupancy = neighbor_features[..., 4:5].clamp(min=0.0, max=1.0)
    heading_rank = (
        torch.arange(heading_count, device=device, dtype=dtype).view(1, 1, heading_count, 1)
        / max(1.0, float(heading_count - 1))
    )
    heading_mask = neighbor_best_headings.to(device=device, dtype=dtype)
    heading_count_norm = heading_mask.sum(dim=-1, keepdim=True) / max(1.0, float(angle_count))
    bins = torch.arange(angle_count, device=device, dtype=dtype).view(1, 1, 1, angle_count)
    heading_center = (heading_mask * bins).sum(dim=-1, keepdim=True) / heading_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
    heading_center_norm = heading_center / max(1.0, float(angle_count))
    desc = torch.tensor([_clamp(x) for x in descriptor[:4]], device=device, dtype=dtype).view(1, 1, 1, 4)
    desc = desc.expand(batch_size, edge_count, heading_count, 4)
    base = torch.cat(
        [
            desc,
            relative_xy.unsqueeze(2).expand(batch_size, edge_count, heading_count, 2),
            distance.unsqueeze(2).expand(batch_size, edge_count, heading_count, 1),
            utility.unsqueeze(2).expand(batch_size, edge_count, heading_count, 1),
            guidepost.unsqueeze(2).expand(batch_size, edge_count, heading_count, 1),
            occupancy.unsqueeze(2).expand(batch_size, edge_count, heading_count, 1),
            heading_rank.expand(batch_size, edge_count, heading_count, 1),
            heading_center_norm,
            heading_count_norm,
        ],
        dim=-1,
    ).reshape(batch_size, edge_count * heading_count, -1)
    official_best = official_logp.masked_fill(official_logp <= -1.0e7, -1.0e9).max(dim=1, keepdim=True).values
    proposal_best = proposal_logp.masked_fill(proposal_logp <= -1.0e7, -1.0e9).max(dim=1, keepdim=True).values
    official_rel = (official_logp - official_best).clamp(min=-20.0, max=5.0).unsqueeze(-1)
    proposal_rel = (proposal_logp - proposal_best).clamp(min=-20.0, max=5.0).unsqueeze(-1)
    return torch.cat([base, official_rel, proposal_rel], dim=-1)


class SupportNativeRankerRecorder:
    def __init__(
        self,
        *,
        torch: Any,
        official_policy: Any,
        proposal_policy: Any,
        ranker: Any,
        descriptor: list[float],
        policy_id: str,
        candidate_id: str,
        n_agent: int,
        descriptor_source: str,
        safe_action_top_k: int,
        safe_action_logp_margin: float,
        official_logp_blend: float = 0.0,
    ):
        self.torch = torch
        self.official_policy = official_policy
        self.proposal_policy = proposal_policy
        self.ranker = ranker
        self.descriptor = [float(x) for x in descriptor[:4]]
        self.policy_id = str(policy_id)
        self.candidate_id = str(candidate_id)
        self.n_agent = int(n_agent)
        self.descriptor_source = str(descriptor_source)
        self.safe_action_top_k = int(safe_action_top_k)
        self.safe_action_logp_margin = float(safe_action_logp_margin)
        self.official_logp_blend = float(official_logp_blend)
        self.transition_records: list[dict[str, Any]] = []
        self.validation_errors: list[str] = []
        self.map_index: int | None = None
        self.map_file: str | None = None
        self.map_metadata: dict[str, Any] = {}
        self.seed: int | None = None
        self.call_index = 0
        for module in (self.official_policy, self.proposal_policy, self.ranker):
            module.eval()

    def to(self, device: Any):
        for module in (self.official_policy, self.proposal_policy, self.ranker):
            module.to(device)
        return self

    def eval(self):
        for module in (self.official_policy, self.proposal_policy, self.ranker):
            module.eval()
        return self

    def set_episode_context(self, *, map_index: int, map_file: str, seed: int, map_metadata: dict[str, Any] | None = None) -> None:
        self.map_index = int(map_index)
        self.map_file = str(map_file)
        self.map_metadata = dict(map_metadata or {})
        self.seed = int(seed)
        self.call_index = 0

    def __call__(self, *observation):
        with self.torch.no_grad():
            official_logp = self.official_policy(*observation)
            proposal_logp = self.proposal_policy(*observation)
            safe_mask = official_topk_safe_action_mask(
                self.torch,
                official_logp,
                top_k=self.safe_action_top_k,
                logp_margin=self.safe_action_logp_margin,
            )
            features = _online_features(
                self.torch,
                observation=observation,
                official_logp=official_logp,
                proposal_logp=proposal_logp,
                descriptor=self.descriptor,
            )
            batch_size, action_count, feature_dim = features.shape
            scores = self.ranker(features.reshape(batch_size * action_count, feature_dim)).reshape(batch_size, action_count)
            if self.official_logp_blend > 0.0:
                official_best = official_logp.masked_fill(~safe_mask, -1.0e9).max(dim=1, keepdim=True).values
                scores = scores + float(self.official_logp_blend) * (official_logp - official_best).clamp(min=-20.0, max=0.0)
            scores = scores.masked_fill(~safe_mask, -1.0e9)
            executed_logp = self.torch.nn.functional.log_softmax(scores, dim=1)
            for batch_index in range(int(batch_size)):
                record = build_transition_record(
                    route="A12_support_native_ranker_policy",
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
                    candidate_logp=proposal_logp,
                    residual_logp=executed_logp,
                    executed_logp=executed_logp,
                    executed_action_source="a12_support_native_ranker",
                    reward_components={
                        "collector_policy": 12.0,
                        "safe_action_set_enabled": 1.0,
                        "safe_action_top_k": float(self.safe_action_top_k),
                        "safe_action_logp_margin": float(self.safe_action_logp_margin),
                        "a12_official_logp_blend": float(self.official_logp_blend),
                    },
                    batch_index=batch_index,
                )
                _topk, safe, gap = _official_safe_set(record, k=self.safe_action_top_k, logp_margin=self.safe_action_logp_margin)
                choices = _policy_choice_stats(record, safe)
                record["a12_support_native_contract"] = {
                    "schema": "md_qd_swarm_marvel_a12_support_native_transition_v1",
                    "official_safe_set_indices": safe,
                    "official_topk_gap": float(gap),
                    "proposal_action_index": choices.get("candidate_top"),
                    "executed_action_index": choices.get("executed_action"),
                    "official_action_index": choices.get("official_top"),
                    "executed_in_safe_set": bool(choices.get("executed_in_safe_set")),
                    "changed_vs_official": bool(
                        choices.get("executed_action") is not None
                        and choices.get("official_top") is not None
                        and choices.get("executed_action") != choices.get("official_top")
                    ),
                    "proposal_in_safe_set": bool(choices.get("candidate_in_safe_set")),
                    "proposal_changed_vs_official": bool(
                        choices.get("candidate_top") is not None
                        and choices.get("official_top") is not None
                        and choices.get("candidate_top") != choices.get("official_top")
                    ),
                    "official_logp_blend": float(self.official_logp_blend),
                }
                errors = validate_transition_record(record)
                if errors:
                    self.validation_errors.extend(errors)
                self.transition_records.append(record)
                self.call_index += 1
            return executed_logp


def _episode_record_rows(*, policy_rows: dict[str, list[dict[str, Any]]], candidate_id: str, descriptor: list[float], descriptor_source: str, source_quality: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, items in policy_rows.items():
        for row in items:
            rows.append(
                build_episode_record(
                    route=f"A12_smoke_{label}",
                    policy_id=f"a12_smoke_{label}_{candidate_id}",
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
    return rows


def _delta_rows(policy_rows: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    official = {(int(row["map_index"]), int(row["seed"])): row for row in policy_rows.get("official_checkpoint", [])}
    a12 = {(int(row["map_index"]), int(row["seed"])): row for row in policy_rows.get("a12_support_native_ranker_policy", [])}
    rows: list[dict[str, Any]] = []
    for key in sorted(set(official) & set(a12)):
        off = official[key]["compact_metrics"]
        res = a12[key]["compact_metrics"]
        quality_off = 0.78 * _float(off.get("explored_rate")) + 0.18 * _float(off.get("success_rate")) - 0.04 * _float(off.get("mean_overlap_ratio"))
        quality_res = 0.78 * _float(res.get("explored_rate")) + 0.18 * _float(res.get("success_rate")) - 0.04 * _float(res.get("mean_overlap_ratio"))
        rows.append(
            {
                "map_index": key[0],
                "seed": key[1],
                "map_file": a12[key].get("map_file"),
                "quality_delta": quality_res - quality_off,
                "explored_rate_delta": _float(res.get("explored_rate")) - _float(off.get("explored_rate")),
                "success_rate_delta": _float(res.get("success_rate")) - _float(off.get("success_rate")),
                "overlap_ratio_delta": _float(res.get("mean_overlap_ratio")) - _float(off.get("mean_overlap_ratio")),
                "travel_dist_delta": _float(res.get("travel_dist")) - _float(off.get("travel_dist")),
            }
        )
    return rows


def _support_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    safe_exec: list[float] = []
    changed: list[float] = []
    proposal_changed: list[float] = []
    proposal_in_safe: list[float] = []
    safe_sizes: list[float] = []
    for row in rows:
        contract = row.get("a12_support_native_contract") if isinstance(row.get("a12_support_native_contract"), dict) else {}
        safe = contract.get("official_safe_set_indices") if isinstance(contract.get("official_safe_set_indices"), list) else []
        safe_sizes.append(float(len(safe)))
        safe_exec.append(1.0 if contract.get("executed_in_safe_set") else 0.0)
        changed.append(1.0 if contract.get("changed_vs_official") else 0.0)
        proposal_changed.append(1.0 if contract.get("proposal_changed_vs_official") else 0.0)
        proposal_in_safe.append(1.0 if contract.get("proposal_in_safe_set") else 0.0)
    return {
        "transition_count": len(rows),
        "mean_safe_set_size": _mean(safe_sizes),
        "executed_in_safe_set_rate": _mean(safe_exec),
        "executed_changed_vs_official_rate": _mean(changed),
        "proposal_changed_vs_official_rate": _mean(proposal_changed),
        "proposal_in_safe_set_rate": _mean(proposal_in_safe),
    }


def _pass_candidate(*, official_score: float, a12_score: float, aggregates: dict[str, dict[str, Any]], support_summary: dict[str, Any], per_map_deltas: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    official = aggregates["official_checkpoint"]
    a12 = aggregates["a12_support_native_ranker_policy"]
    min_per_map = min((_float(row.get("explored_rate_delta")) for row in per_map_deltas), default=0.0)
    checks = {
        "score_delta": a12_score - official_score >= float(args.min_score_delta),
        "quality_delta": _float(a12.get("mean_policy_score")) - _float(official.get("mean_policy_score")) >= float(args.min_quality_delta),
        "explored_delta": _float(a12.get("mean_explored_rate")) - _float(official.get("mean_explored_rate")) >= float(args.min_explored_delta),
        "success_delta": _float(a12.get("mean_success_rate")) - _float(official.get("mean_success_rate")) >= float(args.min_success_delta),
        "overlap_delta": _float(a12.get("mean_overlap_ratio")) - _float(official.get("mean_overlap_ratio")) <= float(args.max_overlap_delta),
        "safe_exec": _float(support_summary.get("executed_in_safe_set_rate")) >= float(args.min_safe_exec_rate),
        "executed_changed": _float(support_summary.get("executed_changed_vs_official_rate")) >= float(args.min_changed_rate),
        "per_map_explored_regression": min_per_map >= -float(args.max_per_map_explored_regression),
    }
    return {"checks": checks, "pass": all(checks.values()), "min_per_map_explored_delta": float(min_per_map)}


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# MARVEL A12 Support-Native Distill Smoke",
        "",
        f"OK: `{payload.get('ok')}`",
        f"Decision: `{payload.get('decision')}`",
        f"Selected count: `{payload.get('selected_count')}`",
        f"Official scale-up allowed: `{payload.get('official_scaleup_allowed')}`",
        "",
        "| Candidate | Pass | Score delta | Quality delta | Explored delta | Overlap delta | Travel delta | Safe exec | Changed | Min map explored |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload.get("candidate_reports", []):
        deltas = row.get("deltas", {})
        support = row.get("support_summary", {})
        gate = row.get("gate", {})
        lines.append(
            "| {candidate} | {passed} | {score:.4f} | {quality:.4f} | {explored:.4f} | {overlap:.4f} | {travel:.4f} | {safe:.4f} | {changed:.4f} | {min_map:.4f} |".format(
                candidate=row.get("candidate_id"),
                passed=row.get("pass_filter"),
                score=_float(deltas.get("score_delta")),
                quality=_float(deltas.get("quality_delta")),
                explored=_float(deltas.get("explored_rate_delta")),
                overlap=_float(deltas.get("overlap_ratio_delta")),
                travel=_float(deltas.get("travel_dist_delta")),
                safe=_float(support.get("executed_in_safe_set_rate")),
                changed=_float(support.get("executed_changed_vs_official_rate")),
                min_map=_float(gate.get("min_per_map_explored_delta")),
            )
        )
    lines.extend(["", "## Boundary", "", str(payload.get("boundary", "")), ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-transitions", default="paper_notes/abc_exec_20260626_a11c_support_aware_semantic_m5_s32/marvel_a11_direct_projection_p0_runner_transitions.jsonl")
    parser.add_argument("--source-run", default="results/patch358_marvel_direct_executor_gate4_b120_full_mdqd_b120_s7")
    parser.add_argument("--marvel-root", default="external/public_benchmarks/MARVEL")
    parser.add_argument("--output-dir", default="paper_notes/abc_exec_20260626_a12_support_native_distill_smoke")
    parser.add_argument("--candidate-id", nargs="*", default=None)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--selection", choices=["quality", "coverage", "marvel_proxy", "balanced", "official_proxy_diverse"], default="official_proxy_diverse")
    parser.add_argument("--eval-map-indices", nargs="+", type=int, default=[5, 6, 7, 8, 9])
    parser.add_argument("--seed", type=int, default=360711)
    parser.add_argument("--max-episode-step", type=int, default=32)
    parser.add_argument("--num-sim-steps", type=int, default=2)
    parser.add_argument("--descriptor-target-mode", choices=["official_proxy", "local"], default="official_proxy")
    parser.add_argument("--safe-action-top-k", type=int, default=5)
    parser.add_argument("--safe-action-logp-margin", type=float, default=6.0)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--official-logp-blend",
        type=float,
        default=0.0,
        help="A12b conservative repair: add official relative logp inside safe-set before selecting an action.",
    )
    parser.add_argument("--train-seed", type=int, default=260812)
    parser.add_argument("--eval-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--save-gifs", action="store_true")
    parser.add_argument("--min-score-delta", type=float, default=0.0)
    parser.add_argument("--min-quality-delta", type=float, default=0.0)
    parser.add_argument("--min-explored-delta", type=float, default=0.0)
    parser.add_argument("--min-success-delta", type=float, default=0.0)
    parser.add_argument("--max-overlap-delta", type=float, default=0.02)
    parser.add_argument("--min-safe-exec-rate", type=float, default=0.99)
    parser.add_argument("--min-changed-rate", type=float, default=0.20)
    parser.add_argument("--max-per-map-explored-regression", type=float, default=0.05)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    source_run = _resolve(args.source_run)
    marvel_root = _resolve(args.marvel_root)
    train_transitions = _resolve(args.train_transitions)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "ok": False,
        "source_run": str(source_run),
        "train_transitions": str(train_transitions),
        "output_dir": str(output_dir),
        "official_scaleup_allowed": False,
    }
    old_cwd = Path.cwd()
    old_path = list(sys.path)
    try:
        import numpy as np
        import torch

        if args.eval_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA eval-device requested but CUDA is unavailable")
        train_rows = read_jsonl(train_transitions)
        groups, train_data_summary = _build_training_groups(train_rows)
        train_device = torch.device(args.eval_device)
        ranker, training_summary = _train_ranker(
            torch=torch,
            groups=groups,
            input_dim=int(train_data_summary["feature_dim"]),
            hidden_dim=int(args.hidden_dim),
            epochs=int(args.epochs),
            lr=float(args.lr),
            seed=int(args.train_seed),
            device=train_device,
        )

        selected_records = _select_candidate_records(
            source_run=source_run,
            top_k=int(args.top_k),
            selection=str(args.selection),
            candidate_ids=[str(x) for x in (args.candidate_id or [])],
        )
        if not selected_records:
            raise RuntimeError("no candidate records selected for A12 support-native smoke")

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
        eval_maps = [int(x) for x in args.eval_map_indices]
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
        proposal_policy_cls = make_descriptor_direct_proposal_policy_class(torch)

        candidate_reports: list[dict[str, Any]] = []
        all_transition_records: list[dict[str, Any]] = []
        all_episode_records: list[dict[str, Any]] = []
        all_validation_errors: list[str] = []
        start = time.time()

        for candidate_index, record in enumerate(selected_records):
            cid = str(record["candidate_id"])
            values = dict(record.get("values") or {})
            descriptor = _descriptor_from_record(record, str(args.descriptor_target_mode))
            params = marvel_official_benchmark_params(
                max_episode_step=int(args.max_episode_step),
                num_sim_steps=int(args.num_sim_steps),
            )
            official_eval = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
            official_eval.load_state_dict(checkpoint["policy_model"])
            official_eval.eval()

            projection_official = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
            projection_official.load_state_dict(checkpoint["policy_model"])
            projection_official.eval()

            proposal_policy = proposal_policy_cls(descriptor, values, cid).to(device)
            proposal_policy.eval()
            a12_policy = SupportNativeRankerRecorder(
                torch=torch,
                official_policy=projection_official,
                proposal_policy=proposal_policy,
                ranker=ranker,
                descriptor=descriptor,
                policy_id=f"a12_support_native_ranker_policy_{cid}",
                candidate_id=cid,
                n_agent=int(params["n_agent"]),
                descriptor_source=str(args.descriptor_target_mode),
                safe_action_top_k=int(args.safe_action_top_k),
                safe_action_logp_margin=float(args.safe_action_logp_margin),
                official_logp_blend=float(args.official_logp_blend),
            ).to(device)
            a12_policy.eval()

            seeds_by_map = {
                int(map_index): int(args.seed) + int(map_index) * 1009 + 97 * int(candidate_index)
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
            a12_rows = _run_worker_rows_fixed_seeds(
                torch=torch,
                np=np,
                tw=tw,
                tp=tp,
                policy=a12_policy,
                policy_label="a12_support_native_ranker_policy",
                params=params,
                map_indices=eval_maps,
                map_order=map_order,
                map_metadata_by_file=map_metadata_by_file,
                episode_seeds_by_map=seeds_by_map,
                device=device,
                save_gifs=bool(args.save_gifs),
            )
            all_transition_records.extend(a12_policy.transition_records)
            all_validation_errors.extend(a12_policy.validation_errors)
            if a12_policy.validation_errors:
                raise RuntimeError(f"A12 replay validation failed: {sorted(set(a12_policy.validation_errors))[:12]}")

            policy_rows = {
                "official_checkpoint": official_rows,
                "a12_support_native_ranker_policy": a12_rows,
            }
            all_episode_records.extend(
                _episode_record_rows(
                    policy_rows=policy_rows,
                    candidate_id=cid,
                    descriptor=descriptor,
                    descriptor_source=str(args.descriptor_target_mode),
                    source_quality=float(record.get("quality", 0.0)),
                )
            )
            aggregates = {label: _aggregate(rows) for label, rows in policy_rows.items()}
            official_score = _policy_score(aggregates["official_checkpoint"])
            a12_score = _policy_score(aggregates["a12_support_native_ranker_policy"])
            per_map_deltas = _delta_rows(policy_rows)
            support_summary = _support_summary(a12_policy.transition_records)
            pass_report = _pass_candidate(
                official_score=official_score,
                a12_score=a12_score,
                aggregates=aggregates,
                support_summary=support_summary,
                per_map_deltas=per_map_deltas,
                args=args,
            )
            deltas = {
                "score_delta": a12_score - official_score,
                "quality_delta": _float(aggregates["a12_support_native_ranker_policy"].get("mean_policy_score")) - _float(aggregates["official_checkpoint"].get("mean_policy_score")),
                "explored_rate_delta": _float(aggregates["a12_support_native_ranker_policy"].get("mean_explored_rate")) - _float(aggregates["official_checkpoint"].get("mean_explored_rate")),
                "success_rate_delta": _float(aggregates["a12_support_native_ranker_policy"].get("mean_success_rate")) - _float(aggregates["official_checkpoint"].get("mean_success_rate")),
                "overlap_ratio_delta": _float(aggregates["a12_support_native_ranker_policy"].get("mean_overlap_ratio")) - _float(aggregates["official_checkpoint"].get("mean_overlap_ratio")),
                "travel_dist_delta": _float(aggregates["a12_support_native_ranker_policy"].get("mean_travel_dist")) - _float(aggregates["official_checkpoint"].get("mean_travel_dist")),
            }
            candidate_reports.append(
                {
                    "candidate_id": cid,
                    "source_quality": float(record.get("quality", 0.0)),
                    "selection_score": _record_selection_score(record, str(args.selection)),
                    "descriptor_prime": descriptor,
                    "descriptor_prime_cell": official_descriptor_cell_id(tuple(float(x) for x in descriptor[:4])),
                    "official_params": params,
                    "policy_aggregates": aggregates,
                    "deltas": deltas,
                    "support_summary": support_summary,
                    "gate": pass_report,
                    "pass_filter": bool(pass_report["pass"]),
                    "per_map_deltas": per_map_deltas,
                    "policy_rows": policy_rows,
                }
            )

        transition_path = output_dir / "marvel_a12_support_native_distill_smoke_transitions.jsonl"
        episode_path = output_dir / "marvel_a12_support_native_distill_smoke_episodes.jsonl"
        transition_count = write_replay_jsonl(transition_path, all_transition_records)
        episode_count = write_replay_jsonl(episode_path, all_episode_records)
        selected = [row["candidate_id"] for row in candidate_reports if row.get("pass_filter")]
        payload.update(
            {
                "ok": True,
                "elapsed_s": time.time() - start,
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_episode": int(checkpoint.get("episode", -1)),
                "config": {
                    "eval_map_indices": eval_maps,
                    "seed": int(args.seed),
                    "max_episode_step": int(args.max_episode_step),
                    "num_sim_steps": int(args.num_sim_steps),
                    "eval_device": str(device),
                    "official_logp_blend": float(args.official_logp_blend),
                },
                "training_data": train_data_summary,
                "training": training_summary,
                "descriptor_target_contract": {
                    "mode": str(args.descriptor_target_mode),
                    "names": list(OFFICIAL_DESCRIPTOR_NAMES),
                },
                "safe_action_contract": {
                    "mode": "official_topk_margin",
                    "top_k": int(args.safe_action_top_k),
                    "logp_margin": float(args.safe_action_logp_margin),
                    "contract": SAFE_ACTION_SET_CONTRACT,
                    "official_logp_blend": float(args.official_logp_blend),
                },
                "thresholds": {
                    "min_score_delta": float(args.min_score_delta),
                    "min_quality_delta": float(args.min_quality_delta),
                    "min_explored_delta": float(args.min_explored_delta),
                    "min_success_delta": float(args.min_success_delta),
                    "max_overlap_delta": float(args.max_overlap_delta),
                    "min_safe_exec_rate": float(args.min_safe_exec_rate),
                    "min_changed_rate": float(args.min_changed_rate),
                    "max_per_map_explored_regression": float(args.max_per_map_explored_regression),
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
                "decision": "a12_support_native_distill_smoke_passed_for_review" if selected else "a12_support_native_distill_smoke_failed",
                "boundary": (
                    "A12 support-native distilled ranker smoke. It is trained from A11c traces and evaluated only at smoke/gate scale; "
                    "it does not authorize b80/b120/b160, paper-scale seeds, or official MARVEL success claims."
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
                "decision": "a12_support_native_distill_smoke_error",
            }
        )
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_path

    json_path = output_dir / "marvel_a12_support_native_distill_smoke.json"
    md_path = output_dir / "marvel_a12_support_native_distill_smoke.md"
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
