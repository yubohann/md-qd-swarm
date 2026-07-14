"""A11 descriptor-direct proposal with official safe-set projection.

This runner tests the untried bridge suggested after A9/A10:

    desc_prime -> direct-executor-style action proposer
    official PolicyNet -> top-k/margin support set
    execute proposer argmax inside that official support set

It deliberately avoids training a residual network. The claim boundary is also
deliberate: this is a P0 diagnostic/repair runner, not a learned SAC result and
not official MARVEL benchmark success.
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
from method.marvel_safe_action_set import SAFE_ACTION_SET_CONTRACT, constrain_logp_to_official_safe_action_set
from scripts.audit_marvel_constrained_safe_action_set import _official_safe_set, _policy_choice_stats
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
SCHEMA = "md_qd_swarm_marvel_a11_direct_projection_p0_runner_v2"


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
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


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(float(low), min(float(high), float(value)))


def _records_by_id(source_run: Path) -> dict[str, dict[str, Any]]:
    records = read_jsonl(source_run / "evaluations.jsonl")
    return {str(row.get("candidate_id")): row for row in records if row.get("candidate_id") is not None}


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
    selected = _select_records_for_residual(list(by_id.values()), int(top_k), str(selection))
    return selected


def _seed_map_from_episode_file(seed_source_dir: Path, candidate_id: str) -> dict[int, int]:
    rows = read_jsonl(seed_source_dir / "marvel_abc_replay_episodes.jsonl")
    seed_by_map: dict[int, int] = {}
    for row in rows:
        if str(row.get("candidate_id")) != str(candidate_id):
            continue
        if str(row.get("route")) not in {"A_descriptor_residual_collection", "A_eval_official_checkpoint"}:
            continue
        if row.get("map_index") is not None and row.get("seed") is not None:
            seed_by_map[int(row["map_index"])] = int(row["seed"])
    return seed_by_map


def _semantic_action_distance(row: dict[str, Any], left_idx: int | None, right_idx: int | None) -> float:
    if left_idx is None or right_idx is None:
        return 0.0
    if int(left_idx) == int(right_idx):
        return 0.0
    semantics = row.get("action_semantics_contract") if isinstance(row.get("action_semantics_contract"), dict) else {}
    actions = semantics.get("actions") if isinstance(semantics.get("actions"), list) else []
    action_map = {
        int(action.get("action_index", -1)): action
        for action in actions
        if isinstance(action, dict)
    }
    left = action_map.get(int(left_idx), {})
    right = action_map.get(int(right_idx), {})
    if not left or not right:
        return 1.0

    waypoint_changed = 0.0 if left.get("waypoint_slot") == right.get("waypoint_slot") else 1.0

    lxy = left.get("neighbor_relative_xy_norm")
    rxy = right.get("neighbor_relative_xy_norm")
    xy_distance = 0.0
    if isinstance(lxy, list) and isinstance(rxy, list) and len(lxy) >= 2 and len(rxy) >= 2:
        xy_distance = math.sqrt((_float(lxy[0]) - _float(rxy[0])) ** 2 + (_float(lxy[1]) - _float(rxy[1])) ** 2)
    xy_distance = min(1.0, xy_distance / 0.16)

    n_bins = int(semantics.get("num_heading_bins") or 36)
    lc = left.get("heading_center_bin_proxy")
    rc = right.get("heading_center_bin_proxy")
    heading_distance = 0.0
    if lc is not None and rc is not None and n_bins > 0:
        raw = abs(int(lc) - int(rc)) % n_bins
        heading_distance = min(raw, n_bins - raw) / max(1.0, float(n_bins) / 2.0)

    lb = set(int(x) for x in left.get("heading_bins", []) if isinstance(x, int) or str(x).lstrip("-").isdigit())
    rb = set(int(x) for x in right.get("heading_bins", []) if isinstance(x, int) or str(x).lstrip("-").isdigit())
    heading_iou_distance = 0.0
    if lb and rb:
        heading_iou_distance = 1.0 - len(lb & rb) / max(1, len(lb | rb))

    lf = left.get("neighbor_node_features_prefix")
    rf = right.get("neighbor_node_features_prefix")
    feature_distance = 0.0
    if isinstance(lf, list) and isinstance(rf, list) and lf and rf:
        n = min(len(lf), len(rf), 6)
        feature_distance = math.sqrt(sum((_float(lf[i]) - _float(rf[i])) ** 2 for i in range(n)))
        feature_distance = min(1.0, feature_distance / 1.5)

    return float(
        0.30 * waypoint_changed
        + 0.30 * xy_distance
        + 0.20 * heading_distance
        + 0.10 * heading_iou_distance
        + 0.10 * feature_distance
    )


def _augment_projection_record(
    record: dict[str, Any],
    *,
    top_k: int,
    logp_margin: float,
    deference: dict[str, Any] | None = None,
    support_aware: dict[str, Any] | None = None,
) -> dict[str, Any]:
    _topk, safe, gap = _official_safe_set(record, k=int(top_k), logp_margin=float(logp_margin))
    choices = _policy_choice_stats(record, safe)
    proposal_idx = choices.get("candidate_top")
    projected_idx = choices.get("residual_top")
    executed_idx = choices.get("executed_action")
    official_idx = choices.get("official_top")
    projection_distance = _semantic_action_distance(record, proposal_idx, projected_idx)
    executed_distance = _semantic_action_distance(record, proposal_idx, executed_idx)
    deference = dict(deference or {})
    support_aware = dict(support_aware or {})
    record["a11_projection_contract"] = {
        "schema": "md_qd_swarm_marvel_a11_projection_transition_v1",
        "official_safe_set_indices": safe,
        "official_topk_gap": float(gap),
        "proposal_action_index": proposal_idx,
        "projected_action_index": projected_idx,
        "executed_action_index": executed_idx,
        "official_action_index": official_idx,
        "proposal_in_safe_set": bool(choices.get("candidate_in_safe_set")),
        "executed_in_safe_set": bool(choices.get("executed_in_safe_set")),
        "projected_from_proposal": bool(proposal_idx is not None and projected_idx is not None and proposal_idx != projected_idx),
        "executed_differs_from_proposal": bool(proposal_idx is not None and executed_idx is not None and proposal_idx != executed_idx),
        "changed_vs_official": bool(executed_idx is not None and official_idx is not None and executed_idx != official_idx),
        "proposal_changed_vs_official": bool(proposal_idx is not None and official_idx is not None and proposal_idx != official_idx),
        "projection_semantic_distance": float(projection_distance),
        "executed_semantic_distance_from_proposal": float(executed_distance),
        "deferred_to_official": bool(deference.get("deferred_to_official", False)),
        "deference_reasons": list(deference.get("deference_reasons") or []),
        "deference_thresholds": dict(deference.get("deference_thresholds") or {}),
        "support_aware_proposer": {
            "enabled": bool(support_aware.get("enabled", False)),
            "mode": str(support_aware.get("mode", "legacy_projection")),
            "legacy_projected_action_index": support_aware.get("legacy_projected_action_index"),
            "support_aware_action_index": support_aware.get("support_aware_action_index"),
            "legacy_projection_semantic_distance": float(support_aware.get("legacy_projection_semantic_distance", projection_distance)),
            "support_aware_semantic_distance": float(support_aware.get("support_aware_semantic_distance", projection_distance)),
            "semantic_distance_delta_vs_legacy": float(support_aware.get("semantic_distance_delta_vs_legacy", 0.0)),
        },
    }
    return record


def _one_hot_logp_like(torch: Any, reference_logp: Any, action_indices: list[int]) -> Any:
    out = torch.full_like(reference_logp, -1.0e9)
    index = torch.tensor(action_indices, device=reference_logp.device, dtype=torch.long).view(-1, 1)
    out.scatter_(1, index, 0.0)
    return out


def make_descriptor_direct_proposal_policy_class(torch: Any) -> type:
    class _DescriptorDirectProposalPolicy(torch.nn.Module):
        """Official-action-space proposer that mirrors local direct-executor semantics."""

        def __init__(self, descriptor: list[float], values: dict[str, Any] | None = None, candidate_id: str = ""):
            super().__init__()
            self.descriptor = [_clamp(float(x)) for x in descriptor[:4]]
            while len(self.descriptor) < 4:
                self.descriptor.append(0.5)
            self.values = dict(values or {})
            self.candidate_id = str(candidate_id)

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
            dtype = node_inputs.dtype
            compactness, dispersion, communication, aggressiveness = [float(x) for x in self.descriptor[:4]]
            edge = current_edge.to(device=device, dtype=torch.long).squeeze(-1)
            batch_size, edge_count = edge.shape
            feature_count = int(node_inputs.shape[-1])
            angle_count = int(frontier_distribution.shape[-1])
            heading_count = int(neighbor_best_headings.shape[2])

            feature_index = edge.unsqueeze(-1).expand(batch_size, edge_count, feature_count)
            neighbor_features = torch.gather(node_inputs, 1, feature_index)
            frontier_index = edge.unsqueeze(-1).expand(batch_size, edge_count, angle_count)
            neighbor_frontier = torch.gather(frontier_distribution, 1, frontier_index)
            neighbor_visited = torch.gather(headings_visited, 1, frontier_index)

            relative_xy = neighbor_features[..., 0:2]
            distance = torch.linalg.norm(relative_xy, dim=-1).clamp(min=0.0, max=4.0)
            utility = neighbor_features[..., 2].clamp(min=0.0, max=4.0)
            guidepost = neighbor_features[..., 3].clamp(min=0.0, max=1.0)
            occupancy = neighbor_features[..., 4].clamp(min=0.0, max=1.0)
            heading_mask = neighbor_best_headings.to(device=device, dtype=dtype)
            frontier_score = (neighbor_frontier.unsqueeze(2) * heading_mask).sum(dim=-1)
            visited_score = (neighbor_visited.unsqueeze(2) * heading_mask).sum(dim=-1).clamp(min=0.0, max=1.0)
            heading_novelty = 1.0 - visited_score

            spread_drive = 1.20 * dispersion + 0.65 * aggressiveness - 1.05 * compactness - 0.55 * communication
            cohesion_drive = 1.15 * compactness + 0.75 * communication - 0.45 * dispersion
            frontier_drive = 0.60 + 1.35 * aggressiveness + 0.85 * dispersion
            utility_drive = 0.55 + 1.00 * aggressiveness + 0.55 * communication
            heading_drive = 0.35 + 0.90 * aggressiveness + 0.70 * dispersion
            occupancy_penalty = 0.80 + 0.50 * (1.0 - aggressiveness) + 0.25 * compactness
            distance_penalty = 0.25 + 0.90 * compactness + 0.55 * communication - 0.65 * aggressiveness
            distance_penalty = max(0.02, float(distance_penalty))

            node_score = (
                utility_drive * utility
                + 0.65 * communication * guidepost
                + spread_drive * distance
                - cohesion_drive * distance * (0.35 + 0.65 * compactness)
                - distance_penalty * distance
                - occupancy_penalty * occupancy
            )
            logits = node_score.unsqueeze(-1) + frontier_drive * frontier_score + heading_drive * heading_novelty

            # Low-aggression descriptors should avoid violent heading churn.
            if aggressiveness < 0.45:
                heading_rank = torch.arange(heading_count, device=device, dtype=dtype).view(1, 1, heading_count)
                logits = logits - (0.45 - aggressiveness) * 0.18 * heading_rank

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
            temperature = max(0.35, 1.05 - 0.55 * aggressiveness + 0.25 * compactness)
            return torch.nn.functional.log_softmax(logits / temperature, dim=1)

    return _DescriptorDirectProposalPolicy


class DescriptorDirectProjectionRecorder:
    def __init__(
        self,
        *,
        torch: Any,
        official_policy: Any,
        proposal_policy: Any,
        descriptor: list[float],
        policy_id: str,
        candidate_id: str,
        n_agent: int,
        descriptor_source: str,
        safe_action_top_k: int,
        safe_action_logp_margin: float,
        support_aware_proposer: bool = False,
        support_aware_mode: str = "semantic_nearest",
        defer_on_projection_distance: bool = False,
        max_exec_projection_distance: float = 1.0,
        defer_on_proposal_outside_small_safe: bool = False,
        min_projectable_safe_set_size: int = 1,
    ):
        self.torch = torch
        self.official_policy = official_policy
        self.proposal_policy = proposal_policy
        self.descriptor = [float(x) for x in descriptor[:4]]
        self.policy_id = str(policy_id)
        self.candidate_id = str(candidate_id)
        self.n_agent = int(n_agent)
        self.descriptor_source = str(descriptor_source)
        self.safe_action_top_k = int(safe_action_top_k)
        self.safe_action_logp_margin = float(safe_action_logp_margin)
        self.support_aware_proposer = bool(support_aware_proposer)
        self.support_aware_mode = str(support_aware_mode)
        self.defer_on_projection_distance = bool(defer_on_projection_distance)
        self.max_exec_projection_distance = float(max_exec_projection_distance)
        self.defer_on_proposal_outside_small_safe = bool(defer_on_proposal_outside_small_safe)
        self.min_projectable_safe_set_size = int(min_projectable_safe_set_size)
        self.transition_records: list[dict[str, Any]] = []
        self.validation_errors: list[str] = []
        self.map_index: int | None = None
        self.map_file: str | None = None
        self.map_metadata: dict[str, Any] = {}
        self.seed: int | None = None
        self.call_index = 0
        for module in (self.official_policy, self.proposal_policy):
            module.eval()

    def to(self, device: Any):
        for module in (self.official_policy, self.proposal_policy):
            module.to(device)
        return self

    def eval(self):
        for module in (self.official_policy, self.proposal_policy):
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
            proposal_logp = self.proposal_policy(*observation)
            legacy_projected_logp = constrain_logp_to_official_safe_action_set(
                self.torch,
                official_logp=official_logp,
                selector_logp=proposal_logp,
                top_k=self.safe_action_top_k,
                logp_margin=self.safe_action_logp_margin,
            )
            projected_logp = legacy_projected_logp
            support_aware_by_batch: dict[int, dict[str, Any]] = {}
            if self.support_aware_proposer:
                support_actions: list[int] = []
                for batch_index in range(int(official_logp.shape[0])):
                    probe_record = build_transition_record(
                        route="A11_direct_projection_policy",
                        policy_id=self.policy_id,
                        candidate_id=self.candidate_id,
                        map_index=self.map_index,
                        map_file=self.map_file,
                        map_metadata=self.map_metadata,
                        seed=self.seed,
                        call_index=self.call_index + batch_index,
                        n_agent=self.n_agent,
                        descriptor_prime=self.descriptor,
                        descriptor_prime_source=self.descriptor_source,
                        observation=observation,
                        official_logp=official_logp,
                        candidate_logp=proposal_logp,
                        residual_logp=legacy_projected_logp,
                        executed_logp=legacy_projected_logp,
                        executed_action_source="a11_legacy_projection_probe",
                        reward_components={},
                        batch_index=batch_index,
                    )
                    probe_record = _augment_projection_record(
                        probe_record,
                        top_k=self.safe_action_top_k,
                        logp_margin=self.safe_action_logp_margin,
                    )
                    contract = probe_record.get("a11_projection_contract") if isinstance(probe_record.get("a11_projection_contract"), dict) else {}
                    safe_set = [
                        int(idx)
                        for idx in (contract.get("official_safe_set_indices") if isinstance(contract.get("official_safe_set_indices"), list) else [])
                    ]
                    proposal_idx = contract.get("proposal_action_index")
                    legacy_projected_idx = contract.get("projected_action_index")
                    official_idx = contract.get("official_action_index")
                    chosen_idx = legacy_projected_idx
                    if safe_set and proposal_idx is not None:
                        proposal_idx = int(proposal_idx)
                        if proposal_idx in safe_set:
                            chosen_idx = proposal_idx
                        elif self.support_aware_mode == "semantic_nearest":
                            proposal_scores = proposal_logp[batch_index].detach().cpu()
                            official_scores = official_logp[batch_index].detach().cpu()
                            ranked = []
                            for idx in safe_set:
                                distance = _semantic_action_distance(probe_record, proposal_idx, int(idx))
                                ranked.append(
                                    (
                                        float(distance),
                                        -float(proposal_scores[int(idx)].item()),
                                        -float(official_scores[int(idx)].item()),
                                        int(idx),
                                    )
                                )
                            if ranked:
                                chosen_idx = sorted(ranked)[0][3]
                    if chosen_idx is None:
                        chosen_idx = int(official_idx) if official_idx is not None else int(official_logp[batch_index].argmax().item())
                    chosen_idx = int(chosen_idx)
                    support_actions.append(chosen_idx)
                    legacy_distance = _float(contract.get("projection_semantic_distance"))
                    support_distance = _semantic_action_distance(
                        probe_record,
                        int(proposal_idx) if proposal_idx is not None else None,
                        chosen_idx,
                    )
                    support_aware_by_batch[batch_index] = {
                        "enabled": True,
                        "mode": str(self.support_aware_mode),
                        "legacy_projected_action_index": legacy_projected_idx,
                        "support_aware_action_index": chosen_idx,
                        "legacy_projection_semantic_distance": float(legacy_distance),
                        "support_aware_semantic_distance": float(support_distance),
                        "semantic_distance_delta_vs_legacy": float(support_distance - legacy_distance),
                    }
                projected_logp = _one_hot_logp_like(self.torch, legacy_projected_logp, support_actions)
            executed_logp = projected_logp
            deference_by_batch: dict[int, dict[str, Any]] = {}
            deference_enabled = bool(self.defer_on_projection_distance or self.defer_on_proposal_outside_small_safe)
            if deference_enabled:
                executed_logp = projected_logp.clone()
                official_top1_logp = self.torch.full_like(projected_logp, -1.0e9)
                official_top1_logp.scatter_(1, official_logp.argmax(dim=1, keepdim=True), 0.0)
                for batch_index in range(int(official_logp.shape[0])):
                    probe_record = build_transition_record(
                        route="A11_direct_projection_policy",
                        policy_id=self.policy_id,
                        candidate_id=self.candidate_id,
                        map_index=self.map_index,
                        map_file=self.map_file,
                        map_metadata=self.map_metadata,
                        seed=self.seed,
                        call_index=self.call_index + batch_index,
                        n_agent=self.n_agent,
                        descriptor_prime=self.descriptor,
                        descriptor_prime_source=self.descriptor_source,
                        observation=observation,
                        official_logp=official_logp,
                        candidate_logp=proposal_logp,
                        residual_logp=projected_logp,
                        executed_logp=projected_logp,
                        executed_action_source="a11_direct_safe_set_projection_probe",
                        reward_components={},
                        batch_index=batch_index,
                    )
                    probe_record = _augment_projection_record(
                        probe_record,
                        top_k=self.safe_action_top_k,
                        logp_margin=self.safe_action_logp_margin,
                        support_aware=support_aware_by_batch.get(batch_index),
                    )
                    contract = probe_record.get("a11_projection_contract") if isinstance(probe_record.get("a11_projection_contract"), dict) else {}
                    safe_set = contract.get("official_safe_set_indices") if isinstance(contract.get("official_safe_set_indices"), list) else []
                    projection_distance = _float(contract.get("projection_semantic_distance"))
                    reasons: list[str] = []
                    if (
                        self.defer_on_projection_distance
                        and bool(contract.get("projected_from_proposal"))
                        and projection_distance > float(self.max_exec_projection_distance)
                    ):
                        reasons.append("projection_distance_gt_threshold")
                    if (
                        self.defer_on_proposal_outside_small_safe
                        and not bool(contract.get("proposal_in_safe_set"))
                        and len(safe_set) <= max(1, int(self.min_projectable_safe_set_size))
                    ):
                        reasons.append("proposal_outside_small_safe_set")
                    deferred = bool(reasons)
                    if deferred:
                        executed_logp[batch_index, :] = official_top1_logp[batch_index, :]
                    deference_by_batch[batch_index] = {
                        "deferred_to_official": deferred,
                        "deference_reasons": reasons,
                        "deference_thresholds": {
                            "defer_on_projection_distance": bool(self.defer_on_projection_distance),
                            "max_exec_projection_distance": float(self.max_exec_projection_distance),
                            "defer_on_proposal_outside_small_safe": bool(self.defer_on_proposal_outside_small_safe),
                            "min_projectable_safe_set_size": int(self.min_projectable_safe_set_size),
                        },
                    }
            for batch_index in range(int(official_logp.shape[0])):
                deference = deference_by_batch.get(batch_index, {})
                support_aware = support_aware_by_batch.get(batch_index, {"enabled": False, "mode": "legacy_projection"})
                executed_action_source = (
                    "a11b_deferred_to_official_top1"
                    if bool(deference.get("deferred_to_official"))
                    else ("a11c_support_aware_semantic_nearest" if self.support_aware_proposer else "a11_direct_safe_set_projection")
                )
                record = build_transition_record(
                    route="A11_direct_projection_policy",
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
                    residual_logp=projected_logp,
                    executed_logp=executed_logp,
                    executed_action_source=executed_action_source,
                    reward_components={
                        "collector_policy": 11.0,
                        "collector_action_mode_code": 11.0,
                        "safe_action_set_enabled": 1.0,
                        "safe_action_top_k": float(self.safe_action_top_k),
                        "safe_action_logp_margin": float(self.safe_action_logp_margin),
                        "a11c_support_aware_proposer": 1.0 if self.support_aware_proposer else 0.0,
                        "a11b_deference_enabled": 1.0 if deference_enabled else 0.0,
                        "a11b_deferred_to_official": 1.0 if bool(deference.get("deferred_to_official")) else 0.0,
                    },
                    batch_index=batch_index,
                )
                record = _augment_projection_record(
                    record,
                    top_k=self.safe_action_top_k,
                    logp_margin=self.safe_action_logp_margin,
                    deference=deference,
                    support_aware=support_aware,
                )
                errors = validate_transition_record(record)
                if errors:
                    self.validation_errors.extend(errors)
                self.transition_records.append(record)
                self.call_index += 1
            return executed_logp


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
                    route=f"A11_p0_{policy_label}",
                    policy_id=f"a11_p0_{policy_label}_{candidate_id}",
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
    a11 = {
        (int(row["map_index"]), int(row["seed"])): row
        for row in policy_rows.get("a11_direct_projection_policy", [])
    }
    rows: list[dict[str, Any]] = []
    for key in sorted(set(official) & set(a11)):
        off = official[key]["compact_metrics"]
        res = a11[key]["compact_metrics"]
        quality_off = 0.78 * _float(off.get("explored_rate")) + 0.18 * _float(off.get("success_rate")) - 0.04 * _float(off.get("mean_overlap_ratio"))
        quality_res = 0.78 * _float(res.get("explored_rate")) + 0.18 * _float(res.get("success_rate")) - 0.04 * _float(res.get("mean_overlap_ratio"))
        rows.append(
            {
                "map_index": key[0],
                "seed": key[1],
                "map_file": a11[key].get("map_file"),
                "quality_delta": quality_res - quality_off,
                "explored_rate_delta": _float(res.get("explored_rate")) - _float(off.get("explored_rate")),
                "success_rate_delta": _float(res.get("success_rate")) - _float(off.get("success_rate")),
                "overlap_ratio_delta": _float(res.get("mean_overlap_ratio")) - _float(off.get("mean_overlap_ratio")),
                "travel_dist_delta": _float(res.get("travel_dist")) - _float(off.get("travel_dist")),
            }
        )
    return rows


def _projection_summary(rows: list[dict[str, Any]], *, top_k: int, logp_margin: float) -> dict[str, Any]:
    safe_sizes: list[float] = []
    safe_exec: list[float] = []
    proposal_in_safe: list[float] = []
    proposal_projected: list[float] = []
    changed: list[float] = []
    proposal_changed: list[float] = []
    distances: list[float] = []
    legacy_distances: list[float] = []
    support_distances: list[float] = []
    support_distance_deltas: list[float] = []
    support_enabled: list[float] = []
    deferred: list[float] = []
    usable = 0
    for row in rows:
        _topk, safe, _gap = _official_safe_set(row, k=int(top_k), logp_margin=float(logp_margin))
        if not safe:
            continue
        usable += 1
        safe_sizes.append(float(len(safe)))
        contract = row.get("a11_projection_contract") if isinstance(row.get("a11_projection_contract"), dict) else {}
        safe_exec.append(1.0 if contract.get("executed_in_safe_set") else 0.0)
        proposal_in_safe.append(1.0 if contract.get("proposal_in_safe_set") else 0.0)
        proposal_projected.append(1.0 if contract.get("projected_from_proposal") else 0.0)
        changed.append(1.0 if contract.get("changed_vs_official") else 0.0)
        proposal_changed.append(1.0 if contract.get("proposal_changed_vs_official") else 0.0)
        distances.append(_float(contract.get("projection_semantic_distance")))
        support = contract.get("support_aware_proposer") if isinstance(contract.get("support_aware_proposer"), dict) else {}
        support_enabled.append(1.0 if support.get("enabled") else 0.0)
        legacy_distances.append(_float(support.get("legacy_projection_semantic_distance"), _float(contract.get("projection_semantic_distance"))))
        support_distances.append(_float(support.get("support_aware_semantic_distance"), _float(contract.get("projection_semantic_distance"))))
        support_distance_deltas.append(_float(support.get("semantic_distance_delta_vs_legacy")))
        deferred.append(1.0 if contract.get("deferred_to_official") else 0.0)
    return {
        "transition_count": len(rows),
        "usable_transition_count": int(usable),
        "mean_safe_set_size": _mean(safe_sizes),
        "executed_in_safe_set_rate": _mean(safe_exec),
        "proposal_in_safe_set_rate": _mean(proposal_in_safe),
        "proposal_projected_rate": _mean(proposal_projected),
        "executed_changed_vs_official_rate": _mean(changed),
        "proposal_changed_vs_official_rate": _mean(proposal_changed),
        "mean_projection_semantic_distance": _mean(distances),
        "max_projection_semantic_distance": max(distances) if distances else 0.0,
        "support_aware_enabled_rate": _mean(support_enabled),
        "mean_legacy_projection_semantic_distance": _mean(legacy_distances),
        "mean_support_aware_semantic_distance": _mean(support_distances),
        "mean_support_aware_distance_delta_vs_legacy": _mean(support_distance_deltas),
        "deferred_to_official_rate": _mean(deferred),
    }


def _pass_candidate(
    *,
    official_score: float,
    a11_score: float,
    aggregates: dict[str, dict[str, float]],
    projection_summary: dict[str, Any],
    per_map_deltas: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    official = aggregates["official_checkpoint"]
    a11 = aggregates["a11_direct_projection_policy"]
    min_per_map_explored_delta = min((_float(row.get("explored_rate_delta")) for row in per_map_deltas), default=0.0)
    checks = {
        "score_delta": a11_score - official_score >= float(args.min_score_delta),
        "quality_delta": _float(a11.get("mean_policy_score")) - _float(official.get("mean_policy_score")) >= float(args.min_quality_delta),
        "explored_delta": _float(a11.get("mean_explored_rate")) - _float(official.get("mean_explored_rate")) >= float(args.min_explored_delta),
        "success_delta": _float(a11.get("mean_success_rate")) - _float(official.get("mean_success_rate")) >= float(args.min_success_delta),
        "overlap_delta": _float(a11.get("mean_overlap_ratio")) - _float(official.get("mean_overlap_ratio")) <= float(args.max_overlap_delta),
        "safe_exec": _float(projection_summary.get("executed_in_safe_set_rate")) >= float(args.min_safe_exec_rate),
        "proposal_signal": _float(projection_summary.get("proposal_changed_vs_official_rate")) >= float(args.min_proposal_changed_rate),
        "executed_changed": _float(projection_summary.get("executed_changed_vs_official_rate")) >= float(args.min_changed_rate),
        "projection_distance": _float(projection_summary.get("mean_projection_semantic_distance")) <= float(args.max_mean_projection_distance),
        "support_aware_distance_not_worse": (
            True
            if not bool(getattr(args, "support_aware_proposer", False))
            else _float(projection_summary.get("mean_support_aware_distance_delta_vs_legacy")) <= float(args.max_mean_support_distance_delta)
        ),
        "per_map_explored_regression": min_per_map_explored_delta >= -float(args.max_per_map_explored_regression),
    }
    return {
        "checks": checks,
        "pass": all(checks.values()),
        "min_per_map_explored_delta": float(min_per_map_explored_delta),
    }


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# MARVEL A11 Direct-Proposal Safe-Set Projection P0 Runner",
        "",
        f"OK: `{payload.get('ok')}`",
        f"Decision: `{payload.get('decision')}`",
        f"Selected count: `{payload.get('selected_count')}`",
        f"Official scale-up allowed: `{payload.get('official_scaleup_allowed')}`",
        f"Source run: `{payload.get('source_run')}`",
        f"Safe-action top-k: `{(payload.get('safe_action_contract') or {}).get('top_k')}`",
        f"Safe-action margin: `{(payload.get('safe_action_contract') or {}).get('logp_margin')}`",
        "",
        "## Summary",
        "",
        "| Candidate | Pass | Score delta | Quality delta | Explored delta | Overlap delta | Travel delta | Safe exec | Proposal in safe | Projected | Changed | Proj dist | Support delta | Defer | Min map explored |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload.get("candidate_reports", []):
        deltas = row.get("deltas", {})
        proj = row.get("projection_summary", {})
        gate = row.get("gate", {})
        lines.append(
            "| {candidate} | {passed} | {score:.4f} | {quality:.4f} | {explored:.4f} | {overlap:.4f} | {travel:.4f} | {safe_exec:.4f} | {proposal_safe:.4f} | {projected:.4f} | {changed:.4f} | {dist:.4f} | {support_delta:.4f} | {defer:.4f} | {min_map:.4f} |".format(
                candidate=row.get("candidate_id"),
                passed=row.get("pass_filter"),
                score=_float(deltas.get("score_delta")),
                quality=_float(deltas.get("quality_delta")),
                explored=_float(deltas.get("explored_rate_delta")),
                overlap=_float(deltas.get("overlap_ratio_delta")),
                travel=_float(deltas.get("travel_dist_delta")),
                safe_exec=_float(proj.get("executed_in_safe_set_rate")),
                proposal_safe=_float(proj.get("proposal_in_safe_set_rate")),
                projected=_float(proj.get("proposal_projected_rate")),
                changed=_float(proj.get("executed_changed_vs_official_rate")),
                dist=_float(proj.get("mean_projection_semantic_distance")),
                support_delta=_float(proj.get("mean_support_aware_distance_delta_vs_legacy")),
                defer=_float(proj.get("deferred_to_official_rate")),
                min_map=_float(gate.get("min_per_map_explored_delta")),
            )
        )
    lines.extend(["", "## Gate Thresholds", "", "```text"])
    for key, value in payload.get("thresholds", {}).items():
        lines.append(f"{key} = {value}")
    lines.extend(["```", "", "## Boundary", "", str(payload.get("boundary", "")), ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", default="results/patch358_marvel_direct_executor_gate4_b120_full_mdqd_b120_s7")
    parser.add_argument("--marvel-root", default="external/public_benchmarks/MARVEL")
    parser.add_argument("--output-dir", default="paper_notes/abc_exec_20260626_a11_direct_projection_p0_runner_m2")
    parser.add_argument("--candidate-id", nargs="*", default=None)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument(
        "--selection",
        choices=["quality", "coverage", "marvel_proxy", "balanced", "official_proxy_diverse"],
        default="official_proxy_diverse",
    )
    parser.add_argument("--eval-map-indices", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--seed-mode", choices=["fresh", "same_seed_from_dir"], default="fresh")
    parser.add_argument("--seed-source-dir", default="paper_notes/abc_exec_20260626_a9_p0_repair_smoke_m10_s32_margin6")
    parser.add_argument("--seed", type=int, default=260711)
    parser.add_argument("--max-episode-step", type=int, default=32)
    parser.add_argument("--num-sim-steps", type=int, default=2)
    parser.add_argument("--descriptor-target-mode", choices=["official_proxy", "local"], default="official_proxy")
    parser.add_argument("--safe-action-top-k", type=int, default=5)
    parser.add_argument("--safe-action-logp-margin", type=float, default=6.0)
    parser.add_argument(
        "--support-aware-proposer",
        action="store_true",
        help="A11c repair: choose within the official safe-set by semantic distance to the direct proposal.",
    )
    parser.add_argument(
        "--support-aware-mode",
        choices=["semantic_nearest"],
        default="semantic_nearest",
    )
    parser.add_argument("--defer-on-projection-distance", action="store_true")
    parser.add_argument("--max-exec-projection-distance", type=float, default=1.0)
    parser.add_argument("--defer-on-proposal-outside-small-safe", action="store_true")
    parser.add_argument("--min-projectable-safe-set-size", type=int, default=1)
    parser.add_argument("--eval-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--save-gifs", action="store_true")
    parser.add_argument("--min-score-delta", type=float, default=0.0)
    parser.add_argument("--min-quality-delta", type=float, default=0.0)
    parser.add_argument("--min-explored-delta", type=float, default=0.0)
    parser.add_argument("--min-success-delta", type=float, default=0.0)
    parser.add_argument("--max-overlap-delta", type=float, default=0.02)
    parser.add_argument("--min-safe-exec-rate", type=float, default=0.99)
    parser.add_argument("--min-proposal-changed-rate", type=float, default=0.20)
    parser.add_argument("--min-changed-rate", type=float, default=0.20)
    parser.add_argument("--max-mean-projection-distance", type=float, default=0.45)
    parser.add_argument("--max-mean-support-distance-delta", type=float, default=0.0)
    parser.add_argument("--max-per-map-explored-regression", type=float, default=0.05)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    source_run = _resolve(args.source_run)
    marvel_root = _resolve(args.marvel_root)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "ok": False,
        "source_run": str(source_run),
        "marvel_root": str(marvel_root),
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
        selected_records = _select_candidate_records(
            source_run=source_run,
            top_k=int(args.top_k),
            selection=str(args.selection),
            candidate_ids=[str(x) for x in (args.candidate_id or [])],
        )
        if not selected_records:
            raise RuntimeError("no candidate records selected for A11 direct projection runner")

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
        all_episode_records: list[dict[str, Any]] = []
        all_transition_records: list[dict[str, Any]] = []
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
            a11_policy = DescriptorDirectProjectionRecorder(
                torch=torch,
                official_policy=projection_official,
                proposal_policy=proposal_policy,
                descriptor=descriptor,
                policy_id=f"a11_direct_projection_policy_{cid}",
                candidate_id=cid,
                n_agent=int(params["n_agent"]),
                descriptor_source=str(args.descriptor_target_mode),
                safe_action_top_k=int(args.safe_action_top_k),
                safe_action_logp_margin=float(args.safe_action_logp_margin),
                support_aware_proposer=bool(args.support_aware_proposer),
                support_aware_mode=str(args.support_aware_mode),
                defer_on_projection_distance=bool(args.defer_on_projection_distance),
                max_exec_projection_distance=float(args.max_exec_projection_distance),
                defer_on_proposal_outside_small_safe=bool(args.defer_on_proposal_outside_small_safe),
                min_projectable_safe_set_size=int(args.min_projectable_safe_set_size),
            ).to(device)
            a11_policy.eval()

            if str(args.seed_mode) == "same_seed_from_dir":
                seed_source_dir = _resolve(args.seed_source_dir)
                seeds_by_map = _seed_map_from_episode_file(seed_source_dir, cid)
                missing = [int(x) for x in eval_maps if int(x) not in seeds_by_map]
                if missing:
                    raise RuntimeError(f"same_seed_from_dir requested but seeds are missing for maps {missing}")
            else:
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
            a11_rows = _run_worker_rows_fixed_seeds(
                torch=torch,
                np=np,
                tw=tw,
                tp=tp,
                policy=a11_policy,
                policy_label="a11_direct_projection_policy",
                params=params,
                map_indices=eval_maps,
                map_order=map_order,
                map_metadata_by_file=map_metadata_by_file,
                episode_seeds_by_map=seeds_by_map,
                device=device,
                save_gifs=bool(args.save_gifs),
            )

            all_transition_records.extend(a11_policy.transition_records)
            all_validation_errors.extend(a11_policy.validation_errors)
            if a11_policy.validation_errors:
                raise RuntimeError(f"A11 replay validation failed: {sorted(set(a11_policy.validation_errors))[:12]}")

            policy_rows = {
                "official_checkpoint": official_rows,
                "a11_direct_projection_policy": a11_rows,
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
            a11_score = _policy_score(aggregates["a11_direct_projection_policy"])
            per_map_deltas = _delta_rows(policy_rows)
            projection_summary = _projection_summary(
                a11_policy.transition_records,
                top_k=int(args.safe_action_top_k),
                logp_margin=float(args.safe_action_logp_margin),
            )
            pass_report = _pass_candidate(
                official_score=official_score,
                a11_score=a11_score,
                aggregates=aggregates,
                projection_summary=projection_summary,
                per_map_deltas=per_map_deltas,
                args=args,
            )
            deltas = {
                "score_delta": a11_score - official_score,
                "quality_delta": _float(aggregates["a11_direct_projection_policy"].get("mean_policy_score")) - _float(aggregates["official_checkpoint"].get("mean_policy_score")),
                "explored_rate_delta": _float(aggregates["a11_direct_projection_policy"].get("mean_explored_rate")) - _float(aggregates["official_checkpoint"].get("mean_explored_rate")),
                "success_rate_delta": _float(aggregates["a11_direct_projection_policy"].get("mean_success_rate")) - _float(aggregates["official_checkpoint"].get("mean_success_rate")),
                "overlap_ratio_delta": _float(aggregates["a11_direct_projection_policy"].get("mean_overlap_ratio")) - _float(aggregates["official_checkpoint"].get("mean_overlap_ratio")),
                "travel_dist_delta": _float(aggregates["a11_direct_projection_policy"].get("mean_travel_dist")) - _float(aggregates["official_checkpoint"].get("mean_travel_dist")),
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
                    "projection_summary": projection_summary,
                    "gate": pass_report,
                    "pass_filter": bool(pass_report["pass"]),
                    "per_map_deltas": per_map_deltas,
                    "policy_rows": policy_rows,
                }
            )

        transition_path = output_dir / "marvel_a11_direct_projection_p0_runner_transitions.jsonl"
        episode_path = output_dir / "marvel_a11_direct_projection_p0_runner_episodes.jsonl"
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
                    "seed_mode": str(args.seed_mode),
                    "seed_source_dir": str(_resolve(args.seed_source_dir)) if args.seed_mode == "same_seed_from_dir" else None,
                    "seed": int(args.seed),
                    "max_episode_step": int(args.max_episode_step),
                    "num_sim_steps": int(args.num_sim_steps),
                    "eval_device": str(device),
                    "support_aware_proposer": bool(args.support_aware_proposer),
                    "support_aware_mode": str(args.support_aware_mode),
                    "defer_on_projection_distance": bool(args.defer_on_projection_distance),
                    "max_exec_projection_distance": float(args.max_exec_projection_distance),
                },
                "descriptor_target_contract": {
                    "mode": str(args.descriptor_target_mode),
                    "names": list(OFFICIAL_DESCRIPTOR_NAMES),
                    "boundary": "A11 consumes desc_prime in an official action-space proposer. It is a hand-coded diagnostic proposer, not learned SAC.",
                },
                "safe_action_contract": {
                    "mode": "official_topk_margin",
                    "top_k": int(args.safe_action_top_k),
                    "logp_margin": float(args.safe_action_logp_margin),
                    "contract": SAFE_ACTION_SET_CONTRACT,
                    "boundary": "Constrains A11 proposal execution to official top-k/margin support. This is not a formal safety certificate.",
                },
                "support_aware_proposer_contract": {
                    "enabled": bool(args.support_aware_proposer),
                    "mode": str(args.support_aware_mode),
                    "boundary": (
                        "A11c is a no-training repair. It keeps the direct descriptor proposer but, when the global proposal is outside "
                        "official support, executes the safe-set action with minimum stored waypoint-heading semantic distance to that proposal. "
                        "This repairs action-space mismatch only; it is still not a rollout safety certificate."
                    ),
                },
                "deference_contract": {
                    "defer_on_projection_distance": bool(args.defer_on_projection_distance),
                    "max_exec_projection_distance": float(args.max_exec_projection_distance),
                    "defer_on_proposal_outside_small_safe": bool(args.defer_on_proposal_outside_small_safe),
                    "min_projectable_safe_set_size": int(args.min_projectable_safe_set_size),
                    "boundary": "Optional A11b diagnostic fallback to official top-1; disabled unless explicitly requested.",
                },
                "direct_projection_contract": {
                    "schema": "a11_desc_prime_to_direct_proposal_to_safe_set_projection",
                    "local_direct_executor_reuse_boundary": (
                        "The local direct executor in envs/public_adapters/marvel_adapter.py is continuous/proxy. "
                        "A11 ports its descriptor geometry into official discrete waypoint-heading logits instead of injecting that proxy function directly."
                    ),
                },
                "thresholds": {
                    "min_score_delta": float(args.min_score_delta),
                    "min_quality_delta": float(args.min_quality_delta),
                    "min_explored_delta": float(args.min_explored_delta),
                    "min_success_delta": float(args.min_success_delta),
                    "max_overlap_delta": float(args.max_overlap_delta),
                    "min_safe_exec_rate": float(args.min_safe_exec_rate),
                    "min_proposal_changed_rate": float(args.min_proposal_changed_rate),
                    "min_changed_rate": float(args.min_changed_rate),
                    "max_mean_projection_distance": float(args.max_mean_projection_distance),
                    "max_mean_support_distance_delta": float(args.max_mean_support_distance_delta),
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
                "decision": "a11_direct_projection_p0_runner_passed_for_review" if selected else "a11_direct_projection_p0_runner_failed",
                "boundary": (
                    "Fresh A11 direct-proposal safe-set projection runner. This is a diagnostic bridge, "
                    "not learned SAC, not paper-scale MARVEL success, and does not authorize b80/b120/b160 or 10-seed tables."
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
                "decision": "a11_direct_projection_p0_runner_error",
            }
        )
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_path

    json_path = output_dir / "marvel_a11_direct_projection_p0_runner.json"
    md_path = output_dir / "marvel_a11_direct_projection_p0_runner.md"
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
