"""A10c matched-intervention label collector for MARVEL consequence risk.

This is the next legal A10 step after A10/A10b failed calibration.  It does not
claim exact state-level counterfactual replay.  Instead, it collects matched
episode interventions under the same map, seed, and desc_prime:

    official top-1 policy
    A11c support-aware direct proposer
    official safe-set rank-2 / rank-3 / ... policies

The output is a paired consequence-label dataset for future A10 risk-critic
calibration.  It never authorizes an online guard, scale-up, or paper claim.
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
from method.marvel_descriptor_replay import build_episode_record, write_jsonl as write_replay_jsonl
from method.marvel_official_contract import OFFICIAL_DESCRIPTOR_NAMES
from method.marvel_official_contract import official_cell_id as official_descriptor_cell_id
from method.marvel_safe_action_set import official_top1_gap, official_topk_safe_action_mask
from scripts.run_marvel_a11_direct_projection_p0_runner import (
    DescriptorDirectProjectionRecorder,
    _delta_rows,
    _projection_summary,
    _select_candidate_records,
    make_descriptor_direct_proposal_policy_class,
)
from scripts.run_marvel_descriptor_residual_policy_smoke import (
    _aggregate,
    _descriptor_from_record,
    _load_a8_map_metadata,
    _policy_score,
    _record_selection_score,
    _run_worker_rows_fixed_seeds,
    marvel_official_benchmark_params,
)
from scripts.run_marvel_official_smoke import _jsonable


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_a10c_matched_intervention_labels_v1"


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def _float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _mean(values: list[float]) -> float:
    return float(mean(values)) if values else 0.0


def _one_hot_logp_like(torch: Any, reference_logp: Any, action_indices: Any) -> Any:
    out = torch.full_like(reference_logp, -1.0e9)
    out.scatter_(1, action_indices.reshape(-1, 1), 0.0)
    return out


def _ranked_safe_indices(torch: Any, official_logp: Any, safe_mask: Any, rank_one_indexed: int) -> tuple[Any, Any]:
    safe_scores = official_logp.masked_fill(~safe_mask, -1.0e9)
    sorted_values, sorted_indices = torch.sort(safe_scores, dim=1, descending=True)
    counts = safe_mask.long().sum(dim=1).clamp(min=1)
    requested = torch.full_like(counts, max(0, int(rank_one_indexed) - 1))
    chosen_rank = torch.minimum(requested, counts - 1)
    chosen = sorted_indices.gather(1, chosen_rank.reshape(-1, 1)).squeeze(1)
    return chosen, chosen_rank


class SafeSetRankInterventionRecorder:
    """Policy wrapper that always executes a chosen rank in the official safe-set."""

    def __init__(
        self,
        *,
        torch: Any,
        official_policy: Any,
        rank: int,
        safe_action_top_k: int,
        safe_action_logp_margin: float,
        policy_id: str,
        candidate_id: str,
        descriptor: list[float],
    ):
        super().__init__()
        self.torch = torch
        self.official_policy = official_policy
        self.rank = int(rank)
        self.safe_action_top_k = int(safe_action_top_k)
        self.safe_action_logp_margin = float(safe_action_logp_margin)
        self.policy_id = str(policy_id)
        self.candidate_id = str(candidate_id)
        self.descriptor = [float(x) for x in descriptor[:4]]
        self.transition_records: list[dict[str, Any]] = []
        self.map_index: int | None = None
        self.map_file: str | None = None
        self.seed: int | None = None
        self.call_index = 0

    def to(self, device: Any) -> "SafeSetRankInterventionRecorder":
        self.official_policy.to(device)
        return self

    def eval(self) -> "SafeSetRankInterventionRecorder":
        self.official_policy.eval()
        return self

    def set_episode_context(self, *, map_index: int, map_file: str, seed: int, map_metadata: dict[str, Any] | None = None) -> None:
        del map_metadata
        self.map_index = int(map_index)
        self.map_file = str(map_file)
        self.seed = int(seed)
        self.call_index = 0

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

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
        official_logp = self.official_policy(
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
        safe_mask = official_topk_safe_action_mask(
            self.torch,
            official_logp,
            top_k=self.safe_action_top_k,
            logp_margin=self.safe_action_logp_margin,
        )
        chosen, chosen_rank = _ranked_safe_indices(self.torch, official_logp, safe_mask, self.rank)
        executed_logp = _one_hot_logp_like(self.torch, official_logp, chosen)

        official_top = official_logp.argmax(dim=1)
        gap = official_top1_gap(self.torch, official_logp)
        safe_count = safe_mask.long().sum(dim=1)
        batch = int(official_logp.shape[0])
        official_cpu = official_logp.detach().cpu()
        chosen_cpu = chosen.detach().cpu()
        official_top_cpu = official_top.detach().cpu()
        gap_cpu = gap.detach().cpu()
        safe_count_cpu = safe_count.detach().cpu()
        rank_cpu = chosen_rank.detach().cpu()
        for row_index in range(batch):
            selected = int(chosen_cpu[row_index].item())
            official = int(official_top_cpu[row_index].item())
            selected_logp = float(official_cpu[row_index, selected].item())
            official_logp_top = float(official_cpu[row_index, official].item())
            self.transition_records.append(
                {
                    "schema": "md_qd_swarm_marvel_a10c_safe_rank_transition_v1",
                    "route": f"A10c_safe_set_rank_{self.rank}",
                    "policy_id": self.policy_id,
                    "candidate_id": self.candidate_id,
                    "map_index": self.map_index,
                    "map_file": self.map_file,
                    "seed": self.seed,
                    "call_index": int(self.call_index),
                    "agent_id": int(row_index),
                    "descriptor_prime": list(self.descriptor),
                    "safe_action_top_k": int(self.safe_action_top_k),
                    "safe_action_logp_margin": float(self.safe_action_logp_margin),
                    "requested_rank": int(self.rank),
                    "executed_rank_zero_indexed": int(rank_cpu[row_index].item()),
                    "safe_set_size": int(safe_count_cpu[row_index].item()),
                    "official_gap": float(gap_cpu[row_index].item()),
                    "official_action_index": official,
                    "executed_action_index": selected,
                    "changed_vs_official": bool(selected != official),
                    "executed_rel_logp_vs_official": float(selected_logp - official_logp_top),
                    "action_contract": {
                        "official_action_index": official,
                        "executed_action_index": selected,
                        "candidate_action_index": selected,
                        "valid_action_count": int((official_cpu[row_index] > -1.0e7).sum().item()),
                    },
                }
            )
            self.call_index += 1
        return executed_logp


def _episode_rows_for_policies(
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
                    route=f"A10c_{policy_label}",
                    policy_id=f"a10c_{policy_label}_{candidate_id}",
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


def _paired_deltas(policy_rows: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    official = {
        (int(row["map_index"]), int(row["seed"])): row
        for row in policy_rows.get("official_checkpoint", [])
    }
    out: list[dict[str, Any]] = []
    for policy_label, rows in policy_rows.items():
        if policy_label == "official_checkpoint":
            continue
        current = {(int(row["map_index"]), int(row["seed"])): row for row in rows}
        for key in sorted(set(official) & set(current)):
            off = official[key]["compact_metrics"]
            cand = current[key]["compact_metrics"]
            out.append(
                {
                    "policy": policy_label,
                    "map_index": key[0],
                    "seed": key[1],
                    "map_file": current[key].get("map_file"),
                    "quality_delta": _policy_score(cand) - _policy_score(off),
                    "explored_rate_delta": _float(cand.get("explored_rate")) - _float(off.get("explored_rate")),
                    "success_rate_delta": _float(cand.get("success_rate")) - _float(off.get("success_rate")),
                    "overlap_ratio_delta": _float(cand.get("mean_overlap_ratio")) - _float(off.get("mean_overlap_ratio")),
                    "travel_dist_delta": _float(cand.get("travel_dist")) - _float(off.get("travel_dist")),
                    "failure_label": int(
                        (_float(cand.get("explored_rate")) - _float(off.get("explored_rate"))) < -0.05
                        or (_float(cand.get("mean_overlap_ratio")) - _float(off.get("mean_overlap_ratio"))) > 0.05
                    ),
                }
            )
    return out


def _aggregate_policy_deltas(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for policy in sorted({str(row["policy"]) for row in rows}):
        subset = [row for row in rows if str(row["policy"]) == policy]
        out[policy] = {
            "count": float(len(subset)),
            "failure_count": float(sum(int(row.get("failure_label", 0)) for row in subset)),
            "mean_quality_delta": _mean([_float(row.get("quality_delta")) for row in subset]),
            "mean_explored_rate_delta": _mean([_float(row.get("explored_rate_delta")) for row in subset]),
            "mean_overlap_ratio_delta": _mean([_float(row.get("overlap_ratio_delta")) for row in subset]),
            "mean_travel_dist_delta": _mean([_float(row.get("travel_dist_delta")) for row in subset]),
            "min_explored_rate_delta": min([_float(row.get("explored_rate_delta")) for row in subset], default=0.0),
        }
    return out


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# MARVEL A10c Matched-Intervention Labels",
        "",
        f"Schema: `{payload.get('schema')}`",
        f"OK: `{payload.get('ok')}`",
        f"Decision: `{payload.get('decision')}`",
        f"Official scale-up allowed: `{payload.get('official_scaleup_allowed')}`",
        f"Online gate authorized: `{payload.get('online_gate_authorized')}`",
        "",
        "## Boundary",
        "",
        "This is an A10 label-collection diagnostic. It is not state-level counterfactual replay, not an online guard, and not a P0 pass.",
        "",
        "## Intervention Summary",
        "",
        "| Policy | Count | Failures | Mean quality d | Mean explored d | Mean overlap d | Mean travel d | Min explored d |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for policy, row in (payload.get("policy_delta_summary") or {}).items():
        lines.append(
            "| {policy} | {count:.0f} | {failures:.0f} | {quality:.4f} | {explored:.4f} | {overlap:.4f} | {travel:.4f} | {min_exp:.4f} |".format(
                policy=policy,
                count=_float(row.get("count")),
                failures=_float(row.get("failure_count")),
                quality=_float(row.get("mean_quality_delta")),
                explored=_float(row.get("mean_explored_rate_delta")),
                overlap=_float(row.get("mean_overlap_ratio_delta")),
                travel=_float(row.get("mean_travel_dist_delta")),
                min_exp=_float(row.get("min_explored_rate_delta")),
            )
        )
    lines.extend(
        [
            "",
            "## Next Use",
            "",
            "Use these paired labels only to design the next A10 risk critic. A deployable guard still requires held-out calibration.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", default="results/patch358_marvel_direct_executor_gate4_b120_full_mdqd_b120_s7")
    parser.add_argument("--marvel-root", default="external/public_benchmarks/MARVEL")
    parser.add_argument("--output-dir", default="paper_notes/abc_exec_20260626_a10c_matched_intervention_smoke")
    parser.add_argument("--candidate-id", nargs="*", default=["g005_0001_147829e062"])
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument(
        "--selection",
        choices=["quality", "coverage", "marvel_proxy", "balanced", "official_proxy_diverse"],
        default="official_proxy_diverse",
    )
    parser.add_argument("--eval-map-indices", nargs="+", type=int, default=[6, 11, 21])
    parser.add_argument("--seed", type=int, default=260711)
    parser.add_argument("--max-episode-step", type=int, default=32)
    parser.add_argument("--num-sim-steps", type=int, default=2)
    parser.add_argument("--descriptor-target-mode", choices=["official_proxy", "local"], default="official_proxy")
    parser.add_argument("--safe-action-top-k", type=int, default=5)
    parser.add_argument("--safe-action-logp-margin", type=float, default=6.0)
    parser.add_argument("--safe-set-ranks", nargs="+", type=int, default=[2, 3, 4])
    parser.add_argument("--eval-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--save-gifs", action="store_true")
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
        "online_gate_authorized": False,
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
            raise RuntimeError("no candidate records selected for A10c matched intervention")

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

        params = marvel_official_benchmark_params(
            max_episode_step=int(args.max_episode_step),
            num_sim_steps=int(args.num_sim_steps),
        )
        proposal_policy_cls = make_descriptor_direct_proposal_policy_class(torch)
        all_episode_records: list[dict[str, Any]] = []
        all_transition_records: list[dict[str, Any]] = []
        candidate_reports: list[dict[str, Any]] = []
        start = time.time()

        for candidate_index, record in enumerate(selected_records):
            cid = str(record["candidate_id"])
            values = dict(record.get("values") or {})
            descriptor = _descriptor_from_record(record, str(args.descriptor_target_mode))
            seeds_by_map = {
                int(map_index): int(args.seed) + int(map_index) * 1009 + 97 * int(candidate_index)
                for map_index in eval_maps
            }

            official_eval = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
            official_eval.load_state_dict(checkpoint["policy_model"])
            official_eval.eval()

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

            proposal_official = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
            proposal_official.load_state_dict(checkpoint["policy_model"])
            proposal_official.eval()
            proposal_policy = proposal_policy_cls(descriptor, values, cid).to(device)
            proposal_policy.eval()
            a11c_policy = DescriptorDirectProjectionRecorder(
                torch=torch,
                official_policy=proposal_official,
                proposal_policy=proposal_policy,
                descriptor=descriptor,
                policy_id=f"a10c_a11c_support_aware_{cid}",
                candidate_id=cid,
                n_agent=int(params["n_agent"]),
                descriptor_source=str(args.descriptor_target_mode),
                safe_action_top_k=int(args.safe_action_top_k),
                safe_action_logp_margin=float(args.safe_action_logp_margin),
                support_aware_proposer=True,
                support_aware_mode="semantic_nearest",
                defer_on_projection_distance=False,
                max_exec_projection_distance=1.0,
                defer_on_proposal_outside_small_safe=False,
                min_projectable_safe_set_size=1,
            ).to(device)
            a11c_policy.eval()
            a11c_rows = _run_worker_rows_fixed_seeds(
                torch=torch,
                np=np,
                tw=tw,
                tp=tp,
                policy=a11c_policy,
                policy_label="a11c_support_aware",
                params=params,
                map_indices=eval_maps,
                map_order=map_order,
                map_metadata_by_file=map_metadata_by_file,
                episode_seeds_by_map=seeds_by_map,
                device=device,
                save_gifs=bool(args.save_gifs),
            )
            all_transition_records.extend(a11c_policy.transition_records)

            policy_rows: dict[str, list[dict[str, Any]]] = {
                "official_checkpoint": official_rows,
                "a11c_support_aware": a11c_rows,
            }
            rank_summaries: dict[str, Any] = {}
            for rank in [int(x) for x in args.safe_set_ranks]:
                rank_official = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
                rank_official.load_state_dict(checkpoint["policy_model"])
                rank_official.eval()
                rank_policy = SafeSetRankInterventionRecorder(
                    torch=torch,
                    official_policy=rank_official,
                    rank=int(rank),
                    safe_action_top_k=int(args.safe_action_top_k),
                    safe_action_logp_margin=float(args.safe_action_logp_margin),
                    policy_id=f"a10c_safe_set_rank_{rank}_{cid}",
                    candidate_id=cid,
                    descriptor=descriptor,
                ).to(device)
                rank_policy.eval()
                label = f"safe_set_rank_{rank}"
                rank_rows = _run_worker_rows_fixed_seeds(
                    torch=torch,
                    np=np,
                    tw=tw,
                    tp=tp,
                    policy=rank_policy,
                    policy_label=label,
                    params=params,
                    map_indices=eval_maps,
                    map_order=map_order,
                    map_metadata_by_file=map_metadata_by_file,
                    episode_seeds_by_map=seeds_by_map,
                    device=device,
                    save_gifs=bool(args.save_gifs),
                )
                policy_rows[label] = rank_rows
                all_transition_records.extend(rank_policy.transition_records)
                rank_summaries[label] = {
                    "transition_count": len(rank_policy.transition_records),
                    "changed_vs_official_rate": _mean([1.0 if row.get("changed_vs_official") else 0.0 for row in rank_policy.transition_records]),
                    "mean_safe_set_size": _mean([_float(row.get("safe_set_size")) for row in rank_policy.transition_records]),
                    "mean_executed_rel_logp": _mean([_float(row.get("executed_rel_logp_vs_official")) for row in rank_policy.transition_records]),
                }

            paired = _paired_deltas(policy_rows)
            aggregates = {label: _aggregate(rows) for label, rows in policy_rows.items()}
            candidate_reports.append(
                {
                    "candidate_id": cid,
                    "source_quality": float(record.get("quality", 0.0)),
                    "selection_score": _record_selection_score(record, str(args.selection)),
                    "descriptor_prime": descriptor,
                    "descriptor_prime_cell": official_descriptor_cell_id(tuple(float(x) for x in descriptor[:4])),
                    "official_params": params,
                    "policy_aggregates": aggregates,
                    "paired_deltas": paired,
                    "a11c_projection_summary": _projection_summary(
                        a11c_policy.transition_records,
                        top_k=int(args.safe_action_top_k),
                        logp_margin=float(args.safe_action_logp_margin),
                    ),
                    "rank_summaries": rank_summaries,
                }
            )
            all_episode_records.extend(
                _episode_rows_for_policies(
                    policy_rows=policy_rows,
                    candidate_id=cid,
                    descriptor=descriptor,
                    descriptor_source=str(args.descriptor_target_mode),
                    source_quality=float(record.get("quality", 0.0)),
                )
            )

        paired_rows = [row for report in candidate_reports for row in report.get("paired_deltas", [])]
        payload.update(
            {
                "ok": True,
                "decision": "a10c_matched_intervention_labels_collected_not_deployable",
                "elapsed_s": time.time() - start,
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_episode": int(checkpoint.get("episode", -1)),
                "config": {
                    "eval_map_indices": eval_maps,
                    "seed": int(args.seed),
                    "max_episode_step": int(args.max_episode_step),
                    "num_sim_steps": int(args.num_sim_steps),
                    "safe_action_top_k": int(args.safe_action_top_k),
                    "safe_action_logp_margin": float(args.safe_action_logp_margin),
                    "safe_set_ranks": [int(x) for x in args.safe_set_ranks],
                    "eval_device": str(device),
                },
                "descriptor_target_contract": {
                    "mode": str(args.descriptor_target_mode),
                    "names": list(OFFICIAL_DESCRIPTOR_NAMES),
                },
                "candidate_reports": candidate_reports,
                "policy_delta_summary": _aggregate_policy_deltas(paired_rows),
                "paired_label_count": len(paired_rows),
                "transition_count": len(all_transition_records),
                "episode_count": len(all_episode_records),
                "boundary": (
                    "A10c collects matched episode-level interventions only. It is not exact "
                    "state replay, not calibrated risk, and not an online guard."
                ),
            }
        )
        write_replay_jsonl(output_dir / "marvel_a10c_matched_intervention_transitions.jsonl", all_transition_records)
        write_replay_jsonl(output_dir / "marvel_a10c_matched_intervention_episodes.jsonl", all_episode_records)
        write_json(output_dir / "marvel_a10c_matched_intervention_labels.json", payload)
        _write_markdown(output_dir / "marvel_a10c_matched_intervention_labels.md", payload)
        print(
            json.dumps(
                {
                    "ok": True,
                    "decision": payload["decision"],
                    "output_dir": str(output_dir),
                    "paired_label_count": len(paired_rows),
                    "transition_count": len(all_transition_records),
                },
                ensure_ascii=False,
            )
        )
        return 0
    except Exception as exc:
        payload.update(
            {
                "ok": False,
                "decision": "a10c_matched_intervention_failed",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )
        write_json(output_dir / "marvel_a10c_matched_intervention_labels.json", payload)
        _write_markdown(output_dir / "marvel_a10c_matched_intervention_labels.md", payload)
        print(json.dumps({"ok": False, "decision": payload["decision"], "error": str(exc)}, ensure_ascii=False))
        return 1
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_path


if __name__ == "__main__":
    raise SystemExit(main())
