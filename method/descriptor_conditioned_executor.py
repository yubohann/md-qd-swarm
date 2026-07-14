"""Descriptor-target side channel for Route B executors.

This module implements the minimum engineering bridge between a realized
archive and a descriptor-conditioned executor route.  It does not claim a
trained DCRL/MAPPO/GNN executor.  Instead, it makes the archive target explicit
as `desc_prime`, logs whether the low-level policy consumes that target, and
provides bounded S4 goal-residual parameters that existing hover-PD runners can
use safely.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mdqd.io import read_json, write_json
from method.adapter_contract import BudgetSpec, CandidateRecord, DescriptorTarget


S4_DESCRIPTOR_ID = "patch336_s4_scale_aware_8x8_frozen"
S4_AXES = ("z_span_tail_mean_m", "mean_pairwise_distance_tail_3d_m")


@dataclass(frozen=True)
class S4TargetCell:
    z_index: int
    pair3d_index: int
    z_center_m: float
    pair3d_center_m: float

    @property
    def cell_id(self) -> str:
        return f"z{self.z_index}_pair3d{self.pair3d_index}"

    def to_descriptor_target(
        self,
        *,
        source: str,
        policy_input_contains_descriptor_target: bool = False,
        details: dict[str, Any] | None = None,
    ) -> DescriptorTarget:
        target_id = stable_target_id(self.cell_id, (self.z_center_m, self.pair3d_center_m), source)
        return DescriptorTarget(
            target_id=target_id,
            descriptor_id=S4_DESCRIPTOR_ID,
            axes=S4_AXES,
            values=(self.z_center_m, self.pair3d_center_m),
            cell_id=self.cell_id,
            source=source,
            policy_input_contains_descriptor_target=policy_input_contains_descriptor_target,
            details=dict(details or {}),
        )


def stable_target_id(cell_id: str, values: tuple[float, ...], source: str) -> str:
    raw = "|".join([cell_id, ",".join(f"{value:.6f}" for value in values), source])
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    return f"desc_prime_{cell_id}_{digest}"


def _edges(config: dict[str, Any], key: str) -> list[float]:
    main_bins = config.get("main_bins") if isinstance(config.get("main_bins"), dict) else {}
    values = main_bins.get(key)
    if not isinstance(values, list) or not values:
        raise ValueError(f"descriptor config lacks main_bins.{key}")
    return [float(value) for value in values]


def _centers_from_edges(edges: list[float]) -> list[float]:
    if not edges:
        raise ValueError("edges cannot be empty")
    gaps = [edges[i + 1] - edges[i] for i in range(len(edges) - 1)]
    left_gap = gaps[0] if gaps else 0.04
    right_gap = gaps[-1] if gaps else 0.04
    bounds = [edges[0] - left_gap]
    bounds.extend(edges)
    bounds.append(edges[-1] + right_gap)
    return [(bounds[i] + bounds[i + 1]) * 0.5 for i in range(len(bounds) - 1)]


def s4_target_cells_from_config(descriptor_config: dict[str, Any]) -> list[S4TargetCell]:
    z_centers = _centers_from_edges(_edges(descriptor_config, "z_span_edges"))
    pair_centers = _centers_from_edges(_edges(descriptor_config, "pairwise_3d_edges"))
    cells: list[S4TargetCell] = []
    for z_index, z_center in enumerate(z_centers):
        for pair_index, pair_center in enumerate(pair_centers):
            cells.append(
                S4TargetCell(
                    z_index=z_index,
                    pair3d_index=pair_index,
                    z_center_m=z_center,
                    pair3d_center_m=pair_center,
                )
            )
    return cells


def _parse_cell_id(cell_id: str) -> tuple[int, int] | None:
    try:
        left, right = str(cell_id).split("_", 1)
        if not left.startswith("z") or not right.startswith("pair3d"):
            return None
        return int(left[1:]), int(right[len("pair3d") :])
    except (ValueError, TypeError):
        return None


def choose_s4_desc_prime(
    *,
    descriptor_config: dict[str, Any],
    occupied_cells: set[str],
    rng_seed: int,
    source: str = "patch337_archive_conditioned_frontier",
) -> DescriptorTarget:
    """Choose an archive target cell for the next emitter/executor round."""

    cells = s4_target_cells_from_config(descriptor_config)
    occupied_index = {parsed for cell in occupied_cells if (parsed := _parse_cell_id(cell)) is not None}
    frontier: list[S4TargetCell] = []
    for z_idx, pair_idx in occupied_index:
        for dz, dp in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            neighbor_id = (z_idx + dz, pair_idx + dp)
            if neighbor_id in occupied_index:
                continue
            for cell in cells:
                if (cell.z_index, cell.pair3d_index) == neighbor_id:
                    frontier.append(cell)
                    break
    if frontier:
        pool = sorted({cell.cell_id: cell for cell in frontier}.values(), key=lambda item: item.cell_id)
        chosen = pool[int(rng_seed) % len(pool)]
        return chosen.to_descriptor_target(
            source=source,
            details={"selection_rule": "occupied_cell_frontier", "frontier_count": len(pool)},
        )
    empty = [cell for cell in cells if cell.cell_id not in occupied_cells]
    pool = empty or cells
    chosen = sorted(pool, key=lambda item: item.cell_id)[int(rng_seed) % len(pool)]
    return chosen.to_descriptor_target(
        source=source,
        details={"selection_rule": "empty_cell_or_any_fallback", "empty_count": len(empty)},
    )


def _clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def s4_goal_residual_from_desc_prime(target: DescriptorTarget) -> dict[str, Any]:
    """Map `desc_prime` to bounded S4 goal-residual knobs.

    The mapping intentionally stays conservative.  Pairwise-distance targets
    modulate anchor spread, while z-span targets modulate vertical offset.  The
    final realized archive descriptor must still come from telemetry.
    """

    z_span = float(target.values[0])
    pair3d = float(target.values[1])
    pair_norm = _clip((pair3d - 55.5) / 8.0, 0.0, 1.0)
    z_norm = _clip((z_span - 0.24) / 0.36, 0.0, 1.0)
    return {
        "adapter": "s4_hover_pd_goal_residual_v1",
        "desc_prime_cell_id": target.cell_id,
        "policy_input_contains_descriptor_target": bool(target.policy_input_contains_descriptor_target),
        "anchor_gain": round(_clip(0.18 + 0.14 * pair_norm, 0.16, 0.34), 6),
        "anchor_max_offset_m": round(_clip(0.42 + 0.30 * pair_norm, 0.36, 0.78), 6),
        "anchor_max_z_offset_m": round(_clip(0.14 + 0.18 * z_norm, 0.10, 0.36), 6),
        "manifest_waypoint_guidance_max_step_m": round(_clip(0.035 + 0.025 * (1.0 - pair_norm), 0.03, 0.065), 6),
        "manifest_waypoint_guidance_max_speed_mps": round(_clip(0.75 + 0.25 * pair_norm, 0.65, 1.05), 6),
        "safety_contract": "soft_goal_residual_plus_hard_final_gate",
    }


def bind_desc_prime_to_candidate(
    candidate: CandidateRecord,
    *,
    target: DescriptorTarget,
    budget: BudgetSpec,
) -> CandidateRecord:
    metadata = dict(candidate.generation_metadata)
    residual = s4_goal_residual_from_desc_prime(target)
    metadata["desc_prime"] = target.to_dict()
    metadata["descriptor_conditioned_executor"] = {
        "enabled": True,
        "route": "archive_target_side_channel",
        "low_level_executor": "s4_hover_pd_goal_residual",
        "policy_input_contains_descriptor_target": bool(target.policy_input_contains_descriptor_target),
        "budget": budget.to_dict(),
        "bounded_goal_residual": residual,
        "claim_boundary": (
            "Minimal descriptor-target plumbing only. This is not yet a trained "
            "role/GNN/MAPPO/DCRL executor."
        ),
    }
    return CandidateRecord(
        candidate_id=candidate.candidate_id,
        family=candidate.family,
        gene_values=candidate.gene_values,
        slot_values=candidate.slot_values,
        source=candidate.source,
        generation_metadata=metadata,
        registry_index=candidate.registry_index,
    )


def write_desc_prime_sidecar(
    path: str | Path,
    *,
    candidate: CandidateRecord,
    target: DescriptorTarget,
    budget: BudgetSpec,
) -> None:
    payload = {
        "schema": "md_qd_swarm_desc_prime_sidecar_v1",
        "candidate": candidate.to_dict(),
        "desc_prime": target.to_dict(),
        "bounded_goal_residual": s4_goal_residual_from_desc_prime(target),
        "budget": budget.to_dict(),
        "archive_update_rule": "realized_descriptor_only",
    }
    write_json(path, payload)


def load_s4_descriptor_config(path: str | Path) -> dict[str, Any]:
    return read_json(path)


def descriptor_target_l2(a: DescriptorTarget, b: DescriptorTarget) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a.values, b.values)))
