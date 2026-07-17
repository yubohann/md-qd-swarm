"""Build target-redacted T32 candidate-action decisions for Phase03.

This script is the H1 bridge for the rewritten Phase03 contract:

    heuristics generate candidate actions, not final route authority
    RL Actor later selects one action from the same candidate pool

The generated JSONL is evaluator-only training data.  Candidate actions are
constructed from public manifests, public frontier cells, desc_prime, and
public heuristics.  Hidden target-derived density labels are used only to score
which candidate should be selected during offline training; the samples remain
marked not policy-loadable.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Callable, Mapping, Sequence

import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_s4_s5_e10_target_visibility_reachability import (  # noqa: E402
    _load_opening_aware_audit_geometry,
    _point3_list,
)
from build_t32_descriptor_override_teacher_dataset import (  # noqa: E402
    _initial_public_cell_indices,
)
from run_s4_s5_e8_city_frontier_baseline import (  # noqa: E402
    _make_public_frontier_cells,
    _public_frontier_staggered_xy_offsets,
)
from train_t32_descriptor_cell_ranker import (  # noqa: E402
    RankerConfig,
    T32DescriptorCellRanker,
    _cell_features,
    _read_json,
    _read_jsonl,
    _resolve,
    _write_json,
)
from method.t32_qd_rl.contracts import (  # noqa: E402
    F9_LEGACY_ARTIFACT_VERSIONS,
    F9_PUBLIC_STATE_DETECTOR_VERSION,
)
from method.t32_qd_rl.public_route_regret import (  # noqa: E402
    PUBLIC_ROUTE_REGRET_SCHEMA,
    build_public_route_contract,
    route_length_m,
    shortest_graph_route,
)
from method.t32_qd_rl.camera_viewpoint_route import ViewPose  # noqa: E402
from method.t32_qd_rl.route_candidate_selection import (  # noqa: E402
    LEGACY_ROUTE_SOURCE,
    annotate_stochastic_route_contract,
    rank_stochastic_route_candidates,
)


DEFAULT_GEOMETRY_DIR = ROOT / "paper_notes" / "opening_aware_city_geometry_20260704_seed0108_liveartifact_v2"
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "t32_candidate_action_dataset_20260708"

ACTION_TYPES = ["continue", "search", "confirm", "retask"]
SOURCES = [
    "continue_current_route",
    "nearest_frontier",
    "frontier_utility",
    "sector_altitude_debt",
    "far_tail_sparse",
    "spread_balance",
    "route_continuity",
    "post_confirm_debt",
    "descriptor_cell_ranker_candidate",
    "graph_attention_candidate",
    "diffusion_route_proposal",
    "myopic_confusable_candidate",
]
HEURISTIC_DEFAULT_POLICY_CHOICES = ["legacy_pool_max", "fixed_strong_default"]
RL_OPPORTUNITY_SOURCES = {
    "sector_altitude_debt",
    "far_tail_sparse",
    "post_confirm_debt",
    "descriptor_cell_ranker_candidate",
    "graph_attention_candidate",
    "diffusion_route_proposal",
}
HARD_NEGATIVE_SOURCES = {
    "myopic_confusable_candidate",
}
CONSERVATIVE_DEFAULT_SOURCES = {
    "continue_current_route",
    "nearest_frontier",
    "frontier_utility",
    "spread_balance",
    "route_continuity",
}
FIXED_STRONG_DEFAULT_SOURCE_WEIGHTS = {
    "continue_current_route": 0.84,
    "nearest_frontier": 0.88,
    "frontier_utility": 1.00,
    "spread_balance": 0.86,
    "route_continuity": 0.92,
    "sector_altitude_debt": 0.58,
    "far_tail_sparse": 0.46,
    "post_confirm_debt": 0.55,
    "descriptor_cell_ranker_candidate": 0.42,
    "graph_attention_candidate": 0.38,
    "diffusion_route_proposal": 0.36,
    "myopic_confusable_candidate": 0.93,
}
DEFAULT_RL_HEADROOM_GAP = 0.15
PRIMARY_SOURCE_SCORE_EPSILON = 1.0e-9


def _primary_source(candidate: dict[str, Any]) -> str:
    """Return the public, deterministic lineage owner for a merged action.

    Candidate generation coalesces proposals that land on the same
    (agent, public-cell) action.  The full source signature remains evidence,
    while the primary source is selected from each generator's public score
    and rank.  A tied diffusion/descriptor claim intentionally has no owner;
    the C3 family bridge must reject it rather than relabel it after runtime.
    """

    sources = sorted({str(value) for value in candidate.get("candidate_sources") or [] if str(value)})
    scores = {str(key): float(value) for key, value in dict(candidate.get("candidate_source_scores") or {}).items()}
    ranks = {str(key): int(value) for key, value in dict(candidate.get("candidate_source_ranks") or {}).items()}
    if not sources or any(source not in scores or source not in ranks for source in sources):
        return ""
    ranked = sorted(sources, key=lambda source: (-scores[source], ranks[source], source))
    opportunity = [source for source in ranked if source in {"diffusion_route_proposal", "descriptor_cell_ranker_candidate"}]
    if not opportunity:
        return ranked[0]
    if len(opportunity) == 1:
        return opportunity[0]
    first, second = opportunity[:2]
    if (
        abs(scores[first] - scores[second]) <= PRIMARY_SOURCE_SCORE_EPSILON
        and ranks[first] == ranks[second]
    ):
        return ""
    return first


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _distance3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a[:3], b[:3])))


def _distance_xy(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def _norm(value: float, lo: float, hi: float) -> float:
    return max(0.0, min(1.0, (float(value) - float(lo)) / max(1.0e-6, float(hi) - float(lo))))


def _descriptor_hash(desc: list[float]) -> str:
    return _sha256_text(json.dumps([round(float(value), 6) for value in desc], separators=(",", ":")))[:16]


def _candidate_runtime_risk_metrics(
    *,
    cells: list[Any],
    starts: list[list[float]],
    base_assignments: list[int],
    volume: list[float],
    desc: list[float],
    agent_id: int,
    candidate_pos: int,
    candidate_observed: bool,
    candidate_unobserved_info_gain_norm: float,
    agent_assigned_cell_age: int,
    agent_recent_retask: bool,
) -> dict[str, float]:
    xmin, xmax, ymin, ymax, zmin, zmax = volume[:6]
    diag = max(1.0e-6, _distance3((xmin, ymin, zmin), (xmax, ymax, zmax)))
    candidate_xyz = tuple(float(value) for value in cells[int(candidate_pos)].xyz[:3])
    base_pos = int(base_assignments[int(agent_id)])
    base_xyz = tuple(float(value) for value in cells[int(base_pos)].xyz[:3])
    x_norm = _norm(candidate_xyz[0], xmin, xmax)
    y_norm = _norm(candidate_xyz[1], ymin, ymax)
    z_norm = _norm(candidate_xyz[2], zmin, zmax)
    sector_match = 1.0 - min(
        1.0,
        0.45 * abs(x_norm - float(desc[0]))
        + 0.45 * abs(y_norm - float(desc[1]))
        + 0.65 * abs(z_norm - float(desc[2])),
    )
    sector_mismatch = 1.0 - sector_match
    altitude_mismatch = min(1.0, abs(z_norm - float(desc[2])) / 0.55)
    descriptor_mismatch = max(
        0.0,
        min(1.0, 0.55 * sector_mismatch + 0.45 * altitude_mismatch),
    )
    route_break = min(1.0, _distance3(base_xyz, candidate_xyz) / max(1.0, diag))
    other_base_xyzs = [
        tuple(float(value) for value in cells[int(pos)].xyz[:3])
        for other_agent_id, pos in enumerate(base_assignments)
        if int(other_agent_id) != int(agent_id) and 0 <= int(pos) < len(cells)
    ]
    if other_base_xyzs:
        team_isolation = min(
            1.0,
            min(_distance_xy(candidate_xyz, other_xyz) for other_xyz in other_base_xyzs) / 45.0,
        )
    else:
        team_isolation = 0.0
    revisit_waste = max(
        0.0,
        min(
            1.0,
            (0.75 if bool(candidate_observed) else 0.0)
            + 0.25 * (1.0 - max(0.0, min(1.0, float(candidate_unobserved_info_gain_norm)))),
        ),
    )
    agent_age_pressure = max(0.0, min(1.0, float(agent_assigned_cell_age) / 96.0))
    recent_retask_pressure = 1.0 if bool(agent_recent_retask) else 0.0
    hard_negative_pressure = max(
        0.0,
        min(
            1.0,
            0.24 * route_break
            + 0.22 * team_isolation
            + 0.22 * descriptor_mismatch
            + 0.16 * revisit_waste
            + 0.08 * agent_age_pressure
            + 0.08 * recent_retask_pressure,
        ),
    )
    return {
        "route_break_pressure": float(route_break),
        "team_isolation_pressure": float(team_isolation),
        "descriptor_mismatch_pressure": float(descriptor_mismatch),
        "revisit_waste_pressure": float(revisit_waste),
        "agent_age_pressure": float(agent_age_pressure),
        "recent_retask_pressure": float(recent_retask_pressure),
        "hard_negative_pressure": float(hard_negative_pressure),
    }


def _load_t32_cell_ranker(checkpoint_path: Path, *, device: torch.device) -> T32DescriptorCellRanker:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    contract = checkpoint.get("contract") or {}
    config_payload = contract.get("config") or {}
    config = RankerConfig(
        desc_dim=int(config_payload.get("desc_dim", RankerConfig().desc_dim)),
        cell_feature_dim=int(config_payload.get("cell_feature_dim", RankerConfig().cell_feature_dim)),
        hidden_dim=int(config_payload.get("hidden_dim", RankerConfig().hidden_dim)),
    )
    model = T32DescriptorCellRanker(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _validate_density_row(row: dict[str, Any]) -> None:
    if not bool(row.get("hidden_target_coordinates_redacted")):
        raise ValueError("Density row is not hidden-coordinate redacted")
    if bool(row.get("policy_may_load_this_sample")) or bool(row.get("planner_may_load_this_sample")):
        raise ValueError("Density row is incorrectly policy/planner-loadable")
    desc = row.get("teacher_desc_prime_style")
    if not isinstance(desc, list) or len(desc) != 8:
        raise ValueError("Density row lacks 8D teacher_desc_prime_style")
    positions = row.get("teacher_public_cell_soft_label_positions")
    scores = row.get("teacher_public_cell_soft_label_scores")
    if not isinstance(positions, list) or not isinstance(scores, list) or not positions:
        raise ValueError("Density row lacks soft label positions/scores")


def _soft_score_map(row: dict[str, Any]) -> dict[int, float]:
    result: dict[int, float] = {}
    for position, score in zip(
        row.get("teacher_public_cell_soft_label_positions") or [],
        row.get("teacher_public_cell_soft_label_scores") or [],
    ):
        pos = int(position)
        result[pos] = max(float(result.get(pos, 0.0)), float(score))
    return result


def _public_cells_and_features(
    public_manifest_path: Path,
    geometry: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[Any], torch.Tensor, list[list[float]], list[int], list[float]]:
    public = _read_json(public_manifest_path)
    if "targets" in public or "source_scene_manifest_path" in public:
        raise ValueError(f"Public manifest leaks hidden target fields: {public_manifest_path}")
    if bool(public.get("target_coordinates_available_to_policy")):
        raise ValueError(f"Public manifest exposes target coordinates: {public_manifest_path}")
    starts = _point3_list(public.get("drone_starts") or [], name="drone_starts")
    offsets = _public_frontier_staggered_xy_offsets(
        xy_step_m=float(args.xy_step_m),
        enabled=bool(args.enable_public_frontier_staggered_cells),
        fraction=float(args.public_frontier_staggered_fraction),
    )
    cells = _make_public_frontier_cells(
        public,
        list(geometry["route_blocking_boxes"]),
        xy_step_m=float(args.xy_step_m),
        z_values_m=[float(value) for value in args.z_values_m],
        obstacle_clearance_m=float(args.obstacle_clearance_m),
        xy_offsets_m=offsets,
    )
    if not cells:
        raise ValueError(f"No public cells generated for {public_manifest_path}")
    features = _cell_features(public, cells, starts)
    assignments = _initial_public_cell_indices(
        cell_count=len(cells),
        agent_count=len(starts),
        scan_window_cells=int(args.coverage_scan_window_cells),
        segment_anchor=str(args.coverage_segment_anchor),
        segment_direction=str(args.coverage_segment_direction),
    )
    volume = [float(value) for value in public.get("formal_scoring_volume_m") or []]
    if len(volume) < 6:
        raise ValueError(f"Public manifest lacks formal_scoring_volume_m: {public_manifest_path}")
    return public, cells, features, starts, assignments, volume


def _info_gain_by_position(cells: list[Any], *, sensor_radius_m: float) -> list[int]:
    radius = float(sensor_radius_m)
    xyz = [tuple(float(value) for value in cell.xyz[:3]) for cell in cells]
    values: list[int] = []
    for current in xyz:
        values.append(sum(1 for other in xyz if _distance3(current, other) <= radius))
    return values


def _rank_positions(
    *,
    cells: list[Any],
    cell_features: torch.Tensor,
    starts: list[list[float]],
    base_assignments: list[int],
    info_gain: list[int],
    agent_id: int,
    desc: list[float],
    source: str,
    top_k: int,
    volume: list[float],
    observed_positions: set[int] | None = None,
    unobserved_info_gain: list[int] | None = None,
    assigned_cell_ages: list[int] | None = None,
    recent_retask_agents: set[int] | None = None,
) -> list[tuple[int, float]]:
    start_xyz = tuple(float(value) for value in starts[int(agent_id)][:3])
    base_pos = int(base_assignments[int(agent_id)])
    base_xyz = tuple(float(value) for value in cells[base_pos].xyz[:3])
    xmin, xmax, ymin, ymax, zmin, zmax = volume[:6]
    diag = max(1.0e-6, _distance3((xmin, ymin, zmin), (xmax, ymax, zmax)))
    max_gain = max(1.0, float(max(info_gain) if info_gain else 1.0))
    observed_positions = set(int(value) for value in (observed_positions or set()))
    max_unobs = max(
        1.0,
        float(max(unobserved_info_gain) if unobserved_info_gain else max_gain),
    )
    agent_age_norm = max(
        0.0,
        min(
            1.0,
            float(
                assigned_cell_ages[int(agent_id)]
                if assigned_cell_ages is not None and int(agent_id) < len(assigned_cell_ages)
                else 0
            )
            / 96.0,
        ),
    )
    recent_retask_flag = bool(recent_retask_agents and int(agent_id) in recent_retask_agents)
    base_positions = [int(value) for value in base_assignments if 0 <= int(value) < len(cells)]
    base_xyzs = [tuple(float(value) for value in cells[pos].xyz[:3]) for pos in base_positions]
    scored: list[tuple[float, int]] = []
    for pos, cell in enumerate(cells):
        cell_xyz = tuple(float(value) for value in cell.xyz[:3])
        dist_norm = min(1.0, _distance3(start_xyz, cell_xyz) / diag)
        gain_norm = float(info_gain[int(pos)]) / max_gain
        x_norm = _norm(cell_xyz[0], xmin, xmax)
        y_norm = _norm(cell_xyz[1], ymin, ymax)
        z_norm = _norm(cell_xyz[2], zmin, zmax)
        sector_match = 1.0 - min(
            1.0,
            0.45 * abs(x_norm - float(desc[0]))
            + 0.45 * abs(y_norm - float(desc[1]))
            + 0.65 * abs(z_norm - float(desc[2])),
        )
        spread = 1.0
        if base_xyzs:
            spread = min(1.0, min(_distance_xy(cell_xyz, other) for other in base_xyzs) / 45.0)
        if source == "nearest_frontier":
            score = 1.0 - dist_norm + 0.05 * gain_norm
        elif source == "frontier_utility":
            score = 0.75 * gain_norm + 0.15 * spread - 0.25 * dist_norm
        elif source == "sector_altitude_debt":
            score = 0.85 * sector_match + 0.15 * gain_norm - 0.10 * dist_norm
        elif source == "far_tail_sparse":
            far_bias = min(1.0, _distance3(start_xyz, cell_xyz) / 120.0)
            north = y_norm if float(desc[1]) >= 0.5 else 1.0 - y_norm
            score = 0.55 * far_bias + 0.25 * north + 0.20 * float(desc[3])
        elif source == "spread_balance":
            score = 0.65 * spread + 0.20 * gain_norm - 0.15 * dist_norm
        elif source == "post_confirm_debt":
            high_alt = z_norm if float(desc[2]) >= 0.5 else 1.0 - z_norm
            score = 0.45 * gain_norm + 0.30 * high_alt + 0.25 * sector_match - 0.10 * dist_norm
        elif source == "route_continuity":
            index_gap = min(abs(int(pos) - int(base_pos)), len(cells) - abs(int(pos) - int(base_pos)))
            score = 1.0 - min(1.0, float(index_gap) / 24.0) + 0.05 * gain_norm
        elif source == "myopic_confusable_candidate":
            # Public-state hard negative: strong short-term frontier appeal, but
            # poor continuity/coordination or descriptor mismatch.
            unobserved_norm = (
                float(unobserved_info_gain[int(pos)]) / max_unobs
                if unobserved_info_gain
                else gain_norm
            )
            candidate_observed = int(pos) in observed_positions
            altitude_mismatch = min(1.0, abs(z_norm - float(desc[2])) / 0.55)
            sector_mismatch = 1.0 - sector_match
            descriptor_mismatch = max(
                0.0,
                min(1.0, 0.55 * sector_mismatch + 0.45 * altitude_mismatch),
            )
            continuity_break = min(1.0, _distance3(base_xyz, cell_xyz) / max(1.0, diag))
            team_isolation = spread
            revisit_waste = max(
                0.0,
                min(
                    1.0,
                    (0.75 if bool(candidate_observed) else 0.0) + 0.25 * (1.0 - unobserved_norm),
                ),
            )
            score = (
                0.28 * gain_norm
                + 0.18 * unobserved_norm
                + 0.18 * team_isolation
                + 0.16 * continuity_break
                + 0.10 * descriptor_mismatch
                + 0.06 * revisit_waste
                + 0.04 * agent_age_norm
                + 0.04 * (1.0 if recent_retask_flag else 0.0)
            )
        else:
            score = 0.0
        scored.append((float(score), int(pos)))
    scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
    return [(int(pos), float(score)) for score, pos in scored[: max(1, int(top_k))]]


def _graph_attention_positions(
    *,
    cells: list[Any],
    starts: list[list[float]],
    base_assignments: list[int],
    info_gain: list[int],
    unobserved_info_gain: list[int],
    agent_id: int,
    desc: list[float],
    top_k: int,
    volume: list[float],
) -> list[tuple[int, float]]:
    xmin, xmax, ymin, ymax, zmin, zmax = volume[:6]
    diag = max(1.0e-6, _distance3((xmin, ymin, zmin), (xmax, ymax, zmax)))
    start_xyz = tuple(float(value) for value in starts[int(agent_id)][:3])
    base_pos = int(base_assignments[int(agent_id)])
    base_xyz = tuple(float(value) for value in cells[base_pos].xyz[:3])
    max_gain = max(1.0, float(max(info_gain) if info_gain else 1.0))
    max_unobs = max(1.0, float(max(unobserved_info_gain) if unobserved_info_gain else 1.0))
    node_prior: list[float] = []
    for pos, cell in enumerate(cells):
        cell_xyz = tuple(float(value) for value in cell.xyz[:3])
        x_norm = _norm(cell_xyz[0], xmin, xmax)
        y_norm = _norm(cell_xyz[1], ymin, ymax)
        z_norm = _norm(cell_xyz[2], zmin, zmax)
        sector_match = 1.0 - min(
            1.0,
            0.45 * abs(x_norm - float(desc[0]))
            + 0.45 * abs(y_norm - float(desc[1]))
            + 0.60 * abs(z_norm - float(desc[2])),
        )
        dist_start = min(1.0, _distance3(start_xyz, cell_xyz) / diag)
        dist_base = min(1.0, _distance_xy(base_xyz, cell_xyz) / max(1.0, diag))
        prior = (
            0.35 * sector_match
            + 0.25 * (float(info_gain[int(pos)]) / max_gain)
            + 0.20 * (float(unobserved_info_gain[int(pos)]) / max_unobs)
            + 0.10 * (1.0 - dist_start)
            + 0.10 * (1.0 - dist_base)
        )
        node_prior.append(float(prior))
    scored: list[tuple[int, float]] = []
    for pos, cell in enumerate(cells):
        cell_xyz = tuple(float(value) for value in cell.xyz[:3])
        neighbor_terms: list[float] = []
        for other_pos, other in enumerate(cells):
            if other_pos == pos:
                continue
            other_xyz = tuple(float(value) for value in other.xyz[:3])
            dist = _distance3(cell_xyz, other_xyz)
            if dist > 18.0:
                continue
            attention = math.exp(-dist / 9.0) * node_prior[int(other_pos)]
            neighbor_terms.append(float(attention))
        attention_bonus = float(sum(sorted(neighbor_terms, reverse=True)[:6]) / max(1, min(6, len(neighbor_terms))))
        scored.append((int(pos), float(node_prior[int(pos)] + 0.45 * attention_bonus)))
    scored.sort(key=lambda item: (item[1], -item[0]), reverse=True)
    return scored[: max(1, int(top_k))]


def _diffusion_route_positions(
    *,
    layout_id: str,
    descriptor_pool_index: int,
    decision_context: str,
    cells: list[Any],
    starts: list[list[float]],
    base_assignments: list[int],
    info_gain: list[int],
    unobserved_info_gain: list[int],
    agent_id: int,
    desc: list[float],
    top_k: int,
    volume: list[float],
    proposal_chains_by_endpoint: dict[int, list[int]] | None = None,
) -> list[tuple[int, float]]:
    xmin, xmax, ymin, ymax, zmin, zmax = volume[:6]
    diag = max(1.0e-6, _distance3((xmin, ymin, zmin), (xmax, ymax, zmax)))
    max_gain = max(1.0, float(max(info_gain) if info_gain else 1.0))
    max_unobs = max(1.0, float(max(unobserved_info_gain) if unobserved_info_gain else 1.0))
    base_pos = int(base_assignments[int(agent_id)])
    desc_hash = _descriptor_hash(desc)
    seed_text = f"{layout_id}|{descriptor_pool_index}|{decision_context}|{agent_id}|{desc_hash}|diffusion"
    rng = random.Random(int(_sha256_text(seed_text)[:8], 16))
    endpoint_scores: dict[int, float] = {}
    endpoint_chains: dict[int, list[int]] = {}
    rollout_count = max(6, int(top_k) * 3)
    rollout_horizon = 4
    for _ in range(rollout_count):
        current = int(base_pos)
        path_score = 0.0
        visited = {int(current)}
        sampled_chain = [int(current)]
        for step in range(rollout_horizon):
            current_xyz = tuple(float(value) for value in cells[int(current)].xyz[:3])
            options: list[tuple[int, float]] = []
            for pos, cell in enumerate(cells):
                if int(pos) == int(current) or int(pos) in visited:
                    continue
                cell_xyz = tuple(float(value) for value in cell.xyz[:3])
                dist = _distance3(current_xyz, cell_xyz)
                if dist > 28.0:
                    continue
                x_norm = _norm(cell_xyz[0], xmin, xmax)
                y_norm = _norm(cell_xyz[1], ymin, ymax)
                z_norm = _norm(cell_xyz[2], zmin, zmax)
                sector_match = 1.0 - min(
                    1.0,
                    0.45 * abs(x_norm - float(desc[0]))
                    + 0.45 * abs(y_norm - float(desc[1]))
                    + 0.55 * abs(z_norm - float(desc[2])),
                )
                step_score = (
                    0.35 * sector_match
                    + 0.30 * (float(info_gain[int(pos)]) / max_gain)
                    + 0.20 * (float(unobserved_info_gain[int(pos)]) / max_unobs)
                    + 0.15 * (1.0 - min(1.0, dist / max(1.0, diag)))
                )
                options.append((int(pos), float(step_score)))
            if not options:
                break
            options.sort(key=lambda item: (item[1], -item[0]), reverse=True)
            limited = options[: min(8, len(options))]
            weights = [math.exp(float(score) / 0.35) for _pos, score in limited]
            choice_index = rng.choices(list(range(len(limited))), weights=weights, k=1)[0]
            current, chosen_score = limited[int(choice_index)]
            visited.add(int(current))
            sampled_chain.append(int(current))
            path_score += float(chosen_score)
            # Every executable prefix is a distinct receding-horizon route
            # proposal.  Keeping only the fourth-step endpoint recreates the
            # historical far-tail failure: the public regret ranker never sees
            # the nearer routes and therefore cannot choose them.  Prefixes are
            # retained here and ranked only after their exact graph route and
            # team counterfactual contract have been materialized.
            actual_steps = len(sampled_chain) - 1
            prefix_score = float(path_score / max(1, actual_steps))
            if prefix_score > float(endpoint_scores.get(int(current), -1.0e9)):
                endpoint_scores[int(current)] = prefix_score
                endpoint_chains[int(current)] = list(sampled_chain)
    if proposal_chains_by_endpoint is not None:
        proposal_chains_by_endpoint.update(endpoint_chains)
    ranked = sorted(endpoint_scores.items(), key=lambda item: (item[1], -item[0]), reverse=True)
    return [(int(pos), float(score)) for pos, score in ranked[: max(1, int(top_k))]]


def _normalize_scored_positions(scored: list[tuple[int, float]]) -> list[tuple[int, float, float]]:
    if not scored:
        return []
    raw_values = [float(score) for _pos, score in scored]
    lo = min(raw_values)
    hi = max(raw_values)
    if hi - lo <= 1.0e-9:
        normalized = [1.0 for _score in raw_values]
    else:
        normalized = [(float(score) - lo) / (hi - lo) for score in raw_values]
    return [
        (int(pos), float(norm), float(raw))
        for (pos, raw), norm in zip(scored, normalized)
    ]


def _feature_names() -> list[str]:
    names: list[str] = []
    names.extend(f"action_{name}" for name in ACTION_TYPES)
    names.extend(f"source_{name}" for name in SOURCES)
    names.extend(f"source_score_{name}" for name in SOURCES)
    names.extend(f"source_rank_{name}" for name in SOURCES)
    names.append("agent_id_norm")
    names.extend(f"candidate_cell_feature_{index:02d}" for index in range(15))
    names.extend(f"base_cell_feature_{index:02d}" for index in range(15))
    names.extend(f"delta_cell_feature_{index:02d}" for index in range(15))
    names.extend(
        [
            "candidate_start_distance_norm",
            "base_start_distance_norm",
            "base_to_candidate_xy_norm",
            "base_to_candidate_z_norm",
            "info_gain_norm",
            "heuristic_score",
            "source_rank_norm",
            "candidate_position_norm",
            "decision_context_initial_route_start",
            "decision_context_runtime_retask",
            "decision_context_post_confirm",
            "agent_assigned_cell_age_norm",
            "agent_recent_retask_flag",
            "candidate_public_cell_observed_flag",
            "base_public_cell_observed_flag",
            "candidate_unobserved_info_gain_norm",
            "candidate_unobserved_priority",
            "heuristic_default_score",
            "heuristic_default_score_gap",
            "rl_opportunity_candidate_flag",
        ]
    )
    return names


def _candidate_feature(
    *,
    action_type: str,
    sources: list[str],
    decision_context: str,
    agent_id: int,
    agent_count: int,
    candidate_pos: int,
    base_pos: int,
    cells: list[Any],
    cell_features: torch.Tensor,
    starts: list[list[float]],
    volume: list[float],
    info_gain: list[int],
    heuristic_score: float,
    source_rank: int,
    source_scores: dict[str, float] | None,
    source_ranks: dict[str, int] | None,
    max_source_rank: int,
    agent_assigned_cell_age: int = 0,
    agent_recent_retask: bool = False,
    candidate_observed: bool = False,
    base_observed: bool = False,
    candidate_unobserved_info_gain_norm: float = 1.0,
    heuristic_default_score: float = 0.0,
    rl_opportunity_candidate: bool = False,
) -> list[float]:
    xmin, xmax, ymin, ymax, zmin, zmax = volume[:6]
    diag = max(1.0e-6, _distance3((xmin, ymin, zmin), (xmax, ymax, zmax)))
    start_xyz = tuple(float(value) for value in starts[int(agent_id)][:3])
    candidate_xyz = tuple(float(value) for value in cells[int(candidate_pos)].xyz[:3])
    base_xyz = tuple(float(value) for value in cells[int(base_pos)].xyz[:3])
    candidate = [float(value) for value in cell_features[int(candidate_pos)].tolist()]
    base = [float(value) for value in cell_features[int(base_pos)].tolist()]
    delta = [float(a) - float(b) for a, b in zip(candidate, base)]
    max_gain = max(1.0, float(max(info_gain) if info_gain else 1.0))
    values: list[float] = []
    values.extend(1.0 if action_type == name else 0.0 for name in ACTION_TYPES)
    source_set = set(str(source) for source in sources)
    values.extend(1.0 if name in source_set else 0.0 for name in SOURCES)
    score_map = {str(key): float(value) for key, value in (source_scores or {}).items()}
    rank_map = {str(key): int(value) for key, value in (source_ranks or {}).items()}
    values.extend(max(0.0, min(1.0, float(score_map.get(name, 0.0)))) for name in SOURCES)
    values.extend(
        float(rank_map.get(name, max_source_rank)) / max(1.0, float(max_source_rank))
        for name in SOURCES
    )
    values.append(float(agent_id) / max(1.0, float(agent_count - 1)))
    values.extend(candidate)
    values.extend(base)
    values.extend(delta)
    values.extend(
        [
            min(1.0, _distance3(start_xyz, candidate_xyz) / diag),
            min(1.0, _distance3(start_xyz, base_xyz) / diag),
            min(1.0, _distance_xy(base_xyz, candidate_xyz) / diag),
            min(1.0, abs(float(candidate_xyz[2]) - float(base_xyz[2])) / max(1.0e-6, zmax - zmin)),
            float(info_gain[int(candidate_pos)]) / max_gain,
            max(-1.0, min(1.0, float(heuristic_score))),
            float(source_rank) / max(1.0, float(max_source_rank)),
            float(candidate_pos) / max(1.0, float(len(cells) - 1)),
            1.0 if str(decision_context) == "initial_route_start" else 0.0,
            1.0 if str(decision_context) == "runtime_retask" else 0.0,
            1.0 if str(decision_context) == "post_confirm" else 0.0,
            min(1.0, max(0.0, float(agent_assigned_cell_age) / 96.0)),
            1.0 if bool(agent_recent_retask) else 0.0,
            1.0 if bool(candidate_observed) else 0.0,
            1.0 if bool(base_observed) else 0.0,
            max(0.0, min(1.0, float(candidate_unobserved_info_gain_norm))),
            (1.0 - (1.0 if bool(candidate_observed) else 0.0))
            * max(0.0, min(1.0, float(candidate_unobserved_info_gain_norm))),
            max(0.0, min(1.0, float(heuristic_default_score))),
            max(-1.0, min(1.0, float(heuristic_score) - float(heuristic_default_score))),
            1.0 if bool(rl_opportunity_candidate) else 0.0,
        ]
    )
    return [float(value) for value in values]


def _action_type_for_source(source: str, *, candidate_pos: int, base_pos: int) -> str:
    if int(candidate_pos) == int(base_pos) or source == "continue_current_route":
        return "continue"
    if source in {"route_continuity", "post_confirm_debt"}:
        return "retask"
    return "search"


def _fixed_strong_default_score(candidate: dict[str, Any], *, decision_context: str) -> float:
    """Conservative actor-off score; opportunity sources stay available for actor-on."""

    source_scores = {
        str(key): float(value)
        for key, value in dict(candidate.get("candidate_source_scores") or {}).items()
    }
    if not source_scores:
        return float(candidate.get("heuristic_score", 0.0) or 0.0)
    weights = dict(FIXED_STRONG_DEFAULT_SOURCE_WEIGHTS)
    decision_context = str(decision_context)
    if decision_context == "initial_route_start":
        # Preserve the descriptor-conditioned starting route as the strong
        # actor-off default; otherwise plain frontier utility overwrites the
        # route-continuity base and collapses selected-family causality.
        weights["continue_current_route"] = max(float(weights.get("continue_current_route", 0.0)), 1.00)
        weights["route_continuity"] = max(float(weights.get("route_continuity", 0.0)), 1.02)
        weights["frontier_utility"] = min(float(weights.get("frontier_utility", 1.0)), 0.94)
        weights["myopic_confusable_candidate"] = min(
            float(weights.get("myopic_confusable_candidate", 1.0)),
            0.28,
        )
    elif decision_context == "runtime_retask":
        # Runtime actor-off should stay strong and target-free, but must not
        # let hard negatives become the default action. RL still sees the same
        # candidates; it just has to earn deviations from a stable baseline.
        weights["continue_current_route"] = max(float(weights.get("continue_current_route", 0.0)), 0.98)
        weights["route_continuity"] = max(float(weights.get("route_continuity", 0.0)), 1.00)
        weights["frontier_utility"] = min(float(weights.get("frontier_utility", 1.0)), 0.96)
        weights["post_confirm_debt"] = max(float(weights.get("post_confirm_debt", 0.0)), 0.78)
        weights["myopic_confusable_candidate"] = min(
            float(weights.get("myopic_confusable_candidate", 1.0)),
            0.32,
        )
    elif decision_context == "post_confirm":
        weights["post_confirm_debt"] = max(float(weights.get("post_confirm_debt", 0.0)), 1.00)
        weights["frontier_utility"] = min(float(weights.get("frontier_utility", 1.0)), 0.94)
        weights["myopic_confusable_candidate"] = min(
            float(weights.get("myopic_confusable_candidate", 1.0)),
            0.30,
        )
    score = max(
        float(source_scores.get(source, 0.0)) * float(weights.get(source, 0.25))
        for source in source_scores
    )
    sources = {str(source) for source in source_scores}
    conservative_overlap = bool(sources.intersection(CONSERVATIVE_DEFAULT_SOURCES))
    hard_negative_overlap = bool(sources.intersection(HARD_NEGATIVE_SOURCES))
    if str(candidate.get("action_type", "")) == "continue":
        score += 0.015
    if "continue_current_route" in sources and "route_continuity" in sources:
        if decision_context == "initial_route_start":
            score += 0.040
        elif decision_context == "runtime_retask":
            score += 0.025
    if decision_context == "post_confirm" and "post_confirm_debt" in sources:
        score += 0.030
    if hard_negative_overlap:
        score *= 0.70 if conservative_overlap else 0.55
    if bool(candidate.get("candidate_public_cell_observed", False)):
        score *= 0.72
    if bool(candidate.get("agent_recent_retask", False)):
        score *= 0.80
    return max(0.0, min(1.05, float(score)))


def _annotate_candidate_policy_fields(
    candidate: dict[str, Any],
    *,
    heuristic_default_policy: str,
    decision_context: str,
) -> None:
    sources = {str(value) for value in candidate.get("candidate_sources", [])}
    if str(heuristic_default_policy) == "legacy_pool_max":
        default_score = float(candidate.get("heuristic_score", 0.0) or 0.0)
    elif str(heuristic_default_policy) == "fixed_strong_default":
        default_score = _fixed_strong_default_score(candidate, decision_context=str(decision_context))
    else:
        raise ValueError(f"Unsupported heuristic_default_policy: {heuristic_default_policy}")
    candidate["heuristic_default_policy"] = str(heuristic_default_policy)
    candidate["heuristic_default_score"] = float(default_score)
    candidate["heuristic_default_score_gap"] = float(
        float(candidate.get("heuristic_score", 0.0) or 0.0) - float(default_score)
    )
    has_opportunity_source = bool(sources.intersection(RL_OPPORTUNITY_SOURCES))
    has_conservative_source = bool(sources.intersection(CONSERVATIVE_DEFAULT_SOURCES))
    score_gap = float(candidate["heuristic_default_score_gap"])
    # A mixed candidate is a real RL opportunity only when the opportunity source
    # materially changes the score; otherwise actor-off can already justify it
    # through a conservative source such as frontier_utility.
    candidate["candidate_has_opportunity_source"] = bool(has_opportunity_source)
    candidate["candidate_has_conservative_source"] = bool(has_conservative_source)
    candidate["candidate_mixed_opportunity_conservative"] = bool(has_opportunity_source and has_conservative_source)
    candidate["hard_negative_candidate"] = bool(sources.intersection(HARD_NEGATIVE_SOURCES))
    candidate["rl_opportunity_candidate"] = bool(
        has_opportunity_source and ((not has_conservative_source) or score_gap >= 0.20)
    )


def _candidate_pool_diagnostics(
    candidates: list[dict[str, Any]],
    *,
    heuristic_index: int,
    score_gap_threshold: float = DEFAULT_RL_HEADROOM_GAP,
) -> dict[str, Any]:
    threshold = max(0.0, float(score_gap_threshold))
    rl_headroom_count = 0
    semantic_hard_negative_count = 0
    semantic_mixed_opportunity_count = 0
    conservative_candidate_count = 0
    mixed_opportunity_conservative_count = 0
    max_hard_negative_pressure = 0.0
    for candidate in candidates:
        gap = float(candidate.get("heuristic_default_score_gap", 0.0) or 0.0)
        if bool(candidate.get("candidate_has_conservative_source", False)):
            conservative_candidate_count += 1
        if bool(candidate.get("candidate_mixed_opportunity_conservative", False)):
            mixed_opportunity_conservative_count += 1
            if gap >= threshold:
                semantic_mixed_opportunity_count += 1
        if bool(candidate.get("rl_opportunity_candidate", False)) and gap >= threshold:
            rl_headroom_count += 1
        if bool(candidate.get("hard_negative_candidate", False)) and gap >= threshold:
            semantic_hard_negative_count += 1
            max_hard_negative_pressure = max(
                float(max_hard_negative_pressure),
                float(candidate.get("hard_negative_pressure", 0.0) or 0.0),
            )
    heuristic_candidate = candidates[int(heuristic_index)]
    return {
        "rl_headroom_gap_threshold": float(threshold),
        "rl_headroom_candidate_count": int(rl_headroom_count),
        "semantic_hard_negative_candidate_count": int(semantic_hard_negative_count),
        "semantic_mixed_opportunity_candidate_count": int(semantic_mixed_opportunity_count),
        "conservative_candidate_count": int(conservative_candidate_count),
        "mixed_opportunity_conservative_candidate_count": int(mixed_opportunity_conservative_count),
        "max_hard_negative_pressure": float(max_hard_negative_pressure),
        "heuristic_default_has_conservative_source": bool(
            heuristic_candidate.get("candidate_has_conservative_source", False)
        ),
        "heuristic_default_is_rl_opportunity_candidate": bool(
            heuristic_candidate.get("rl_opportunity_candidate", False)
        ),
        "heuristic_default_hard_negative_candidate": bool(
            heuristic_candidate.get("hard_negative_candidate", False)
        ),
    }


def _annotate_f9_public_state_ambiguity_pairs(
    candidates: list[dict[str, Any]],
    *,
    maximum_default_score_gap: float = 0.12,
    minimum_risk_contrast: float = 0.12,
) -> dict[str, Any]:
    """Annotate public-state near-tie pairs after candidate membership is frozen.

    F9 is not a target-distribution family.  It is a runtime candidate-set
    condition: the same agent has two similarly heuristic-scored actions with
    contrasting public-state proxy risk.  Neither member is called useful or
    harmful without a separately calibrated long-horizon value signal.  The annotation is
    deliberately excluded from candidate membership, Actor features and
    ``candidate_set_hash``.  It is an oracle-sampling stratum, not a candidate
    source or a mechanism result.
    """

    max_gap = max(0.0, float(maximum_default_score_gap))
    min_contrast = max(0.0, float(minimum_risk_contrast))
    membership_before = tuple(str(candidate.get("action_id") or "") for candidate in candidates)
    actor_features_before = tuple(
        tuple(float(value) for value in candidate.get("candidate_feature", []))
        for candidate in candidates
    )
    for candidate in candidates:
        candidate.update(
            {
                "f9_public_state_ambiguity_pair_candidate": False,
                "f9_ambiguity_pair_id": None,
                "f9_ambiguity_pair_role": "none",
                "f9_ambiguity_pair_peer_action_id": None,
                "f9_proxy_risk_pair_role": "none",
                "f9_proxy_role_has_return_semantics": False,
                "f9_ambiguity_cluster_candidate": False,
                "f9_ambiguity_cluster_id": None,
                "f9_ambiguity_cluster_role": "none",
                "f9_ambiguity_peer_action_id": None,
                "f9_default_score_gap": None,
                "f9_risk_contrast": None,
                "f9_detector_version": F9_PUBLIC_STATE_DETECTOR_VERSION,
                # Retain the old field name so pre-v2 artifact readers do not
                # crash; the value truthfully names the current detector.
                "f9_runtime_candidate_logic_version": F9_PUBLIC_STATE_DETECTOR_VERSION,
                "f9_post_build_detector_implemented": True,
                "f9_candidate_membership_changed": False,
                "f9_actor_feature_included": False,
                "f9_target_coordinates_used": False,
            }
        )

    by_agent: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        by_agent[int(candidate.get("agent_id", -1))].append(candidate)

    cluster_count = 0
    tempting_count = 0
    useful_count = 0
    used_action_ids: set[str] = set()
    for agent_id, rows in sorted(by_agent.items()):
        hard_rows = [
            row
            for row in rows
            if bool(row.get("hard_negative_candidate", False))
            or "myopic_confusable_candidate" in {
                str(value) for value in row.get("candidate_sources", [])
            }
        ]
        alternatives = [row for row in rows if row not in hard_rows]
        for hard in hard_rows:
            hard_action_id = str(hard.get("action_id") or "")
            if not hard_action_id or hard_action_id in used_action_ids:
                continue
            hard_score = float(hard.get("heuristic_default_score", 0.0) or 0.0)
            hard_risk = float(hard.get("hard_negative_pressure", 0.0) or 0.0)
            hard_pos = int(hard.get("public_cell_list_position", -1))
            ranked_peers: list[tuple[float, float, float, str, dict[str, Any]]] = []
            for alternative in alternatives:
                alternative_action_id = str(alternative.get("action_id") or "")
                if not alternative_action_id or alternative_action_id in used_action_ids:
                    continue
                if int(alternative.get("public_cell_list_position", -1)) == hard_pos:
                    continue
                alternative_score = float(
                    alternative.get("heuristic_default_score", 0.0) or 0.0
                )
                score_gap = abs(hard_score - alternative_score)
                if score_gap > max_gap:
                    continue
                alternative_risk = float(
                    alternative.get("hard_negative_pressure", 0.0) or 0.0
                )
                risk_contrast = hard_risk - alternative_risk
                hard_observed = bool(hard.get("candidate_public_cell_observed", False))
                alternative_observed = bool(
                    alternative.get("candidate_public_cell_observed", False)
                )
                information_contrast = float(
                    alternative.get("candidate_unobserved_info_gain_norm", 0.0) or 0.0
                ) - float(hard.get("candidate_unobserved_info_gain_norm", 0.0) or 0.0)
                if risk_contrast < min_contrast and not (
                    hard_observed and not alternative_observed and information_contrast > 0.0
                ):
                    continue
                ranked_peers.append(
                    (
                        float(risk_contrast),
                        float(information_contrast),
                        -float(score_gap),
                        alternative_action_id,
                        alternative,
                    )
                )
            if not ranked_peers:
                continue
            ranked_peers.sort(key=lambda item: item[:4], reverse=True)
            risk_contrast, _information_contrast, neg_gap, peer_action_id, peer = ranked_peers[0]
            score_gap = -float(neg_gap)
            pair_id = _sha256_text(
                json.dumps(
                    {
                        "version": F9_PUBLIC_STATE_DETECTOR_VERSION,
                        "agent_id": int(agent_id),
                        "action_ids": sorted([hard_action_id, peer_action_id]),
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )[:16]
            hard.update(
                {
                    "f9_public_state_ambiguity_pair_candidate": True,
                    "f9_ambiguity_pair_id": pair_id,
                    "f9_ambiguity_pair_role": "tempting_myopic_hard_negative",
                    "f9_proxy_risk_pair_role": "higher_proxy_risk_member",
                    "f9_ambiguity_pair_peer_action_id": peer_action_id,
                    "f9_ambiguity_cluster_candidate": True,
                    "f9_ambiguity_cluster_id": pair_id,
                    "f9_ambiguity_cluster_role": "tempting_myopic_hard_negative",
                    "f9_ambiguity_peer_action_id": peer_action_id,
                    "f9_default_score_gap": float(score_gap),
                    "f9_risk_contrast": float(risk_contrast),
                }
            )
            peer.update(
                {
                    "f9_public_state_ambiguity_pair_candidate": True,
                    "f9_ambiguity_pair_id": pair_id,
                    "f9_ambiguity_pair_role": "useful_lower_risk_alternative",
                    "f9_proxy_risk_pair_role": "lower_proxy_risk_member",
                    "f9_ambiguity_pair_peer_action_id": hard_action_id,
                    "f9_ambiguity_cluster_candidate": True,
                    "f9_ambiguity_cluster_id": pair_id,
                    "f9_ambiguity_cluster_role": "useful_lower_risk_alternative",
                    "f9_ambiguity_peer_action_id": hard_action_id,
                    "f9_default_score_gap": float(score_gap),
                    "f9_risk_contrast": float(-risk_contrast),
                }
            )
            used_action_ids.update({hard_action_id, peer_action_id})
            cluster_count += 1
            tempting_count += 1
            useful_count += 1

    membership_after = tuple(str(candidate.get("action_id") or "") for candidate in candidates)
    actor_features_after = tuple(
        tuple(float(value) for value in candidate.get("candidate_feature", []))
        for candidate in candidates
    )
    if membership_after != membership_before:
        raise RuntimeError("F9 post-build detector changed candidate membership")
    if actor_features_after != actor_features_before:
        raise RuntimeError("F9 post-build detector changed Actor features")
    annotation_payload = [
        {
            "action_id": str(candidate.get("action_id") or ""),
            "pair_candidate": bool(candidate.get("f9_public_state_ambiguity_pair_candidate", False)),
            "pair_id": candidate.get("f9_ambiguity_pair_id"),
            "pair_role": str(candidate.get("f9_ambiguity_pair_role") or "none"),
            "proxy_risk_pair_role": str(
                candidate.get("f9_proxy_risk_pair_role") or "none"
            ),
            "proxy_role_has_return_semantics": False,
            "peer_action_id": candidate.get("f9_ambiguity_pair_peer_action_id"),
            "default_score_gap": candidate.get("f9_default_score_gap"),
            "risk_contrast": candidate.get("f9_risk_contrast"),
        }
        for candidate in candidates
    ]
    annotation_sha256 = _sha256_text(
        json.dumps(annotation_payload, sort_keys=True, separators=(",", ":"))
    )
    return {
        "f9_detector_version": F9_PUBLIC_STATE_DETECTOR_VERSION,
        "f9_legacy_artifact_versions_accepted": sorted(F9_LEGACY_ARTIFACT_VERSIONS),
        "f9_runtime_candidate_logic_version": F9_PUBLIC_STATE_DETECTOR_VERSION,
        "f9_runtime_candidate_logic_implemented": True,
        "f9_post_build_detector_implemented": True,
        "f9_candidate_membership_changed": False,
        "f9_actor_feature_included": False,
        "f9_target_coordinates_used": False,
        "f9_ambiguity_pair_count": int(cluster_count),
        "f9_ambiguity_cluster_count": int(cluster_count),
        "f9_tempting_hard_negative_candidate_count": int(tempting_count),
        "f9_useful_alternative_candidate_count": int(useful_count),
        "f9_higher_proxy_risk_member_count": int(tempting_count),
        "f9_lower_proxy_risk_member_count": int(useful_count),
        "f9_legacy_useful_hard_negative_names_deprecated": True,
        "f9_proxy_roles_have_return_semantics": False,
        "f9_maximum_default_score_gap": float(max_gap),
        "f9_minimum_risk_contrast": float(min_contrast),
        "f9_annotation_sha256": annotation_sha256,
        "f9_oracle_sampling_stratum_available": bool(cluster_count > 0),
        "f9_mechanism_evidence_status": (
            "post_build_public_state_detector_annotation_only_"
            "matched_replay_forced_oracle_and_causality_pending"
        ),
    }


# Source-level compatibility for analysis code that imported the old helper.
_annotate_f9_ambiguity_clusters = _annotate_f9_public_state_ambiguity_pairs


def build_live_candidate_action_pool(
    *,
    layout_id: str,
    descriptor_pool_index: int,
    desc: list[float],
    public_manifest: dict[str, Any],
    public_cells: list[Any],
    cell_features: torch.Tensor,
    starts: list[list[float]],
    base_assignments: list[int],
    volume: list[float],
    info_gain: list[int],
    cell_ranker: T32DescriptorCellRanker | None,
    cell_ranker_device: torch.device | None,
    candidate_top_k_per_source: int,
    descriptor_cell_ranker_top_k_per_agent: int,
    max_candidates_per_decision: int,
    allowed_agent_ids: list[int] | None = None,
    observed_cell_indices: set[int] | list[int] | None = None,
    assigned_cell_ages: list[int] | None = None,
    recent_retask_agent_ids: set[int] | list[int] | None = None,
    decision_context: str = "initial_route_start",
    heuristic_default_policy: str = "fixed_strong_default",
    candidate_route_feasible: Callable[[int, int], bool] | None = None,
    candidate_route_details: Callable[[int, int], dict[str, Any]] | None = None,
    public_route_graph: dict[int, list[tuple[Any, ...]]] | None = None,
    current_route_chains: list[list[int]] | None = None,
    policy_update_index: int = -1,
    max_distance_per_policy_update_m: float = 0.0,
    sensor_radius_m: float = 8.0,
    primary_horizon_update: int = 220,
    terminal_horizon_update: int = 500,
    public_visibility_relation: Mapping[int, Sequence[int]] | None = None,
    public_viewpoint_visibility_query: Callable[[ViewPose], Sequence[int]] | None = None,
    camera_frames_per_policy_update: int = 1,
    camera_yaw_rate_deg_per_policy_update: float = 90.0,
    camera_mount_offset_body_m: Sequence[float] = (0.12, 0.0, 0.04),
    camera_optical_yaw_offset_deg: float = 0.0,
) -> dict[str, Any]:
    """Build a public CandidateSet, optionally filling each source from reachable cells.

    Route feasibility is evaluated before the per-source quota is truncated.  The
    caller supplies only a public-state route predicate; hidden targets and
    evaluator scores are deliberately not part of this interface.  When route
    details are supplied, every candidate is hash-bound to the exact public
    route chain that the physical executor must later consume.
    """
    # Diffusion proposals bind a waypoint chain, whereas other proposal sources
    # bind an endpoint route.  They must remain separate actions even when they
    # land on the same public endpoint; coalescing them loses one route meaning.
    candidates_by_key: dict[tuple[int, int, str], dict[str, Any]] = {}
    top_k = max(1, int(candidate_top_k_per_source))
    max_source_rank = max(1, top_k - 1)
    source_rank_pool_size = max(top_k, len(public_cells))
    route_feasibility_by_source_agent: dict[str, dict[str, Any]] = {}
    route_details_by_pair: dict[tuple[int, int], dict[str, Any]] = {}
    diffusion_source_chains: dict[tuple[int, int], list[int]] = {}
    agent_count = len(starts)
    if allowed_agent_ids is None:
        agent_ids = list(range(agent_count))
    else:
        agent_ids = sorted({int(value) for value in allowed_agent_ids if 0 <= int(value) < agent_count})
    if not agent_ids:
        raise ValueError("No allowed agents available for candidate-action pool")
    observed_values = set(int(value) for value in (observed_cell_indices or set()))
    recent_retask_agents = set(int(value) for value in (recent_retask_agent_ids or set()))
    cell_index_to_position = {int(cell.index): int(pos) for pos, cell in enumerate(public_cells)}
    observed_positions: set[int] = set()
    for value in observed_values:
        if 0 <= int(value) < len(public_cells):
            observed_positions.add(int(value))
        if int(value) in cell_index_to_position:
            observed_positions.add(int(cell_index_to_position[int(value)]))
    cell_xyz = [tuple(float(value) for value in cell.xyz[:3]) for cell in public_cells]
    unobserved_info_gain: list[int] = []
    for current in cell_xyz:
        unobserved_info_gain.append(
            sum(
                1
                for other_pos, other in enumerate(cell_xyz)
                if other_pos not in observed_positions and _distance3(current, other) <= 8.0
            )
        )
    max_unobserved_info_gain = max(1.0, float(max(unobserved_info_gain) if unobserved_info_gain else 1.0))
    ranker_positions: list[tuple[int, float]] = []
    if cell_ranker is not None and cell_ranker_device is not None:
        with torch.no_grad():
            desc_tensor = torch.tensor(desc, dtype=torch.float32, device=cell_ranker_device).unsqueeze(0)
            scores = cell_ranker(desc_tensor, cell_features.to(device=cell_ranker_device))[0].detach().cpu()
            ranked = torch.argsort(scores, descending=True).tolist()
            ranker_positions = [
                (int(position), float(scores[int(position)]))
                for position in ranked
            ]

    def _route_feasible_ranked_positions(
        source: str,
        agent_id: int,
        ranked_positions: list[tuple[int, float]],
        quota: int,
    ) -> list[tuple[int, float]]:
        """Retain the first public-route-reachable positions for one source."""
        requested = max(1, int(quota))
        original = [(int(pos), float(score)) for pos, score in ranked_positions]
        examined: list[tuple[int, float]] = []
        reachable: list[tuple[int, float]] = []
        for pos, score in original:
            examined.append((int(pos), float(score)))
            if candidate_route_feasible is None or bool(candidate_route_feasible(int(agent_id), int(pos))):
                reachable.append((int(pos), float(score)))
                if len(reachable) >= requested:
                    break
        key = f"{source}|agent{int(agent_id)}"
        route_feasibility_by_source_agent[key] = {
            "source": str(source),
            "agent_id": int(agent_id),
            "source_available_ranked_position_count": int(len(original)),
            "source_ranked_position_count": int(len(examined)),
            "route_reachable_position_count": int(len(reachable)),
            "route_unreachable_position_count": int(len(examined) - len(reachable)),
            "source_quota": int(requested),
            "retained_position_count": int(min(requested, len(reachable))),
            "source_quota_satisfied": bool(len(reachable) >= requested),
        }
        return reachable[:requested]

    def _route_details(agent_id: int, pos: int) -> dict[str, Any]:
        key = (int(agent_id), int(pos))
        if key not in route_details_by_pair and candidate_route_details is not None:
            route_details_by_pair[key] = dict(candidate_route_details(int(agent_id), int(pos)))
        return dict(route_details_by_pair.get(key) or {})

    def add_candidate(
        agent_id: int,
        pos: int,
        source: str,
        heuristic_score: float,
        source_rank: int,
        *,
        raw_score: float | None = None,
    ) -> None:
        if not (0 <= int(pos) < len(public_cells)):
            return
        base_pos = int(base_assignments[int(agent_id)])
        action_type = _action_type_for_source(source, candidate_pos=int(pos), base_pos=base_pos)
        route_semantics = (
            "diffusion_bound_route"
            if source == "diffusion_route_proposal"
            else "endpoint_action"
        )
        key = (int(agent_id), int(pos), route_semantics)
        normalized_score = max(0.0, min(1.0, float(heuristic_score)))
        candidate_observed = int(pos) in observed_positions
        if source != "continue_current_route":
            unobserved_gain_norm = float(unobserved_info_gain[int(pos)]) / max_unobserved_info_gain
            observed_multiplier = (
                0.90
                if source == "myopic_confusable_candidate" and candidate_observed
                else (0.35 if candidate_observed else 1.0)
            )
            if str(decision_context) == "runtime_retask":
                xmin, xmax, ymin, ymax, zmin, zmax = volume[:6]
                diag = max(1.0e-6, _distance3((xmin, ymin, zmin), (xmax, ymax, zmax)))
                start_xyz = tuple(float(value) for value in starts[int(agent_id)][:3])
                candidate_xyz = tuple(float(value) for value in public_cells[int(pos)].xyz[:3])
                if source == "myopic_confusable_candidate":
                    distance_multiplier = 1.0 - 0.10 * min(1.0, _distance3(start_xyz, candidate_xyz) / diag)
                else:
                    distance_multiplier = 1.0 - 0.35 * min(1.0, _distance3(start_xyz, candidate_xyz) / diag)
            else:
                distance_multiplier = 1.0
            normalized_score = max(
                0.0,
                min(
                    1.0,
                    0.85 * normalized_score * observed_multiplier * distance_multiplier
                    + 0.15 * unobserved_gain_norm,
                ),
            )
        raw_value = float(normalized_score if raw_score is None else raw_score)
        risk_metrics = _candidate_runtime_risk_metrics(
            cells=public_cells,
            starts=starts,
            base_assignments=base_assignments,
            volume=volume,
            desc=desc,
            agent_id=int(agent_id),
            candidate_pos=int(pos),
            candidate_observed=bool(candidate_observed),
            candidate_unobserved_info_gain_norm=float(
                unobserved_info_gain[int(pos)] / max_unobserved_info_gain
            ),
            agent_assigned_cell_age=int(
                assigned_cell_ages[int(agent_id)]
                if assigned_cell_ages is not None and int(agent_id) < len(assigned_cell_ages)
                else 0
            ),
            agent_recent_retask=bool(int(agent_id) in recent_retask_agents),
        )
        payload = candidates_by_key.get(key)
        if payload is None:
            payload = {
                "agent_id": int(agent_id),
                "action_type": action_type,
                "candidate_sources": [],
                "public_cell_list_position": int(pos),
                "public_cell_index": int(public_cells[int(pos)].index),
                "public_cell_xyz": [float(value) for value in public_cells[int(pos)].xyz[:3]],
                "altitude_m": float(public_cells[int(pos)].xyz[2]),
                "base_public_cell_list_position": int(base_pos),
                "base_public_cell_index": int(public_cells[base_pos].index),
                "heuristic_score": float(normalized_score),
                "heuristic_score_normalized": float(normalized_score),
                "heuristic_raw_score_max": float(raw_value),
                "candidate_public_cell_observed": bool(candidate_observed),
                "base_public_cell_observed": bool(int(base_pos) in observed_positions),
                "candidate_unobserved_info_gain_norm": float(
                    unobserved_info_gain[int(pos)] / max_unobserved_info_gain
                ),
                "agent_assigned_cell_age_updates": int(
                    assigned_cell_ages[int(agent_id)]
                    if assigned_cell_ages is not None and int(agent_id) < len(assigned_cell_ages)
                    else 0
                ),
                "agent_recent_retask": bool(int(agent_id) in recent_retask_agents),
                "decision_context": str(decision_context),
                "candidate_risk_metrics": dict(risk_metrics),
                "hard_negative_pressure": float(risk_metrics["hard_negative_pressure"]),
                "candidate_source_scores": {},
                "candidate_source_raw_scores": {},
                "candidate_source_ranks": {},
                "source_rank": int(source_rank),
                "target_coordinates_used": False,
                "metadata": {},
            }
            candidates_by_key[key] = payload
        else:
            payload["candidate_risk_metrics"] = dict(risk_metrics)
            payload["hard_negative_pressure"] = float(risk_metrics["hard_negative_pressure"])
        if source not in payload["candidate_sources"]:
            payload["candidate_sources"].append(source)
        existing_metadata = dict(payload.get("metadata") or {})
        existing_route_owner = str(existing_metadata.get("route_contract_owner_source") or "")
        # A single endpoint can be proposed by more than one source.  Once the
        # diffusion source has installed its stitched public route, subsequent
        # source annotations must not replace that route with a direct endpoint
        # route.  Otherwise the CandidateSet would still claim diffusion lineage
        # while forced replay executes a different route semantic.
        preserve_diffusion_route = bool(
            source != "diffusion_route_proposal"
            and existing_route_owner == "diffusion_route_proposal"
        )
        route_details = _route_details(int(agent_id), int(pos))
        if route_details and not preserve_diffusion_route:
            route_cells = [int(value) for value in list(route_details.get("route_cells") or [])]
            route_report = dict(route_details.get("route_report") or {})
            sampled_diffusion_chain = (
                diffusion_source_chains.get((int(agent_id), int(pos)))
                if source == "diffusion_route_proposal"
                else None
            )
            if source == "diffusion_route_proposal" and sampled_diffusion_chain:
                sampled = [int(value) for value in sampled_diffusion_chain]
                stitched_route: list[int] = []
                stitched_cost = 0.0
                first_details = _route_details(int(agent_id), int(sampled[0]))
                first_route = [int(value) for value in list(first_details.get("route_cells") or [])]
                first_report = dict(first_details.get("route_report") or {})
                stitch_valid = bool(first_report.get("route_found", False)) and bool(first_route)
                if stitch_valid:
                    stitched_route.extend(first_route)
                    stitched_cost += float(
                        first_report.get("route_cost_m", first_report.get("route_length_m", 0.0))
                        or 0.0
                    )
                for left, right in zip(sampled, sampled[1:]):
                    segment, segment_cost = shortest_graph_route(
                        public_route_graph or {},
                        start_cell=int(left),
                        goal_cells=[int(right)],
                    )
                    if not segment or not math.isfinite(float(segment_cost)):
                        stitch_valid = False
                        break
                    if stitched_route and int(stitched_route[-1]) == int(segment[0]):
                        stitched_route.extend(int(value) for value in segment[1:])
                    else:
                        stitched_route.extend(int(value) for value in segment)
                    stitched_cost += float(segment_cost)
                if stitch_valid and stitched_route and int(stitched_route[-1]) == int(pos):
                    stitched_length = route_length_m(
                        stitched_route,
                        public_cell_xyz=cell_xyz,
                        start_xyz=starts[int(agent_id)],
                    )
                    route_cells = stitched_route
                    route_report = {
                        "route_found": True,
                        "route_mode": "diffusion_sampled_waypoints_stitched_on_public_graph",
                        "route_start_cell_index": int(stitched_route[0]),
                        "route_goal_cell_index": int(pos),
                        "route_edge_count": int(max(1, len(stitched_route) - 1)),
                        "route_length_m": float(stitched_length),
                        "route_cost_m": float(stitched_cost),
                        "route_geometry_source": "current_public_route_graph",
                        "fallback_used": False,
                        "failure_reason": "",
                        "public_route_inputs_only": True,
                    }
                else:
                    route_cells = []
                    route_report = {
                        "route_found": False,
                        "route_mode": "diffusion_sampled_waypoints_stitch_failed",
                        "route_goal_cell_index": int(pos),
                        "route_length_m": 0.0,
                        "route_cost_m": 0.0,
                        "fallback_used": False,
                        "failure_reason": "diffusion_sampled_route_not_executable_on_public_graph",
                        "public_route_inputs_only": True,
                    }
            route_contract = build_public_route_contract(
                agent_id=int(agent_id),
                candidate_route_cells=route_cells,
                candidate_route_report=route_report,
                current_route_chains=(
                    [list(route) for route in current_route_chains]
                    if current_route_chains is not None
                    else [[int(value)] for value in base_assignments]
                ),
                starts=starts,
                public_cell_xyz=cell_xyz,
                public_route_graph=public_route_graph or {},
                observed_cell_positions=set(observed_positions),
                sensor_radius_m=float(sensor_radius_m),
                max_distance_per_policy_update_m=max(1.0e-6, float(max_distance_per_policy_update_m)),
                decision_update_index=int(policy_update_index),
                primary_horizon_update=int(primary_horizon_update),
                terminal_horizon_update=int(terminal_horizon_update),
                source_sampled_route_cells=sampled_diffusion_chain,
                public_visibility_relation=public_visibility_relation,
                public_viewpoint_visibility_query=public_viewpoint_visibility_query,
                camera_frames_per_policy_update=int(camera_frames_per_policy_update),
                camera_yaw_rate_deg_per_policy_update=float(camera_yaw_rate_deg_per_policy_update),
                camera_mount_offset_body_m=camera_mount_offset_body_m,
                camera_optical_yaw_offset_deg=float(camera_optical_yaw_offset_deg),
            )
            if source == LEGACY_ROUTE_SOURCE:
                route_contract = annotate_stochastic_route_contract(route_contract)
            metadata = dict(payload.get("metadata") or {})
            route_contract["route_contract_owner_source"] = str(source)
            metadata["public_route_contract"] = route_contract
            metadata["route_contract_owner_source"] = str(source)
            payload["metadata"] = metadata
        payload["candidate_source_scores"][str(source)] = float(normalized_score)
        payload["candidate_source_raw_scores"][str(source)] = float(raw_value)
        payload["candidate_source_ranks"][str(source)] = min(
            int(payload["candidate_source_ranks"].get(str(source), int(source_rank))),
            int(source_rank),
        )
        payload["heuristic_score"] = max(float(payload["heuristic_score"]), float(normalized_score))
        payload["heuristic_score_normalized"] = float(payload["heuristic_score"])
        payload["heuristic_raw_score_max"] = max(float(payload["heuristic_raw_score_max"]), float(raw_value))
        payload["source_rank"] = min(int(payload["source_rank"]), int(source_rank))
        if payload["action_type"] == "continue" and action_type != "continue":
            payload["action_type"] = action_type

    for agent_id in agent_ids:
        base_pos = int(base_assignments[int(agent_id)])
        for source_rank, (pos, raw_score) in enumerate(
            _route_feasible_ranked_positions(
                "continue_current_route",
                int(agent_id),
                [(int(base_pos), 0.05)],
                1,
            )
        ):
            add_candidate(
                agent_id,
                pos,
                "continue_current_route",
                heuristic_score=float(raw_score),
                source_rank=int(source_rank),
                raw_score=float(raw_score),
            )
        for source in SOURCES:
            if source in {
                "continue_current_route",
                "descriptor_cell_ranker_candidate",
                "graph_attention_candidate",
                "diffusion_route_proposal",
            }:
                continue
            ranked = _rank_positions(
                cells=public_cells,
                cell_features=cell_features,
                starts=starts,
                base_assignments=base_assignments,
                info_gain=info_gain,
                agent_id=int(agent_id),
                desc=desc,
                source=source,
                top_k=source_rank_pool_size,
                volume=volume,
                observed_positions=observed_positions,
                unobserved_info_gain=unobserved_info_gain,
                assigned_cell_ages=assigned_cell_ages,
                recent_retask_agents=recent_retask_agents,
            )
            ranked = _route_feasible_ranked_positions(source, int(agent_id), ranked, top_k)
            for source_rank, (pos, norm_score, raw_score) in enumerate(_normalize_scored_positions(ranked)):
                add_candidate(
                    agent_id,
                    pos,
                    source,
                    heuristic_score=float(norm_score),
                    source_rank=int(source_rank),
                    raw_score=float(raw_score),
                )
        graph_attention_positions = _graph_attention_positions(
            cells=public_cells,
            starts=starts,
            base_assignments=base_assignments,
            info_gain=info_gain,
            unobserved_info_gain=unobserved_info_gain,
            agent_id=int(agent_id),
            desc=desc,
            top_k=source_rank_pool_size,
            volume=volume,
        )
        graph_attention_positions = _route_feasible_ranked_positions(
            "graph_attention_candidate",
            int(agent_id),
            graph_attention_positions,
            top_k,
        )
        for source_rank, (pos, raw_score) in enumerate(graph_attention_positions):
            for normalized_pos, norm_score, normalized_raw_score in _normalize_scored_positions(graph_attention_positions):
                if int(normalized_pos) != int(pos):
                    continue
                add_candidate(
                    agent_id,
                    pos,
                    "graph_attention_candidate",
                    heuristic_score=float(norm_score),
                    source_rank=int(source_rank),
                    raw_score=float(normalized_raw_score if math.isfinite(normalized_raw_score) else raw_score),
                )
                break
        diffusion_chains_for_agent: dict[int, list[int]] = {}
        diffusion_positions = _diffusion_route_positions(
            layout_id=layout_id,
            descriptor_pool_index=int(descriptor_pool_index),
            decision_context=str(decision_context),
            cells=public_cells,
            starts=starts,
            base_assignments=base_assignments,
            info_gain=info_gain,
            unobserved_info_gain=unobserved_info_gain,
            agent_id=int(agent_id),
            desc=desc,
            top_k=source_rank_pool_size,
            volume=volume,
            proposal_chains_by_endpoint=diffusion_chains_for_agent,
        )
        for endpoint, chain in diffusion_chains_for_agent.items():
            diffusion_source_chains[(int(agent_id), int(endpoint))] = list(chain)
        diffusion_positions = _route_feasible_ranked_positions(
            "diffusion_route_proposal",
            int(agent_id),
            diffusion_positions,
            source_rank_pool_size,
        )
        for source_rank, (pos, raw_score) in enumerate(diffusion_positions):
            for normalized_pos, norm_score, normalized_raw_score in _normalize_scored_positions(diffusion_positions):
                if int(normalized_pos) != int(pos):
                    continue
                add_candidate(
                    agent_id,
                    pos,
                    "diffusion_route_proposal",
                    heuristic_score=float(norm_score),
                    source_rank=int(source_rank),
                    raw_score=float(normalized_raw_score if math.isfinite(normalized_raw_score) else raw_score),
                )
                break
        ranker_positions_for_agent = _route_feasible_ranked_positions(
            "descriptor_cell_ranker_candidate",
            int(agent_id),
            ranker_positions,
            int(descriptor_cell_ranker_top_k_per_agent),
        )
        for source_rank, (pos, norm_score, raw_score) in enumerate(_normalize_scored_positions(ranker_positions_for_agent)):
            add_candidate(
                agent_id,
                pos,
                "descriptor_cell_ranker_candidate",
                heuristic_score=float(norm_score),
                source_rank=int(source_rank),
                raw_score=float(raw_score),
            )

    ranked_candidates = sorted(
        candidates_by_key.values(),
        key=lambda item: (
            float(item["heuristic_score"]),
            -int(item["source_rank"]),
            -int(item["agent_id"]),
            -int(item["public_cell_list_position"]),
        ),
        reverse=True,
    )
    max_candidates = max(1, int(max_candidates_per_decision))
    selected_keys: set[tuple[int, int, str]] = set()
    candidates: list[dict[str, Any]] = []

    def keep_candidate(candidate: dict[str, Any]) -> None:
        if len(candidates) >= max_candidates:
            return
        metadata = dict(candidate.get("metadata") or {})
        key = (
            int(candidate["agent_id"]),
            int(candidate["public_cell_list_position"]),
            "diffusion_bound_route"
            if str(metadata.get("route_contract_owner_source") or "")
            == "diffusion_route_proposal"
            else "endpoint_action",
        )
        if key in selected_keys:
            return
        selected_keys.add(key)
        candidates.append(candidate)

    source_rank_buckets: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    continue_candidates: list[dict[str, Any]] = []
    for candidate in ranked_candidates:
        if "continue_current_route" in candidate["candidate_sources"]:
            continue_candidates.append(candidate)
        for source in candidate["candidate_sources"]:
            source_rank_buckets[(str(source), int(candidate["agent_id"]), int(candidate["source_rank"]))].append(candidate)
    for bucket in source_rank_buckets.values():
        bucket.sort(
            key=lambda item: (
                float(item["heuristic_score"]),
                -int(item["public_cell_list_position"]),
            ),
            reverse=True,
        )

    for candidate in continue_candidates:
        keep_candidate(candidate)

    non_continue_sources = sorted(
        {
            str(source)
            for candidate in ranked_candidates
            for source in candidate.get("candidate_sources", [])
            if str(source) != "continue_current_route"
        }
    )
    remaining_after_continue = max(0, max_candidates - len(candidates))
    per_source_budget = max(1, remaining_after_continue // max(1, len(non_continue_sources)))
    source_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for candidate in ranked_candidates:
        for source in candidate["candidate_sources"]:
            if source == "continue_current_route":
                continue
            source_buckets[str(source)].append(candidate)
    for source in non_continue_sources:
        bucket = source_buckets.get(source, [])
        if source == LEGACY_ROUTE_SOURCE:
            bucket = rank_stochastic_route_candidates(bucket)
        else:
            bucket.sort(
                key=lambda item: (
                    -int(item["source_rank"]),
                    float(item["heuristic_score"]),
                    -int(item["agent_id"]),
                    -int(item["public_cell_list_position"]),
                ),
                reverse=True,
            )
        for candidate in bucket[:per_source_budget]:
            keep_candidate(candidate)
    for candidate in ranked_candidates:
        keep_candidate(candidate)
    if not candidates:
        raise ValueError("No candidate actions generated")

    serial_for_hash: list[dict[str, Any]] = []
    for candidate in candidates:
        candidate["primary_source"] = _primary_source(candidate)
        _annotate_candidate_policy_fields(
            candidate,
            heuristic_default_policy=str(heuristic_default_policy),
            decision_context=str(decision_context),
        )
        candidate["action_id"] = (
            f"{layout_id}|d{int(descriptor_pool_index)}|"
            f"a{int(candidate['agent_id'])}|p{int(candidate['public_cell_list_position'])}|"
            f"{'+'.join(sorted(candidate['candidate_sources']))}"
        )
        candidate["candidate_feature"] = _candidate_feature(
            action_type=str(candidate["action_type"]),
            sources=[str(value) for value in candidate["candidate_sources"]],
            decision_context=str(decision_context),
            agent_id=int(candidate["agent_id"]),
            agent_count=agent_count,
            candidate_pos=int(candidate["public_cell_list_position"]),
            base_pos=int(candidate["base_public_cell_list_position"]),
            cells=public_cells,
            cell_features=cell_features,
            starts=starts,
            volume=volume,
            info_gain=info_gain,
            heuristic_score=float(candidate["heuristic_score"]),
            source_rank=int(candidate["source_rank"]),
            source_scores={str(key): float(value) for key, value in candidate.get("candidate_source_scores", {}).items()},
            source_ranks={str(key): int(value) for key, value in candidate.get("candidate_source_ranks", {}).items()},
            max_source_rank=max_source_rank,
            agent_assigned_cell_age=int(candidate.get("agent_assigned_cell_age_updates", 0) or 0),
            agent_recent_retask=bool(candidate.get("agent_recent_retask", False)),
            candidate_observed=bool(candidate.get("candidate_public_cell_observed", False)),
            base_observed=bool(candidate.get("base_public_cell_observed", False)),
            candidate_unobserved_info_gain_norm=float(
                candidate.get("candidate_unobserved_info_gain_norm", 1.0) or 0.0
            ),
            heuristic_default_score=float(candidate.get("heuristic_default_score", 0.0) or 0.0),
            rl_opportunity_candidate=bool(candidate.get("rl_opportunity_candidate", False)),
        )
        serial_for_hash.append(
            {
                "action_id": candidate["action_id"],
                "agent_id": int(candidate["agent_id"]),
                "action_type": str(candidate["action_type"]),
                "candidate_sources": sorted(str(value) for value in candidate["candidate_sources"]),
                "primary_source": str(candidate["primary_source"]),
                "public_cell_list_position": int(candidate["public_cell_list_position"]),
                "altitude_m": round(float(candidate["altitude_m"]), 4),
            }
        )

    f9_ambiguity_summary = _annotate_f9_public_state_ambiguity_pairs(candidates)

    heuristic_index, heuristic_candidate = max(
        enumerate(candidates),
        key=lambda item: (
            float(item[1].get("heuristic_default_score", item[1]["heuristic_score"])),
            -int(item[1]["source_rank"]),
            -int(item[0]),
        ),
    )
    heuristic_route_contract = dict(
        dict(heuristic_candidate.get("metadata") or {}).get("public_route_contract") or {}
    )
    predecision_routes = (
        [list(route) for route in current_route_chains]
        if current_route_chains is not None
        else [[int(value)] for value in base_assignments]
    )
    while len(predecision_routes) < len(starts):
        predecision_routes.append([])
    counterfactual_default_routes = [list(route) for route in predecision_routes]
    heuristic_agent = int(heuristic_candidate.get("agent_id", -1))
    heuristic_route_cells = [
        int(value) for value in list(heuristic_route_contract.get("proposal_route_cells") or [])
    ]
    if 0 <= heuristic_agent < len(counterfactual_default_routes) and heuristic_route_cells:
        counterfactual_default_routes[heuristic_agent] = heuristic_route_cells
    # Recompute diffusion regret against the exact same-state heuristic-default
    # team route, not merely against the selected drone's pre-decision endpoint.
    for candidate in candidates:
        if "diffusion_route_proposal" not in set(str(value) for value in candidate.get("candidate_sources", [])):
            continue
        metadata = dict(candidate.get("metadata") or {})
        prior_contract = dict(metadata.get("public_route_contract") or {})
        proposal_route_cells = [
            int(value) for value in list(prior_contract.get("proposal_route_cells") or [])
        ]
        proposal_route_report = dict(prior_contract.get("proposal_route_report") or {})
        if not proposal_route_cells or not proposal_route_report:
            continue
        metadata["public_route_contract"] = annotate_stochastic_route_contract(build_public_route_contract(
            agent_id=int(candidate.get("agent_id", -1)),
            candidate_route_cells=proposal_route_cells,
            candidate_route_report=proposal_route_report,
            current_route_chains=predecision_routes,
            counterfactual_default_route_chains=counterfactual_default_routes,
            starts=starts,
            public_cell_xyz=cell_xyz,
            public_route_graph=public_route_graph or {},
            observed_cell_positions=set(observed_positions),
            sensor_radius_m=float(sensor_radius_m),
            max_distance_per_policy_update_m=max(1.0e-6, float(max_distance_per_policy_update_m)),
            decision_update_index=int(policy_update_index),
            primary_horizon_update=int(primary_horizon_update),
            terminal_horizon_update=int(terminal_horizon_update),
            source_sampled_route_cells=list(prior_contract.get("source_sampled_route_cells") or []),
            public_visibility_relation=public_visibility_relation,
        ))
        metadata["public_route_contract"]["counterfactual_default_action_id"] = str(
            heuristic_candidate.get("action_id") or ""
        )
        metadata["public_route_contract"]["route_contract_owner_source"] = (
            "diffusion_route_proposal"
        )
        metadata["route_contract_owner_source"] = "diffusion_route_proposal"
        candidate["metadata"] = metadata
    diagnostics = _candidate_pool_diagnostics(
        candidates,
        heuristic_index=int(heuristic_index),
    )
    route_feasibility_by_source: dict[str, dict[str, Any]] = {}
    for row in route_feasibility_by_source_agent.values():
        source = str(row["source"])
        aggregate = route_feasibility_by_source.setdefault(
            source,
            {
                "source_ranked_position_count": 0,
                "route_reachable_position_count": 0,
                "route_unreachable_position_count": 0,
                "retained_position_count": 0,
                "source_quota": int(row["source_quota"]),
                "agents_with_full_quota": 0,
                "agent_count": 0,
            },
        )
        for key in (
            "source_ranked_position_count",
            "route_reachable_position_count",
            "route_unreachable_position_count",
            "retained_position_count",
        ):
            aggregate[key] += int(row[key])
        aggregate["agents_with_full_quota"] += int(bool(row["source_quota_satisfied"]))
        aggregate["agent_count"] += 1
    return {
        "candidate_actions": candidates,
        "candidate_action_count": int(len(candidates)),
        "candidate_action_sources": sorted(
            {source for candidate in candidates for source in candidate["candidate_sources"]}
        ),
        "candidate_set_hash": _sha256_text(json.dumps(serial_for_hash, sort_keys=True, separators=(",", ":")))[:16],
        "serial_for_hash": serial_for_hash,
        "heuristic_default_action_index": int(heuristic_index),
        "heuristic_default_action_id": str(heuristic_candidate["action_id"]),
        "desc_prime_hash": _descriptor_hash(desc),
        "candidate_feature_names": _feature_names(),
        "candidate_feature_dim": int(len(_feature_names())),
        "heuristic_default_policy": str(heuristic_default_policy),
        "rl_opportunity_candidate_count": int(
            sum(1 for candidate in candidates if bool(candidate.get("rl_opportunity_candidate", False)))
        ),
        "hard_negative_candidate_count": int(
            sum(1 for candidate in candidates if bool(candidate.get("hard_negative_candidate", False)))
        ),
        "rl_headroom_gap_threshold": float(diagnostics["rl_headroom_gap_threshold"]),
        "rl_headroom_candidate_count": int(diagnostics["rl_headroom_candidate_count"]),
        "semantic_hard_negative_candidate_count": int(diagnostics["semantic_hard_negative_candidate_count"]),
        "semantic_mixed_opportunity_candidate_count": int(
            diagnostics["semantic_mixed_opportunity_candidate_count"]
        ),
        "conservative_candidate_count": int(diagnostics["conservative_candidate_count"]),
        "mixed_opportunity_conservative_candidate_count": int(
            diagnostics["mixed_opportunity_conservative_candidate_count"]
        ),
        "max_hard_negative_pressure": float(diagnostics["max_hard_negative_pressure"]),
        "heuristic_default_has_conservative_source": bool(
            diagnostics["heuristic_default_has_conservative_source"]
        ),
        "heuristic_default_is_rl_opportunity_candidate": bool(
            diagnostics["heuristic_default_is_rl_opportunity_candidate"]
        ),
        "heuristic_default_hard_negative_candidate": bool(
            diagnostics["heuristic_default_hard_negative_candidate"]
        ),
        "candidate_source_route_feasibility_audit": {
            "schema": "md_qd_swarm_t32_candidate_source_route_feasibility_v1",
            "policy": "rank_all_public_positions_then_route_filter_then_fill_source_quota",
            "route_feasibility_predicate_supplied": bool(candidate_route_feasible is not None),
            "route_detail_contract_supplied": bool(candidate_route_details is not None),
            "public_route_regret_schema": PUBLIC_ROUTE_REGRET_SCHEMA,
            "source_rank_pool_size": int(source_rank_pool_size),
            "by_source": dict(sorted(route_feasibility_by_source.items())),
            "by_source_agent": dict(sorted(route_feasibility_by_source_agent.items())),
        },
        **f9_ambiguity_summary,
    }


def _build_decision(
    *,
    density_row: dict[str, Any],
    public_manifest_path: Path,
    manifest_cache: dict[str, Any],
    cell_ranker: T32DescriptorCellRanker | None,
    cell_ranker_device: torch.device | None,
    args: argparse.Namespace,
    decision_context: str = "initial_route_start",
    observed_cell_indices: set[int] | None = None,
    assigned_cell_ages: list[int] | None = None,
    recent_retask_agent_ids: set[int] | None = None,
) -> dict[str, Any]:
    public, cells, cell_features, starts, base_assignments, volume, info_gain = manifest_cache[str(public_manifest_path)]
    desc = [float(value) for value in density_row["teacher_desc_prime_style"]]
    soft_scores = _soft_score_map(density_row)
    allowed_agent_ids: list[int] | None = None
    if (
        str(decision_context) == "runtime_retask"
        and bool(args.runtime_hard_exclude_recent_retask_agents)
        and recent_retask_agent_ids
    ):
        blocked_agents = {int(value) for value in recent_retask_agent_ids}
        filtered_agents = [
            int(agent_id)
            for agent_id in range(len(starts))
            if int(agent_id) not in blocked_agents
        ]
        if filtered_agents:
            allowed_agent_ids = filtered_agents
    pool = build_live_candidate_action_pool(
        layout_id=str(density_row.get("layout_id")),
        descriptor_pool_index=int(density_row.get("density_descriptor_pool_index", -1)),
        desc=desc,
        public_manifest=public,
        public_cells=cells,
        cell_features=cell_features,
        starts=starts,
        base_assignments=base_assignments,
        volume=volume,
        info_gain=info_gain,
        cell_ranker=cell_ranker,
        cell_ranker_device=cell_ranker_device,
        candidate_top_k_per_source=int(args.candidate_top_k_per_source),
        descriptor_cell_ranker_top_k_per_agent=int(args.descriptor_cell_ranker_top_k_per_agent),
        max_candidates_per_decision=int(args.max_candidates_per_decision),
        allowed_agent_ids=allowed_agent_ids,
        observed_cell_indices=observed_cell_indices,
        assigned_cell_ages=assigned_cell_ages,
        recent_retask_agent_ids=recent_retask_agent_ids,
        decision_context=str(decision_context),
        heuristic_default_policy=str(args.heuristic_default_policy),
    )
    candidates = [dict(candidate) for candidate in pool["candidate_actions"]]
    xmin, xmax, ymin, ymax, zmin, zmax = volume[:6]
    diag = max(1.0e-6, _distance3((xmin, ymin, zmin), (xmax, ymax, zmax)))
    for candidate in candidates:
        density_score = float(soft_scores.get(int(candidate["public_cell_list_position"]), 0.0))
        agent_id = int(candidate["agent_id"])
        candidate_pos = int(candidate["public_cell_list_position"])
        base_pos = int(candidate["base_public_cell_list_position"])
        start_xyz = tuple(float(value) for value in starts[agent_id][:3])
        candidate_xyz = tuple(float(value) for value in cells[candidate_pos].xyz[:3])
        base_xyz = tuple(float(value) for value in cells[base_pos].xyz[:3])
        start_distance_norm = min(1.0, _distance3(start_xyz, candidate_xyz) / diag)
        base_distance_norm = min(1.0, _distance3(base_xyz, candidate_xyz) / diag)
        agent_cost_norm = min(1.0, 0.35 * start_distance_norm + 0.65 * base_distance_norm)
        observed_penalty = 0.25 if bool(candidate.get("candidate_public_cell_observed", False)) else 1.0
        unobserved_priority = float(candidate.get("candidate_unobserved_info_gain_norm", 1.0) or 0.0)
        context_is_runtime = str(decision_context) == "runtime_retask"
        cost_weight = 0.55 if context_is_runtime else 0.25
        age_norm = min(1.0, max(0.0, float(candidate.get("agent_assigned_cell_age_updates", 0) or 0) / 96.0))
        continuity_bonus = 0.0
        if context_is_runtime and str(candidate.get("action_type", "")) == "continue":
            continuity_bonus = 0.004 * (1.0 - age_norm)
        recent_retask_penalty = (
            0.65
            if context_is_runtime and bool(candidate.get("agent_recent_retask", False))
            else 1.0
        )
        proxy_teacher_score = float(
            density_score
            * observed_penalty
            * (1.0 - cost_weight * agent_cost_norm)
            * (0.80 + 0.20 * max(0.0, min(1.0, unobserved_priority)))
            * recent_retask_penalty
            + continuity_bonus
        )
        candidate["teacher_public_cell_density_score"] = float(density_score)
        candidate["teacher_agent_cost_norm"] = float(agent_cost_norm)
        candidate["teacher_observed_penalty"] = float(observed_penalty)
        candidate["proxy_teacher_score"] = float(proxy_teacher_score)
        candidate["teacher_score"] = float(proxy_teacher_score)

    label_index, label_candidate = max(
        enumerate(candidates),
        key=lambda item: (
            float(item[1]["teacher_score"]),
            float(item[1]["heuristic_score"]),
            -int(item[0]),
        ),
    )
    heuristic_index = int(pool["heuristic_default_action_index"])
    heuristic_candidate = candidates[heuristic_index]
    return {
        "schema": "md_qd_swarm_t32_candidate_action_decision_v1",
        "label_level": "L1_proxy_warm_start",
        "training_stage_allowed": "C1_heuristic_warm_start_only",
        "closed_loop_return_label": False,
        "true_rl_label": False,
        "teacher_source": "public_candidate_actions_with_evaluator_density_selection_labels",
        "proxy_teacher_score_source": "public_candidate_actions_with_evaluator_density_selection_labels",
        "policy_may_load_this_sample": False,
        "planner_may_load_this_sample": False,
        "hidden_target_coordinates_redacted": True,
        "public_manifest": str(density_row["public_manifest"]),
        "public_manifest_sha256": str(density_row.get("public_manifest_sha256") or _sha256_file(public_manifest_path)),
        "hidden_manifest_sha256": str(density_row.get("hidden_manifest_sha256") or ""),
        "layout_id": str(density_row.get("layout_id")),
        "layout_seed": int(density_row.get("layout_seed", -1)),
        "target_count": int(density_row.get("target_count", 32)),
        "density_descriptor_pool_index": int(density_row.get("density_descriptor_pool_index", -1)),
        "decision_context": str(decision_context),
        "runtime_observed_cell_count": int(len(observed_cell_indices or set())),
        "runtime_recent_retask_agent_ids": sorted(int(value) for value in (recent_retask_agent_ids or set())),
        "runtime_hard_exclude_recent_retask_agents": bool(
            str(decision_context) == "runtime_retask" and args.runtime_hard_exclude_recent_retask_agents
        ),
        "runtime_allowed_agent_ids": (
            list(range(len(starts)))
            if allowed_agent_ids is None
            else [int(value) for value in allowed_agent_ids]
        ),
        "desc_prime": desc,
        "desc_prime_hash": str(pool["desc_prime_hash"]),
        "candidate_action_count": int(len(candidates)),
        "candidate_action_sources": list(pool["candidate_action_sources"]),
        "rl_opportunity_candidate_count": int(pool.get("rl_opportunity_candidate_count", 0) or 0),
        "hard_negative_candidate_count": int(pool.get("hard_negative_candidate_count", 0) or 0),
        "rl_headroom_gap_threshold": float(pool.get("rl_headroom_gap_threshold", DEFAULT_RL_HEADROOM_GAP) or DEFAULT_RL_HEADROOM_GAP),
        "rl_headroom_candidate_count": int(pool.get("rl_headroom_candidate_count", 0) or 0),
        "semantic_hard_negative_candidate_count": int(
            pool.get("semantic_hard_negative_candidate_count", 0) or 0
        ),
        "semantic_mixed_opportunity_candidate_count": int(
            pool.get("semantic_mixed_opportunity_candidate_count", 0) or 0
        ),
        "conservative_candidate_count": int(pool.get("conservative_candidate_count", 0) or 0),
        "mixed_opportunity_conservative_candidate_count": int(
            pool.get("mixed_opportunity_conservative_candidate_count", 0) or 0
        ),
        "max_hard_negative_pressure": float(pool.get("max_hard_negative_pressure", 0.0) or 0.0),
        "heuristic_default_has_conservative_source": bool(
            pool.get("heuristic_default_has_conservative_source", False)
        ),
        "heuristic_default_is_rl_opportunity_candidate": bool(
            pool.get("heuristic_default_is_rl_opportunity_candidate", False)
        ),
        "candidate_set_hash": str(pool["candidate_set_hash"]),
        "label_action_index": int(label_index),
        "label_action_id": str(label_candidate["action_id"]),
        "label_proxy_teacher_score": float(label_candidate["proxy_teacher_score"]),
        "label_teacher_score": float(label_candidate["teacher_score"]),
        "heuristic_default_action_index": int(heuristic_index),
        "heuristic_default_action_id": str(heuristic_candidate["action_id"]),
        "heuristic_default_rl_opportunity_candidate": bool(
            heuristic_candidate.get("rl_opportunity_candidate", False)
        ),
        "heuristic_default_hard_negative_candidate": bool(
            heuristic_candidate.get("hard_negative_candidate", False)
        ),
        "heuristic_default_proxy_teacher_score": float(heuristic_candidate["proxy_teacher_score"]),
        "heuristic_default_teacher_score": float(heuristic_candidate["teacher_score"]),
        "heuristic_default_matches_label": bool(int(heuristic_index) == int(label_index)),
        "candidate_actions": candidates,
        "candidate_feature_names": _feature_names(),
        "candidate_feature_dim": int(len(_feature_names())),
        "claim_boundary": [
            "Candidate actions are public-state actions.",
            "proxy_teacher_score is an evaluator-only offline proxy label and must not be loaded by live policy/planner.",
            "Legacy teacher_score is kept only for backward compatibility with older warm-start scripts.",
            "label_action_index is L1 proxy warm-start only; it is not a closed-loop return label and not true RL.",
            "Heuristic default action is copied from the target-free live candidate pool.",
            "This proves H1 data/schema only until an actor selects from the same pool.",
        ],
    }


def _sample_runtime_public_state(
    *,
    cell_count: int,
    agent_count: int,
    rng: random.Random,
    args: argparse.Namespace,
) -> tuple[set[int], list[int], set[int]]:
    frac_min = max(0.0, min(1.0, float(args.runtime_observed_fraction_min)))
    frac_max = max(frac_min, min(1.0, float(args.runtime_observed_fraction_max)))
    observed_fraction = rng.uniform(frac_min, frac_max)
    observed_count = min(int(cell_count), max(0, int(round(float(cell_count) * observed_fraction))))
    observed_positions = set(rng.sample(range(int(cell_count)), observed_count)) if observed_count > 0 else set()
    max_age = max(1, int(args.runtime_route_age_max_updates))
    assigned_cell_ages = [int(rng.randint(0, max_age)) for _ in range(int(agent_count))]
    recent_count = min(int(agent_count), max(0, int(args.runtime_recent_retask_agent_count)))
    recent_retask_agent_ids = (
        set(int(value) for value in rng.sample(range(int(agent_count)), recent_count))
        if recent_count > 0
        else set()
    )
    return observed_positions, assigned_cell_ages, recent_retask_agent_ids


def build_dataset(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    density_path = _resolve(args.density_teacher_samples_jsonl)
    rows = _read_jsonl(density_path)
    rng = random.Random(int(args.shuffle_seed))
    if bool(args.shuffle_before_max_density_rows):
        rng.shuffle(rows)
    if int(args.skip_density_rows) > 0:
        rows = rows[int(args.skip_density_rows) :]
    if int(args.max_density_rows) > 0:
        rows = rows[: int(args.max_density_rows)]
    if len(rows) < int(args.min_density_rows):
        raise ValueError(f"Need at least {args.min_density_rows} density rows, got {len(rows)}")
    for row in rows:
        _validate_density_row(row)

    geometry = _load_opening_aware_audit_geometry(_resolve(args.opening_aware_geometry_dir))
    cell_ranker: T32DescriptorCellRanker | None = None
    cell_ranker_device: torch.device | None = None
    if str(args.descriptor_cell_ranker_checkpoint):
        cell_ranker_device = torch.device(
            "cuda"
            if str(args.descriptor_cell_ranker_device) == "cuda"
            or (str(args.descriptor_cell_ranker_device) == "auto" and torch.cuda.is_available())
            else "cpu"
        )
        cell_ranker = _load_t32_cell_ranker(
            _resolve(args.descriptor_cell_ranker_checkpoint),
            device=cell_ranker_device,
        )
    manifest_cache: dict[str, Any] = {}
    manifest_paths = sorted({str(row["public_manifest"]) for row in rows})
    for manifest in manifest_paths:
        path = _resolve(manifest)
        public, cells, features, starts, assignments, volume = _public_cells_and_features(path, geometry, args)
        info_gain = _info_gain_by_position(cells, sensor_radius_m=float(args.sensor_radius_m))
        manifest_cache[str(path)] = (public, cells, features, starts, assignments, volume, info_gain)

    if bool(args.shuffle_rows):
        rng.shuffle(rows)

    decisions_path = output_dir / "candidate_action_decisions.jsonl"
    decision_count = 0
    positive_label_count = 0
    heuristic_match_count = 0
    candidate_counts: list[int] = []
    source_counts: dict[str, int] = defaultdict(int)
    feature_dim = 0
    context_counts: dict[str, int] = defaultdict(int)
    rl_opportunity_counts: list[int] = []
    hard_negative_counts: list[int] = []
    rl_headroom_counts: list[int] = []
    semantic_hard_negative_counts: list[int] = []
    semantic_mixed_opportunity_counts: list[int] = []
    conservative_candidate_counts: list[int] = []
    mixed_opportunity_conservative_counts: list[int] = []
    max_hard_negative_pressures: list[float] = []
    heuristic_default_rl_opportunity_count = 0
    heuristic_default_hard_negative_count = 0
    heuristic_default_conservative_count = 0
    with decisions_path.open("w", encoding="utf-8") as stream:
        for row in rows:
            public_path = _resolve(str(row["public_manifest"]))
            public, cells, _features, starts, _assignments, _volume, _info_gain = manifest_cache[str(public_path)]
            copy_count = 1 + max(0, int(args.runtime_state_augmentation_copies))
            for copy_index in range(copy_count):
                if copy_index == 0:
                    decision_context = "initial_route_start"
                    observed_positions: set[int] = set()
                    assigned_cell_ages = [0 for _ in starts]
                    recent_retask_agent_ids: set[int] = set()
                else:
                    decision_context = "runtime_retask"
                    observed_positions, assigned_cell_ages, recent_retask_agent_ids = _sample_runtime_public_state(
                        cell_count=len(cells),
                        agent_count=len(starts),
                        rng=rng,
                        args=args,
                    )
                decision = _build_decision(
                    density_row=row,
                    public_manifest_path=public_path,
                    manifest_cache=manifest_cache,
                    cell_ranker=cell_ranker,
                    cell_ranker_device=cell_ranker_device,
                    args=args,
                    decision_context=decision_context,
                    observed_cell_indices=observed_positions,
                    assigned_cell_ages=assigned_cell_ages,
                    recent_retask_agent_ids=recent_retask_agent_ids,
                )
                stream.write(json.dumps(decision, sort_keys=True, separators=(",", ":")) + "\n")
                decision_count += 1
                context_counts[str(decision_context)] += 1
                positive_label_count += int(float(decision["label_teacher_score"]) > 0.0)
                heuristic_match_count += int(bool(decision["heuristic_default_matches_label"]))
                rl_opportunity_counts.append(int(decision.get("rl_opportunity_candidate_count", 0) or 0))
                hard_negative_counts.append(int(decision.get("hard_negative_candidate_count", 0) or 0))
                rl_headroom_counts.append(int(decision.get("rl_headroom_candidate_count", 0) or 0))
                semantic_hard_negative_counts.append(
                    int(decision.get("semantic_hard_negative_candidate_count", 0) or 0)
                )
                semantic_mixed_opportunity_counts.append(
                    int(decision.get("semantic_mixed_opportunity_candidate_count", 0) or 0)
                )
                conservative_candidate_counts.append(int(decision.get("conservative_candidate_count", 0) or 0))
                mixed_opportunity_conservative_counts.append(
                    int(decision.get("mixed_opportunity_conservative_candidate_count", 0) or 0)
                )
                max_hard_negative_pressures.append(float(decision.get("max_hard_negative_pressure", 0.0) or 0.0))
                heuristic_default_rl_opportunity_count += int(
                    bool(decision.get("heuristic_default_rl_opportunity_candidate", False))
                )
                heuristic_default_hard_negative_count += int(
                    bool(decision.get("heuristic_default_hard_negative_candidate", False))
                )
                heuristic_default_conservative_count += int(
                    bool(decision.get("heuristic_default_has_conservative_source", False))
                )
                candidate_counts.append(int(decision["candidate_action_count"]))
                feature_dim = int(decision["candidate_feature_dim"])
                for source in decision["candidate_action_sources"]:
                    source_counts[str(source)] += 1

    gate_checks = {
        "decision_count_ge_min": decision_count >= int(args.min_decisions),
        "positive_label_decision_count_ge_min": positive_label_count >= int(args.min_positive_label_decisions),
        "layout_count_ge_min": len(manifest_paths) >= int(args.min_layouts),
        "candidate_feature_dim_matches_names": feature_dim == len(_feature_names()),
        "candidate_sources_ge_min": len([key for key, value in source_counts.items() if value > 0]) >= int(args.min_candidate_sources),
        "rl_opportunity_candidates_present": max(rl_opportunity_counts or [0]) > 0,
        "hard_negative_candidates_present": max(hard_negative_counts or [0]) > 0,
        "rl_headroom_candidates_present": max(rl_headroom_counts or [0]) > 0,
        "semantic_hard_negative_candidates_present": max(semantic_hard_negative_counts or [0]) > 0,
        "semantic_mixed_opportunity_candidates_present": max(semantic_mixed_opportunity_counts or [0]) > 0,
        "policy_planner_may_not_load": True,
        "hidden_coordinates_redacted": True,
    }
    report = {
        "schema": "md_qd_swarm_t32_candidate_action_dataset_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass" if all(gate_checks.values()) else "fail",
        "gate_checks": gate_checks,
        "density_teacher_samples_jsonl": _rel(density_path),
        "density_teacher_samples_sha256": _sha256_file(density_path),
        "output_decisions_jsonl": _rel(decisions_path),
        "layout_count": int(len(manifest_paths)),
        "decision_count": int(decision_count),
        "positive_label_decision_count": int(positive_label_count),
        "heuristic_default_label_match_count": int(heuristic_match_count),
        "heuristic_default_label_match_rate": float(heuristic_match_count / max(1, decision_count)),
        "heuristic_default_rl_opportunity_count": int(heuristic_default_rl_opportunity_count),
        "heuristic_default_rl_opportunity_rate": float(heuristic_default_rl_opportunity_count / max(1, decision_count)),
        "heuristic_default_hard_negative_count": int(heuristic_default_hard_negative_count),
        "heuristic_default_hard_negative_rate": float(heuristic_default_hard_negative_count / max(1, decision_count)),
        "heuristic_default_conservative_count": int(heuristic_default_conservative_count),
        "heuristic_default_conservative_rate": float(heuristic_default_conservative_count / max(1, decision_count)),
        "rl_opportunity_candidate_count_min": int(min(rl_opportunity_counts) if rl_opportunity_counts else 0),
        "rl_opportunity_candidate_count_max": int(max(rl_opportunity_counts) if rl_opportunity_counts else 0),
        "hard_negative_candidate_count_min": int(min(hard_negative_counts) if hard_negative_counts else 0),
        "hard_negative_candidate_count_max": int(max(hard_negative_counts) if hard_negative_counts else 0),
        "rl_headroom_candidate_count_min": int(min(rl_headroom_counts) if rl_headroom_counts else 0),
        "rl_headroom_candidate_count_max": int(max(rl_headroom_counts) if rl_headroom_counts else 0),
        "semantic_hard_negative_candidate_count_min": int(
            min(semantic_hard_negative_counts) if semantic_hard_negative_counts else 0
        ),
        "semantic_hard_negative_candidate_count_max": int(
            max(semantic_hard_negative_counts) if semantic_hard_negative_counts else 0
        ),
        "semantic_mixed_opportunity_candidate_count_min": int(
            min(semantic_mixed_opportunity_counts) if semantic_mixed_opportunity_counts else 0
        ),
        "semantic_mixed_opportunity_candidate_count_max": int(
            max(semantic_mixed_opportunity_counts) if semantic_mixed_opportunity_counts else 0
        ),
        "conservative_candidate_count_min": int(
            min(conservative_candidate_counts) if conservative_candidate_counts else 0
        ),
        "conservative_candidate_count_max": int(
            max(conservative_candidate_counts) if conservative_candidate_counts else 0
        ),
        "mixed_opportunity_conservative_candidate_count_min": int(
            min(mixed_opportunity_conservative_counts) if mixed_opportunity_conservative_counts else 0
        ),
        "mixed_opportunity_conservative_candidate_count_max": int(
            max(mixed_opportunity_conservative_counts) if mixed_opportunity_conservative_counts else 0
        ),
        "max_hard_negative_pressure_min": float(
            min(max_hard_negative_pressures) if max_hard_negative_pressures else 0.0
        ),
        "max_hard_negative_pressure_max": float(
            max(max_hard_negative_pressures) if max_hard_negative_pressures else 0.0
        ),
        "candidate_count_min": int(min(candidate_counts) if candidate_counts else 0),
        "candidate_count_max": int(max(candidate_counts) if candidate_counts else 0),
        "candidate_count_mean": float(sum(candidate_counts) / max(1, len(candidate_counts))),
        "candidate_source_counts": dict(sorted(source_counts.items())),
        "decision_context_counts": dict(sorted(context_counts.items())),
        "runtime_state_augmentation_copies": int(args.runtime_state_augmentation_copies),
        "runtime_observed_fraction_min": float(args.runtime_observed_fraction_min),
        "runtime_observed_fraction_max": float(args.runtime_observed_fraction_max),
        "runtime_route_age_max_updates": int(args.runtime_route_age_max_updates),
        "runtime_recent_retask_agent_count": int(args.runtime_recent_retask_agent_count),
        "runtime_hard_exclude_recent_retask_agents": bool(args.runtime_hard_exclude_recent_retask_agents),
        "candidate_feature_dim": int(feature_dim),
        "candidate_feature_names": _feature_names(),
        "candidate_top_k_per_source": int(args.candidate_top_k_per_source),
        "shuffle_before_max_density_rows": bool(args.shuffle_before_max_density_rows),
        "skip_density_rows": int(args.skip_density_rows),
        "shuffle_rows": bool(args.shuffle_rows),
        "shuffle_seed": int(args.shuffle_seed),
        "public_frontier_staggered_cells_enabled": bool(args.enable_public_frontier_staggered_cells),
        "public_frontier_staggered_fraction": float(args.public_frontier_staggered_fraction),
        "coverage_scan_window_cells": int(args.coverage_scan_window_cells),
        "descriptor_cell_ranker_checkpoint": (
            _rel(_resolve(args.descriptor_cell_ranker_checkpoint))
            if str(args.descriptor_cell_ranker_checkpoint)
            else None
        ),
        "descriptor_cell_ranker_top_k_per_agent": int(args.descriptor_cell_ranker_top_k_per_agent),
        "descriptor_cell_ranker_device": str(cell_ranker_device) if cell_ranker_device is not None else None,
        "candidate_score_contract": (
            "source_local_minmax_normalized_heuristic_score_"
            "source_fair_quota_retention_raw_scores_telemetry_only"
        ),
        "heuristic_default_policy": str(args.heuristic_default_policy),
        "heuristic_default_policy_contract": (
            "legacy_pool_max lets actor-off pick the max candidate score from the whole pool; "
            "fixed_strong_default keeps actor-off on a fixed target-free heuristic while preserving "
            "RL-opportunity candidates for actor-on."
        ),
        "teacher_action_score_contract": "public_density_score_times_mild_agent_route_cost_factor",
        "max_candidates_per_decision": int(args.max_candidates_per_decision),
        "claim_boundary": [
            "This is H1 candidate-action dataset generation, not live RL success.",
            "Hidden target-derived density scores are labels only.",
            "Live rows must prove actor-on and actor-off share candidate_set_hash and differ only in selector.",
        ],
    }
    _write_json(output_dir / "candidate_action_dataset_report.json", report)
    _write_json(output_dir / "gate_decision.json", report)
    return report


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--density-teacher-samples-jsonl", required=True)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--opening-aware-geometry-dir", default=str(DEFAULT_GEOMETRY_DIR))
    parser.add_argument("--max-density-rows", type=int, default=0)
    parser.add_argument(
        "--skip-density-rows",
        type=int,
        default=0,
        help=(
            "Skip this many rows after the optional deterministic pre-shuffle. "
            "Used for parallel dataset shards; it does not change hidden/public contracts."
        ),
    )
    parser.add_argument("--shuffle-before-max-density-rows", action="store_true")
    parser.add_argument("--shuffle-rows", action="store_true")
    parser.add_argument("--shuffle-seed", type=int, default=20260708)
    parser.add_argument("--candidate-top-k-per-source", type=int, default=3)
    parser.add_argument(
        "--heuristic-default-policy",
        choices=HEURISTIC_DEFAULT_POLICY_CHOICES,
        default="fixed_strong_default",
        help=(
            "fixed_strong_default is the Phase03 default: actor-off uses a fixed target-free strong "
            "default while RL/QD can choose opportunity candidates from the same pool. "
            "legacy_pool_max is legacy diagnostic behavior and must be requested explicitly."
        ),
    )
    parser.add_argument("--descriptor-cell-ranker-checkpoint", default="")
    parser.add_argument("--descriptor-cell-ranker-device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--descriptor-cell-ranker-top-k-per-agent", type=int, default=8)
    parser.add_argument("--max-candidates-per-decision", type=int, default=48)
    parser.add_argument("--coverage-scan-window-cells", type=int, default=219)
    parser.add_argument("--coverage-segment-anchor", choices=["start", "center", "end", "directional"], default="directional")
    parser.add_argument("--coverage-segment-direction", choices=["forward", "backward", "split_high_backward"], default="split_high_backward")
    parser.add_argument("--xy-step-m", type=float, default=10.0)
    parser.add_argument("--z-values-m", nargs="*", type=float, default=[9.0, 11.0, 13.0, 15.0])
    parser.add_argument("--obstacle-clearance-m", type=float, default=0.50)
    parser.add_argument("--enable-public-frontier-staggered-cells", action="store_true")
    parser.add_argument("--public-frontier-staggered-fraction", type=float, default=0.5)
    parser.add_argument("--sensor-radius-m", type=float, default=8.0)
    parser.add_argument("--min-density-rows", type=int, default=1)
    parser.add_argument("--min-decisions", type=int, default=1)
    parser.add_argument("--min-positive-label-decisions", type=int, default=1)
    parser.add_argument("--min-layouts", type=int, default=1)
    parser.add_argument("--min-candidate-sources", type=int, default=4)
    parser.add_argument("--runtime-state-augmentation-copies", type=int, default=0)
    parser.add_argument("--runtime-observed-fraction-min", type=float, default=0.10)
    parser.add_argument("--runtime-observed-fraction-max", type=float, default=0.65)
    parser.add_argument("--runtime-route-age-max-updates", type=int, default=96)
    parser.add_argument("--runtime-recent-retask-agent-count", type=int, default=2)
    parser.add_argument(
        "--runtime-hard-exclude-recent-retask-agents",
        action="store_true",
        help=(
            "For runtime-retask augmentation, remove recently retasked agents from "
            "the shared candidate pool when at least one other agent remains. This "
            "matches the live anti-thrashing contract and does not use target coordinates."
        ),
    )
    return parser


def main() -> int:
    report = build_dataset(build_argparser().parse_args())
    print(
        json.dumps(
            {
                "gate_status": report["gate_status"],
                "layout_count": report["layout_count"],
                "decision_count": report["decision_count"],
                "positive_label_decision_count": report["positive_label_decision_count"],
                "candidate_count_mean": report["candidate_count_mean"],
                "rl_opportunity_candidate_count_max": report["rl_opportunity_candidate_count_max"],
                "hard_negative_candidate_count_max": report["hard_negative_candidate_count_max"],
                "heuristic_default_hard_negative_rate": report["heuristic_default_hard_negative_rate"],
                "heuristic_default_label_match_rate": report["heuristic_default_label_match_rate"],
                "output_decisions_jsonl": report["output_decisions_jsonl"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if report["gate_status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
