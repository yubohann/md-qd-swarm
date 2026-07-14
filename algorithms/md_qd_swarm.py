"""Mission-descriptor QD offspring generation.

This module is still intentionally lightweight, but the offspring loop now uses
the paper's actual idea: choose sparse descriptor targets, pick parents that can
reach those regions, then let the causal-credit operator swarm mutate the
relevant gene group.
"""

from __future__ import annotations

from random import Random

from mdqd.candidate import Candidate
from mdqd.official_alignment import official_alignment_score, sarenv_official_metric_score
from mdqd.operators import OperatorSwarm
from mdqd.region_credit import RegionOperatorCredit
from mdqd.search_space import SearchSpace


_REGION_MODES = {
    "region_stagnation",
    "region_stagnation_quality",
    "region_stagnation_prior",
    "region_stagnation_hybrid",
}

_SCOUT_REFINE_MODES = {
    "scout_refine",
    "scout_refine_quality",
    "scout_refine_prior",
    "scout_refine_hybrid",
    "scout_refine_balanced",
    "scout_refine_pvoi",
    "scout_refine_pvoi_gated",
    "scout_refine_e1_local",
    "scout_refine_e1_local_broad",
    "scout_refine_e1_local_refine",
    "scout_refine_city_rule_local",
    "scout_refine_city_rule_frontier",
    "scout_refine_marvel_reachable",
    "scout_refine_marvel_balanced",
    "scout_refine_marvel_direct_executor",
}

_HIGH_RANDOM_MODES = {
    "high_random_immigrant",
}

_CF2X_TARGET_MODES = {
    "cf2x_stratified_target",
    "cf2x_stratified_target_calibrated",
}


def initial_population(space: SearchSpace, *, population_size: int, rng: Random) -> list[Candidate]:
    values = [space.defaults()]
    while len(values) < population_size:
        values.append(space.sample(rng))
    return [
        Candidate.build(
            values=space.repair(item),
            generation=0,
            source="baseline" if idx == 0 else "mdqd_init",
            index=idx,
        )
        for idx, item in enumerate(values)
    ]


def make_offspring(
    records: list[dict],
    space: SearchSpace,
    operators: OperatorSwarm,
    *,
    generation: int,
    count: int,
    rng: Random,
    official_alignment_mode: str = "quality",
    region_credit: RegionOperatorCredit | None = None,
) -> list[Candidate]:
    if not records:
        return initial_population(space, population_size=count, rng=rng)
    ranked = sorted(
        records,
        key=lambda item: official_alignment_score(item, official_alignment_mode),
        reverse=True,
    )
    children: list[Candidate] = []
    for idx in range(count):
        if official_alignment_mode in _CF2X_TARGET_MODES:
            children.append(
                _make_cf2x_stratified_child(
                    records,
                    space,
                    generation=generation,
                    index=idx,
                    rng=rng,
                    official_alignment_mode=official_alignment_mode,
                )
            )
            continue
        if official_alignment_mode in _SCOUT_REFINE_MODES:
            children.append(
                _make_scout_refine_child(
                    ranked,
                    records,
                    space,
                    operators,
                    generation=generation,
                    index=idx,
                    rng=rng,
                    official_alignment_mode=official_alignment_mode,
                    region_credit=region_credit,
                )
            )
            continue
        if official_alignment_mode in _REGION_MODES:
            target, target_kind = _choose_region_stagnation_target(records, rng)
        elif official_alignment_mode in _HIGH_RANDOM_MODES:
            target = _choose_descriptor_target(records, rng)
            target_kind = "high_random"
        else:
            target = _choose_descriptor_target(records, rng)
            target_kind = "empty_or_random"
        parent = _choose_target_parent(ranked, target, rng, official_alignment_mode=official_alignment_mode)
        region_key = region_credit.region_key(target) if region_credit is not None else None
        archive_cell_count = len(_archive_like_cells(records, bins=region_credit.bins)) if region_credit is not None else 0
        operator = (
            region_credit.choose(
                operators.operators,
                region_key,
                rng,
                evaluation_count=len(records),
                archive_cell_count=archive_cell_count,
            )
            if region_credit is not None and region_key is not None
            else operators.choose(rng)
        )
        immigrant_probability = _immigrant_probability(target_kind, official_alignment_mode)
        steering_strength = _steering_strength(target_kind, official_alignment_mode)
        if rng.random() < immigrant_probability:
            values = space.sample(rng)
            source = f"md_qd_swarm_{target_kind}_immigrant"
        else:
            values = operator.apply(parent["values"], space, rng)
            source = f"md_qd_swarm_{target_kind}_offspring"
        values = _steer_towards_descriptor(values, target, space, rng, strength=steering_strength)
        children.append(
            Candidate.build(
                values=values,
                generation=generation,
                source=source,
                index=idx,
                parent_ids=(parent["candidate_id"],),
                operator_id=operator.operator_id,
                target_descriptor=target,
            )
        )
    return children


def _make_cf2x_stratified_child(
    records: list[dict],
    space: SearchSpace,
    *,
    generation: int,
    index: int,
    rng: Random,
    official_alignment_mode: str,
) -> Candidate:
    calibrated = official_alignment_mode == "cf2x_stratified_target_calibrated"
    target = _choose_cf2x_stratified_target(records, rng, calibrated=calibrated)
    values = _cf2x_values_from_descriptor_target(space, target, rng, calibrated=calibrated)
    return Candidate.build(
        values=space.repair(values),
        generation=generation,
        source="md_qd_swarm_cf2x_stratified_target",
        index=index,
        parent_ids=(),
        operator_id="cf2x_inverse_descriptor",
        target_descriptor=target,
    )


def _make_scout_refine_child(
    ranked: list[dict],
    records: list[dict],
    space: SearchSpace,
    operators: OperatorSwarm,
    *,
    generation: int,
    index: int,
    rng: Random,
    official_alignment_mode: str,
    region_credit: RegionOperatorCredit | None = None,
) -> Candidate:
    scout_rate = _scout_rate(records, official_alignment_mode)
    is_scout = rng.random() < scout_rate
    city_rule_local = official_alignment_mode in {
        "scout_refine_city_rule_local",
        "scout_refine_city_rule_frontier",
    }
    city_rule_frontier = official_alignment_mode == "scout_refine_city_rule_frontier"
    marvel_direct = official_alignment_mode == "scout_refine_marvel_direct_executor"
    marvel_reachable = official_alignment_mode in {
        "scout_refine_marvel_reachable",
        "scout_refine_marvel_balanced",
        "scout_refine_marvel_direct_executor",
    }
    marvel_balanced = official_alignment_mode == "scout_refine_marvel_balanced"
    if city_rule_local:
        target = _choose_city_rule_target(records, rng)
    elif marvel_direct:
        target = _choose_marvel_direct_executor_target(records, rng)
    elif marvel_reachable:
        target = _choose_marvel_reachable_target(records, rng)
    elif is_scout:
        target = _choose_descriptor_target(records, rng)
    elif official_alignment_mode == "scout_refine_pvoi":
        target = _choose_pvoi_target(records, rng)
    elif official_alignment_mode == "scout_refine_pvoi_gated":
        target = _choose_pvoi_gated_target(records, rng)
    elif official_alignment_mode in {
        "scout_refine_e1_local",
        "scout_refine_e1_local_broad",
        "scout_refine_e1_local_refine",
    }:
        target = _choose_e1_local_target(records, rng, mode=official_alignment_mode)
    else:
        target = _choose_descriptor_target(records, rng)

    region_key = region_credit.region_key(target) if region_credit is not None else None
    archive_cell_count = len(_archive_like_cells(records, bins=region_credit.bins)) if region_credit is not None else 0
    operator = (
        region_credit.choose(
            operators.operators,
            region_key,
            rng,
            evaluation_count=len(records),
            archive_cell_count=archive_cell_count,
        )
        if region_credit is not None and region_key is not None
        else operators.choose(rng)
    )
    if is_scout:
        parent_ids: tuple[str, ...] = ()
        operator_id = operator.operator_id
        if marvel_direct:
            values = space.sample(rng)
            if rng.random() < 0.54:
                values = _steer_towards_descriptor(values, target, space, rng, strength=0.30)
            source = "md_qd_swarm_marvel_direct_scout"
        elif marvel_balanced and records and rng.random() < 0.62:
            values = space.sample(rng)
            values = _refine_marvel_values(values, None, space, rng, strength=0.38)
            if rng.random() < 0.42:
                values = _steer_towards_descriptor(values, target, space, rng, strength=0.18)
            source = "md_qd_swarm_marvel_balanced_scout"
        elif marvel_reachable and records:
            parent = _choose_marvel_parent(ranked, target, rng)
            values = operator.apply(parent["values"], space, rng)
            if rng.random() < 0.30:
                values = operator.apply(values, space, rng)
            if rng.random() < 0.34:
                values = _steer_towards_descriptor(values, target, space, rng, strength=0.14)
            values = _refine_marvel_values(values, parent, space, rng, strength=0.72)
            source = "md_qd_swarm_marvel_reachable_scout"
            parent_ids = (parent["candidate_id"],)
        elif city_rule_frontier and records:
            parent = _choose_city_rule_parent(ranked, target, rng)
            values = operator.apply(parent["values"], space, rng)
            if rng.random() < 0.72:
                values = _steer_towards_descriptor(values, target, space, rng, strength=0.30)
            values = _refine_city_rule_values(values, parent, space, rng, strength=0.44)
            source = "md_qd_swarm_safe_frontier_scout"
            parent_ids = (parent["candidate_id"],)
        else:
            values = space.sample(rng)
            source = "md_qd_swarm_scout"
        if city_rule_local and not city_rule_frontier and rng.random() < 0.72:
            values = _refine_city_rule_values(values, None, space, rng, strength=0.42)
        if rng.random() < (0.10 if city_rule_local else 0.18):
            values = _steer_towards_descriptor(values, target, space, rng, strength=0.24)
    else:
        if city_rule_local:
            parent = _choose_city_rule_parent(ranked, target, rng)
        elif marvel_reachable:
            parent = _choose_marvel_parent(ranked, target, rng)
        else:
            parent = _choose_target_parent(ranked, target, rng, official_alignment_mode=official_alignment_mode)
        values = operator.apply(parent["values"], space, rng)
        if marvel_direct:
            extra_mutation_rate = 0.52
            steer_probability = 0.62
            steer_strength = 0.32
        elif marvel_balanced:
            extra_mutation_rate = 0.36
            steer_probability = 0.44
            steer_strength = 0.18
        elif marvel_reachable:
            extra_mutation_rate = 0.26
            steer_probability = 0.30
            steer_strength = 0.12
        elif city_rule_frontier:
            extra_mutation_rate = 0.46
            steer_probability = 0.44
            steer_strength = 0.22
        elif city_rule_local:
            extra_mutation_rate = 0.36
            steer_probability = 0.22
            steer_strength = 0.16
        elif official_alignment_mode == "scout_refine_pvoi":
            extra_mutation_rate = 0.42
            steer_probability = 0.42
            steer_strength = 0.22
        elif official_alignment_mode == "scout_refine_pvoi_gated":
            extra_mutation_rate = 0.48
            steer_probability = 0.36
            steer_strength = 0.20
        elif official_alignment_mode == "scout_refine_e1_local_broad":
            extra_mutation_rate = 0.42
            steer_probability = 0.62
            steer_strength = 0.24
        elif official_alignment_mode == "scout_refine_e1_local_refine":
            extra_mutation_rate = 0.24
            steer_probability = 0.42
            steer_strength = 0.12
        elif official_alignment_mode == "scout_refine_e1_local":
            extra_mutation_rate = 0.34
            steer_probability = 0.52
            steer_strength = 0.18
        else:
            extra_mutation_rate = 0.55
            steer_probability = 0.35
            steer_strength = 0.28
        if rng.random() < extra_mutation_rate:
            values = operator.apply(values, space, rng)
        if rng.random() < steer_probability:
            values = _steer_towards_descriptor(values, target, space, rng, strength=steer_strength)
        if city_rule_local:
            values = _refine_city_rule_values(values, parent, space, rng, strength=0.54 if city_rule_frontier else 0.64)
        if marvel_direct:
            values = _refine_marvel_values(values, parent, space, rng, strength=0.24)
        elif marvel_balanced:
            values = _refine_marvel_values(values, parent, space, rng, strength=0.56)
        elif marvel_reachable:
            values = _refine_marvel_values(values, parent, space, rng, strength=0.82)
        source = "md_qd_swarm_refiner"
        parent_ids = (parent["candidate_id"],)
        operator_id = operator.operator_id
    return Candidate.build(
        values=space.repair(values),
        generation=generation,
        source=source,
        index=index,
        parent_ids=parent_ids,
        operator_id=operator_id,
        target_descriptor=target,
    )


def _scout_rate(records: list[dict], official_alignment_mode: str = "scout_refine") -> float:
    if not records:
        return 0.85
    if official_alignment_mode == "scout_refine_city_rule_local":
        if len(records) < 16:
            return 0.82
        cells = _archive_like_cells(records, bins=6)
        coverage_pressure = 1.0 - min(1.0, len(cells) / max(16.0, 0.58 * min(len(records), 72)))
        # After a broad Sobol initial design, spend most of the small b24/b36
        # budget repairing near-feasible building-entry behavior.
        return max(0.12, min(0.34, 0.14 + 0.20 * coverage_pressure))
    if official_alignment_mode == "scout_refine_city_rule_frontier":
        if len(records) < 16:
            return 0.82
        cells = _archive_like_cells(records, bins=6)
        coverage_pressure = 1.0 - min(1.0, len(cells) / max(18.0, 0.62 * min(len(records), 72)))
        return max(0.30, min(0.50, 0.32 + 0.18 * coverage_pressure))
    if official_alignment_mode == "scout_refine_pvoi_gated":
        cells = _archive_like_cells(records, bins=6)
        coverage_pressure = 1.0 - min(1.0, len(cells) / max(18.0, 0.46 * min(len(records), 72)))
        if len(records) < 48:
            return 0.90
        return max(0.72, min(0.90, 0.72 + 0.18 * coverage_pressure))
    if official_alignment_mode in {
        "scout_refine_e1_local",
        "scout_refine_e1_local_broad",
        "scout_refine_e1_local_refine",
    }:
        if len(records) < 24:
            return 0.82 if official_alignment_mode == "scout_refine_e1_local_broad" else 0.64
        cells = _archive_like_cells(records, bins=6)
        coverage_pressure = 1.0 - min(1.0, len(cells) / max(22.0, 0.52 * min(len(records), 96)))
        if official_alignment_mode == "scout_refine_e1_local_broad":
            return max(0.54, min(0.78, 0.58 + 0.20 * coverage_pressure))
        if official_alignment_mode == "scout_refine_e1_local_refine":
            return max(0.20, min(0.42, 0.22 + 0.18 * coverage_pressure))
        return max(0.34, min(0.58, 0.38 + 0.20 * coverage_pressure))
    if official_alignment_mode == "scout_refine_marvel_reachable":
        if len(records) < 16:
            return 0.72
        cells = _archive_like_cells(records, bins=6)
        coverage_pressure = 1.0 - min(1.0, len(cells) / max(18.0, 0.62 * min(len(records), 72)))
        return max(0.34, min(0.54, 0.36 + 0.18 * coverage_pressure))
    if official_alignment_mode == "scout_refine_marvel_balanced":
        if len(records) < 24:
            return 0.88
        cells = _archive_like_cells(records, bins=6)
        coverage_pressure = 1.0 - min(1.0, len(cells) / max(24.0, 0.70 * min(len(records), 72)))
        return max(0.62, min(0.82, 0.64 + 0.18 * coverage_pressure))
    if official_alignment_mode == "scout_refine_marvel_direct_executor":
        if len(records) < 12:
            return 0.78
        cells = _archive_like_cells(records, bins=6)
        coverage_pressure = 1.0 - min(1.0, len(cells) / max(20.0, 0.56 * min(len(records), 72)))
        return max(0.48, min(0.74, 0.52 + 0.22 * coverage_pressure))
    if official_alignment_mode == "scout_refine_pvoi":
        cells = _archive_like_cells(records, bins=6)
        coverage_pressure = 1.0 - min(1.0, len(cells) / max(24.0, 0.38 * len(records)))
        if len(records) < 96:
            return 0.82
        return max(0.60, min(0.84, 0.64 + 0.20 * coverage_pressure))
    if official_alignment_mode == "scout_refine_balanced":
        # Keep the first wave broad, then spend more budget refining cells.
        if len(records) < 16:
            return 0.84
        if len(records) < 32:
            return 0.52
        cells = _archive_like_cells(records, bins=6)
        coverage_pressure = 1.0 - min(1.0, len(cells) / max(18.0, 0.48 * len(records)))
        return max(0.38, min(0.62, 0.42 + 0.20 * coverage_pressure))
    cells = _archive_like_cells(records, bins=6)
    coverage_pressure = 1.0 - min(1.0, len(cells) / max(24.0, 0.38 * len(records)))
    if len(records) < 96:
        return 0.82
    return max(0.58, min(0.86, 0.64 + 0.22 * coverage_pressure))


def _choose_descriptor_target(records: list[dict], rng: Random, *, bins: int = 6) -> tuple[float, float, float, float]:
    occupied: set[tuple[int, int, int, int]] = set()
    for record in records:
        descriptor = record.get("descriptor", {})
        values = descriptor.get("values", []) if isinstance(descriptor, dict) else []
        if len(values) >= 4:
            occupied.add(tuple(max(0, min(bins - 1, int(float(value) * bins))) for value in values[:4]))

    # Prefer empty cells for QD coverage, but bias toward reachable mid-range
    # targets so the evaluator does not waste all budget on pathological styles.
    for _ in range(64):
        cell = tuple(rng.randrange(bins) for _ in range(4))
        if cell not in occupied:
            return tuple((coord + 0.5) / bins for coord in cell)  # type: ignore[return-value]
    return tuple(rng.uniform(0.12, 0.88) for _ in range(4))  # type: ignore[return-value]


def _choose_marvel_direct_executor_target(
    records: list[dict],
    rng: Random,
    *,
    bins: int = 6,
) -> tuple[float, float, float, float]:
    """Choose MARVEL targets for the descriptor-conditioned executor.

    Unlike the reachable repair, this keeps enough descriptor range for QD
    coverage because the target enters action generation directly.
    """

    target = _choose_descriptor_target(records, rng, bins=bins)
    compactness, dispersion, communication, aggressiveness = target
    low = (0.54, 0.04, 0.08, 0.16)
    high = (0.98, 0.52, 0.94, 0.72)
    projected = (
        max(low[0], min(high[0], compactness)),
        max(low[1], min(high[1], dispersion)),
        max(low[2], min(high[2], communication)),
        max(low[3], min(high[3], aggressiveness)),
    )
    if records and rng.random() < 0.22:
        observed_low, observed_high = _observed_descriptor_bounds(records, margin=0.16)
        dim = rng.randrange(4)
        mutable = list(projected)
        mutable[dim] = rng.uniform(max(low[dim], observed_low[dim]), min(high[dim], observed_high[dim]))
        projected = tuple(mutable)  # type: ignore[assignment]
    return projected


def _cf2x_reachable_cell_score(cell: tuple[int, int, int, int], bins: int) -> float:
    center = _cell_center(cell, bins)
    compactness, dispersion, communication, aggressiveness = center
    spacing_manifold = 1.0 - compactness
    shape_gap = abs(spacing_manifold - dispersion)
    edge_penalty = 0.0
    for value in center:
        if value < 0.08 or value > 0.92:
            edge_penalty += 0.10
    comm_bonus = 0.12 * (1.0 - abs(communication - 0.62))
    speed_bonus = 0.08 * (1.0 - abs(aggressiveness - 0.58))
    return 1.0 - 0.55 * shape_gap - edge_penalty + comm_bonus + speed_bonus


def _choose_cf2x_stratified_target(
    records: list[dict],
    rng: Random,
    *,
    bins: int = 6,
    calibrated: bool = False,
) -> tuple[float, float, float, float]:
    occupied = set(_archive_like_cells(records, bins))
    candidates: list[tuple[float, tuple[int, int, int, int]]] = []
    for _ in range(160):
        cell = tuple(rng.randrange(bins) for _ in range(4))  # type: ignore[assignment]
        reachable = _cf2x_reachable_cell_score(cell, bins)
        if cell not in occupied:
            if occupied:
                nearest = min(sum(abs(a - b) for a, b in zip(cell, other)) for other in occupied)
                novelty = min(1.0, nearest / 4.0)
            else:
                novelty = 1.0
            if calibrated:
                score = 0.42 * reachable + 0.58 * novelty
            else:
                score = 0.62 * reachable + 0.38 * novelty
        else:
            score = 0.35 * reachable - 0.25
        candidates.append((score + rng.random() * 0.015, cell))
    _, best_cell = max(candidates, key=lambda item: item[0])
    return _cell_center(best_cell, bins)


def _cell(values: list[float] | tuple[float, ...], bins: int) -> tuple[int, int, int, int] | None:
    if len(values) < 4:
        return None
    return tuple(max(0, min(bins - 1, int(float(value) * bins))) for value in values[:4])  # type: ignore[return-value]


def _cell_center(cell: tuple[int, int, int, int], bins: int) -> tuple[float, float, float, float]:
    return tuple((coord + 0.5) / bins for coord in cell)  # type: ignore[return-value]


def _descriptor_values(record: dict) -> tuple[float, float, float, float] | None:
    descriptor = record.get("descriptor", {})
    values = descriptor.get("values", []) if isinstance(descriptor, dict) else []
    if len(values) < 4:
        return None
    return tuple(float(value) for value in values[:4])  # type: ignore[return-value]


def _archive_like_cells(records: list[dict], bins: int) -> dict[tuple[int, int, int, int], dict]:
    cells: dict[tuple[int, int, int, int], dict] = {}
    for index, record in enumerate(records):
        values = _descriptor_values(record)
        if values is None:
            continue
        cell = _cell(values, bins)
        if cell is None:
            continue
        quality = float(record.get("quality", 0.0))
        current = cells.get(cell)
        if current is None or quality > float(current["quality"]):
            cells[cell] = {"record": record, "quality": quality, "last_seen": index}
    return cells


def _metric(record: dict, name: str, default: float = 0.0) -> float:
    try:
        return float((record.get("metrics") or {}).get(name, default))
    except (TypeError, ValueError):
        return float(default)


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _city_rule_score(record: dict) -> float:
    constraint = record.get("constraint_report") or {}
    feasible = 1.0 if constraint.get("feasible") else 0.0
    violation_count = min(1.0, float(constraint.get("violation_count", 8.0)) / 8.0)
    quality = _clip01(float(record.get("quality", 0.0)))
    entry = _clip01(_metric(record, "entry_route_compliance", 0.0))
    indoor = _clip01(_metric(record, "indoor_search_coverage", 0.0))
    floor = _clip01(_metric(record, "floor_transition_compliance", 0.0))
    anti_exploit = _clip01(_metric(record, "anti_exploit_score", 1.0 - _metric(record, "shortcut_risk_score", 0.0)))
    compliance = (entry + indoor + floor + anti_exploit) / 4.0
    risk = (
        0.22 * _clip01(_metric(record, "shortcut_risk_score", 0.0))
        + 0.15 * _clip01(_metric(record, "overflight_violation_proxy", 0.0))
        + 0.13 * _clip01(_metric(record, "altitude_ceiling_violation_proxy", 0.0))
        + 0.13 * _clip01(_metric(record, "boundary_bypass_risk", 0.0))
        + 0.12 * _clip01(_metric(record, "window_hover_exploit_proxy", 0.0))
        + 0.10 * _clip01(_metric(record, "floor_band_violation_proxy", 0.0))
        + 0.10 * _clip01(_metric(record, "collision_proxy", 0.0))
        + 0.05 * _clip01(_metric(record, "debug_marker_leak_risk", 0.0))
    )
    archive_bonus = 1.0 if bool(record.get("archive_updated", False)) else 0.0
    return (
        0.30 * quality
        + 0.30 * compliance
        + 0.18 * (1.0 - risk)
        + 0.14 * feasible
        + 0.04 * archive_bonus
        - 0.06 * violation_count
    )


def _choose_city_rule_target(
    records: list[dict],
    rng: Random,
    *,
    bins: int = 6,
) -> tuple[float, float, float, float]:
    cells = _archive_like_cells(records, bins)
    if not cells:
        return _choose_descriptor_target(records, rng, bins=bins)
    occupied = set(cells)
    ranked = sorted(cells.items(), key=lambda item: _city_rule_score(item[1]["record"]), reverse=True)
    top_cells = [cell for cell, _ in ranked[: max(3, min(10, len(ranked)))]]
    frontier = [neighbor for cell in top_cells for neighbor in _neighbor_cells(cell, bins) if neighbor not in occupied]
    near_feasible = [
        cell
        for cell, payload in ranked
        if float((payload["record"].get("constraint_report") or {}).get("violation_count", 9.0)) <= 2.0
    ]
    roll = rng.random()
    if frontier and roll < 0.42:
        return _cell_center(rng.choice(frontier), bins)
    if near_feasible and roll < 0.78:
        return _cell_center(rng.choice(near_feasible[: max(3, min(12, len(near_feasible)))]), bins)
    if top_cells and roll < 0.92:
        return _cell_center(rng.choice(top_cells), bins)
    return _choose_descriptor_target(records, rng, bins=bins)


def _marvel_quality_score(record: dict) -> float:
    """Quality-preserving score for the local MARVEL evaluator.

    Gate1 showed that MD-QD won a few cells but lost cell quality. This scorer
    therefore treats constrained-FoV exploration quality as the first guard and
    uses archive update only as a small tie-breaker.
    """

    quality = _clip01(float(record.get("quality", 0.0)))
    coverage = _clip01(_metric(record, "coverage_rate", 0.0))
    success = _clip01(_metric(record, "success_rate", 0.0))
    fov_score = _clip01(_metric(record, "constrained_fov_score", _metric(record, "search_efficiency", 0.0)))
    violation = _clip01(_metric(record, "constraint_violation", 0.0))
    duplicate = _clip01(_metric(record, "duplicate_coverage", 0.0))
    archive_bonus = 1.0 if bool(record.get("archive_updated", False)) else 0.0
    return (
        0.34 * quality
        + 0.20 * coverage
        + 0.18 * success
        + 0.16 * fov_score
        + 0.07 * (1.0 - violation)
        + 0.03 * (1.0 - duplicate)
        + 0.02 * archive_bonus
    )


def _observed_descriptor_bounds(
    records: list[dict],
    *,
    margin: float = 0.10,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    values = [_descriptor_values(record) for record in records]
    clean = [item for item in values if item is not None]
    if not clean:
        return (0.55, 0.03, 0.08, 0.14), (0.97, 0.46, 0.98, 0.64)
    mins = [min(item[dim] for item in clean) for dim in range(4)]
    maxs = [max(item[dim] for item in clean) for dim in range(4)]
    floor = (0.50, 0.02, 0.06, 0.12)
    ceiling = (0.98, 0.52, 0.99, 0.68)
    low = tuple(max(floor[dim], mins[dim] - margin) for dim in range(4))
    high = tuple(min(ceiling[dim], maxs[dim] + margin) for dim in range(4))
    return low, high  # type: ignore[return-value]


def _project_marvel_reachable_target(
    target: tuple[float, float, float, float],
    records: list[dict],
) -> tuple[float, float, float, float]:
    low, high = _observed_descriptor_bounds(records)
    compactness, dispersion, communication, aggressiveness = target
    projected = (
        max(low[0], min(high[0], compactness)),
        max(low[1], min(high[1], dispersion)),
        max(low[2], min(high[2], communication)),
        max(low[3], min(high[3], aggressiveness)),
    )
    return projected


def _choose_marvel_reachable_target(
    records: list[dict],
    rng: Random,
    *,
    bins: int = 6,
) -> tuple[float, float, float, float]:
    """Choose reachable MARVEL descriptor targets near high-quality cells.

    This is a guarded repair for the Gate1 failure. It avoids arbitrary global
    empty-cell chasing and instead expands around high-quality local cells,
    occasionally revisiting weak occupied cells when quality repair is needed.
    """

    cells = _archive_like_cells(records, bins)
    if len(cells) < 6:
        return _project_marvel_reachable_target(_choose_descriptor_target(records, rng, bins=bins), records)

    occupied = set(cells)
    ranked_cells = sorted(cells.items(), key=lambda item: _marvel_quality_score(item[1]["record"]), reverse=True)
    qualities = sorted(_marvel_quality_score(payload["record"]) for _, payload in ranked_cells)
    median_quality = qualities[len(qualities) // 2]
    top_cells = [cell for cell, payload in ranked_cells[: max(3, min(10, len(ranked_cells)))] if _marvel_quality_score(payload["record"]) >= median_quality]
    if not top_cells:
        top_cells = [cell for cell, _payload in ranked_cells[: max(3, min(10, len(ranked_cells)))]]
    weak_cells = [
        cell
        for cell, payload in ranked_cells[-max(2, min(8, len(ranked_cells) // 3 + 1)) :]
        if _marvel_quality_score(payload["record"]) <= median_quality
    ]
    frontier = [neighbor for cell in top_cells for neighbor in _neighbor_cells(cell, bins) if neighbor not in occupied]
    weak_frontier = [neighbor for cell in weak_cells for neighbor in _neighbor_cells(cell, bins) if neighbor not in occupied]

    roll = rng.random()
    if frontier and roll < 0.54:
        target = _cell_center(rng.choice(frontier), bins)
    elif top_cells and roll < 0.76:
        target = _cell_center(rng.choice(top_cells), bins)
    elif weak_frontier and roll < 0.90:
        target = _cell_center(rng.choice(weak_frontier), bins)
    elif weak_cells and roll < 0.97:
        target = _cell_center(rng.choice(weak_cells), bins)
    else:
        target = _choose_descriptor_target(records, rng, bins=bins)
    return _project_marvel_reachable_target(target, records)


def _neighbor_cells(cell: tuple[int, int, int, int], bins: int) -> list[tuple[int, int, int, int]]:
    neighbors: list[tuple[int, int, int, int]] = []
    for dim in range(4):
        for delta in (-1, 1):
            mutable = list(cell)
            mutable[dim] += delta
            if 0 <= mutable[dim] < bins:
                neighbors.append(tuple(mutable))  # type: ignore[arg-type]
    return neighbors


def _record_pvoi_score(record: dict) -> float:
    quality = float(record.get("quality", 0.0))
    high_fidelity = sarenv_official_metric_score(record)
    if high_fidelity is None:
        return official_alignment_score(record, "hybrid")
    archive_bonus = 1.0 if bool(record.get("archive_updated", False)) else 0.0
    return 0.50 * high_fidelity + 0.35 * quality + 0.15 * archive_bonus


def _choose_pvoi_target(records: list[dict], rng: Random, *, bins: int = 6) -> tuple[float, float, float, float]:
    """Descriptor-local target choice for Patch49 PVOI refinement.

    High-fidelity evidence is allowed to shape local repair only after the
    archive has enough occupied cells. Before that, the method behaves like the
    safer scout-refine variant so coverage is not sacrificed too early.
    """

    cells = _archive_like_cells(records, bins)
    if len(cells) < max(10, int(0.28 * min(len(records), 72))):
        return _choose_descriptor_target(records, rng, bins=bins)

    occupied = set(cells)
    ranked_cells = sorted(
        cells.items(),
        key=lambda item: _record_pvoi_score(item[1]["record"]),
        reverse=True,
    )
    top_cells = [cell for cell, _ in ranked_cells[: max(3, min(10, len(ranked_cells)))]]
    frontier = [neighbor for cell in top_cells for neighbor in _neighbor_cells(cell, bins) if neighbor not in occupied]
    weak_count = max(2, len(ranked_cells) // 4)
    weak_cells = [cell for cell, _ in ranked_cells[-weak_count:]]

    roll = rng.random()
    if frontier and roll < 0.45:
        return _cell_center(rng.choice(frontier), bins)
    if weak_cells and roll < 0.72:
        return _cell_center(rng.choice(weak_cells), bins)
    if top_cells and roll < 0.88:
        return _cell_center(rng.choice(top_cells), bins)
    return _choose_descriptor_target(records, rng, bins=bins)


def _choose_pvoi_gated_target(records: list[dict], rng: Random, *, bins: int = 6) -> tuple[float, float, float, float]:
    """Coverage-gated PVOI target choice for Patch80.

    Patch49 showed that descriptor-local PVOI can still hurt small-budget
    archives. This variant delays PVOI-shaped refinement until enough cells
    are occupied, then prioritizes frontier cells over repeated exploitation.
    """

    cells = _archive_like_cells(records, bins)
    coverage_floor = max(14, int(0.42 * min(len(records), 72)))
    if len(cells) < coverage_floor:
        return _choose_descriptor_target(records, rng, bins=bins)

    occupied = set(cells)
    ranked_cells = sorted(
        cells.items(),
        key=lambda item: _record_pvoi_score(item[1]["record"]),
        reverse=True,
    )
    top_cells = [cell for cell, _ in ranked_cells[: max(3, min(8, len(ranked_cells)))]]
    frontier = [neighbor for cell in top_cells for neighbor in _neighbor_cells(cell, bins) if neighbor not in occupied]
    weak_count = max(2, len(ranked_cells) // 3)
    weak_cells = [cell for cell, _ in ranked_cells[-weak_count:]]

    roll = rng.random()
    if frontier and roll < 0.56:
        return _cell_center(rng.choice(frontier), bins)
    if weak_cells and roll < 0.78:
        return _cell_center(rng.choice(weak_cells), bins)
    if top_cells and roll < 0.88:
        return _cell_center(rng.choice(top_cells), bins)
    return _choose_descriptor_target(records, rng, bins=bins)


def _choose_e1_local_target(
    records: list[dict],
    rng: Random,
    *,
    bins: int = 6,
    mode: str = "scout_refine_e1_local",
) -> tuple[float, float, float, float]:
    """Choose reachable local targets for the E1-lite regret route.

    Patch164's surrogate could predict adjacent descriptor cells much better
    than exact cells. This targeter therefore avoids global exact-cell chasing:
    it expands around strong occupied cells and repairs weak occupied cells.
    """

    cells = _archive_like_cells(records, bins)
    if len(cells) < 8:
        return _choose_descriptor_target(records, rng, bins=bins)

    occupied = set(cells)
    ranked_cells = sorted(cells.items(), key=lambda item: float(item[1]["quality"]), reverse=True)
    qualities = sorted(float(payload["quality"]) for _, payload in ranked_cells)
    median_quality = qualities[len(qualities) // 2]
    lower_quality = qualities[max(0, len(qualities) // 3 - 1)]

    top_count = max(3, min(12, len(ranked_cells) // 3 + 1))
    weak_count = max(2, min(10, len(ranked_cells) // 3 + 1))
    top_cells = [cell for cell, payload in ranked_cells[:top_count] if float(payload["quality"]) >= median_quality]
    weak_cells = [cell for cell, payload in ranked_cells[-weak_count:] if float(payload["quality"]) <= lower_quality]
    if not top_cells:
        top_cells = [cell for cell, _ in ranked_cells[:top_count]]

    top_frontier = [neighbor for cell in top_cells for neighbor in _neighbor_cells(cell, bins) if neighbor not in occupied]
    weak_frontier = [neighbor for cell in weak_cells for neighbor in _neighbor_cells(cell, bins) if neighbor not in occupied]

    if mode == "scout_refine_e1_local_broad":
        thresholds = (0.62, 0.76, 0.92, 0.97)
    elif mode == "scout_refine_e1_local_refine":
        thresholds = (0.30, 0.78, 0.86, 0.98)
    else:
        thresholds = (0.48, 0.74, 0.88, 0.96)

    roll = rng.random()
    if top_frontier and roll < thresholds[0]:
        return _cell_center(rng.choice(top_frontier), bins)
    if weak_cells and roll < thresholds[1]:
        return _cell_center(rng.choice(weak_cells), bins)
    if weak_frontier and roll < thresholds[2]:
        return _cell_center(rng.choice(weak_frontier), bins)
    if top_cells and roll < thresholds[3]:
        return _cell_center(rng.choice(top_cells), bins)
    return _choose_descriptor_target(records, rng, bins=bins)


def _choose_region_stagnation_target(
    records: list[dict],
    rng: Random,
    *,
    bins: int = 6,
) -> tuple[tuple[float, float, float, float], str]:
    """Choose descriptor targets only where the archive needs pressure.

    The older frontier patch pushed too much global exploration. This routine is
    intentionally local: expand around good occupied cells, repair weak occupied
    regions, and reserve only a small share for fully random empty cells.
    """

    cells = _archive_like_cells(records, bins)
    if not cells:
        return _choose_descriptor_target(records, rng, bins=bins), "empty_region"

    occupied = set(cells)
    ranked_cells = sorted(cells.items(), key=lambda item: float(item[1]["quality"]), reverse=True)
    top_cells = [cell for cell, _ in ranked_cells[: max(3, min(12, len(ranked_cells)))]]
    frontier = [neighbor for cell in top_cells for neighbor in _neighbor_cells(cell, bins) if neighbor not in occupied]
    weak_cells = [
        cell
        for cell, payload in ranked_cells
        if float(payload["quality"]) <= sorted(float(item["quality"]) for item in cells.values())[max(0, len(cells) // 3 - 1)]
    ]

    roll = rng.random()
    if frontier and roll < 0.52:
        return _cell_center(rng.choice(frontier), bins), "frontier_region"
    if weak_cells and roll < 0.82:
        return _cell_center(rng.choice(weak_cells), bins), "stagnant_region"

    for _ in range(32):
        cell = tuple(rng.randrange(bins) for _ in range(4))
        if cell not in occupied:
            return _cell_center(cell, bins), "empty_region"
    return _cell_center(rng.choice(list(occupied)), bins), "occupied_region"

def _immigrant_probability(target_kind: str, official_alignment_mode: str) -> float:
    if official_alignment_mode in _HIGH_RANDOM_MODES:
        return 0.68
    if official_alignment_mode not in _REGION_MODES:
        return 0.45
    if target_kind == "frontier_region":
        return 0.22
    if target_kind == "empty_region":
        return 0.30
    if target_kind == "stagnant_region":
        return 0.08
    return 0.12


def _steering_strength(target_kind: str, official_alignment_mode: str) -> float:
    if official_alignment_mode in _HIGH_RANDOM_MODES:
        return 0.42
    if official_alignment_mode not in _REGION_MODES:
        return 0.82
    if target_kind == "frontier_region":
        return 0.64
    if target_kind == "empty_region":
        return 0.70
    if target_kind == "stagnant_region":
        return 0.48
    return 0.56

def _choose_target_parent(
    ranked: list[dict],
    target: tuple[float, float, float, float],
    rng: Random,
    *,
    official_alignment_mode: str,
) -> dict:
    pvoi_like = official_alignment_mode in {"scout_refine_pvoi", "scout_refine_pvoi_gated"}
    e1_like = official_alignment_mode in {
        "scout_refine_e1_local",
        "scout_refine_e1_local_broad",
        "scout_refine_e1_local_refine",
    }
    candidates = ranked[: max(4, min(len(ranked), 36 if (pvoi_like or e1_like) else 24))]
    if rng.random() < 0.18:
        return rng.choice(candidates)

    def score(record: dict) -> float:
        descriptor = record.get("descriptor", {})
        values = descriptor.get("values", []) if isinstance(descriptor, dict) else []
        if len(values) < 4:
            distance = 1.0
        else:
            distance = sum((float(value) - target[idx]) ** 2 for idx, value in enumerate(values[:4])) ** 0.5
        selection_score = official_alignment_score(record, official_alignment_mode)
        if pvoi_like:
            return selection_score - 0.46 * distance + 0.08 * (1.0 if bool(record.get("archive_updated", False)) else 0.0)
        if official_alignment_mode == "scout_refine_e1_local_broad":
            archive_bonus = 1.0 if bool(record.get("archive_updated", False)) else 0.0
            return 0.68 * selection_score - 0.30 * distance + 0.08 * archive_bonus
        if official_alignment_mode == "scout_refine_e1_local_refine":
            archive_bonus = 1.0 if bool(record.get("archive_updated", False)) else 0.0
            return 0.84 * selection_score - 0.12 * distance + 0.04 * archive_bonus
        if e1_like:
            archive_bonus = 1.0 if bool(record.get("archive_updated", False)) else 0.0
            return 0.72 * selection_score - 0.22 * distance + 0.06 * archive_bonus
        return selection_score - 0.30 * distance

    return max(candidates, key=score)


def _choose_city_rule_parent(
    ranked: list[dict],
    target: tuple[float, float, float, float],
    rng: Random,
) -> dict:
    candidates = sorted(ranked, key=_city_rule_score, reverse=True)[: max(4, min(len(ranked), 30))]
    if rng.random() < 0.12:
        return rng.choice(candidates)

    def score(record: dict) -> float:
        descriptor = record.get("descriptor", {})
        values = descriptor.get("values", []) if isinstance(descriptor, dict) else []
        if len(values) < 4:
            distance = 1.0
        else:
            distance = sum((float(value) - target[idx]) ** 2 for idx, value in enumerate(values[:4])) ** 0.5
        return _city_rule_score(record) - 0.16 * distance

    return max(candidates, key=score)


def _choose_marvel_parent(
    ranked: list[dict],
    target: tuple[float, float, float, float],
    rng: Random,
) -> dict:
    candidates = sorted(ranked, key=_marvel_quality_score, reverse=True)[: max(4, min(len(ranked), 32))]
    if rng.random() < 0.10:
        return rng.choice(candidates)

    def score(record: dict) -> float:
        values = _descriptor_values(record)
        distance = 1.0 if values is None else sum((values[idx] - target[idx]) ** 2 for idx in range(4)) ** 0.5
        archive_bonus = 1.0 if bool(record.get("archive_updated", False)) else 0.0
        return _marvel_quality_score(record) - 0.18 * distance + 0.03 * archive_bonus

    return max(candidates, key=score)


def _blend(current: float, target: float, rng: Random, *, strength: float = 0.82) -> float:
    jitter = rng.gauss(0.0, 0.035)
    return (1.0 - strength) * current + strength * target + jitter


def _set_if_present(
    values: dict[str, object],
    name: str,
    target: float,
    space: SearchSpace,
    rng: Random,
    *,
    strength: float,
) -> None:
    var = space.by_name.get(name)
    if var is None or var.bounds is None:
        return
    lo, hi = var.bounds
    current = float(values.get(name, var.default))
    scaled = lo + max(0.0, min(1.0, target)) * (hi - lo)
    values[name] = var.repair(_blend(current, scaled, rng, strength=strength))


def _set_choice_if_present(values: dict[str, object], name: str, choice: object, space: SearchSpace) -> None:
    var = space.by_name.get(name)
    if var is None or var.choices is None:
        return
    if choice in var.choices:
        values[name] = choice


def _cf2x_values_from_descriptor_target(
    space: SearchSpace,
    target: tuple[float, float, float, float],
    rng: Random,
    *,
    calibrated: bool = False,
) -> dict[str, object]:
    compactness, dispersion, communication, aggressiveness = target
    values = space.sample(rng)
    if calibrated:
        spacing_norm = _clip01(0.50 * dispersion + 0.50 * (1.0 - compactness) - 0.12 + rng.gauss(0.0, 0.025))
        speed_norm = _clip01(0.82 * aggressiveness + 0.14 * dispersion + 0.08 + rng.gauss(0.0, 0.025))
        aggression_norm = _clip01(0.92 * aggressiveness + 0.05 * (1.0 - compactness) + 0.09 + rng.gauss(0.0, 0.025))
        comm_norm = _clip01(communication - 0.22 + rng.gauss(0.0, 0.025))
    else:
        spacing_norm = _clip01(0.62 * dispersion + 0.38 * (1.0 - compactness) + rng.gauss(0.0, 0.025))
        speed_norm = _clip01(0.78 * aggressiveness + 0.12 * dispersion + rng.gauss(0.0, 0.025))
        aggression_norm = _clip01(0.88 * aggressiveness + 0.06 * (1.0 - compactness) + rng.gauss(0.0, 0.025))
        comm_norm = _clip01(communication + rng.gauss(0.0, 0.025))

    _set_if_present(values, "formation_spacing_m", spacing_norm, space, rng, strength=1.0)
    _set_if_present(values, "target_speed_mps", speed_norm, space, rng, strength=1.0)
    _set_if_present(values, "aggressiveness_factor", aggression_norm, space, rng, strength=1.0)
    _set_if_present(values, "formation_horizon", _clip01(0.44 + 0.34 * dispersion + 0.22 * aggressiveness), space, rng, strength=0.85)

    if compactness > 0.68 and dispersion < 0.48:
        _set_choice_if_present(values, "formation_shape", "column", space)
    elif dispersion > 0.70 and aggressiveness > 0.50:
        _set_choice_if_present(values, "formation_shape", "wedge", space)
    elif dispersion > 0.56:
        _set_choice_if_present(values, "formation_shape", "line", space)
    else:
        _set_choice_if_present(values, "formation_shape", "v", space)

    _set_if_present(values, "formation_weight", _clip01(0.28 + 0.68 * compactness), space, rng, strength=0.92)
    _set_if_present(values, "leader_ratio", _clip01(0.18 + 0.62 * compactness), space, rng, strength=0.88)
    _set_if_present(values, "scout_ratio", _clip01(0.12 + 0.78 * dispersion), space, rng, strength=0.92)
    _set_if_present(values, "relay_ratio", _clip01(0.12 + 0.58 * communication), space, rng, strength=0.78)
    _set_if_present(values, "role_switch_threshold", _clip01(0.52 + 0.26 * abs(dispersion - compactness)), space, rng, strength=0.78)

    _set_if_present(values, "communication_radius", comm_norm, space, rng, strength=1.0)
    _set_if_present(values, "neighbor_top_k", comm_norm, space, rng, strength=1.0)
    _set_if_present(values, "dropout_rate", 1.0 - comm_norm, space, rng, strength=1.0)
    _set_if_present(values, "message_delay", 1.0 - comm_norm, space, rng, strength=0.90)
    _set_if_present(values, "communication_penalty", _clip01(0.18 + 0.22 * (1.0 - communication)), space, rng, strength=0.70)

    _set_if_present(values, "formation_weight", compactness, space, rng, strength=0.70)
    _set_if_present(values, "entropy_weight", _clip01(0.22 + 0.54 * dispersion), space, rng, strength=0.75)
    return space.repair(values)


def _refine_marvel_values(
    values: dict[str, object],
    parent: dict | None,
    space: SearchSpace,
    rng: Random,
    *,
    strength: float,
) -> dict[str, object]:
    """Repair offspring toward MARVEL's high-quality constrained-FoV band.

    This uses only local rollout metrics from the parent. It is a short-term
    quality-preserving repair, not a replacement for MARVEL-compatible policy
    training.
    """

    metrics = parent.get("metrics", {}) if isinstance(parent, dict) else {}

    def m(name: str, default: float) -> float:
        try:
            return _clip01(float(metrics.get(name, default)))
        except (TypeError, ValueError):
            return _clip01(default)

    coverage_gap = 1.0 - m("coverage_rate", 0.74)
    success_gap = 1.0 - m("success_rate", 0.70)
    fov_gap = 1.0 - m("constrained_fov_score", 0.64)
    violation = m("constraint_violation", 0.05)
    duplicate = m("duplicate_coverage", 0.46)
    comm = m("communication_load", 0.50)

    refined = space.repair(values)
    # Gate1 random/sobol wins came from higher coverage and success, so keep
    # task weights in the upper reachable band while avoiding very high comms.
    _set_if_present(refined, "coverage_weight", _clip01(0.78 + 0.16 * coverage_gap), space, rng, strength=strength)
    _set_if_present(refined, "success_weight", _clip01(0.76 + 0.14 * success_gap), space, rng, strength=0.92 * strength)
    _set_if_present(refined, "progress_weight", _clip01(0.72 + 0.14 * fov_gap), space, rng, strength=0.88 * strength)
    _set_if_present(refined, "formation_weight", _clip01(0.62 + 0.16 * (1.0 - duplicate)), space, rng, strength=0.74 * strength)

    # Keep lateral scan expression, but avoid pushing dispersion to unreachable
    # arbitrary cells.
    _set_if_present(refined, "scout_ratio", _clip01(0.46 + 0.16 * coverage_gap - 0.08 * duplicate), space, rng, strength=0.72 * strength)
    _set_if_present(refined, "relay_ratio", _clip01(0.36 + 0.18 * (1.0 - comm)), space, rng, strength=0.62 * strength)
    _set_if_present(refined, "leader_ratio", _clip01(0.36 + 0.18 * (1.0 - violation)), space, rng, strength=0.58 * strength)
    _set_if_present(refined, "role_switch_threshold", _clip01(0.44 + 0.18 * fov_gap), space, rng, strength=0.60 * strength)

    # MARVEL Gate1 showed MD-QD communication load was higher than weak
    # baselines. Keep communication reliable but not excessive.
    comm_target = _clip01(0.40 + 0.18 * (1.0 - violation) - 0.12 * max(0.0, comm - 0.55))
    _set_if_present(refined, "communication_radius", comm_target, space, rng, strength=0.72 * strength)
    _set_if_present(refined, "neighbor_top_k", comm_target, space, rng, strength=0.68 * strength)
    _set_if_present(refined, "dropout_rate", _clip01(0.18 + 0.12 * violation), space, rng, strength=0.68 * strength)
    _set_if_present(refined, "message_delay", _clip01(0.10 + 0.10 * violation), space, rng, strength=0.62 * strength)
    _set_if_present(refined, "communication_penalty", _clip01(0.10 + 0.12 * comm), space, rng, strength=0.52 * strength)

    _set_if_present(refined, "target_density", _clip01(0.58 + 0.14 * coverage_gap), space, rng, strength=0.70 * strength)
    _set_if_present(refined, "obstacle_density", _clip01(0.30 + 0.22 * violation), space, rng, strength=0.54 * strength)
    _set_if_present(refined, "deadline_pressure", _clip01(0.18 + 0.18 * fov_gap), space, rng, strength=0.54 * strength)
    _set_if_present(refined, "time_penalty", _clip01(0.14 + 0.18 * violation), space, rng, strength=0.50 * strength)
    _set_if_present(refined, "entropy_weight", _clip01(0.18 + 0.22 * coverage_gap), space, rng, strength=0.48 * strength)
    return space.repair(refined)


def _refine_city_rule_values(
    values: dict[str, object],
    parent: dict | None,
    space: SearchSpace,
    rng: Random,
    *,
    strength: float,
) -> dict[str, object]:
    """Move genes toward legal indoor-search behavior for rule-hardened scenes.

    This is deliberately local and metric-conditioned.  It does not globally
    replace QD generation; it repairs offspring from candidates that already
    revealed where the entry/indoor/floor/shortcut weaknesses are.
    """

    metrics = parent.get("metrics", {}) if isinstance(parent, dict) else {}

    def m(name: str, default: float) -> float:
        try:
            return _clip01(float(metrics.get(name, default)))
        except (TypeError, ValueError):
            return _clip01(default)

    entry_gap = 1.0 - m("entry_route_compliance", 0.50)
    indoor_gap = 1.0 - m("indoor_search_coverage", 0.50)
    floor_gap = 1.0 - m("floor_transition_compliance", 0.50)
    shortcut = m("shortcut_risk_score", 0.45)
    boundary = m("boundary_bypass_risk", 0.35)
    window = m("window_hover_exploit_proxy", 0.35)
    floor_band = m("floor_band_violation_proxy", 0.35)
    altitude = m("altitude_ceiling_violation_proxy", 0.35)
    overflight = m("overflight_violation_proxy", 0.35)
    collision = m("collision_proxy", 0.30)
    rule_risk = _clip01(
        0.24 * shortcut
        + 0.15 * boundary
        + 0.14 * window
        + 0.13 * floor_band
        + 0.12 * altitude
        + 0.10 * overflight
        + 0.12 * collision
    )
    legal_gap = _clip01((entry_gap + indoor_gap + floor_gap) / 3.0)

    refined = space.repair(values)
    _set_if_present(refined, "communication_radius", _clip01(0.74 + 0.20 * max(legal_gap, rule_risk)), space, rng, strength=strength)
    _set_if_present(refined, "neighbor_top_k", _clip01(0.70 + 0.16 * max(legal_gap, rule_risk)), space, rng, strength=strength)
    _set_if_present(refined, "dropout_rate", _clip01(0.06 + 0.08 * (1.0 - rule_risk)), space, rng, strength=strength)
    _set_if_present(refined, "message_delay", _clip01(0.04 + 0.06 * (1.0 - legal_gap)), space, rng, strength=strength)

    _set_if_present(refined, "relay_ratio", _clip01(0.72 + 0.22 * max(floor_gap, indoor_gap)), space, rng, strength=strength)
    _set_if_present(refined, "leader_ratio", _clip01(0.50 + 0.24 * max(entry_gap, collision, boundary)), space, rng, strength=strength)
    scout_target = _clip01(0.42 + 0.22 * indoor_gap - 0.18 * boundary - 0.14 * shortcut)
    _set_if_present(refined, "scout_ratio", scout_target, space, rng, strength=0.85 * strength)
    _set_if_present(refined, "role_switch_threshold", _clip01(0.56 + 0.18 * floor_gap), space, rng, strength=0.85 * strength)

    _set_if_present(refined, "coverage_weight", _clip01(0.78 + 0.18 * indoor_gap), space, rng, strength=strength)
    _set_if_present(refined, "formation_weight", _clip01(0.70 + 0.22 * max(entry_gap, collision, boundary)), space, rng, strength=strength)
    _set_if_present(refined, "success_weight", _clip01(0.48 + 0.12 * indoor_gap - 0.16 * max(shortcut, altitude, overflight)), space, rng, strength=0.80 * strength)
    _set_if_present(refined, "progress_weight", _clip01(0.50 + 0.10 * indoor_gap - 0.12 * rule_risk), space, rng, strength=0.80 * strength)
    _set_if_present(refined, "time_penalty", _clip01(0.52 + 0.24 * max(rule_risk, altitude, overflight, collision)), space, rng, strength=strength)

    _set_if_present(refined, "target_density", _clip01(0.42 + 0.10 * indoor_gap - 0.20 * window), space, rng, strength=0.70 * strength)
    _set_if_present(refined, "obstacle_density", _clip01(0.36 + 0.10 * legal_gap - 0.14 * collision), space, rng, strength=0.45 * strength)
    _set_if_present(refined, "communication_penalty", _clip01(0.10 + 0.12 * rule_risk), space, rng, strength=0.40 * strength)
    return space.repair(refined)


def _steer_towards_descriptor(
    values: dict[str, object],
    target: tuple[float, float, float, float],
    space: SearchSpace,
    rng: Random,
    *,
    strength: float = 0.82,
) -> dict[str, object]:
    formation, dispersion, communication, aggressiveness = target
    steered = space.repair(values)

    if "formation_spacing_m" in space.by_name:
        # cf2x descriptors make compactness and dispersion physically coupled:
        # large spacing increases dispersion but reduces compactness. Project
        # arbitrary descriptor targets onto the reachable spacing manifold.
        spacing_target = max(0.0, min(1.0, 0.58 * dispersion + 0.42 * (1.0 - formation)))
        _set_if_present(steered, "formation_spacing_m", spacing_target, space, rng, strength=strength)
        _set_if_present(
            steered,
            "target_speed_mps",
            max(0.0, min(1.0, 0.88 * aggressiveness + 0.12 * dispersion)),
            space,
            rng,
            strength=strength,
        )
        _set_if_present(steered, "aggressiveness_factor", aggressiveness, space, rng, strength=strength)
        _set_if_present(
            steered,
            "formation_horizon",
            max(0.0, min(1.0, 0.55 * dispersion + 0.45 * aggressiveness)),
            space,
            rng,
            strength=0.55 * strength,
        )
        if formation > 0.70 and dispersion < 0.45:
            _set_choice_if_present(steered, "formation_shape", "column", space)
        elif dispersion > 0.68 and aggressiveness > 0.55:
            _set_choice_if_present(steered, "formation_shape", "wedge", space)
        elif dispersion > 0.58:
            _set_choice_if_present(steered, "formation_shape", "line", space)
        else:
            _set_choice_if_present(steered, "formation_shape", "v", space)

    _set_if_present(steered, "formation_weight", formation, space, rng, strength=strength)
    _set_if_present(steered, "leader_ratio", formation, space, rng, strength=strength)
    _set_if_present(steered, "role_switch_threshold", 1.0 - abs(formation - dispersion), space, rng, strength=strength)

    _set_if_present(steered, "scout_ratio", dispersion, space, rng, strength=strength)
    _set_if_present(steered, "target_density", dispersion, space, rng, strength=strength)
    _set_if_present(steered, "coverage_weight", dispersion, space, rng, strength=strength)

    _set_if_present(steered, "communication_radius", communication, space, rng, strength=strength)
    _set_if_present(steered, "message_delay", 1.0 - communication, space, rng, strength=strength)
    _set_if_present(steered, "dropout_rate", 1.0 - communication, space, rng, strength=strength)
    if "neighbor_top_k" in space.by_name:
        _set_if_present(steered, "neighbor_top_k", communication, space, rng, strength=strength)

    _set_if_present(steered, "success_weight", aggressiveness, space, rng, strength=strength)
    _set_if_present(steered, "progress_weight", aggressiveness, space, rng, strength=strength)
    _set_if_present(steered, "time_penalty", 1.0 - aggressiveness, space, rng, strength=strength)
    _set_if_present(steered, "obstacle_density", 1.0 - 0.55 * aggressiveness, space, rng, strength=strength)
    _set_if_present(steered, "entropy_weight", 0.35 + 0.45 * dispersion, space, rng, strength=strength)

    return space.repair(steered)
