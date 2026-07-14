"""Unified replay schema for MARVEL O/P/Q lite gates.

The schema is intentionally explicit.  It records source, split, descriptor
target, realized descriptor, action-mask contract, and leakage flags so lite
models cannot accidentally train on private or post-hoc information.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from method.marvel_descriptor_grounding import DESCRIPTOR_NAMES, candidate_descriptor_features


SCHEMA = "md_qd_swarm_marvel_opq_replay_v1"
EPISODE_SCHEMA = "md_qd_swarm_marvel_opq_episode_v1"
VALID_ROUTE_IDS = ("O", "P", "Q", "baseline", "official", "random", "sobol", "local_bridge")
VALID_DESC_SOURCES = ("neutral", "feasible", "qd_target", "boundary", "ood")
VALID_SPLITS = ("train", "dev", "heldout", "official_test")


def _as_float_tuple(values: Sequence[Any], size: int = 4) -> tuple[float, ...]:
    rows = []
    for value in values[:size]:
        try:
            rows.append(float(value))
        except Exception:
            rows.append(0.0)
    while len(rows) < size:
        rows.append(0.0)
    return tuple(rows)


def _shape(value: Any) -> list[int]:
    if hasattr(value, "shape"):
        return [int(dim) for dim in value.shape]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        shape = []
        cursor: Any = value
        while isinstance(cursor, Sequence) and not isinstance(cursor, (str, bytes)):
            shape.append(len(cursor))
            cursor = cursor[0] if cursor else []
        return shape
    return []


def _prefix(value: Any, max_items: int = 64) -> list[float]:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "reshape"):
        value = value.reshape(-1)
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        value = [value]
    out: list[float] = []
    stack = list(value)
    while stack and len(out) < max_items:
        item = stack.pop(0)
        if isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
            stack = list(item) + stack
            continue
        try:
            out.append(float(item))
        except Exception:
            out.append(0.0)
    return out


@dataclass
class MarvelOPQTransition:
    episode_id: str
    map_id: str
    map_id_original: str
    map_rotation_id: str
    split_id: str
    seed: int
    route_id: str
    agent_id: int
    desc_prime: tuple[float, float, float, float]
    desc_source: str
    descriptor_ood_status: str
    action: int
    action_source: str
    obs_graph: dict[str, Any] = field(default_factory=dict)
    frontier_distribution: dict[str, Any] = field(default_factory=dict)
    heading_features: dict[str, Any] = field(default_factory=dict)
    valid_action_mask: list[bool] = field(default_factory=list)
    candidate_waypoint_heading_features: list[dict[str, Any]] = field(default_factory=list)
    z_budget: float = 0.0
    desired_snd: float = 0.0
    archive_cell_target: str = ""
    reward_components: dict[str, float] = field(default_factory=dict)
    official_metrics_step: dict[str, Any] = field(default_factory=dict)
    official_metrics_episode: dict[str, Any] = field(default_factory=dict)
    realized_descriptor_step: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    realized_descriptor_episode: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    landing_error: float = 0.0
    landing_error_by_dimension: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    safety_correction: float = 0.0
    overlap_delta: float = 0.0
    travel_delta: float = 0.0
    model_uncertainty: float = 0.0
    policy_entropy: float = 0.0
    neutral_retention_score: float = 0.0
    desc_ablation_effect: float = 0.0
    generalization_gap_train_to_heldout: float = 0.0
    log_alpha: float = 0.0
    checkpoint_hash: str = ""
    config_hash: str = ""
    baseline_leakage_flag: bool = False
    map_morphology_tag: str = ""
    map_morphology_features: dict[str, float] = field(default_factory=dict)
    heldout_flag: bool = False

    def __post_init__(self) -> None:
        if self.route_id not in VALID_ROUTE_IDS:
            raise ValueError(f"invalid route_id={self.route_id!r}")
        if self.desc_source not in VALID_DESC_SOURCES:
            raise ValueError(f"invalid desc_source={self.desc_source!r}")
        if self.split_id not in VALID_SPLITS:
            raise ValueError(f"invalid split_id={self.split_id!r}")
        if len(self.desc_prime) != 4:
            raise ValueError("desc_prime must be 4D")
        if self.baseline_leakage_flag and self.route_id in {"baseline", "random", "sobol"}:
            raise ValueError("weak baselines may not receive OPQ-private descriptor or actor information")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["schema"] = SCHEMA
        payload["descriptor_axes"] = list(DESCRIPTOR_NAMES)
        return payload


@dataclass
class MarvelOPQEpisode:
    episode_id: str
    map_id: str
    map_id_original: str
    map_rotation_id: str
    split_id: str
    seed: int
    route_id: str
    desc_prime: tuple[float, float, float, float]
    desc_source: str
    descriptor_ood_status: str
    official_metrics_episode: dict[str, Any]
    realized_descriptor_episode: tuple[float, float, float, float]
    transitions_path: str = ""
    checkpoint_hash: str = ""
    config_hash: str = ""
    repeated_eval_count: int = 1
    corrected_archive_eligible: bool = False
    baseline_leakage_flag: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["schema"] = EPISODE_SCHEMA
        payload["descriptor_axes"] = list(DESCRIPTOR_NAMES)
        return payload


def summarize_official_observation(observation: Sequence[Any]) -> dict[str, Any]:
    names = (
        "node_inputs",
        "node_padding_mask",
        "edge_mask",
        "current_index",
        "current_edge",
        "edge_padding_mask",
        "frontier_distribution",
        "headings_visited",
        "neighbor_best_headings",
    )
    return {
        name: {"shape": _shape(value), "prefix": _prefix(value, max_items=32)}
        for name, value in zip(names, observation)
    }


def candidate_features_from_action_semantics(action_semantics: Mapping[str, Any]) -> list[dict[str, Any]]:
    actions = action_semantics.get("actions", [])
    if not isinstance(actions, Sequence):
        return []
    features = []
    for action in actions:
        if isinstance(action, Mapping):
            features.append(candidate_descriptor_features(action))
    return features


def build_transition_from_payload(payload: Mapping[str, Any]) -> MarvelOPQTransition:
    return MarvelOPQTransition(
        episode_id=str(payload.get("episode_id", "")),
        map_id=str(payload.get("map_id", "")),
        map_id_original=str(payload.get("map_id_original", payload.get("map_id", ""))),
        map_rotation_id=str(payload.get("map_rotation_id", "original")),
        split_id=str(payload.get("split_id", "train")),
        seed=int(payload.get("seed", 0)),
        route_id=str(payload.get("route_id", "baseline")),
        agent_id=int(payload.get("agent_id", 0)),
        desc_prime=_as_float_tuple(payload.get("desc_prime", (0.0, 0.0, 0.0, 0.0))),  # type: ignore[arg-type]
        desc_source=str(payload.get("desc_source", "neutral")),
        descriptor_ood_status=str(payload.get("descriptor_ood_status", "unknown")),
        action=int(payload.get("action", 0)),
        action_source=str(payload.get("action_source", "unknown")),
        obs_graph=dict(payload.get("obs_graph", {})),
        frontier_distribution=dict(payload.get("frontier_distribution", {})),
        heading_features=dict(payload.get("heading_features", {})),
        valid_action_mask=[bool(v) for v in payload.get("valid_action_mask", [])],
        candidate_waypoint_heading_features=list(payload.get("candidate_waypoint_heading_features", [])),
        z_budget=float(payload.get("z_budget", 0.0)),
        desired_snd=float(payload.get("desired_snd", 0.0)),
        archive_cell_target=str(payload.get("archive_cell_target", "")),
        reward_components=dict(payload.get("reward_components", {})),
        official_metrics_step=dict(payload.get("official_metrics_step", {})),
        official_metrics_episode=dict(payload.get("official_metrics_episode", {})),
        realized_descriptor_step=_as_float_tuple(payload.get("realized_descriptor_step", (0.0, 0.0, 0.0, 0.0))),  # type: ignore[arg-type]
        realized_descriptor_episode=_as_float_tuple(payload.get("realized_descriptor_episode", (0.0, 0.0, 0.0, 0.0))),  # type: ignore[arg-type]
        landing_error=float(payload.get("landing_error", 0.0)),
        landing_error_by_dimension=_as_float_tuple(payload.get("landing_error_by_dimension", (0.0, 0.0, 0.0, 0.0))),  # type: ignore[arg-type]
        safety_correction=float(payload.get("safety_correction", 0.0)),
        overlap_delta=float(payload.get("overlap_delta", 0.0)),
        travel_delta=float(payload.get("travel_delta", 0.0)),
        model_uncertainty=float(payload.get("model_uncertainty", 0.0)),
        policy_entropy=float(payload.get("policy_entropy", 0.0)),
        neutral_retention_score=float(payload.get("neutral_retention_score", 0.0)),
        desc_ablation_effect=float(payload.get("desc_ablation_effect", 0.0)),
        generalization_gap_train_to_heldout=float(payload.get("generalization_gap_train_to_heldout", 0.0)),
        log_alpha=float(payload.get("log_alpha", 0.0)),
        checkpoint_hash=str(payload.get("checkpoint_hash", "")),
        config_hash=str(payload.get("config_hash", "")),
        baseline_leakage_flag=bool(payload.get("baseline_leakage_flag", False)),
        map_morphology_tag=str(payload.get("map_morphology_tag", "")),
        map_morphology_features=dict(payload.get("map_morphology_features", {})),
        heldout_flag=bool(payload.get("heldout_flag", False)),
    )


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any] | MarvelOPQTransition | MarvelOPQEpisode]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for row in rows:
        if hasattr(row, "to_dict"):
            row = row.to_dict()  # type: ignore[assignment]
        lines.append(json.dumps(row, ensure_ascii=False, sort_keys=True))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def validate_replay_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    errors = []
    route_counts: dict[str, int] = {}
    for index, row in enumerate(rows):
        try:
            transition = build_transition_from_payload(row)
        except Exception as exc:
            errors.append({"index": index, "error": str(exc)})
            continue
        route_counts[transition.route_id] = route_counts.get(transition.route_id, 0) + 1
        if not transition.valid_action_mask:
            errors.append({"index": index, "error": "missing valid_action_mask"})
        if not transition.candidate_waypoint_heading_features:
            errors.append({"index": index, "error": "missing candidate_waypoint_heading_features"})
    return {
        "schema": SCHEMA,
        "row_count": len(rows),
        "route_counts": route_counts,
        "error_count": len(errors),
        "errors": errors[:100],
        "ok": len(errors) == 0,
    }
