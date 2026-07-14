"""Official MARVEL-environment alignment gate.

This script deliberately separates two claims:

* the official MARVEL checkpoint is evaluated with the official PolicyNet and
  TestWorker on maps_test;
* MD-QD/baseline archive elites are evaluated in the same official MARVEL
  Env/maps/metrics, but through a descriptor-conditioned waypoint executor
  because they are not official MARVEL neural checkpoints.

It does not claim that MD-QD has replaced the official MARVEL policy. The gate
checks whether the MD-QD repertoire remains competitive on official metrics and
offers substantially more repertoire coverage than sampling/baseline elites.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable

import numpy as np
import torch

from method.marvel_official_contract import (
    official_cell_id,
    official_descriptor,
    official_metric_quality,
)


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_argparser() -> argparse.ArgumentParser:
    root = project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--marvel-root",
        default=str(root / "external" / "public_benchmarks" / "MARVEL"),
    )
    parser.add_argument(
        "--summary",
        default=str(root / "paper_notes" / "patch358_marvel_direct_executor_gate4_b120_full" / "marvel_matrix_summary.json"),
    )
    parser.add_argument("--output-dir", default=str(root / "paper_notes" / "patch359_marvel_official_alignment_gate"))
    parser.add_argument("--algorithms", nargs="+", default=["md_qd_swarm", "random", "sobol", "map_elites"])
    parser.add_argument("--episodes", type=int, default=5, help="Number of maps_test episodes per evaluated policy/candidate.")
    parser.add_argument("--episode-start", type=int, default=0, help="First maps_test episode index to evaluate.")
    parser.add_argument("--max-elites-per-algorithm", type=int, default=6)
    parser.add_argument(
        "--skip-candidates",
        action="store_true",
        help="Run official checkpoint calibration only; do not evaluate archive/baseline candidates.",
    )
    parser.add_argument(
        "--selection-mode",
        choices=[
            "top_quality",
            "active_top_quality",
            "stratified_cells",
            "diverse_descriptor",
            "active_diverse_descriptor",
        ],
        default="top_quality",
        help=(
            "How to select local archive elites before official MARVEL evaluation. "
            "active_* filters MD-QD to descriptor-conditioned elites when available."
        ),
    )
    parser.add_argument(
        "--candidate-pool-multiplier",
        type=int,
        default=8,
        help="Pool size multiplier used by descriptor-diverse selection modes.",
    )
    parser.add_argument("--n-agent", type=int, default=6)
    parser.add_argument("--fov", type=float, default=120.0)
    parser.add_argument("--sensor-range", type=float, default=10.0)
    parser.add_argument(
        "--communication-radius",
        type=float,
        default=None,
        help="Radius used for communication connectivity proxy. Defaults to sensor_range * 0.9.",
    )
    parser.add_argument("--explored-rate-margin", type=float, default=0.10)
    parser.add_argument(
        "--candidate-id-filter",
        default=None,
        help="Optional text/JSON file of candidate_id values to evaluate after normal algorithm filtering.",
    )
    parser.add_argument("--seed", type=int, default=230625)
    return parser


@contextmanager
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


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _read_candidate_id_filter(path: str | None) -> set[str] | None:
    if not path:
        return None
    filter_path = Path(path)
    if not filter_path.exists():
        raise FileNotFoundError(f"candidate id filter not found: {filter_path}")
    raw = filter_path.read_text(encoding="utf-8").strip()
    if not raw:
        return set()
    if raw.startswith("["):
        return {str(item) for item in json.loads(raw)}
    ids: set[str] = set()
    for line in raw.splitlines():
        item = line.strip()
        if item and not item.startswith("#"):
            ids.add(item)
    return ids


def _safe_mean(values: Iterable[float]) -> float:
    items = [float(value) for value in values if math.isfinite(float(value))]
    return float(mean(items)) if items else 0.0


def _safe_std(values: Iterable[float]) -> float:
    items = [float(value) for value in values if math.isfinite(float(value))]
    return float(pstdev(items)) if len(items) > 1 else 0.0


def _safe_optional_mean(values: Iterable[Any]) -> float | None:
    items: list[float] = []
    for value in values:
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            items.append(float(value))
    return float(mean(items)) if items else None


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _metric_quality(metrics: dict[str, Any]) -> float:
    return official_metric_quality(metrics)


def _pairwise_distances(locations: Any) -> list[float]:
    arr = np.asarray(locations, dtype=float).reshape(-1, 2)
    distances: list[float] = []
    for i in range(len(arr)):
        for j in range(i + 1, len(arr)):
            distances.append(float(np.linalg.norm(arr[i] - arr[j])))
    return distances


def _duplicate_waypoint_pairs(locations: Any) -> int:
    arr = np.asarray(locations, dtype=float).reshape(-1, 2)
    keys = [(round(float(row[0]), 6), round(float(row[1]), 6)) for row in arr]
    counts = Counter(keys)
    return int(sum(count * (count - 1) // 2 for count in counts.values() if count > 1))


def _communication_proxy(locations: Any, communication_radius: float) -> dict[str, float]:
    arr = np.asarray(locations, dtype=float).reshape(-1, 2)
    n = int(len(arr))
    if n <= 1:
        return {
            "min_pairwise_distance": 0.0,
            "mean_pairwise_distance": 0.0,
            "max_pairwise_distance": 0.0,
            "communication_connected": 1.0,
            "communication_components": 1.0,
            "communication_avg_degree": 0.0,
            "communication_edge_fraction": 1.0,
        }
    distances = _pairwise_distances(arr)
    parent = list(range(n))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(a: int, b: int) -> None:
        root_a = find(a)
        root_b = find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    edge_count = 0
    for i in range(n):
        for j in range(i + 1, n):
            if float(np.linalg.norm(arr[i] - arr[j])) <= float(communication_radius):
                edge_count += 1
                union(i, j)
    components = len({find(i) for i in range(n)})
    max_edges = n * (n - 1) / 2
    return {
        "min_pairwise_distance": float(min(distances)) if distances else 0.0,
        "mean_pairwise_distance": _safe_mean(distances),
        "max_pairwise_distance": float(max(distances)) if distances else 0.0,
        "communication_connected": 1.0 if components == 1 else 0.0,
        "communication_components": float(components),
        "communication_avg_degree": float(2 * edge_count / max(1, n)),
        "communication_edge_fraction": float(edge_count / max(1.0, max_edges)),
    }


def _descriptor(metrics: dict[str, Any]) -> tuple[float, float, float, float]:
    return official_descriptor(metrics)


def _cell_id(descriptor: tuple[float, float, float, float], bins: int = 6) -> str:
    return official_cell_id(descriptor, bins=bins)


def _aggregate_episode_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    out = {
        "episodes": len(rows),
        "travel_dist_mean": _safe_mean(row["travel_dist"] for row in rows),
        "travel_dist_std": _safe_std(row["travel_dist"] for row in rows),
        "explored_rate_mean": _safe_mean(row["explored_rate"] for row in rows),
        "explored_rate_std": _safe_std(row["explored_rate"] for row in rows),
        "success_rate_mean": _safe_mean(1.0 if row["success_rate"] else 0.0 for row in rows),
        "makespan_steps_mean": _safe_mean(row["makespan_steps"] for row in rows),
        "overlap_ratio_mean": _safe_mean(row["overlap_ratio_mean"] for row in rows),
        "overlap_ratio_std": _safe_std(row["overlap_ratio_mean"] for row in rows),
        "quality_mean": _safe_mean(row["official_quality"] for row in rows),
        "quality_std": _safe_std(row["official_quality"] for row in rows),
        "waypoint_conflict_pairs_mean": _safe_optional_mean(row.get("waypoint_conflict_pairs_mean") for row in rows),
        "waypoint_conflict_resolution_count_mean": _safe_optional_mean(
            row.get("waypoint_conflict_resolution_count") for row in rows
        ),
        "collision_proxy_count_mean": _safe_optional_mean(row.get("collision_proxy_count") for row in rows),
        "min_pairwise_distance_mean": _safe_optional_mean(row.get("min_pairwise_distance_mean") for row in rows),
        "mean_pairwise_distance_mean": _safe_optional_mean(row.get("mean_pairwise_distance_mean") for row in rows),
        "communication_connected_fraction_mean": _safe_optional_mean(
            row.get("communication_connected_fraction") for row in rows
        ),
        "communication_components_mean": _safe_optional_mean(row.get("communication_components_mean") for row in rows),
        "communication_avg_degree_mean": _safe_optional_mean(row.get("communication_avg_degree_mean") for row in rows),
        "communication_edge_fraction_mean": _safe_optional_mean(
            row.get("communication_edge_fraction_mean") for row in rows
        ),
    }
    dist90 = [float(row["dist_to_0_90"]) for row in rows if isinstance(row.get("dist_to_0_90"), (int, float))]
    out["dist_to_0_90_mean"] = _safe_mean(dist90) if dist90 else None
    out["dist_to_0_90_std"] = _safe_std(dist90) if dist90 else None
    return out


def _load_official_policy(device: torch.device):
    from test_parameter import EMBEDDING_DIM, LOAD_FOLDER_NAME, NODE_INPUT_DIM, NUM_ANGLES_BIN
    from utils.model import PolicyNet

    network = PolicyNet(NODE_INPUT_DIM, EMBEDDING_DIM, NUM_ANGLES_BIN).to(device)
    checkpoint = torch.load(f"load_model/{LOAD_FOLDER_NAME}/checkpoint.pth", map_location=device)
    network.load_state_dict(checkpoint["policy_model"])
    network.eval()
    return network


def _run_official_checkpoint_episode(
    *,
    episode: int,
    network: Any,
    n_agent: int,
    fov: float,
    sensor_range: float,
    communication_radius: float,
    device: torch.device,
) -> dict[str, Any]:
    from utils.test_worker import TestWorker

    worker = TestWorker(
        0,
        network,
        episode,
        n_agent,
        fov,
        sensor_range,
        sensor_range * 0.9,
        device=device,
        save_image=False,
        greedy=True,
    )
    worker.run_episode()
    metrics = dict(worker.perf_metrics)
    final_proxy = _communication_proxy(worker.env.robot_locations, communication_radius)
    metrics.update(
        {
            "proxy_scope": "final_state_only",
            "waypoint_conflict_pairs_mean": float(_duplicate_waypoint_pairs(worker.env.robot_locations)),
            "waypoint_conflict_resolution_count": None,
            "collision_proxy_count": None,
            "min_pairwise_distance_mean": final_proxy["min_pairwise_distance"],
            "mean_pairwise_distance_mean": final_proxy["mean_pairwise_distance"],
            "communication_connected_fraction": final_proxy["communication_connected"],
            "communication_components_mean": final_proxy["communication_components"],
            "communication_avg_degree_mean": final_proxy["communication_avg_degree"],
            "communication_edge_fraction_mean": final_proxy["communication_edge_fraction"],
        }
    )
    return _normalize_official_metrics(metrics, episode=episode)


def _normalize_official_metrics(metrics: dict[str, Any], *, episode: int) -> dict[str, Any]:
    overlap_history = [float(item) for item in metrics.get("overlap_ratio_history", [])]
    length_history = [float(item) for item in metrics.get("length_history", [])]
    raw_dist90 = metrics.get("dist_to_0_90")
    if isinstance(raw_dist90, np.ndarray):
        dist90 = float(raw_dist90.reshape(-1)[0]) if raw_dist90.size else None
    elif isinstance(raw_dist90, list):
        dist90 = float(raw_dist90[0]) if raw_dist90 else None
    elif isinstance(raw_dist90, (int, float)):
        dist90 = float(raw_dist90)
    else:
        dist90 = None
    out = {
        "episode": int(episode),
        "travel_dist": float(metrics.get("travel_dist", 0.0)),
        "explored_rate": float(metrics.get("explored_rate", 0.0)),
        "success_rate": bool(metrics.get("success_rate", False)),
        "dist_to_0_90": dist90,
        "makespan_steps": max(0, len(length_history) - 1),
        "overlap_ratio_mean": _safe_mean(overlap_history),
        "overlap_ratio_std": _safe_std(overlap_history),
        "length_history": length_history,
        "explored_rate_history": [float(item) for item in metrics.get("explored_rate_history", [])],
        "overlap_ratio_history": overlap_history,
        "proxy_scope": metrics.get("proxy_scope", "native_or_uninstrumented"),
        "waypoint_conflict_pairs_mean": metrics.get("waypoint_conflict_pairs_mean"),
        "waypoint_conflict_resolution_count": metrics.get("waypoint_conflict_resolution_count"),
        "collision_proxy_count": metrics.get("collision_proxy_count"),
        "min_pairwise_distance_mean": metrics.get("min_pairwise_distance_mean"),
        "mean_pairwise_distance_mean": metrics.get("mean_pairwise_distance_mean"),
        "communication_connected_fraction": metrics.get("communication_connected_fraction"),
        "communication_components_mean": metrics.get("communication_components_mean"),
        "communication_avg_degree_mean": metrics.get("communication_avg_degree_mean"),
        "communication_edge_fraction_mean": metrics.get("communication_edge_fraction_mean"),
    }
    out["official_quality"] = _metric_quality(out)
    out["official_descriptor"] = list(_descriptor(out))
    return out


def _record_quality(row: dict[str, Any]) -> float:
    return float(row.get("archive_cell_quality", row.get("quality", 0.0)))


def _record_descriptor_vector(row: dict[str, Any]) -> tuple[float, ...]:
    target = _target_from_record(row)
    if target is not None:
        return tuple(float(item) for item in target)
    descriptor = row.get("descriptor")
    if isinstance(descriptor, dict):
        values = descriptor.get("values")
        if isinstance(values, list) and values:
            return tuple(_clip(float(item)) for item in values[:4])
    axes = _candidate_axis_values(row)
    return (
        axes["compactness"],
        axes["dispersion"],
        axes["communication"],
        axes["aggressiveness"],
    )


def _descriptor_distance(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    if not a or not b:
        return 0.0
    dim = min(len(a), len(b))
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(dim)) / max(1, dim))


def _direct_executor_active(row: dict[str, Any]) -> bool:
    metrics = row.get("metrics")
    active = float(metrics.get("marvel_direct_executor_active", 0.0)) if isinstance(metrics, dict) else 0.0
    return _target_from_record(row) is not None or active >= 0.5


def _select_diverse_descriptor(candidates: list[dict[str, Any]], max_elites: int, pool_multiplier: int) -> list[dict[str, Any]]:
    if not candidates:
        return []
    limit = max(max_elites, max_elites * max(1, int(pool_multiplier)))
    pool = sorted(candidates, key=_record_quality, reverse=True)[:limit]
    if len(pool) <= max_elites:
        return pool
    qualities = [_record_quality(row) for row in pool]
    q_min = min(qualities)
    q_span = max(1.0e-9, max(qualities) - q_min)
    selected = [pool[0]]
    remaining = pool[1:]
    while remaining and len(selected) < max_elites:
        selected_vectors = [_record_descriptor_vector(row) for row in selected]

        def score(row: dict[str, Any]) -> float:
            q_norm = (_record_quality(row) - q_min) / q_span
            vector = _record_descriptor_vector(row)
            novelty = min(_descriptor_distance(vector, selected_vector) for selected_vector in selected_vectors)
            return 0.55 * q_norm + 0.45 * novelty

        chosen = max(remaining, key=score)
        selected.append(chosen)
        remaining.remove(chosen)
    return selected


def _select_archive_elites(
    summary: dict[str, Any],
    algorithms: list[str],
    max_elites: int,
    *,
    selection_mode: str,
    candidate_pool_multiplier: int,
    candidate_id_filter: set[str] | None,
) -> dict[str, list[dict[str, Any]]]:
    selected: dict[str, list[dict[str, Any]]] = {}
    for algorithm in algorithms:
        candidates: list[dict[str, Any]] = []
        for run in summary.get("runs", []):
            if str(run.get("algorithm")) != algorithm:
                continue
            run_dir = Path(run["run_dir"])
            records = {row["candidate_id"]: row for row in _read_jsonl(run_dir / "evaluations.jsonl")}
            archive = _read_json(run_dir / "archive.json")
            for cell in archive.get("cells", []):
                record = records.get(str(cell.get("candidate_id")))
                if record is None:
                    continue
                if candidate_id_filter is not None and str(record.get("candidate_id")) not in candidate_id_filter:
                    continue
                item = dict(record)
                item["algorithm"] = algorithm
                item["run_seed"] = run.get("seed")
                item["run_dir"] = str(run_dir)
                item["archive_cell_id"] = cell.get("cell_id")
                item["archive_cell_quality"] = float(cell.get("quality", item.get("quality", 0.0)))
                candidates.append(item)
        candidates.sort(key=_record_quality, reverse=True)
        mode = str(selection_mode)
        if mode.startswith("active_") and algorithm == "md_qd_swarm":
            active = [row for row in candidates if _direct_executor_active(row)]
            if active:
                candidates = active
        if mode == "stratified_cells":
            best_by_cell: dict[str, dict[str, Any]] = {}
            for row in candidates:
                cell_id = str(row.get("archive_cell_id", "unknown"))
                if cell_id not in best_by_cell or _record_quality(row) > _record_quality(best_by_cell[cell_id]):
                    best_by_cell[cell_id] = row
            candidates = sorted(best_by_cell.values(), key=_record_quality, reverse=True)
            selected[algorithm] = _select_diverse_descriptor(
                candidates,
                max(1, int(max_elites)),
                int(candidate_pool_multiplier),
            )
        elif mode in {"diverse_descriptor", "active_diverse_descriptor"}:
            selected[algorithm] = _select_diverse_descriptor(
                candidates,
                max(1, int(max_elites)),
                int(candidate_pool_multiplier),
            )
        else:
            selected[algorithm] = candidates[: max(1, int(max_elites))]
    return selected


def _target_from_record(record: dict[str, Any]) -> tuple[float, float, float, float] | None:
    raw = record.get("target_descriptor")
    if isinstance(raw, (list, tuple)) and len(raw) >= 4:
        return tuple(_clip(float(item)) for item in raw[:4])  # type: ignore[return-value]
    return None


def _candidate_axis_values(record: dict[str, Any]) -> dict[str, float]:
    values = dict(record.get("values") or {})
    target = _target_from_record(record)
    compactness = target[0] if target else _clip(values.get("formation_weight", 1.0) / 2.5)
    dispersion = target[1] if target else _clip(0.22 + 0.55 * float(values.get("scout_ratio", 0.24)))
    communication = target[2] if target else _clip(float(values.get("communication_radius", 12.0)) / 25.0)
    aggressiveness = target[3] if target else _clip(0.25 + 0.5 * float(values.get("deadline_pressure", 0.3)))
    return {
        "compactness": compactness,
        "dispersion": dispersion,
        "communication": communication,
        "aggressiveness": aggressiveness,
        "coverage_weight": float(values.get("coverage_weight", 1.0)),
        "formation_weight": float(values.get("formation_weight", 1.0)),
        "communication_radius": float(values.get("communication_radius", 12.0)),
    }


def _choose_candidate_waypoint(robot: Any, robot_locations: np.ndarray, record: dict[str, Any]) -> tuple[np.ndarray, int, int]:
    # Calling get_observation updates neighbor_best_indices using official code.
    observation = robot.get_observation(pad=False)
    _node_inputs, _node_padding_mask, _edge_mask, _current_index, current_edge, _edge_padding_mask, _frontier, _heading, _neighbor_headings = observation
    neighbor_indices = [int(item) for item in current_edge[0, :, 0].detach().cpu().numpy().tolist()]
    axes = _candidate_axis_values(record)
    node_coords = robot.node_coords
    center = np.mean(robot_locations, axis=0)
    current = np.asarray(robot.location, dtype=float)
    map_scale = max(1.0, float(np.linalg.norm(np.ptp(node_coords, axis=0))) if len(node_coords) > 1 else 1.0)
    best_score = -1e18
    best_node = int(robot.current_index)
    best_heading_idx = int((robot.heading / 360.0) * robot.num_angles_bin) % robot.num_angles_bin
    for local_idx, node_idx in enumerate(neighbor_indices):
        if node_idx < 0 or node_idx >= len(node_coords):
            continue
        coords = np.asarray(node_coords[node_idx], dtype=float)
        utility = float(robot.utility[node_idx]) if node_idx < len(robot.utility) else 0.0
        utility_norm = _clip(utility / max(1.0, float(np.max(robot.utility)) if len(robot.utility) else 1.0))
        dist_current = float(np.linalg.norm(coords - current)) / map_scale
        dist_center = float(np.linalg.norm(coords - center)) / map_scale
        spread_score = (axes["dispersion"] - 0.5) * dist_center
        cohesion_score = (axes["compactness"] - 0.5) * (1.0 - _clip(dist_center))
        comm_score = (axes["communication"] - 0.5) * (1.0 - _clip(dist_center / max(0.2, axes["communication_radius"] / 25.0)))
        move_penalty = (0.30 - 0.18 * axes["aggressiveness"]) * dist_current
        stay_penalty = 0.25 if node_idx == int(robot.current_index) else 0.0
        score = (
            (0.85 + 0.18 * axes["coverage_weight"]) * utility_norm
            + 0.75 * spread_score
            + 0.65 * cohesion_score
            + 0.35 * comm_score
            - move_penalty
            - stay_penalty
        )
        if score > best_score:
            best_score = score
            best_node = node_idx
            heading_options = robot.neighbor_best_indices[local_idx] if local_idx < len(robot.neighbor_best_indices) else [best_heading_idx]
            heading_options = np.asarray(heading_options, dtype=float).reshape(-1)
            if len(heading_options) == 0:
                best_heading_idx = int((robot.heading / 360.0) * robot.num_angles_bin) % robot.num_angles_bin
            else:
                # High aggressiveness takes the first/frontier-dominant heading;
                # lower aggressiveness uses the middle option for smoother scans.
                pick = 0 if axes["aggressiveness"] >= 0.55 else min(len(heading_options) - 1, len(heading_options) // 2)
                best_heading_idx = int(heading_options[pick]) % robot.num_angles_bin
    return np.asarray(node_coords[best_node], dtype=float), best_node, best_heading_idx


def _run_candidate_episode(
    *,
    episode: int,
    record: dict[str, Any],
    n_agent: int,
    fov: float,
    sensor_range: float,
    communication_radius: float,
    device: torch.device,
) -> dict[str, Any]:
    from test_parameter import INITIAL_EXPLORED_RATE, MAX_EPISODE_STEP, NUM_ANGLES_BIN, NUM_SIM_STEPS
    from utils.agent import Agent
    from utils.env_test import Env
    from utils.ground_truth_node_manager import GroundTruthNodeManager
    from utils.model import PolicyNet
    from utils.motion_model import compute_allowable_heading
    from utils.node_manager import NodeManager
    from utils.utils import get_cell_position_from_coords

    dummy_policy = PolicyNet(6, 128, NUM_ANGLES_BIN).to(device)
    dummy_policy.eval()
    env = Env(episode, fov, n_agent, sensor_range, plot=False)
    node_manager = NodeManager(fov, sensor_range, sensor_range * 0.9, plot=False)
    ground_truth_node_manager = GroundTruthNodeManager(node_manager, env.ground_truth_info, sensor_range, device=device, plot=False)
    robots = [
        Agent(i, dummy_policy, fov, env.angles[i], sensor_range, node_manager, ground_truth_node_manager, device, False)
        for i in range(n_agent)
    ]
    for robot in robots:
        robot.update_graph(env.belief_info, env.robot_locations[robot.id].copy())
    for robot in robots:
        robot.update_planning_state(env.robot_locations)

    reach_checkpoint = False
    trajectory_length = 0.0
    max_travel_dist = 0.0
    length_history = [0.0]
    explored_rate_history = [float(env.explored_rate)]
    overlap_ratio_history = [float(_compute_candidate_overlap(env, robots, env.robot_locations, env.angles, sensor_range))]
    initial_comm = _communication_proxy(env.robot_locations, communication_radius)
    waypoint_conflict_pairs_history: list[float] = [float(_duplicate_waypoint_pairs(env.robot_locations))]
    min_pairwise_distance_history: list[float] = [initial_comm["min_pairwise_distance"]]
    mean_pairwise_distance_history: list[float] = [initial_comm["mean_pairwise_distance"]]
    communication_connected_history: list[float] = [initial_comm["communication_connected"]]
    communication_components_history: list[float] = [initial_comm["communication_components"]]
    communication_avg_degree_history: list[float] = [initial_comm["communication_avg_degree"]]
    communication_edge_fraction_history: list[float] = [initial_comm["communication_edge_fraction"]]
    conflict_resolution_count = 0
    done = False
    for _step in range(MAX_EPISODE_STEP):
        selected_locations: list[np.ndarray] = []
        dist_list: list[float] = []
        next_node_index_list: list[int] = []
        next_heading_index_list: list[int] = []
        for robot in robots:
            next_location, next_node_index, next_heading_index = _choose_candidate_waypoint(robot, env.robot_locations, record)
            selected_locations.append(np.asarray(next_location, dtype=float))
            dist_list.append(float(np.linalg.norm(next_location - robot.location)))
            next_node_index_list.append(int(next_node_index))
            next_heading_index_list.append(int(next_heading_index))

        selected_locations_array = np.array(selected_locations).reshape(-1, 2)
        waypoint_conflict_pairs_history.append(float(_duplicate_waypoint_pairs(selected_locations_array)))
        arriving_sequence = np.argsort(np.array(dist_list))
        selected_in_arrival = np.array(selected_locations_array)[arriving_sequence]
        for j, selected_location in enumerate(selected_in_arrival):
            solved = selected_in_arrival[:j]
            if len(solved) == 0:
                continue
            while selected_location[0] + selected_location[1] * 1j in solved[:, 0] + solved[:, 1] * 1j:
                conflict_resolution_count += 1
                robot_id = arriving_sequence[j]
                nearby_nodes = robots[robot_id].node_manager.nodes_dict.nearest_neighbors(selected_location.tolist(), 25)
                for node in nearby_nodes:
                    coords = node.data.coords
                    if coords[0] + coords[1] * 1j in solved[:, 0] + solved[:, 1] * 1j:
                        continue
                    selected_location = coords
                    break
                selected_in_arrival[j] = selected_location
                selected_locations_array[robot_id] = selected_location

        robot_locations_sim: list[np.ndarray] = []
        robot_headings_sim: list[list[float]] = []
        final_headings: list[float] = []
        for robot, next_location, next_heading_index in zip(robots, selected_locations_array, next_heading_index_list):
            current_cell = get_cell_position_from_coords(robot.location, env.belief_info)
            robot_cell = get_cell_position_from_coords(next_location, env.belief_info)
            next_heading = next_heading_index * (360 / NUM_ANGLES_BIN)
            final_heading = compute_allowable_heading(
                robot.location,
                next_location,
                robot.heading,
                next_heading,
                robot.velocity,
                robot.yaw_rate,
            )
            intermediate_cells = np.linspace(current_cell, robot_cell, NUM_SIM_STEPS + 1)[1:]
            intermediate_cells = np.round(intermediate_cells).astype(int)
            intermediate_headings = _smooth_heading(robot.heading, final_heading, steps=NUM_SIM_STEPS)
            robot_locations_sim.append(intermediate_cells)
            robot_headings_sim.append(intermediate_headings)
            final_headings.append(float(final_heading))
            robot.update_heading(final_heading)

        for sim_idx in range(NUM_SIM_STEPS):
            for robot_idx in range(n_agent):
                env.update_robot_belief(robot_locations_sim[robot_idx][sim_idx], robot_headings_sim[robot_idx][sim_idx])

        for robot, next_location, next_node_index in zip(robots, selected_locations_array, next_node_index_list):
            env.final_sim_step(next_location, robot.id)
            robot.update_graph(env.belief_info, env.robot_locations[robot.id].copy())
        for robot in robots:
            robot.update_planning_state(env.robot_locations)

        overlap = _compute_candidate_overlap(env, robots, selected_locations_array, final_headings, sensor_range)
        comm_proxy = _communication_proxy(selected_locations_array, communication_radius)
        max_travel_dist += max(dist_list) if dist_list else 0.0
        length_history.append(float(max_travel_dist))
        explored_rate_history.append(float(env.explored_rate))
        overlap_ratio_history.append(float(overlap))
        min_pairwise_distance_history.append(comm_proxy["min_pairwise_distance"])
        mean_pairwise_distance_history.append(comm_proxy["mean_pairwise_distance"])
        communication_connected_history.append(comm_proxy["communication_connected"])
        communication_components_history.append(comm_proxy["communication_components"])
        communication_avg_degree_history.append(comm_proxy["communication_avg_degree"])
        communication_edge_fraction_history.append(comm_proxy["communication_edge_fraction"])
        if env.explored_rate > INITIAL_EXPLORED_RATE and not reach_checkpoint:
            trajectory_length = max(float(robot.travel_dist) for robot in robots)
            reach_checkpoint = True
        if env.explored_rate > 0.99:
            done = True
            break

    metrics = {
        "travel_dist": max(float(robot.travel_dist) for robot in robots),
        "explored_rate": float(env.explored_rate),
        "success_rate": bool(done),
        "dist_to_0_90": trajectory_length if trajectory_length > 0 else None,
        "length_history": length_history,
        "explored_rate_history": explored_rate_history,
        "overlap_ratio_history": overlap_ratio_history,
        "proxy_scope": "step_level_selected_waypoints",
        "waypoint_conflict_pairs_mean": _safe_mean(waypoint_conflict_pairs_history),
        "waypoint_conflict_resolution_count": float(conflict_resolution_count),
        "collision_proxy_count": float(conflict_resolution_count),
        "min_pairwise_distance_mean": _safe_mean(min_pairwise_distance_history),
        "mean_pairwise_distance_mean": _safe_mean(mean_pairwise_distance_history),
        "communication_connected_fraction": _safe_mean(communication_connected_history),
        "communication_components_mean": _safe_mean(communication_components_history),
        "communication_avg_degree_mean": _safe_mean(communication_avg_degree_history),
        "communication_edge_fraction_mean": _safe_mean(communication_edge_fraction_history),
    }
    return _normalize_official_metrics(metrics, episode=episode)


def _smooth_heading(prev_heading: float, heading: float, *, steps: int) -> list[float]:
    prev_heading = prev_heading % 360
    heading = heading % 360
    diff = heading - prev_heading
    if abs(diff) > 180:
        diff = diff - 360 if diff > 0 else diff + 360
    values = [(prev_heading + i * diff / steps) % 360 for i in range(1, steps)]
    values.append(heading)
    return values


def _compute_candidate_overlap(env: Any, robots: list[Any], locations: Any, headings: Any, sensor_range: float) -> float:
    # Reuse TestWorker's overlap routine without constructing an official worker.
    from shapely.geometry import Point, Polygon
    from skimage.draw import polygon as sk_polygon
    from utils.utils import get_cell_position_from_coords, get_free_and_connected_map

    masks = []
    for location, heading in zip(locations, headings):
        mask = np.zeros_like(env.ground_truth)
        location_cell = get_cell_position_from_coords(location, env.belief_info)
        robot_point = Point(location_cell)
        start_angle = (float(heading) - float(env.fov) / 2 + 360) % 360
        end_angle = (float(heading) + float(env.fov) / 2) % 360
        if start_angle <= end_angle:
            angle_range = np.linspace(start_angle, end_angle, 20)
        else:
            angle_range = np.concatenate([np.linspace(start_angle, 360, 10), np.linspace(0, end_angle, 10)])
        sector_points = [robot_point]
        for angle in angle_range:
            x = location_cell[0] + sensor_range / env.cell_size * np.cos(np.radians(angle))
            y = location_cell[1] + sensor_range / env.cell_size * np.sin(np.radians(angle))
            sector_points.append(Point(x, y))
        sector_points.append(robot_point)
        sector = Polygon(sector_points)
        x_coords, y_coords = sector.exterior.xy
        y_coords = np.rint(y_coords).astype(int)
        x_coords = np.rint(x_coords).astype(int)
        rr, cc = sk_polygon(
            [int(round(y)) for y in y_coords],
            [int(round(x)) for x in x_coords],
            shape=mask.shape,
        )
        free_connected_map = get_free_and_connected_map(location, env.belief_info)
        mask[rr, cc] = free_connected_map[rr, cc] == free_connected_map[location_cell[1], location_cell[0]]
        masks.append(mask)
    total_mask = np.sum(masks, axis=0)
    total_sensing_area = np.sum(total_mask > 0)
    if total_sensing_area <= 0:
        return 0.0
    total_overlap_area = np.sum(total_mask > 1)
    return float(total_overlap_area / total_sensing_area)


def _candidate_summary(policy_rows: list[dict[str, Any]], *, bins: int = 6) -> dict[str, Any]:
    candidate_rows: list[dict[str, Any]] = []
    for row in policy_rows:
        episodes = row["episodes"]
        agg = _aggregate_episode_metrics(episodes)
        desc = _descriptor(
            {
                "explored_rate": agg.get("explored_rate_mean", 0.0),
                "overlap_ratio_mean": agg.get("overlap_ratio_mean", 0.0),
                "travel_dist": agg.get("travel_dist_mean", 0.0),
                "dist_to_0_90": agg.get("dist_to_0_90_mean", agg.get("travel_dist_mean", 0.0)),
                "success_rate": agg.get("success_rate_mean", 0.0) >= 0.5,
            }
        )
        episode_descriptors = [list(_descriptor(ep)) for ep in episodes]
        episode_cell_ids = [_cell_id(tuple(desc), bins=bins) for desc in episode_descriptors]
        aggregate_cell = _cell_id(desc, bins=bins)
        cell_stability = (
            sum(1 for cell_id in episode_cell_ids if cell_id == aggregate_cell) / max(1, len(episode_cell_ids))
        )
        modal_cell_id = None
        modal_cell_fraction = 0.0
        if episode_cell_ids:
            modal_cell_id, modal_count = Counter(episode_cell_ids).most_common(1)[0]
            modal_cell_fraction = modal_count / max(1, len(episode_cell_ids))
        if episode_descriptors:
            descriptor_std = [
                _safe_std(desc[dim] for desc in episode_descriptors)
                for dim in range(min(4, len(episode_descriptors[0])))
            ]
        else:
            descriptor_std = [0.0, 0.0, 0.0, 0.0]
        descriptor_std_mean = _safe_mean(descriptor_std)
        candidate_rows.append(
            {
                "policy_id": row["policy_id"],
                "algorithm": row["algorithm"],
                "episode_metrics": agg,
                "episode_descriptors": episode_descriptors,
                "episode_cell_ids": episode_cell_ids,
                "official_descriptor": list(desc),
                "official_cell_id": aggregate_cell,
                "official_quality": float(agg.get("quality_mean", 0.0)),
                "official_quality_robust": max(0.0, float(agg.get("quality_mean", 0.0)) - 0.05 * descriptor_std_mean),
                "official_descriptor_std": descriptor_std,
                "official_descriptor_std_mean": descriptor_std_mean,
                "official_cell_stability": cell_stability,
                "official_modal_cell_id": modal_cell_id,
                "official_modal_cell_fraction": modal_cell_fraction,
                "episode_rows": episodes,
                "archive_cell_id": row.get("archive_cell_id"),
                "source_quality": row.get("source_quality"),
                "source_descriptor": row.get("source_descriptor"),
                "source_target_descriptor": row.get("source_target_descriptor"),
                "direct_executor_active": row.get("direct_executor_active"),
                "selection_mode": row.get("selection_mode"),
            }
        )
    cells: dict[str, float] = {}
    robust_cells: dict[str, float] = {}
    modal_cells: dict[str, float] = {}
    modal_robust_cells: dict[str, float] = {}
    stability_weighted_modal_cells: dict[str, float] = {}
    for row in candidate_rows:
        cell = str(row["official_cell_id"])
        quality = float(row["official_quality"])
        cells[cell] = max(cells.get(cell, -1e9), quality)
        robust_quality = float(row.get("official_quality_robust", quality))
        robust_cells[cell] = max(robust_cells.get(cell, -1e9), robust_quality)
        modal_cell = row.get("official_modal_cell_id")
        if modal_cell:
            modal_cell = str(modal_cell)
            modal_cells[modal_cell] = max(modal_cells.get(modal_cell, -1e9), quality)
            modal_robust_cells[modal_cell] = max(modal_robust_cells.get(modal_cell, -1e9), robust_quality)
            modal_fraction = float(row.get("official_modal_cell_fraction", 0.0))
            stability_weighted_modal_cells[modal_cell] = max(
                stability_weighted_modal_cells.get(modal_cell, -1e9),
                robust_quality * modal_fraction,
            )
    qualities = [float(row["official_quality"]) for row in candidate_rows]
    robust_qualities = [float(row.get("official_quality_robust", row["official_quality"])) for row in candidate_rows]
    explored = [float(row["episode_metrics"].get("explored_rate_mean", 0.0)) for row in candidate_rows]
    success = [float(row["episode_metrics"].get("success_rate_mean", 0.0)) for row in candidate_rows]
    overlap = [float(row["episode_metrics"].get("overlap_ratio_mean", 0.0)) for row in candidate_rows]
    travel = [float(row["episode_metrics"].get("travel_dist_mean", 0.0)) for row in candidate_rows]
    collision_proxy = [
        float(row["episode_metrics"].get("collision_proxy_count_mean", 0.0) or 0.0)
        for row in candidate_rows
    ]
    communication_connected = [
        float(row["episode_metrics"].get("communication_connected_fraction_mean", 0.0) or 0.0)
        for row in candidate_rows
    ]
    communication_components = [
        float(row["episode_metrics"].get("communication_components_mean", 0.0) or 0.0)
        for row in candidate_rows
    ]
    min_pairwise_distance = [
        float(row["episode_metrics"].get("min_pairwise_distance_mean", 0.0) or 0.0)
        for row in candidate_rows
    ]
    cell_stability = [float(row.get("official_cell_stability", 0.0)) for row in candidate_rows]
    modal_cell_fraction = [float(row.get("official_modal_cell_fraction", 0.0)) for row in candidate_rows]
    descriptor_uncertainty = [float(row.get("official_descriptor_std_mean", 0.0)) for row in candidate_rows]
    modal_disagreement = [
        1.0
        if row.get("official_modal_cell_id") and str(row.get("official_modal_cell_id")) != str(row.get("official_cell_id"))
        else 0.0
        for row in candidate_rows
    ]
    mean_cell_unseen = [1.0 if float(row.get("official_cell_stability", 0.0)) <= 0.0 else 0.0 for row in candidate_rows]
    return {
        "candidate_count": len(candidate_rows),
        "official_repertoire_cells": len(cells),
        "official_repertoire_qd": float(sum(max(0.0, value) for value in cells.values())),
        "official_repertoire_robust_qd": float(sum(max(0.0, value) for value in robust_cells.values())),
        "official_repertoire_modal_cells": len(modal_cells),
        "official_repertoire_modal_qd": float(sum(max(0.0, value) for value in modal_cells.values())),
        "official_repertoire_modal_robust_qd": float(
            sum(max(0.0, value) for value in modal_robust_cells.values())
        ),
        "official_repertoire_stability_weighted_modal_qd": float(
            sum(max(0.0, value) for value in stability_weighted_modal_cells.values())
        ),
        "quality_mean": _safe_mean(qualities),
        "quality_std": _safe_std(qualities),
        "robust_quality_mean": _safe_mean(robust_qualities),
        "official_cell_stability_mean": _safe_mean(cell_stability),
        "official_modal_cell_fraction_mean": _safe_mean(modal_cell_fraction),
        "official_descriptor_uncertainty_mean": _safe_mean(descriptor_uncertainty),
        "official_mean_vs_modal_cell_disagreement_rate": _safe_mean(modal_disagreement),
        "official_mean_cell_unseen_rate": _safe_mean(mean_cell_unseen),
        "explored_rate_mean": _safe_mean(explored),
        "success_rate_mean": _safe_mean(success),
        "overlap_ratio_mean": _safe_mean(overlap),
        "travel_dist_mean": _safe_mean(travel),
        "collision_proxy_count_mean": _safe_mean(collision_proxy),
        "communication_connected_fraction_mean": _safe_mean(communication_connected),
        "communication_components_mean": _safe_mean(communication_components),
        "min_pairwise_distance_mean": _safe_mean(min_pairwise_distance),
        "candidate_rows": candidate_rows,
    }


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    config = payload.get("official_test_config", {})
    availability = payload.get("metric_availability", {})

    def fmt(value: Any, digits: int = 4) -> str:
        if value is None:
            return "-"
        try:
            number = float(value)
        except (TypeError, ValueError):
            return str(value)
        if not math.isfinite(number):
            return "-"
        return f"{number:.{digits}f}"

    lines = [
        "# MARVEL Official Alignment Gate",
        "",
        f"MARVEL root: `{payload['marvel_root']}`",
        f"Summary input: `{payload['summary_path']}`",
        f"Episode start: `{payload.get('episode_start')}`",
        f"Episodes per policy/candidate: `{payload['episodes']}`",
        f"Skip candidates: `{payload.get('skip_candidates')}`",
        f"Candidate id filter: `{payload.get('candidate_id_filter_path')}`",
        f"Selection mode: `{payload.get('selection_mode')}`",
        f"Candidate pool multiplier: `{payload.get('candidate_pool_multiplier')}`",
        "",
        "## Official Test Configuration",
        "",
        f"- requested n_agent: `{config.get('requested_n_agent')}`",
        f"- requested fov: `{config.get('requested_fov')}`",
        f"- requested sensor_range: `{config.get('requested_sensor_range')}`",
        f"- requested utility_range: `{config.get('requested_utility_range')}`",
        f"- communication radius proxy: `{config.get('communication_radius')}`",
        f"- official `test_driver.py` default n_agent: `{config.get('official_test_driver_n_agent')}`",
        f"- training `parameter.py` N_AGENTS: `{config.get('training_parameter_n_agents')}`",
        f"- config note: {config.get('note')}",
        "",
        "## Metric Availability",
        "",
        "| Metric | Status | Source / note |",
        "|---|---|---|",
    ]
    for metric, info in availability.items():
        lines.append(f"| `{metric}` | {info.get('status')} | {info.get('source')} |")
    lines.extend(
        [
        "",
        "## Official Metrics",
        "",
        "| Group | Candidates | Explored | Success | Travel | Overlap | Quality | Repertoire cells | Repertoire QD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    official = payload["official_checkpoint_summary"]
    lines.append(
        "| official_checkpoint | 1 | {explored:.4f} | {success:.4f} | {travel:.4f} | {overlap:.4f} | {quality:.4f} | 1 | {quality:.4f} |".format(
            explored=float(official.get("explored_rate_mean", 0.0)),
            success=float(official.get("success_rate_mean", 0.0)),
            travel=float(official.get("travel_dist_mean", 0.0)),
            overlap=float(official.get("overlap_ratio_mean", 0.0)),
            quality=float(official.get("quality_mean", 0.0)),
        )
    )
    for algorithm, row in sorted(
        payload["algorithm_summaries"].items(),
        key=lambda item: float(item[1]["official_repertoire_qd"]),
        reverse=True,
    ):
        lines.append(
            "| {algorithm} | {count} | {explored:.4f} | {success:.4f} | {travel:.4f} | {overlap:.4f} | {quality:.4f} | {cells} | {qd:.4f} |".format(
                algorithm=algorithm,
                count=int(row["candidate_count"]),
                explored=float(row["explored_rate_mean"]),
                success=float(row["success_rate_mean"]),
                travel=float(row["travel_dist_mean"]),
                overlap=float(row["overlap_ratio_mean"]),
                quality=float(row["quality_mean"]),
                cells=int(row["official_repertoire_cells"]),
                qd=float(row["official_repertoire_qd"]),
            )
        )
    if not payload["algorithm_summaries"]:
        lines.append("| candidate_evaluation_skipped | 0 | - | - | - | - | - | 0 | - |")
    lines.extend(
        [
            "",
            "## Safety / Communication Proxies",
            "",
            "| Group | Proxy scope | Conflict proxy | Comm connected | Comm components | Min pair distance |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    official_scope = "mixed"
    if payload.get("official_checkpoint_episode_rows"):
        official_scope = str(payload["official_checkpoint_episode_rows"][0].get("proxy_scope", "unknown"))
    lines.append(
        "| official_checkpoint | {scope} | {conflict} | {connected} | {components} | {min_dist} |".format(
            scope=official_scope,
            conflict=fmt(
                official.get("collision_proxy_count_mean")
                if official.get("collision_proxy_count_mean") is not None
                else official.get("waypoint_conflict_pairs_mean")
            ),
            connected=fmt(official.get("communication_connected_fraction_mean")),
            components=fmt(official.get("communication_components_mean")),
            min_dist=fmt(official.get("min_pairwise_distance_mean")),
        )
    )
    for algorithm, row in sorted(payload["algorithm_summaries"].items()):
        candidate_rows = row.get("candidate_rows", [])
        scope = "mixed"
        if candidate_rows:
            episode_rows = candidate_rows[0].get("episode_rows", [])
            if episode_rows:
                scope = str(episode_rows[0].get("proxy_scope", "unknown"))
        lines.append(
            "| {algorithm} | {scope} | {conflict} | {connected} | {components} | {min_dist} |".format(
                algorithm=algorithm,
                scope=scope,
                conflict=fmt(
                    row.get("collision_proxy_count_mean")
                    if row.get("collision_proxy_count_mean") is not None
                    else row.get("waypoint_conflict_pairs_mean")
                ),
                connected=fmt(row.get("communication_connected_fraction_mean")),
                components=fmt(row.get("communication_components_mean")),
                min_dist=fmt(row.get("min_pairwise_distance_mean")),
            )
        )
    lines.extend(
        [
            "",
            "## Robust Official Archive Diagnostics",
            "",
            "| Group | Robust QD | Modal robust QD | Stability-weighted modal QD | Robust quality | Mean-cell stability | Modal-cell fraction | Mean/modal disagree | Descriptor uncertainty |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for algorithm, row in sorted(
        payload["algorithm_summaries"].items(),
        key=lambda item: float(item[1].get("official_repertoire_robust_qd", item[1].get("official_repertoire_qd", 0.0))),
        reverse=True,
    ):
        lines.append(
            "| {algorithm} | {robust_qd:.4f} | {modal_robust_qd:.4f} | {weighted_modal_qd:.4f} | {robust_quality:.4f} | {stability:.4f} | {modal:.4f} | {disagree:.4f} | {uncertainty:.4f} |".format(
                algorithm=algorithm,
                robust_qd=float(row.get("official_repertoire_robust_qd", row.get("official_repertoire_qd", 0.0))),
                modal_robust_qd=float(
                    row.get("official_repertoire_modal_robust_qd", row.get("official_repertoire_robust_qd", 0.0))
                ),
                weighted_modal_qd=float(
                    row.get(
                        "official_repertoire_stability_weighted_modal_qd",
                        row.get("official_repertoire_modal_robust_qd", row.get("official_repertoire_robust_qd", 0.0)),
                    )
                ),
                robust_quality=float(row.get("robust_quality_mean", row.get("quality_mean", 0.0))),
                stability=float(row.get("official_cell_stability_mean", 0.0)),
                modal=float(row.get("official_modal_cell_fraction_mean", 0.0)),
                disagree=float(row.get("official_mean_vs_modal_cell_disagreement_rate", 0.0)),
                uncertainty=float(row.get("official_descriptor_uncertainty_mean", 0.0)),
            )
        )
    lines.extend(
        [
            "",
            "## Gate",
            "",
            f"- Pass official-explored-rate margin: `{payload['gate']['pass_official_explored_margin']}`",
            f"- Pass weak repertoire gate: `{payload['gate']['pass_weak_repertoire_gate']}`",
            f"- Pass strong/local repertoire gate: `{payload['gate']['pass_strong_repertoire_gate']}`",
            f"- Official-only calibration: `{payload['gate'].get('official_only_calibration')}`",
            f"- Official explored-rate margin: `{payload['gate']['official_explored_margin']}`",
            "",
            "## Interpretation Guard",
            "",
            "- This is an official MARVEL Env/maps/metrics alignment gate.",
            "- The official checkpoint uses the official neural PolicyNet.",
            "- QD elites use a descriptor-conditioned waypoint executor, not a MARVEL checkpoint.",
            "- A pass supports repertoire/coverage claims; it does not claim replacement of the official MARVEL policy.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    marvel_root = Path(args.marvel_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary).resolve()
    summary = {} if args.skip_candidates else _read_json(summary_path)
    candidate_id_filter = _read_candidate_id_filter(args.candidate_id_filter)
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    device = torch.device("cpu")
    episode_indices = list(range(int(args.episode_start), int(args.episode_start) + max(1, int(args.episodes))))
    communication_radius = (
        float(args.communication_radius)
        if args.communication_radius is not None
        else float(args.sensor_range) * 0.9
    )

    official_rows: list[dict[str, Any]] = []
    algorithm_policy_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with official_marvel_context(marvel_root):
        network = _load_official_policy(device)
        for episode in episode_indices:
            official_rows.append(
                _run_official_checkpoint_episode(
                    episode=episode,
                    network=network,
                    n_agent=int(args.n_agent),
                    fov=float(args.fov),
                    sensor_range=float(args.sensor_range),
                    communication_radius=communication_radius,
                    device=device,
                )
            )
        if not args.skip_candidates:
            selected = _select_archive_elites(
                summary,
                list(args.algorithms),
                int(args.max_elites_per_algorithm),
                selection_mode=str(args.selection_mode),
                candidate_pool_multiplier=int(args.candidate_pool_multiplier),
                candidate_id_filter=candidate_id_filter,
            )
            for algorithm, records in selected.items():
                for index, record in enumerate(records):
                    episodes: list[dict[str, Any]] = []
                    for episode in episode_indices:
                        episodes.append(
                            _run_candidate_episode(
                                episode=episode,
                                record=record,
                                n_agent=int(args.n_agent),
                                fov=float(args.fov),
                                sensor_range=float(args.sensor_range),
                                communication_radius=communication_radius,
                                device=device,
                            )
                        )
                    algorithm_policy_rows[algorithm].append(
                        {
                            "policy_id": f"{algorithm}_{index:03d}_{record['candidate_id']}",
                            "algorithm": algorithm,
                            "candidate_id": record["candidate_id"],
                            "archive_cell_id": record.get("archive_cell_id"),
                            "source_quality": record.get("quality"),
                            "source_descriptor": (record.get("descriptor") or {}).get("values")
                            if isinstance(record.get("descriptor"), dict)
                            else None,
                            "source_target_descriptor": record.get("target_descriptor"),
                            "direct_executor_active": _direct_executor_active(record),
                            "selection_mode": str(args.selection_mode),
                            "episodes": episodes,
                        }
                    )

    official_summary = _aggregate_episode_metrics(official_rows)
    algorithm_summaries = {
        algorithm: _candidate_summary(rows)
        for algorithm, rows in sorted(algorithm_policy_rows.items())
    }
    mdqd = algorithm_summaries.get("md_qd_swarm")
    weak = [algorithm_summaries[name] for name in ("random", "sobol") if name in algorithm_summaries]
    strong = [algorithm_summaries[name] for name in ("map_elites",) if name in algorithm_summaries]
    official_explored = float(official_summary.get("explored_rate_mean", 0.0))
    gate = {
        "official_explored_margin": float(args.explored_rate_margin),
        "pass_official_explored_margin": bool(
            mdqd and float(mdqd["explored_rate_mean"]) >= official_explored - float(args.explored_rate_margin)
        ),
        "pass_weak_repertoire_gate": bool(
            mdqd
            and weak
            and float(mdqd["official_repertoire_qd"]) > max(float(row["official_repertoire_qd"]) for row in weak)
            and int(mdqd["official_repertoire_cells"]) >= max(int(row["official_repertoire_cells"]) for row in weak)
        ),
        "pass_strong_repertoire_gate": bool(
            mdqd
            and strong
            and float(mdqd["official_repertoire_qd"]) > max(float(row["official_repertoire_qd"]) for row in strong)
            and int(mdqd["official_repertoire_cells"]) >= max(int(row["official_repertoire_cells"]) for row in strong)
        ),
        "official_only_calibration": bool(args.skip_candidates),
    }
    official_test_config = {
        "requested_n_agent": int(args.n_agent),
        "requested_fov": float(args.fov),
        "requested_sensor_range": float(args.sensor_range),
        "requested_utility_range": float(args.sensor_range) * 0.9,
        "communication_radius": communication_radius,
        "official_test_driver_n_agent": 6,
        "training_parameter_n_agents": 4,
        "note": (
            "Official test_driver.py evaluates all_n_agent=[6], while training parameter.py uses N_AGENTS=4. "
            "This gate follows the official test_driver default unless --n-agent is explicitly changed."
        ),
    }
    metric_availability = {
        "explored_rate": {
            "status": "native",
            "source": "TestWorker perf_metrics['explored_rate']",
        },
        "success_rate": {
            "status": "native",
            "source": "TestWorker perf_metrics['success_rate']",
        },
        "trajectory_length / travel_dist": {
            "status": "native",
            "source": "TestWorker perf_metrics['travel_dist'] and ['dist_to_0_90']",
        },
        "makespan / steps": {
            "status": "derived",
            "source": "len(length_history) - 1",
        },
        "overlap": {
            "status": "native history",
            "source": "TestWorker perf_metrics['overlap_ratio_history']",
        },
        "collision": {
            "status": "proxy",
            "source": "waypoint conflict / conflict-resolution proxy; official checkpoint currently uses final-state proxy, candidate executor uses step-level selected-waypoint proxy.",
        },
        "communication": {
            "status": "proxy",
            "source": "pairwise-distance connectivity graph using --communication-radius; official checkpoint currently uses final-state proxy, candidate executor uses step-level selected-waypoint proxy.",
        },
    }
    payload = {
        "schema": "md_qd_swarm_marvel_official_alignment_gate_v1",
        "marvel_root": str(marvel_root),
        "summary_path": str(summary_path),
        "episode_start": int(args.episode_start),
        "episode_indices": episode_indices,
        "episodes": int(args.episodes),
        "max_elites_per_algorithm": int(args.max_elites_per_algorithm),
        "skip_candidates": bool(args.skip_candidates),
        "candidate_id_filter_path": str(Path(args.candidate_id_filter).resolve()) if args.candidate_id_filter else None,
        "candidate_id_filter_count": len(candidate_id_filter) if candidate_id_filter is not None else None,
        "selection_mode": str(args.selection_mode),
        "candidate_pool_multiplier": int(args.candidate_pool_multiplier),
        "official_checkpoint_episode_rows": official_rows,
        "official_checkpoint_summary": official_summary,
        "algorithm_summaries": algorithm_summaries,
        "official_test_config": official_test_config,
        "metric_availability": metric_availability,
        "gate": gate,
    }
    (output_dir / "marvel_official_alignment_gate.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_official_alignment_gate.md", payload)
    print({"output_dir": str(output_dir), "gate": gate})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
