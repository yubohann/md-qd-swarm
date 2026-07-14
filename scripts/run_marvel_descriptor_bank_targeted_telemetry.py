"""Tiny official MARVEL targeted telemetry for descriptor-bank grounding.

This diagnostic is used only after descriptor-bank controllability fails on
existing telemetry.  It runs short official TestWorker episodes with hand-coded
candidate-feature selectors to test whether richer overlap/spread/communication
proxies can produce a 3-axis candidate-controllable descriptor subset.

It does not train a model, does not run b48, and does not unlock a weak gate.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


ENRICHED_FEATURE_ORDER = (
    "candidate_step_length_abs",
    "candidate_heading_change_abs",
    "overlap_current_sensing",
    "known_cell_overlap_proxy",
    "frontier_distance_neg",
    "frontier_count_near",
    "agent_spread_delta",
    "min_neighbor_distance_delta",
    "centroid_distance_delta",
    "comm_density_delta",
    "comm_min_margin",
)


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _add_project_path() -> None:
    root = project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marvel-root", default="external/public_benchmarks/MARVEL")
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260627_descriptor_bank_targeted_telemetry_m3")
    parser.add_argument("--map-indices", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-episode-step", type=int, default=16)
    parser.add_argument("--num-sim-steps", type=int, default=1)
    parser.add_argument("--n-agent", type=int, default=6)
    parser.add_argument("--fov", type=int, default=120)
    parser.add_argument("--sensor-range", type=float, default=10.0)
    parser.add_argument("--utility-range", type=float, default=9.0)
    parser.add_argument("--seed", type=int, default=20260627)
    parser.add_argument("--blend-scale", type=float, default=1.0)
    parser.add_argument(
        "--variant-mode",
        choices=["legacy", "full_basis_signed", "untried_basis_signed", "option_segment_schedules"],
        default="legacy",
        help="legacy reproduces the original small hand-picked variants; full_basis_signed tests both signs of every enriched candidate feature; untried_basis_signed fills the signs/features not covered by legacy; option_segment_schedules tests fixed short-horizon feature schedules.",
    )
    parser.add_argument(
        "--option-segment-steps",
        type=int,
        default=4,
        help="Environment-step length for each fixed objective in option_segment_schedules mode.",
    )
    parser.add_argument(
        "--temporal-trace-steps",
        type=int,
        default=0,
        help="If >0, passively record first-H environment-step candidate-state summaries. This does not change actions.",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--save-gifs", action="store_true")
    parser.add_argument("--strict", action="store_true")
    return parser


def _resolve(path: str | Path) -> Path:
    out = Path(path)
    return out if out.is_absolute() else project_root() / out


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "detach"):
        return _jsonable(value.detach().cpu())
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        return float(value)
    except Exception:
        return str(value)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except Exception:
        return default
    return number if math.isfinite(number) else default


def _safe_mean(values: Sequence[Any]) -> float:
    rows = [_safe_float(value, float("nan")) for value in values]
    rows = [value for value in rows if math.isfinite(value)]
    return float(sum(rows) / len(rows)) if rows else 0.0


def _pairwise_mean_and_min(locations: Any) -> tuple[float, float]:
    import numpy as np

    arr = np.asarray(locations, dtype=float).reshape(-1, 2)
    distances = []
    for i in range(len(arr)):
        for j in range(i + 1, len(arr)):
            distances.append(float(np.linalg.norm(arr[i] - arr[j])))
    if not distances:
        return 0.0, 0.0
    return float(sum(distances) / len(distances)), float(min(distances))


def _comm_density_and_margin(locations: Any, radius: float) -> tuple[float, float]:
    import numpy as np

    arr = np.asarray(locations, dtype=float).reshape(-1, 2)
    n = int(len(arr))
    if n <= 1:
        return 1.0, 1.0
    edges = 0
    margins = []
    for i in range(n):
        for j in range(i + 1, n):
            distance = float(np.linalg.norm(arr[i] - arr[j]))
            edges += int(distance <= float(radius))
            margins.append((float(radius) - distance) / max(1.0e-9, float(radius)))
    max_edges = max(1.0, n * (n - 1) / 2.0)
    return float(edges / max_edges), float(min(margins) if margins else 0.0)


def _clip_index(value: int, size: int) -> int:
    return max(0, min(int(size) - 1, int(value)))


class OfficialPolicyWrapper:
    def __init__(self, *, base_policy: Any, torch: Any) -> None:
        self.base_policy = base_policy
        self.torch = torch
        self.call_count = 0
        self.action_count = 0
        self.action_change_count = 0
        self.mask_violation_count = 0
        self.extra_stats: dict[str, list[float]] = {}

    def eval(self) -> "OfficialPolicyWrapper":
        self.base_policy.eval()
        return self

    def __call__(self, *observation: Any) -> Any:
        with self.torch.no_grad():
            logp = self.base_policy(*observation)
            valid = logp > -1.0e7
            selected = logp.argmax(dim=-1, keepdim=True)
            self.mask_violation_count += int((~valid).gather(1, selected).sum().detach().cpu().item())
            self.action_count += int(logp.shape[0])
            self.call_count += int(logp.shape[0])
            return logp


class EnrichedCandidateSelector(OfficialPolicyWrapper):
    def __init__(
        self,
        *,
        base_policy: Any,
        torch: Any,
        np: Any,
        feature_name: str,
        sign: int,
        blend_scale: float,
        n_agent: int,
        sensor_range: float,
        fov: int,
        temporal_trace_steps: int = 0,
    ) -> None:
        super().__init__(base_policy=base_policy, torch=torch)
        self.np = np
        self.feature_name = str(feature_name)
        self.sign = int(sign)
        self.blend_scale = float(blend_scale)
        self.n_agent = int(n_agent)
        self.sensor_range = float(sensor_range)
        self.fov = int(fov)
        self.temporal_trace_steps = max(0, int(temporal_trace_steps))
        self.worker_ref: Any | None = None
        self.extra_stats = {"axis_score_delta_selected_vs_official": []}

    def attach_worker(self, worker: Any) -> None:
        self.worker_ref = worker

    def _current_feature_and_sign(self) -> tuple[str, int]:
        return self.feature_name, self.sign

    def _candidate_locations_and_headings(self, observation: Sequence[Any], action_count: int) -> list[tuple[Any, float]]:
        import test_parameter as tp

        node_inputs = observation[0]
        current_edge = observation[4]
        neighbor_best_headings = observation[8]
        node_rows = node_inputs[0].detach().cpu().tolist()
        edge_rows = current_edge[0].detach().cpu().reshape(-1).tolist()
        heading_rows = neighbor_best_headings[0].detach().cpu().tolist()
        num_heading_candidates = len(heading_rows[0]) if heading_rows else 1
        agent_id = int(self.call_count % max(1, self.n_agent))
        if self.worker_ref is not None:
            current_location = self.np.asarray(self.worker_ref.env.robot_locations[agent_id], dtype=float).reshape(2)
            current_heading = float(getattr(self.worker_ref.robot_list[agent_id], "heading", 0.0))
        else:
            current_location = self.np.zeros(2, dtype=float)
            current_heading = 0.0
        rows = []
        for action_index in range(int(action_count)):
            waypoint_slot = int(action_index // max(1, num_heading_candidates))
            heading_rank = int(action_index % max(1, num_heading_candidates))
            node_index = int(edge_rows[_clip_index(waypoint_slot, len(edge_rows))]) if edge_rows else 0
            rel_xy = [0.0, 0.0]
            if 0 <= node_index < len(node_rows):
                rel_xy = [float(node_rows[node_index][0]), float(node_rows[node_index][1])]
            # MARVEL stores relative coords as (coords-current)/UPDATING_MAP_SIZE/2.
            delta_xy = self.np.asarray(rel_xy, dtype=float) * float(tp.UPDATING_MAP_SIZE) * 2.0
            candidate_location = current_location + delta_xy
            heading = current_heading
            if waypoint_slot < len(heading_rows) and heading_rank < len(heading_rows[waypoint_slot]):
                raw = heading_rows[waypoint_slot][heading_rank]
                bins = [idx for idx, value in enumerate(raw) if float(value) > 0.5]
                if bins:
                    heading = float(bins[len(bins) // 2]) * 360.0 / max(1, len(raw))
            rows.append((candidate_location, heading))
        return rows

    def _sensing_overlap_features(self, candidate_location: Any, heading: float) -> tuple[float, float, float, float]:
        if self.worker_ref is None:
            return 0.0, 0.0, 0.0, 0.0
        try:
            cand_mask = self.worker_ref.create_sensing_mask(candidate_location, heading).astype(bool)
            other_masks = []
            for idx, robot in enumerate(self.worker_ref.robot_list):
                if idx == int(self.call_count % max(1, self.n_agent)):
                    continue
                other_masks.append(self.worker_ref.create_sensing_mask(robot.location, robot.heading).astype(bool))
            union_other = self.np.any(self.np.stack(other_masks, axis=0), axis=0) if other_masks else self.np.zeros_like(cand_mask)
            cand_area = max(1.0, float(cand_mask.sum()))
            current_overlap = float((cand_mask & union_other).sum() / cand_area)
            known = self.worker_ref.env.robot_belief == 255
            known_overlap = float((cand_mask & known).sum() / cand_area)
            frontiers = list(self.worker_ref.env.global_frontiers)
            if frontiers:
                frontier_arr = self.np.asarray(frontiers, dtype=float).reshape(-1, 2)
                distances = self.np.linalg.norm(frontier_arr - self.np.asarray(candidate_location, dtype=float).reshape(1, 2), axis=1)
                frontier_distance_neg = -float(distances.min() / max(1.0, self.sensor_range * 3.0))
                frontier_count_near = float((distances <= self.sensor_range).sum() / max(1, len(distances)))
            else:
                frontier_distance_neg = 0.0
                frontier_count_near = 0.0
            return current_overlap, known_overlap, frontier_distance_neg, frontier_count_near
        except Exception:
            return 0.0, 0.0, 0.0, 0.0

    def _feature_matrix(self, observation: Sequence[Any], action_count: int) -> Any:
        locations_headings = self._candidate_locations_and_headings(observation, action_count)
        agent_id = int(self.call_count % max(1, self.n_agent))
        if self.worker_ref is not None:
            base_locations = self.np.asarray(self.worker_ref.env.robot_locations, dtype=float).reshape(-1, 2)
            current_location = base_locations[agent_id].copy()
            centroid = base_locations.mean(axis=0)
        else:
            base_locations = self.np.zeros((self.n_agent, 2), dtype=float)
            current_location = base_locations[agent_id].copy()
            centroid = base_locations.mean(axis=0)
        base_mean_dist, base_min_dist = _pairwise_mean_and_min(base_locations)
        base_comm_density, _base_comm_margin = _comm_density_and_margin(base_locations, self.sensor_range * 0.9)
        rows = []
        for candidate_location, heading in locations_headings:
            candidate_arr = self.np.asarray(candidate_location, dtype=float).reshape(2)
            updated = base_locations.copy()
            updated[agent_id] = candidate_arr
            mean_dist, min_dist = _pairwise_mean_and_min(updated)
            comm_density, comm_margin = _comm_density_and_margin(updated, self.sensor_range * 0.9)
            overlap, known_overlap, frontier_dist_neg, frontier_near = self._sensing_overlap_features(candidate_arr, float(heading))
            step_length = float(self.np.linalg.norm(candidate_arr - current_location) / max(1.0, self.sensor_range * 3.0))
            centroid_current = float(self.np.linalg.norm(current_location - centroid) / max(1.0, self.sensor_range * 3.0))
            centroid_next = float(self.np.linalg.norm(candidate_arr - centroid) / max(1.0, self.sensor_range * 3.0))
            rows.append(
                {
                    "candidate_step_length_abs": step_length,
                    "candidate_heading_change_abs": 0.0,
                    "overlap_current_sensing": overlap,
                    "known_cell_overlap_proxy": known_overlap,
                    "frontier_distance_neg": frontier_dist_neg,
                    "frontier_count_near": frontier_near,
                    "agent_spread_delta": float((mean_dist - base_mean_dist) / max(1.0, self.sensor_range * 3.0)),
                    "min_neighbor_distance_delta": float((min_dist - base_min_dist) / max(1.0, self.sensor_range * 3.0)),
                    "centroid_distance_delta": float(centroid_next - centroid_current),
                    "comm_density_delta": float(comm_density - base_comm_density),
                    "comm_min_margin": float(comm_margin),
                }
            )
        matrix = [[row[name] for name in ENRICHED_FEATURE_ORDER] for row in rows]
        return self.torch.tensor(matrix, dtype=self.torch.float32, device=observation[0].device)

    def __call__(self, *observation: Any) -> Any:
        with self.torch.no_grad():
            base_logp = self.base_policy(*observation)
            valid = base_logp > -1.0e7
            action_count = int(base_logp.shape[1])
            features = self._feature_matrix(observation, action_count)
            env_step = int(self.call_count // max(1, self.n_agent))
            if env_step == 0:
                valid_flat = valid.reshape(-1)
                valid_features = features[valid_flat]
                if valid_features.numel():
                    for index, name in enumerate(ENRICHED_FEATURE_ORDER):
                        column = valid_features[:, index].detach().cpu().float()
                        self.extra_stats.setdefault(f"presegment_feature_mean_{name}", []).append(float(column.mean().item()))
                        self.extra_stats.setdefault(f"presegment_feature_std_{name}", []).append(float(column.std(unbiased=False).item()))
                        self.extra_stats.setdefault(f"presegment_feature_min_{name}", []).append(float(column.min().item()))
                        self.extra_stats.setdefault(f"presegment_feature_max_{name}", []).append(float(column.max().item()))
                finite_logp = base_logp.masked_select(valid)
                if finite_logp.numel():
                    probs = self.torch.nn.functional.softmax(finite_logp, dim=0)
                    entropy = -(probs * probs.clamp_min(1.0e-12).log()).sum()
                    self.extra_stats.setdefault("presegment_valid_action_count", []).append(float(valid_flat.sum().item()))
                    self.extra_stats.setdefault("presegment_base_logp_entropy", []).append(float(entropy.detach().cpu().item()))
            if self.temporal_trace_steps > 0 and env_step < self.temporal_trace_steps:
                valid_flat = valid.reshape(-1)
                valid_features = features[valid_flat]
                if valid_features.numel():
                    for index, name in enumerate(ENRICHED_FEATURE_ORDER):
                        column = valid_features[:, index].detach().cpu().float()
                        prefix = f"temporal_step_{env_step}_feature_{name}"
                        self.extra_stats.setdefault(f"{prefix}_mean", []).append(float(column.mean().item()))
                        self.extra_stats.setdefault(f"{prefix}_std", []).append(float(column.std(unbiased=False).item()))
                        self.extra_stats.setdefault(f"{prefix}_min", []).append(float(column.min().item()))
                        self.extra_stats.setdefault(f"{prefix}_max", []).append(float(column.max().item()))
                finite_logp = base_logp.masked_select(valid)
                if finite_logp.numel():
                    probs = self.torch.nn.functional.softmax(finite_logp, dim=0)
                    entropy = -(probs * probs.clamp_min(1.0e-12).log()).sum()
                    self.extra_stats.setdefault(f"temporal_step_{env_step}_valid_action_count", []).append(float(valid_flat.sum().item()))
                    self.extra_stats.setdefault(f"temporal_step_{env_step}_base_logp_entropy", []).append(float(entropy.detach().cpu().item()))
            feature_name, sign = self._current_feature_and_sign()
            feature_index = ENRICHED_FEATURE_ORDER.index(feature_name)
            score = float(sign) * features[:, feature_index].reshape(1, -1)
            score = score.masked_fill(~valid, -1.0e8)
            finite = score.masked_select(valid)
            centered = score
            if finite.numel():
                centered = (score - finite.mean()) / finite.std().clamp_min(1.0e-6)
            logits = base_logp + float(self.blend_scale) * centered.masked_fill(~valid, 0.0)
            logits = logits.masked_fill(~valid, -1.0e8)
            logp = self.torch.nn.functional.log_softmax(logits, dim=-1)
            selected = logp.argmax(dim=-1, keepdim=True)
            official = base_logp.argmax(dim=-1, keepdim=True)
            self.mask_violation_count += int((~valid).gather(1, selected).sum().detach().cpu().item())
            self.action_change_count += int((selected.reshape(-1) != official.reshape(-1)).sum().detach().cpu().item())
            selected_idx = int(selected.detach().cpu().item())
            official_idx = int(official.detach().cpu().item())
            selected_row = features[selected_idx].detach().cpu().float()
            official_row = features[official_idx].detach().cpu().float()
            delta = selected_row - official_row
            for index, name in enumerate(ENRICHED_FEATURE_ORDER):
                self.extra_stats.setdefault(f"selected_feature_{name}", []).append(float(selected_row[index].item()))
                self.extra_stats.setdefault(f"official_feature_{name}", []).append(float(official_row[index].item()))
                self.extra_stats.setdefault(f"selected_minus_official_{name}", []).append(float(delta[index].item()))
            selected_score = float(score.gather(1, selected).detach().cpu().item())
            official_score = float(score.gather(1, official).detach().cpu().item())
            self.extra_stats["axis_score_delta_selected_vs_official"].append(selected_score - official_score)
            self.extra_stats.setdefault(f"active_objective_{feature_name}_sign_{int(sign)}", []).append(1.0)
            self.action_count += int(base_logp.shape[0])
            self.call_count += int(base_logp.shape[0])
            return logp


class ScheduledCandidateSelector(EnrichedCandidateSelector):
    def __init__(
        self,
        *,
        schedule: Sequence[tuple[str, int]],
        option_segment_steps: int,
        **kwargs: Any,
    ) -> None:
        first_feature, first_sign = schedule[0]
        super().__init__(feature_name=first_feature, sign=first_sign, **kwargs)
        self.schedule = [(str(feature), int(sign)) for feature, sign in schedule]
        self.option_segment_steps = max(1, int(option_segment_steps))

    def _current_feature_and_sign(self) -> tuple[str, int]:
        env_step = int(self.call_count // max(1, self.n_agent))
        segment = int(env_step // self.option_segment_steps)
        index = min(segment, len(self.schedule) - 1)
        return self.schedule[index]


def _wrapper_stats(wrapper: Any) -> dict[str, Any]:
    out = {
        "policy_call_count": int(wrapper.call_count),
        "action_count": int(wrapper.action_count),
        "action_change_rate_vs_official": float(wrapper.action_change_count / max(1, wrapper.action_count)),
        "mask_violation_count": int(wrapper.mask_violation_count),
        "mask_violation_rate": float(wrapper.mask_violation_count / max(1, wrapper.action_count)),
    }
    for key, values in wrapper.extra_stats.items():
        out[key] = _safe_mean(values)
    return out


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL Descriptor Bank Targeted Telemetry",
        "",
        f"Telemetry OK: `{report.get('ok')}`",
        f"official_rollouts_started: `{report.get('official_rollouts_started')}`",
        f"training_started: `{report.get('training_started')}`",
        f"episodes: `{len(report.get('episodes', []))}`",
        "",
        "| Variant | Feature | Sign | Action change | Mask violation | Explored | Overlap |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for key, row in sorted((report.get("variant_summary") or {}).items()):
        lines.append(
            "| "
            f"`{key}` | "
            f"`{row.get('feature_name')}` | "
            f"{int(row.get('sign', 0))} | "
            f"{float(row.get('mean_action_change_rate_vs_official', 0.0)):.4f} | "
            f"{float(row.get('mean_mask_violation_rate', 0.0)):.4f} | "
            f"{float(row.get('mean_explored_rate', 0.0)):.4f} | "
            f"{float(row.get('mean_overlap_ratio', 0.0)):.4f} |"
        )
    lines.extend(
        [
            "",
            "Decision:",
            "",
            str(report.get("decision")),
            "",
            "Boundary: targeted telemetry only. No model training, no b48, no weak gate, no paper evidence.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_variants(mode: str) -> list[dict[str, Any]]:
    if mode == "full_basis_signed":
        variants = [{"variant": "official", "feature_name": "official", "sign": 0}]
        for feature_name in ENRICHED_FEATURE_ORDER:
            variants.append(
                {
                    "variant": f"{feature_name}_neg",
                    "feature_name": str(feature_name),
                    "sign": -1,
                }
            )
            variants.append(
                {
                    "variant": f"{feature_name}_pos",
                    "feature_name": str(feature_name),
                    "sign": 1,
                }
            )
        return variants
    if mode == "untried_basis_signed":
        return [
            {"variant": "official", "feature_name": "official", "sign": 0},
            {"variant": "step_length_neg", "feature_name": "candidate_step_length_abs", "sign": -1},
            {"variant": "step_length_pos", "feature_name": "candidate_step_length_abs", "sign": 1},
            {"variant": "heading_change_neg", "feature_name": "candidate_heading_change_abs", "sign": -1},
            {"variant": "heading_change_pos", "feature_name": "candidate_heading_change_abs", "sign": 1},
            {"variant": "known_overlap_low", "feature_name": "known_cell_overlap_proxy", "sign": -1},
            {"variant": "known_overlap_high", "feature_name": "known_cell_overlap_proxy", "sign": 1},
            {"variant": "frontier_distance_low", "feature_name": "frontier_distance_neg", "sign": -1},
            {"variant": "frontier_distance_high", "feature_name": "frontier_distance_neg", "sign": 1},
            {"variant": "min_neighbor_neg", "feature_name": "min_neighbor_distance_delta", "sign": -1},
            {"variant": "min_neighbor_pos", "feature_name": "min_neighbor_distance_delta", "sign": 1},
            {"variant": "centroid_neg", "feature_name": "centroid_distance_delta", "sign": -1},
            {"variant": "centroid_pos", "feature_name": "centroid_distance_delta", "sign": 1},
            {"variant": "comm_density_neg", "feature_name": "comm_density_delta", "sign": -1},
            {"variant": "comm_margin_neg", "feature_name": "comm_min_margin", "sign": -1},
            {"variant": "frontier_near_neg", "feature_name": "frontier_count_near", "sign": -1},
        ]
    if mode == "option_segment_schedules":
        schedules = [
            (
                "spread_then_frontier",
                [("agent_spread_delta", 1), ("frontier_count_near", 1)],
            ),
            (
                "frontier_then_spread",
                [("frontier_count_near", 1), ("agent_spread_delta", 1)],
            ),
            (
                "comm_then_frontier",
                [("comm_density_delta", 1), ("frontier_count_near", 1)],
            ),
            (
                "regroup_then_frontier",
                [("min_neighbor_distance_delta", -1), ("frontier_count_near", 1)],
            ),
            (
                "disperse_then_step",
                [("min_neighbor_distance_delta", 1), ("candidate_step_length_abs", 1)],
            ),
            (
                "low_overlap_then_frontier",
                [("overlap_current_sensing", -1), ("frontier_count_near", 1)],
            ),
            (
                "low_known_then_frontier",
                [("known_cell_overlap_proxy", -1), ("frontier_count_near", 1)],
            ),
            (
                "centroid_out_then_frontier",
                [("centroid_distance_delta", 1), ("frontier_distance_neg", 1)],
            ),
        ]
        variants: list[dict[str, Any]] = [{"variant": "official", "feature_name": "official", "sign": 0}]
        for name, schedule in schedules:
            variants.append(
                {
                    "variant": name,
                    "feature_name": "option_segment_schedule",
                    "sign": 0,
                    "schedule": schedule,
                }
            )
        return variants
    return [
        {"variant": "official", "feature_name": "official", "sign": 0},
        {"variant": "overlap_low", "feature_name": "overlap_current_sensing", "sign": -1},
        {"variant": "overlap_high", "feature_name": "overlap_current_sensing", "sign": 1},
        {"variant": "spread_pos", "feature_name": "agent_spread_delta", "sign": 1},
        {"variant": "spread_neg", "feature_name": "agent_spread_delta", "sign": -1},
        {"variant": "comm_pos", "feature_name": "comm_density_delta", "sign": 1},
        {"variant": "comm_margin_pos", "feature_name": "comm_min_margin", "sign": 1},
        {"variant": "frontier_near", "feature_name": "frontier_count_near", "sign": 1},
    ]


def main() -> int:
    _add_project_path()
    from scripts.run_marvel_opq_lite_no_degrade_smoke import _aggregate, _compact_metrics, _metric_payload_from_worker, _sha256

    args = build_argparser().parse_args()
    marvel_root = _resolve(args.marvel_root)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    variants = _build_variants(str(args.variant_mode))
    report: dict[str, Any] = {
        "schema": "md_qd_swarm_marvel_descriptor_bank_targeted_telemetry_v1",
        "purpose": "tiny_targeted_candidate_feature_telemetry_after_bank_controllability_failure",
        "training_started": False,
        "official_rollouts_started": True,
        "weak_gate_started": False,
        "strong_gate_started": False,
        "b80_b120_b160_allowed": False,
        "paper_table_eligible": False,
        "config": vars(args),
        "feature_order": list(ENRICHED_FEATURE_ORDER),
        "variants": variants,
        "ok": False,
    }
    old_cwd = Path.cwd()
    try:
        os.environ.setdefault("MPLBACKEND", "Agg")
        os.chdir(marvel_root)
        sys.path.insert(0, str(marvel_root))

        import numpy as np
        import torch
        import test_parameter as tp
        import utils.test_worker as tw
        from utils.model import PolicyNet

        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
        device = torch.device(args.device)
        checkpoint_path = marvel_root / tp.load_path / "checkpoint.pth"
        checkpoint = torch.load(checkpoint_path, map_location=device)
        map_order = list(os.listdir("maps_test"))
        for map_index in args.map_indices:
            if int(map_index) < 0 or int(map_index) >= len(map_order):
                raise ValueError(f"map index {map_index} outside maps_test size {len(map_order)}")

        tw.SAVE_GIFS = bool(args.save_gifs)
        tp.SAVE_GIFS = bool(args.save_gifs)
        tw.MAX_EPISODE_STEP = int(args.max_episode_step)
        tw.NUM_SIM_STEPS = int(args.num_sim_steps)
        tp.MAX_EPISODE_STEP = int(args.max_episode_step)
        tp.NUM_SIM_STEPS = int(args.num_sim_steps)

        def fresh_base_policy() -> Any:
            policy = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
            policy.load_state_dict(checkpoint["policy_model"])
            policy.eval()
            return policy

        rows: list[dict[str, Any]] = []
        start_time = time.time()
        for variant in variants:
            for map_index in args.map_indices:
                for repeat in range(int(args.repeats)):
                    episode_seed = int(args.seed) + 1009 * int(map_index) + 97 * int(repeat)
                    random.seed(episode_seed)
                    np.random.seed(episode_seed)
                    torch.manual_seed(episode_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(episode_seed)
                    if variant["variant"] == "official":
                        policy = OfficialPolicyWrapper(base_policy=fresh_base_policy(), torch=torch).eval()
                    elif "schedule" in variant:
                        policy = ScheduledCandidateSelector(
                            base_policy=fresh_base_policy(),
                            torch=torch,
                            np=np,
                            schedule=variant["schedule"],
                            option_segment_steps=int(args.option_segment_steps),
                            blend_scale=float(args.blend_scale),
                            n_agent=int(args.n_agent),
                            sensor_range=float(args.sensor_range),
                            fov=int(args.fov),
                            temporal_trace_steps=int(args.temporal_trace_steps),
                        ).eval()
                    else:
                        policy = EnrichedCandidateSelector(
                            base_policy=fresh_base_policy(),
                            torch=torch,
                            np=np,
                            feature_name=str(variant["feature_name"]),
                            sign=int(variant["sign"]),
                            blend_scale=float(args.blend_scale),
                            n_agent=int(args.n_agent),
                            sensor_range=float(args.sensor_range),
                            fov=int(args.fov),
                            temporal_trace_steps=int(args.temporal_trace_steps),
                        ).eval()
                    worker = tw.TestWorker(
                        meta_agent_id=0,
                        policy_net=policy,
                        global_step=int(map_index),
                        n_agent=int(args.n_agent),
                        fov=int(args.fov),
                        sensor_range=float(args.sensor_range),
                        utility_range=float(args.utility_range),
                        device=device,
                        save_image=bool(args.save_gifs),
                        greedy=True,
                    )
                    if hasattr(policy, "attach_worker"):
                        policy.attach_worker(worker)
                    initial_explored_rate = float(worker.env.explored_rate)
                    worker.run_episode()
                    raw_metrics = _jsonable(worker.perf_metrics)
                    compact_metrics = _compact_metrics(raw_metrics if isinstance(raw_metrics, Mapping) else {})
                    descriptor_payload = _metric_payload_from_worker(
                        worker,
                        raw_metrics if isinstance(raw_metrics, Mapping) else {},
                        sensor_range=float(args.sensor_range),
                        previous_explored_rate=initial_explored_rate,
                    )
                    rows.append(
                        {
                            "variant": str(variant["variant"]),
                            "feature_name": str(variant["feature_name"]),
                            "sign": int(variant["sign"]),
                            "map_index": int(map_index),
                            "map_file": str(map_order[int(map_index)]),
                            "repeat": int(repeat),
                            "seed": int(episode_seed),
                            "raw_metrics": raw_metrics,
                            "compact_metrics": compact_metrics,
                            "descriptor_metric_payload": descriptor_payload,
                            "wrapper_stats": _wrapper_stats(policy),
                        }
                    )

        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            grouped.setdefault(str(row["variant"]), []).append(row)
        aggregates = {key: _aggregate(value) for key, value in grouped.items()}
        variant_summary = {}
        for variant in variants:
            key = str(variant["variant"])
            aggregate = aggregates.get(key, {})
            variant_summary[key] = {
                "feature_name": str(variant["feature_name"]),
                "sign": int(variant["sign"]),
                "episode_count": len(grouped.get(key, [])),
                "mean_action_change_rate_vs_official": float(aggregate.get("mean_action_change_rate_vs_official", 0.0)),
                "mean_mask_violation_rate": float(aggregate.get("mean_mask_violation_rate", 1.0)),
                "mean_explored_rate": float(aggregate.get("mean_explored_rate", 0.0)),
                "mean_overlap_ratio": float(aggregate.get("mean_overlap_ratio", 0.0)),
                "mean_travel_dist": float(aggregate.get("mean_travel_dist", 0.0)),
            }
        report.update(
            {
                "ok": bool(aggregates.get("official", {}).get("mean_mask_violation_rate", 1.0) == 0.0),
                "elapsed_s": time.time() - start_time,
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_hash": _sha256(checkpoint_path),
                "checkpoint_episode": int(checkpoint.get("episode", -1)),
                "map_order_sample": [str(map_order[int(index)]) for index in args.map_indices],
                "episodes": rows,
                "aggregates": aggregates,
                "variant_summary": variant_summary,
                "decision": "Run the offline descriptor-bank controllability audit including this telemetry. Only if it finds an independent 3-axis controllable subset may G0 be reopened.",
                "claim_boundary": "Targeted official telemetry only; no training, no weak gate, no paper evidence.",
            }
        )
    except Exception as exc:
        report.update({"error": repr(exc), "ok": False})
        if bool(args.strict):
            raise
    finally:
        os.chdir(old_cwd)

    json_report = _jsonable(report)
    (output_dir / "marvel_descriptor_bank_targeted_telemetry.json").write_text(
        json.dumps(json_report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_descriptor_bank_targeted_telemetry.md", json_report)
    print(json.dumps({"output_dir": str(output_dir), "ok": report.get("ok"), "episodes": len(report.get("episodes", []))}, indent=2))
    return 0 if bool(report.get("ok", False)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
