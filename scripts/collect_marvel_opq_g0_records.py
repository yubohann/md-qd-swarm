"""Collect minimal official MARVEL records for OPQ G0 descriptor grounding.

This is not O/P/Q training, not a weak/strong gate, and not paper evidence.  It
only runs a small number of official TestWorker episodes to create JSONL records
for `audit_marvel_descriptor_grounding.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _add_project_path() -> None:
    root = project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marvel-root", default="external/public_benchmarks/MARVEL")
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260626_g0_records")
    parser.add_argument("--map-indices", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--policies", nargs="+", choices=["official", "random", "sobol"], default=["official", "random", "sobol"])
    parser.add_argument("--max-episode-step", type=int, default=32)
    parser.add_argument("--num-sim-steps", type=int, default=2)
    parser.add_argument("--n-agent", type=int, default=6)
    parser.add_argument("--fov", type=int, default=120)
    parser.add_argument("--sensor-range", type=float, default=10.0)
    parser.add_argument("--utility-range", type=float, default=9.0)
    parser.add_argument("--seed", type=int, default=20260626)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--save-gifs", action="store_true")
    return parser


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


def _safe_mean(values: list[float]) -> float:
    vals = [float(value) for value in values if math.isfinite(float(value))]
    return float(sum(vals) / len(vals)) if vals else 0.0


def _clip01(value: Any) -> float:
    try:
        number = float(value)
    except Exception:
        number = 0.0
    return max(0.0, min(1.0, number))


def _pairwise_distances(locations: Any) -> list[float]:
    import numpy as np

    arr = np.asarray(locations, dtype=float).reshape(-1, 2)
    distances: list[float] = []
    for i in range(len(arr)):
        for j in range(i + 1, len(arr)):
            distances.append(float(np.linalg.norm(arr[i] - arr[j])))
    return distances


def _communication_proxy(locations: Any, radius: float) -> dict[str, float]:
    import numpy as np

    arr = np.asarray(locations, dtype=float).reshape(-1, 2)
    n = int(len(arr))
    if n <= 1:
        return {
            "communication_connected_rate": 1.0,
            "communication_graph_density": 1.0,
            "communication_margin": 1.0,
            "communication_components": 1.0,
            "agent_pairwise_distance_mean": 0.0,
            "agent_spread_on_graph": 0.0,
        }
    distances = _pairwise_distances(arr)
    parent = list(range(n))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(a: int, b: int) -> None:
        ra = find(a)
        rb = find(b)
        if ra != rb:
            parent[rb] = ra

    edges = 0
    for i in range(n):
        for j in range(i + 1, n):
            if float(np.linalg.norm(arr[i] - arr[j])) <= radius:
                edges += 1
                union(i, j)
    components = len({find(i) for i in range(n)})
    max_edges = max(1.0, n * (n - 1) / 2)
    mean_distance = _safe_mean(distances)
    min_margin = min((float(radius) - distance for distance in distances), default=float(radius))
    return {
        "communication_connected_rate": 1.0 if components == 1 else 0.0,
        "communication_graph_density": float(edges / max_edges),
        "communication_margin": _clip01((min_margin + radius) / max(1.0e-9, 2.0 * radius)),
        "communication_components": float(components),
        "agent_pairwise_distance_mean": _clip01(mean_distance / max(1.0e-9, radius * 3.0)),
        "agent_spread_on_graph": _clip01(mean_distance / max(1.0e-9, radius * 3.0)),
    }


def _frontier_entropy(cluster_ids: list[Any]) -> float:
    counts = Counter(str(item) for item in cluster_ids if item is not None)
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * math.log(max(1.0e-12, p))
    return _clip01(entropy / math.log(max(2, len(counts))))


def _episode_payload(metrics: dict[str, Any], *, selected_locations: list[Any], selected_heading_changes: list[float], candidate_feature_samples: list[dict[str, Any]], sensor_range: float, previous_explored_rate: float) -> dict[str, Any]:
    overlap_hist = [float(item) for item in metrics.get("overlap_ratio_history", [])]
    explored_hist = [float(item) for item in metrics.get("explored_rate_history", [])]
    final_explored = float(metrics.get("explored_rate", explored_hist[-1] if explored_hist else 0.0))
    travel = float(metrics.get("travel_dist", 0.0))
    overlap_mean = (
        _safe_mean(overlap_hist)
        if overlap_hist
        else float(metrics.get("mean_overlap_ratio", metrics.get("overlap_ratio_mean", metrics.get("final_overlap_ratio", 0.0))))
    )
    communication = _communication_proxy(selected_locations, radius=float(sensor_range) * 0.9)
    cluster_ids = [row.get("frontier_cluster_id") for row in candidate_feature_samples]
    step_lengths = [float(row.get("candidate_step_length", 0.0)) for row in candidate_feature_samples]
    frontier_gains = [max(0.0, explored_hist[i] - explored_hist[i - 1]) for i in range(1, len(explored_hist))]
    fallback_gain = max(0.0, final_explored - previous_explored_rate) / max(1, len(candidate_feature_samples))
    heading_change_rate = _safe_mean([abs(float(value)) for value in selected_heading_changes]) / 36.0
    payload = {
        "travel_dist": travel,
        "travel_dist_normalized": _clip01(travel / 520.0),
        "explored_rate": final_explored,
        "success_rate": bool(metrics.get("success_rate", False)),
        "overlap_ratio_mean": overlap_mean,
        "frontier_cluster_entropy": _frontier_entropy(cluster_ids),
        "coverage_cluster_entropy": _frontier_entropy(cluster_ids),
        "frontier_advance_rate": _clip01((_safe_mean(frontier_gains) if frontier_gains else fallback_gain) * 128.0),
        "exploration_gain_per_step": _clip01(_safe_mean(frontier_gains) if frontier_gains else fallback_gain),
        "heading_change_rate": _clip01(heading_change_rate),
        "candidate_step_length_mean": _safe_mean(step_lengths),
        "safety_correction_rate": 0.0,
        "collision_adjacent_rate": 0.0,
        **communication,
    }
    return payload


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


class G0PolicyRecorder:
    def __init__(self, *, torch: Any, base_policy: Any, mode: str, seed: int):
        self.torch = torch
        self.base_policy = base_policy
        self.mode = str(mode)
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(int(seed))
        self.call_count = 0
        self.action_records: list[dict[str, Any]] = []
        self.candidate_feature_samples: list[dict[str, Any]] = []

    def __call__(self, *observation):
        from method.marvel_descriptor_replay import action_semantics_contract
        from method.marvel_descriptor_grounding import candidate_descriptor_features

        with self.torch.no_grad():
            official_logp = self.base_policy(*observation)
            valid = official_logp > -1.0e7
            if self.mode == "official":
                logp = official_logp
            else:
                logits = self.torch.full_like(official_logp, -1.0e8)
                if self.mode == "random":
                    noise = self.torch.rand(official_logp.shape, generator=self.generator, device="cpu").to(official_logp.device)
                else:
                    indices = self.torch.arange(official_logp.shape[1], device=official_logp.device, dtype=official_logp.dtype)
                    phase = float((self.call_count % 17) + 1)
                    noise = self.torch.sin(indices * 12.9898 + phase * 78.233).unsqueeze(0).repeat(official_logp.shape[0], 1)
                logits = logits.masked_fill(valid, 0.0)
                logits = logits + noise.masked_fill(~valid, -1.0e8)
                logp = self.torch.log_softmax(logits, dim=-1)
            selected = logp.argmax(dim=1)
            valid_mask = [bool(value) for value in valid[0].detach().cpu().tolist()]
            semantics = action_semantics_contract(observation, valid_mask)
            actions = semantics.get("actions") if isinstance(semantics, dict) else []
            selected_index = int(selected[0].detach().cpu().item()) if selected.numel() else 0
            selected_semantics = actions[selected_index] if isinstance(actions, list) and selected_index < len(actions) else {}
            selected_features = candidate_descriptor_features(selected_semantics if isinstance(selected_semantics, dict) else {})
            self.candidate_feature_samples.append(selected_features)
            self.action_records.append(
                {
                    "call_index": int(self.call_count),
                    "mode": self.mode,
                    "action_count": int(logp.shape[1]),
                    "valid_action_count": int(valid[0].sum().detach().cpu().item()),
                    "selected_action_index": selected_index,
                    "selected_candidate_descriptor_features": selected_features,
                    "selected_action_semantics": _jsonable(selected_semantics),
                }
            )
            self.call_count += 1
            return logp


def main() -> int:
    _add_project_path()
    from method.marvel_descriptor_grounding import realized_descriptor_from_episode
    from scripts.run_marvel_official_candidates import _compact_episode_metrics

    args = build_argparser().parse_args()
    root = project_root()
    marvel_root = Path(args.marvel_root)
    if not marvel_root.is_absolute():
        marvel_root = root / marvel_root
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    old_cwd = Path.cwd()
    records: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "schema": "md_qd_swarm_marvel_opq_g0_record_collection_v1",
        "purpose": "g0_descriptor_grounding_only",
        "training_started": False,
        "official_rollouts_started": True,
        "marvel_root": str(marvel_root),
        "config": vars(args),
        "ok": False,
    }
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

        tw.SAVE_GIFS = bool(args.save_gifs)
        tp.SAVE_GIFS = bool(args.save_gifs)
        tw.MAX_EPISODE_STEP = int(args.max_episode_step)
        tw.NUM_SIM_STEPS = int(args.num_sim_steps)
        tp.MAX_EPISODE_STEP = int(args.max_episode_step)
        tp.NUM_SIM_STEPS = int(args.num_sim_steps)

        start = time.time()
        for map_index in args.map_indices:
            if int(map_index) < 0 or int(map_index) >= len(map_order):
                raise ValueError(f"map index {map_index} outside maps_test size {len(map_order)}")
            for policy_name in args.policies:
                episode_seed = int(args.seed) + int(map_index) * 1009 + {"official": 0, "random": 101, "sobol": 202}[policy_name]
                random.seed(episode_seed)
                np.random.seed(episode_seed)
                torch.manual_seed(episode_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(episode_seed)
                base_policy = PolicyNet(tp.NODE_INPUT_DIM, tp.EMEDDING_DIM if hasattr(tp, "EMEDDING_DIM") else tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
                base_policy.load_state_dict(checkpoint["policy_model"])
                base_policy.eval()
                recorder = G0PolicyRecorder(torch=torch, base_policy=base_policy, mode=policy_name, seed=episode_seed)
                worker = tw.TestWorker(
                    meta_agent_id=0,
                    policy_net=recorder,
                    global_step=int(map_index),
                    n_agent=int(args.n_agent),
                    fov=int(args.fov),
                    sensor_range=float(args.sensor_range),
                    utility_range=float(args.utility_range),
                    device=device,
                    save_image=bool(args.save_gifs),
                    greedy=True,
                )
                initial_explored = float(worker.env.explored_rate)
                worker.run_episode()
                raw_metrics = _jsonable(worker.perf_metrics)
                compact_metrics = _compact_episode_metrics(raw_metrics)
                metric_payload_for_g0 = dict(raw_metrics)
                metric_payload_for_g0.update(compact_metrics)
                selected_locations = _jsonable(worker.env.robot_locations)
                heading_changes = [
                    float((record.get("selected_action_index", 0) or 0) % max(1, int(tp.NUM_HEADING_CANDIDATES)))
                    for record in recorder.action_records
                ]
                episode_payload = _episode_payload(
                    metric_payload_for_g0,
                    selected_locations=selected_locations,
                    selected_heading_changes=heading_changes,
                    candidate_feature_samples=recorder.candidate_feature_samples,
                    sensor_range=float(args.sensor_range),
                    previous_explored_rate=initial_explored,
                )
                record = {
                    "schema": "md_qd_swarm_marvel_opq_g0_record_v1",
                    "purpose": "g0_descriptor_grounding_only",
                    "route_id": "official" if policy_name == "official" else policy_name,
                    "policy_mode": policy_name,
                    "map_id": str(map_index),
                    "map_id_original": str(map_index),
                    "map_rotation_id": "original",
                    "split_id": "official_test",
                    "map_file": str(map_order[int(map_index)]),
                    "seed": int(episode_seed),
                    "episode": episode_payload,
                    "metrics": episode_payload,
                    "official_metrics_episode": raw_metrics,
                    "compact_official_metrics": compact_metrics,
                    "realized_descriptor_episode": list(realized_descriptor_from_episode({"episode": episode_payload})),
                    "candidate_descriptor_features": recorder.candidate_feature_samples,
                    "action_records_prefix": recorder.action_records[:128],
                    "action_record_count": len(recorder.action_records),
                    "training_started": False,
                    "official_rollouts_started": True,
                    "paper_table_eligible": False,
                    "claim_boundary": "G0 descriptor-grounding collection only; not O/P/Q training, not weak gate, not paper evidence.",
                }
                records.append(record)
        report.update(
            {
                "ok": True,
                "elapsed_s": time.time() - start,
                "record_count": len(records),
                "records_jsonl": str(output_dir / "marvel_opq_g0_records.jsonl"),
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_episode": int(checkpoint.get("episode", -1)),
            }
        )
    except Exception as exc:
        report.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        os.chdir(old_cwd)

    records_path = output_dir / "marvel_opq_g0_records.jsonl"
    _write_jsonl(records_path, records)
    (output_dir / "marvel_opq_g0_collection_report.json").write_text(
        json.dumps(_jsonable(report), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    md_lines = [
        "# MARVEL OPQ G0 Record Collection",
        "",
        f"OK: `{report.get('ok')}`",
        f"records: `{len(records)}`",
        f"official_rollouts_started: `{report.get('official_rollouts_started')}`",
        f"training_started: `{report.get('training_started')}`",
        "",
        "Boundary: G0 descriptor-grounding collection only; not training and not paper evidence.",
    ]
    if report.get("error"):
        md_lines.append(f"error: `{report['error']}`")
    (output_dir / "marvel_opq_g0_collection_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "ok": report.get("ok"), "records": len(records)}, indent=2, ensure_ascii=False))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
