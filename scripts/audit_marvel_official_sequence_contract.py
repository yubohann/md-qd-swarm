"""Audit official MARVEL waypoint-heading action sequence logging.

B-route needs sequence data before any diffusion/trajectory executor is
credible. This script wraps the official PolicyNet, records the action-logit
sequence seen by TestWorker, and writes a small contract report.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

from mdqd.io import write_json
from scripts.run_marvel_official_candidates import _compact_episode_metrics
from scripts.run_marvel_official_smoke import _jsonable


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marvel-root", default="external/public_benchmarks/MARVEL")
    parser.add_argument("--output-dir", default="paper_notes/abc_exec_20260625_B_official_sequence_contract")
    parser.add_argument("--map-indices", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--max-episode-step", type=int, default=32)
    parser.add_argument("--num-sim-steps", type=int, default=2)
    parser.add_argument("--n-agent", type=int, default=4)
    parser.add_argument("--fov", type=int, default=120)
    parser.add_argument("--sensor-range", type=float, default=10.0)
    parser.add_argument("--utility-range", type=float, default=9.0)
    parser.add_argument("--seed", type=int, default=260629)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


class SequenceRecorderPolicy:
    def __init__(self, *, torch: Any, policy: Any, max_actions_to_store: int = 512):
        self.torch = torch
        self.policy = policy
        self.max_actions_to_store = int(max_actions_to_store)
        self.call_count = 0
        self.action_counts: list[int] = []
        self.entropies: list[float] = []
        self.invalid_counts: list[int] = []
        self.selected_actions: list[int] = []

    def __call__(self, *observation):
        with self.torch.no_grad():
            logp = self.policy(*observation)
            prob = logp.exp()
            entropy = -(prob * logp).sum(dim=1)
            selected = torch_argmax(logp=self.torch, tensor=logp)
            invalid = logp < -1.0e7
            self.call_count += int(logp.shape[0])
            self.action_counts.extend([int(logp.shape[1])] * int(logp.shape[0]))
            self.entropies.extend([float(x) for x in entropy.detach().cpu().reshape(-1).tolist()])
            self.invalid_counts.extend([int(x) for x in invalid.sum(dim=1).detach().cpu().reshape(-1).tolist()])
            if len(self.selected_actions) < self.max_actions_to_store:
                self.selected_actions.extend([int(x) for x in selected.detach().cpu().reshape(-1).tolist()])
            return logp


def torch_argmax(*, logp: Any, tensor: Any) -> Any:
    # Kept separate so static analysis does not confuse torch module and tensor.
    del logp
    return tensor.argmax(dim=1)


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# MARVEL Official Sequence Contract Audit",
        "",
        f"OK: `{report.get('ok')}`",
        f"MARVEL root: `{report.get('marvel_root')}`",
        f"Maps: `{report.get('map_indices')}`",
        "",
        "| Map | Calls | Action count min/max | Unique selected actions | Mean entropy | Mean invalid actions | Explored | Success |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report.get("episode_rows", []):
        lines.append(
            "| "
            f"{row['map_index']} | "
            f"{row['sequence']['call_count']} | "
            f"{row['sequence']['action_count_min']}/{row['sequence']['action_count_max']} | "
            f"{row['sequence']['unique_selected_actions']} | "
            f"{row['sequence']['mean_entropy']:.6f} | "
            f"{row['sequence']['mean_invalid_actions']:.2f} | "
            f"{row['metrics']['explored_rate']:.6f} | "
            f"{row['metrics']['success_rate']:.1f} |"
        )
    lines.extend(
        [
            "",
            "Decision:",
            "",
            "- B can use the official waypoint-heading action sequence as training data.",
            "- Sequence records must keep action masks/action counts because the action dimension changes with graph neighborhood size.",
            "- This audit is only a data-contract check, not a diffusion executor result.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    marvel_root = Path(args.marvel_root)
    if not marvel_root.is_absolute():
        marvel_root = root / marvel_root
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "schema": "md_qd_swarm_marvel_official_sequence_contract_v1",
        "ok": False,
        "marvel_root": str(marvel_root),
        "map_indices": [int(x) for x in args.map_indices],
        "config": vars(args),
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

        tw.SAVE_GIFS = False
        tp.SAVE_GIFS = False
        tw.MAX_EPISODE_STEP = int(args.max_episode_step)
        tw.NUM_SIM_STEPS = int(args.num_sim_steps)
        tp.MAX_EPISODE_STEP = int(args.max_episode_step)
        tp.NUM_SIM_STEPS = int(args.num_sim_steps)

        rows = []
        for map_index in args.map_indices:
            episode_seed = int(args.seed) + int(map_index) * 1009
            random.seed(episode_seed)
            np.random.seed(episode_seed)
            torch.manual_seed(episode_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(episode_seed)
            policy = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
            policy.load_state_dict(checkpoint["policy_model"])
            policy.eval()
            recorder = SequenceRecorderPolicy(torch=torch, policy=policy)
            worker = tw.TestWorker(
                meta_agent_id=0,
                policy_net=recorder,
                global_step=int(map_index),
                n_agent=int(args.n_agent),
                fov=int(args.fov),
                sensor_range=float(args.sensor_range),
                utility_range=float(args.utility_range),
                device=device,
                save_image=False,
                greedy=True,
            )
            worker.run_episode()
            metrics = _compact_episode_metrics(_jsonable(worker.perf_metrics))
            action_counts = recorder.action_counts
            sequence = {
                "call_count": int(recorder.call_count),
                "action_count_min": int(min(action_counts)) if action_counts else 0,
                "action_count_max": int(max(action_counts)) if action_counts else 0,
                "unique_selected_actions": int(len(set(recorder.selected_actions))),
                "selected_actions_prefix": recorder.selected_actions[:80],
                "mean_entropy": _mean(recorder.entropies),
                "mean_invalid_actions": _mean([float(x) for x in recorder.invalid_counts]),
            }
            rows.append(
                {
                    "map_index": int(map_index),
                    "map_file": str(map_order[int(map_index)]),
                    "seed": int(episode_seed),
                    "metrics": metrics,
                    "sequence": sequence,
                }
            )
        report.update(
            {
                "ok": True,
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_episode": int(checkpoint.get("episode", -1)),
                "episode_rows": rows,
            }
        )
    except Exception as exc:
        report.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        os.chdir(old_cwd)
    jsonable = _jsonable(report)
    json_path = output_dir / "marvel_official_sequence_contract.json"
    md_path = output_dir / "marvel_official_sequence_contract.md"
    write_json(json_path, jsonable)
    _write_markdown(md_path, jsonable)
    print(json.dumps({"json": str(json_path), "md": str(md_path), "ok": report.get("ok")}, indent=2))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
