"""Run a small official MARVEL TestWorker smoke evaluation.

This script does not modify the upstream MARVEL checkout. It imports the local
official repository, loads the provided checkpoint, runs a few short
TestWorker episodes, and writes paper-audit metrics in our JSON format.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marvel-root", default="external/public_benchmarks/MARVEL")
    parser.add_argument("--output", default="results/public_benchmarks/marvel_official_smoke.json")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-episode-step", type=int, default=12)
    parser.add_argument("--num-sim-steps", type=int, default=2)
    parser.add_argument("--n-agent", type=int, default=2)
    parser.add_argument("--fov", type=int, default=120)
    parser.add_argument("--sensor-range", type=float, default=10.0)
    parser.add_argument("--utility-range", type=float, default=9.0)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--save-gifs", action="store_true")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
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


def _mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    marvel_root = (root / args.marvel_root).resolve()
    output = (root / args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    old_cwd = Path.cwd()
    report: dict[str, Any] = {
        "schema": "md_qd_swarm_marvel_official_smoke_v1",
        "marvel_root": str(marvel_root),
        "episodes_requested": args.episodes,
        "official_backend": "MARVEL TestWorker",
        "ok": False,
    }

    try:
        os.environ.setdefault("MPLBACKEND", "Agg")
        os.chdir(marvel_root)
        sys.path.insert(0, str(marvel_root))

        import torch
        from utils.model import PolicyNet
        import test_parameter as tp
        import utils.test_worker as tw

        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")

        # Shrink runtime for smoke while keeping the official TestWorker path.
        tw.MAX_EPISODE_STEP = int(args.max_episode_step)
        tw.NUM_SIM_STEPS = int(args.num_sim_steps)
        tw.SAVE_GIFS = bool(args.save_gifs)
        tp.MAX_EPISODE_STEP = int(args.max_episode_step)
        tp.NUM_SIM_STEPS = int(args.num_sim_steps)
        tp.SAVE_GIFS = bool(args.save_gifs)

        device = torch.device(args.device)
        policy = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
        checkpoint_path = marvel_root / tp.load_path / "checkpoint.pth"
        checkpoint = torch.load(checkpoint_path, map_location=device)
        policy.load_state_dict(checkpoint["policy_model"])
        policy.eval()

        episode_rows = []
        start = time.time()
        for episode in range(int(args.episodes)):
            worker = tw.TestWorker(
                meta_agent_id=0,
                policy_net=policy,
                global_step=episode,
                n_agent=int(args.n_agent),
                fov=int(args.fov),
                sensor_range=float(args.sensor_range),
                utility_range=float(args.utility_range),
                device=device,
                save_image=bool(args.save_gifs),
                greedy=True,
            )
            worker.run_episode()
            metrics = _jsonable(worker.perf_metrics)
            episode_rows.append({"episode": episode, "metrics": metrics})

        explored = [float(row["metrics"].get("explored_rate", 0.0)) for row in episode_rows]
        success = [1.0 if bool(row["metrics"].get("success_rate", False)) else 0.0 for row in episode_rows]
        travel = [float(row["metrics"].get("travel_dist", 0.0)) for row in episode_rows]
        overlap = []
        for row in episode_rows:
            hist = row["metrics"].get("overlap_ratio_history", [])
            if hist:
                overlap.append(_mean([float(item) for item in hist]))

        report.update(
            {
                "ok": True,
                "elapsed_s": time.time() - start,
                "device": str(device),
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_episode": int(checkpoint.get("episode", -1)),
                "config": {
                    "episodes": int(args.episodes),
                    "max_episode_step": int(args.max_episode_step),
                    "num_sim_steps": int(args.num_sim_steps),
                    "n_agent": int(args.n_agent),
                    "fov": int(args.fov),
                    "sensor_range": float(args.sensor_range),
                    "utility_range": float(args.utility_range),
                },
                "aggregate": {
                    "mean_explored_rate": _mean(explored),
                    "mean_success_rate": _mean(success),
                    "mean_travel_dist": _mean(travel),
                    "mean_overlap_ratio": _mean(overlap),
                },
                "episodes": episode_rows,
            }
        )
    except Exception as exc:
        report.update(
            {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        )
    finally:
        os.chdir(old_cwd)

    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
