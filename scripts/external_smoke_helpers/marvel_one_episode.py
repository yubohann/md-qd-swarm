"""Run one MARVEL checkpoint episode without modifying the upstream checkout."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _jsonable(value):
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--agents", type=int, default=2)
    parser.add_argument("--episode", type=int, default=0)
    args = parser.parse_args()
    checkout = args.checkout.resolve()
    sys.path.insert(0, str(checkout))

    import numpy as np
    import torch
    from test_parameter import EMBEDDING_DIM, NODE_INPUT_DIM, NUM_ANGLES_BIN
    from utils.model import PolicyNet
    from utils.test_worker import TestWorker

    np.random.seed(0)
    torch.manual_seed(0)
    network = PolicyNet(NODE_INPUT_DIM, EMBEDDING_DIM, NUM_ANGLES_BIN).to("cpu")
    checkpoint_path = checkout / "load_model" / "MARVEL" / "checkpoint.pth"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    network.load_state_dict(checkpoint["policy_model"])
    network.eval()
    test_maps = os.listdir(checkout / "maps_test")
    if not 0 <= args.episode < len(test_maps):
        raise ValueError("MARVEL smoke episode is outside maps_test")
    smoke_map = test_maps[args.episode]
    worker = TestWorker(
        0,
        network,
        args.episode,
        args.agents,
        120,
        10,
        9,
        device="cpu",
        save_image=False,
        greedy=True,
    )
    with torch.no_grad():
        worker.run_episode()
    payload = {
        "schema_version": "marvel-compatibility-smoke-v1",
        "status": "PASS",
        "episode": args.episode,
        "map_filename": smoke_map,
        "agents": args.agents,
        "fov_degrees": 120,
        "sensor_range": 10,
        "checkpoint": checkpoint_path.relative_to(checkout).as_posix(),
        "torch_version": torch.__version__,
        "python_version": sys.version,
        "metrics": _jsonable(worker.perf_metrics),
        "claim_limit": "One CPU compatibility episode; not the 100-map paper evaluation.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "metrics": payload["metrics"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
