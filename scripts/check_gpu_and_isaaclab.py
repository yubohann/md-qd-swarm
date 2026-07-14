"""Check GPU, Torch CUDA, and IsaacLab/IsaacSim import readiness."""

from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mdqd.io import write_json


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results/system_checks")
    return parser


def _import_status(module: str) -> dict[str, Any]:
    try:
        mod = importlib.import_module(module)
        return {"ok": True, "module": module, "file": getattr(mod, "__file__", None)}
    except Exception as exc:
        return {"ok": False, "module": module, "error": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "schema": "md_qd_swarm_gpu_isaaclab_check_v1",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.executable,
    }
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        report["torch"] = {
            "ok": True,
            "version": torch.__version__,
            "cuda_available": cuda_available,
            "cuda_count": torch.cuda.device_count(),
            "cuda_device_name": torch.cuda.get_device_name(0) if cuda_available else None,
        }
    except Exception as exc:
        report["torch"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    try:
        smi = subprocess.run(["nvidia-smi"], check=False, capture_output=True, text=True, timeout=12)
        report["nvidia_smi"] = {
            "returncode": smi.returncode,
            "stdout_head": smi.stdout.splitlines()[:18],
            "stderr": smi.stderr,
        }
    except Exception as exc:
        report["nvidia_smi"] = {"returncode": None, "error": f"{type(exc).__name__}: {exc}"}

    report["imports"] = {
        name: _import_status(name)
        for name in ["isaacsim", "isaaclab", "isaaclab_tasks", "omni.isaac.lab"]
    }
    report["ready_for_gpu_smoke"] = bool(report.get("torch", {}).get("cuda_available"))
    report["ready_for_isaaclab_import"] = any(item.get("ok") for item in report["imports"].values())
    output = output_dir / "gpu_isaaclab_check.json"
    write_json(output, report)
    print(report)
    return 0 if report["ready_for_gpu_smoke"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
