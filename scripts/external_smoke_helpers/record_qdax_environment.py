from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import brax
import jax
import qdax


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    payload = {
        "schema_version": "qdax-environment-smoke-v1",
        "status": "PASS",
        "python_version": sys.version,
        "qdax_version": qdax.__version__,
        "jax_version": jax.__version__,
        "brax_version": getattr(brax, "__version__", "unknown"),
        "devices": [str(device) for device in jax.devices()],
        "lock_exception": (
            "tfp-nightly wheel installed from the exact URL and hash recorded in upstream uv.lock"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
