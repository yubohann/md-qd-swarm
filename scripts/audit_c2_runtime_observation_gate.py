"""Create the target-free public aggregate for C2 runtime observation evidence."""

# ruff: noqa: E402, I001

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.adapters.c2_runtime_observation_gate import (
    audit_c2_runtime_observation_gate,
)
from aerocity_method.contracts.io import write_json_atomic


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "external" / "c2_runtime_observation_gate.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_c2_runtime_observation_gate(args.root, args.config)
    write_json_atomic(args.output, report)
    print(json.dumps({"status": report["status"], "case_count": report["case_count"]}))
    return 0 if report["status"] == "PASS" else 8


if __name__ == "__main__":
    raise SystemExit(main())
