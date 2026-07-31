"""Create a public aggregate from evaluator-private C2 overlay runtime evidence."""

# ruff: noqa: E402, I001

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.adapters.c2_overlay_runtime_admission import (
    audit_c2_overlay_runtime_admission,
)
from aerocity_method.contracts.io import write_json_atomic


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_c2_overlay_runtime_admission(args.runtime_evidence)
    write_json_atomic(args.output, report)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if report["status"] == "PASS" else 8


if __name__ == "__main__":
    raise SystemExit(main())
