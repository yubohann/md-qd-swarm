from __future__ import annotations

import argparse
import json
from pathlib import Path

from aerocity_method.contracts.io import read_json_object, write_json_atomic
from aerocity_method.evaluation.performance import run_performance_smoke


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the frozen M0 performance smoke")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = run_performance_smoke(read_json_object(args.config))
    write_json_atomic(args.output, report)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if report["status"] == "PASS" else 6


if __name__ == "__main__":
    raise SystemExit(main())
