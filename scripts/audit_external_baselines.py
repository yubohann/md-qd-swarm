from __future__ import annotations

import argparse
import json
from pathlib import Path

from aerocity_method.adapters.external import ExternalBaselineRegistry, audit_external_baselines
from aerocity_method.contracts.io import write_json_atomic


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit locked external baseline checkouts")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = args.manifest or root / "manifests" / "external_baseline_deployments.yaml"
    report = audit_external_baselines(root, ExternalBaselineRegistry.load(manifest))
    write_json_atomic(args.output, report)
    print(json.dumps({"status": report["status"], "counts": report["counts"]}))
    return 0 if report["status"] in {"PASS", "PASS_WITH_BLOCKED_ENTRIES"} else 8


if __name__ == "__main__":
    raise SystemExit(main())
