"""Audit the HM3D-indoor plus outdoor-validation risk register.

Exit codes:
  0: contract-only audit passed or complete runtime evidence is READY
  2: preventive contracts pass, but real runtime/source evidence is not ready
  8: malformed protocol/evidence
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.contracts.io import write_json_atomic
from aerocity_method.evaluation.domain_risks import (
    audit_contract,
    audit_runtime_risks,
    failure_attribution_status,
    load_risk_protocol,
    load_runtime_evidence,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fail-closed audit for indoor HM3D and outdoor validation risks"
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=ROOT / "configs" / "hm3d" / "indoor_outdoor_risk_protocol.json",
    )
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contract-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        protocol = load_risk_protocol(args.protocol)
        contract = audit_contract(protocol)
        if args.contract_only:
            report = {"contract": contract, "status": "CONTRACT_PASS"}
            exit_code = 0
        else:
            evidence = None if args.evidence is None else load_runtime_evidence(args.evidence)
            evidence_root = ROOT if args.evidence is None else args.evidence.resolve().parent
            runtime = audit_runtime_risks(protocol, evidence, evidence_root=evidence_root)
            runtime["failure_attribution_status"] = failure_attribution_status(runtime)
            report = {
                "contract": contract,
                "runtime": runtime,
                "status": runtime["status"],
            }
            exit_code = 0 if runtime["status"] == "READY" else 2
        write_json_atomic(args.output, report)
        print(json.dumps({"status": report["status"], "output": str(args.output)}))
        return exit_code
    except (OSError, TypeError, ValueError) as exc:
        report = {"status": "RUNTIME_NOT_READY", "error": str(exc)}
        write_json_atomic(args.output, report)
        print(json.dumps(report, ensure_ascii=False), file=sys.stderr)
        return 8


if __name__ == "__main__":
    raise SystemExit(main())
