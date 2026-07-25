"""Generate/validate native N0/N1 artifacts without admitting a benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from md_qd_swarm.native_evidence import (
    NativeEvidenceError,
    NativeGeometryScan,
    evaluate_n1_diagnostic_sweep,
    generate_native_targets,
    load_json,
    native_manifest,
    native_receipt,
    parse_native_manifest,
    validate_n1_observations,
)


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="native-n0-n1")
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate", help="generate private N0 targets from a native scan")
    generate.add_argument("--geometry", type=Path, required=True)
    generate.add_argument("--scenario-hash", required=True)
    generate.add_argument(
        "--target-count", type=int, choices=(8, 16, 24, 32, 48, 64), required=True
    )
    generate.add_argument("--seed", type=int, required=True)
    generate.add_argument("--output", type=Path, required=True)
    validate = sub.add_parser(
        "validate", help="validate a native N1 sweep and write a non-admitted receipt"
    )
    validate.add_argument("--geometry", type=Path, required=True)
    validate.add_argument("--manifest", type=Path, required=True)
    validate.add_argument("--observations", type=Path, required=True)
    validate.add_argument("--output", type=Path, required=True)
    evaluate = sub.add_parser(
        "evaluate",
        help="write a diagnostic-only report; this command cannot admit N1",
    )
    evaluate.add_argument("--geometry", type=Path, required=True)
    evaluate.add_argument("--manifest", type=Path, required=True)
    evaluate.add_argument("--observations", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        scan = NativeGeometryScan.from_payload(load_json(args.geometry))
        if args.command == "generate":
            targets = generate_native_targets(
                scan,
                scenario_hash=args.scenario_hash,
                target_count=args.target_count,
                seed=args.seed,
            )
            _write(
                args.output,
                native_manifest(
                    scan,
                    targets,
                    scenario_hash=args.scenario_hash,
                    seed=args.seed,
                    min_target_separation_m=1.75,
                    obstacle_clearance_m=1.0,
                    minimum_occupancy_fraction=0.08,
                ),
            )
            print(
                json.dumps({"status": "generated", "target_count": len(targets), "formal": False})
            )
            return 0
        manifest = load_json(args.manifest)
        targets = parse_native_manifest(scan, manifest)
        observations = load_json(args.observations)
        if args.command == "evaluate":
            report = evaluate_n1_diagnostic_sweep(
                targets,
                observations,
                expected_scan_sha256=scan.scan_sha256,
            )
            _write(args.output, report)
            print(
                json.dumps(
                    {
                        "status": "evaluated",
                        "n0": len(targets),
                        "rendered_n1_at_fine": len(report["rendered_n1_ids_at_fine"]),
                        "formal": False,
                        "formal_blockers": len(report["formal_blockers"]),
                    }
                )
            )
            return 0
        n1 = validate_n1_observations(
            targets,
            observations,
            expected_scan_sha256=scan.scan_sha256,
        )
        _write(args.output, native_receipt(scan, targets, n1))
        print(
            json.dumps(
                {
                    "status": "validated",
                    "n0": len(targets),
                    "n1": len(n1["n1_ids"]),
                    "formal": False,
                }
            )
        )
        return 0
    except (
        NativeEvidenceError,
        OSError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}))
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
