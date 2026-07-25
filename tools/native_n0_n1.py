"""Generate/validate native N0/N1 artifacts without admitting a benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from md_qd_swarm.native_evidence import (
    NativeEvidenceError,
    NativeGenerationSpec,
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
    generate.add_argument(
        "--target-count", type=int, choices=(8, 16, 24, 32, 48, 64), required=True
    )
    generate.add_argument("--seed", type=int, required=True)
    generate.add_argument(
        "--spatial-pattern", choices=("dispersed", "mixed", "clustered"), required=True
    )
    generate.add_argument(
        "--vertical-profile",
        choices=("low-heavy", "balanced-3d", "high-access", "stratified-4"),
        required=True,
    )
    generate.add_argument("--occlusion", choices=("low", "medium", "high"), required=True)
    generate.add_argument("--cluster-count", type=int, choices=(0, 2, 4, 8), default=0)
    generate.add_argument(
        "--cluster-radius-m", type=float, choices=(0.0, 2.0, 4.0, 6.0), default=0.0
    )
    generate.add_argument(
        "--cluster-fraction", type=float, choices=(0.0, 0.25, 0.5, 0.75, 1.0), default=0.0
    )
    generate.add_argument(
        "--min-target-separation-m", type=float, choices=(1.75, 2.5, 3.5), default=1.75
    )
    generate.add_argument(
        "--obstacle-clearance-m", type=float, choices=(1.0, 1.5, 2.0), default=1.0
    )
    generate.add_argument(
        "--max-structure-clearance-m", type=float, choices=(2.0, 4.0, 6.0), default=4.0
    )
    generate.add_argument(
        "--minimum-occupancy-fraction", type=float, choices=(0.02, 0.05, 0.08), default=0.02
    )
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
            cluster_count = args.cluster_count
            cluster_radius_m = args.cluster_radius_m
            cluster_fraction = args.cluster_fraction
            if args.spatial_pattern == "dispersed":
                cluster_count, cluster_radius_m, cluster_fraction = 0, 0.0, 0.0
            elif cluster_count == 0 and cluster_radius_m == 0.0 and cluster_fraction == 0.0:
                cluster_count, cluster_radius_m = 4, 4.0
                cluster_fraction = 0.5 if args.spatial_pattern == "mixed" else 1.0
            generation = NativeGenerationSpec(
                scene_id=scan.scene_id,
                scene_content_sha256=scan.scene_content_sha256,
                scan_sha256=scan.scan_sha256,
                seed=args.seed,
                target_count=args.target_count,
                spatial_pattern=args.spatial_pattern,
                vertical_profile=args.vertical_profile,
                cluster_count=cluster_count,
                cluster_radius_m=cluster_radius_m,
                cluster_fraction=cluster_fraction,
                min_target_separation_m=args.min_target_separation_m,
                obstacle_clearance_m=args.obstacle_clearance_m,
                max_structure_clearance_m=args.max_structure_clearance_m,
                minimum_occupancy_fraction=args.minimum_occupancy_fraction,
                occlusion=args.occlusion,
            )
            targets = generate_native_targets(
                scan,
                scenario_hash=generation.scenario_hash,
                target_count=generation.target_count,
                seed=generation.seed,
                min_target_separation_m=generation.min_target_separation_m,
                obstacle_clearance_m=generation.obstacle_clearance_m,
                minimum_occupancy_fraction=generation.minimum_occupancy_fraction,
                spatial_pattern=generation.spatial_pattern,
                vertical_profile=generation.vertical_profile,
                cluster_count=generation.cluster_count,
                cluster_radius_m=generation.cluster_radius_m,
                cluster_fraction=generation.cluster_fraction,
                max_structure_clearance_m=generation.max_structure_clearance_m,
                occlusion=generation.occlusion,
            )
            _write(
                args.output,
                native_manifest(
                    scan,
                    targets,
                    scenario_hash=generation.scenario_hash,
                    seed=args.seed,
                    min_target_separation_m=generation.min_target_separation_m,
                    obstacle_clearance_m=generation.obstacle_clearance_m,
                    minimum_occupancy_fraction=generation.minimum_occupancy_fraction,
                    generation=generation,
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
