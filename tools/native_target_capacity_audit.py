"""Audit native target-generation capacity without changing geometry thresholds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from md_qd_swarm.experiment_runtime import write_json_atomic
from md_qd_swarm.native_evidence import (
    NativeEvidenceError,
    NativeGenerationSpec,
    NativeGeometryScan,
    generate_native_targets,
    load_json,
)
from md_qd_swarm.runtime.richness import audit_native_target_richness

_CENTER_32 = (32, "mixed", "balanced-3d", "medium", 8, 6.0, 0.5)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="native-target-capacity-audit")
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026072601)
    parser.add_argument(
        "--scope",
        choices=("matrix", "center32"),
        default="matrix",
        help="audit the 63-condition matrix or the frozen 32-target center task",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="exact scenario seeds for --scope center32",
    )
    return parser


def _conditions() -> tuple[tuple[int, str, str, str, int, float, float], ...]:
    rows: list[tuple[int, str, str, str, int, float, float]] = []
    for count in (8, 16, 24, 32, 48, 64):
        for pattern in ("dispersed", "mixed", "clustered"):
            for occlusion in ("low", "medium", "high"):
                if pattern == "dispersed":
                    rows.append((count, pattern, "balanced-3d", occlusion, 0, 0.0, 0.0))
                else:
                    if pattern == "clustered":
                        cluster_count = 4
                        radius = 6.0 if count == 64 else 4.0
                        fraction = 1.0
                    elif count == 32:
                        # This is the frozen centre override.  Four 4 m
                        # clusters are under-capacity in the native scan;
                        # eight 6 m clusters preserve a half-clustered task
                        # while remaining legal for all train/validation seeds.
                        cluster_count, radius, fraction = 8, 6.0, 0.5
                    else:
                        cluster_count, radius, fraction = 4, 4.0, 0.5
                    rows.append(
                        (count, pattern, "balanced-3d", occlusion, cluster_count, radius, fraction)
                    )
    for profile in ("low-heavy", "balanced-3d", "high-access"):
        for occlusion in ("low", "medium", "high"):
            rows.append((32, "mixed", profile, occlusion, 4, 4.0, 0.5))
    return tuple(rows)


def _selected_conditions(
    scope: str, base_seed: int, exact_seeds: list[int] | None
) -> tuple[tuple[int, tuple[int, str, str, str, int, float, float]], ...]:
    if scope == "matrix":
        if exact_seeds is not None:
            raise NativeEvidenceError("--seeds is only valid with --scope center32")
        return tuple((base_seed + index, row) for index, row in enumerate(_conditions()))
    if not exact_seeds:
        raise NativeEvidenceError("--scope center32 requires --seeds")
    if any(seed < 0 for seed in exact_seeds):
        raise NativeEvidenceError("capacity-audit seeds must be non-negative")
    if len(set(exact_seeds)) != len(exact_seeds):
        raise NativeEvidenceError("capacity-audit seeds must be unique")
    return tuple((seed, _CENTER_32) for seed in exact_seeds)


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    scan = NativeGeometryScan.from_payload(load_json(args.geometry))
    try:
        conditions = _selected_conditions(args.scope, args.seed, args.seeds)
    except NativeEvidenceError as exc:
        parser.error(str(exc))
    rows: list[dict[str, object]] = []
    for task_seed, condition in conditions:
        count, pattern, profile, occlusion, cluster_count, radius, fraction = condition
        generation = NativeGenerationSpec(
            scene_id=scan.scene_id,
            scene_content_sha256=scan.scene_content_sha256,
            scan_sha256=scan.scan_sha256,
            seed=task_seed,
            target_count=count,
            spatial_pattern=pattern,
            vertical_profile=profile,
            cluster_count=cluster_count,
            cluster_radius_m=radius,
            cluster_fraction=fraction,
            min_target_separation_m=1.75,
            obstacle_clearance_m=1.0,
            max_structure_clearance_m=6.0,
            minimum_occupancy_fraction=0.02,
            occlusion=occlusion,
        )
        row: dict[str, object] = {
            "count": count,
            "pattern": pattern,
            "profile": profile,
            "occlusion": occlusion,
            "cluster_count": cluster_count,
            "cluster_radius_m": radius,
            "cluster_fraction": fraction,
            "seed": task_seed,
            "scenario_hash": generation.scenario_hash,
        }
        try:
            targets = generate_native_targets(
                scan,
                scenario_hash=generation.scenario_hash,
                target_count=count,
                seed=task_seed,
                spatial_pattern=pattern,
                vertical_profile=profile,
                occlusion=occlusion,
                cluster_count=cluster_count,
                cluster_radius_m=radius,
                cluster_fraction=fraction,
            )
        except NativeEvidenceError as exc:
            row.update({"status": "capacity-failure", "error": str(exc)})
        else:
            row.update(
                {
                    "status": "pass",
                    "target_count": len(targets),
                    "structure_types": sorted({target.structure_type for target in targets}),
                    "support_domains": sorted({target.domain_id for target in targets}),
                    "altitude_bands": sorted({target.altitude_band for target in targets}),
                    "richness": audit_native_target_richness(scan, targets).as_dict(),
                }
            )
        rows.append(row)
    payload = {
        "schema": "md-qd-swarm.native-target-capacity-audit.v1",
        "formal": False,
        "formal_blocker": "native N1 convergence and N2-N5 receipts are not included",
        "scope": args.scope,
        "scan_sha256": scan.scan_sha256,
        "scene_content_sha256": scan.scene_content_sha256,
        "row_count": len(rows),
        "rows": rows,
    }
    digest = write_json_atomic(args.output, payload)
    passed = sum(row["status"] == "pass" for row in rows)
    print(
        json.dumps(
            {"output": str(args.output), "sha256": digest, "passed": passed, "rows": len(rows)}
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
