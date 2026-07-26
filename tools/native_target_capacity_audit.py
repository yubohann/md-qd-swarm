"""Audit native target-generation capacity without changing geometry thresholds."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from md_qd_swarm.experiment_runtime import write_json_atomic
from md_qd_swarm.native_evidence import (
    NativeEvidenceError,
    NativeGeometryScan,
    generate_native_targets,
    load_json,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="native-target-capacity-audit")
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026072601)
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


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    scan = NativeGeometryScan.from_payload(load_json(args.geometry))
    rows: list[dict[str, object]] = []
    for index, (count, pattern, profile, occlusion, cluster_count, radius, fraction) in enumerate(
        _conditions()
    ):
        scenario_hash = hashlib.sha256(
            f"native-capacity:{scan.scan_sha256}:{count}:{pattern}:{profile}:{occlusion}".encode()
        ).hexdigest()
        row: dict[str, object] = {
            "count": count,
            "pattern": pattern,
            "profile": profile,
            "occlusion": occlusion,
            "cluster_count": cluster_count,
            "cluster_radius_m": radius,
            "cluster_fraction": fraction,
            "seed": args.seed + index,
        }
        try:
            targets = generate_native_targets(
                scan,
                scenario_hash=scenario_hash,
                target_count=count,
                seed=args.seed + index,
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
                }
            )
        rows.append(row)
    payload = {
        "schema": "md-qd-swarm.native-target-capacity-audit.v1",
        "formal": False,
        "formal_blocker": "native N1 convergence and N2-N5 receipts are not included",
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
