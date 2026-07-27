#!/usr/bin/env python3
"""Build one explicitly non-formal, project-native executor development slice."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from md_qd_swarm.experiment_runtime import canonical_sha256
from md_qd_swarm.native_artifact_factory import build_diagnostic_native_slice


def _object(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--template-queue", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--scene-adapter", type=Path, required=True)
    parser.add_argument("--robot-asset", type=Path, required=True)
    parser.add_argument("--geometry-scan", type=Path, required=True)
    parser.add_argument("--target-manifest", type=Path, required=True)
    parser.add_argument("--n1-evidence", type=Path)
    parser.add_argument("--n2-evidence", type=Path)
    parser.add_argument("--online-update-after-receipt", action="store_true")
    parser.add_argument(
        "--map-prior-mode",
        choices=("no-prior", "coarse-prior", "oracle-map"),
        default="coarse-prior",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    queue = _object(args.template_queue)
    if queue.get("schema") != "md-qd-swarm.experiment-queue":
        raise ValueError("template experiment queue schema mismatch")
    jobs = queue.get("jobs")
    if not isinstance(jobs, list):
        raise ValueError("template queue lacks jobs")
    if queue.get("queue_sha256") != canonical_sha256(jobs):
        raise ValueError("template queue jobs are not bound to queue_sha256")
    freeze_sha256 = queue.get("freeze_sha256")
    if (
        not isinstance(freeze_sha256, str)
        or len(freeze_sha256) != 64
        or any(character not in "0123456789abcdef" for character in freeze_sha256)
    ):
        raise ValueError("template queue lacks a valid freeze_sha256 binding")
    matches = [job for job in jobs if isinstance(job, dict) and job.get("job_id") == args.job_id]
    if len(matches) != 1:
        raise ValueError("template queue job-id must resolve exactly once")
    result = build_diagnostic_native_slice(
        template_job=matches[0],
        freeze_sha256=freeze_sha256,
        scene_adapter_path=args.scene_adapter.resolve(),
        robot_asset_path=args.robot_asset.resolve(),
        geometry_scan_path=args.geometry_scan.resolve(),
        target_manifest_path=args.target_manifest.resolve(),
        destination=args.output.resolve(),
        map_prior_mode=args.map_prior_mode,
        n1_evidence_path=(
            None if args.n1_evidence is None else args.n1_evidence.resolve()
        ),
        n2_evidence_path=(
            None if args.n2_evidence is None else args.n2_evidence.resolve()
        ),
        online_update_after_receipt=args.online_update_after_receipt,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
