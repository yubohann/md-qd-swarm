"""Command-line entry point for contract fixtures and bundle validation."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .contracts import Target, TargetManifest, TaskSpec, Vec3
from .scene.catalogue import SceneCatalogue, default_citylite_catalogue, load_catalogue
from .taskgen.generator import generate_targets, validate_manifest


def _catalogue(path: str | None) -> SceneCatalogue:
    return load_catalogue(path) if path else default_citylite_catalogue()


def _task(args: argparse.Namespace, catalogue: SceneCatalogue) -> TaskSpec:
    return TaskSpec(
        scene_id=catalogue.scene_id,
        layout_hash=catalogue.layout_hash,
        overlay_hash=catalogue.overlay_hash,
        seed=args.seed,
        target_count=args.target_count,
        density=args.density,
        occlusion=args.occlusion,
        vertical_profile=args.vertical_profile,
        fleet_size=args.fleet_size,
        recognition_range_m=float(args.recognition_range_m),
        camera_pitch_deg=float(args.camera_pitch_deg),
        time_budget_s=float(args.time_budget_s),
        communication=args.communication,
        confirmation_frames=args.confirmation_frames,
        split_role=args.split_role,
        camera_horizontal_fov_deg=args.camera_horizontal_fov_deg,
        camera_vertical_fov_deg=args.camera_vertical_fov_deg,
        fleet_profile=args.fleet_profile,
        communication_bandwidth_kbps=args.communication_bandwidth_kbps,
        communication_latency_ms=args.communication_latency_ms,
        communication_packet_loss_rate=args.communication_packet_loss_rate,
        communication_range_m=args.communication_range_m,
    )


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def build_bundle(args: argparse.Namespace) -> int:
    catalogue = _catalogue(args.catalogue)
    task = _task(args, catalogue)
    manifest = generate_targets(task, catalogue)
    output = Path(args.output)
    _write_json(
        output / "public" / "task.json",
        {"task": task.canonical_dict(public=True), "public_hash": task.public_hash},
    )
    _write_json(
        output / "public" / "viewposes.json",
        {
            "scene_id": catalogue.scene_id,
            "layout_hash": catalogue.layout_hash,
            "overlay_hash": catalogue.overlay_hash,
            "viewposes": [
                {
                    "pose_id": pose.pose_id,
                    "position": asdict(pose.position),
                    "look_at": asdict(pose.look_at),
                    "region": pose.region,
                    "altitude_band": pose.altitude_band,
                }
                for pose in catalogue.legal_viewposes()
            ],
        },
    )
    _write_json(
        output / "evaluator" / "task.json",
        {"task": task.canonical_dict(), "task_hash": task.task_hash},
    )
    _write_json(output / "evaluator" / "targets.json", manifest.as_dict())
    _write_json(
        output / "bundle.json",
        {"task_hash": task.task_hash, "public_hash": task.public_hash, "status": "generated"},
    )
    print(
        json.dumps(
            {
                "task_hash": task.task_hash,
                "target_count": len(manifest.targets),
                "output": str(output),
            }
        )
    )
    return 0


def _read_manifest(path: Path) -> TargetManifest:
    payload = json.loads(path.read_text(encoding="utf-8"))
    targets = tuple(
        Target(
            target_id=item["target_id"],
            position=Vec3(**item["position"]),
            region=item["region"],
            altitude_band=int(item["altitude_band"]),
            occlusion_level=item["occlusion_level"],
            obstacle_clearance_m=float(item["obstacle_clearance_m"]),
            structural_distance_m=float(item["structural_distance_m"]),
            local_occupancy=float(item["local_occupancy"]),
            witness_pose_ids=tuple(item["witness_pose_ids"]),
        )
        for item in payload["targets"]
    )
    return TargetManifest(
        payload["task_hash"],
        targets,
        payload["generator_version"],
        bool(payload.get("private", True)),
    )


def validate_bundle(args: argparse.Namespace) -> int:
    bundle = Path(args.bundle)
    evaluator_task = json.loads((bundle / "evaluator" / "task.json").read_text(encoding="utf-8"))[
        "task"
    ]
    task = TaskSpec(**evaluator_task)
    manifest = _read_manifest(bundle / "evaluator" / "targets.json")
    catalogue = _catalogue(args.catalogue)
    validate_manifest(task, catalogue, manifest)
    public = json.loads((bundle / "public" / "task.json").read_text(encoding="utf-8"))
    if "seed" in public["task"]:
        raise ValueError("public task leaks evaluator seed")
    if (bundle / "public" / "targets.json").exists():
        raise ValueError("public bundle leaks target manifest")
    print(
        json.dumps(
            {"valid": True, "task_hash": task.task_hash, "target_count": len(manifest.targets)}
        )
    )
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rivermark-task")
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser(
        "build", help="build a private evaluator bundle and public mission"
    )
    build.add_argument("--catalogue")
    build.add_argument(
        "--layout",
        default="fixture-l0",
        help="retained for CLI compatibility; layout is catalogue-bound",
    )
    build.add_argument("--seed", type=int, required=True)
    build.add_argument("--target-count", type=int, choices=(8, 16, 32, 48), required=True)
    build.add_argument("--density", choices=("dispersed", "mixed", "clustered"), required=True)
    build.add_argument("--occlusion", choices=("low", "medium", "high"), required=True)
    build.add_argument("--vertical-profile", choices=("stratified-4",), required=True)
    build.add_argument("--fleet-size", type=int, choices=(2, 4, 8), required=True)
    build.add_argument(
        "--recognition-range-m", type=float, choices=(6.0, 10.0, 14.0), required=True
    )
    build.add_argument("--camera-pitch-deg", type=float, choices=(0.0, 15.0, 30.0), required=True)
    build.add_argument(
        "--camera-horizontal-fov-deg", type=float, choices=(60.0, 90.0, 120.0), default=90.0
    )
    build.add_argument(
        "--camera-vertical-fov-deg", type=float, choices=(45.0, 60.0, 90.0), default=60.0
    )
    build.add_argument("--time-budget-s", type=float, choices=(120.0, 300.0, 600.0), required=True)
    build.add_argument("--communication", choices=("full", "delayed", "limited"), required=True)
    build.add_argument(
        "--fleet-profile", choices=("homogeneous-cf2x",), default="homogeneous-cf2x"
    )
    build.add_argument("--communication-bandwidth-kbps", type=float)
    build.add_argument("--communication-latency-ms", type=float)
    build.add_argument("--communication-packet-loss-rate", type=float)
    build.add_argument("--communication-range-m", type=float)
    build.add_argument("--confirmation-frames", type=int, choices=(1, 3, 5), default=3)
    build.add_argument("--split-role", choices=("train", "validation", "test"), default="train")
    build.add_argument("--output", required=True)
    build.set_defaults(handler=build_bundle)
    validate = subparsers.add_parser("validate", help="validate a generated bundle")
    validate.add_argument("--bundle", required=True)
    validate.add_argument("--catalogue")
    validate.set_defaults(handler=validate_bundle)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
