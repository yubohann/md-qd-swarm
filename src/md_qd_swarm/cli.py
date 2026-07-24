"""Command-line entry point for scenario/episode bundles and validation."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .contracts import EpisodeSpec, MethodSpec, ScenarioSpec, Target, TargetManifest, Vec3
from .scene.catalogue import SceneCatalogue, default_citylite_catalogue, load_catalogue
from .taskgen.generator import generate_targets, validate_manifest


def _catalogue(path: str | None) -> SceneCatalogue:
    return load_catalogue(path) if path else default_citylite_catalogue()


def _scenario(args: argparse.Namespace, catalogue: SceneCatalogue) -> ScenarioSpec:
    return ScenarioSpec(
        scene_id=catalogue.scene_id,
        layout_hash=catalogue.layout_hash,
        overlay_hash=catalogue.overlay_hash,
        catalogue_hash=catalogue.content_hash,
        seed=args.seed,
        target_count=args.target_count,
        density=args.density,
        occlusion=args.occlusion,
        vertical_profile=args.vertical_profile,
        split_role=args.split_role,
    )


def _episode(
    args: argparse.Namespace, scenario: ScenarioSpec, catalogue: SceneCatalogue
) -> EpisodeSpec:
    legal_pose_ids = tuple(pose.pose_id for pose in catalogue.legal_viewposes())
    starts = tuple(args.start_pose_id or legal_pose_ids[: args.fleet_size])
    return EpisodeSpec.from_scenario(
        scenario,
        episode_seed=args.episode_seed,
        fleet_size=args.fleet_size,
        agent_start_pose_ids=starts,
        recognition_range_m=float(args.recognition_range_m),
        camera_pitch_deg=float(args.camera_pitch_deg),
        time_budget_s=float(args.time_budget_s),
        communication=args.communication,
        confirmation_frames=args.confirmation_frames,
        camera_horizontal_fov_deg=args.camera_horizontal_fov_deg,
        camera_vertical_fov_deg=args.camera_vertical_fov_deg,
        fleet_profile=args.fleet_profile,
        communication_bandwidth_kbps=args.communication_bandwidth_kbps,
        communication_latency_ms=args.communication_latency_ms,
        communication_packet_loss_rate=args.communication_packet_loss_rate,
        communication_range_m=args.communication_range_m,
    )


def _method(args: argparse.Namespace, episode: EpisodeSpec) -> MethodSpec:
    return MethodSpec(
        episode_public_hash=episode.public_hash,
        method_id=args.method_id,
        factor_arm=args.factor_arm,
    )


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _json_ready(payload: object) -> object:
    """Project tuples and other canonical containers to their JSON representation."""
    return json.loads(json.dumps(payload, sort_keys=True))


def _viewpose_payload(catalogue: SceneCatalogue) -> dict:
    return {
        "scene_id": catalogue.scene_id,
        "layout_hash": catalogue.layout_hash,
        "overlay_hash": catalogue.overlay_hash,
        "catalogue_hash": catalogue.content_hash,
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
    }


def build_bundle(args: argparse.Namespace) -> int:
    catalogue = _catalogue(args.catalogue)
    scenario = _scenario(args, catalogue)
    episode = _episode(args, scenario, catalogue)
    method = _method(args, episode)
    manifest = generate_targets(scenario, catalogue)
    output = Path(args.output)
    _write_json(
        output / "public" / "scenario.json",
        {
            "scenario": scenario.canonical_dict(public=True),
            "scenario_public_hash": scenario.public_hash,
        },
    )
    _write_json(
        output / "public" / "episode.json",
        {
            "episode": episode.canonical_dict(public=True),
            "episode_public_hash": episode.public_hash,
        },
    )
    _write_json(
        output / "public" / "viewposes.json",
        _viewpose_payload(catalogue),
    )
    _write_json(
        output / "public" / "method.json",
        {"method": method.canonical_dict(), "method_hash": method.method_hash},
    )
    _write_json(
        output / "evaluator" / "scenario.json",
        {"scenario": scenario.canonical_dict(), "scenario_hash": scenario.scenario_hash},
    )
    _write_json(
        output / "evaluator" / "episode.json",
        {"episode": episode.canonical_dict(), "episode_hash": episode.episode_hash},
    )
    _write_json(output / "evaluator" / "targets.json", manifest.as_dict())
    _write_json(
        output / "bundle.json",
        {
            "scenario_hash": scenario.scenario_hash,
            "scenario_public_hash": scenario.public_hash,
            "episode_hash": episode.episode_hash,
            "episode_public_hash": episode.public_hash,
            "method_hash": method.method_hash,
            "manifest_hash": manifest.manifest_hash,
            "status": "generated-contract-fixture",
        },
    )
    print(
        json.dumps(
            {
                "scenario_hash": scenario.scenario_hash,
                "episode_hash": episode.episode_hash,
                "method_hash": method.method_hash,
                "target_count": len(manifest.targets),
                "output": str(output),
            }
        )
    )
    return 0


def _read_manifest(path: Path) -> TargetManifest:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "task_hash" in payload:
        raise ValueError("legacy task-bound manifest is not valid under contract v2")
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
    manifest = TargetManifest(
        payload["scenario_hash"],
        targets,
        payload["generator_version"],
        bool(payload.get("private", True)),
    )
    if payload != manifest.as_dict():
        raise ValueError("target manifest contains unknown or non-canonical fields")
    return manifest


def validate_bundle(args: argparse.Namespace) -> int:
    bundle = Path(args.bundle)
    if (bundle / "evaluator" / "task.json").exists():
        raise ValueError("legacy single-TaskSpec bundle must be regenerated with contract v2")
    private_scenario = json.loads(
        (bundle / "evaluator" / "scenario.json").read_text(encoding="utf-8")
    )
    private_episode = json.loads(
        (bundle / "evaluator" / "episode.json").read_text(encoding="utf-8")
    )
    scenario = ScenarioSpec(**private_scenario["scenario"])
    episode = EpisodeSpec(**private_episode["episode"])
    if private_scenario != {
        "scenario": _json_ready(scenario.canonical_dict()),
        "scenario_hash": scenario.scenario_hash,
    }:
        raise ValueError("private ScenarioSpec envelope or hash is inconsistent")
    if private_episode != {
        "episode": _json_ready(episode.canonical_dict()),
        "episode_hash": episode.episode_hash,
    }:
        raise ValueError("private EpisodeSpec envelope or hash is inconsistent")
    manifest = _read_manifest(bundle / "evaluator" / "targets.json")
    catalogue = _catalogue(args.catalogue)
    validate_manifest(scenario, catalogue, manifest)
    if episode.scenario_hash != scenario.scenario_hash:
        raise ValueError("EpisodeSpec is not bound to the private ScenarioSpec")
    if episode.scenario_public_hash != scenario.public_hash:
        raise ValueError("EpisodeSpec public scenario binding is inconsistent")
    legal_pose_ids = {pose.pose_id for pose in catalogue.legal_viewposes()}
    if not set(episode.agent_start_pose_ids).issubset(legal_pose_ids):
        raise ValueError("EpisodeSpec contains an unknown start ViewPose")

    public_scenario = json.loads(
        (bundle / "public" / "scenario.json").read_text(encoding="utf-8")
    )
    public_episode = json.loads(
        (bundle / "public" / "episode.json").read_text(encoding="utf-8")
    )
    public_method = json.loads(
        (bundle / "public" / "method.json").read_text(encoding="utf-8")
    )
    method = MethodSpec(**public_method["method"])
    if public_scenario != {
        "scenario": _json_ready(scenario.canonical_dict(public=True)),
        "scenario_public_hash": scenario.public_hash,
    }:
        raise ValueError("public ScenarioSpec projection or hash is inconsistent")
    if public_episode != {
        "episode": _json_ready(episode.canonical_dict(public=True)),
        "episode_public_hash": episode.public_hash,
    }:
        raise ValueError("public EpisodeSpec projection or hash is inconsistent")
    if public_method != {"method": method.canonical_dict(), "method_hash": method.method_hash}:
        raise ValueError("public MethodSpec or hash is inconsistent")
    if method.episode_public_hash != episode.public_hash:
        raise ValueError("MethodSpec is not bound to the public EpisodeSpec")
    if "seed" in public_scenario["scenario"]:
        raise ValueError("public scenario leaks evaluator seed")
    if {"episode_seed", "scenario_hash"} & public_episode["episode"].keys():
        raise ValueError("public episode leaks private identity")
    if (bundle / "public" / "targets.json").exists():
        raise ValueError("public bundle leaks target manifest")
    public_viewposes = json.loads(
        (bundle / "public" / "viewposes.json").read_text(encoding="utf-8")
    )
    if public_viewposes != _viewpose_payload(catalogue):
        raise ValueError("public ViewPose catalogue is inconsistent with frozen scene content")
    expected_manifest = generate_targets(scenario, catalogue)
    if manifest.as_dict() != expected_manifest.as_dict():
        raise ValueError("private target manifest is not the deterministic scenario output")

    metadata = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
    expected_metadata = {
        "scenario_hash": scenario.scenario_hash,
        "scenario_public_hash": scenario.public_hash,
        "episode_hash": episode.episode_hash,
        "episode_public_hash": episode.public_hash,
        "method_hash": method.method_hash,
        "manifest_hash": manifest.manifest_hash,
        "status": "generated-contract-fixture",
    }
    if metadata != expected_metadata:
        raise ValueError("bundle metadata hashes are inconsistent")
    print(
        json.dumps(
            {
                "valid": True,
                "scenario_hash": scenario.scenario_hash,
                "episode_hash": episode.episode_hash,
                "method_hash": method.method_hash,
                "target_count": len(manifest.targets),
            }
        )
    )
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rivermark-task")
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser(
        "build", help="build private evaluator and public scenario/episode contracts"
    )
    build.add_argument("--catalogue")
    build.add_argument("--seed", type=int, required=True, help="private hidden-scenario seed")
    build.add_argument("--episode-seed", type=int, default=0, help="private physics seed")
    build.add_argument(
        "--target-count", type=int, choices=(8, 16, 24, 32, 48, 64), required=True
    )
    build.add_argument("--density", choices=("dispersed", "mixed", "clustered"), required=True)
    build.add_argument("--occlusion", choices=("low", "medium", "high"), required=True)
    build.add_argument("--vertical-profile", choices=("stratified-4",), required=True)
    build.add_argument("--fleet-size", type=int, choices=(1, 2, 4, 8), required=True)
    build.add_argument(
        "--start-pose-id",
        action="append",
        help="repeat once per agent; defaults to the first legal public ViewPoses",
    )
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
    build.add_argument("--method-id", default="contextual-online-qd-rl")
    build.add_argument("--factor-arm", choices=("Q1R1", "Q1R0", "Q0R1", "Q0R0"), default="Q1R1")
    build.add_argument("--output", required=True)
    build.set_defaults(handler=build_bundle)
    validate = subparsers.add_parser("validate", help="validate a generated contract bundle")
    validate.add_argument("--bundle", required=True)
    validate.add_argument("--catalogue")
    validate.set_defaults(handler=validate_bundle)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
