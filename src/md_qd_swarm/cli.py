"""Command-line entry point for scenario/episode bundles and validation."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

from .contracts import EpisodeSpec, MethodSpec, ScenarioSpec, Target, TargetManifest, Vec3
from .method.policy_contract import bind_rb_sf_sac_policy_abi
from .oracle.contracts import (
    compute_bounded_oracle,
    compute_exact_single_agent_oracle,
    compute_exact_two_agent_partition_oracle,
)
from .scene.catalogue import SceneCatalogue, default_citylite_catalogue, load_catalogue
from .taskgen.diagnostics import (
    audit_episode_visibility,
    distribution_diagnostics,
    vertical_spread_diagnostics,
)
from .taskgen.generator import generate_targets, validate_manifest


def _catalogue(path: str | None) -> SceneCatalogue:
    return load_catalogue(path) if path else default_citylite_catalogue()


def _nested_default_starts(
    catalogue: SceneCatalogue, fleet_size: int
) -> tuple[str, ...]:
    """Choose a target-free, spatially dispersed prefix for 1/2/4/8 fleets."""
    poses = tuple(catalogue.legal_viewposes())
    if len(poses) < fleet_size:
        raise ValueError("catalogue does not contain enough legal fleet starts")
    centre = Vec3(
        sum(pose.position.x for pose in poses) / len(poses),
        sum(pose.position.y for pose in poses) / len(poses),
        sum(pose.position.z for pose in poses) / len(poses),
    )
    # Start near the public flight-volume centre, then use farthest-point
    # sampling.  Every smaller fleet is a prefix of the larger fleet, so fleet
    # scaling changes only the added vehicles rather than moving incumbents.
    selected = [
        min(poses, key=lambda pose: (pose.position.distance(centre), pose.pose_id))
    ]
    while len(selected) < fleet_size:
        selected_ids = {pose.pose_id for pose in selected}
        candidate = max(
            (pose for pose in poses if pose.pose_id not in selected_ids),
            key=lambda pose: (
                min(pose.position.distance(item.position) for item in selected),
                pose.pose_id,
            ),
        )
        selected.append(candidate)
    return tuple(pose.pose_id for pose in selected)


def _scenario(args: argparse.Namespace, catalogue: SceneCatalogue) -> ScenarioSpec:
    cluster_defaults = {
        "dispersed": (0, 0.0, 0.0),
        "mixed": (4, 4.0, 0.5),
        "clustered": (4, 4.0, 1.0),
    }
    default_count, default_radius, default_fraction = cluster_defaults[args.spatial_pattern]
    if args.spatial_pattern == "clustered" and args.target_count == 64:
        default_radius = 6.0
    return ScenarioSpec(
        scene_id=catalogue.scene_id,
        layout_hash=catalogue.layout_hash,
        overlay_hash=catalogue.overlay_hash,
        catalogue_hash=catalogue.content_hash,
        seed=args.seed,
        target_count=args.target_count,
        spatial_pattern=args.spatial_pattern,
        occlusion=args.occlusion,
        vertical_profile=args.vertical_profile,
        cluster_count=(default_count if args.cluster_count is None else args.cluster_count),
        cluster_radius_m=(
            default_radius if args.cluster_radius_m is None else args.cluster_radius_m
        ),
        cluster_fraction=(
            default_fraction if args.cluster_fraction is None else args.cluster_fraction
        ),
        min_target_separation_m=args.min_target_separation_m,
        max_structure_clearance_m=args.max_structure_clearance_m,
        split_role=args.split_role,
    )


def _episode(
    args: argparse.Namespace, scenario: ScenarioSpec, catalogue: SceneCatalogue
) -> EpisodeSpec:
    starts = tuple(
        args.start_pose_id or _nested_default_starts(catalogue, args.fleet_size)
    )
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
        energy_budget_j=args.energy_budget_j,
        visibility_profile=args.visibility_profile,
        minimum_rgb_contrast=args.minimum_rgb_contrast,
    )


def _method(args: argparse.Namespace, episode: EpisodeSpec) -> MethodSpec:
    method = MethodSpec(
        episode_public_hash=episode.public_hash,
        method_id=args.method_id,
        factor_arm=args.factor_arm,
        cooperation_requirement=args.cooperation_requirement,
        candidate_budget=args.candidate_budget,
        archive_parent_fraction=args.archive_parent_fraction,
        rl_discount=args.rl_discount,
        rl_learning_rate=args.rl_learning_rate,
    )
    if method.factor_arm.endswith("R1"):
        return bind_rb_sf_sac_policy_abi(method)
    return method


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
    output = Path(args.output)
    if output.exists():
        raise ValueError(
            f"output directory already exists: {output}; choose a new path to avoid stale files"
        )
    catalogue = _catalogue(args.catalogue)
    scenario = _scenario(args, catalogue)
    episode = _episode(args, scenario, catalogue)
    method = _method(args, episode)
    manifest = generate_targets(scenario, catalogue)
    visibility_audit = audit_episode_visibility(
        manifest,
        episode,
        catalogue,
        minimum_n1_ratio=args.min_n1_ratio,
        minimum_visible_altitude_bands=args.min_n1_altitude_bands,
    )
    diagnostics = {
        "distribution": distribution_diagnostics(manifest).as_dict(),
        "vertical_3d": vertical_spread_diagnostics(manifest, catalogue).as_dict(),
        "n0_n1": visibility_audit.as_dict(),
        "n1_calibration_required": bool(args.require_n1_calibration),
    }
    if args.require_n1_calibration and not visibility_audit.admitted:
        raise ValueError(
            "episode fails N1 visibility admission: "
            f"ratio={visibility_audit.n1_ratio:.3f} "
            f"(minimum={visibility_audit.minimum_n1_ratio:.3f}), "
            f"visible_altitude_bands={visibility_audit.visible_altitude_band_count} "
            f"(minimum={visibility_audit.minimum_visible_altitude_bands})"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
    try:
        _write_json(
            staging / "public" / "scenario.json",
            {
                "scenario": scenario.canonical_dict(public=True),
                "scenario_public_hash": scenario.public_hash,
            },
        )
        _write_json(
            staging / "public" / "episode.json",
            {
                "episode": episode.canonical_dict(public=True),
                "episode_public_hash": episode.public_hash,
            },
        )
        _write_json(staging / "public" / "viewposes.json", _viewpose_payload(catalogue))
        _write_json(
            staging / "public" / "method.json",
            {"method": method.canonical_dict(), "method_hash": method.method_hash},
        )
        _write_json(
            staging / "evaluator" / "scenario.json",
            {"scenario": scenario.canonical_dict(), "scenario_hash": scenario.scenario_hash},
        )
        _write_json(
            staging / "evaluator" / "episode.json",
            {"episode": episode.canonical_dict(), "episode_hash": episode.episode_hash},
        )
        _write_json(staging / "evaluator" / "targets.json", manifest.as_dict())
        _write_json(staging / "evaluator" / "diagnostics.json", diagnostics)
        _write_json(
            staging / "bundle.json",
            {
                "scenario_hash": scenario.scenario_hash,
                "scenario_public_hash": scenario.public_hash,
                "episode_hash": episode.episode_hash,
                "episode_public_hash": episode.public_hash,
                "method_hash": method.method_hash,
                "manifest_hash": manifest.manifest_hash,
                "status": "generated-contract-fixture",
                "benchmark_admission": "not-admitted",
                "geometry_evidence_kind": catalogue.geometry_evidence_kind,
            },
        )
        # The final directory is created only after every contract file succeeds.
        staging.replace(output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(
        json.dumps(
            {
                "scenario_hash": scenario.scenario_hash,
                "episode_hash": episode.episode_hash,
                "method_hash": method.method_hash,
                "target_count": len(manifest.targets),
                "n1_count": diagnostics["n0_n1"]["n1_count"],
                "n1_ratio": diagnostics["n0_n1"]["n1_ratio"],
                "visibility_formal": diagnostics["n0_n1"]["formal"],
                "n1_calibration_required": diagnostics["n1_calibration_required"],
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
            structure_type=item["structure_type"],
            spatial_component=item["spatial_component"],
            cluster_id=item["cluster_id"],
            eligible_pose_count=int(item["eligible_pose_count"]),
            blocked_pose_count=int(item["blocked_pose_count"]),
            occlusion_ratio=float(item["occlusion_ratio"]),
            visible_azimuth_span_deg=float(item["visible_azimuth_span_deg"]),
            nearest_witness_distance_m=float(item["nearest_witness_distance_m"]),
            visibility_evidence_kind=item["visibility_evidence_kind"],
            occupancy_evidence_kind=item["occupancy_evidence_kind"],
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
    diagnostics = json.loads(
        (bundle / "evaluator" / "diagnostics.json").read_text(encoding="utf-8")
    )
    stored_n0_n1 = diagnostics.get("n0_n1")
    if not isinstance(stored_n0_n1, dict):
        raise ValueError("evaluator diagnostics do not contain an N0-N1 audit")
    stored_n1_required = diagnostics.get("n1_calibration_required")
    if not isinstance(stored_n1_required, bool):
        raise ValueError("evaluator diagnostics do not declare N1 calibration mode")
    expected_diagnostics = {
        "distribution": distribution_diagnostics(manifest).as_dict(),
        "vertical_3d": vertical_spread_diagnostics(manifest, catalogue).as_dict(),
        "n0_n1": audit_episode_visibility(
            manifest,
            episode,
            catalogue,
            minimum_n1_ratio=stored_n0_n1.get("minimum_n1_ratio"),
            minimum_visible_altitude_bands=stored_n0_n1.get(
                "minimum_visible_altitude_bands"
            ),
        ).as_dict(),
        "n1_calibration_required": stored_n1_required,
    }
    if diagnostics != _json_ready(expected_diagnostics):
        raise ValueError("evaluator diagnostics are inconsistent with the frozen bundle")
    if stored_n1_required and not expected_diagnostics["n0_n1"]["admitted"]:
        raise ValueError("bundle does not satisfy its N1 visibility admission contract")

    metadata = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
    expected_metadata = {
        "scenario_hash": scenario.scenario_hash,
        "scenario_public_hash": scenario.public_hash,
        "episode_hash": episode.episode_hash,
        "episode_public_hash": episode.public_hash,
        "method_hash": method.method_hash,
        "manifest_hash": manifest.manifest_hash,
        "status": "generated-contract-fixture",
        "benchmark_admission": "not-admitted",
        "geometry_evidence_kind": catalogue.geometry_evidence_kind,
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
                "n1_count": diagnostics["n0_n1"]["n1_count"],
                "n1_ratio": diagnostics["n0_n1"]["n1_ratio"],
            }
        )
    )
    return 0


def run_bounded_oracle(args: argparse.Namespace) -> int:
    """Run the evaluator-private bounded N2 planner on one frozen bundle."""
    validate_bundle(args)
    bundle = Path(args.bundle)
    scenario_payload = json.loads(
        (bundle / "evaluator" / "scenario.json").read_text(encoding="utf-8")
    )
    episode_payload = json.loads(
        (bundle / "evaluator" / "episode.json").read_text(encoding="utf-8")
    )
    scenario = ScenarioSpec(**scenario_payload["scenario"])
    episode = EpisodeSpec(**episode_payload["episode"])
    manifest = _read_manifest(bundle / "evaluator" / "targets.json")
    catalogue = _catalogue(args.catalogue)
    if args.solver == "bounded":
        result = compute_bounded_oracle(scenario, episode, manifest, catalogue)
    elif args.solver == "exact-single":
        result = compute_exact_single_agent_oracle(scenario, episode, manifest, catalogue)
    else:
        result = compute_exact_two_agent_partition_oracle(
            scenario, episode, manifest, catalogue
        )
    output = Path(args.output)
    if output.exists():
        raise ValueError(f"output file already exists: {output}")
    _write_json(output, result.as_dict())
    print(
        json.dumps(
            {
                "evidence_kind": result.evidence_kind,
                "formal": result.formal,
                "reachable_count": len(result.reachable_ids),
                "unresolved_count": len(result.unresolved_ids),
                "makespan_s": result.makespan_s,
                "lower_bound_s": result.lower_bound_s,
                "upper_bound_s": result.upper_bound_s,
                "optimality_gap": result.optimality_gap,
                "output": str(output),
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
    build.add_argument(
        "--spatial-pattern", choices=("dispersed", "mixed", "clustered"), required=True
    )
    build.add_argument("--occlusion", choices=("low", "medium", "high"), required=True)
    build.add_argument(
        "--vertical-profile",
        choices=("low-heavy", "balanced-3d", "high-access", "stratified-4"),
        required=True,
    )
    build.add_argument("--cluster-count", type=int, choices=(0, 2, 4, 8))
    build.add_argument("--cluster-radius-m", type=float, choices=(0.0, 2.0, 4.0, 6.0))
    build.add_argument("--cluster-fraction", type=float, choices=(0.0, 0.25, 0.5, 0.75, 1.0))
    build.add_argument(
        "--min-target-separation-m", type=float, choices=(1.75, 2.5, 3.5), default=1.75
    )
    build.add_argument(
        "--max-structure-clearance-m", type=float, choices=(4.0, 6.0), default=6.0
    )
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
        "--camera-horizontal-fov-deg", type=float, choices=(60.0, 90.0, 120.0), default=60.0
    )
    build.add_argument(
        "--camera-vertical-fov-deg", type=float, choices=(45.0, 60.0, 90.0), default=45.0
    )
    build.add_argument(
        "--visibility-profile", choices=("clear", "haze", "smoke"), default="clear"
    )
    build.add_argument(
        "--minimum-rgb-contrast", type=float, choices=(0.02, 0.05, 0.10), default=0.05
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
    build.add_argument(
        "--energy-budget-j",
        type=float,
        help=(
            "optional total fleet energy budget; omitted value is a versioned "
            "per-agent power default"
        ),
    )
    build.add_argument("--confirmation-frames", type=int, choices=(1, 3, 5), default=3)
    build.add_argument(
        "--min-n1-ratio",
        type=float,
        choices=(0.0, 0.9, 1.0),
        default=0.9,
        help="minimum episode-visible fraction; use 0 only for diagnostic tasks",
    )
    build.add_argument(
        "--min-n1-altitude-bands",
        type=int,
        choices=(1, 2, 3, 4),
        default=3,
        help="minimum number of altitude bands represented in N1",
    )
    build.add_argument(
        "--require-n1-calibration",
        action="store_true",
        help=(
            "fail bundle creation when the requested N1 calibration threshold is missed; "
            "default experimental arms record low N1 instead of selecting them out"
        ),
    )
    build.add_argument("--split-role", choices=("train", "validation", "test"), default="train")
    build.add_argument("--method-id", default="contextual-online-qd-rl")
    build.add_argument("--factor-arm", choices=("Q1R1", "Q1R0", "Q0R1", "Q0R0"), default="Q1R1")
    build.add_argument("--candidate-budget", type=int, choices=(16, 32, 64), default=32)
    build.add_argument(
        "--archive-parent-fraction", type=float, choices=(0.25, 0.5, 0.75), default=0.5
    )
    build.add_argument("--rl-discount", type=float, choices=(0.90, 0.95, 0.99), default=0.95)
    build.add_argument(
        "--rl-learning-rate", type=float, choices=(0.1, 0.2, 0.3), default=0.2
    )
    build.add_argument(
        "--cooperation-requirement",
        choices=("required", "diagnostic-only"),
        default="required",
        help=(
            "required for cooperative methods; diagnostic-only permits explicitly "
            "non-cooperative comparison baselines without granting a cooperation claim"
        ),
    )
    build.add_argument("--output", required=True)
    build.set_defaults(handler=build_bundle)
    validate = subparsers.add_parser("validate", help="validate a generated contract bundle")
    validate.add_argument("--bundle", required=True)
    validate.add_argument("--catalogue")
    validate.set_defaults(handler=validate_bundle)
    oracle = subparsers.add_parser(
        "bounded-oracle", help="run evaluator-private bounded N2 evidence on a frozen bundle"
    )
    oracle.add_argument("--bundle", required=True)
    oracle.add_argument("--catalogue")
    oracle.add_argument(
        "--solver",
        choices=("bounded", "exact-single", "exact-two-partition"),
        default="bounded",
    )
    oracle.add_argument("--output", required=True)
    oracle.set_defaults(handler=run_bounded_oracle)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
