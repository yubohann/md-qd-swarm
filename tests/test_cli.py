import json
from pathlib import Path

import pytest

from md_qd_swarm.cli import main


def _build_args(bundle: Path) -> list[str]:
    return [
        "build",
        "--seed",
        "2026072501",
        "--episode-seed",
        "7",
        "--target-count",
        "8",
        "--spatial-pattern",
        "mixed",
        "--occlusion",
        "medium",
        "--vertical-profile",
        "balanced-3d",
        "--fleet-size",
        "1",
        "--recognition-range-m",
        "10",
        "--camera-pitch-deg",
        "15",
        "--time-budget-s",
        "300",
        "--communication",
        "delayed",
        "--output",
        str(bundle),
    ]


def test_cli_writes_separate_public_and_private_contracts(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    assert main(_build_args(bundle)) == 0
    assert main(["validate", "--bundle", str(bundle)]) == 0
    public_scenario = json.loads((bundle / "public" / "scenario.json").read_text())
    public_episode = json.loads((bundle / "public" / "episode.json").read_text())
    public_method = json.loads((bundle / "public" / "method.json").read_text())
    private_manifest = json.loads((bundle / "evaluator" / "targets.json").read_text())
    assert "seed" not in public_scenario["scenario"]
    assert "episode_seed" not in public_episode["episode"]
    assert "scenario_hash" not in public_episode["episode"]
    assert "factor_arm" not in public_episode["episode"]
    assert public_method["method"]["factor_arm"] == "Q1R1"
    assert public_method["method"]["cooperation_requirement"] == "required"
    assert public_method["method"]["candidate_budget"] == 32
    assert public_method["method"]["archive_parent_fraction"] == 0.5
    assert public_method["method"]["rl_discount"] == 0.95
    assert public_method["method"]["rl_learning_rate"] == 0.2
    assert len(public_method["method"]["policy_abi_sha256"]) == 64
    assert public_episode["episode"]["camera_horizontal_fov_deg"] == 60.0
    assert public_episode["episode"]["camera_vertical_fov_deg"] == 45.0
    assert public_episode["episode"]["visibility_profile"] == "clear"
    assert public_episode["episode"]["minimum_rgb_contrast"] == 0.05
    assert public_method["method"]["episode_public_hash"] == public_episode[
        "episode_public_hash"
    ]
    metadata = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
    assert metadata["benchmark_admission"] == "not-admitted"
    assert metadata["geometry_evidence_kind"] == "cpu-cylinder-ray-v2"
    assert private_manifest["scenario_hash"]
    assert not (bundle / "public" / "targets.json").exists()
    assert not (bundle / "public" / "task.json").exists()

    viewpose_path = bundle / "public" / "viewposes.json"
    original_viewposes = viewpose_path.read_text(encoding="utf-8")
    viewposes = json.loads(original_viewposes)
    viewposes["viewposes"][0]["position"]["x"] += 1.0
    viewpose_path.write_text(json.dumps(viewposes), encoding="utf-8")
    with pytest.raises(ValueError, match="ViewPose catalogue"):
        main(["validate", "--bundle", str(bundle)])
    viewpose_path.write_text(original_viewposes, encoding="utf-8")

    target_path = bundle / "evaluator" / "targets.json"
    targets = json.loads(target_path.read_text(encoding="utf-8"))
    targets["targets"][0]["position"]["x"] += 0.01
    target_path.write_text(json.dumps(targets), encoding="utf-8")
    with pytest.raises(ValueError, match="incorrect obstacle clearance"):
        main(["validate", "--bundle", str(bundle)])


def test_cli_hashes_explicit_noncooperative_baseline_identity(tmp_path: Path) -> None:
    required = tmp_path / "required"
    diagnostic = tmp_path / "diagnostic"
    assert main(_build_args(required)) == 0
    diagnostic_args = [
        *_build_args(diagnostic),
        "--cooperation-requirement",
        "diagnostic-only",
    ]
    assert main(diagnostic_args) == 0
    required_method = json.loads((required / "public" / "method.json").read_text())
    diagnostic_method = json.loads((diagnostic / "public" / "method.json").read_text())
    assert diagnostic_method["method"]["cooperation_requirement"] == "diagnostic-only"
    assert diagnostic_method["method_hash"] != required_method["method_hash"]


def test_cli_hashes_visual_limited_episode_without_changing_scenario(tmp_path: Path) -> None:
    clear = tmp_path / "clear"
    smoke = tmp_path / "smoke"
    assert main(_build_args(clear)) == 0
    assert main(
        [
            *_build_args(smoke),
            "--visibility-profile",
            "smoke",
            "--minimum-rgb-contrast",
            "0.10",
        ]
    ) == 0
    clear_scenario = json.loads((clear / "public" / "scenario.json").read_text())
    smoke_scenario = json.loads((smoke / "public" / "scenario.json").read_text())
    clear_episode = json.loads((clear / "public" / "episode.json").read_text())
    smoke_episode = json.loads((smoke / "public" / "episode.json").read_text())
    assert clear_scenario == smoke_scenario
    assert clear_episode["episode_public_hash"] != smoke_episode["episode_public_hash"]
    assert smoke_episode["episode"]["visibility_profile"] == "smoke"
    assert smoke_episode["episode"]["minimum_rgb_contrast"] == 0.10


def test_cli_rejects_forged_envelopes_and_unknown_manifest_fields(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    assert main(_build_args(bundle)) == 0

    scenario_path = bundle / "evaluator" / "scenario.json"
    original_scenario = scenario_path.read_text(encoding="utf-8")
    scenario = json.loads(original_scenario)
    scenario["scenario_hash"] = "0" * 64
    scenario_path.write_text(json.dumps(scenario), encoding="utf-8")
    with pytest.raises(ValueError, match="private ScenarioSpec envelope"):
        main(["validate", "--bundle", str(bundle)])
    scenario_path.write_text(original_scenario, encoding="utf-8")

    episode_path = bundle / "evaluator" / "episode.json"
    original_episode = episode_path.read_text(encoding="utf-8")
    episode = json.loads(original_episode)
    episode["episode_hash"] = "0" * 64
    episode_path.write_text(json.dumps(episode), encoding="utf-8")
    with pytest.raises(ValueError, match="private EpisodeSpec envelope"):
        main(["validate", "--bundle", str(bundle)])
    episode_path.write_text(original_episode, encoding="utf-8")

    target_path = bundle / "evaluator" / "targets.json"
    original_targets = target_path.read_text(encoding="utf-8")
    targets = json.loads(original_targets)
    targets["unreviewed"] = True
    target_path.write_text(json.dumps(targets), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown or non-canonical fields"):
        main(["validate", "--bundle", str(bundle)])
    target_path.write_text(original_targets, encoding="utf-8")

    metadata_path = bundle / "bundle.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["status"] = "formal-benchmark-admission"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="bundle metadata"):
        main(["validate", "--bundle", str(bundle)])


def test_cli_rejects_tampered_visibility_diagnostics(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    assert main(_build_args(bundle)) == 0
    diagnostics_path = bundle / "evaluator" / "diagnostics.json"
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    diagnostics["n0_n1"]["n1_count"] -= 1
    diagnostics_path.write_text(json.dumps(diagnostics), encoding="utf-8")
    with pytest.raises(ValueError, match="diagnostics are inconsistent"):
        main(["validate", "--bundle", str(bundle)])


def test_cli_uses_capacity_aware_default_for_64_clustered_targets(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    args = _build_args(bundle)
    args[args.index("8", args.index("--target-count"))] = "64"
    args[args.index("mixed")] = "clustered"
    args.extend(["--min-n1-ratio", "0", "--min-n1-altitude-bands", "1"])
    assert main(args) == 0
    scenario = json.loads((bundle / "evaluator" / "scenario.json").read_text())
    assert scenario["scenario"]["cluster_radius_m"] == 6.0
    assert main(["validate", "--bundle", str(bundle)]) == 0


def test_cli_runs_bounded_oracle_without_promoting_it_to_formal_admission(
    tmp_path: Path,
) -> None:
    bundle = tmp_path / "bundle"
    evidence = tmp_path / "oracle.json"
    exact_evidence = tmp_path / "exact-oracle.json"
    assert main(_build_args(bundle)) == 0
    assert main(["bounded-oracle", "--bundle", str(bundle), "--output", str(evidence)]) == 0
    result = json.loads(evidence.read_text(encoding="utf-8"))
    assert result["evidence_kind"] == "bounded-oracle-v1"
    assert result["formal"] is False
    assert result["makespan_s"] == result["upper_bound_s"]
    assert result["agent_routes"]
    assert "target_ids" in result["agent_routes"][0]
    assert (
        main(
            [
                "bounded-oracle",
                "--solver",
                "exact-single",
                "--bundle",
                str(bundle),
                "--output",
                str(exact_evidence),
            ]
        )
        == 0
    )
    exact = json.loads(exact_evidence.read_text(encoding="utf-8"))
    assert exact["evidence_kind"] == "exact-single-agent-v1"
    assert exact["formal"] is False
    assert exact["optimality_gap"] == 0.0
    assert exact["solver_metadata"]["exact_within_cpu_model"] is True


def test_cli_runs_exact_two_agent_partition_diagnostic(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    evidence = tmp_path / "two-agent-oracle.json"
    args = _build_args(bundle)
    args[args.index("1", args.index("--fleet-size"))] = "2"
    assert main(args) == 0
    assert (
        main(
            [
                "bounded-oracle",
                "--solver",
                "exact-two-partition",
                "--bundle",
                str(bundle),
                "--output",
                str(evidence),
            ]
        )
        == 0
    )
    result = json.loads(evidence.read_text(encoding="utf-8"))
    assert result["evidence_kind"] == "exact-two-agent-partition-v1"
    assert result["formal"] is False
    assert len(result["agent_routes"]) == 2
    assert result["solver_metadata"]["partition_evaluations"] > 0


def test_cli_refuses_existing_output_without_leaving_staging_files(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    marker = bundle / "old-result.txt"
    marker.write_text("must remain untouched", encoding="utf-8")

    with pytest.raises(ValueError, match="output directory already exists"):
        main(_build_args(bundle))

    assert marker.read_text(encoding="utf-8") == "must remain untouched"
    assert not tuple(tmp_path.glob(".bundle.staging-*"))


def test_cli_records_hard_sensor_arm_unless_calibration_is_explicitly_required(
    tmp_path: Path,
) -> None:
    # The old fixture used a 10 m/15 degree arm and happened to admit every
    # regenerated clustered target after the structure-conditioned repair.  A
    # hard arm must be hard because of its public sensor geometry, not because
    # the generator silently drops N0 targets.  High-access targets at 6 m and
    # a 30 degree pitch leave a reproducible N1 ratio below the 0.90 gate.
    bundle = tmp_path / "hard"
    args = _build_args(bundle)
    args[args.index("8", args.index("--target-count"))] = "64"
    args[args.index("mixed")] = "clustered"
    args[args.index("medium")] = "low"
    args[args.index("balanced-3d")] = "high-access"
    args[args.index("10", args.index("--recognition-range-m"))] = "6"
    args[args.index("15", args.index("--camera-pitch-deg"))] = "30"
    assert main(args) == 0
    diagnostics = json.loads(
        (bundle / "evaluator" / "diagnostics.json").read_text(encoding="utf-8")
    )
    assert not diagnostics["n0_n1"]["admitted"]
    assert not diagnostics["n1_calibration_required"]

    strict_bundle = tmp_path / "strict-hard"
    strict_args = _build_args(strict_bundle)
    strict_args[strict_args.index("8", strict_args.index("--target-count"))] = "64"
    strict_args[strict_args.index("mixed")] = "clustered"
    strict_args[strict_args.index("medium")] = "low"
    strict_args[strict_args.index("balanced-3d")] = "high-access"
    strict_args[strict_args.index("10", strict_args.index("--recognition-range-m"))] = "6"
    strict_args[strict_args.index("15", strict_args.index("--camera-pitch-deg"))] = "30"
    strict_args.extend(["--require-n1-calibration"])
    with pytest.raises(ValueError, match="N1 visibility admission"):
        main(strict_args)
    assert not strict_bundle.exists()
    assert not tuple(tmp_path.glob(".strict-hard.staging-*"))
