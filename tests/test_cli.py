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
        "--density",
        "mixed",
        "--occlusion",
        "medium",
        "--vertical-profile",
        "stratified-4",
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
    assert public_method["method"]["episode_public_hash"] == public_episode[
        "episode_public_hash"
    ]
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
    with pytest.raises(ValueError, match="deterministic scenario output"):
        main(["validate", "--bundle", str(bundle)])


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
