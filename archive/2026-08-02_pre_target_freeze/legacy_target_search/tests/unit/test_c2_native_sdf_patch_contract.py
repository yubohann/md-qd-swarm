from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PATCH = ROOT / "patches" / "c2" / "0002-native-sdf-los-recorder" / "apply-to-clean-c2.patch"
README = ROOT / "patches" / "c2" / "0002-native-sdf-los-recorder" / "README.md"


def test_native_sdf_patch_derives_each_ledger_name_from_its_private_ros_node() -> None:
    patch_text = PATCH.read_text(encoding="utf-8")
    readme_text = README.read_text(encoding="utf-8")

    assert 'node_.param("exploration/drone_id", launch_agent_id, 0);' in patch_text
    assert "launch_agent_id < 1" in patch_text
    assert "std::to_string(launch_agent_id)" in patch_text
    assert "initialize(raw_scene_id, raw_manifest_hash," in patch_text
    assert "raw_target_csv, output_path, launch_agent_id" in patch_text
    assert "hasExactlyOneAgentToken(output_template)" in patch_text
    assert "C2_EVAL_NATIVE_SDF_LOS_AGENT_ID" not in patch_text
    assert "evaluator_agent_id" not in patch_text
    assert "C2_EVAL_NATIVE_SDF_LOS_AGENT_ID" not in readme_text
    assert "exploration/drone_id" in readme_text
