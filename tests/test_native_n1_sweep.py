from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path

import pytest


def _sweep_module():
    path = Path(__file__).parents[1] / "tools" / "native_n1_sweep.py"
    spec = importlib.util.spec_from_file_location("native_n1_sweep", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load native N1 sweep")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_semantic_target_ids_require_search_target_label() -> None:
    sweep = _sweep_module()
    metadata = {
        "per_camera": [
            {
                "idToLabels": {
                    "0": {"class": "BACKGROUND"},
                    "6": {"class": "prop_structure"},
                    "8": {"class": "search_target", "target_id": "target-a"},
                    "9": {"class": "search_target", "target_id": "target-b"},
                }
            }
        ]
    }
    assert sweep._semantic_target_ids(metadata) == (8, 9)
    assert sweep._semantic_target_ids(metadata, "target-a") == (8,)
    assert sweep._semantic_target_ids(metadata, "target-b") == (9,)
    assert sweep._semantic_target_ids(metadata, "missing") == ()


def test_semantic_target_ids_never_accept_substring_or_wrong_instance() -> None:
    sweep = _sweep_module()
    metadata = {
        "idToLabels": {
            "8": {"class": "search_target", "target_id": "target-a"},
            "9": {"class": "search_target_decoy", "target_id": "target-b"},
            "10": {"class": "search_target", "target_id": "target-a-copy"},
        }
    }
    assert sweep._semantic_target_ids(metadata, "target-a") == (8,)
    with pytest.raises(RuntimeError, match="non-empty string"):
        sweep._semantic_target_ids(metadata, "")


def test_pose_differential_probe_requires_current_a_b_a_semantic_switch() -> None:
    sweep = _sweep_module()
    rows = [
        {
            "pose_label": "A1",
            "target_instance_pixel_count": 7,
            "usd_pose_error_m": 0.0,
            "usd_forward_alignment_cosine": 1.0,
            "semantic_sha256": "a" * 64,
        },
        {
            "pose_label": "B",
            "target_instance_pixel_count": 0,
            "usd_pose_error_m": 0.0,
            "usd_forward_alignment_cosine": 1.0,
            "semantic_sha256": "b" * 64,
        },
        {
            "pose_label": "A2",
            "target_instance_pixel_count": 9,
            "usd_pose_error_m": 0.0,
            "usd_forward_alignment_cosine": 1.0,
            "semantic_sha256": "c" * 64,
        },
    ]
    result = sweep._evaluate_pose_differential_rows(rows)
    assert result["image_follows_current_usd_pose"] is True
    rows[1]["target_instance_pixel_count"] = 7
    assert sweep._evaluate_pose_differential_rows(rows)["image_follows_current_usd_pose"] is False


def test_pose_differential_probe_rejects_usd_closure_failure() -> None:
    sweep = _sweep_module()
    rows = [
        {
            "pose_label": label,
            "target_instance_pixel_count": pixels,
            "usd_pose_error_m": 0.0 if label != "B" else 1.0,
            "usd_forward_alignment_cosine": 1.0,
            "semantic_sha256": label,
        }
        for label, pixels in (("A1", 4), ("B", 0), ("A2", 5))
    ]
    result = sweep._evaluate_pose_differential_rows(rows)
    assert result["semantic_switch_matches_current_usd_pose"] is True
    assert result["usd_pose_sequence_closed"] is False
    assert result["image_follows_current_usd_pose"] is False


def test_visibility_stability_summary_measures_three_frame_confirmation() -> None:
    sweep = _sweep_module()
    rows = []
    for smoke_contrast in (0.06, 0.04, 0.06, 0.07):
        rows.append(
            {
                "target_instance_pixel_count": 10,
                "visibility_profiles": {
                    "clear": {"target_local_rgb_contrast": 0.30},
                    "haze": {"target_local_rgb_contrast": 0.15},
                    "smoke": {"target_local_rgb_contrast": smoke_contrast},
                },
            }
        )
    summary = sweep._visibility_stability_summary(rows)
    assert summary["positive_instance_frame_count"] == 4
    assert summary["monotonic_profile_frame_count"] == 4
    smoke = summary["profiles"]["smoke"]
    assert smoke["threshold_results"]["0.05"]["passing_frame_count"] == 3
    assert smoke["threshold_results"]["0.05"]["passing_three_frame_window_count"] == 0
    assert smoke["threshold_results"]["0.02"]["passing_three_frame_window_count"] == 2


def test_pose_differential_main_does_not_require_resolution_rows(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sweep = _sweep_module()
    monkeypatch.setattr(
        sweep,
        "_scan",
        lambda _args: {
            "probe": {"evaluation": {"image_follows_current_usd_pose": True}}
        },
    )
    assert sweep.main(["--geometry", "unused.json", "--pose-differential-probe-only"]) == 0
    summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert summary == {
        "status": "pose-differential-probed",
        "formal": False,
        "image_follows_current_usd_pose": True,
    }


def test_semantic_target_ids_reject_non_integer_renderer_id() -> None:
    sweep = _sweep_module()
    with pytest.raises(RuntimeError, match="non-integer id"):
        sweep._semantic_target_ids({"idToLabels": {"target": {"class": "search_target"}}})


def test_semantic_observation_requires_a_positive_pixel() -> None:
    sweep = _sweep_module()
    assert sweep._observed_semantic_id({"semantic_ok": False, "semantic_value": 8}) is None
    assert sweep._observed_semantic_id({"semantic_ok": True, "semantic_value": 8}) == 8
    with pytest.raises(RuntimeError, match="not an integer"):
        sweep._observed_semantic_id({"semantic_ok": True, "semantic_value": 8.5})


def test_lattice_is_three_dimensional_and_clamped() -> None:
    sweep = _sweep_module()

    class Bounds:
        minimum = (-1.0, -1.0, 2.0)
        maximum = (1.0, 1.0, 4.0)

    points = sweep._lattice(Bounds(), 1.0)
    assert len(points) == 27
    assert len({point[2] for point in points}) == 3
    assert all(-1.0 <= point[0] <= 1.0 for point in points)
    assert all(-1.0 <= point[1] <= 1.0 for point in points)
    assert all(2.0 <= point[2] <= 4.0 for point in points)


def test_lattice_includes_both_vertical_bounds_when_spacing_exceeds_height() -> None:
    sweep = _sweep_module()

    class Bounds:
        minimum = (-46.0, -48.0, 8.9)
        maximum = (46.0, 44.0, 15.0)

    points = sweep._lattice(Bounds(), 8.0)
    assert {point[2] for point in points} == {8.9, 15.0}
    assert min(point[0] for point in points) == -46.0
    assert max(point[0] for point in points) == 46.0
    assert min(point[1] for point in points) == -48.0
    assert max(point[1] for point in points) == 44.0


def test_position_steps_and_viewpose_hash_are_target_independent() -> None:
    sweep = _sweep_module()
    assert sweep._resolution_steps((8.0, 4.0, 2.0)) == {
        "coarse": 8.0,
        "medium": 4.0,
        "fine": 2.0,
    }
    positions = [(0.0, 0.0, 1.0), (2.0, 0.0, 1.0)]
    first = sweep._viewpose_universe_sha256(positions, (0.0, 90.0), 15.0)
    assert first == sweep._viewpose_universe_sha256(positions, (0.0, 90.0), 15.0)
    assert first != sweep._viewpose_universe_sha256(positions, (0.0, 45.0), 15.0)
    with pytest.raises(RuntimeError, match="strictly decrease"):
        sweep._resolution_steps((4.0, 4.0, 2.0))
    with pytest.raises(RuntimeError, match="nested grids"):
        sweep._resolution_steps((12.0, 6.0, 4.0))


def test_default_resolution_lattices_are_nested() -> None:
    sweep = _sweep_module()

    class Bounds:
        minimum = (-46.0, -48.0, 8.9)
        maximum = (46.0, 44.0, 15.0)

    steps = tuple(sweep._resolution_steps((16.0, 8.0, 4.0)).values())
    vertical = tuple(sweep._resolution_vertical_intervals((2, 4, 8)).values())
    grids = tuple(
        set(sweep._lattice(Bounds(), step, vertical_intervals=intervals))
        for step, intervals in zip(steps, vertical, strict=True)
    )
    assert grids[0].issubset(grids[1])
    assert grids[1].issubset(grids[2])


def test_vertical_intervals_are_nested_and_fill_the_narrow_flight_slab() -> None:
    sweep = _sweep_module()
    assert sweep._resolution_vertical_intervals((2, 4, 8)) == {
        "coarse": 2,
        "medium": 4,
        "fine": 8,
    }
    with pytest.raises(RuntimeError, match="nested levels"):
        sweep._resolution_vertical_intervals((2, 3, 8))

    values = sweep._axis_values_by_intervals(8.9, 15.0, 4)
    assert values == pytest.approx((8.9, 10.425, 11.95, 13.475, 15.0))


def test_native_target_manifest_preserves_private_ids() -> None:
    sweep = _sweep_module()

    @dataclass
    class Target:
        target_id: str
        position: tuple[float, float, float]

    manifest = sweep._target_manifest(
        [Target("target-a", (1.0, 2.0, 3.0)), Target("target-b", (4.0, 5.0, 6.0))]
    )
    assert [row["target_id"] for row in manifest["targets"]] == ["target-a", "target-b"]
    with pytest.raises(RuntimeError, match="unique target IDs"):
        sweep._target_manifest(
            [Target("target-a", (1.0, 2.0, 3.0)), Target("target-a", (4.0, 5.0, 6.0))]
        )


def test_bounded_witness_sample_is_endpoint_inclusive_and_deterministic() -> None:
    sweep = _sweep_module()
    candidates = [{"id": index} for index in range(11)]
    sampled = sweep._bounded_witness_sample(candidates, 4)
    assert [row["id"] for row in sampled] == [0, 3, 7, 10]
    assert sweep._bounded_witness_sample(candidates, 32) == candidates
    with pytest.raises(RuntimeError, match="positive"):
        sweep._bounded_witness_sample(candidates, 0)


def test_target_batch_preserves_total_identity_and_rejects_invalid_ranges() -> None:
    sweep = _sweep_module()
    targets = list(range(32))
    selected, batch = sweep._target_batch(targets, 8, 8)
    assert selected == list(range(8, 16))
    assert batch == {"start": 8, "end": 16, "total": 32}
    selected, batch = sweep._target_batch(targets, 24, 32)
    assert selected == list(range(24, 32))
    assert batch == {"start": 24, "end": 32, "total": 32}
    with pytest.raises(RuntimeError, match="non-negative"):
        sweep._target_batch(targets, -1, 8)
    with pytest.raises(RuntimeError, match="positive"):
        sweep._target_batch(targets, 0, 0)
    with pytest.raises(RuntimeError, match="smaller"):
        sweep._target_batch(targets, 32, 8)


def test_n1_default_uses_native_collider_and_proxy_is_explicit() -> None:
    sweep = _sweep_module()
    parser = sweep._parser()
    default_args = parser.parse_args(["--geometry", "scan.json"])
    proxy_args = parser.parse_args(
        ["--geometry", "scan.json", "--diagnostic-aabb-proxies"]
    )
    assert default_args.diagnostic_aabb_proxies is False
    assert proxy_args.diagnostic_aabb_proxies is True


def test_n1_render_contract_does_not_require_rgb_for_normal_sweeps() -> None:
    source = (
        Path(__file__).parents[1] / "tools" / "native_n1_sweep.py"
    ).read_text(encoding="utf-8")
    assert 'else ["distance_to_image_plane", "semantic_segmentation"]' in source


def test_native_rgb_image_unwraps_singleton_rgba_tensor() -> None:
    import numpy as np

    sweep = _sweep_module()
    rgba = np.zeros((1, 7, 9, 4), dtype=np.uint8)
    rgba[0, 3, 4] = (10, 20, 30, 255)
    rgb = sweep._image_rgb(rgba, np)
    assert rgb.shape == (7, 9, 3)
    assert tuple(rgb[3, 4]) == (10, 20, 30)
    with pytest.raises(RuntimeError, match="integer channels"):
        sweep._image_rgb(rgba.astype(np.float32), np)


def test_pitch_fov_rejects_target_outside_vertical_band() -> None:
    sweep = _sweep_module()
    assert sweep._elevation_in_pitch_fov((0.0, 0.0, 10.0), (5.0, 0.0, 8.0), 15.0, 74.0)
    assert not sweep._elevation_in_pitch_fov((0.0, 0.0, 10.0), (0.1, 0.0, 30.0), 15.0, 20.0)


def test_public_yaw_fov_is_target_independent() -> None:
    sweep = _sweep_module()
    assert sweep._azimuth_in_yaw_fov((0.0, 0.0, 0.0), (5.0, 1.0, 0.0), 0.0, 30.0)
    assert not sweep._azimuth_in_yaw_fov((0.0, 0.0, 0.0), (0.0, 5.0, 0.0), 0.0, 30.0)


def test_yaw_values_and_camera_forward_are_three_dimensional() -> None:
    sweep = _sweep_module()
    assert sweep._yaw_values(90.0) == (0.0, 90.0, 180.0, 270.0)
    forward = sweep._camera_forward_from_yaw_pitch(0.0, 30.0)
    assert forward[0] > 0.8
    assert forward[1] == 0.0
    assert forward[2] < -0.4
    with pytest.raises(RuntimeError, match="divide 360"):
        sweep._yaw_values(7.0)


def test_fov_aperture_round_trip_matches_requested_intrinsics() -> None:
    sweep = _sweep_module()
    horizontal_aperture = sweep._aperture_for_fov(24.0, 104.0)
    vertical_aperture = sweep._aperture_for_fov(24.0, 74.0)
    fx = 24.0 * 96.0 / horizontal_aperture
    fy = 24.0 * 72.0 / vertical_aperture
    horizontal, vertical = sweep._fov_from_intrinsics(fx, fy, 96, 72)
    assert horizontal == pytest.approx(104.0)
    assert vertical == pytest.approx(74.0)


def test_fov_pair_defaults_to_render_aspect() -> None:
    sweep = _sweep_module()
    horizontal, vertical = sweep._resolve_fov_pair(104.0, None, 96, 72)
    assert horizontal == pytest.approx(104.0)
    assert vertical == pytest.approx(87.659, abs=0.001)


def test_native_cli_defaults_match_frozen_sensor_geometry() -> None:
    sweep = _sweep_module()
    args = sweep._parser().parse_args(["--geometry", "geometry.json"])
    assert args.horizontal_fov_deg == 60.0
    assert args.vertical_fov_deg == 45.0
    assert args.width == 96
    assert args.height == 69
    assert args.minimum_rgb_contrast == 0.05
    assert args.visibility_stability_frames == 8
    assert tuple(args.position_steps_m) == (16.0, 8.0, 4.0)
    assert tuple(args.vertical_intervals) == (2, 4, 8)


def test_fov_pair_rejects_inconsistent_explicit_vertical_fov() -> None:
    sweep = _sweep_module()
    with pytest.raises(RuntimeError, match="inconsistent with image aspect"):
        sweep._resolve_fov_pair(104.0, 74.0, 96, 72)


def test_fov_pair_accepts_explicit_aspect_consistent_vertical_fov() -> None:
    sweep = _sweep_module()
    expected = sweep._vertical_fov_for_aspect(104.0, 96, 72)
    horizontal, vertical = sweep._resolve_fov_pair(104.0, expected, 96, 72)
    assert horizontal == pytest.approx(104.0)
    assert vertical == pytest.approx(expected)


def test_cli_fov_preflight_writes_failure_without_starting_isaac(tmp_path: Path) -> None:
    sweep = _sweep_module()
    output = tmp_path / "fov-rejected.json"
    status = sweep.main(
        [
            "--geometry",
            str(tmp_path / "missing-geometry.json"),
            "--scene-contract",
            str(tmp_path / "missing-scene.json"),
            "--scenario-hash",
            "a" * 64,
            "--target-count",
            "8",
            "--seed",
            "1",
            "--output",
            str(output),
            "--vertical-fov-deg",
            "74",
        ]
    )
    assert status == 1
    failure = json.loads(output.read_text(encoding="utf-8"))
    assert failure["status"] == "failed"
    assert "inconsistent with image aspect" in failure["error"]


def test_cli_position_step_preflight_writes_failure_without_starting_isaac(
    tmp_path: Path,
) -> None:
    sweep = _sweep_module()
    output = tmp_path / "steps-rejected.json"
    status = sweep.main(
        [
            "--geometry",
            str(tmp_path / "missing-geometry.json"),
            "--scene-contract",
            str(tmp_path / "missing-scene.json"),
            "--scenario-hash",
            "a" * 64,
            "--target-count",
            "8",
            "--seed",
            "1",
            "--output",
            str(output),
            "--position-steps-m",
            "4",
            "8",
            "2",
        ]
    )
    assert status == 1
    failure = json.loads(output.read_text(encoding="utf-8"))
    assert failure["status"] == "failed"
    assert "strictly decrease" in failure["error"]
