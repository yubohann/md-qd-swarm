import math
from types import SimpleNamespace

import pytest

from md_qd_swarm.contracts import Vec3
from md_qd_swarm.runtime.atmosphere import apply_visibility_profile
from md_qd_swarm.runtime.perception import (
    CameraIntrinsics,
    ConfirmationTracker,
    FrameDetections,
    evaluate_camera_frame,
    merge_synchronized_frames,
    project_target,
)
from md_qd_swarm.runtime.receipts import LIFECYCLE, ReceiptBuilder


def _images(depth: float = 5.0, semantic: int = 0) -> tuple[list[list[float]], list[list[int]]]:
    return (
        [[depth for _ in range(9)] for _ in range(7)],
        [[semantic for _ in range(9)] for _ in range(7)],
    )


def _rgb(background: int = 0, target: int = 255) -> list[list[list[int]]]:
    image = [[[background, background, background] for _ in range(9)] for _ in range(7)]
    image[3][4] = [target, target, target]
    return image


def test_projection_uses_isaac_world_camera_axes() -> None:
    intrinsics = CameraIntrinsics(9, 7, 5.0, 5.0, 4.0, 3.0)
    centre = project_target(
        "centre", Vec3(5.0, 0.0, 0.0), Vec3(0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), intrinsics, 10.0
    )
    assert centre is not None
    assert (centre.pixel_u, centre.pixel_v, centre.optical_depth_m) == (4.0, 3.0, 5.0)

    upper_right = project_target(
        "offset", Vec3(5.0, -1.0, 1.0), Vec3(0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), intrinsics, 10.0
    )
    assert upper_right is not None
    assert upper_right.pixel_u == pytest.approx(5.0)
    assert upper_right.pixel_v == pytest.approx(2.0)
    assert project_target(
        "behind", Vec3(-1.0, 0.0, 0.0), Vec3(0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), intrinsics, 10.0
    ) is None


def test_n4_is_frustum_entry_and_n5_requires_semantic_depth_frames() -> None:
    intrinsics = CameraIntrinsics(9, 7, 5.0, 5.0, 4.0, 3.0)
    depth, semantic = _images()
    semantic[3][4] = 17
    kwargs = {
        "target_positions": {"t0": Vec3(5.0, 0.0, 0.0)},
        "camera_position": Vec3(0.0, 0.0, 0.0),
        "camera_quaternion_wxyz": (1.0, 0.0, 0.0, 0.0),
        "intrinsics": intrinsics,
        "recognition_range_m": 10.0,
        "depth_image_m": depth,
        "semantic_image": semantic,
        "search_target_semantic_ids": frozenset({17}),
        "pixel_radius": 0,
    }
    tracker = ConfirmationTracker(3)
    for timestamp in (1, 2):
        snapshot = tracker.observe(evaluate_camera_frame(timestamp_ns=timestamp, **kwargs))
        assert snapshot.inside_frustum_ids == {"t0"}
        assert snapshot.semantic_depth_ids == {"t0"}
        assert not snapshot.confirmed_ids
    snapshot = tracker.observe(evaluate_camera_frame(timestamp_ns=3, **kwargs))
    assert snapshot.confirmed_ids == {"t0"}


def test_depth_occlusion_blocks_n5_without_erasing_n4() -> None:
    intrinsics = CameraIntrinsics(9, 7, 5.0, 5.0, 4.0, 3.0)
    depth, semantic = _images(depth=2.0, semantic=17)
    frame = evaluate_camera_frame(
        timestamp_ns=1,
        target_positions={"occluded": Vec3(5.0, 0.0, 0.0)},
        camera_position=Vec3(0.0, 0.0, 0.0),
        camera_quaternion_wxyz=(1.0, 0.0, 0.0, 0.0),
        intrinsics=intrinsics,
        recognition_range_m=10.0,
        depth_image_m=depth,
        semantic_image=semantic,
        search_target_semantic_ids=frozenset({17}),
        depth_tolerance_m=0.5,
    )
    assert frame.inside_frustum_ids == {"occluded"}
    assert not frame.semantic_depth_ids


def test_visual_limited_profiles_require_rgb_and_cannot_bypass_low_contrast() -> None:
    intrinsics = CameraIntrinsics(9, 7, 5.0, 5.0, 4.0, 3.0)
    depth, semantic = _images()
    semantic[3][4] = 17
    kwargs = {
        "timestamp_ns": 1,
        "target_positions": {"t0": Vec3(5.0, 0.0, 0.0)},
        "camera_position": Vec3(0.0, 0.0, 0.0),
        "camera_quaternion_wxyz": (1.0, 0.0, 0.0, 0.0),
        "intrinsics": intrinsics,
        "recognition_range_m": 10.0,
        "depth_image_m": depth,
        "semantic_image": semantic,
        "search_target_semantic_ids": frozenset({17}),
        "target_semantic_ids": {"t0": frozenset({17})},
        "pixel_radius": 0,
    }
    with pytest.raises(ValueError, match="attenuated RGB"):
        evaluate_camera_frame(**kwargs, visibility_profile="smoke")

    low_contrast = _rgb(background=100, target=101)
    frame = evaluate_camera_frame(
        **kwargs,
        rgb_image=low_contrast,
        visibility_profile="haze",
        minimum_rgb_contrast=0.05,
    )
    assert frame.inside_frustum_ids == {"t0"}
    assert not frame.semantic_depth_ids
    assert dict(frame.rgb_contrast_by_target)["t0"] < 0.05


def test_instance_semantic_mapping_prevents_cross_target_confirmation() -> None:
    intrinsics = CameraIntrinsics(9, 7, 5.0, 5.0, 4.0, 3.0)
    depth, semantic = _images()
    semantic[3][4] = 18
    kwargs = {
        "timestamp_ns": 1,
        "target_positions": {"target-a": Vec3(5.0, 0.0, 0.0)},
        "camera_position": Vec3(0.0, 0.0, 0.0),
        "camera_quaternion_wxyz": (1.0, 0.0, 0.0, 0.0),
        "intrinsics": intrinsics,
        "recognition_range_m": 10.0,
        "depth_image_m": depth,
        "semantic_image": semantic,
        "search_target_semantic_ids": frozenset({17, 18}),
        "pixel_radius": 0,
    }
    frame = evaluate_camera_frame(
        **kwargs,
        target_semantic_ids={"target-a": frozenset({17})},
    )
    assert frame.inside_frustum_ids == {"target-a"}
    assert not frame.semantic_depth_ids

    with pytest.raises(ValueError, match="subset"):
        evaluate_camera_frame(
            **kwargs,
            target_semantic_ids={"target-a": frozenset({99})},
        )


def test_frame_local_instance_mapping_can_be_sparse_without_class_fallback() -> None:
    intrinsics = CameraIntrinsics(9, 7, 5.0, 5.0, 4.0, 3.0)
    depth, semantic = _images()
    semantic[3][4] = 17
    frame = evaluate_camera_frame(
        timestamp_ns=1,
        target_positions={
            "mapped": Vec3(5.0, 0.0, 0.0),
            "unmapped": Vec3(5.0, 0.0, 0.0),
        },
        camera_position=Vec3(0.0, 0.0, 0.0),
        camera_quaternion_wxyz=(1.0, 0.0, 0.0, 0.0),
        intrinsics=intrinsics,
        recognition_range_m=10.0,
        depth_image_m=depth,
        semantic_image=semantic,
        search_target_semantic_ids=frozenset({17}),
        target_semantic_ids={"mapped": frozenset({17})},
        pixel_radius=0,
    )

    assert frame.inside_frustum_ids == {"mapped", "unmapped"}
    assert frame.semantic_depth_ids == {"mapped"}


def test_frame_local_instance_mapping_rejects_unknown_target_key() -> None:
    depth, semantic = _images()
    with pytest.raises(ValueError, match="unknown evaluated target"):
        evaluate_camera_frame(
            timestamp_ns=1,
            target_positions={"target-a": Vec3(5.0, 0.0, 0.0)},
            camera_position=Vec3(0.0, 0.0, 0.0),
            camera_quaternion_wxyz=(1.0, 0.0, 0.0, 0.0),
            intrinsics=CameraIntrinsics(9, 7, 5.0, 5.0, 4.0, 3.0),
            recognition_range_m=10.0,
            depth_image_m=depth,
            semantic_image=semantic,
            search_target_semantic_ids=frozenset({17}),
            target_semantic_ids={"target-b": frozenset({17})},
        )


def test_explicit_empty_frame_mapping_preserves_n4_without_n5() -> None:
    depth, semantic = _images()
    frame = evaluate_camera_frame(
        timestamp_ns=1,
        target_positions={"target-a": Vec3(5.0, 0.0, 0.0)},
        camera_position=Vec3(0.0, 0.0, 0.0),
        camera_quaternion_wxyz=(1.0, 0.0, 0.0, 0.0),
        intrinsics=CameraIntrinsics(9, 7, 5.0, 5.0, 4.0, 3.0),
        recognition_range_m=10.0,
        depth_image_m=depth,
        semantic_image=semantic,
        search_target_semantic_ids=frozenset(),
        target_semantic_ids={},
    )
    assert frame.inside_frustum_ids == {"target-a"}
    assert frame.semantic_depth_ids == set()


def test_clear_haze_smoke_change_same_pose_rgb_evidence_monotonically() -> None:
    intrinsics = CameraIntrinsics(9, 7, 5.0, 5.0, 4.0, 3.0)
    depth, semantic = _images()
    semantic[3][4] = 17
    rgb = _rgb()
    contrasts: dict[str, float] = {}
    hashes: set[str] = set()
    for index, profile in enumerate(("clear", "haze", "smoke"), start=1):
        atmospheric = apply_visibility_profile(rgb, depth, profile)
        frame = evaluate_camera_frame(
            timestamp_ns=index,
            target_positions={"t0": Vec3(5.0, 0.0, 0.0)},
            camera_position=Vec3(0.0, 0.0, 0.0),
            camera_quaternion_wxyz=(1.0, 0.0, 0.0, 0.0),
            intrinsics=intrinsics,
            recognition_range_m=10.0,
            depth_image_m=depth,
            semantic_image=semantic,
            search_target_semantic_ids=frozenset({17}),
            target_semantic_ids={"t0": frozenset({17})},
            rgb_image=atmospheric.rgb_image,
            visibility_profile=profile,
            minimum_rgb_contrast=0.02,
            pixel_radius=0,
        )
        contrasts[profile] = dict(frame.rgb_contrast_by_target)["t0"]
        assert frame.rgb_frame_sha256 is not None
        hashes.add(frame.rgb_frame_sha256)
    assert contrasts["smoke"] < contrasts["haze"] < contrasts["clear"]
    assert len(hashes) == 3


def test_confirmation_requires_consecutive_synchronized_samples() -> None:
    tracker = ConfirmationTracker(2)
    first = FrameDetections(1, frozenset({"t0"}), frozenset({"t0"}))
    missed = FrameDetections(2, frozenset({"t0"}), frozenset())
    final = FrameDetections(3, frozenset({"t0"}), frozenset({"t0"}))
    tracker.observe(first)
    tracker.observe(missed)
    assert not tracker.observe(final).confirmed_ids
    with pytest.raises(ValueError, match="strictly increasing"):
        tracker.observe(final)

    merged = merge_synchronized_frames(
        (
            FrameDetections(4, frozenset({"t0"}), frozenset()),
            FrameDetections(4, frozenset({"t1"}), frozenset({"t1"})),
        )
    )
    assert merged.inside_frustum_ids == {"t0", "t1"}
    assert merged.semantic_depth_ids == {"t1"}
    with pytest.raises(ValueError, match="synchronized"):
        merge_synchronized_frames((merged, FrameDetections(5, frozenset(), frozenset())))


def test_confirmation_tracker_binds_visibility_and_frame_evidence() -> None:
    tracker = ConfirmationTracker(1)
    rgb_hash = "a" * 64
    snapshot = tracker.observe(
        FrameDetections(
            1,
            frozenset({"t0"}),
            frozenset({"t0"}),
            (("t0", 0.2),),
            "smoke",
            rgb_hash,
        )
    )
    assert snapshot.visibility_profile == "smoke"
    assert snapshot.perception_frame_count == 1
    assert snapshot.rgb_frame_count == 1
    assert len(snapshot.perception_evidence_sha256) == 64
    with pytest.raises(ValueError, match="mix visibility"):
        tracker.observe(FrameDetections(2, frozenset(), frozenset(), visibility_profile="clear"))


def test_perception_rejects_non_finite_evidence() -> None:
    with pytest.raises(ValueError, match="finite"):
        CameraIntrinsics(9, 7, math.nan, 5.0, 4.0, 3.0)
    with pytest.raises(ValueError, match="quaternion"):
        project_target(
            "t0",
            Vec3(1.0, 0.0, 0.0),
            Vec3(0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 0.0),
            CameraIntrinsics(9, 7, 5.0, 5.0, 4.0, 3.0),
            10.0,
        )


def test_receipt_builder_consumes_tracker_snapshot() -> None:
    tracker = ConfirmationTracker(1)
    token = SimpleNamespace(episode_hash="a" * 64, digest=lambda: "b" * 64)
    snapshot = tracker.observe(
        FrameDetections(
            1,
            frozenset({"t0"}),
            frozenset({"t0"}),
            action_token_sha256=token.digest(),
        )
    )
    builder = ReceiptBuilder(token)
    for stage in LIFECYCLE:
        builder.advance(stage)
    receipt = builder.observe_perception(snapshot, 1.0).build()
    assert receipt.inside_frustum_ids == {"t0"}
    assert receipt.semantic_depth_confirmed_ids == {"t0"}
    assert receipt.visibility_profile == "clear"
    assert receipt.perception_frame_count == 1
    assert receipt.rgb_frame_count == 0
    assert receipt.perception_evidence_sha256 == snapshot.perception_evidence_sha256


def test_smoke_receipt_retains_rgb_evidence_binding() -> None:
    tracker = ConfirmationTracker(1)
    snapshot = tracker.observe(
        FrameDetections(
            1,
            frozenset({"t0"}),
            frozenset({"t0"}),
            (("t0", 0.2),),
            "smoke",
            "a" * 64,
            "b" * 64,
        )
    )
    token = SimpleNamespace(episode_hash="a" * 64, digest=lambda: "b" * 64)
    builder = ReceiptBuilder(token)
    for stage in LIFECYCLE:
        builder.advance(stage)
    receipt = builder.observe_perception(snapshot, 1.0).build()
    assert receipt.visibility_profile == "smoke"
    assert receipt.perception_frame_count == receipt.rgb_frame_count == 1
    assert receipt.perception_evidence_sha256 == snapshot.perception_evidence_sha256


def test_receipt_builder_rejects_unbound_or_foreign_perception() -> None:
    token = SimpleNamespace(episode_hash="a" * 64, digest=lambda: "b" * 64)
    for binding in (None, "c" * 64):
        snapshot = ConfirmationTracker(1).observe(
            FrameDetections(
                1,
                frozenset({"t0"}),
                frozenset({"t0"}),
                action_token_sha256=binding,
            )
        )
        builder = ReceiptBuilder(token)
        for stage in LIFECYCLE:
            builder.advance(stage)
        with pytest.raises(ValueError, match="authorized action token"):
            builder.observe_perception(snapshot, 1.0)
