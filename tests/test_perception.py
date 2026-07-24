import math
from types import SimpleNamespace

import pytest

from md_qd_swarm.contracts import Vec3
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
    snapshot = tracker.observe(FrameDetections(1, frozenset({"t0"}), frozenset({"t0"})))
    token = SimpleNamespace(episode_hash="a" * 64, digest=lambda: "b" * 64)
    builder = ReceiptBuilder(token)
    for stage in LIFECYCLE:
        builder.advance(stage)
    receipt = builder.observe_perception(snapshot, 1.0).build()
    assert receipt.inside_frustum_ids == {"t0"}
    assert receipt.semantic_depth_confirmed_ids == {"t0"}
