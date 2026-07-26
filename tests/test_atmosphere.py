import pytest

from md_qd_swarm.runtime.atmosphere import (
    apply_visibility_profile,
    atmospheric_profile,
)


def test_visibility_profiles_are_deterministic_and_depth_dependent() -> None:
    rgb = (((0, 40, 255), (255, 40, 0)),)
    near_depth = ((5.0, 15.0),)

    clear = apply_visibility_profile(rgb, near_depth, "clear")
    haze = apply_visibility_profile(rgb, near_depth, "haze")
    smoke = apply_visibility_profile(rgb, near_depth, "smoke")

    assert clear.rgb_image == rgb
    assert clear.source_rgb_sha256 == clear.attenuated_rgb_sha256
    assert 1.0 == clear.mean_transmission
    assert smoke.mean_transmission < haze.mean_transmission < clear.mean_transmission
    assert haze.minimum_transmission < haze.maximum_transmission
    assert smoke.attenuated_rgb_sha256 != haze.attenuated_rgb_sha256
    assert apply_visibility_profile(rgb, near_depth, "smoke") == smoke


def test_visibility_profile_hash_commits_to_image_dimensions() -> None:
    horizontal = (((1, 2, 3), (4, 5, 6)),)
    vertical = (((1, 2, 3),), ((4, 5, 6),))
    horizontal_frame = apply_visibility_profile(horizontal, ((1.0, 1.0),), "clear")
    vertical_frame = apply_visibility_profile(vertical, ((1.0,), (1.0,)), "clear")
    assert horizontal_frame.source_rgb_sha256 != vertical_frame.source_rgb_sha256


def test_visibility_profile_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="visibility profile"):
        atmospheric_profile("rain")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dimensions"):
        apply_visibility_profile((((0, 0, 0),),), ((1.0, 2.0),), "haze")
    with pytest.raises(ValueError, match="integers"):
        apply_visibility_profile((((True, 0, 0),),), ((1.0,),), "smoke")
