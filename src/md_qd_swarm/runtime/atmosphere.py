"""Auditable depth-dependent RGB attenuation for visual-limited episodes."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from ..contracts import VisibilityProfile

RGBPixel = tuple[int, int, int]
RGBImage = tuple[tuple[RGBPixel, ...], ...]


@dataclass(frozen=True, slots=True)
class AtmosphericProfile:
    profile_id: VisibilityProfile
    two_percent_contrast_distance_m: float | None
    extinction_coefficient_m_inv: float
    airlight_rgb: RGBPixel

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AtmosphericFrame:
    profile: AtmosphericProfile
    rgb_image: RGBImage
    source_rgb_sha256: str
    attenuated_rgb_sha256: str
    minimum_transmission: float
    mean_transmission: float
    maximum_transmission: float

    def metadata(self) -> dict[str, object]:
        return {
            "profile": self.profile.as_dict(),
            "source_rgb_sha256": self.source_rgb_sha256,
            "attenuated_rgb_sha256": self.attenuated_rgb_sha256,
            "minimum_transmission": self.minimum_transmission,
            "mean_transmission": self.mean_transmission,
            "maximum_transmission": self.maximum_transmission,
        }


def atmospheric_profile(profile_id: VisibilityProfile) -> AtmosphericProfile:
    """Resolve fixed profiles using a declared 2% transmission distance."""

    if profile_id == "clear":
        return AtmosphericProfile("clear", None, 0.0, (210, 210, 210))
    profiles: dict[str, tuple[float, RGBPixel]] = {
        "haze": (60.0, (210, 210, 210)),
        "smoke": (30.0, (160, 160, 160)),
    }
    if profile_id not in profiles:
        raise ValueError("visibility profile must be clear, haze, or smoke")
    contrast_distance_m, airlight = profiles[profile_id]
    extinction = -math.log(0.02) / contrast_distance_m
    return AtmosphericProfile(profile_id, contrast_distance_m, extinction, airlight)


def _rgb_image(image: Sequence[Sequence[Sequence[int]]]) -> RGBImage:
    if not image or not image[0]:
        raise ValueError("RGB image must be non-empty")
    width = len(image[0])
    rows: list[tuple[RGBPixel, ...]] = []
    for row in image:
        if len(row) != width:
            raise ValueError("RGB image rows must have equal width")
        pixels: list[RGBPixel] = []
        for pixel in row:
            if len(pixel) != 3:
                raise ValueError("RGB pixels must have three channels")
            channels = tuple(int(value) for value in pixel)
            if any(
                isinstance(value, bool)
                or int(value) != value
                or not 0 <= int(value) <= 255
                for value in pixel
            ):
                raise ValueError("RGB channels must be integers in [0, 255]")
            pixels.append(channels)  # type: ignore[arg-type]
        rows.append(tuple(pixels))
    return tuple(rows)


def rgb_image_sha256(image: RGBImage) -> str:
    height = len(image)
    width = len(image[0])
    payload = bytearray(f"{width}x{height}:rgb8:".encode("ascii"))
    for row in image:
        for pixel in row:
            payload.extend(pixel)
    return hashlib.sha256(payload).hexdigest()


def apply_visibility_profile(
    rgb_image: Sequence[Sequence[Sequence[int]]],
    depth_image_m: Sequence[Sequence[float]],
    profile_id: VisibilityProfile,
) -> AtmosphericFrame:
    """Apply a homogeneous single-scattering attenuation model to rendered RGB.

    This is a deterministic sensor forward model, not random post-hoc target
    deletion. The native clear RGB and depth remain the source evidence, and
    both source/output hashes are retained for replay.
    """

    source = _rgb_image(rgb_image)
    if len(depth_image_m) != len(source) or any(
        len(row) != len(source[0]) for row in depth_image_m
    ):
        raise ValueError("depth image must match RGB image dimensions")
    profile = atmospheric_profile(profile_id)
    transmissions: list[float] = []
    output: list[tuple[RGBPixel, ...]] = []
    for rgb_row, depth_row in zip(source, depth_image_m, strict=True):
        output_row: list[RGBPixel] = []
        for pixel, raw_depth in zip(rgb_row, depth_row, strict=True):
            depth = float(raw_depth)
            if profile.extinction_coefficient_m_inv == 0.0:
                transmission = 1.0
            elif math.isfinite(depth) and depth > 0.0:
                transmission = math.exp(-profile.extinction_coefficient_m_inv * depth)
            else:
                transmission = 0.0
            transmissions.append(transmission)
            output_row.append(
                tuple(
                    max(
                        0,
                        min(
                            255,
                            round(
                                channel * transmission
                                + airlight * (1.0 - transmission)
                            ),
                        ),
                    )
                    for channel, airlight in zip(pixel, profile.airlight_rgb, strict=True)
                )  # type: ignore[arg-type]
            )
        output.append(tuple(output_row))
    attenuated = tuple(output)
    return AtmosphericFrame(
        profile,
        attenuated,
        rgb_image_sha256(source),
        rgb_image_sha256(attenuated),
        min(transmissions),
        sum(transmissions) / len(transmissions),
        max(transmissions),
    )
