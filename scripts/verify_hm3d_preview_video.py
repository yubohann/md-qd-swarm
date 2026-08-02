"""Decode and inspect an HM3D preview video without Isaac Sim."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--frames-dir", type=Path)
    parser.add_argument(
        "--bright-threshold",
        type=int,
        default=245,
        help="per-channel threshold used to identify near-white render gaps",
    )
    parser.add_argument(
        "--max-bright-fraction",
        type=float,
        help="fail if any decoded frame exceeds this near-white pixel fraction",
    )
    args = parser.parse_args()
    video = args.video.expanduser().resolve()
    capture = cv2.VideoCapture(str(video))
    frames = []
    means = []
    bright_fractions = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
        means.append(float(frame.mean()))
        bright_fractions.append(float((frame >= args.bright_threshold).all(axis=2).mean()))
    capture.release()
    if not frames:
        raise RuntimeError(f"OpenCV could not decode a frame from {video}")
    if not 0 <= args.bright_threshold <= 255:
        raise ValueError("--bright-threshold must be between 0 and 255")
    if args.max_bright_fraction is not None:
        if not 0.0 <= args.max_bright_fraction <= 1.0:
            raise ValueError("--max-bright-fraction must be in [0, 1]")
        observed = max(bright_fractions)
        if observed > args.max_bright_fraction:
            raise RuntimeError(
                f"near-white fraction {observed:.3f} exceeds {args.max_bright_fraction:.3f}; "
                "inspect the route or rendering gap"
            )
    if args.frames_dir is not None:
        frames_dir = args.frames_dir.expanduser().resolve()
        frames_dir.mkdir(parents=True, exist_ok=True)
        for name, frame in (
            ("first.png", frames[0]),
            ("middle.png", frames[len(frames) // 2]),
            ("last.png", frames[-1]),
        ):
            if not cv2.imwrite(str(frames_dir / name), frame):
                raise RuntimeError(f"failed to write {frames_dir / name}")
    digest = hashlib.sha256(video.read_bytes()).hexdigest()
    print(
        json.dumps(
            {
                "video": str(video),
                "sha256": digest,
                "opened": True,
                "frames": len(frames),
                "width": int(frames[-1].shape[1]),
                "height": int(frames[-1].shape[0]),
                "mean_min": min(means),
                "mean_max": max(means),
                "non_black": min(means) > 1.0,
                "near_white_fraction_min": min(bright_fractions),
                "near_white_fraction_max": max(bright_fractions),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
