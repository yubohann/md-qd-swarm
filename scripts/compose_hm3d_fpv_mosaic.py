"""Build one readable three-UAV FPV review video plus a synchronized overview."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_all(path: Path) -> tuple[list[np.ndarray], float]:
    capture = cv2.VideoCapture(str(path))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if not frames or fps <= 0.0:
        raise RuntimeError(f"cannot decode a non-empty video at a positive FPS: {path}")
    return frames, fps


def _panel(frame: np.ndarray, label: str) -> np.ndarray:
    rendered = frame.copy()
    height = rendered.shape[0]
    cv2.rectangle(rendered, (0, height - 38), (230, height), (12, 12, 12), thickness=-1)
    cv2.putText(
        rendered,
        label,
        (12, height - 11),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (238, 238, 238),
        1,
        cv2.LINE_AA,
    )
    return rendered


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overview", type=Path, required=True)
    parser.add_argument("--fpv", type=Path, nargs=3, required=True)
    parser.add_argument("--agent-ids", type=int, nargs=3, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    videos = [
        args.overview.expanduser().resolve(),
        *(path.expanduser().resolve() for path in args.fpv),
    ]
    if len(set(args.agent_ids)) != 3 or any(agent_id < 0 for agent_id in args.agent_ids):
        raise ValueError("--agent-ids must name three distinct non-negative UAV IDs")
    for path in videos:
        if not path.is_file():
            raise FileNotFoundError(path)
    decoded = [_read_all(path) for path in videos]
    frame_counts = {len(frames) for frames, _ in decoded}
    fps_values = {round(fps, 6) for _, fps in decoded}
    dimensions = {tuple(frames[0].shape[:2]) for frames, _ in decoded}
    if len(frame_counts) != 1 or len(fps_values) != 1 or len(dimensions) != 1:
        raise RuntimeError(
            "all source views must share frame count, FPS, and dimensions: "
            f"{frame_counts}, {fps_values}, {dimensions}"
        )
    source_frames = [frames for frames, _ in decoded]
    height, width = source_frames[0][0].shape[:2]
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}.{os.getpid()}.tmp.mp4")
    writer = cv2.VideoWriter(
        str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), decoded[0][1], (width * 2, height * 2)
    )
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not open the mosaic MP4 encoder")
    try:
        for frame_index in range(len(source_frames[0])):
            overview, first, second, third = (rows[frame_index] for rows in source_frames)
            top = np.hstack(
                (
                    _panel(first, f"UAV {args.agent_ids[0]} FPV"),
                    _panel(second, f"UAV {args.agent_ids[1]} FPV"),
                )
            )
            bottom = np.hstack(
                (
                    _panel(third, f"UAV {args.agent_ids[2]} FPV"),
                    _panel(overview, "GLOBAL OVERVIEW"),
                )
            )
            writer.write(np.vstack((top, bottom)))
    finally:
        writer.release()
    check, _ = _read_all(temporary)
    if len(check) != len(source_frames[0]):
        temporary.unlink(missing_ok=True)
        raise RuntimeError("mosaic MP4 failed frame-count read-back")
    os.replace(temporary, output)
    manifest = {
        "schema_version": "hm3d-fpv-mosaic-v1",
        "status": "ENGINEERING_PREVIEW_ONLY",
        "output": str(output),
        "sha256": _sha256(output),
        "fps": decoded[0][1],
        "frames": len(check),
        "resolution": [width * 2, height * 2],
        "overview": str(videos[0]),
        "fpv": [
            {"agent_id": agent_id, "path": str(path)}
            for agent_id, path in zip(args.agent_ids, videos[1:], strict=True)
        ],
        "caveat": (
            "A synchronization and viewing aid, not a trained-policy, controller, "
            "or benchmark result."
        ),
    }
    manifest_path = output.with_suffix(".mosaic_manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"video": str(output), "manifest": str(manifest_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
