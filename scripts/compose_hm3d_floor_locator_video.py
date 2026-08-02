"""Compose an HM3D global review with per-floor top-down UAV position boards.

The source overview remains a real Isaac Sim render of the licensed HM3D mesh.
The locator panels deliberately show only public, target-free preview routes and
the deterministic visual UAV poses.  They make every agent's floor and planar
position inspectable even when a roof or ceiling hides it in the 3D overview.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

COLORS = (
    (71, 176, 255),
    (71, 232, 135),
    (91, 91, 255),
    (231, 166, 59),
    (236, 83, 211),
    (73, 218, 232),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_video(path: Path) -> tuple[list[np.ndarray], float]:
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
        raise RuntimeError(f"cannot decode a non-empty video with positive FPS: {path}")
    return frames, fps


def _smooth_route(route: list[list[float]], progress: float) -> tuple[float, float, float]:
    scaled = max(0.0, min(0.999999, progress)) * (len(route) - 1)
    index = int(scaled)
    alpha = scaled - index
    eased = alpha * alpha * (3.0 - 2.0 * alpha)
    first = route[index]
    second = route[min(index + 1, len(route) - 1)]
    return tuple(
        float(first[axis]) * (1.0 - eased) + float(second[axis]) * eased for axis in range(3)
    )


def _as_routes(payload: dict[str, Any]) -> list[list[list[float]]]:
    raw = payload.get("routes_w_m")
    if not isinstance(raw, list) or not raw:
        raise ValueError("route sheet has no routes_w_m")
    routes: list[list[list[float]]] = []
    for route in raw:
        if not isinstance(route, list) or len(route) < 2:
            raise ValueError("each route must contain at least two points")
        converted: list[list[float]] = []
        for point in route:
            if not isinstance(point, list) or len(point) != 3:
                raise ValueError("route points must be coordinate triples")
            values = [float(value) for value in point]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("route points must be finite")
            converted.append(values)
        routes.append(converted)
    return routes


def _vertical_ranges(
    routes: list[list[list[float]]], level_count: int
) -> list[tuple[float, float]]:
    if level_count <= 0:
        raise ValueError("level_count must be positive")
    values = [point[2] for route in routes for point in route]
    lower = min(values)
    upper = max(values)
    if upper <= lower:
        raise ValueError("routes have no vertical span")
    edges = np.linspace(lower, upper, level_count + 1)
    return [(float(edges[index]), float(edges[index + 1])) for index in range(level_count)]


def _map_point(
    point: tuple[float, float, float],
    bounds: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[int, int]:
    minimum_x, minimum_y, maximum_x, maximum_y = bounds
    padding = 28
    usable_width = max(width - padding * 2, 1)
    usable_height = max(height - padding * 2, 1)
    x = padding + (point[0] - minimum_x) / max(maximum_x - minimum_x, 1.0e-9) * usable_width
    y = padding + (maximum_y - point[1]) / max(maximum_y - minimum_y, 1.0e-9) * usable_height
    return round(x), round(y)


def _draw_floor_panel(
    *,
    routes: list[list[list[float]]],
    positions: list[tuple[float, float, float]],
    bounds: tuple[float, float, float, float],
    level_index: int,
    level_range: tuple[float, float],
    level_count: int,
    level_name: str,
    width: int,
    height: int,
) -> np.ndarray:
    panel = np.full((height, width, 3), (23, 28, 32), dtype=np.uint8)
    lower, upper = level_range
    is_last = level_index == level_count - 1
    cv2.rectangle(panel, (18, 18), (width - 18, height - 18), (78, 90, 95), 1)
    caption = f"{level_name} {level_index + 1} top view | z {lower:.1f}-{upper:.1f} m"
    cv2.putText(
        panel,
        caption,
        (28, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (238, 238, 238),
        1,
        cv2.LINE_AA,
    )
    for agent_id, route in enumerate(routes):
        color = COLORS[agent_id % len(COLORS)]
        projected: list[tuple[int, int]] = []
        for point in route:
            inside = lower <= point[2] <= upper if is_last else lower <= point[2] < upper
            if inside:
                projected.append(_map_point((point[0], point[1], point[2]), bounds, width, height))
        for first, second in zip(projected, projected[1:], strict=False):
            cv2.line(panel, first, second, color, 1, cv2.LINE_AA)
    visible_positions: list[tuple[int, tuple[int, int], tuple[float, float, float]]] = []
    for agent_id, position in enumerate(positions):
        inside = lower <= position[2] <= upper if is_last else lower <= position[2] < upper
        if not inside:
            continue
        location = _map_point(position, bounds, width, height)
        visible_positions.append((agent_id, location, position))
        color = COLORS[agent_id % len(COLORS)]
        cv2.circle(panel, location, 9, color, -1, cv2.LINE_AA)
        cv2.circle(panel, location, 9, (248, 248, 248), 1, cv2.LINE_AA)

    # Several public preview routes can legitimately occupy the same voxel.
    # Do not let their text overwrite itself: retain every marker and use one
    # grouped label at the shared/nearby location (for example ``U0/U3``).
    groups: list[list[tuple[int, tuple[int, int], tuple[float, float, float]]]] = []
    for item in visible_positions:
        for group in groups:
            anchor = group[0][1]
            if math.hypot(item[1][0] - anchor[0], item[1][1] - anchor[1]) <= 18.0:
                group.append(item)
                break
        else:
            groups.append([item])
    for group in groups:
        agent_ids = sorted(item[0] for item in group)
        anchor_x = round(sum(item[1][0] for item in group) / len(group))
        anchor_y = round(sum(item[1][1] for item in group) / len(group))
        label = "/".join(f"U{agent_id}" for agent_id in agent_ids)
        label_x = min(anchor_x + 11, width - max(12, len(label) * 9) - 8)
        label_y = min(max(anchor_y + 5, 58), height - 12)
        cv2.putText(
            panel,
            label,
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
    return panel


def _floor_board(
    *,
    routes: list[list[list[float]]],
    positions: list[tuple[float, float, float]],
    level_count: int,
    level_name: str,
    width: int,
    height: int,
) -> np.ndarray:
    all_points = [point for route in routes for point in route]
    minimum_x = min(point[0] for point in all_points)
    maximum_x = max(point[0] for point in all_points)
    minimum_y = min(point[1] for point in all_points)
    maximum_y = max(point[1] for point in all_points)
    margin_x = max((maximum_x - minimum_x) * 0.08, 0.5)
    margin_y = max((maximum_y - minimum_y) * 0.08, 0.5)
    bounds = (
        minimum_x - margin_x,
        minimum_y - margin_y,
        maximum_x + margin_x,
        maximum_y + margin_y,
    )
    ranges = _vertical_ranges(routes, level_count)
    header = 36
    panel_heights = [height // level_count for _ in range(level_count)]
    panel_heights[-1] += height - header - sum(panel_heights)
    board = np.full((height, width, 3), (16, 20, 24), dtype=np.uint8)
    cv2.putText(
        board,
        f"LIVE {level_name.upper()} LOCATOR",
        (18, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    offset = header
    for level_index, (level_range, panel_height) in enumerate(
        zip(ranges, panel_heights, strict=True)
    ):
        panel = _draw_floor_panel(
            routes=routes,
            positions=positions,
            bounds=bounds,
            level_index=level_index,
            level_range=level_range,
            level_count=level_count,
            level_name=level_name,
            width=width,
            height=panel_height,
        )
        board[offset : offset + panel_height, :, :] = panel
        offset += panel_height
    return board


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overview", type=Path, required=True)
    parser.add_argument("--route-sheet", type=Path, required=True)
    parser.add_argument("--floor-count", type=int, required=True)
    parser.add_argument(
        "--level-name",
        default="height band",
        help=(
            "display name for vertical panels. Use 'floor' only when floor elevations "
            "are independently verified; route-only inputs must remain 'height band'."
        ),
    )
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    overview = args.overview.expanduser().resolve()
    route_sheet = args.route_sheet.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not overview.is_file() or not route_sheet.is_file():
        raise FileNotFoundError("overview and route sheet must exist")
    frames, fps = _read_video(overview)
    routes = _as_routes(json.loads(route_sheet.read_text(encoding="utf-8")))
    height, width = frames[0].shape[:2]
    overview_width = round(width * 0.62)
    board_width = width - overview_width
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}.{os.getpid()}.tmp.mp4")
    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not initialise the MP4 encoder")
    try:
        for frame_index, frame in enumerate(frames):
            fraction = frame_index / max(len(frames) - 1, 1)
            positions = [
                _smooth_route(route, (fraction + agent_id / len(routes)) % 1.0)
                for agent_id, route in enumerate(routes)
            ]
            overview_panel = cv2.resize(
                frame, (overview_width, height), interpolation=cv2.INTER_AREA
            )
            board = _floor_board(
                routes=routes,
                positions=positions,
                level_count=args.floor_count,
                level_name=args.level_name,
                width=board_width,
                height=height,
            )
            composed = np.hstack((overview_panel, board))
            cv2.putText(
                composed,
                f"HM3D {args.scene_id} | engineering preview only",
                (18, height - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )
            writer.write(composed)
    finally:
        writer.release()
    decoded, decoded_fps = _read_video(temporary)
    if len(decoded) != len(frames) or abs(decoded_fps - fps) > 1.0e-6:
        temporary.unlink(missing_ok=True)
        raise RuntimeError("composed MP4 failed decode verification")
    os.replace(temporary, output)
    manifest = {
        "schema_version": "hm3d-floor-locator-video-v2",
        "status": "ENGINEERING_PREVIEW_ONLY",
        "scene_id": args.scene_id,
        "source_overview": str(overview),
        "source_overview_sha256": _sha256(overview),
        "route_sheet": str(route_sheet),
        "route_sheet_sha256": _sha256(route_sheet),
        "vertical_panel_count": args.floor_count,
        "vertical_panel_label": args.level_name,
        "agent_count": len(routes),
        "output": str(output),
        "output_sha256": _sha256(output),
        "frames": len(decoded),
        "fps": decoded_fps,
        "resolution": [width, height],
        "private_target_information_used": False,
        "caveat": (
            "A visual position aid for target-free kinematic preview routes, "
            "not an experimental result. Vertical panels are not official floor "
            "geometry unless their label explicitly says floor based on independent evidence."
        ),
    }
    output.with_suffix(".floor_locator_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(output), "frames": len(decoded)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
