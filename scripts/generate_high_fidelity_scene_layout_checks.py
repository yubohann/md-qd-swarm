"""Generate top-down layout checks for high-fidelity search-rescue scenes.

This is a lightweight validation pass that does not require IsaacSim. It reads
the exported scene manifests and draws the mission geometry so we can catch
obvious search-rescue layout problems before spending time on renderer capture.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENE_DIR = ROOT / "isaaclab_high_fidelity_scenes"

COLORS = {
    "background": (238, 240, 236),
    "grid": (211, 216, 211),
    "axis": (150, 158, 150),
    "region": (69, 151, 230, 52),
    "region_outline": (31, 111, 184),
    "route": (244, 145, 21),
    "start": (36, 112, 235),
    "target": (221, 43, 38),
    "building": (112, 116, 118, 210),
    "obstacle": (135, 94, 55, 220),
    "tree": (49, 119, 62, 220),
    "wall": (98, 112, 118, 230),
    "prop": (124, 92, 155, 210),
    "text": (35, 38, 35),
}


def _scene_overlays(scene_key: str) -> list[dict[str, Any]]:
    if scene_key == "urban":
        return [
            {"kind": "building", "label": "building", "xy": (-20.0, 8.0), "size": (9.5, 7.0)},
            {"kind": "building", "label": "building", "xy": (16.0, 7.0), "size": (9.5, 7.0)},
            {"kind": "building", "label": "house", "xy": (-17.0, -15.5), "size": (7.0, 5.0)},
            {"kind": "building", "label": "house", "xy": (18.5, -14.5), "size": (7.0, 5.0)},
            *[
                {"kind": "obstacle", "label": "rubble", "xy": xy, "size": (2.5, 1.8)}
                for xy in [(-6.0, -3.0), (-1.5, -1.2), (3.8, -2.6), (7.2, 1.6), (-9.0, 2.2)]
            ],
            *[
                {"kind": "tree", "label": "tree", "xy": xy, "radius": 1.1}
                for xy in [
                    (-28.0, -22.0),
                    (-22.0, -25.0),
                    (-12.0, -25.5),
                    (0.0, -26.0),
                    (13.0, -25.0),
                    (27.0, -21.5),
                    (-30.0, 20.0),
                    (29.0, 19.0),
                ]
            ],
        ]
    if scene_key == "warehouse":
        return [
            {"kind": "wall", "label": "warehouse shell", "xy": (0.0, 0.0), "size": (16.8, 14.2), "outline_only": True},
            {"kind": "prop", "label": "forklift", "xy": (-4.8, -2.0), "size": (2.2, 1.2)},
            {"kind": "prop", "label": "dolly", "xy": (4.0, 1.5), "size": (1.5, 1.0)},
            {"kind": "obstacle", "label": "pallet", "xy": (-1.0, 4.4), "size": (1.8, 1.2)},
            {"kind": "obstacle", "label": "pallet", "xy": (2.5, 4.2), "size": (1.8, 1.2)},
            *[
                {"kind": "obstacle", "label": "stack", "xy": xy, "size": (1.2, 1.0)}
                for xy in [(-5.8, 4.0), (-3.0, 4.9), (1.0, 3.8), (4.8, 3.2)]
            ],
        ]
    if scene_key == "hospital":
        return [
            {"kind": "wall", "label": "back wall", "xy": (0.0, 7.8), "size": (23.0, 0.22)},
            {"kind": "wall", "label": "left wall", "xy": (-11.4, 0.0), "size": (0.22, 15.6)},
            {"kind": "wall", "label": "right wall", "xy": (11.4, 0.0), "size": (0.22, 15.6)},
            {"kind": "wall", "label": "partial", "xy": (-3.0, 1.0), "size": (0.18, 6.5)},
            {"kind": "wall", "label": "partial", "xy": (4.1, -2.0), "size": (0.18, 5.0)},
            {"kind": "prop", "label": "bed", "xy": (-7.2, 4.4), "size": (2.2, 1.0)},
            {"kind": "prop", "label": "bed", "xy": (7.0, 4.3), "size": (2.2, 1.0)},
            {"kind": "prop", "label": "gurney", "xy": (-7.2, -1.4), "size": (2.1, 0.9)},
            {"kind": "prop", "label": "wheelchair", "xy": (6.5, -4.6), "size": (1.1, 1.0)},
        ]
    return []


def _all_points(report: dict[str, Any]) -> list[tuple[float, float]]:
    mission = report["mission_semantics"]
    points = [(float(p[0]), float(p[1])) for group in ["drone_starts", "targets", "waypoints"] for p in mission[group]]
    cx, cy, sx, sy = [float(v) for v in mission["region"]]
    points.extend([(cx - sx / 2, cy - sy / 2), (cx + sx / 2, cy + sy / 2)])
    for overlay in _scene_overlays(str(report["scene_key"])):
        x, y = overlay["xy"]
        if "size" in overlay:
            sx_o, sy_o = overlay["size"]
            points.extend([(x - sx_o / 2, y - sy_o / 2), (x + sx_o / 2, y + sy_o / 2)])
        else:
            radius = float(overlay.get("radius", 1.0))
            points.extend([(x - radius, y - radius), (x + radius, y + radius)])
    return points


class Mapper:
    def __init__(self, points: list[tuple[float, float]], width: int, height: int, pad: int) -> None:
        min_x = min(p[0] for p in points)
        max_x = max(p[0] for p in points)
        min_y = min(p[1] for p in points)
        max_y = max(p[1] for p in points)
        span_x = max(max_x - min_x, 1.0)
        span_y = max(max_y - min_y, 1.0)
        scale = min((width - 2 * pad) / span_x, (height - 2 * pad) / span_y)
        extra_x = (width - 2 * pad) / scale - span_x
        extra_y = (height - 2 * pad) / scale - span_y
        self.min_x = min_x - extra_x / 2
        self.max_y = max_y + extra_y / 2
        self.scale = scale
        self.pad = pad

    def xy(self, point: tuple[float, float]) -> tuple[int, int]:
        x = self.pad + (point[0] - self.min_x) * self.scale
        y = self.pad + (self.max_y - point[1]) * self.scale
        return int(round(x)), int(round(y))

    def size(self, sx: float, sy: float) -> tuple[int, int]:
        return max(1, int(round(sx * self.scale))), max(1, int(round(sy * self.scale)))


def _rect_from_center(mapper: Mapper, xy: tuple[float, float], size: tuple[float, float]) -> tuple[int, int, int, int]:
    cx, cy = mapper.xy(xy)
    sx, sy = mapper.size(size[0], size[1])
    return (cx - sx // 2, cy - sy // 2, cx + sx // 2, cy + sy // 2)


def _draw_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font: ImageFont.ImageFont) -> None:
    x, y = xy
    bbox = draw.textbbox((x, y), text, font=font)
    draw.rectangle((bbox[0] - 3, bbox[1] - 2, bbox[2] + 3, bbox[3] + 2), fill=(255, 255, 255, 218))
    draw.text((x, y), text, fill=COLORS["text"], font=font)


def _draw_grid(draw: ImageDraw.ImageDraw, mapper: Mapper, width: int, height: int) -> None:
    step_world = 5.0
    left_world = math.floor(mapper.min_x / step_world) * step_world
    right_world = mapper.min_x + (width - 2 * mapper.pad) / mapper.scale
    top_world = mapper.max_y
    bottom_world = mapper.max_y - (height - 2 * mapper.pad) / mapper.scale
    x = left_world
    while x <= right_world + step_world:
        px, _ = mapper.xy((x, 0.0))
        draw.line((px, mapper.pad, px, height - mapper.pad), fill=COLORS["grid"])
        x += step_world
    y = math.floor(bottom_world / step_world) * step_world
    while y <= top_world + step_world:
        _, py = mapper.xy((0.0, y))
        draw.line((mapper.pad, py, width - mapper.pad, py), fill=COLORS["grid"])
        y += step_world


def draw_scene(report: dict[str, Any], output_path: Path, width: int = 1600, height: int = 1050) -> dict[str, Any]:
    image = Image.new("RGBA", (width, height), COLORS["background"] + (255,))
    draw = ImageDraw.Draw(image, "RGBA")
    font = ImageFont.load_default()
    title_font = ImageFont.load_default()
    mapper = Mapper(_all_points(report), width, height, 82)
    _draw_grid(draw, mapper, width, height)

    mission = report["mission_semantics"]
    cx, cy, sx, sy = [float(v) for v in mission["region"]]
    region_rect = _rect_from_center(mapper, (cx, cy), (sx, sy))
    draw.rectangle(region_rect, fill=COLORS["region"], outline=COLORS["region_outline"], width=4)
    _draw_label(draw, (region_rect[0] + 8, region_rect[1] + 8), "search region", font)

    for overlay in _scene_overlays(str(report["scene_key"])):
        color = COLORS.get(overlay["kind"], COLORS["obstacle"])
        if "size" in overlay:
            rect = _rect_from_center(mapper, overlay["xy"], overlay["size"])
            if overlay.get("outline_only"):
                draw.rectangle(rect, outline=color, width=5)
            else:
                draw.rectangle(rect, fill=color, outline=(40, 40, 40, 180), width=1)
            _draw_label(draw, (rect[0] + 4, rect[1] + 4), str(overlay["label"]), font)
        else:
            center = mapper.xy(overlay["xy"])
            radius = max(4, int(round(float(overlay.get("radius", 1.0)) * mapper.scale)))
            draw.ellipse((center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius), fill=color)

    starts = [tuple(float(v) for v in p[:2]) for p in mission["drone_starts"]]
    targets = [tuple(float(v) for v in p[:2]) for p in mission["targets"]]
    waypoints = [tuple(float(v) for v in p[:2]) for p in mission["waypoints"]]

    route_points = starts[:1] + waypoints
    for p0, p1 in zip(route_points, route_points[1:]):
        draw.line((*mapper.xy(p0), *mapper.xy(p1)), fill=COLORS["route"], width=5)
    for i, point in enumerate(waypoints):
        x, y = mapper.xy(point)
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill=COLORS["route"], outline=(80, 45, 0), width=2)
        _draw_label(draw, (x + 10, y - 12), f"W{i}", font)
    for i, point in enumerate(starts):
        x, y = mapper.xy(point)
        draw.rectangle((x - 11, y - 11, x + 11, y + 11), fill=COLORS["start"], outline=(0, 37, 120), width=2)
        _draw_label(draw, (x + 13, y - 12), f"D{i}", font)
    for i, point in enumerate(targets):
        x, y = mapper.xy(point)
        draw.ellipse((x - 13, y - 13, x + 13, y + 13), fill=COLORS["target"], outline=(90, 0, 0), width=3)
        draw.line((x - 17, y, x + 17, y), fill=(90, 0, 0), width=2)
        draw.line((x, y - 17, x, y + 17), fill=(90, 0, 0), width=2)
        _draw_label(draw, (x + 15, y - 13), f"T{i}", font)

    title = f"{report['title']}  |  high-fidelity IsaacSim validation scene, not SAREnv"
    draw.rectangle((0, 0, width, 50), fill=(255, 255, 255, 238))
    draw.text((24, 18), title, fill=COLORS["text"], font=title_font)
    legend = "blue square=start UAV | orange=route/waypoints | red=targets | blue translucent=search region | gray/brown/purple=occluders"
    draw.rectangle((0, height - 42, width, height), fill=(255, 255, 255, 238))
    draw.text((24, height - 27), legend, fill=COLORS["text"], font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = image.convert("RGB")
    rgb.save(output_path)
    return {
        "path": str(output_path),
        "width": width,
        "height": height,
        "size_bytes": int(output_path.stat().st_size),
    }


def make_contact_sheet(layouts: list[dict[str, Any]], output_path: Path) -> dict[str, Any]:
    images = [Image.open(item["path"]).convert("RGB") for item in layouts]
    thumb_w, thumb_h = 720, 472
    sheet = Image.new("RGB", (thumb_w, thumb_h * len(images)), (245, 245, 245))
    for i, image in enumerate(images):
        image.thumbnail((thumb_w, thumb_h))
        canvas = Image.new("RGB", (thumb_w, thumb_h), (245, 245, 245))
        canvas.paste(image, ((thumb_w - image.width) // 2, (thumb_h - image.height) // 2))
        sheet.paste(canvas, (0, i * thumb_h))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    return {"path": str(output_path), "size_bytes": int(output_path.stat().st_size)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir", default=str(DEFAULT_SCENE_DIR))
    args = parser.parse_args()

    scene_dir = Path(args.scene_dir)
    manifests = sorted(scene_dir.glob("hi_fi_search_rescue_*/*_manifest.json"))
    if not manifests:
        raise FileNotFoundError(f"No scene manifests found under {scene_dir}")

    layouts = []
    for manifest in manifests:
        report = json.loads(manifest.read_text(encoding="utf-8"))
        output_path = manifest.with_name(f"{report['title']}_layout_check.png")
        layouts.append(draw_scene(report, output_path))
    contact = make_contact_sheet(layouts, scene_dir / "high_fidelity_search_rescue_layout_contact_sheet.png")
    summary = {"scene_dir": str(scene_dir), "layouts": layouts, "contact_sheet": contact}
    summary_path = scene_dir / "high_fidelity_search_rescue_layout_check_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
